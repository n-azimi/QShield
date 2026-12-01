#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Job definitions and plan expansion.

A plan (configs/plans/*.json) is expanded into an ordered list of jobs. Every job writes into its own folder
and finishes with a DONE.json marker, so the runner skips completed jobs when it is restarted; unfinished
jobs resume from their own checkpoints (training: last epoch; evaluation: last finished attack and batch).

Job types
    provenance   E0  released checkpoints: clean accuracy on the full test set and over random balanced subsets
    train        E1/E2/E3  one model (dataset, arm, seed) trained from scratch with the notebook's protocol
    eval         E1/E2/E3  the core adaptive suite on a trained model at the paper's budget
    strengthen   E4  convergence attacks on an original model (merged with the results of the adaptive evaluation)
    sweep        E5  a reduced adaptive suite at other budgets
    analysis     all analysis scripts (always re-run; cheap)
"""

import math
import os
import time

import torch

from . import attacks as atk
from . import data as data_mod
from . import evaluate, metrics, models, released, train, utils


class Job:
    def __init__(self, jid, jtype, dataset, params, out_dir, deps=(), experiment=None):
        self.id, self.type, self.dataset, self.params = jid, jtype, dataset, params
        self.out_dir, self.deps, self.experiment = out_dir, list(deps), experiment

    def done(self):
        return self.type != "analysis" and os.path.exists(os.path.join(self.out_dir, "DONE.json"))


EXPERIMENT_OF_ARM = {
    "cnn": "E1_seeds", "qshield": "E1_seeds",
    "cnn_noise": "E2_controls", "qshield_nonoise": "E2_controls", "qshield_constprior": "E2_controls",
    "qshield_uniform": "E2_controls", "qshield_globalalpha": "E2_controls",
    "cnn_at": "E3_adversarial_training", "qshield_at": "E3_adversarial_training",
    "qshield_none": "E6_topology_seeds", "qshield_star": "E6_topology_seeds", "qshield_full": "E6_topology_seeds",
    "qshield_noiseless": "E8_circuit_noise", "qshield_strongnoise": "E8_circuit_noise",
    # redesign plans (preregistration/redesign_plan.md)
    "g1_fix": "G1_class0_fix", "g1_resid_probs": "G1_class0_fix", "g1_gate_pauli": "G1_class0_fix",
    "g2_cnn_at": "G2_heads_cifar", "g2_qhead_at": "G2_heads_cifar", "g2_fourier_at": "G2_heads_cifar",
    "g2_mlp_at": "G2_heads_cifar",
    "g3_cnn_at": "G3_full", "g3_qhead_at": "G3_full", "g3_fourier_at": "G3_full",
    "g3_cnn_trades": "G3_full", "g3_qhead_trades": "G3_full",
}


# ---------------------------------------------------------------------------
# Attack items
# ---------------------------------------------------------------------------
def items_for(cfg, kind, has_noise, suite="core", decomposition=False):
    S = cfg["attack_suites"]
    if kind == "cnn":
        if not has_noise:
            return [("deployed", a) for a in S[f"{suite}_det"]]
        own = S["core_det"] if suite == "core" else S["sweep_det"]
        return [("deployed", a) for a in S[f"{suite}_noisy_cnn"]] + [("noiseoff", a) for a in own]
    det = S["core_det"] if suite == "core" else S["sweep_det"]
    items = [("deployed", a) for a in S[f"{suite}_hybrid"]] + [("backbone", a) for a in det]
    if suite == "core":
        items += [("backbone", a.split("@")[0]) for a in S["core_hybrid"]
                  if a.endswith("@backbone") and a.split("@")[0] not in det]
        items += [("fixed", a) for a in det] + [("fixed", f"{a}@backbone") for a in det]
        if decomposition and has_noise:
            items += [("noiseoff", a) for a in S["decomposition_noiseoff"]]
    return items


def headed_items(cfg, arm):
    """Redesigned CIFAR-style models (deterministic, differentiable): AutoAttack components on the full model and
    transfers from its classical-only view (gamma = 0) when it has a second head."""
    S = cfg["attack_suites"]
    items = [("deployed", a) for a in S["robust_det"]]
    if arm.get("head", "linear") != "linear":
        items += [("deployed", f"{a}@backbone") for a in S["robust_transfer"]]
        items += [("backbone", a) for a in S["robust_transfer"]]     # the classical-only view itself (no extra crafting)
    return items


def strengthen_items(cfg, which):
    S = cfg["attack_suites"]
    if which == "CNN":
        return [("deployed", a) for a in S["strengthen_released_cnn"]]
    sr = S["strengthen_released"]
    transfers = [a for a in sr if "@" in a]
    items = [("deployed", a) for a in sr] + [("noiseoff", a) for a in transfers]
    items += [("fixeddiff", a.split("@")[0]) for a in sr if a.endswith("@fixeddiff")]
    items += [("fixeddiff", a) for a in sr if a.endswith("@backbone")]
    items += [("backbone", a.split("@")[0]) for a in sr if a.endswith("@backbone")]
    return items


# ---------------------------------------------------------------------------
# Plan expansion
# ---------------------------------------------------------------------------
def eps_label(eps_255):
    return f"eps{eps_255:g}"


def expand(cfg, datasets=None, only=None, arms=None, seeds=None):
    plan = cfg["plan"]
    R = cfg["paths"]["results_dir"]
    dss = [d for d in plan.get("datasets", list(cfg["datasets"])) if not datasets or d in datasets]
    train_spec = {a: s for a, s in plan.get("train", {}).items() if (not arms or a in arms)}
    for a in train_spec:
        if a not in cfg["arms"]:
            raise SystemExit(f"plan {plan['name']}: unknown arm {a!r}")
    jobs = []

    def add(j):
        if only and j.type not in only:
            return
        jobs.append(j)

    if plan.get("provenance"):
        for ds in dss:
            add(Job(f"{ds}/provenance", "provenance", ds, {}, os.path.join(R, ds, "provenance"),
                    experiment="E0_provenance"))

    def train_eval(seed_filter):
        # seeds in the outer loop, so that an interrupted run leaves a balanced set of arms per seed
        pairs = sorted(((s, i, arm) for i, (arm, arm_seeds) in enumerate(train_spec.items()) for s in arm_seeds),
                       key=lambda t: (t[0], t[1]))
        for ds in dss:
            p_eps = cfg["datasets"][ds]["eps_255"]
            for s, _, arm in pairs:
                if True:
                    if not seed_filter(s) or (seeds and s not in seeds):
                        continue
                    mid = f"{arm}/seed{s}"
                    tdir = train.model_dir(cfg, ds, arm, s)
                    tj = Job(f"{ds}/train/{mid}", "train", ds, {"arm": arm, "seed": s}, tdir,
                             experiment=EXPERIMENT_OF_ARM.get(arm))
                    add(tj)
                    if plan.get("evaluate_trained", True):
                        add(Job(f"{ds}/eval/{mid}", "eval", ds, {"arm": arm, "seed": s, "eps_255": p_eps},
                                os.path.join(R, ds, "eval", arm, f"seed{s}", f"main_{eps_label(p_eps)}"),
                                deps=[tj.id], experiment=EXPERIMENT_OF_ARM.get(arm)))
                        for e in plan.get("eval_eps", {}).get(ds, []):      # further budgets (redesign plans)
                            if e == p_eps:
                                continue
                            add(Job(f"{ds}/eval/{mid}/{eps_label(e)}", "eval", ds, {"arm": arm, "seed": s, "eps_255": e},
                                    os.path.join(R, ds, "eval", arm, f"seed{s}", f"main_{eps_label(e)}"),
                                    deps=[tj.id], experiment=EXPERIMENT_OF_ARM.get(arm)))

    first = sorted({s for v in train_spec.values() for s in v})[:1]
    train_eval(lambda s: s in first)

    st = plan.get("strengthen_released", {})
    if st.get("enabled"):
        for ds in dss:
            p_eps = cfg["datasets"][ds]["eps_255"]
            whichs = (["CNN"] if st.get("include_cnn", True) else []) + st.get("topologies", list(cfg["topologies"]))
            for w in whichs:
                mid = f"released/{'CNN' if w == 'CNN' else 'QS-' + w}"
                add(Job(f"{ds}/strengthen/{mid}", "strengthen", ds, {"which": w, "eps_255": p_eps},
                        os.path.join(R, ds, "eval", mid, f"strengthen_{eps_label(p_eps)}"),
                        experiment="E4_attack_strength"))

    train_eval(lambda s: s not in first)

    sw = plan.get("eps_sweep", {})
    if sw.get("enabled"):
        for ds in dss:
            grid = list(sw.get("grid", {}).get(ds, cfg["eps_sweep"][ds]))
            if sw.get("include_paper_eps", True):
                grid = sorted(set(grid + [cfg["datasets"][ds]["eps_255"]]))
            for ref in sw.get("models", []):
                deps = []
                if ref.startswith("trained:"):
                    arm, s = ref.split(":", 1)[1].split("/seed")
                    if arm not in cfg["arms"]:
                        raise SystemExit(f"eps_sweep: unknown arm in {ref}")
                    deps = [f"{ds}/train/{arm}/seed{int(s)}"]
                    mid = f"{arm}/seed{int(s)}"
                else:
                    w = ref.split(":", 1)[1]
                    mid = f"released/{'CNN' if w == 'CNN' else 'QS-' + w}"
                for e in grid:
                    add(Job(f"{ds}/sweep/{mid}/{eps_label(e)}", "sweep", ds, {"ref": ref, "eps_255": e},
                            os.path.join(R, ds, "eval", mid, f"sweep_{eps_label(e)}"), deps=deps,
                            experiment="E5_eps_sweep"))

    if plan.get("analysis", True):
        add(Job("analysis", "analysis", None, {}, os.path.join(R, "analysis"), experiment="analysis"))
    return jobs


# ---------------------------------------------------------------------------
# Execution context
# ---------------------------------------------------------------------------
class Context:
    def __init__(self, cfg, device, lock=None):
        self.cfg, self.device, self.lock = cfg, device, lock
        self._bundles, self._qtk = {}, None

    def heartbeat(self):
        if self.lock:
            self.lock.beat()

    def bundle(self, ds):
        if ds not in self._bundles:
            b = data_mod.DatasetBundle(self.cfg, ds)
            data_mod.check_attack_set(b, self.cfg["paths"]["followup_results_dir"])
            self._bundles = {ds: b}          # keep one dataset in memory at a time
        return self._bundles[ds]

    def qtk(self):
        if self._qtk is None:
            self._qtk = released.import_qnn_toolkit(self.cfg["paths"]["qshield_repo"])
        return self._qtk

    def load_trained(self, ds, arm, seed):
        path = os.path.join(train.model_dir(self.cfg, ds, arm, seed), "model.pt")
        return models.load_trained(path, self.device, self.cfg["datasets"][ds], self.cfg["qshield"], self.cfg["topologies"])


# ---------------------------------------------------------------------------
# Job implementations
# ---------------------------------------------------------------------------
def run(job, ctx):
    fn = {"provenance": run_provenance, "train": run_train, "eval": run_eval, "strengthen": run_strengthen,
          "sweep": run_sweep, "analysis": run_analysis}[job.type]
    return fn(job, ctx)


def run_train(job, ctx):
    train.train(ctx.cfg, ctx.bundle(job.dataset), job.params["arm"], job.params["seed"], ctx.device, ctx.heartbeat)


def _eps(cfg, ds, eps_255):
    return cfg["datasets"][ds]["eps"] if eps_255 == cfg["datasets"][ds]["eps_255"] else eps_255 / 255


def run_eval(job, ctx):
    cfg, ds = ctx.cfg, job.dataset
    arm = cfg["arms"][job.params["arm"]]
    model = ctx.load_trained(ds, job.params["arm"], job.params["seed"])
    if arm["kind"] == "headed":
        items = headed_items(cfg, arm)
    else:
        items = items_for(cfg, arm["kind"], bool(arm.get("input_noise")), "core",
                          decomposition=job.params["arm"] in cfg["plan"].get("decomposition_arms", []))
    evaluate.evaluate(cfg, ctx.bundle(ds), model, job.out_dir, items, _eps(cfg, ds, job.params["eps_255"]),
                      ctx.device, f"{job.params['arm']}/seed{job.params['seed']}", ctx.heartbeat,
                      extra_config={"model_file_hash": _file_marker(os.path.join(
                          train.model_dir(cfg, ds, job.params["arm"], job.params["seed"]), "DONE.json"))})
    _free(model)


def run_strengthen(job, ctx):
    cfg, ds = ctx.cfg, job.dataset
    w = job.params["which"]
    model, raw = released.load_released(cfg, ds, w, ctx.device, ctx.qtk())
    mid = f"released/{'CNN' if w == 'CNN' else 'QS-' + w}"
    evaluate.evaluate(cfg, ctx.bundle(ds), model, job.out_dir, strengthen_items(cfg, w),
                      _eps(cfg, ds, job.params["eps_255"]), ctx.device, mid, ctx.heartbeat)
    _free(model, raw)


def run_sweep(job, ctx):
    cfg, ds = ctx.cfg, job.dataset
    ref = job.params["ref"]
    raw = None
    if ref.startswith("trained:"):
        arm_name, s = ref.split(":", 1)[1].split("/seed")
        model = ctx.load_trained(ds, arm_name, int(s))
        arm = cfg["arms"][arm_name]
        kind, noise, mid = arm["kind"], bool(arm.get("input_noise")), f"{arm_name}/seed{int(s)}"
    else:
        w = ref.split(":", 1)[1]
        model, raw = released.load_released(cfg, ds, w, ctx.device, ctx.qtk())
        kind = "cnn" if w == "CNN" else "hybrid"
        noise = model.sigma > 0
        mid = f"released/{'CNN' if w == 'CNN' else 'QS-' + w}"
    evaluate.evaluate(cfg, ctx.bundle(ds), model, job.out_dir, items_for(cfg, kind, noise, "sweep"),
                      _eps(cfg, ds, job.params["eps_255"]), ctx.device, mid, ctx.heartbeat)
    _free(model, raw)


def run_provenance(job, ctx):
    """
    E0. For each released checkpoint: accuracy on the full test set, on the seeded balanced subset, the
    distribution over many random balanced subsets (the paper's unseeded procedure), and the exact range of
    accuracies attainable on ANY class-balanced subset. A reported accuracy outside that range cannot have
    been measured with this checkpoint on a balanced subset of the test set.
    """
    cfg, ds = ctx.cfg, job.dataset
    out = utils.ensure_dir(job.out_dir)
    jc = {"dataset": ds, "provenance": cfg["provenance"], "clean_passes": cfg["evaluation"]["clean_passes"],
          "reported": cfg.get("reported_clean_accuracy", {}).get(ds)}
    h = utils.check_or_write_config(out, jc)
    if utils.is_done(out, h):
        return
    b = ctx.bundle(ds)
    K = cfg["datasets"][ds]["n_classes"]
    X, y = b.X_test, b.y_test
    m = min(int((y == c).sum()) for c in range(K))
    res = {"n_test": int(y.numel()), "per_class_balanced_size": m, "models": {}}
    reported = jc["reported"] or {}
    for w in ["CNN", "DNN"] + list(cfg["topologies"]):
        try:
            model, raw = released.load_released(cfg, ds, w, ctx.device, ctx.qtk())
        except SystemExit as e:
            res["models"][w] = {"error": str(e)}
            continue
        view = models.views_for(model, cfg["evaluation"]["fixed_projection_seed"])["deployed"]
        passes = cfg["evaluation"]["clean_passes"] if view.stochastic else 1
        preds = atk.predictions(view, X, passes, 256, utils.stable_seed(ds, w, "provenance"))
        corr = (preds == y[:, None]).float().mean(1)            # pass-averaged correctness per image
        maj = (corr > 0.5).float()
        g = torch.Generator().manual_seed(cfg["provenance"]["subset_seed"])
        subs = []
        for _ in range(cfg["provenance"]["n_subsets"]):
            idx = data_mod.balanced_indices(y, int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g)))
            subs.append(corr[idx].mean().item() * 100)
        subs = torch.tensor(subs)
        lo = hi = 0.0
        for c in range(K):
            nc, cc = int((y == c).sum()), int(maj[y == c].sum())
            hi += min(m, cc)
            lo += max(0, m - (nc - cc))
        rec = {"label": "CNN" if w in ("CNN", "DNN") else f"QS-{w}", "stochastic": view.stochastic, "passes": passes,
               "acc_full_test": corr.mean().item() * 100,
               "acc_balanced_seed0": corr[b.bal_test].mean().item() * 100,
               "acc_random_balanced_subsets": {"mean": subs.mean().item(), "sd": subs.std().item(),
                                               "min": subs.min().item(), "max": subs.max().item(),
                                               "p2.5": torch.quantile(subs, 0.025).item(),
                                               "p97.5": torch.quantile(subs, 0.975).item()},
               "attainable_range_any_balanced_subset": [lo / (K * m) * 100, hi / (K * m) * 100],
               "errors_full_test_majority": int((1 - maj).sum())}
        rep = reported.get(w if w in ("CNN", "DNN") else w)
        if rep is not None:
            rec["reported"] = rep
            rec["reported_within_attainable_range"] = bool(rec["attainable_range_any_balanced_subset"][0] - 1e-9 <= rep
                                                           <= rec["attainable_range_any_balanced_subset"][1] + 1e-9)
            rec["reported_within_95pct_of_random_subsets"] = bool(rec["acc_random_balanced_subsets"]["p2.5"] <= rep
                                                                 <= rec["acc_random_balanced_subsets"]["p97.5"])
        res["models"][w] = rec
        utils.log(f"  provenance {ds} {w}: full {rec['acc_full_test']:.2f}%, balanced subsets "
                  f"{rec['acc_random_balanced_subsets']['min']:.2f}-{rec['acc_random_balanced_subsets']['max']:.2f}%, "
                  f"reported {rep}")
        _free(model, raw)
    utils.write_json(os.path.join(out, "provenance.json"), res)
    utils.mark_done(out, h, {"environment": utils.environment_info(ctx.device)})


def run_analysis(job, ctx):
    if ctx.cfg["plan"].get("analysis_module") == "redesign":
        from analysis import redesign
        redesign.run(ctx.cfg)
        return
    from analysis import make_report
    make_report.run_all(ctx.cfg)


# ---------------------------------------------------------------------------
def _file_marker(path):
    d = utils.read_json(path, {})
    return d.get("config_hash")


def _free(*objs):
    for o in objs:
        del o
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
