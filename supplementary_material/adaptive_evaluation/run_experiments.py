#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Verification and adaptive evaluation of the original QShield-Net models.

Usage (from this directory):
    python run_experiments.py --preset default        # verification run: closed form, gradients, EOT attacks
    python run_experiments.py --preset default --datasets MNIST --topologies None Full   # a subset
    python run_experiments.py --preset followup       # adaptive run: 22 attacks, variants, per-sample worst case
    python run_experiments.py --report-only           # rebuild the text report from saved results

Results are saved after every step in <out>/raw/<dataset>.json, so an interrupted run resumes where it
stopped. The default output folder is results_verification/ for the default preset, results_adaptive/ for the
followup preset, and results_<preset>/ otherwise.
The final report is <out>/QSHIELD_VERIFICATION_RESULTS.txt (QSHIELD_ADAPTIVE_RESULTS.txt for the followup preset).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIRS = {"default": "results_verification", "followup": "results_adaptive"}  # default output folders
sys.path.insert(0, HERE)

import attacks as atk  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import metrics  # noqa: E402
import qshield_fast as qf  # noqa: E402
import report  # noqa: E402


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ---------------------------------------------------------------------------
# Setup: code, checkpoints, results store
# ---------------------------------------------------------------------------
def ensure_repo(path):
    if os.path.exists(os.path.join(path, "qnn_toolkit.py")):
        return path
    log(f"Cloning {config.QSHIELD_GIT_URL} into {path}")
    subprocess.run(["git", "clone", config.QSHIELD_GIT_URL, path], check=True)
    subprocess.run(["git", "-C", path, "checkout", config.QSHIELD_COMMIT], check=True)
    return path


def repo_commit(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def ensure_models(models_dir, needed):
    missing = [f for f in needed if not os.path.exists(os.path.join(models_dir, f))]
    if not missing:
        return
    log(f"Downloading {len(missing)} checkpoint(s) from Hugging Face ({config.HF_MODEL_REPO})")
    os.makedirs(models_dir, exist_ok=True)
    for f in missing:
        target = os.path.join(models_dir, f)
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(repo_id=config.HF_MODEL_REPO, filename=f"clean_models/{f}", local_dir=models_dir)
            if os.path.abspath(p) != os.path.abspath(target):
                os.replace(p, target)
        except Exception as e:  # fall back to a plain HTTPS download
            import urllib.request
            url = f"https://huggingface.co/{config.HF_MODEL_REPO}/resolve/main/clean_models/{f}"
            log(f"huggingface_hub failed ({type(e).__name__}); trying {url}")
            try:
                urllib.request.urlretrieve(url, target + ".part")
                os.replace(target + ".part", target)
            except Exception as e2:
                raise SystemExit(
                    f"Could not download {f} ({e2}).\nDownload the checkpoints manually from "
                    f"https://huggingface.co/{config.HF_MODEL_REPO}/tree/main/clean_models (or run hf.py of the "
                    f"QShield repository) and pass their folder with --models-dir.")


class Store:
    def __init__(self, path):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}

    def get(self, *keys):
        d = self.d
        for k in keys:
            if not isinstance(d, dict) or k not in d:
                return None
            d = d[k]
        return d

    def put(self, value, *keys):
        d = self.d
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
        tmp = self.path + ".tmp"
        json.dump(self.d, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------
# Attack plans
# ---------------------------------------------------------------------------
def plan_default(models, stochastic, cfg, args):
    S = cfg["pgd_steps"]
    plan = []
    for key in models:
        if key in ("CNN", "DNN"):
            names = ["paper_PGD", "paper_APGD", f"PGD{S}", "APGD"]
        elif key in stochastic:
            names = ["paper_PGD", "paper_APGD", f"PGD{S}"] + [f"PGD{S}_EOT{e}" for e in cfg["eot_list"]] \
                    + [f"APGD_EOT{cfg['apgd_eot']}", "transfer_from_CNN"]
        else:
            names = [f"PGD{S}", "APGD", "transfer_from_CNN"]
        if cfg["autoattack"] or args.autoattack:
            names.append("AutoAttack_rand" if key in stochastic else "AutoAttack_standard")
        if cfg["square"] or args.square:
            names.append("Square")
        plan += [(key, n) for n in names]
    return plan


def plan_followup(topologies, cfg):
    """
    "<attack>@<source>" evaluates the adversarial examples crafted by <attack> on the variant <source> of
    the same checkpoint (or on the CNN baseline) against the target model, without further optimization.
    """
    S, m = cfg["pgd_steps"], cfg["apgd_eot"]
    det = [f"PGD{S}", f"PGD{S}_target0", "APGD", "APGD_DLR", "APGDT", "Square"]
    fixed_own = det[:2] + [f"PGD{S}_alpha"] + det[2:]
    plan = [("CNN", n) for n in det]
    for t in topologies:
        bb, fx, st, sn = (f"QS-{t}-{v}" for v in ("backbone_noiseoff", "fixed_noiseoff", "stochastic",
                                                  "stochastic_noiseoff"))
        plan += [(bb, n) for n in det + [f"PGD{S}@CNN"]]
        plan += [(fx, n) for n in fixed_own + [f"{n}@backbone_noiseoff" for n in det] + [f"PGD{S}@CNN"]]
        own = [f"PGD{S}_EOT{m}", f"PGD{S}_target0_EOT{m}", f"PGD{S}_alpha_EOT{m}", f"APGD_EOT{m}",
               f"APGD_DLR_EOT{m}", "Square"]
        plan += [(st, n) for n in ["paper_PGD", "paper_APGD"] + own + [f"{n}@fixed_noiseoff" for n in fixed_own]
                 + [f"{n}@backbone_noiseoff" for n in det] + [f"PGD{S}@CNN"]]
        plan += [(sn, n) for n in ["paper_PGD", "paper_APGD", f"PGD{S}_EOT{m}"]
                 + [f"{n}@fixed_noiseoff" for n in fixed_own]]
    return plan


def assert_inference_mode(models):
    bad = sorted({k for k, m in models.items() for _, mod in m.named_modules() if mod.training})
    if bad:
        raise RuntimeError(f"modules in training mode (BatchNorm would use batch statistics): {bad}")


def is_aa_component(name):
    """Own (non-transfer) runs of the AutoAttack components implemented here: APGD-CE, APGD-DLR, APGD-T, Square."""
    return "@" not in name and (name.startswith("APGD") or name == "Square")


# ---------------------------------------------------------------------------
# One dataset
# ---------------------------------------------------------------------------
def run_dataset(ds, args, cfg, qtk, device, store):
    eps, K = config.DATASETS[ds]["eps"], config.DATASETS[ds]["n_classes"]
    bs = args.batch_size
    followup = cfg.get("plan") == "followup"
    log(f"===== {ds}: eps = {eps * 255:.0f}/255, {K} classes =====")

    X_all, y_all = data.load_test_set(ds, args.data_dir)
    bal = data.balanced_indices(y_all, args.seed)
    att = data.stratified_sample(bal, y_all, cfg["n_attack"], args.seed)
    Xb, yb = X_all[bal].to(device), y_all[bal].to(device)
    Xa, ya = X_all[att].to(device), y_all[att].to(device)
    store.put({"n_test_total": int(y_all.numel()), "n_balanced_test": int(bal.numel()),
               "n_attack": int(att.numel()), "eps": eps, "seed": args.seed,
               "attack_set_indices_head": [int(i) for i in att[:10]]}, "setup")
    log(f"balanced test set: {bal.numel()} images; attack set: {att.numel()} images")

    # ---- models ----
    models = {}
    if not args.no_dnn and not followup:
        models["DNN"] = qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "dnn")), device, qtk)
    models["CNN"] = qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "cnn")), device, qtk)
    qnns = {t: qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "qnn", t)), device, qtk)
            for t in args.topologies}

    # ---- metadata (verifies the implementation facts stated in Section 5.1) ----
    for t, qnn in qnns.items():
        if store.get("metadata", t) is None:
            meta = dict(qnn.get_metadata()["config"])
            meta["hooked_layers"] = qf.hooked_layers(qnn)
            with torch.no_grad():
                qnn.cnn_model(Xa[:2])
            meta["feature_dim"] = int(qnn.cnn_model.get_features().flatten(1).size(1))
            meta["dynamic_weight_module_params"] = (sum(p.numel() for p in qnn.dynamic_weight_module.parameters())
                                                    if qnn.dynamic_weight_module is not None else 0)
            meta["input_noise_injection_flag_in_checkpoint"] = bool(qnn.input_noise_injection)
            store.put(meta, "metadata", t)
    log("metadata recorded")

    # ---- equivalence with the original PennyLane forward pass ----
    if not args.skip_equivalence and cfg.get("diagnostics", True):
        for t, qnn in qnns.items():
            if store.get("equivalence", t) is None:
                log(f"equivalence check QShield-{t} (original PennyLane model, slow)")
                res = qf.check_equivalence(qnn, Xa[:cfg["equivalence_n"]])
                store.put(res, "equivalence", t)
                if res["max_abs_diff_prob"] > 1e-4:
                    log(f"WARNING: fast model deviates from the original for {t}: {res}")

    # ---- variants ----
    fast = {}
    for t, qnn in qnns.items():
        if followup:
            fast[f"QS-{t}-backbone_noiseoff"] = qf.FastQShield(qnn, "backbone", input_noise=False)
            fast[f"QS-{t}-fixed_noiseoff"] = qf.FastQShield(qnn, "fixed", fixed_seed=args.seed + 1000, input_noise=False)
            fast[f"QS-{t}-stochastic"] = qf.FastQShield(qnn, "stochastic")
            fast[f"QS-{t}-stochastic_noiseoff"] = qf.FastQShield(qnn, "stochastic", input_noise=False)
            continue
        prior = store.get("prior", t)
        if prior is None:
            prior = qf.estimate_prior(qnn, Xa, cfg["prior_draws"], bs).tolist()
            store.put(prior, "prior", t)
        fast[f"QS-{t}-stochastic"] = qf.FastQShield(qnn, "stochastic")
        fast[f"QS-{t}-fixed"] = qf.FastQShield(qnn, "fixed", fixed_seed=args.seed + 1000)
        fast[f"QS-{t}-mean_prior"] = qf.FastQShield(qnn, "mean_prior", prior=torch.tensor(prior))
        fast[f"QS-{t}-backbone"] = qf.FastQShield(qnn, "backbone")
    models.update(fast)
    stochastic = {k for k, m in models.items() if isinstance(m, qf.FastQShield) and m.mode == "stochastic"}
    passes = lambda key: cfg["eval_passes"] if key in stochastic else 1
    if followup:
        store.put({k: {"mode": m.mode, "input_noise": m.input_noise} for k, m in fast.items()}, "variants")

    # ---- throughput and runtime estimate ----
    if store.get("throughput") is None:
        thr = {k: atk.throughput(models[k], Xa, ya, bs) for k in ["CNN"] + sorted(stochastic)[:1]}
        store.put(thr, "throughput")
    log(f"gradient evaluations per second: {store.get('throughput')}")

    # ---- clean accuracy on the balanced test set ----
    for key, m in models.items():
        if store.get("clean", key) is None:
            p = atk.predictions(m, Xb, min(passes(key), 10), bs)
            store.put(metrics.clean_metrics(p, yb), "clean", key)
    log("clean accuracy done")

    # ---- diagnostics: quantum branch statistics, alpha, gradient norms, Proposition 3 ----
    if cfg.get("diagnostics", True):
        for t in qnns:
            key = f"QS-{t}-stochastic"
            if store.get("branch", t) is None:
                store.put(metrics.branch_stats(models[key], Xa, ya, cfg["branch_passes"], bs, K), "branch", t)
            if store.get("gradcheck", t) is None:
                log(f"gradient check (Proposition 3) QShield-{t}")
                diff = qf.FastQShield(qnns[t], "stochastic", differentiable=True)
                n = cfg["grad_check_n"]
                store.put(metrics.gradient_check(models[key], diff, Xa[:n], ya[:n], cfg["grad_check_m"]), "gradcheck", t)
    for key, m in models.items():
        if store.get("gradnorm", key) is None:
            store.put(metrics.gradient_norm(m, Xa, ya, bs), "gradnorm", key)
        if isinstance(m, qf.FastQShield) and m.mode != "backbone" and store.get("alpha", key, "clean") is None:
            store.put(metrics.alpha_stats(m, Xa, bs), "alpha", key, "clean")
    log("diagnostics done")

    # ---- attacks ----
    S = cfg["pgd_steps"]
    strong_alpha = 2.5 * eps / S
    plan = plan_followup(list(qnns), cfg) if followup else plan_default(models, stochastic, cfg, args)

    total = len(plan)
    cost = {"paper_PGD": 10, "paper_APGD": 10, "transfer_from_CNN": 0,
            "AutoAttack_rand": 2 * 100 * 20, "AutoAttack_standard": 4 * 100, "Square": cfg["square_queries"] / 3}
    def grads(name):
        if "@" in name:
            return 0
        if name in cost:
            return cost[name]
        if name.startswith("PGD"):
            return S * cfg["restarts"] * atk.eot_of(name)
        if name.startswith("APGDT"):
            return cfg["apgd_steps"] * (K - 1) * atk.eot_of(name)
        if name.startswith("APGD"):
            return cfg["apgd_steps"] * atk.eot_of(name)
        return 0
    todo = [(k, n) for k, n in plan if store.get("attacks", k, n) is None]
    rate = min(store.get("throughput").values())
    est_h = (sum(grads(n) for _, n in todo) + (0 if followup else S * cfg["restarts"])) * Xa.size(0) / rate / 3600
    log(f"{len(todo)} of {total} attack runs remaining for {ds}; estimated time {est_h:.1f} h "
        f"(at {rate:.0f} gradient evaluations per second)")

    adv_dir = os.path.join(args.out_dir, "adv", ds) if followup else None
    if adv_dir:
        os.makedirs(adv_dir, exist_ok=True)

    def craft(key, name):
        m = models[key]
        if name.startswith("PGD"):
            kind = "target0" if "_target0" in name else "alpha" if "_alpha" in name else "ce"
            steps = int(name.split("_")[0][3:])
            fn = lambda x, y: atk.eot_pgd(m, x, y, eps, 2.5 * eps / steps, steps, atk.eot_of(name),
                                          cfg["restarts"], loss=kind)
        else:
            attack = atk.build_torchattack(name, m, eps, K, cfg)
            fn = lambda x, y: attack(x, y)
        return atk.run_batched(fn, Xa, ya, bs)

    def resolve(key, name):
        """(model key, attack name) that produced the adversarial examples of (key, name)."""
        if "@" not in name:
            return key, name
        base, src = name.split("@")
        return (src if src == "CNN" else "-".join(key.split("-")[:2] + [src])), base

    def get_adv(key, name):
        key, name = resolve(key, name)
        path = os.path.join(adv_dir, f"{key}__{name}.pt")
        if os.path.exists(path):
            return torch.load(path, map_location=device)
        log(f"    crafting {name} on {key}")
        adv, _ = craft(key, name)
        torch.save(adv.cpu(), path)
        return adv

    clean_cache = {}
    def clean_preds(key):
        if key not in clean_cache:
            saved = store.get("clean_preds_attack_set", key) if followup else None
            if saved is None:
                p = atk.predictions(models[key], Xa, passes(key), bs)
                if followup:
                    store.put(p.tolist(), "clean_preds_attack_set", key)
            else:
                p = torch.tensor(saved, device=device)
            clean_cache[key] = p
        return clean_cache[key]

    transfer_adv = None
    assert_inference_mode(models)
    for i, (key, name) in enumerate(plan, 1):
        if store.get("attacks", key, name) is not None:
            continue
        m = models[key]
        log(f"[{i}/{total}] {ds} {key} {name}")
        if name == "transfer_from_CNN":
            if transfer_adv is None:
                transfer_adv, _ = atk.run_batched(
                    lambda x, y: atk.eot_pgd(models["CNN"], x, y, eps, strong_alpha, S, 1, cfg["restarts"]), Xa, ya, bs)
            adv, sec = transfer_adv, 0.0
        elif followup and "@" in name:
            adv, sec = get_adv(key, name), 0.0
        elif followup:
            path = os.path.join(adv_dir, f"{key}__{name}.pt")
            if os.path.exists(path):
                adv, sec = torch.load(path, map_location=device), None
            else:
                adv, sec = craft(key, name)
                torch.save(adv.cpu(), path)
        else:
            adv, sec = craft(key, name)
        assert_inference_mode(models)
        adv_p = atk.predictions(m, adv, passes(key), bs)
        res = metrics.attack_metrics(clean_preds(key), adv_p, ya, sec, per_sample=followup)
        res.update({"eps": eps, "eval_passes": passes(key),
                    "max_linf": (adv - Xa).abs().flatten(1).max(1)[0].max().item()})
        if isinstance(m, qf.FastQShield) and m.mode != "backbone":
            res["alpha_adv"] = metrics.alpha_stats(m, adv, bs)
        store.put(res, "attacks", key, name)
        log(f"    ASR_expected = {res.get('ASR_expected', float('nan')):.2f}%  "
            f"ASR_single = {res.get('ASR_single', float('nan')):.2f}%  "
            f"({sec if sec is not None else float('nan'):.4f} s/sample)")

    if not followup:
        return

    # ---- per-sample worst case over attacks, re-evaluated with fresh forward passes ----
    for key in models:
        names = [n for k, n in plan if k == key]
        for subset, sel in (("all_attacks", names), ("AA_components", [n for n in names if is_aa_component(n)])):
            prev = store.get("worst_case", key, subset)
            if not sel or (prev is not None and prev.get("attacks") == sel):
                continue
            M = torch.tensor([store.get("attacks", key, n)["per_sample_adv_correct"] for n in sel])  # (attacks, N)
            cp = clean_preds(key)
            A = ((cp == ya[:, None]).float().mean(1) > 0.5).cpu()
            # ties (e.g. several attacks always succeed on a sample) go to the attack with the higher overall ASR
            overall = 1 - (M[:, A].mean(1) if A.any() else M.mean(1))
            choice = (M - 1e-3 * overall[:, None]).argmin(0)
            Xw = Xa.clone()
            for j, n in enumerate(sel):
                pick = (choice == j).to(device)
                if pick.any():
                    Xw[pick] = get_adv(key, n)[pick]
            res = metrics.attack_metrics(cp, atk.predictions(models[key], Xw, passes(key), bs), ya, 0.0)
            res["ASR_expected_at_selection"] = (1 - M.min(0)[0][A]).mean().item() * 100 if A.any() else None
            res["wins"] = {n: int(((choice == j) & A & (M[j] < 1)).sum()) for j, n in enumerate(sel)}
            res["attacks"] = sel
            store.put(res, "worst_case", key, subset)
            log(f"worst case {key} [{subset}]: ASR_expected = {res.get('ASR_expected', float('nan')):.2f}% "
                f"over {len(sel)} attacks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="default", choices=list(config.PRESETS))
    ap.add_argument("--datasets", nargs="+", default=list(config.DATASETS), choices=list(config.DATASETS))
    ap.add_argument("--topologies", nargs="+", default=list(config.TOPOLOGIES), choices=list(config.TOPOLOGIES))
    ap.add_argument("--qshield-repo", default=os.path.join(HERE, "third_party", "QShield"))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--out-dir", default=None, help="default: results_verification/, results_adaptive/, or results_<preset>/")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-dnn", action="store_true")
    ap.add_argument("--autoattack", action="store_true", help="also run AutoAttack (rand/standard)")
    ap.add_argument("--square", action="store_true", help="also run Square Attack")
    ap.add_argument("--skip-equivalence", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(HERE, RESULT_DIRS.get(args.preset, f"results_{args.preset}"))

    cfg = dict(config.PRESETS[args.preset])
    raw_dir = os.path.join(args.out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    run_info_path = os.path.join(args.out_dir, "run_info.json")

    if not args.report_only:
        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        repo = ensure_repo(args.qshield_repo)
        qtk = qf.import_qnn_toolkit(repo)
        needed = []
        followup = cfg.get("plan") == "followup"
        for ds in args.datasets:
            needed += [config.checkpoint_name(ds, "cnn")]
            needed += [] if (args.no_dnn or followup) else [config.checkpoint_name(ds, "dnn")]
            needed += [config.checkpoint_name(ds, "qnn", t) for t in args.topologies]
        ensure_models(args.models_dir, needed)

        import torchattacks
        try:
            import pennylane
            pl_version = pennylane.__version__
        except Exception:
            pl_version = "not installed"
        info = {
            "command": " ".join(sys.argv), "preset": args.preset, "config": cfg,
            "datasets": args.datasets, "topologies": args.topologies, "seed": args.seed,
            "batch_size": args.batch_size, "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
            "python": platform.python_version(), "torch": torch.__version__,
            "torchattacks": torchattacks.__version__, "pennylane": pl_version,
            "qshield_commit": repo_commit(repo), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        json.dump(info, open(run_info_path, "w"), indent=1)

        for ds in args.datasets:
            store = Store(os.path.join(raw_dir, f"{ds}.json"))
            previous = store.get("preset")
            if previous is not None and previous != args.preset:
                raise SystemExit(f"{store.path} holds results of preset '{previous}'. "
                                 f"Use another --out-dir for preset '{args.preset}'.")
            if store.d and store.get("code_version") != config.CODE_VERSION:
                raise SystemExit(f"{store.path} was written by an earlier version of this code "
                                 f"(code_version {store.get('code_version')}, now {config.CODE_VERSION}) and cannot "
                                 f"be resumed. Use another --out-dir.")
            store.put(args.preset, "preset")
            store.put(config.CODE_VERSION, "code_version")
            run_dataset(ds, args, cfg, qtk, device, store)

        info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(info, open(run_info_path, "w"), indent=1)

    path = report.write_report(args.out_dir)
    log(f"report written to {path}")


if __name__ == "__main__":
    main()
