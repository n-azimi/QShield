#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
E1 (training seeds), E2 (retrained controls), E3 (adversarial training), E6 (topology seeds), E8 (circuit noise)
on the models trained from scratch.

Per model: clean accuracy (full balanced test set), worst-case robust accuracy (RA) of every view under the core
suite on the 500 attack-set images, its class-0 / other-class split, and class-0 delegation statistics.

Comparisons are pre-specified (COMPARISONS below) and reported with
  * paired-by-seed differences (arms with the same seed share the training subset, batch order, and the
    initialization of the shared layers): mean, t-based 95% CI over seeds, exact sign-flip p-value;
  * a two-level bootstrap CI that resamples images and, within each arm, seeds (test-sample + seed variability).
No multiplicity adjustment is applied; the number of comparisons is listed with the results.
With n paired seeds the smallest attainable two-sided sign-flip p-value is 2 / 2^n (0.0625 for 5 seeds), so the
t-based and two-level bootstrap intervals are the primary summaries; the sign-flip p is reported as a
distribution-free check.
"""

import numpy as np

from . import common

VIEWS = ["deployed", "backbone", "fixed", "noiseoff"]

# (label, arm A, view A, arm B, view B, question)
COMPARISONS = [
    ("E1 total gain", "qshield", "deployed", "cnn", "deployed",
     "Is retrained QShield more robust than the identically trained CNN across seeds?"),
    ("E1 backbone effect (term i)", "qshield", "backbone", "cnn", "deployed",
     "Is the backbone trained through the fusion more robust than a standardly trained CNN?"),
    ("E2 noise-only control", "cnn_noise", "deployed", "cnn", "deployed",
     "Does Gaussian input noise (sigma = 0.01, training + inference) alone improve robustness?"),
    ("E2 QShield vs noise-only", "qshield", "deployed", "cnn_noise", "deployed",
     "Does QShield add robustness beyond input-noise training?"),
    ("E2 QShield backbone vs noise-only backbone", "qshield", "backbone", "cnn_noise", "noiseoff",
     "Does training through the fusion change the backbone beyond input-noise training?"),
    ("E2 effect of input noise within QShield", "qshield", "deployed", "qshield_nonoise", "deployed",
     "Does the input noise matter for QShield (retrained without it)?"),
    ("E2 fusion without noise vs CNN", "qshield_nonoise", "deployed", "cnn", "deployed",
     "Does the fusion with the circuit prior alone (no input noise) improve robustness?"),
    ("E2 random vs constant prior", "qshield", "deployed", "qshield_constprior", "deployed",
     "Does the randomness of the prior matter in training (constant prior = its mean)?"),
    ("E2 class-0 prior vs uniform prior", "qshield", "deployed", "qshield_uniform", "deployed",
     "Does the class-specific bias of the prior matter (uniform prior)?"),
    ("E2 input-dependent vs global alpha", "qshield", "deployed", "qshield_globalalpha", "deployed",
     "Does the input-dependent fusion weight matter (one learned scalar instead of the MLP)?"),
    ("E3 adversarial training vs QShield", "cnn_at", "deployed", "qshield", "deployed",
     "How does QShield's gain compare with standard adversarial training at the same budget?"),
    ("E3 adversarial training vs CNN", "cnn_at", "deployed", "cnn", "deployed", "Calibration of the budget."),
    ("E3 QShield + AT vs AT", "qshield_at", "deployed", "cnn_at", "deployed",
     "Does hybrid training complement adversarial training?"),
    ("E6 None vs Linear", "qshield_none", "deployed", "qshield", "deployed", "Topology effect across seeds."),
    ("E6 Star vs Linear", "qshield_star", "deployed", "qshield", "deployed", "Topology effect across seeds."),
    ("E6 Full vs Linear", "qshield_full", "deployed", "qshield", "deployed", "Topology effect across seeds."),
    ("E8 configured vs noiseless circuit", "qshield", "deployed", "qshield_noiseless", "deployed",
     "Does the configured circuit noise (eta = 0.005) matter (retrained with eta = 0)?"),
    ("E8 strong vs configured circuit noise", "qshield_strongnoise", "deployed", "qshield", "deployed",
     "Does much stronger circuit noise (eta = 0.1) change robustness?"),
]


def _model_record(cfg, ds, arm, seed, label, y):
    mid = f"{arm}/seed{seed}"
    rec = {"seed": seed}
    ct = common.clean_test(cfg, ds, arm, seed) or {}
    for v in ("deployed", "backbone", "noiseoff"):
        if v in ct:
            rec[f"CA_{v}"] = ct[v]["acc_expected"]
            rec[f"CA_class0_{v}"] = ct[v]["acc_by_class"][0]
    vecs = {}
    for v in VIEWS:
        w = common.worst(cfg, ds, mid, label, v)
        if w is None:
            continue
        r = np.asarray(w["per_sample_robust"], float)
        vecs[v] = r
        rec[f"RA_{v}"] = float(r.mean() * 100)
        rec[f"RA_class0_{v}"] = float(r[y == 0].mean() * 100)
        rec[f"RA_other_{v}"] = float(r[y != 0].mean() * 100)
        if "reevaluated" in w:
            rec[f"RA_reeval_{v}"] = w["reevaluated"].get("RA_expected")
    h = common.history(cfg, ds, arm, seed)
    if h and h.get("epochs"):
        last = h["epochs"][-1]
        if "alpha_below_half_by_class" in last:
            a = last["alpha_below_half_by_class"]
            rec["alpha_below_half_class0"] = a[0]
            rec["alpha_below_half_other_max"] = max(x for x in a[1:] if x is not None)
        rec["train_seconds"] = h.get("train_seconds_total")
    return rec, vecs


def collect(cfg):
    data = {}
    for ds in common.datasets(cfg):
        y = None
        label = f"main_{common.eps_label(cfg['datasets'][ds]['eps_255'])}"
        for arm in cfg["arms"]:
            seeds = common.trained_seeds(cfg, ds, arm)
            if not seeds:
                continue
            if y is None:
                y = common.attack_set_labels(cfg, ds)
            recs, vecs = [], []
            for s in seeds:
                r, v = _model_record(cfg, ds, arm, s, label, y)
                recs.append(r)
                vecs.append(v)
            data.setdefault(ds, {"labels": y, "arms": {}})["arms"][arm] = {"records": recs, "vectors": vecs}
    return data


def _compare(arms, a, va, b, vb, y=None, subset=None):
    if a not in arms or b not in arms:
        return None
    A = {r["seed"]: v[va] for r, v in zip(arms[a]["records"], arms[a]["vectors"]) if va in v}
    B = {r["seed"]: v[vb] for r, v in zip(arms[b]["records"], arms[b]["vectors"]) if vb in v}
    if not A or not B:
        return None
    if subset is not None:
        A = {k: v[subset] for k, v in A.items()}
        B = {k: v[subset] for k, v in B.items()}
    common_seeds = sorted(set(A) & set(B))
    diffs = [(A[s].mean() - B[s].mean()) * 100 for s in common_seeds]
    res = {"seeds_A": sorted(A), "seeds_B": sorted(B), "paired_seeds": common_seeds,
           "mean_A": float(np.mean([v.mean() for v in A.values()]) * 100),
           "mean_B": float(np.mean([v.mean() for v in B.values()]) * 100),
           "hierarchical": common.hierarchical_diff(list(A.values()), list(B.values()))}
    if len(common_seeds) >= 2:
        res["paired_t"] = common.t_ci(diffs)
        res["paired_sign_flip_p"] = common.sign_flip_p(diffs)
        res["paired_diffs"] = diffs
    return res


def run(cfg):
    data = collect(cfg)
    lines = ["E1/E2/E3/E6  MODELS TRAINED FROM SCRATCH (core suite, paper budgets, 500 attack-set images)",
             "CA: clean accuracy on the full balanced test set (pass-averaged). RA: per-sample worst-case robust accuracy",
             "(selection value) of a view: deployed (as trained), backbone (ResNet-18 alone), fixed (deterministic",
             "hybrid, fixed projection, no noise), noiseoff (input noise switched off at inference).",
             "Values: mean +- SD over seeds [n seeds]. Comparisons: paired-by-seed mean with t-based 95% CI, exact",
             "sign-flip p (smallest attainable value 2/2^n), and a two-level (images x seeds) bootstrap 95% CI.", ""]
    out = {}
    for ds, d in data.items():
        y = d["labels"]
        arms = d["arms"]
        out[ds] = {"arms": {}, "comparisons": {}, "comparisons_other_classes": {}}
        lines += ["=" * 110, ds, "=" * 110]
        keys = ["CA_deployed", "RA_deployed", "RA_backbone", "RA_fixed", "RA_noiseoff", "RA_class0_deployed",
                "RA_other_deployed", "CA_class0_backbone", "alpha_below_half_class0"]
        lines.append(f"  {'arm':22s} " + " ".join(f"{k:>18s}" for k in keys))
        for arm, a in arms.items():
            summ = {}
            cells = []
            for k in keys:
                m, sd = common.mean_sd([r.get(k) for r in a["records"]])
                if m is not None and k == "alpha_below_half_class0":
                    m, sd = m * 100, sd * 100
                summ[k] = {"mean": m, "sd": sd, "n": sum(r.get(k) is not None for r in a["records"])}
                cells.append(f"{common.fmt(m)}+-{common.fmt(sd)}" if m is not None else "-")
            # seed variability versus test-sample variability of RA_deployed
            vs = [v["deployed"] for v in a["vectors"] if "deployed" in v]
            if vs:
                summ["image_se_RA_deployed"] = float(np.mean([v.std(ddof=1) / np.sqrt(len(v)) for v in vs]) * 100)
            out[ds]["arms"][arm] = {"summary": summ, "per_seed": a["records"]}
            lines.append(f"  {arm + ' [' + str(len(a['records'])) + ']':22s} " + " ".join(f"{c:>18s}" for c in cells))
        lines.append("")
        lines.append("  Seed SD versus mean image-bootstrap SE of RA_deployed (if SD >> SE, single-seed comparisons "
                     "mostly reflect training variability):")
        for arm, a in out[ds]["arms"].items():
            sd = a["summary"]["RA_deployed"]["sd"]
            se = a["summary"].get("image_se_RA_deployed")
            if sd is not None and se is not None:
                lines.append(f"    {arm:22s} seed SD {common.fmt(sd)} pp, image SE {common.fmt(se)} pp")
        lines.append("")
        lines.append(f"  {'comparison':46s} {'paired mean [t 95% CI]':>28s} {'sign-flip p':>11s} "
                     f"{'2-level bootstrap':>26s} {'seeds':>7s}")
        n_cmp = 0
        for label, a, va, b, vb, q in COMPARISONS:
            for subset_name, subset in (("all", None), ("other", y != 0)):
                res = _compare(arms, a, va, b, vb, y, subset)
                if res is None:
                    continue
                key = "comparisons" if subset_name == "all" else "comparisons_other_classes"
                out[ds][key][label] = dict(res, question=q, A=f"{a}:{va}", B=f"{b}:{vb}")
                if subset_name == "all":
                    n_cmp += 1
                tag = label if subset_name == "all" else "   ... excluding class 0"
                lines.append(f"  {tag:46s} {common.fmt_ci(res.get('paired_t')):>28s} "
                             f"{common.fmt(res.get('paired_sign_flip_p'), 3):>11s} "
                             f"{common.fmt_ci(res['hierarchical']):>26s} "
                             f"{len(res['paired_seeds'])}/{len(res['seeds_A'])}/{len(res['seeds_B'])}")
        lines.append(f"  ({n_cmp} comparisons, unadjusted; seeds column: paired/A/B)")

        # topology replication: does topology explain variance beyond seeds?
        topo = {t: arms.get(n) for t, n in (("Linear", "qshield"), ("None", "qshield_none"), ("Star", "qshield_star"),
                                            ("Full", "qshield_full"))}
        groups = {t: [r["RA_deployed"] for r in a["records"] if "RA_deployed" in r] for t, a in topo.items() if a}
        if len([g for g in groups.values() if len(g) >= 2]) >= 2:
            from scipy import stats
            g = [v for v in groups.values() if len(v) >= 2]
            F, p = stats.f_oneway(*g)
            out[ds]["topology_anova"] = {"groups": groups, "F": float(F), "p": float(p)}
            lines.append(f"  E6 one-way ANOVA of RA_deployed over topologies (seeds as replicates): F = {F:.2f}, p = {p:.3f}")
        lines.append("")

        # released checkpoints in the context of the retrained distributions
        rel = _released_values(cfg, ds)
        if rel:
            lines.append("  Released checkpoints (follow-up worst case) versus the retrained distribution of the same arm:")
            for name, (arm, val) in rel.items():
                summ = out[ds]["arms"].get(arm, {}).get("summary", {}).get("RA_deployed")
                if summ and summ["mean"] is not None:
                    z = (val - summ["mean"]) / summ["sd"] if summ["sd"] else float("nan")
                    lines.append(f"    {name:16s} RA {val:6.2f}  vs {arm} {summ['mean']:.2f} +- {summ['sd']:.2f} "
                                 f"(z = {z:+.2f})")
                    out[ds].setdefault("released_vs_retrained", {})[name] = {"released": val, "arm": arm,
                                                                           "mean": summ["mean"], "sd": summ["sd"], "z": z}
            lines.append("")

        # figure data: per arm, per seed RA (deployed and backbone)
        rows = []
        for i, (arm, a) in enumerate(arms.items()):
            for r in a["records"]:
                rows.append([arm, r["seed"], r.get("CA_deployed"), r.get("RA_deployed"), r.get("RA_backbone"),
                             r.get("RA_other_deployed")])
        common.write_dat(cfg, f"seeds_{ds}", ["arm", "seed", "CA", "RA", "RA_backbone", "RA_other"], rows)
    common.write_outputs(cfg, "E1_E2_E3_E6_seeds_and_controls", "\n".join(lines) + "\n", out)
    return out


def _released_values(cfg, ds):
    import os
    from qshield_exp import utils
    p = utils.read_json(os.path.join(cfg["paths"]["followup_results_dir"], "paired_analysis.json"))
    if not p or ds not in p:
        return {}
    ra = p[ds]["RA"]
    m = {"released CNN": ("cnn", ra.get("CNN"))}
    for t, arm in (("Linear", "qshield"), ("None", "qshield_none"), ("Star", "qshield_star"), ("Full", "qshield_full")):
        m[f"released QS-{t}"] = (arm, ra.get(f"QS-{t}-stochastic"))
    return {k: v for k, v in m.items() if v[1] is not None}
