#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Paired analysis of the follow-up results: worst-case robust accuracy per variant, and paired bootstrap
confidence intervals for the differences between variants on the same attacked images.

Per-sample worst-case robust correctness of a model: 0 if the sample is outside its attack set A,
otherwise the minimum over all its attacks of the fraction of correct adversarial passes (the selection
value of section [9]; for deterministic models it equals the re-evaluated value, for the stochastic
models it is at most 0.6 percentage points below it, see ASR_at_selection in the report).

Writes <out>/PAIRED_ANALYSIS.txt and <out>/paired_analysis.json.
Usage:  python paired_analysis.py [--out-dir results_adaptive]
"""

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOPOLOGIES = ["None", "Linear", "Star", "Full"]
DATASETS = ["MNIST", "OrganAMNIST", "CIFAR10"]
VARIANTS = ["backbone_noiseoff", "fixed_noiseoff", "stochastic_noiseoff", "stochastic"]


def robust_vector(s, key, direct_only=False):
    attacks = s["worst_case"][key]["all_attacks"]["attacks"]
    if direct_only:
        attacks = [n for n in attacks if "@" not in n]
    clean = np.array(s["clean_preds_attack_set"][key])
    M = np.array([s["attacks"][key][n]["per_sample_adv_correct"] for n in attacks])
    return M.min(0), clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results_adaptive"))
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    L, out = [], {}
    L.append("PAIRED ANALYSIS OF THE FOLLOW-UP RESULTS (worst case over all attacks, same 500 images per dataset)")
    L.append(f"95% CIs: paired bootstrap over images, {args.n_boot} resamples, seed 0. Values in percentage points.")
    L.append("RA = worst-case robust accuracy over all 500 images (selection value; see module docstring).")
    L.append("RA_direct = the same, over the attacks run on the model itself (no transferred adversarial examples).")
    L.append("")
    for ds in DATASETS:
        path = os.path.join(args.out_dir, "raw", f"{ds}.json")
        if not os.path.exists(path):
            continue
        s = json.load(open(path))
        y = recover_labels(s, ds)
        idx = rng.integers(0, len(y), size=(args.n_boot, len(y)))
        r, r_direct = {}, {}
        for key in ["CNN"] + [f"QS-{t}-{v}" for t in TOPOLOGIES for v in VARIANTS]:
            if key not in s.get("worst_case", {}):
                continue
            mins, clean = robust_vector(s, key)
            A = (clean == y[:, None]).mean(1) > 0.5
            r[key] = np.where(A, mins, 0.0)
            r_direct[key] = np.where(A, robust_vector(s, key, direct_only=True)[0], 0.0)
        ci = {k: [float(np.percentile(v[idx].mean(1), q) * 100) for q in (2.5, 97.5)] for k, v in r.items()}
        A0 = {k: float(((np.array(s["clean_preds_attack_set"][k]) == y[:, None]).mean(1) > 0.5)[y == 0].mean() * 100)
              for k in r}
        out[ds] = {"RA": {k: float(v.mean() * 100) for k, v in r.items()}, "RA_ci": ci,
                   "RA_direct_attacks_only": {k: float(v.mean() * 100) for k, v in r_direct.items()},
                   "RA_class0": {k: float(v[y == 0].mean() * 100) for k, v in r.items()},
                   "RA_other": {k: float(v[y != 0].mean() * 100) for k, v in r.items()},
                   "clean_acc_class0_attack_set": A0,
                   "RA_reevaluated": {k: s["worst_case"][k]["all_attacks"]["RA_expected"] for k in r},
                   "clean_acc_balanced_test": {k: s["clean"][k]["acc_expected"] for k in r},
                   "diffs": {}}

        def diff(a, b):
            d = r[a] - r[b]
            boots = d[idx].mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            return float(d.mean() * 100), float(lo * 100), float(hi * 100)

        L.append("=" * 100)
        L.append(f"{ds}")
        L.append("=" * 100)
        L.append(f"{'model':30s} {'clean_acc':>9s} {'RA_worst':>9s} {'95% CI':>16s} {'RA_reeval':>9s} "
                 f"{'RA_direct':>9s} {'RA_cls0':>8s} {'RA_other':>8s} {'CA_cls0_att':>11s}")
        for k in r:
            lo, hi = ci[k]
            L.append(f"{k:30s} {out[ds]['clean_acc_balanced_test'][k]:9.2f} {out[ds]['RA'][k]:9.2f} "
                     f"{f'[{lo:.2f}, {hi:.2f}]':>16s} {out[ds]['RA_reevaluated'][k]:9.2f} "
                     f"{out[ds]['RA_direct_attacks_only'][k]:9.2f} "
                     f"{out[ds]['RA_class0'][k]:8.2f} {out[ds]['RA_other'][k]:8.2f} {A0[k]:11.2f}")
        L.append("")
        comps = [("total: deployed QShield - CNN", "stochastic", "CNN"),
                 ("backbone training: backbone - CNN", "backbone_noiseoff", "CNN"),
                 ("fusion, fixed projection: fixed - backbone", "fixed_noiseoff", "backbone_noiseoff"),
                 ("random projection: stochastic_noiseoff - fixed", "stochastic_noiseoff", "fixed_noiseoff"),
                 ("input noise: stochastic - stochastic_noiseoff", "stochastic", "stochastic_noiseoff")]
        L.append(f"{'comparison':48s} " + " ".join(f"{t:>24s}" for t in TOPOLOGIES) + f" {'mean of topologies':>24s}")
        for label, a, b in comps:
            cells, dd = [], []
            for t in TOPOLOGIES:
                ka = f"QS-{t}-{a}"
                kb = b if b == "CNN" else f"QS-{t}-{b}"
                if ka in r and kb in r:
                    m, lo, hi = diff(ka, kb)
                    out[ds]["diffs"][f"{t}:{label}"] = [m, lo, hi]
                    cells.append(f"{m:+6.2f} [{lo:+6.2f},{hi:+6.2f}]")
                    dd.append(r[ka] - r[kb])
                else:
                    cells.append(f"{'-':>24s}")
            if dd:
                d = np.mean(dd, axis=0)
                boots = d[idx].mean(1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                out[ds]["diffs"][f"mean:{label}"] = [float(d.mean() * 100), float(lo * 100), float(hi * 100)]
                cells.append(f"{d.mean() * 100:+6.2f} [{lo * 100:+6.2f},{hi * 100:+6.2f}]")
            L.append(f"{label:48s} " + " ".join(f"{c:>24s}" for c in cells))
        L.append("")
    open(os.path.join(args.out_dir, "PAIRED_ANALYSIS.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(args.out_dir, "paired_analysis.json"), "w"), indent=1)
    print("\n".join(L))


LABELS_JSON = os.path.join(HERE, "..", "retraining_experiments", "analysis", "worst_case_30", "attack_set_labels.json")


def recover_labels(s, ds_name):
    """Labels of the attack set, redrawn with the run's seed and checked against the stored indices.

    Without torch or the downloaded test sets, the labels are read from the shipped attack_set_labels.json,
    which stores the same 500 test indices and labels per dataset (checked against the stored indices)."""
    import sys
    sys.path.insert(0, HERE)
    try:
        import data
        X_all, y_all = data.load_test_set(ds_name, os.path.join(HERE, "data"))
    except (ImportError, OSError, RuntimeError) as e:
        if not os.path.exists(LABELS_JSON):
            raise
        print(f"recover_labels: test set not loadable ({type(e).__name__}); using {os.path.basename(LABELS_JSON)}")
        d = json.load(open(LABELS_JSON))[ds_name]
        assert d["test_indices"][:10] == s["setup"]["attack_set_indices_head"], "attack set differs from the run"
        assert len(d["labels"]) == s["setup"]["n_attack"]
        return np.array(d["labels"])
    bal = data.balanced_indices(y_all, s["setup"]["seed"])
    att = data.stratified_sample(bal, y_all, s["setup"]["n_attack"], s["setup"]["seed"])
    y = y_all[att].numpy()
    assert [int(i) for i in att[:10]] == s["setup"]["attack_set_indices_head"], "attack set differs from the run"
    return y


if __name__ == "__main__":
    main()
