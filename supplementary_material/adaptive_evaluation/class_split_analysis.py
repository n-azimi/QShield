#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Worst-case robust accuracy of the follow-up results split into class-0 images and images of the other
classes, with paired bootstrap confidence intervals for the difference between each QShield variant and
the CNN on the same images. Per-sample values are those of paired_analysis.py (selection value of the
worst case over all attacks); the bootstrap resamples images within each subset.

Writes <out>/CLASS_SPLIT_ANALYSIS.txt and <out>/class_split_analysis.json.
Usage:  python class_split_analysis.py [--out-dir results_adaptive]
"""

import argparse
import json
import os

import numpy as np

from paired_analysis import DATASETS, HERE, TOPOLOGIES, VARIANTS, recover_labels, robust_vector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results_adaptive"))
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    L, out = [], {}
    L.append("WORST-CASE ROBUST ACCURACY BY CLASS SUBSET (same 500 images per dataset as PAIRED_ANALYSIS.txt)")
    L.append(f"95% CIs: paired bootstrap over the images of each subset, {args.n_boot} resamples, seed 0. Values in %/pp.")
    L.append("")
    for ds in DATASETS:
        path = os.path.join(args.out_dir, "raw", f"{ds}.json")
        if not os.path.exists(path):
            continue
        s = json.load(open(path))
        y = recover_labels(s, ds)
        keys = ["CNN"] + [f"QS-{t}-{v}" for t in TOPOLOGIES for v in VARIANTS]
        r = {}
        for key in keys:
            if key not in s.get("worst_case", {}):
                continue
            mins, clean = robust_vector(s, key)
            A = (clean == y[:, None]).mean(1) > 0.5
            r[key] = np.where(A, mins, 0.0)
        out[ds] = {"n_class0": int((y == 0).sum()), "n_other": int((y != 0).sum()), "subsets": {}}
        L.append("=" * 100)
        L.append(f"{ds}: {out[ds]['n_class0']} class-0 images, {out[ds]['n_other']} other images")
        L.append("=" * 100)
        for name, mask in (("class0", y == 0), ("other", y != 0)):
            sub = {k: v[mask] for k, v in r.items()}
            idx = rng.integers(0, int(mask.sum()), size=(args.n_boot, int(mask.sum())))
            res = {"RA": {k: float(v.mean() * 100) for k, v in sub.items()}, "diff_vs_CNN": {}}
            L.append(f"[{name}]  RA: " + ", ".join(f"{k}={res['RA'][k]:.2f}" for k in sub if k == "CNN" or k.endswith("-stochastic")))
            for v in VARIANTS:
                dd = []
                cells = []
                for t in TOPOLOGIES:
                    k = f"QS-{t}-{v}"
                    if k not in sub:
                        continue
                    d = sub[k] - sub["CNN"]
                    dd.append(d)
                    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                    res["diff_vs_CNN"][k] = [float(d.mean() * 100), float(lo * 100), float(hi * 100)]
                    cells.append(f"{t}: {d.mean() * 100:+6.2f} [{lo * 100:+6.2f},{hi * 100:+6.2f}]")
                if dd:
                    d = np.mean(dd, axis=0)
                    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                    res["diff_vs_CNN"][f"mean-{v}"] = [float(d.mean() * 100), float(lo * 100), float(hi * 100)]
                    cells.append(f"mean: {d.mean() * 100:+6.2f} [{lo * 100:+6.2f},{hi * 100:+6.2f}]")
                L.append(f"  {v:20s} - CNN  " + "  ".join(cells))
            out[ds]["subsets"][name] = res
        L.append("")
    open(os.path.join(args.out_dir, "CLASS_SPLIT_ANALYSIS.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(args.out_dir, "class_split_analysis.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
