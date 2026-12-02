#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""E0 summary: do the released checkpoints reproduce the reported clean accuracies?"""

from qshield_exp import utils

from . import common


def run(cfg):
    lines = ["E0  PROVENANCE OF THE RELEASED CHECKPOINTS",
             "Clean accuracy (%) of each released checkpoint on the full test set, on the seeded balanced subset, over",
             "random class-balanced subsets (the paper's unseeded procedure), and the range attainable on ANY balanced",
             "subset (exact bounds from the per-class error counts; majority prediction for randomized models).",
             "A reported value outside the attainable range cannot have been measured with this checkpoint on a",
             "class-balanced subset of the test set. Comparisons allow for rounding to two decimals. The attainable",
             "range uses majority predictions and is not comparable with pass-averaged accuracies of randomized",
             "models (marked n/a). For CIFAR-10 the balanced subset is the full test set, so all ranges have zero width.", ""]
    out = {}
    for ds in common.datasets(cfg):
        p = utils.read_json(common.results(cfg, ds, "provenance", "provenance.json"))
        if p is None:
            continue
        out[ds] = p
        lines.append(f"{ds} (balanced subset: {p['per_class_balanced_size']} per class)")
        lines.append(f"  {'model':8s} {'reported':>8s} {'full':>7s} {'bal.s0':>7s} {'subsets 95%':>16s} "
                     f"{'attainable':>16s} {'in range':>8s} {'in 95%':>7s}")
        for w, r in p["models"].items():
            if "error" in r:
                lines.append(f"  {w:8s} not available")
                continue
            s = r["acc_random_balanced_subsets"]
            a = r["attainable_range_any_balanced_subset"]
            sub = "[%.2f, %.2f]" % (s["p2.5"], s["p97.5"])
            att = "[%.2f, %.2f]" % (a[0], a[1])
            rep = r.get("reported")
            tol = 0.006   # reported values are rounded to two decimals
            in_range = "-" if rep is None else ("n/a" if r["stochastic"] else str(a[0] - tol <= rep <= a[1] + tol))
            in_95 = "-" if rep is None else str(s["p2.5"] - tol <= rep <= s["p97.5"] + tol)
            r["reported_within_attainable_range"] = in_range
            r["reported_within_95pct_of_random_subsets"] = in_95
            lines.append("  %-8s %8s %7.2f %7.2f %16s %16s %8s %7s" % (
                w, common.fmt(rep), r["acc_full_test"], r["acc_balanced_seed0"], sub, att, in_range, in_95))
        lines.append("")
    common.write_outputs(cfg, "E0_provenance", "\n".join(lines) + "\n", out)
    return out
