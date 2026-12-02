#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Cumulative worst-case robust accuracy as the attack suite of the follow-up evaluation grows.

Per-sample values and the attacked set are those of paired_analysis.py. Stages, each adding attacks to the
previous ones (deployed QShield models; the CNN's counterparts in brackets):
  1 10-step APGD, as in the standard evaluation   [10-step APGD, per sample from results_cnn_10step]
  2 + 10-step PGD and PGD-100 with EOT 10          [10-step PGD (results_cnn_10step) and PGD-100]
  3 + APGD-CE and APGD-DLR, 100 steps, EOT 10      [APGD-CE, APGD-DLR]
  4 + Square, 5,000 queries                        [Square]
  5 + targeted and fusion attacks: PGD-100 to class 0 and through alpha, EOT 10   [PGD-100 to class 0, APGD-T]
  6 + transfer from the fixed-projection and backbone-only variants and from the CNN   [none]
The last stage equals the per-sample worst case over all attacks reported in PAIRED_ANALYSIS.txt.

The CNN's 10-step attacks are read per sample from results_cnn_10step (cnn_tenstep_persample.py), so the CNN's
curve is a cumulative per-sample worst case from the first stage on, like the QShield curves.

Writes <out>/ATTACK_SUITE_ANALYSIS.txt and <out>/attack_suite_analysis.json.
Usage:  python attack_suite_analysis.py [--out-dir results_adaptive]
"""

import argparse
import json
import os

import numpy as np

from paired_analysis import DATASETS, HERE, TOPOLOGIES, recover_labels

STAGES = ["10-step APGD", "+ PGD (10, 100 steps)", "+ APGD-CE, APGD-DLR", "+ Square", "+ targeted, fusion", "+ transfer"]
QS_STAGES = [["paper_APGD"], ["paper_PGD", "PGD100_EOT10"], ["APGD_EOT10", "APGD_DLR_EOT10"], ["Square"],
             ["PGD100_target0_EOT10", "PGD100_alpha_EOT10"], "transfer"]
CNN_STAGES = [["paper_APGD"], ["paper_PGD", "PGD100"], ["APGD", "APGD_DLR"], ["Square"], ["PGD100_target0", "APGDT"], []]
CNN_TENSTEP = ("paper_APGD", "paper_PGD")  # per sample in results_cnn_10step, not stored by the follow-up run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results_adaptive"))
    ap.add_argument("--default-dir", default=os.path.join(HERE, "results_verification"))
    ap.add_argument("--cnn10-dir", default=os.path.join(HERE, "results_cnn_10step"))
    args = ap.parse_args()
    out, L = {"stages": STAGES}, []
    L.append("CUMULATIVE WORST-CASE ROBUST ACCURACY (%) AS ATTACKS ARE ADDED (same 500 images per dataset)")
    L.append("Stages: " + " | ".join(STAGES))
    L.append("")
    for ds in DATASETS:
        s = json.load(open(os.path.join(args.out_dir, "raw", f"{ds}.json")))
        d = json.load(open(os.path.join(args.default_dir, "raw", f"{ds}.json")))
        c10 = json.load(open(os.path.join(args.cnn10_dir, "raw", f"{ds}.json")))
        assert d["setup"]["attack_set_indices_head"] == s["setup"]["attack_set_indices_head"]
        assert c10["attack_set_indices_head"] == s["setup"]["attack_set_indices_head"]
        assert c10["checks"]["clean_preds_match_followup"], ds
        y = recover_labels(s, ds)
        out[ds] = {}
        L.append(f"{ds}")
        for key in ["CNN"] + [f"QS-{t}-stochastic" for t in TOPOLOGIES]:
            att = dict(s["attacks"][key])
            if key == "CNN":
                att.update({n: c10["attacks"]["CNN"][n] for n in CNN_TENSTEP})
            A = (np.array(s["clean_preds_attack_set"][key]) == y[:, None]).mean(1) > 0.5
            stages = CNN_STAGES if key == "CNN" else QS_STAGES
            names_all = s["worst_case"][key]["all_attacks"]["attacks"]
            cur, ra, used = None, [], []
            for st in stages:
                names = [n for n in names_all if "@" in n] if st == "transfer" else st
                for n in names:
                    v = np.array(att[n]["per_sample_adv_correct"])
                    cur = v if cur is None else np.minimum(cur, v)
                used += names
                ra.append(float(np.where(A, cur, 0.0).mean() * 100))
            extra = CNN_TENSTEP if key == "CNN" else ()
            assert sorted(n for n in used if n not in extra) == sorted(names_all), (key, set(names_all) ^ set(used))
            out[ds][key] = ra
            L.append(f"  {key:22s} " + " ".join(f"{v:7.2f}" for v in ra))
        L.append("")
    open(os.path.join(args.out_dir, "ATTACK_SUITE_ANALYSIS.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(args.out_dir, "attack_suite_analysis.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
