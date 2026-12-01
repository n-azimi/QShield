#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
E7: training dynamics of the hybrid arms (logged at the end of every epoch on a fixed probe set of the test set).

Addresses the question: when does the backbone hand class 0 over to the
prior (backbone class-0 accuracy, share of alpha < 0.5 on class-0 images), and does a robustness difference
between the hybrid backbone and the CNN appear early in training (PGD probe, seeds listed in
training.dynamics_robust_probe)?
"""

import numpy as np

from . import common

ARMS = ["cnn", "cnn_noise", "qshield", "qshield_nonoise", "qshield_constprior", "qshield_uniform",
        "qshield_globalalpha", "cnn_at", "qshield_at", "qshield_none", "qshield_star", "qshield_full",
        "qshield_noiseless", "qshield_strongnoise"]


def run(cfg):
    lines = ["E7  TRAINING DYNAMICS (probe set; mean over seeds per epoch)",
             "pgd_RA_* rows come only from the seeds in training.dynamics_robust_probe.seeds (default: seed 0, 200 images).", ""]
    out = {}
    for ds in common.datasets(cfg):
        out[ds] = {}
        rows = []
        for arm in ARMS:
            seeds = common.trained_seeds(cfg, ds, arm)
            hs = [common.history(cfg, ds, arm, s) for s in seeds]
            hs = [h for h in hs if h and h.get("epochs")]
            if not hs:
                continue
            E = min(len(h["epochs"]) for h in hs)
            series = {}
            pgd_keys = sorted({k for h in hs for ep in h["epochs"] for k in ep if k.startswith("pgd") and "_RA_" in k})
            alias = {k: "pgd_RA_" + k.split("_RA_")[1] for k in pgd_keys}
            for k in ["train_loss", "train_acc", "acc_deployed", "acc_backbone"] + pgd_keys:
                vals = [[h["epochs"][e].get(k) for h in hs] for e in range(E)]
                series[alias.get(k, k)] = [float(np.mean([v for v in row if v is not None]))
                                           if any(v is not None for v in row) else None for row in vals]
            for k, src in (("backbone_acc_class0", "acc_by_class_backbone"), ("alpha_below_half_class0", "alpha_below_half_by_class")):
                vals = [[h["epochs"][e][src][0] for h in hs if src in h["epochs"][e]] for e in range(E)]
                series[k] = [float(np.mean(v)) if v else None for v in vals]
            vals = [[max(x for x in h["epochs"][e]["alpha_below_half_by_class"][1:] if x is not None)
                     for h in hs if "alpha_below_half_by_class" in h["epochs"][e]] for e in range(E)]
            series["alpha_below_half_other_max"] = [float(np.mean(v)) if v else None for v in vals]
            out[ds][arm] = {"seeds": seeds, "series": series}
            lines.append(f"{ds} {arm} (seeds {seeds})")
            for k, v in series.items():
                if any(x is not None for x in v):
                    lines.append(f"  {k:28s} " + " ".join(common.fmt(x, 2 if 'alpha' not in k else 3) for x in v))
            for e in range(E):
                rows.append([arm, e + 1] + [series.get(k, [None] * E)[e] for k in ("train_loss", "acc_deployed", "acc_backbone",
                                                                   "backbone_acc_class0", "alpha_below_half_class0",
                                                                   "pgd_RA_deployed", "pgd_RA_backbone")])
        if rows:
            common.write_dat(cfg, f"dynamics_{ds}", ["arm", "epoch", "train_loss", "acc", "acc_backbone",
                                                    "backbone_acc_class0", "alpha_lt_half_class0", "pgd_RA",
                                                    "pgd_RA_backbone"], rows)
        lines.append("")
    common.write_outputs(cfg, "E7_training_dynamics", "\n".join(lines) + "\n", out)
    return out
