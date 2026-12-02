#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

import numpy as np
from u30 import load, EPS
from labels import attack_labels
core_h = ["APGD_EOT10","APGD_DLR_EOT10","PGD100_EOT10","PGD100_target0_EOT10","APGD@fixed_noiseoff","APGD_DLR@fixed_noiseoff","APGDT@fixed_noiseoff","APGD@backbone_noiseoff","APGD_DLR@backbone_noiseoff","APGDT@backbone_noiseoff","PGD100@backbone_noiseoff","PGD100_target0@backbone_noiseoff"]
sw_h = ["APGD_EOT10","APGD@fixed_noiseoff","APGDT@fixed_noiseoff","APGD@backbone_noiseoff","APGDT@backbone_noiseoff"]
gc, gs = [], []
for ds in EPS:
    s, D = load(ds); _, y, _ = attack_labels(ds)
    for t in ["CNN","None","Linear","Star","Full"]:
        k = "CNN" if t == "CNN" else f"QS-{t}-stochastic"
        r = D[f"{t}:deployed"]; P = np.array(s["clean_preds_attack_set"][k]); Am = (P == y[:, None]).mean(1) > .5
        A = {a: np.where(Am, x, 0) for a, x in {**r["old"], **r["new"]}.items()}
        m = lambda L: np.min([A[a] for a in L], 0).mean()*100
        full = m(list(A)); c = m(["APGD","APGD_DLR","APGDT"] if t=="CNN" else core_h); w = m(["APGD","APGDT"] if t=="CNN" else sw_h)
        gc.append(c-full); gs.append(w-full); print(ds, t, round(full,2), round(c-full,2), round(w-full,2))
print("max gap core", max(gc), "sweep", max(gs))
