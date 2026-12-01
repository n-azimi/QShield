#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

import json, numpy as np
from u30 import load, EPS
from labels import attack_labels
base = ["paper_APGD","paper_PGD","PGD100_EOT10","APGD_EOT10","APGD_DLR_EOT10","PGD_MARGIN_EOT","Square"]
for ds in EPS:
    s, D = load(ds); _, y, _ = attack_labels(ds)
    for t in ["None","Linear","Star","Full"]:
        r = D[f"{t}:deployed"]; P = np.array(s["clean_preds_attack_set"][f"QS-{t}-stochastic"]); Am = (P == y[:, None]).mean(1) > .5
        A = {a: np.where(Am, x, 0) for a, x in {**r["old"], **r["new"]}.items()}
        m = lambda L: np.min([A[a] for a in L], 0).mean()*100
        b = m(base); f = m(base+["PGD100_target0_EOT10","PGD100_alpha_EOT10","PGD200_ALPHA0_EOT_R5"]); tt = m(base+["APGDT_EOT5"])
        restarts = [a for a in A if "_R3" in a]; others = [a for a in A if a not in restarts]
        print(ds, t, f"fusion-only drop {b-f:.2f}  APGDT_EOT5-only drop {b-tt:.2f}  restarts-out raise {m(others)-m(list(A)):.2f}")
