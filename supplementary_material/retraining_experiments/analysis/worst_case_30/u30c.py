#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

import json, numpy as np
from u30 import load, EPS, E4
from labels import attack_labels
ST_QS = [["paper_APGD"], ["paper_PGD", "PGD100_EOT10"], ["APGD_EOT10", "APGD_DLR_EOT10", "PGD_MARGIN_EOT"], ["Square"],
         ["PGD100_target0_EOT10", "PGD100_alpha_EOT10", "APGDT_EOT5", "PGD200_ALPHA0_EOT_R5"], None]
ST_CNN = [["paper_APGD"], ["paper_PGD", "PGD100"], ["APGD", "APGD_DLR", "APGD_CE_R3", "PGD_MARGIN"], ["Square"], ["PGD100_target0", "APGDT", "APGDT_R3"], []]
out = {}
for ds in EPS:
    s, D = load(ds); _, y, _ = attack_labels(ds)
    o = out[ds] = {}
    for k, r in D.items():
        which, v = k.split(":")
        key = "CNN" if which == "CNN" else f"QS-{which}-{dict(deployed='stochastic',noiseoff='stochastic_noiseoff',fixeddiff='fixed_noiseoff',backbone='backbone_noiseoff')[v]}"
        P = np.array(s["clean_preds_attack_set"][key]); Am = (P == y[:, None]).mean(1) > 0.5
        assert Am.sum() == r["n_att"], (k, Am.sum(), r["n_att"])
        A = {a: np.where(Am, x, 0.0) for a, x in {**r["old"], **r["new"]}.items()}
        mn = lambda names: np.min(np.array([A[a] for a in names]), 0)
        rec = dict(n_att=int(Am.sum()), n_attacks=len(A))
        w = mn(list(A)); rec["RA30"] = w.mean()*100; rec["ASR30"] = (1 - w[Am].mean())*100
        own = [a for a in A if "@" not in a]; rec["RA_own"] = mn(own).mean()*100
        rec["RA"] = {a: x.mean()*100 for a, x in A.items()}
        rec["ASR"] = {a: (1 - x[Am].mean())*100 for a, x in A.items()}
        c0 = Am & (y == 0)
        rec["n_att0"] = int(c0.sum())
        rec["cls0_ASR"] = {a: (1 - x[c0].mean())*100 for a, x in A.items()} if c0.sum() else {}
        rec["cls0_ASR30"] = (1 - w[c0].mean())*100 if c0.sum() else None
        rec["RA30_cls0"] = w[y == 0].mean()*100; rec["RA30_other"] = w[y != 0].mean()*100
        if v == "deployed":
            st = ST_CNN if which == "CNN" else ST_QS; used, cum = [], []
            for g in st:
                if g is None and which == "CNN": cum.append(None); continue
                g = [a for a in A if a not in used] if g is None else [a for a in g if a in A]
                used += g; cum.append(mn(used).mean()*100)
            rec["stages"] = cum; rec["unassigned"] = [a for a in A if a not in used]
        o[k] = rec
        assert abs(rec["RA30"] - E4[ds]["models"][k]["RA_merged"]) < 1e-6
json.dump(out, open("u30.json", "w"), indent=1, default=float)
raw = {ds: load(ds)[0] for ds in EPS}
for ds in out:
    print("==", ds)
    for k, r in out[ds].items():
        if k.endswith("deployed"):
            pa = "APGD" if k.startswith("CNN") else "paper_APGD"
            print(f"{k:16s} RA30 {r['RA30']:.2f} ASR30 {r['ASR30']:.1f} own {r['RA_own']:.2f} st", [None if x is None else round(x,2) for x in r['stages']], r['unassigned'],
                  "c0:", {a: round(r['cls0_ASR'].get(a,-1),1) for a in ('APGD_EOT10','APGD')}, "c0w", None if r['cls0_ASR30'] is None else round(r['cls0_ASR30'],1), "n0", r['n_att0'])
            print("    ASR", {a: round(v,1) for a, v in r["ASR"].items() if a in ("APGDT_EOT5","PGD_MARGIN_EOT","PGD_MARGIN","APGDT","APGDT@fixed_noiseoff","APGDT_R3","APGDT_R3@fixeddiff","APGD_CE_R3","paper_APGD","APGD")},
                  "RA:", {a: round(v,2) for a, v in r["RA"].items() if a in ("paper_APGD","APGD","APGDT_EOT5","APGDT@fixed_noiseoff","PGD_MARGIN_EOT","APGD_EOT10","PGD_MARGIN")})
        elif k.endswith("fixeddiff"):
            print(f"   {k:16s} RA30 {r['RA30']:.2f} own {r['RA_own']:.2f} diff {r['RA_own']-r['RA30']:.2f}")
