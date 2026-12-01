#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

import json, os, numpy as np
# experiments root: the folder that contains retraining_experiments/ and adaptive_evaluation/
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
E4 = json.load(open(f"{R}/retraining_experiments/results/analysis/E4_attack_strength.json"))
EPS = {"MNIST": 32, "OrganAMNIST": 8, "CIFAR10": 2}
MAP = {"deployed": "stochastic", "noiseoff": "stochastic_noiseoff", "fixeddiff": "fixed_noiseoff", "backbone": "backbone_noiseoff"}
def load(ds):
    s = json.load(open(f"{R}/adaptive_evaluation/results_adaptive/raw/{ds}.json"))
    D = {}
    for which in ["CNN", "None", "Linear", "Star", "Full"]:
        mid = "CNN" if which == "CNN" else f"QS-{which}"
        for v in (["deployed"] if which == "CNN" else list(MAP)):
            key = "CNN" if which == "CNN" else f"QS-{which}-{MAP[v]}"
            att = s["attacks"][key]; names = s["worst_case"][key]["all_attacks"]["attacks"]
            old = {n: np.array(att[n]["per_sample_adv_correct"], float) for n in names}
            d = f"{R}/retraining_experiments/results/{ds}/eval/released/{mid}/strengthen_eps{EPS[ds]}/attacks/{v}"
            new = {f[:-5]: np.array(json.load(open(os.path.join(d, f)))["per_sample_adv_correct"], float)
                   for f in sorted(os.listdir(d)) if f.endswith(".json")} if os.path.isdir(d) else {}
            if which == "CNN":
                # the benchmark's 10-step attacks on the CNN, per sample (adaptive_evaluation/cnn_tenstep_persample.py)
                c10 = json.load(open(f"{R}/adaptive_evaluation/results_cnn_10step/raw/{ds}.json"))["attacks"]["CNN"]
                new.update({n: np.array(c10[n]["per_sample_adv_correct"], float) for n in ("paper_APGD", "paper_PGD")})
            D[f"{which}:{v}"] = dict(old=old, new=new, n_att=att[names[0]]["n_attacked"], raw=att)
    return s, D
if __name__ == "__main__":
    for ds in EPS:
        s, D = load(ds)
        for k, r in D.items():
            mo = np.min(np.array(list(r["old"].values())), 0).mean() * 100
            allv = list(r["old"].values()) + list(r["new"].values())
            mm = np.min(np.array(allv), 0).mean() * 100
            e = E4[ds]["models"][k]
            print(ds, k, f"{mo:.2f} vs {e['RA_old']:.2f} | {mm:.2f} vs {e['RA_merged']:.2f}", len(r["old"]), len(r["new"]))
