#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Consistency check for a follow-up results folder: in a fresh process, re-evaluate every saved adversarial
example of the deterministic models (CNN, fixed_noiseoff, backbone_noiseoff) and compare the predictions
with the stored per-sample results. Any mismatch means the evaluation depended on hidden state (for
example BatchNorm in training mode). Also checks that every adversarial example lies in the eps-ball.

Usage:  python tests/check_saved_adversarials.py --out-dir results_adaptive --datasets MNIST
"""

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import attacks as atk  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import qshield_fast as qf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(config.DATASETS))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--qshield-repo", default=os.path.join(HERE, "third_party", "QShield"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    qtk = qf.import_qnn_toolkit(args.qshield_repo)
    failures = 0
    for ds in args.datasets:
        path = os.path.join(args.out_dir, "raw", f"{ds}.json")
        if not os.path.exists(path):
            continue
        s = json.load(open(path))
        X_all, y_all = data.load_test_set(ds, args.data_dir)
        bal = data.balanced_indices(y_all, s["setup"]["seed"])
        att = data.stratified_sample(bal, y_all, s["setup"]["n_attack"], s["setup"]["seed"])
        Xa, ya = X_all[att].to(dev), y_all[att].to(dev)
        eps = config.DATASETS[ds]["eps"]
        models = {"CNN": qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "cnn")), dev, qtk)}
        for t in s.get("metadata", {}):
            qnn = qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "qnn", t)), dev, qtk)
            models[f"QS-{t}-fixed_noiseoff"] = qf.FastQShield(qnn, "fixed", fixed_seed=s["setup"]["seed"] + 1000,
                                                              input_noise=False)
            models[f"QS-{t}-backbone_noiseoff"] = qf.FastQShield(qnn, "backbone", input_noise=False)
        checked = 0
        for key, attacks in s.get("attacks", {}).items():
            if key not in models:
                continue
            for name, r in attacks.items():
                if "@" in name or "per_sample_adv_correct" not in r:
                    continue
                adv = torch.load(os.path.join(args.out_dir, "adv", ds, f"{key}__{name}.pt"), map_location=dev)
                ok = (atk.predictions(models[key], adv, 1, 64)[:, 0] == ya).float()
                stored = torch.tensor(r["per_sample_adv_correct"], device=dev)
                mismatch = int((ok != stored).sum())
                linf = (adv - Xa).abs().max().item()
                if mismatch or linf > eps + 1e-6:
                    failures += 1
                    print(f"FAIL {ds} {key} {name}: {mismatch} mismatching samples, max L_inf {linf:.6f} (eps {eps:.6f})")
                checked += 1
        print(f"{ds}: {checked} saved attacks re-evaluated")
    print("ALL CONSISTENT" if failures == 0 else f"{failures} FAILURES")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
