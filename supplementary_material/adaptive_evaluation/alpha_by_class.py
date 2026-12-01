#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Fusion coefficient alpha and clean predictions per true class, for the released QShield checkpoints.

For every image of the class-balanced test set (same seeded subset as run_experiments.py), the deployed model
(random projection, input noise) is evaluated in `--passes` independent forward passes with the closed-form
branch (verified against PennyLane in results_verification, section [2]). Recorded per image: alpha of every pass,
the deployed prediction of every pass, and the prediction of the checkpoint's backbone alone (deterministic,
without input noise). Per class, the script reports the mean alpha, the fraction of (image, pass) pairs with
alpha < 0.5, and the clean accuracy of the deployed model and of its backbone alone.

Writes <out>/ALPHA_BY_CLASS.txt and <out>/alpha_by_class.json.
Usage:  python alpha_by_class.py [--out-dir results_adaptive] [--passes 10]
"""

import argparse
import json
import os

import numpy as np
import torch

import config
import data
import qshield_fast as qf

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def evaluate(model, X, bs, passes=1):
    alphas, preds = [], []
    for _ in range(passes):
        a, p = [], []
        for i in range(0, len(X), bs):
            out = model(X[i:i + bs])
            p.append(out.argmax(1).cpu())
            if model.last_alpha is not None and model.mode != "backbone":
                a.append(model.last_alpha.cpu())
        preds.append(torch.cat(p))
        if a:
            alphas.append(torch.cat(a))
    return (torch.stack(alphas).numpy() if alphas else None), torch.stack(preds).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results_adaptive"))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--qshield-repo", default=os.path.join(HERE, "third_party", "QShield"))
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    qtk = qf.import_qnn_toolkit(args.qshield_repo)
    out, L = {"passes": args.passes, "seed": args.seed, "device": str(device)}, []
    L.append(f"ALPHA AND CLEAN PREDICTIONS BY TRUE CLASS (class-balanced test set, {args.passes} passes, seed {args.seed})")
    L.append("alpha<0.5: fraction of (image, pass) pairs; acc_deployed: mean over passes; acc_backbone: backbone alone, no input noise")
    L.append("")
    for ds in config.DATASETS:
        X_all, y_all = data.load_test_set(ds, args.data_dir)
        bal = data.balanced_indices(y_all, args.seed)
        X, y = X_all[bal].to(device), y_all[bal].numpy()
        K = config.DATASETS[ds]["n_classes"]
        out[ds] = {"n": int(len(y)), "per_class_n": [int((y == k).sum()) for k in range(K)], "models": {}}
        L.append("=" * 100)
        L.append(f"{ds}: {len(y)} images, {K} classes")
        for t in config.TOPOLOGIES:
            qnn = qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "qnn", t)), device, qtk)
            alpha, pred = evaluate(qf.FastQShield(qnn, "stochastic"), X, args.batch_size, args.passes)
            _, pred_bb = evaluate(qf.FastQShield(qnn, "backbone", input_noise=False), X, args.batch_size)
            rec = {"alpha_mean": [], "alpha_below_half": [], "acc_deployed": [], "acc_backbone": []}
            for k in range(K):
                m = y == k
                rec["alpha_mean"].append(float(alpha[:, m].mean()))
                rec["alpha_below_half"].append(float((alpha[:, m] < 0.5).mean()))
                rec["acc_deployed"].append(float((pred[:, m] == k).mean() * 100))
                rec["acc_backbone"].append(float((pred_bb[0, m] == k).mean() * 100))
            rec["acc_deployed_all"] = float((pred == y[None]).mean() * 100)
            rec["acc_backbone_all"] = float((pred_bb[0] == y).mean() * 100)
            rec["alpha_below_half_all"] = float((alpha < 0.5).mean())
            out[ds]["models"][t] = rec
            L.append(f"  QShield-{t}: acc deployed {rec['acc_deployed_all']:.2f}, backbone {rec['acc_backbone_all']:.2f}, "
                     f"alpha<0.5 overall {rec['alpha_below_half_all']:.4f}")
            for key in ("alpha_below_half", "alpha_mean", "acc_deployed", "acc_backbone"):
                L.append(f"    {key:17s} " + " ".join(f"{v:7.3f}" if key.startswith("alpha") else f"{v:7.2f}" for v in rec[key]))
        L.append("")
    open(os.path.join(args.out_dir, "ALPHA_BY_CLASS.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(args.out_dir, "alpha_by_class.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
