#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
How much randomness does each source inject into QShield's clean predictions?

For every released QShield checkpoint and every image of the class-balanced test set, the model is evaluated
in `--passes` independent forward passes in three forms (closed-form branch, verified in results_verification [2]):
  deployed      random projection at every call and Gaussian input noise (sigma = 0.01)
  branch_only   random projection at every call, no input noise   -> randomness of the quantum branch alone
  noise_only    one fixed projection, with input noise            -> randomness of the input noise alone
Per form, per class group (class 0 / other classes):
  flip      fraction of images whose predicted class is not the same in all passes
  tv_pass   mean total-variation distance between the fused distributions of consecutive passes
For the deployed form, additionally:
  tv_fuse   mean total-variation distance between the fused distribution and the backbone distribution of the
            same pass (how far the fusion moves the prediction away from the backbone)
  alpha_lt  fraction of (image, pass) pairs with alpha below 0.1, 0.5, and 0.9

Writes <out>/BRANCH_STOCHASTICITY.txt and <out>/branch_stochasticity.json.
Usage:  python branch_stochasticity.py [--out-dir results_adaptive] [--passes 10]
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
FORMS = {"deployed": ("stochastic", None), "branch_only": ("stochastic", False), "noise_only": ("fixed", None)}
THRESHOLDS = (0.1, 0.5, 0.9)


@torch.no_grad()
def run(model, X, bs, passes):
    ph, pc, al = [], [], []
    for _ in range(passes):
        h, c, a = [], [], []
        for i in range(0, len(X), bs):
            out = model(X[i:i + bs])
            h.append(out.exp().cpu())
            c.append(model.last_classical.exp().cpu())
            a.append(model.last_alpha.cpu())
        ph.append(torch.cat(h)), pc.append(torch.cat(c)), al.append(torch.cat(a))
    return torch.stack(ph).numpy(), torch.stack(pc).numpy(), torch.stack(al).numpy()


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
    out = {"passes": args.passes, "seed": args.seed, "thresholds": THRESHOLDS}
    L = [f"OUTPUT RANDOMNESS BY SOURCE (class-balanced test set, {args.passes} passes, seed {args.seed})",
         "flip: share of images with a prediction change across passes; tv_pass: mean TV between consecutive passes;",
         "tv_fuse: mean TV(fused, backbone) of the deployed model; alpha<t: share of (image, pass) pairs", ""]
    for ds in config.DATASETS:
        X_all, y_all = data.load_test_set(ds, args.data_dir)
        bal = data.balanced_indices(y_all, args.seed)
        X, y = X_all[bal].to(device), y_all[bal].numpy()
        groups = {"class0": y == 0, "other": y != 0, "all": np.ones_like(y, dtype=bool)}
        out[ds] = {}
        L.append("=" * 100)
        L.append(f"{ds}: {len(y)} images")
        for t in config.TOPOLOGIES:
            qnn = qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "qnn", t)), device, qtk)
            rec = {}
            for form, (mode, noise) in FORMS.items():
                model = qf.FastQShield(qnn, mode, fixed_seed=args.seed + 1000, input_noise=noise)
                ph, pc, al = run(model, X, args.batch_size, args.passes)
                pred = ph.argmax(2)
                flip = (pred != pred[:1]).any(0)
                tvp = 0.5 * np.abs(ph[1:] - ph[:-1]).sum(2).mean(0)
                r = {g: {"flip": float(flip[m].mean() * 100), "tv_pass": float(tvp[m].mean())} for g, m in groups.items()}
                if form == "deployed":
                    tvf = 0.5 * np.abs(ph - pc).sum(2).mean(0)
                    for g, m in groups.items():
                        r[g]["tv_fuse"] = float(tvf[m].mean())
                        r[g]["alpha_lt"] = {str(th): float((al[:, m] < th).mean() * 100) for th in THRESHOLDS}
                rec[form] = r
            out[ds][t] = rec
            L.append(f"  QShield-{t}")
            for form, r in rec.items():
                cells = []
                for g in ("class0", "other", "all"):
                    s = f"{g}: flip {r[g]['flip']:6.2f}% tv_pass {r[g]['tv_pass']:.4f}"
                    if "tv_fuse" in r[g]:
                        s += f" tv_fuse {r[g]['tv_fuse']:.4f} alpha<" + "/".join(f"{v:.1f}" for v in r[g]["alpha_lt"].values())
                    cells.append(s)
                L.append(f"    {form:12s} " + " | ".join(cells))
        L.append("")
    open(os.path.join(args.out_dir, "BRANCH_STOCHASTICITY.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(args.out_dir, "branch_stochasticity.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
