#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Metrics for deterministic and stochastic models, and diagnostics."""

import torch
import torch.nn.functional as F


def clean_metrics(preds, y):
    """preds: (N, R) predictions over R independent passes."""
    correct = (preds == y[:, None]).float()
    return {
        "n": int(y.numel()),
        "passes": int(preds.size(1)),
        "acc_single_pass": correct[:, 0].mean().item() * 100,
        "acc_expected": correct.mean().item() * 100,
        "acc_majority": (correct.mean(1) > 0.5).float().mean().item() * 100,
        "prediction_flip_rate": ((preds != preds[:, :1]).any(1)).float().mean().item() * 100,
    }


def attack_metrics(clean_preds, adv_preds, y, sec_per_sample, per_sample=False):
    """
    per_sample:    also return, for every sample, the fraction of adversarial passes that are correct
    Attacked set A: samples whose majority prediction over the clean passes is correct.
    ASR_expected:  mean over A of the misclassification rate over the adversarial passes.
    ASR_single:    misclassification in the first adversarial pass (the protocol of the paper).
    ASR_majority:  majority prediction on the adversarial input is wrong.
    floor:         mean over A of the misclassification rate of the *clean* input (randomness alone).
    RA_expected:   accuracy under attack over all samples (samples outside A count as errors).
    """
    clean_c = (clean_preds == y[:, None]).float()
    adv_c = (adv_preds == y[:, None]).float()
    A = clean_c.mean(1) > 0.5
    nA = int(A.sum())
    res = {"n": int(y.numel()), "n_attacked": nA, "sec_per_sample": sec_per_sample}
    if per_sample:
        res["per_sample_adv_correct"] = [round(v, 4) for v in adv_c.mean(1).tolist()]
    if nA == 0:
        return res
    mis_exp = 1 - adv_c[A].mean(1)
    res.update({
        "ASR_expected": mis_exp.mean().item() * 100,
        "ASR_single": (1 - adv_c[A, 0]).mean().item() * 100,
        "ASR_majority": (adv_c[A].mean(1) <= 0.5).float().mean().item() * 100,
        "floor_clean_misclassification": (1 - clean_c[A].mean(1)).mean().item() * 100,
        "RA_expected": (adv_c.mean(1) * A.float()).mean().item() * 100,
    })
    yA = y[A]
    for name, mask in (("class0", yA == 0), ("other_classes", yA != 0)):
        if mask.any():
            res[f"ASR_expected_{name}"] = mis_exp[mask].mean().item() * 100
            res[f"n_attacked_{name}"] = int(mask.sum())
    return res


def gradient_norm(model, X, y, batch_size):
    """Median L2 norm of the input gradient of the cross-entropy (single pass)."""
    norms = []
    for i in range(0, X.size(0), batch_size):
        xg = X[i:i + batch_size].clone().requires_grad_(True)
        loss = F.cross_entropy(model(xg), y[i:i + batch_size], reduction="sum")
        g = torch.autograd.grad(loss, xg)[0]
        norms.append(g.flatten(1).norm(dim=1))
    return torch.cat(norms).median().item()


@torch.no_grad()
def alpha_stats(fast_model, X, batch_size):
    vals = []
    for i in range(0, X.size(0), batch_size):
        fast_model(X[i:i + batch_size])
        if fast_model.last_alpha is None:
            return None
        vals.append(fast_model.last_alpha)
    a = torch.cat(vals)
    q = torch.quantile(a, torch.tensor([0.05, 0.5, 0.95], device=a.device))
    return {"mean": a.mean().item(), "q05": q[0].item(), "median": q[1].item(), "q95": q[2].item(),
            "frac_above_0.99": (a > 0.99).float().mean().item()}


@torch.no_grad()
def branch_stats(fast_model, X, y, passes, batch_size, n_classes):
    """
    Empirical check of Theorem 5 on the trained model: statistics of the quantum output over projections,
    and the largest total-variation distance between class-conditional mean outputs.
    """
    per_pass = []
    for _ in range(passes):
        outs = []
        for i in range(0, X.size(0), batch_size):
            fast_model(X[i:i + batch_size])
            q = fast_model.last_qprob
            outs.append(q / q.sum(1, keepdim=True))
        per_pass.append(torch.cat(outs))
    P = torch.stack(per_pass)                      # (passes, N, K)
    p0 = P[:, :, 0]
    means = []
    for c in range(n_classes):
        m = y == c
        if m.any():
            means.append(P[:, m].mean((0, 1)))
    tv = max(0.5 * (a - b).abs().sum().item() for a in means for b in means) if len(means) > 1 else 0.0
    return {"mean_pq0": p0.mean().item(), "sd_pq0_over_projections": p0.std(0).mean().item(),
            "min_pq0": p0.min().item(), "argmax_is_class0_fraction": (P.argmax(-1) == 0).float().mean().item(),
            "max_TV_between_class_conditional_means": tv, "passes": passes, "n": int(X.size(0))}


def gradient_check(fast_det, fast_diff, X, y, m):
    """
    Proposition 3 on the trained model: mean over m passes of the detached (implementation) gradient versus
    the mean over m passes of the gradient through the closed-form branch. Reports per-sample medians.
    """
    cos_means, rel, cos_single, rel_halves = [], [], [], []
    for i in range(X.size(0)):
        x, t = X[i:i + 1], y[i:i + 1]
        gd, gf, singles = [], [], []
        for model, store in ((fast_det, gd), (fast_diff, gf)):
            for _ in range(m):
                xg = x.clone().requires_grad_(True)
                g = torch.autograd.grad(F.cross_entropy(model(xg), t), xg)[0].flatten()
                store.append(g)
        gd, gf = torch.stack(gd), torch.stack(gf)
        md, mf = gd.mean(0), gf.mean(0)
        cos_means.append(F.cosine_similarity(md, mf, dim=0).item())
        rel.append(((md - mf).norm() / (mf.norm() + 1e-12)).item())
        cos_single.append(F.cosine_similarity(gd[0], md, dim=0).item())
        h1, h2 = gd[: m // 2].mean(0), gd[m // 2:].mean(0)
        rel_halves.append(((h1 - h2).norm() / (md.norm() + 1e-12)).item())
    med = lambda v: float(torch.tensor(v).median())
    # If Proposition 3 holds, median_rel_diff is pure Monte Carlo noise and should be about 1/sqrt(2) of
    # median_rel_diff_detached_halves (two means of m samples versus two means of m/2 samples).
    return {"n": int(X.size(0)), "m": m, "median_cos(mean_detached, mean_full)": med(cos_means),
            "median_rel_diff": med(rel), "median_rel_diff_detached_halves": med(rel_halves),
            "median_cos(single_detached, mean_detached)": med(cos_single)}
