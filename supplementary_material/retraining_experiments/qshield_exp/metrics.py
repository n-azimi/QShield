#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Metrics with the definitions of the adaptive evaluation (Section 6.2 of the manuscript)."""

import numpy as np
import torch


def clean_metrics(preds, y, n_classes=None):
    """preds: (N, R) predicted labels over R independent passes."""
    correct = (preds == y[:, None]).float()
    res = {"n": int(y.numel()), "passes": int(preds.size(1)),
           "acc_single_pass": correct[:, 0].mean().item() * 100,
           "acc_expected": correct.mean().item() * 100,
           "acc_majority": (correct.mean(1) > 0.5).float().mean().item() * 100,
           "prediction_flip_rate": ((preds != preds[:, :1]).any(1)).float().mean().item() * 100}
    if n_classes:
        res["acc_by_class"] = [correct[y == c].mean().item() * 100 if (y == c).any() else None for c in range(n_classes)]
    return res


def attacked_mask(clean_preds, y):
    """Attacked set A: samples whose majority prediction over the clean passes is correct."""
    return (clean_preds == y[:, None]).float().mean(1) > 0.5


def attack_metrics(clean_preds, adv_preds, y):
    """
    ASR_expected: mean over A of the misclassification rate over the adversarial passes.
    RA_expected:  pass-averaged accuracy under attack over all samples (samples outside A count as errors).
    per_sample_adv_correct: fraction of correct adversarial passes per sample (used for the worst case).
    """
    clean_c = (clean_preds == y[:, None]).float()
    adv_c = (adv_preds == y[:, None]).float()
    A = clean_c.mean(1) > 0.5
    nA = int(A.sum())
    res = {"n": int(y.numel()), "n_attacked": nA,
           "per_sample_adv_correct": [round(v, 4) for v in adv_c.mean(1).tolist()]}
    if nA == 0:
        res.update({"RA_expected": 0.0})
        return res
    mis = 1 - adv_c[A].mean(1)
    res.update({
        "ASR_expected": mis.mean().item() * 100,
        "ASR_single": (1 - adv_c[A, 0]).mean().item() * 100,
        "floor_clean_misclassification": (1 - clean_c[A].mean(1)).mean().item() * 100,
        "RA_expected": (adv_c.mean(1) * A.float()).mean().item() * 100,
    })
    for name, mask in (("class0", y == 0), ("other", y != 0)):
        if mask.any():
            res[f"RA_expected_{name}"] = (adv_c[mask].mean(1) * A[mask].float()).mean().item() * 100
    return res


def robust_vector(clean_preds, y, per_sample_lists):
    """Per-sample worst-case robust correctness: 0 outside A, otherwise the minimum over attacks."""
    A = attacked_mask(clean_preds, y).numpy()
    M = np.array(per_sample_lists)               # (attacks, N)
    return np.where(A, M.min(0), 0.0), M, A


def worst_case_selection(clean_preds, y, names, per_sample_lists):
    """Index of the strongest attack per sample (ties go to the attack with the higher overall ASR)."""
    r, M, A = robust_vector(clean_preds, y, per_sample_lists)
    overall = 1 - (M[:, A].mean(1) if A.any() else M.mean(1))
    choice = (M - 1e-3 * overall[:, None]).argmin(0)
    wins = {n: int(((choice == j) & A & (M[j] < 1)).sum()) for j, n in enumerate(names)}
    return choice, r, wins


def bootstrap_ci(vec, n_boot=10000, seed=0, idx=None):
    vec = np.asarray(vec, dtype=float)
    rng = np.random.default_rng(seed)
    if idx is None:
        idx = rng.integers(0, len(vec), size=(n_boot, len(vec)))
    b = vec[idx].mean(1)
    return float(vec.mean() * 100), float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100)
