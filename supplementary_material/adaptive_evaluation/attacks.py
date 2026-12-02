#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Attacks: EOT-PGD (explicit), torchattacks wrappers, and batch utilities."""

import time

import torch
import torch.nn.functional as F


def eot_of(name):
    """Number of gradient samples per step encoded in an attack name (..._EOT<m>), 1 if absent."""
    parts = [p for p in name.split("_") if p.startswith("EOT")]
    return int(parts[0][3:]) if parts else 1


def objective(kind, model, out, y):
    """
    Per-sample objective that PGD maximizes.
      ce       untargeted cross-entropy of the model output
      target0  samples with y != 0: minus the cross-entropy towards class 0 (QShield's quantum prior);
               samples with y == 0: untargeted cross-entropy
      alpha    samples with y != 0: minus the pre-sigmoid logit of the fusion coefficient alpha (drives the
               output towards the quantum prior, i.e. class 0); samples with y == 0: the alpha logit plus the
               cross-entropy of the backbone (switches the quantum branch off and attacks the backbone)
    """
    ce = F.cross_entropy(out, y, reduction="none")
    if kind == "ce":
        return ce
    if kind == "target0":
        return torch.where(y != 0, -F.cross_entropy(out, torch.zeros_like(y), reduction="none"), ce)
    if kind == "alpha":
        z = model.last_alpha_logit
        ce_bb = F.cross_entropy(model.last_classical, y, reduction="none")
        return torch.where(y != 0, -z, z + ce_bb)
    raise ValueError(kind)


def eot_pgd(model, x, y, eps, alpha, steps, eot, restarts=1, select_passes=4, loss="ce"):
    """
    L_inf PGD on the expectation of `objective(loss, ...)`. Each step averages `eot` input gradients, each
    from its own forward pass (a fresh random projection for the stochastic QShield model). By Proposition 3
    of the manuscript, the mean of the implementation's gradients is an unbiased estimate of the gradient
    of the expected loss. With several restarts, the restart with the highest misclassification rate over
    `select_passes` forward passes is kept per sample.
    """
    best_adv, best_mis = x.clone(), torch.full((x.size(0),), -1.0, device=x.device)
    for _ in range(restarts):
        adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1).detach()
        for _ in range(steps):
            grad = torch.zeros_like(x)
            for _ in range(eot):
                adv.requires_grad_(True)
                obj = objective(loss, model, model(adv), y).sum()
                grad += torch.autograd.grad(obj, adv)[0]
                adv = adv.detach()
            adv = adv + alpha * grad.sign()
            adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1).detach()
        with torch.no_grad():
            mis = torch.stack([(model(adv).argmax(1) != y).float() for _ in range(select_passes)]).mean(0)
        better = mis > best_mis
        best_adv[better], best_mis[better] = adv[better], mis[better]
    return best_adv


def build_torchattack(name, model, eps, n_classes, cfg):
    import torchattacks as ta
    if name == "paper_PGD":       # exact configuration of the paper
        return ta.PGD(model, eps=eps, alpha=2 / 255, steps=10, random_start=True)
    if name == "paper_APGD":
        return ta.APGD(model, norm="Linf", eps=eps, steps=10, n_restarts=1, seed=0, loss="ce", eot_iter=1, rho=0.75)
    if name.startswith("APGDT"):   # targeted APGD-DLR over the K-1 most likely other classes
        return ta.APGDT(model, norm="Linf", eps=eps, steps=cfg["apgd_steps"], n_restarts=1, seed=0,
                        eot_iter=eot_of(name), rho=0.75, n_classes=n_classes)
    if name.startswith("APGD"):    # APGD, APGD_EOT<k>, APGD_DLR, APGD_DLR_EOT<k>
        return ta.APGD(model, norm="Linf", eps=eps, steps=cfg["apgd_steps"], n_restarts=1, seed=0,
                       loss="dlr" if "_DLR" in name else "ce", eot_iter=eot_of(name), rho=0.75)
    if name == "AutoAttack_rand":  # AutoAttack version for randomized defenses (APGD-CE, APGD-DLR, EOT=20)
        return ta.AutoAttack(model, norm="Linf", eps=eps, version="rand", n_classes=n_classes, seed=0)
    if name == "AutoAttack_standard":
        return ta.AutoAttack(model, norm="Linf", eps=eps, version="standard", n_classes=n_classes, seed=0)
    if name == "Square":
        return ta.Square(model, norm="Linf", eps=eps, n_queries=cfg["square_queries"], n_restarts=1,
                         p_init=0.8, loss="margin", resc_schedule=True, seed=0)
    raise ValueError(name)


def run_batched(fn, X, y, batch_size):
    """Apply an attack function (x, y) -> x_adv in batches; returns adversarial inputs and seconds per sample."""
    out = []
    start = time.time()
    for i in range(0, X.size(0), batch_size):
        out.append(fn(X[i:i + batch_size], y[i:i + batch_size]).detach())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    secs = time.time() - start
    return torch.cat(out), secs / max(1, X.size(0))


@torch.no_grad()
def predictions(model, X, passes, batch_size):
    """Predicted labels (N, passes); each pass is an independent forward evaluation."""
    preds = torch.empty(X.size(0), passes, dtype=torch.long, device=X.device)
    for p in range(passes):
        for i in range(0, X.size(0), batch_size):
            preds[i:i + batch_size, p] = model(X[i:i + batch_size]).argmax(1)
    return preds


def throughput(model, X, y, batch_size, repeats=3):
    """Input-gradient evaluations per second (forward + backward), used for the runtime estimate."""
    xb, yb = X[:batch_size], y[:batch_size]
    for _ in range(2):
        xg = xb.clone().requires_grad_(True)
        torch.autograd.grad(F.cross_entropy(model(xg), yb), xg)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeats):
        xg = xb.clone().requires_grad_(True)
        torch.autograd.grad(F.cross_entropy(model(xg), yb), xg)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return repeats * xb.size(0) / (time.time() - start)
