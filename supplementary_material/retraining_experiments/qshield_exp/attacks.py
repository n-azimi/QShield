#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Attacks and prediction utilities.

Attack names (see configs/base.json, "attack_suites"):

    <FAMILY>[<steps>]_<LOSS>[_EOT][_R<restarts>][@<surrogate view>]

    FAMILY  APGD (torchattacks, CE or DLR loss), APGDT (torchattacks targeted APGD-DLR over K-1 or
            evaluation.apgdt_target_classes classes), PGD (L_inf PGD with random start, step = factor*eps/steps),
            SQUARE (torchattacks Square, margin loss, evaluation.square_queries queries; redesign plans)
    LOSS    CE | DLR | TARGET0 (towards class 0 for y != 0, untargeted for y == 0) | MARGIN (Carlini-Wagner
            margin on the output log-probabilities) | ALPHA0 (only class-0 images: maximize the pre-sigmoid
            fusion logit plus the backbone's cross-entropy, i.e. switch the prior off and attack the backbone;
            other images are returned unchanged)
    _EOT    average evaluation.eot gradient samples per step if the attacked view is stochastic (1 otherwise);
            by Proposition 3 the mean of the implementation's gradients is unbiased for the randomized model.
            _EOT<m> uses m samples instead of evaluation.eot.
    _R<k>   k random restarts (APGD/APGDT: torchattacks n_restarts; PGD: best restart per sample)
    @view   craft on another view of the same model (e.g. the deterministic fixed-projection hybrid or the
            backbone alone) and evaluate the adversarial examples on the target view (transfer)

Every batch is crafted with its own seed derived from (job seed, attack, batch index), so a resumed attack
produces exactly the batches it would have produced without interruption. Finished batches are saved in a
partial folder and reused after an interruption.
"""

import glob
import os
import re
import time

import torch
import torch.nn.functional as F

from . import utils

_NAME = re.compile(r"^(APGDT|APGD|PGD|SQUARE)(\d*)((?:_[A-Z0-9]+)*)$")


def parse(name):
    base, _, surrogate = name.partition("@")
    m = _NAME.match(base)
    if not m:
        raise ValueError(f"cannot parse attack name {name!r}")
    family, steps, rest = m.group(1), m.group(2), m.group(3)
    tokens = [t for t in rest.split("_") if t]
    spec = {"name": name, "base": base, "family": family, "steps": int(steps) if steps else None,
            "loss": "DLR" if family == "APGDT" else "CE", "eot": False, "restarts": 1,
            "surrogate": surrogate or None}
    spec["eot_n"] = None
    for t in tokens:
        if t == "EOT":
            spec["eot"] = True
        elif re.fullmatch(r"EOT\d+", t):
            spec["eot"], spec["eot_n"] = True, int(t[3:])
        elif re.fullmatch(r"R\d+", t):
            spec["restarts"] = int(t[1:])
        elif t in ("CE", "DLR", "TARGET0", "MARGIN", "ALPHA0"):
            spec["loss"] = t
        else:
            raise ValueError(f"unknown token {t!r} in attack name {name!r}")
    if family == "SQUARE":
        spec["loss"] = "MARGIN"
    if family == "APGD" and spec["loss"] not in ("CE", "DLR"):
        raise ValueError(f"APGD supports CE and DLR, not {spec['loss']} ({name})")
    return spec


def gradient_cost(spec, ev, K, stochastic):
    """Input-gradient evaluations per attacked image (used only for time estimates)."""
    if spec["surrogate"]:
        stochastic = False
    m = _eot_samples(spec, ev, stochastic)
    if spec["family"] == "SQUARE":
        return ev["square_queries"] * spec["restarts"] / 3.0      # forward passes only, ~1/3 of a gradient each
    if spec["family"] == "PGD":
        steps = spec["steps"] or ev["pgd_steps"]
        frac = 1.0 / K if spec["loss"] == "ALPHA0" else 1.0
        return steps * m * spec["restarts"] * frac
    steps = ev["apgd_steps"]
    targets = (ev.get("apgdt_target_classes") or (K - 1)) if spec["family"] == "APGDT" else 1
    return steps * m * spec["restarts"] * targets


# ---------------------------------------------------------------------------
# PGD with expectation over randomness
# ---------------------------------------------------------------------------
def _objective(loss, view, out, y):
    ce = F.cross_entropy(out, y, reduction="none")
    if loss == "CE":
        return ce
    if loss == "TARGET0":
        return torch.where(y != 0, -F.cross_entropy(out, torch.zeros_like(y), reduction="none"), ce)
    if loss == "MARGIN":
        true = out.gather(1, y[:, None]).squeeze(1)
        other = out.clone()
        other.scatter_(1, y[:, None], -1e9)
        return other.max(1)[0] - true
    if loss == "ALPHA0":
        last = view.last
        if "alpha_logit" not in last:
            raise ValueError("ALPHA0 requires a hybrid view with the fusion")
        return last["alpha_logit"] + F.cross_entropy(last["classical"], y, reduction="none")
    raise ValueError(loss)


def eot_pgd(view, x, y, eps, step, steps, eot, restarts, loss, select_passes=4):
    best_adv, best_mis = x.clone(), torch.full((x.size(0),), -1.0, device=x.device)
    for _ in range(restarts):
        adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1).detach()
        for _ in range(steps):
            grad = torch.zeros_like(x)
            for _ in range(eot):
                adv.requires_grad_(True)
                obj = _objective(loss, view, view(adv), y).sum()
                grad += torch.autograd.grad(obj, adv)[0]
                adv = adv.detach()
            adv = adv + step * grad.sign()
            adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1).detach()
        with torch.no_grad():
            mis = torch.stack([(view(adv).argmax(1) != y).float() for _ in range(select_passes)]).mean(0)
        better = mis > best_mis
        best_adv[better], best_mis[better] = adv[better], mis[better]
    return best_adv


# ---------------------------------------------------------------------------
# Crafting
# ---------------------------------------------------------------------------
def _eot_samples(spec, ev, stochastic):
    if not (spec["eot"] and stochastic):
        return 1
    return spec["eot_n"] or ev["eot"]


def _attack_fn(spec, view, eps, K, ev, stochastic, seed):
    import torchattacks as ta
    m = _eot_samples(spec, ev, stochastic)
    if spec["family"] == "PGD":
        steps = spec["steps"] or ev["pgd_steps"]
        step = ev["pgd_step_factor"] * eps / steps
        loss = spec["loss"]

        def fn(x, y):
            if loss == "ALPHA0":
                out = x.clone()
                sel = y == 0
                if sel.any():
                    out[sel] = eot_pgd(view, x[sel], y[sel], eps, step, steps, m, spec["restarts"], loss)
                return out
            return eot_pgd(view, x, y, eps, step, steps, m, spec["restarts"], loss)
        return fn
    if spec["family"] == "SQUARE":
        # Square Attack (Andriushchenko et al., 2020) as in AutoAttack: L_inf, margin loss, p_init 0.8
        atk = ta.Square(view, norm="Linf", eps=eps, n_queries=ev["square_queries"], n_restarts=spec["restarts"],
                        p_init=0.8, loss="margin", resc_schedule=True, seed=seed % 100000)
        return lambda x, y: atk(x, y)
    if spec["family"] == "APGDT":
        atk = ta.APGDT(view, norm="Linf", eps=eps, steps=ev["apgd_steps"], n_restarts=spec["restarts"],
                       seed=seed % 100000, eot_iter=m, rho=0.75, n_classes=K)
        if ev.get("apgdt_target_classes"):
            atk.n_target_classes = int(ev["apgdt_target_classes"])
        return lambda x, y: atk(x, y)
    atk = ta.APGD(view, norm="Linf", eps=eps, steps=ev["apgd_steps"], n_restarts=spec["restarts"],
                  seed=seed % 100000, loss=spec["loss"].lower(), eot_iter=m, rho=0.75)
    return lambda x, y: atk(x, y)


def craft(view, spec, X, y, eps, K, ev, seed, partial_dir, batch_size, heartbeat=None):
    """
    Adversarial examples for all of X (CPU tensors in, CPU tensor out), batch by batch, resumable.
    Returns (adv, seconds_per_image_of_this_session or None when everything came from saved batches).
    """
    dev = next(view.parameters()).device
    stochastic = view.stochastic
    utils.ensure_dir(partial_dir)
    n = X.size(0)
    starts = list(range(0, n, batch_size))
    out = [None] * len(starts)
    fresh, t0 = 0, time.time()
    for bi, s in enumerate(starts):
        path = os.path.join(partial_dir, f"batch_{bi:04d}_{batch_size}.pt")
        if os.path.exists(path):
            out[bi] = torch.load(path, weights_only=True)
            continue
        xb, yb = X[s:s + batch_size].to(dev), y[s:s + batch_size].to(dev)
        bseed = utils.stable_seed(seed, spec["name"], bi)
        utils.seed_everything(bseed)
        fn = _attack_fn(spec, view, eps, K, ev, stochastic, bseed)
        adv = fn(xb, yb).detach()
        adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)   # guard: stay in the eps-ball
        out[bi] = adv.cpu()
        utils.torch_save(out[bi], path)
        fresh += xb.size(0)
        if heartbeat:
            heartbeat()
    secs = (time.time() - t0) / fresh if fresh else None
    return torch.cat(out), secs


def clear_partials(partial_dir):
    for f in glob.glob(os.path.join(partial_dir, "batch_*.pt")):
        os.remove(f)
    try:
        os.rmdir(partial_dir)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
@torch.no_grad()
def predictions(view, X, passes, batch_size, seed):
    """Predicted labels (N, passes); every pass is an independent forward evaluation (seeded)."""
    dev = next(view.parameters()).device
    preds = torch.empty(X.size(0), passes, dtype=torch.long)
    for p in range(passes):
        utils.seed_everything(utils.stable_seed(seed, "pass", p))
        for i in range(0, X.size(0), batch_size):
            preds[i:i + batch_size, p] = view(X[i:i + batch_size].to(dev)).argmax(1).cpu()
    return preds


@torch.no_grad()
def alpha_values(view, X, passes, batch_size, seed):
    """Fusion coefficient alpha (N, passes) of a hybrid view, or None."""
    dev = next(view.parameters()).device
    vals = []
    for p in range(passes):
        utils.seed_everything(utils.stable_seed(seed, "alpha", p))
        cur = []
        for i in range(0, X.size(0), batch_size):
            view(X[i:i + batch_size].to(dev))
            a = view.last.get("alpha")
            if a is None:
                return None
            cur.append(a.detach().cpu())
        vals.append(torch.cat(cur))
    return torch.stack(vals, 1)


def throughput(view, X, y, batch_size, repeats=3):
    """Input-gradient evaluations per second (forward + backward) of a view."""
    dev = next(view.parameters()).device
    xb, yb = X[:batch_size].to(dev), y[:batch_size].to(dev)
    for _ in range(2):
        xg = xb.clone().requires_grad_(True)
        torch.autograd.grad(F.cross_entropy(view(xg), yb), xg)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(repeats):
        xg = xb.clone().requires_grad_(True)
        torch.autograd.grad(F.cross_entropy(view(xg), yb), xg)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return repeats * xb.size(0) / max(time.time() - t, 1e-9)
