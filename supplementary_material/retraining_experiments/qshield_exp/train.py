#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Training one model (dataset, arm, seed) with the released notebook's protocol, resumable at epoch boundaries.

Output folder results/<dataset>/models/<arm>/seed<k>/:
    config.json        merged configuration and its hash (a folder is never resumed with another one)
    train_state.pt     latest epoch checkpoint (model, optimizer, RNG states, history); deleted when done
    model.pt           final weights and the information needed to rebuild the model
    history.json       per-epoch training loss/accuracy and training dynamics on a fixed probe set
    clean_test.json    clean accuracy of the model's views on the full class-balanced test set
    DONE.json          completion marker
"""

import contextlib
import math
import os
import time

import torch
import torch.nn.functional as F

from . import attacks as atk
from . import metrics, models, utils


def model_dir(cfg, ds, arm, seed):
    return os.path.join(cfg["paths"]["results_dir"], ds, "models", arm, f"seed{seed}")


def job_config(cfg, ds, arm_name, seed):
    tr = dict(cfg["training"])
    data_seed = tr["data_seed_fixed"] if tr.get("data_seed_fixed") is not None else seed
    return {"dataset": ds, "dataset_cfg": cfg["datasets"][ds], "arm_name": arm_name, "arm": cfg["arms"][arm_name],
            "seed": seed, "data_seed": data_seed, "training": tr, "qshield": cfg["qshield"],
            "topologies": cfg["topologies"], "eval": {k: cfg["evaluation"][k] for k in
                                                       ("test_seed", "clean_passes", "fixed_projection_seed")}}


def _pgd_train(model, x, y, eps, steps, step, random_start, autocast=None):
    adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1) if random_start else x.clone()
    for _ in range(steps):
        adv.requires_grad_(True)
        with (autocast() if autocast else contextlib.nullcontext()):
            loss = F.nll_loss(model(adv).float(), y)
        # under mixed precision, a constant loss scale keeps small input gradients from underflowing in float16
        # (only the sign of the gradient is used, so the scale does not change the step)
        g = torch.autograd.grad(loss * 1024.0 if autocast else loss, adv)[0]
        adv = adv.detach() + step * g.sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)
    return adv.detach()


def _augment(x, mode, pad=4):
    """Random crop with zero padding (and horizontal flip for 'crop_flip'), per sample, on the device."""
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    j = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    rows = (i[:, None] + torch.arange(H, device=x.device)[None])            # (B, H)
    cols = (j[:, None] + torch.arange(W, device=x.device)[None])            # (B, W)
    out = xp[torch.arange(B, device=x.device)[:, None, None, None], torch.arange(C, device=x.device)[None, :, None, None],
             rows[:, None, :, None], cols[:, None, None, :]]
    if mode == "crop_flip":
        flip = torch.rand(B, device=x.device) < 0.5
        out = torch.where(flip[:, None, None, None], out.flip(3), out)
    return out


@torch.no_grad()
def _probe_dynamics(model, bundle, cfg, seed, epoch, device, robust):
    """Clean behavior on a fixed probe set (and a cheap robustness probe) at the end of an epoch."""
    was_training = model.training
    model.eval()
    K = cfg["datasets"][bundle.name]["n_classes"]
    X, y = bundle.X_test[bundle.probe], bundle.y_test[bundle.probe]
    views = models.views_for(model, cfg["evaluation"]["fixed_projection_seed"])
    bs = cfg["evaluation"]["batch_size"]
    out = {"epoch": epoch + 1}
    for vname in ("deployed", "backbone"):
        if vname not in views:
            continue
        p = atk.predictions(views[vname], X, 1, bs, utils.stable_seed(seed, "probe", epoch, vname))
        cm = metrics.clean_metrics(p, y, K)
        out[f"acc_{vname}"] = cm["acc_expected"]
        out[f"acc_by_class_{vname}"] = cm["acc_by_class"]
    if isinstance(model, models.HybridQShield):
        a = atk.alpha_values(views["deployed"], X, 1, bs, utils.stable_seed(seed, "probe_alpha", epoch))
        if a is not None:                    # redesigned residual-fusion models have no alpha
            a = a[:, 0]
            out["alpha_mean_by_class"] = [a[y == c].mean().item() if (y == c).any() else None for c in range(K)]
            out["alpha_below_half_by_class"] = [(a[y == c] < 0.5).float().mean().item() if (y == c).any() else None
                                                for c in range(K)]
    if hasattr(model, "probe_info"):
        out.update(model.probe_info())
        # redesigned residual heads: mean additive logit term over the probe set (K values) and its size
        terms = []
        for i in range(0, X.size(0), bs):
            views["deployed"](X[i:i + bs].to(device))
            t = views["deployed"].last.get("quantum_term")
            if t is None:
                break
            terms.append(t.float().cpu())
        if terms:
            t = torch.cat(terms)
            out["quantum_term_mean"] = t.mean(0).tolist()
            out["quantum_term_abs_mean"] = t.abs().mean().item()
    if robust:
        pr = cfg["training"]["dynamics_robust_probe"]
        eps = cfg["datasets"][bundle.name]["eps"]
        n = min(pr["n"], X.size(0))
        Xr, yr = X[:n].to(device), y[:n].to(device)
        for vname in ("deployed", "backbone"):
            if vname not in views:
                continue
            utils.seed_everything(utils.stable_seed(seed, "probe_pgd", epoch, vname))
            with torch.enable_grad():
                adv = atk.eot_pgd(views[vname], Xr, yr, eps, 2.5 * eps / pr["steps"], pr["steps"], 1, 1, "CE")
            p = atk.predictions(views[vname], adv.cpu(), 1, bs, utils.stable_seed(seed, "probe_pgd_eval", epoch))
            out[f"pgd{pr['steps']}_RA_{vname}"] = (p[:, 0] == yr.cpu()).float().mean().item() * 100
    model.train(was_training)
    return out


def train(cfg, bundle, arm_name, seed, device, heartbeat=None):
    ds = bundle.name
    out_dir = utils.ensure_dir(model_dir(cfg, ds, arm_name, seed))
    jc = job_config(cfg, ds, arm_name, seed)
    h = utils.check_or_write_config(out_dir, jc)
    if utils.is_done(out_dir, h):
        return out_dir
    arm, tr, ds_cfg = jc["arm"], jc["training"], jc["dataset_cfg"]
    utils.log(f"train {ds} {arm_name} seed {seed} (data seed {jc['data_seed']}, adversarial training: "
              f"{arm.get('adv_training', False)})")
    torch.backends.cudnn.deterministic = bool(tr.get("deterministic_cudnn"))
    torch.backends.cudnn.benchmark = not bool(tr.get("deterministic_cudnn"))

    utils.seed_everything(seed)
    constant_prior = None
    if arm["kind"] == "hybrid" and arm["prior"] == "constant":
        q = dict(cfg["qshield"], **arm.get("qshield_overrides", {}))
        tmp = models.ClosedFormCircuit(max(2, (ds_cfg["n_classes"] - 1).bit_length()), cfg["topologies"][arm["topology"]],
                                       q["circuit_depth"], q["noise_model"], q["noise_strength"])
        constant_prior = models.estimate_constant_prior(ds_cfg["n_classes"], tmp, q["projection_scale"],
                                                        q["constant_prior_draws"], q["constant_prior_seed"])
        utils.seed_everything(seed)
    model = models.build_from_arm(arm, ds_cfg, cfg["qshield"], cfg["topologies"], tr["pretrained"], constant_prior)
    model.to(device)
    # Optional settings of the redesign plans; absent keys keep the released notebook's protocol (Adam, constant
    # learning rate, no augmentation, float32), so the configurations and hashes of earlier jobs are unchanged.
    if tr.get("optimizer", "adam") == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=tr["lr"], momentum=tr.get("momentum", 0.9),
                              nesterov=tr.get("nesterov", True), weight_decay=tr["weight_decay"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    use_amp = bool(tr.get("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    autocast = (lambda: torch.autocast(device_type="cuda", dtype=torch.float16)) if use_amp else None
    augment = (tr.get("augment") or {}).get(ds)

    X, y = bundle.train_split()
    idx = bundle.balanced_train_indices(jc["data_seed"])
    state_path = os.path.join(out_dir, "train_state.pt")
    history, start = {"epochs": [], "n_train": int(idx.numel()),
                      "train_class_counts": torch.bincount(y[idx]).tolist()}, 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)   # RNG states must stay on the CPU
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        if st.get("scaler") is not None:
            scaler.load_state_dict(st["scaler"])
        utils.set_rng_state(st["rng"])
        history, start = st["history"], st["epoch"]
        utils.log(f"  resumed from epoch {start}")

    eps = ds_cfg["eps"]
    at = tr["adv_training"]
    robust_probe = tr["dynamics_robust_probe"]["enabled"] and seed in tr["dynamics_robust_probe"]["seeds"]
    B = tr["batch_size"]
    n_epochs = (tr.get("epochs_by_dataset") or {}).get(ds, tr["epochs"])
    steps_per_epoch = math.ceil(idx.numel() / B)
    total_steps = steps_per_epoch * n_epochs
    for epoch in range(start, n_epochs):
        t0 = time.time()
        g = torch.Generator().manual_seed(utils.stable_seed(jc["data_seed"], seed, "perm", epoch))
        perm = idx[torch.randperm(idx.numel(), generator=g)]
        model.train()
        tot_loss, correct, seen = 0.0, 0, 0
        for i in range(0, perm.numel(), B):
            b = perm[i:i + B]
            xb, yb = X[b].to(device, non_blocking=True), y[b].to(device, non_blocking=True)
            if tr.get("lr_schedule") == "cosine":
                gstep = epoch * steps_per_epoch + i // B
                for pg in opt.param_groups:
                    pg["lr"] = 0.5 * tr["lr"] * (1 + math.cos(math.pi * gstep / total_steps))
            if augment:
                xb = _augment(xb, augment)
            adv_mode = arm.get("adv_training")
            eps_t = eps
            warm = (tr.get("eps_warmup_epochs") or {}).get(ds, 0)
            if adv_mode and warm:                    # linear ramp of the training budget (redesign plans, MNIST)
                eps_t = eps * min(1.0, (epoch * steps_per_epoch + i // B + 1) / (warm * steps_per_epoch))
            if adv_mode == "trades":
                from . import redesign
                with (autocast() if autocast else contextlib.nullcontext()):
                    loss, out = redesign.trades_loss(model, xb, yb, eps_t, at["steps"],
                                                     at["step_size_factor"] * eps_t / at["steps"], arm["trades_beta"])
            else:
                if adv_mode:
                    if at["craft_mode"] == "eval":
                        model.eval()
                    xb = _pgd_train(model, xb, yb, eps_t, at["steps"], at["step_size_factor"] * eps_t / at["steps"],
                                    at["random_start"], autocast)
                    model.train()
                with (autocast() if autocast else contextlib.nullcontext()):
                    out = model(xb)
                    loss = F.nll_loss(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tot_loss += loss.item() * yb.numel()
            correct += (out.argmax(1) == yb).sum().item()
            seen += yb.numel()
            if heartbeat and (i // B) % 50 == 0:
                heartbeat()
        rec = {"epoch": epoch + 1, "train_loss": tot_loss / seen, "train_acc": correct / seen * 100,
               "seconds": time.time() - t0}
        rec.update(_probe_dynamics(model, bundle, cfg, seed, epoch, device, robust_probe))
        history["epochs"].append(rec)
        utils.log(f"  epoch {epoch + 1}/{n_epochs}: loss {rec['train_loss']:.4f}, train acc {rec['train_acc']:.2f}%, "
                  f"probe acc {rec.get('acc_deployed', float('nan')):.2f}% ({rec['seconds']:.0f} s)")
        if (epoch + 1) % tr["checkpoint_every_epochs"] == 0 or epoch + 1 == n_epochs:
            utils.torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": utils.rng_state(),
                              "epoch": epoch + 1, "history": history,
                              "scaler": scaler.state_dict() if use_amp else None}, state_path)
        if heartbeat:
            heartbeat()

    model.eval()
    build = {"arm": arm, "arm_name": arm_name, "dataset": ds,
             "constant_prior": constant_prior.tolist() if constant_prior is not None else None}
    models.save_trained(os.path.join(out_dir, "model.pt"), model, build)
    history["train_seconds_total"] = sum(e["seconds"] for e in history["epochs"])
    utils.write_json(os.path.join(out_dir, "history.json"), history)

    # clean accuracy of every view on the full class-balanced test set
    K = ds_cfg["n_classes"]
    clean = {}
    for vname, v in models.views_for(model, cfg["evaluation"]["fixed_projection_seed"]).items():
        if vname in ("fixeddiff", "fixeddet"):
            continue
        passes = cfg["evaluation"]["clean_passes"] if v.stochastic else 1
        p = atk.predictions(v, bundle.Xb, passes, cfg["evaluation"]["batch_size"],
                            utils.stable_seed(seed, "clean_test", vname))
        clean[vname] = metrics.clean_metrics(p, bundle.yb, K)
    utils.write_json(os.path.join(out_dir, "clean_test.json"), clean)
    utils.mark_done(out_dir, h, {"environment": utils.environment_info(device)})
    if os.path.exists(state_path):
        os.remove(state_path)
    utils.log(f"  done: clean accuracy {clean['deployed']['acc_expected']:.2f}%")
    return out_dir
