#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Adversarial evaluation of one model at one budget with a list of (target view, attack) items, resumable at
the level of single attacks and single batches.

Folder results/<dataset>/eval/<model id>/<label>/:
    config.json                       configuration and hash
    setup.json                        attack set, budget, views, throughput
    clean/<view>.json                 predictions on the clean attack set (passes x images)
    attacks/<view>/<attack>.json      metrics of the attack on the view, incl. per-sample correctness
    adv/<craft view>__<attack>.pt     adversarial examples (reused by every transfer of the same attack)
    adv/_partial/...                  finished batches of an interrupted attack
    worst_case/<view>.json            per-sample worst case over all attacks on the view (selection value and,
                                      if enabled, the re-evaluation of the selected inputs with fresh passes)
    DONE.json
"""

import os
import time

import torch

from . import attacks as atk
from . import metrics, models, utils


def _passes(view, ev):
    return ev["eval_passes"] if view.stochastic else 1


def estimate_seconds(items, views, ev, K, n, rate):
    tot, crafted = 0.0, set()
    for target, name in items:
        spec = atk.parse(name)
        src = spec["surrogate"] or target
        if (src, spec["base"]) in crafted or src not in views:
            continue
        crafted.add((src, spec["base"]))
        tot += atk.gradient_cost(spec, ev, K, views[src].stochastic)
    return tot * n / max(rate, 1.0)


def evaluate(cfg, bundle, model, eval_dir, items, eps, device, model_id, heartbeat=None, extra_config=None):
    ds = bundle.name
    ev = dict(cfg["evaluation"])
    K = cfg["datasets"][ds]["n_classes"]
    job_cfg = {"dataset": ds, "model_id": model_id, "eps": eps, "items": items, "evaluation": ev,
               "setup": bundle.setup_record(), "extra": extra_config or {}}
    utils.ensure_dir(eval_dir)
    h = utils.check_or_write_config(eval_dir, job_cfg)
    if utils.is_done(eval_dir, h):
        return eval_dir
    views = models.views_for(model, ev["fixed_projection_seed"])
    missing = sorted({(atk.parse(n)["surrogate"] or t) for t, n in items} - set(views)) + \
        sorted({t for t, _ in items} - set(views))
    if missing:
        utils.log(f"  note: views {missing} do not exist for {model_id}; their items are skipped")
    items = [(t, n) for t, n in items if t in views and (atk.parse(n)["surrogate"] or t) in views]

    Xa, ya = bundle.Xa, bundle.ya
    bs = ev["batch_size"]
    setup_path = os.path.join(eval_dir, "setup.json")
    setup = utils.read_json(setup_path)
    if setup is None:
        any_stoch = [v for v in views.values() if v.stochastic]
        rate = atk.throughput(any_stoch[0] if any_stoch else views["deployed"], Xa, ya, bs)
        setup = {"eps": eps, "eps_255": round(eps * 255, 3), "views": {k: {"stochastic": v.stochastic, "mode": v.mode,
                 "noise": v.noise, "differentiable": v.differentiable} for k, v in views.items()},
                 "throughput_grad_per_s": rate, "setup": bundle.setup_record(),
                 "environment": utils.environment_info(device), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        utils.write_json(setup_path, setup)
    est = estimate_seconds(items, views, ev, K, Xa.size(0), setup["throughput_grad_per_s"])
    utils.log(f"  {model_id} @ eps {eps * 255:.0f}/255: {len(items)} attack items, estimated {utils.fmt_hours(est)}")

    # clean predictions on the attack set
    clean = {}
    for v in sorted({t for t, _ in items}):
        p = os.path.join(eval_dir, "clean", f"{v}.json")
        saved = utils.read_json(p)
        if saved is None:
            preds = atk.predictions(views[v], Xa, _passes(views[v], ev), bs, utils.stable_seed(model_id, v, "clean"))
            saved = {"preds": preds.tolist(), "metrics": metrics.clean_metrics(preds, ya, K)}
            utils.write_json(p, saved)
        clean[v] = torch.tensor(saved["preds"])

    adv_cache = {}

    def get_adv(src, spec):
        key = (src, spec["base"])
        if key in adv_cache:
            return adv_cache[key], None
        path = os.path.join(eval_dir, "adv", f"{src}__{spec['base']}.pt")
        if os.path.exists(path):
            adv_cache[key] = torch.load(path, weights_only=True)
            return adv_cache[key], None
        cur_bs = bs
        while True:
            partial = os.path.join(eval_dir, "adv", "_partial", f"{src}__{spec['base']}")
            try:
                utils.log(f"    crafting {spec['base']} on {src}")
                adv, secs = atk.craft(views[src], spec, Xa, ya, eps, K, ev,
                                      utils.stable_seed(ds, model_id, round(eps, 6), src), partial, cur_bs, heartbeat)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 4:
                    raise
                cur_bs //= 2
                utils.log(f"    CUDA out of memory; retrying with batch size {cur_bs}")
        if (adv - Xa).abs().max().item() > eps + 1e-6:
            raise RuntimeError(f"adversarial examples of {spec['base']} leave the eps-ball")
        utils.torch_save(adv, path)
        atk.clear_partials(partial)
        adv_cache[key] = adv
        return adv, secs

    for i, (target, name) in enumerate(items, 1):
        rpath = os.path.join(eval_dir, "attacks", target, f"{name}.json")
        if os.path.exists(rpath):
            continue
        spec = atk.parse(name)
        src = spec["surrogate"] or target
        adv, secs = get_adv(src, spec)
        tv = views[target]
        adv_p = atk.predictions(tv, adv, _passes(tv, ev), bs, utils.stable_seed(model_id, target, name, "eval"))
        res = metrics.attack_metrics(clean[target], adv_p, ya)
        res.update({"attack": name, "target_view": target, "crafted_on": src, "eps": eps,
                    "eval_passes": _passes(tv, ev), "sec_per_image": secs,
                    "max_linf": (adv - Xa).abs().flatten(1).max(1)[0].max().item()})
        if isinstance(model, models.HybridQShield) and tv.mode != "backbone":
            a = atk.alpha_values(tv, adv, 1, bs, utils.stable_seed(model_id, target, name, "alpha"))
            if a is not None:
                a = a[:, 0]
                res["alpha_adv"] = {"mean": a.mean().item(), "below_half": (a < 0.5).float().mean().item(),
                                    "below_half_class0": (a[ya == 0] < 0.5).float().mean().item() if (ya == 0).any() else None,
                                    "below_half_other": (a[ya != 0] < 0.5).float().mean().item()}
        utils.write_json(rpath, res)
        utils.log(f"    [{i}/{len(items)}] {target} <- {name}: RA {res['RA_expected']:.2f}%"
                  + (f", ASR {res['ASR_expected']:.2f}%" if "ASR_expected" in res else ""))
        if heartbeat:
            heartbeat()

    # per-sample worst case per target view
    for target in sorted({t for t, _ in items}):
        names = [n for t, n in items if t == target]
        lists = [utils.read_json(os.path.join(eval_dir, "attacks", target, f"{n}.json"))["per_sample_adv_correct"]
                 for n in names]
        choice, r, wins = metrics.worst_case_selection(clean[target], ya, names, lists)
        res = {"attacks": names, "RA_selection": float(r.mean() * 100),
               "RA_selection_class0": float(r[ya.numpy() == 0].mean() * 100),
               "RA_selection_other": float(r[ya.numpy() != 0].mean() * 100),
               "per_sample_robust": [round(float(v), 4) for v in r], "wins": wins}
        if ev.get("reevaluate_worst_case") and views[target].stochastic:
            Xw = Xa.clone()
            for j, n in enumerate(names):
                pick = torch.from_numpy(choice == j)
                if pick.any():
                    spec = atk.parse(n)
                    Xw[pick] = get_adv(spec["surrogate"] or target, spec)[0][pick]
            p = atk.predictions(views[target], Xw, _passes(views[target], ev), bs,
                                utils.stable_seed(model_id, target, "worst_reeval"))
            res["reevaluated"] = {k: v for k, v in metrics.attack_metrics(clean[target], p, ya).items()
                                  if k != "per_sample_adv_correct"}
        utils.write_json(os.path.join(eval_dir, "worst_case", f"{target}.json"), res)
        utils.log(f"  worst case {model_id} [{target}]: RA {res['RA_selection']:.2f}% over {len(names)} attacks")
    utils.mark_done(eval_dir, h)
    return eval_dir
