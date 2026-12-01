#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Per-sample results of the benchmark's 10-step attacks (paper_PGD, paper_APGD) on the released CNN.

The adaptive evaluation stored these two attacks for the CNN only in aggregate (results_verification), so the
cumulative-suite figure (fig:attack_suite) could not include them in the CNN's per-sample worst case. This
script reruns them on the same attack set (seed 0, 500 stratified images, same attack configuration as
attacks.build_torchattack) and stores the per-sample outcome in the format of results_adaptive.

It does not modify any existing result. Output: results_cnn_10step/raw/<dataset>.json

Usage (from this directory):
    python cnn_tenstep_persample.py                      # all three datasets, GPU if available
    python cnn_tenstep_persample.py --datasets MNIST --device cpu

Checks written to the output and printed:
  - the attack-set index head equals the one stored by the default and follow-up runs;
  - the CNN's clean predictions on the attack set equal those stored by the follow-up run;
  - ASR and RA of both attacks are compared with the aggregate values of the default run. PGD uses a
    random start drawn on the device, so small differences (a few images) are expected for PGD; APGD
    draws its start on the CPU with seed 0 and should agree closely.
"""

import argparse
import json
import os
import platform
import sys
import time
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import attacks as atk  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import metrics  # noqa: E402
import qshield_fast as qf  # noqa: E402

NAMES = ["paper_APGD", "paper_PGD"]


def qnn_toolkit_or_stub(repo):
    """The CNN checkpoints only need the CNN class remapping; fall back to a stub if PennyLane is absent."""
    try:
        return qf.import_qnn_toolkit(repo)
    except Exception as e:  # noqa: BLE001
        print(f"qnn_toolkit not importable ({type(e).__name__}: {e}); using a stub (sufficient for CNN checkpoints)")
        return types.SimpleNamespace()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(config.DATASETS), choices=list(config.DATASETS))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--qshield-repo", default=os.path.join(HERE, "third_party", "QShield"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results_cnn_10step"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = dict(config.PRESETS["followup"])
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    qtk = qnn_toolkit_or_stub(args.qshield_repo)
    os.makedirs(os.path.join(args.out_dir, "raw"), exist_ok=True)
    import torchattacks
    info = {"command": " ".join(sys.argv), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or "cpu",
            "torch": torch.__version__, "torchattacks": torchattacks.__version__,
            "python": platform.python_version(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    for ds in args.datasets:
        eps, K = config.DATASETS[ds]["eps"], config.DATASETS[ds]["n_classes"]
        X_all, y_all = data.load_test_set(ds, args.data_dir)
        bal = data.balanced_indices(y_all, args.seed)
        att = data.stratified_sample(bal, y_all, cfg["n_attack"], args.seed)
        Xa, ya = X_all[att].to(device), y_all[att].to(device)
        out = {"dataset": ds, "eps": eps, "n_attack": int(att.numel()),
               "attack_set_indices_head": [int(i) for i in att[:10]], "checks": {}, "attacks": {"CNN": {}}}

        fu = json.load(open(os.path.join(HERE, "results_adaptive", "raw", f"{ds}.json")))
        de = json.load(open(os.path.join(HERE, "results_verification", "raw", f"{ds}.json")))
        out["checks"]["index_head_matches_followup"] = out["attack_set_indices_head"] == fu["setup"]["attack_set_indices_head"]
        out["checks"]["index_head_matches_default"] = out["attack_set_indices_head"] == de["setup"]["attack_set_indices_head"]

        cnn = qf.load_checkpoint(os.path.join(args.models_dir, config.checkpoint_name(ds, "cnn")), device, qtk)
        clean = atk.predictions(cnn, Xa, 1, args.batch_size)
        stored = torch.tensor(fu["clean_preds_attack_set"]["CNN"], device=device)
        out["checks"]["clean_preds_match_followup"] = bool(torch.equal(clean, stored))
        out["checks"]["clean_preds_mismatches"] = int((clean != stored).sum())

        for name in NAMES:
            attack = atk.build_torchattack(name, cnn, eps, K, cfg)
            adv, sec = atk.run_batched(lambda x, y: attack(x, y), Xa, ya, args.batch_size)
            adv_p = atk.predictions(cnn, adv, 1, args.batch_size)
            res = metrics.attack_metrics(stored, adv_p, ya, sec, per_sample=True)
            res.update({"eps": eps, "eval_passes": 1, "max_linf": (adv - Xa).abs().flatten(1).max(1)[0].max().item()})
            ref = de["attacks"]["CNN"][name]
            res["default_run_aggregate"] = {k: ref.get(k) for k in ("ASR_expected", "RA_expected", "n_attacked")}
            out["attacks"]["CNN"][name] = res
            print(f"{ds} CNN {name}: ASR {res['ASR_expected']:.2f}% (default run {ref['ASR_expected']:.2f}%), "
                  f"RA {res['RA_expected']:.2f}% (default run {ref['RA_expected']:.2f}%), "
                  f"max Linf {res['max_linf'] * 255:.2f}/255")
        print(f"{ds} checks: {out['checks']}")
        json.dump(out, open(os.path.join(args.out_dir, "raw", f"{ds}.json"), "w"), indent=1)

    info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(info, open(os.path.join(args.out_dir, "run_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
