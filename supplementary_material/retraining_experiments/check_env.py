#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Check of the environment (run before the pipeline). Changes nothing in the environment.

    python check_env.py                 # all checks
    python check_env.py --skip-weights  # do not try to fetch the ImageNet ResNet-18 weights

Checks: package versions against those used for the experiments; CUDA and GPU memory;
data files, original checkpoints, the QShield clone, and the adaptive-evaluation results; the ImageNet weights needed for
training from scratch; that the closed-form QShield used here reproduces the original PennyLane model under
identical random draws (on a released checkpoint and on a freshly built model); gradient throughput; free disk.
Writes results/_status/check_env.json.
"""

import argparse
import importlib
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPECTED = {"python": "3.12", "torch": "2.5.1", "torchvision": "0.20.1", "torchattacks": "3.5.1",
            "pennylane": "0.42.1", "medmnist": "3.0.2"}
REQUIRED = ["torch", "torchvision", "torchattacks", "pennylane", "medmnist", "numpy", "scipy"]

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"
report = {"checks": []}


def say(level, msg):
    print(f"[{level}] {msg}", flush=True)
    report["checks"].append({"level": level.strip(), "message": msg})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="core")
    ap.add_argument("--skip-weights", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import platform
    v = platform.python_version()
    say(OK if v.startswith(EXPECTED["python"]) else WARN, f"Python {v} (experiments: {EXPECTED['python']}.x)")
    versions = {}
    for m in REQUIRED:
        try:
            versions[m] = importlib.import_module(m).__version__
        except Exception as e:
            say(FAIL, f"package {m} cannot be imported: {e}")
            versions[m] = None
            continue
        exp = EXPECTED.get(m)
        same = exp is None or versions[m].split("+")[0] == exp
        say(OK if same else WARN, f"{m} {versions[m]}" + ("" if same else f" (experiments used {exp})"))
    report["versions"] = versions
    if versions.get("torchattacks") and versions["torchattacks"] != "3.5.1":
        say(WARN, "torchattacks differs from 3.5.1: APGD/APGD-T defaults may differ from those of the experiments")
    if any(versions[m] is None for m in REQUIRED):
        say(FAIL, "missing packages; nothing was installed. See README.md, section 'Environment'.")
        return finish(1)

    import torch
    from qshield_exp import utils
    cfg = utils.load_config(args.plan)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        say(OK, f"CUDA {torch.version.cuda}, GPU {p.name}, {total / 1024 ** 3:.1f} GB total, {free / 1024 ** 3:.1f} GB free")
        if total / 1024 ** 3 < 5.5:
            say(WARN, "less than 6 GB of GPU memory: use --set evaluation.batch_size=32 if attacks run out of memory")
    else:
        say(WARN, "CUDA not available: the pipeline would run on the CPU (very slow)")

    P = cfg["paths"]
    for k in ("data_dir", "released_models_dir", "qshield_repo", "followup_results_dir"):
        say(OK if os.path.isdir(P[k]) else FAIL, f"paths.{k} = {P[k]}" + ("" if os.path.isdir(P[k]) else " (missing)"))
    from qshield_exp import released
    missing = []
    for ds, d in cfg["datasets"].items():
        for w in ["cnn", "dnn"]:
            f = released.checkpoint_name(d["tag"], w)
            if not os.path.exists(os.path.join(P["released_models_dir"], f)):
                missing.append(f)
        for t in cfg["topologies"].values():
            f = released.checkpoint_name(d["tag"], "qnn", t)
            if not os.path.exists(os.path.join(P["released_models_dir"], f)):
                missing.append(f)
    say(OK if not missing else WARN, "original checkpoints: " + ("all 18 present" if not missing else f"missing {missing}"))
    for ds in cfg["datasets"]:
        f = os.path.join(P["followup_results_dir"], "raw", f"{ds}.json")
        say(OK if os.path.exists(f) else WARN, f"adaptive-evaluation results {ds}: " + ("present" if os.path.exists(f) else
            "missing (E4 merging and suite validation need them)"))

    # data: load test and training splits once (cached in results/_cache)
    from qshield_exp import data
    for ds in cfg["datasets"]:
        try:
            t0 = time.time()
            b = data.DatasetBundle(cfg, ds)
            X, y = b.train_split()
            chk = data.check_attack_set(b, P["followup_results_dir"])
            say(OK, f"{ds}: test {tuple(b.X_test.shape)}, train {tuple(X.shape)}, balanced test {b.bal_test.numel()}, "
                    f"attack set {b.att.numel()}" + (" (identical to the adaptive evaluation)" if chk else "")
                    + f" [{time.time() - t0:.0f} s]")
        except SystemExit as e:
            say(FAIL, f"{ds}: {e}")
        except Exception as e:
            say(FAIL, f"{ds}: data could not be loaded: {type(e).__name__}: {e}")

    if not args.skip_weights:
        try:
            from torchvision import models as tvm
            tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
            say(OK, "ImageNet ResNet-18 weights available (torch hub cache)")
        except Exception as e:
            say(FAIL, f"ImageNet ResNet-18 weights could not be loaded ({type(e).__name__}: {e}). Training from scratch "
                      f"needs them (the notebook's initialization). Download resnet18-f37072fd.pth into the torch hub "
                      f"cache (torch.hub.get_dir()/checkpoints).")

    # equivalence with the original PennyLane implementation
    try:
        sys.path.insert(0, os.path.join(HERE, "tests"))
        import test_equivalence
        r1 = test_equivalence.check_fresh_model(device="cpu")
        say(OK if r1["max_abs_diff_prob"] < 1e-5 else FAIL,
            f"closed form vs PennyLane, freshly built model: max |dp| = {r1['max_abs_diff_prob']:.2e}, "
            f"identical argmax in {r1['argmax_identical']}/{r1['runs']} runs")
        r2 = test_equivalence.check_released(cfg, device="cpu")
        if r2:
            say(OK if r2["max_abs_diff_prob"] < 1e-4 else FAIL,
                f"closed form vs PennyLane, original model {r2['checkpoint']}: max |dp| = {r2['max_abs_diff_prob']:.2e}")
        report["equivalence"] = {"fresh": r1, "released": r2}
    except Exception as e:
        say(FAIL, f"equivalence check failed: {type(e).__name__}: {e}")

    # throughput
    try:
        from qshield_exp import attacks as atk, models
        ds = "CIFAR10"
        b = data.DatasetBundle(cfg, ds)
        m = models.build_from_arm(cfg["arms"]["qshield"], cfg["datasets"][ds], cfg["qshield"], cfg["topologies"],
                                  pretrained=False).to(dev).eval()
        v = models.views_for(m, 1000)["deployed"]
        rate = atk.throughput(v, b.Xa, b.ya, cfg["evaluation"]["batch_size"])
        say(OK, f"gradient throughput of a CIFAR-10 QShield model on {dev}: {rate:.0f} input gradients/s "
                f"(adaptive evaluation: about 3,700-5,700/s on the RTX 4050)")
        report["throughput"] = rate
    except Exception as e:
        say(WARN, f"throughput test failed: {type(e).__name__}: {e}")

    free = shutil.disk_usage(HERE).free / 1024 ** 3
    say(OK if free > 25 else WARN, f"free disk space: {free:.0f} GB (core plan needs about 10-15 GB, extended about 25 GB)")
    return finish(0)


def finish(code):
    from qshield_exp import utils
    try:
        cfg = utils.load_config("core")
        utils.write_json(os.path.join(cfg["paths"]["results_dir"], "_status", "check_env.json"), report)
    except Exception:
        pass
    fails = [c for c in report["checks"] if c["level"] == "FAIL"]
    print("\n" + ("All essential checks passed." if not fails else f"{len(fails)} check(s) FAILED; see above."))
    return code if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
