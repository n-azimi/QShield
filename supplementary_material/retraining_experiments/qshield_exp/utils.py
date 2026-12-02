#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Configuration, logging, seeding, atomic file I/O, run lock, and environment records."""

import copy
import hashlib
import json
import logging
import os
import platform
import random
import sys
import time

import numpy as np

try:
    import torch
except ImportError:  # the JSON-only analyses (analysis/) run without PyTorch
    torch = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = logging.getLogger("qshield_exp")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(s):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def apply_sets(cfg, sets):
    """Apply command-line overrides 'a.b.c=value' (value parsed as JSON when possible)."""
    for item in sets or []:
        key, _, val = item.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = _parse_value(val)
    return cfg


def load_config(plan_name, sets=None):
    base = json.load(open(os.path.join(ROOT, "configs", "base.json")))
    plan_path = plan_name if plan_name.endswith(".json") else os.path.join(ROOT, "configs", "plans", f"{plan_name}.json")
    plan = json.load(open(plan_path))
    cfg = deep_merge(base, plan.get("overrides", {}))
    cfg["plan"] = {k: v for k, v in plan.items() if k != "overrides"}
    cfg["plan"]["name"] = os.path.splitext(os.path.basename(plan_path))[0]
    cfg = apply_sets(cfg, sets)
    for k, v in cfg["paths"].items():
        if k.startswith("_"):
            continue
        cfg["paths"][k] = os.path.normpath(v if os.path.isabs(v) else os.path.join(ROOT, v))
    return cfg


def strip_comments(d):
    if isinstance(d, dict):
        return {k: strip_comments(v) for k, v in d.items() if not k.startswith("_")}
    if isinstance(d, list):
        return [strip_comments(v) for v in d]
    return d


def config_hash(obj):
    """Stable short hash of a JSON-serializable object (comments removed)."""
    s = json.dumps(strip_comments(obj), sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def stable_seed(*parts):
    """Deterministic 31-bit seed from arbitrary parts (independent of execution order and of resumes)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except Exception:  # different number of GPUs after a restart
            LOG.warning("could not restore the CUDA RNG state; continuing with the current state")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _replace(tmp, path, retries=10):
    # os.replace is atomic; on Windows it can fail transiently if another process (e.g. an editor or a
    # virus scanner) holds the target open, so retry briefly.
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(0.5 * (i + 1))


def write_json(path, obj):
    ensure_dir(os.path.dirname(path))
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_text(path, text):
    ensure_dir(os.path.dirname(path))
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    _replace(tmp, path)


def torch_save(obj, path):
    ensure_dir(os.path.dirname(path))
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    _replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch is not None and isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------------
# Done markers
# ---------------------------------------------------------------------------
def is_done(directory, expected_hash=None):
    marker = read_json(os.path.join(directory, "DONE.json"))
    if marker is None:
        return False
    if expected_hash is not None and marker.get("config_hash") != expected_hash:
        raise SystemExit(
            f"{directory} holds results produced with a different configuration "
            f"(hash {marker.get('config_hash')}, now {expected_hash}). Results are never overwritten: choose another "
            f"results directory (--results-dir) or move that folder away before rerunning.")
    return True


def mark_done(directory, config_hash_value, extra=None):
    d = {"config_hash": config_hash_value, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    d.update(extra or {})
    write_json(os.path.join(directory, "DONE.json"), d)


def check_or_write_config(directory, cfg_obj):
    """Store the job configuration on first use; refuse to resume a folder written with another one."""
    path = os.path.join(directory, "config.json")
    h = config_hash(cfg_obj)
    old = read_json(path)
    if old is not None and old.get("config_hash") != h:
        raise SystemExit(
            f"{directory} was started with a different configuration (hash {old.get('config_hash')}, now {h}). "
            f"Use another --results-dir, or move the folder away to restart it.")
    if old is None:
        write_json(path, {"config_hash": h, "config": strip_comments(cfg_obj), "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    return h


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(log_dir, name="pipeline"):
    ensure_dir(log_dir)
    path = os.path.join(log_dir, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        h.setFormatter(fmt)
        LOG.addHandler(h)
    return path


def log(msg):
    if LOG.handlers:
        LOG.info(msg)
    else:
        print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ---------------------------------------------------------------------------
# Run lock (PID check on the same host, heartbeat otherwise; works on Windows and Linux without psutil)
# ---------------------------------------------------------------------------
def pid_alive(pid):
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259                          # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    STALE_SECONDS = 900

    def __init__(self, results_dir, ignore=False):
        self.path = os.path.join(results_dir, ".run.lock")
        self.ignore = ignore

    def __enter__(self):
        ensure_dir(os.path.dirname(self.path))
        if os.path.exists(self.path) and not self.ignore:
            age = time.time() - os.path.getmtime(self.path)
            info = read_json(self.path, {}) or {}
            same_host_dead = info.get("host") == platform.node() and info.get("pid") and not pid_alive(info["pid"])
            if same_host_dead:
                log(f"removing stale lock of process {info.get('pid')} (no longer running)")
            elif age < self.STALE_SECONDS:
                raise SystemExit(
                    f"Another pipeline process appears to be running on this results folder "
                    f"(lock {self.path}, pid {info.get('pid')}, last heartbeat {age:.0f} s ago). "
                    f"If no other process is running, wait {self.STALE_SECONDS // 60} minutes or pass --ignore-lock.")
        self.beat()
        return self

    def beat(self):
        write_json(self.path, {"pid": os.getpid(), "host": platform.node(), "heartbeat": time.time()})

    def __exit__(self, *exc):
        try:
            os.remove(self.path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Environment record
# ---------------------------------------------------------------------------
def environment_info(device):
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "device": str(device),
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        p = torch.cuda.get_device_properties(torch.device(device))
        info.update({"gpu": p.name, "gpu_memory_gb": round(p.total_memory / 1024 ** 3, 2)})
    for mod in ("torchvision", "torchattacks", "pennylane", "medmnist", "numpy", "scipy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def fmt_hours(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"
