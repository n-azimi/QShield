#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Shared helpers of the analysis scripts: locating results, loading per-sample vectors, statistics, output."""

import glob
import math
import os

import numpy as np

from qshield_exp import utils

TOPOLOGIES = ["None", "Linear", "Star", "Full"]


def results(cfg, *parts):
    return os.path.join(cfg["paths"]["results_dir"], *parts)


def out_dir(cfg):
    return utils.ensure_dir(results(cfg, "analysis"))


def datasets(cfg):
    return [d for d in cfg["plan"].get("datasets", list(cfg["datasets"]))]


def eps_label(e):
    return f"eps{e:g}"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def trained_seeds(cfg, ds, arm):
    base = results(cfg, ds, "models", arm)
    seeds = []
    for d in sorted(glob.glob(os.path.join(base, "seed*"))):
        if os.path.exists(os.path.join(d, "DONE.json")):
            seeds.append(int(os.path.basename(d)[4:]))
    return sorted(seeds)


def clean_test(cfg, ds, arm, seed):
    return utils.read_json(results(cfg, ds, "models", arm, f"seed{seed}", "clean_test.json"))


def history(cfg, ds, arm, seed):
    return utils.read_json(results(cfg, ds, "models", arm, f"seed{seed}", "history.json"))


def eval_dir(cfg, ds, model_id, label):
    return results(cfg, ds, "eval", *model_id.split("/"), label)


def worst(cfg, ds, model_id, label, view="deployed"):
    """Worst-case record of a view of a finished evaluation, or None."""
    d = eval_dir(cfg, ds, model_id, label)
    if not os.path.exists(os.path.join(d, "DONE.json")):
        return None
    return utils.read_json(os.path.join(d, "worst_case", f"{view}.json"))


def attack_record(cfg, ds, model_id, label, view, attack):
    return utils.read_json(os.path.join(eval_dir(cfg, ds, model_id, label), "attacks", view, f"{attack}.json"))


LABELS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worst_case_30", "attack_set_labels.json")


def attack_set_labels(cfg, ds, n_attack=None, test_seed=None):
    """Labels of the attack set (optionally of another size/seed, e.g. the adaptive evaluation's 500 images).

    Without torch or the downloaded test sets, the labels of the standard attack set (500 images, seed 0) are read
    from worst_case_30/attack_set_labels.json, which stores the same test indices and labels."""
    import copy
    c = cfg
    if n_attack is not None or test_seed is not None:
        c = copy.deepcopy(cfg)
        if n_attack is not None:
            c["evaluation"]["n_attack"] = n_attack
        if test_seed is not None:
            c["evaluation"]["test_seed"] = test_seed
    try:
        from qshield_exp import data
        return data.DatasetBundle(c, ds).ya.numpy()
    except (ImportError, OSError, RuntimeError) as e:
        if (c["evaluation"]["n_attack"], c["evaluation"]["test_seed"]) != (500, 0) or not os.path.exists(LABELS_JSON):
            raise
        utils.log(f"attack set labels of {ds}: test set not loadable ({type(e).__name__}); using attack_set_labels.json")
        import json
        return np.array(json.load(open(LABELS_JSON))[ds]["labels"])


def same_attack_set_as_followup(cfg, s):
    return cfg["evaluation"]["n_attack"] == s["setup"]["n_attack"] and cfg["evaluation"]["test_seed"] == s["setup"]["seed"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def boot_idx(n, n_boot=10000, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci_of_vector(v, idx):
    v = np.asarray(v, float)
    b = v[idx].mean(1)
    return float(v.mean() * 100), float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100)


def t_ci(values, conf=0.95):
    """Mean and t-based confidence interval of a small sample (e.g. per-seed values)."""
    v = np.asarray(values, float)
    n = len(v)
    if n < 2:
        return float(v.mean()) if n else float("nan"), float("nan"), float("nan")
    from scipy import stats
    half = stats.t.ppf(0.5 + conf / 2, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def sign_flip_p(diffs):
    """Exact two-sided sign-flip (paired permutation) p-value of the mean of paired differences."""
    d = np.asarray(diffs, float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())


def hierarchical_diff(vecs_a, vecs_b, n_boot=10000, seed=0, chunk=500):
    """
    Difference of mean robust accuracy between two arms (lists of per-seed per-image vectors on the same
    images). Two-level bootstrap: images resampled jointly for all models, seeds resampled within each arm.
    Captures both test-sample and training-seed variability.
    """
    A, B = np.asarray(vecs_a, float), np.asarray(vecs_b, float)
    rng = np.random.default_rng(seed)
    N = A.shape[1]
    out = []
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        img = rng.integers(0, N, (m, N))
        pa = A[:, img].mean(2)                     # (seeds_A, m): per-seed means on the resampled images
        pb = B[:, img].mean(2)
        sa = rng.integers(0, len(A), (m, len(A)))
        sb = rng.integers(0, len(B), (m, len(B)))
        cols = np.arange(m)[:, None]
        out.append(pa.T[cols, sa].mean(1) - pb.T[cols, sb].mean(1))
    out = np.concatenate(out)
    d = A.mean() - B.mean()
    return float(d * 100), float(np.percentile(out, 2.5) * 100), float(np.percentile(out, 97.5) * 100)


def mean_sd(values):
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0:
        return None, None
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def fmt_ci(t, nd=2, sign=True):
    if t is None:
        return "-"
    m, lo, hi = t
    s = "+" if sign else ""
    return f"{m:{s}.{nd}f} [{lo:{s}.{nd}f}, {hi:{s}.{nd}f}]"


def write_outputs(cfg, name, text, data):
    d = out_dir(cfg)
    utils.write_text(os.path.join(d, f"{name}.txt"), text)
    utils.write_json(os.path.join(d, f"{name}.json"), data)
    return os.path.join(d, f"{name}.txt")


def write_dat(cfg, name, header, rows):
    """Whitespace-separated table for pgfplots (figures of the manuscript read figures/data/*.dat)."""
    d = utils.ensure_dir(os.path.join(out_dir(cfg), "dat"))
    lines = [" ".join(header)] + [" ".join("nan" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
                                           for v in r) for r in rows]
    utils.write_text(os.path.join(d, f"{name}.dat"), "\n".join(lines) + "\n")
