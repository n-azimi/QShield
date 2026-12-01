#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Justification of the reduced attack suites from the results of the adaptive evaluation (no new computation).

For every released checkpoint, the per-sample worst case over the 22 follow-up attacks is compared with the
worst case over the subset of those attacks that corresponds to the suites used here ('core_hybrid',
'sweep_hybrid', 'core_det'). A small gap shows that the new suites reach the worst case of the adaptive evaluation.
Differences in construction: the new suites attack the fixed-projection surrogate with gradients through
the closed-form branch (the follow-up used the detached implementation gradient), which can only make
them stronger.
"""

import os

import numpy as np

from qshield_exp import utils

from . import common

# follow-up attack names that correspond to the entries of the new suites
MAP = {
    "core_det": ["APGD", "APGD_DLR", "APGDT"],
    "core_hybrid": ["APGD_EOT10", "APGD_DLR_EOT10", "PGD100_EOT10", "PGD100_target0_EOT10",
                    "APGD@fixed_noiseoff", "APGD_DLR@fixed_noiseoff", "APGDT@fixed_noiseoff",
                    "APGD@backbone_noiseoff", "APGD_DLR@backbone_noiseoff", "APGDT@backbone_noiseoff",
                    "PGD100@backbone_noiseoff", "PGD100_target0@backbone_noiseoff"],
    "sweep_det": ["APGD", "APGDT"],
    "sweep_hybrid": ["APGD_EOT10", "APGD@fixed_noiseoff", "APGDT@fixed_noiseoff",
                     "APGD@backbone_noiseoff", "APGDT@backbone_noiseoff"],
}


def run(cfg):
    fdir = cfg["paths"]["followup_results_dir"]
    lines = ["VALIDATION OF THE REDUCED ATTACK SUITES AGAINST THE 22-ATTACK WORST CASE OF THE ADAPTIVE EVALUATION",
             "Worst-case robust accuracy (%, selection value) of the released checkpoints on the same 500 images.",
             "gap = suite - full (>= 0; small values mean the suite reaches the worst case of the adaptive evaluation).", ""]
    out = {}
    for ds in common.datasets(cfg):
        s = utils.read_json(os.path.join(fdir, "raw", f"{ds}.json"))
        if s is None:
            lines.append(f"{ds}: follow-up results not found in {fdir}")
            continue
        out[ds] = {}
        y = common.attack_set_labels(cfg, ds, s["setup"]["n_attack"], s["setup"]["seed"])
        lines.append(f"{ds}")
        lines.append(f"  {'model':24s} {'full':>7s} {'core':>7s} {'gap':>6s} {'sweep':>7s} {'gap':>6s}")
        for key in ["CNN"] + [f"QS-{t}-stochastic" for t in common.TOPOLOGIES]:
            wc = s.get("worst_case", {}).get(key, {}).get("all_attacks")
            if wc is None:
                continue
            names = wc["attacks"]
            M = {n: np.array(s["attacks"][key][n]["per_sample_adv_correct"]) for n in names}
            clean = np.array(s["clean_preds_attack_set"][key])
            core_names = MAP["core_det"] if key == "CNN" else MAP["core_hybrid"]
            sweep_names = MAP["sweep_det"] if key == "CNN" else MAP["sweep_hybrid"]
            A = (clean == y[:, None]).mean(1) > 0.5
            ra = lambda sub: float(np.where(A, np.min(np.stack([M[n] for n in sub if n in M]), 0), 0).mean() * 100)
            r_full, r_core, r_sweep = ra(names), ra(core_names), ra(sweep_names)
            rec = {"full": r_full, "core": r_core, "sweep": r_sweep, "gap_core": r_core - r_full,
                   "gap_sweep": r_sweep - r_full, "n_clean_passes": int(clean.shape[1])}
            out[ds][key] = rec
            lines.append(f"  {key:24s} {r_full:7.2f} {r_core:7.2f} {r_core - r_full:6.2f} {r_sweep:7.2f} "
                         f"{r_sweep - r_full:6.2f}")
        lines.append("")
    gaps_c = [r["gap_core"] for d in out.values() for r in d.values()]
    gaps_s = [r["gap_sweep"] for d in out.values() for r in d.values()]
    if gaps_c:
        lines.append(f"Largest gap: core {max(gaps_c):.2f} pp, sweep {max(gaps_s):.2f} pp.")
    common.write_outputs(cfg, "validate_core_suite", "\n".join(lines) + "\n", out)
    return out
