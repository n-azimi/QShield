#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
E4: convergence attacks on the original models, merged image by image with the results of the adaptive evaluation.

View mapping (same 500 images, same fixed projection seed):
    follow-up 'CNN'                         -> released/CNN       'deployed'
    follow-up 'QS-<t>-stochastic'           -> released/QS-<t>    'deployed'
    follow-up 'QS-<t>-stochastic_noiseoff'  ->                    'noiseoff'
    follow-up 'QS-<t>-fixed_noiseoff'       ->                    'fixeddiff' (same deterministic model; the new
                                                                   attacks differentiate through the closed form)
    follow-up 'QS-<t>-backbone_noiseoff'    ->                    'backbone'
The attacked set is the follow-up's (majority of its stored clean passes correct), so 'RA_old' equals the
worst case of the adaptive evaluation and 'RA_merged' is the worst case over the attacks of the adaptive evaluation plus the new attacks.
"""

import os

import numpy as np

from qshield_exp import utils

from . import common

MAP = {"deployed": "stochastic", "noiseoff": "stochastic_noiseoff", "fixeddiff": "fixed_noiseoff",
       "backbone": "backbone_noiseoff"}


def _old(s, key, y):
    names = s["worst_case"][key]["all_attacks"]["attacks"] if key in s.get("worst_case", {}) else \
        [n for n in s["attacks"].get(key, {})]
    M = np.array([s["attacks"][key][n]["per_sample_adv_correct"] for n in names])
    A = (np.array(s["clean_preds_attack_set"][key]) == y[:, None]).mean(1) > 0.5
    return names, M, A


def _new(cfg, ds, mid, label, view):
    d = os.path.join(common.eval_dir(cfg, ds, mid, label), "attacks", view)
    if not os.path.isdir(d):
        return [], None
    names = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))
    M = np.array([utils.read_json(os.path.join(d, f"{n}.json"))["per_sample_adv_correct"] for n in names])
    return names, M


def run(cfg):
    fdir = cfg["paths"]["followup_results_dir"]
    lines = ["E4  CONVERGENCE ATTACKS ON THE ORIGINAL MODELS (merged with the adaptive evaluation)",
             "RA (%) = per-sample worst-case robust accuracy over the attacked set of the adaptive evaluation.",
             "old: 22-attack (QShield) / 6-attack (CNN) worst case; new: the E4 attacks alone; merged: both.", ""]
    out = {}
    for ds in common.datasets(cfg):
        s = utils.read_json(os.path.join(fdir, "raw", f"{ds}.json"))
        label = f"strengthen_{common.eps_label(cfg['datasets'][ds]['eps_255'])}"
        if s is None:
            continue
        if not common.same_attack_set_as_followup(cfg, s):
            lines.append(f"{ds}: the attack set of this plan (n_attack = {cfg['evaluation']['n_attack']}) differs from the "
                         f"follow-up run ({s['setup']['n_attack']}); merging is impossible. New attacks alone:")
            for which in ["CNN"] + common.TOPOLOGIES:
                mid = f"released/{'CNN' if which == 'CNN' else 'QS-' + which}"
                w = common.worst(cfg, ds, mid, label)
                if w:
                    lines.append(f"  {mid:20s} RA (new attacks only) {w['RA_selection']:.2f}")
            lines.append("")
            continue
        y = common.attack_set_labels(cfg, ds)
        res, vec = {}, {}
        models_present = []
        for which in ["CNN"] + common.TOPOLOGIES:
            mid = f"released/{'CNN' if which == 'CNN' else 'QS-' + which}"
            if not os.path.exists(os.path.join(common.eval_dir(cfg, ds, mid, label), "DONE.json")):
                continue
            models_present.append(which)
            views = ["deployed"] if which == "CNN" else ["deployed", "noiseoff", "fixeddiff", "backbone"]
            for v in views:
                key = "CNN" if which == "CNN" else f"QS-{which}-{MAP[v]}"
                if key not in s["attacks"]:
                    continue
                old_names, M_old, A = _old(s, key, y)
                new_names, M_new = _new(cfg, ds, mid, label, v)
                r_old = np.where(A, M_old.min(0), 0.0)
                r_merged = r_old if M_new is None else np.where(A, np.minimum(M_old.min(0), M_new.min(0)), 0.0)
                r_new = None if M_new is None else np.where(A, M_new.min(0), 0.0)
                wins = {}
                if M_new is not None:
                    allM = np.concatenate([M_old, M_new])
                    allN = old_names + new_names
                    choice = allM.argmin(0)
                    for j, n in enumerate(allN):
                        c = int(((choice == j) & A & (allM[j] < 1)).sum())
                        if c:
                            wins[n if j >= len(old_names) else f"old:{n}"] = c
                rec = {"RA_old": float(r_old.mean() * 100), "RA_merged": float(r_merged.mean() * 100),
                       "RA_new_only": None if r_new is None else float(r_new.mean() * 100),
                       "drop_pp": float((r_old.mean() - r_merged.mean()) * 100),
                       "RA_merged_class0": float(r_merged[y == 0].mean() * 100),
                       "RA_merged_other": float(r_merged[y != 0].mean() * 100),
                       "RA_old_class0": float(r_old[y == 0].mean() * 100), "wins": wins,
                       "new_attacks": new_names,
                       "per_attack_new_RA": {n: float(np.where(A, M_new[j], 0).mean() * 100)
                                             for j, n in enumerate(new_names)} if M_new is not None else {}}
                res[f"{which}:{v}"] = rec
                vec[(which, v)] = r_merged
        if not models_present:
            continue
        out[ds] = {"models": res}
        lines += ["=" * 100, ds, "=" * 100]
        lines.append(f"  {'model:view':22s} {'RA_old':>7s} {'RA_new':>7s} {'merged':>7s} {'drop':>6s} {'cls0':>6s} "
                     f"{'other':>6s}  strongest new attacks (images won)")
        for k, r in res.items():
            top = sorted(((n, c) for n, c in r["wins"].items() if not n.startswith("old:")), key=lambda t: -t[1])[:3]
            lines.append(f"  {k:22s} {r['RA_old']:7.2f} {common.fmt(r['RA_new_only']):>7s} {r['RA_merged']:7.2f} "
                         f"{r['drop_pp']:6.2f} {r['RA_merged_class0']:6.2f} {r['RA_merged_other']:6.2f}  "
                         + ", ".join(f"{n} ({c})" for n, c in top))
        # updated decomposition (Table 'ablation' of the manuscript) with the merged worst case
        idx = common.boot_idx(len(y))
        if ("CNN", "deployed") in vec:
            lines.append("")
            lines.append("  Decomposition of the gain over the CNN with the merged worst case (pp, 95% paired bootstrap CI):")
            terms = [("total", "deployed", None), ("(i) backbone", "backbone", None), ("(ii) fusion, fixed", "fixeddiff", "backbone"),
                     ("(iii) random projection", "noiseoff", "fixeddiff"), ("(iv) input noise", "deployed", "noiseoff")]
            out[ds]["decomposition"] = {}
            for name, va, vb in terms:
                cells, ds_vecs = [], []
                for t in common.TOPOLOGIES:
                    if (t, va) in vec and ((t, vb) in vec if vb else True):
                        d = vec[(t, va)] - (vec[(t, vb)] if vb else vec[("CNN", "deployed")])
                        ci = common.ci_of_vector(d, idx)
                        out[ds]["decomposition"][f"{t}:{name}"] = ci
                        cells.append(common.fmt_ci(ci, 1))
                        ds_vecs.append(d)
                    else:
                        cells.append("-")
                if ds_vecs:
                    ci = common.ci_of_vector(np.mean(ds_vecs, 0), idx)
                    out[ds]["decomposition"][f"mean:{name}"] = ci
                    cells.append(common.fmt_ci(ci, 1))
                lines.append(f"    {name:24s} " + " | ".join(f"{c:>20s}" for c in cells))
            lines.append(f"    {'':24s} " + " | ".join(f"{t:>20s}" for t in common.TOPOLOGIES + ['mean']))
        # diagnostics asked for by the review
        lines.append("")
        lines.append("  Diagnostics (RA of single attacks on the deployed model, %):")
        for t in common.TOPOLOGIES:
            r = res.get(f"{t}:deployed")
            if not r:
                continue
            pa = r["per_attack_new_RA"]
            key = f"QS-{t}-stochastic"
            old = {n: float(np.where(_old(s, key, y)[2], np.array(s["attacks"][key][n]["per_sample_adv_correct"]), 0).mean() * 100)
                   for n in ("APGD_DLR_EOT10", "APGD_EOT10", "APGDT@fixed_noiseoff") if n in s["attacks"][key]}
            lines.append(f"    QS-{t}: APGD-T on the deployed model (EOT) {common.fmt(pa.get('APGDT_EOT5'))} vs transferred from "
                         f"the detached fixed surrogate {common.fmt(old.get('APGDT@fixed_noiseoff'))}; margin loss "
                         f"{common.fmt(pa.get('PGD_MARGIN_EOT'))} vs APGD-DLR {common.fmt(old.get('APGD_DLR_EOT10'))} vs "
                         f"APGD-CE {common.fmt(old.get('APGD_EOT10'))}; class-0 RA old {r['RA_old_class0']:.2f} -> merged "
                         f"{r['RA_merged_class0']:.2f}")
        lines.append("")
    common.write_outputs(cfg, "E4_attack_strength", "\n".join(lines) + "\n", out)
    return out
