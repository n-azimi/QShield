#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Analysis of the redesign experiments (preregistration/redesign_plan.md). The comparisons and decision rules are those of the plan.

Gate 1: g1_* arms (results_redesign/) against the core-plan arms qshield, cnn_noise, qshield_uniform,
        qshield_globalalpha (plan key reference_results_dir, read only), seeds 0-2, paper budgets.
Gate 2: g2_* arms on CIFAR-10 at 8/255 (primary) and 2/255; writes G2_decision.json (proceed to gate 3 or not).
Gate 3: claim criteria per dataset against PGD-AT, TRADES, and the Fourier surrogate.

Robust accuracy (RA) is the per-sample worst case over the attacks of each evaluation (selection value).
Differences: two-level bootstrap over images and seeds (common.hierarchical_diff), plus the paired-by-seed mean
with a t-based 95% CI. Comparisons are unadjusted; their number is printed.
"""

import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from qshield_exp import utils  # noqa: E402

from . import common  # noqa: E402

G1_REFS = ["qshield", "cnn_noise", "qshield_uniform", "qshield_globalalpha"]
G1_SEEDS = [0, 1, 2]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _cfg_for(cfg, results_dir):
    c = copy.deepcopy(cfg)
    c["paths"]["results_dir"] = results_dir
    return c


def _record(c, ds, arm, seed, labels, y):
    """Clean, delegation, robustness, and training-dynamics summaries of one trained model."""
    rec = {"arm": arm, "seed": seed}
    ct = common.clean_test(c, ds, arm, seed) or {}
    if "deployed" in ct:
        rec["CA"] = ct["deployed"]["acc_expected"]
        rec["CA_by_class"] = ct["deployed"].get("acc_by_class")
    if "backbone" in ct:
        bc = ct["backbone"].get("acc_by_class") or []
        rec["CA_backbone"] = ct["backbone"]["acc_expected"]
        rec["CA_backbone_by_class"] = bc
        if bc and bc[0] is not None:
            others = [v for v in bc[1:] if v is not None]
            rec["delegation_gap"] = float(np.mean(others) - bc[0])
            rec["CA_backbone_class0"] = bc[0]
    h = common.history(c, ds, arm, seed) or {}
    last = (h.get("epochs") or [{}])[-1]
    if "alpha_below_half_by_class" in last:
        rec["alpha_below_half_class0"] = last["alpha_below_half_by_class"][0] * 100
    for k in ("gamma", "quantum_term_abs_mean", "quantum_term_mean"):
        if k in last:
            rec[k] = last[k]
    rec["train_seconds"] = h.get("train_seconds_total")
    vecs = {}
    for label in labels:
        d = common.eval_dir(c, ds, f"{arm}/seed{seed}", label)
        if not os.path.exists(os.path.join(d, "DONE.json")):
            continue
        for view in ("deployed", "backbone"):
            w = utils.read_json(os.path.join(d, "worst_case", f"{view}.json"))
            if w is None:
                continue
            r = np.asarray(w["per_sample_robust"], float)
            vecs[(label, view)] = r
            rec[f"RA_{label}_{view}"] = float(r.mean() * 100)
            if view == "deployed":
                rec[f"RA_{label}_class0"] = float(r[y == 0].mean() * 100)
                rec[f"RA_{label}_other"] = float(r[y != 0].mean() * 100)
        cl = utils.read_json(os.path.join(d, "clean", "deployed.json"))
        if cl is not None:
            p = np.asarray(cl["preds"])
            vecs[(label, "clean")] = (p == y[:, None]).mean(1)
    return rec, vecs


def _collect(c, ds, arms, seeds, labels, y):
    out = {}
    for arm in arms:
        avail = [s for s in common.trained_seeds(c, ds, arm) if seeds is None or s in seeds]
        if not avail:
            continue
        recs, vecs = zip(*[_record(c, ds, arm, s, labels, y) for s in avail])
        out[arm] = {"records": list(recs), "vectors": list(vecs)}
    return out


def _diff(arms, a, b, key):
    """Two-level bootstrap and paired-by-seed difference of the per-sample vectors `key` of arms a and b."""
    if a not in arms or b not in arms:
        return None
    A = {r["seed"]: v[key] for r, v in zip(arms[a]["records"], arms[a]["vectors"]) if key in v}
    B = {r["seed"]: v[key] for r, v in zip(arms[b]["records"], arms[b]["vectors"]) if key in v}
    if not A or not B:
        return None
    paired = sorted(set(A) & set(B))
    diffs = [(A[s].mean() - B[s].mean()) * 100 for s in paired]
    res = {"A": a, "B": b, "key": list(key), "seeds_A": sorted(A), "seeds_B": sorted(B), "paired_seeds": paired,
           "mean_A": float(np.mean([v.mean() for v in A.values()]) * 100),
           "mean_B": float(np.mean([v.mean() for v in B.values()]) * 100),
           "hierarchical": common.hierarchical_diff(list(A.values()), list(B.values()))}
    if len(paired) >= 2:
        res["paired_t"] = common.t_ci(diffs)
        res["paired_diffs"] = diffs
    return res


def _subset(arms, mask):
    out = {}
    for arm, a in arms.items():
        out[arm] = {"records": a["records"], "vectors": [{k: v[mask] for k, v in vs.items()} for vs in a["vectors"]]}
    return out


def _summary_line(arm, a, keys):
    cells = []
    for k in keys:
        m, sd = common.mean_sd([r.get(k) for r in a["records"]])
        cells.append(f"{common.fmt(m)}+-{common.fmt(sd)}" if m is not None else "-")
    return f"  {arm + ' [' + str(len(a['records'])) + ']':24s} " + " ".join(f"{c:>16s}" for c in cells)


def _cmp_line(tag, res):
    if res is None:
        return f"  {tag:52s} (not available)"
    return (f"  {tag:52s} {common.fmt_ci(res['hierarchical']):>26s} {common.fmt_ci(res.get('paired_t')):>26s} "
            f"{len(res['paired_seeds'])}/{len(res['seeds_A'])}/{len(res['seeds_B'])}")


HEADER = (f"  {'comparison (A - B, pp)':52s} {'two-level bootstrap 95% CI':>26s} {'paired-by-seed t 95% CI':>26s} "
          f"{'seeds':>7s}")


# ---------------------------------------------------------------------------
# Gate 1
# ---------------------------------------------------------------------------
def gate1(cfg):
    lines = ["REDESIGN GATE 1: CLASS-0 FIX ON THE RELEASED ARCHITECTURE (core suite, paper budgets, 500 images)",
             "Arms: g1_fix (Pauli readout + residual fusion), g1_resid_probs (residual fusion, original outcome",
             "probabilities), g1_gate_pauli (learned symmetric prior in the original alpha-gated fusion). References from",
             f"{cfg['plan'].get('reference_results_dir', 'results')}/ (seeds {G1_SEEDS}).",
             "delegation_gap = backbone accuracy on classes 1..K-1 (mean) minus backbone accuracy on class 0 (pp).", ""]
    ref_dir = os.path.join(os.path.dirname(cfg["paths"]["results_dir"]), cfg["plan"].get("reference_results_dir", "results"))
    cref = _cfg_for(cfg, ref_dir)
    out, decision = {}, {"criteria": {}, "pass": True}
    g1_arms = [a for a in cfg["plan"]["train"]]
    for ds in common.datasets(cfg):
        label = f"main_{common.eps_label(cfg['datasets'][ds]['eps_255'])}"
        y = common.attack_set_labels(cfg, ds)
        arms = _collect(cfg, ds, g1_arms, G1_SEEDS, [label], y)
        arms.update(_collect(cref, ds, G1_REFS, G1_SEEDS, [label], y))
        if not arms:
            continue
        lines += ["=" * 112, ds, "=" * 112]
        keys = ["CA", "CA_backbone_class0", "delegation_gap", f"RA_{label}_deployed", f"RA_{label}_class0",
                f"RA_{label}_other", "alpha_below_half_class0", "gamma"]
        lines.append(f"  {'arm':24s} " + " ".join(f"{k.replace(label + '_', ''):>16s}" for k in keys))
        for arm, a in arms.items():
            lines.append(_summary_line(arm, a, keys))
        lines.append("")
        lines.append(HEADER)
        cmp = {}
        key = (label, "deployed")
        mask0, masko = y == 0, y != 0
        for tag, A, B, sub in [("C1 RA g1_fix - qshield", "g1_fix", "qshield", None),
                               ("C1 RA g1_fix - qshield (class 0)", "g1_fix", "qshield", mask0),
                               ("C1 RA g1_fix - qshield (other classes)", "g1_fix", "qshield", masko),
                               ("C2 RA g1_fix - cnn_noise", "g1_fix", "cnn_noise", None),
                               ("C3 RA g1_resid_probs - qshield", "g1_resid_probs", "qshield", None),
                               ("C3 RA g1_gate_pauli - qshield", "g1_gate_pauli", "qshield", None),
                               ("    RA g1_fix - qshield_uniform", "g1_fix", "qshield_uniform", None),
                               ("    RA g1_fix - qshield_globalalpha", "g1_fix", "qshield_globalalpha", None)]:
            res = _diff(arms if sub is None else _subset(arms, sub), A, B, key)
            cmp[tag] = res
            lines.append(_cmp_line(tag, res))
        # clean accuracy and delegation gap, paired by seed
        lines.append("")
        for k in ("CA", "delegation_gap"):
            for A, B in (("g1_fix", "qshield"), ("g1_resid_probs", "qshield"), ("g1_gate_pauli", "qshield")):
                if A in arms and B in arms:
                    ra = {r["seed"]: r.get(k) for r in arms[A]["records"]}
                    rb = {r["seed"]: r.get(k) for r in arms[B]["records"]}
                    ps = [s for s in sorted(set(ra) & set(rb)) if ra[s] is not None and rb[s] is not None]
                    d = [ra[s] - rb[s] for s in ps]
                    t = common.t_ci(d) if len(d) >= 2 else None
                    cmp[f"{k} {A} - {B}"] = {"paired_t": t, "paired_diffs": d}
                    lines.append(f"  {k + ' ' + A + ' - ' + B:52s} paired-by-seed t 95% CI {common.fmt_ci(t)}  ({len(d)} seeds)")
        # decision rule
        gaps = [r.get("delegation_gap") for r in arms.get("g1_fix", {}).get("records", [])]
        crit_gap = bool(gaps) and all(g is not None and g < 10 for g in gaps)
        ra = cmp.get("C1 RA g1_fix - qshield")
        crit_ra = ra is not None and ra["hierarchical"][1] > -3.0
        complete = len(gaps) == len(G1_SEEDS) and ra is not None and len(ra["paired_seeds"]) == len(G1_SEEDS)
        decision["criteria"][ds] = {"delegation_gap_below_10_all_seeds": crit_gap, "gaps": gaps,
                                    "RA_noninferiority_lower_bound_gt_minus3": crit_ra,
                                    "RA_diff": ra["hierarchical"] if ra else None, "complete": complete}
        decision["pass"] = decision["pass"] and crit_gap and crit_ra and complete
        lines.append("")
        lines.append(f"  Decision rule on {ds}: delegation gap < 10 pp on every seed: {crit_gap} {['%.1f' % g for g in gaps if g is not None]}; "
                     f"RA difference lower bound > -3 pp: {crit_ra}; complete: {complete}")
        lines.append("")
        out[ds] = {"arms": {a: v["records"] for a, v in arms.items()}, "comparisons": cmp}
    lines.append(f"GATE 1 {'PASSES' if decision['pass'] else 'DOES NOT PASS (or is incomplete)'} under the pre-specified rule.")
    lines.append(f"({sum(1 for d in out.values() for _ in d['comparisons'])} comparisons in total, unadjusted.)")
    out["decision"] = decision
    common.write_outputs(cfg, "G1_class0_fix", "\n".join(lines) + "\n", out)
    utils.write_json(os.path.join(common.out_dir(cfg), "G1_decision.json"), decision)
    return out


# ---------------------------------------------------------------------------
# Gates 2 and 3
# ---------------------------------------------------------------------------
def _labels(cfg, ds):
    e = cfg["datasets"][ds]["eps_255"]
    extra = [x for x in cfg["plan"].get("eval_eps", {}).get(ds, []) if x != e]
    return [f"main_{common.eps_label(e)}"] + [f"main_{common.eps_label(x)}" for x in extra]


def _arms_table(lines, arms, labels):
    keys = ["CA"] + [f"RA_{l}_deployed" for l in labels] + [f"RA_{labels[0]}_backbone", "gamma", "train_seconds"]
    lines.append(f"  {'arm':24s} " + " ".join(f"{k.replace('_deployed', ''):>16s}" for k in keys))
    for arm, a in arms.items():
        lines.append(_summary_line(arm, a, keys))
    lines.append("  (RA_<label>_backbone: the classical-only view, gamma = 0, under APGD-CE and APGD-T)")
    lines.append("")


def gate2(cfg):
    lines = ["REDESIGN GATE 2: QUANTUM VS CLASSICAL HEADS UNDER PGD-AT (CIFAR-10, CIFAR-style ResNet-18)",
             "RA: per-sample worst case over APGD-CE, APGD-DLR, APGD-T, Square (5,000 queries), and transfers from the",
             "classical-only view; 1,000 test images. CA: full test set.", ""]
    out = {}
    decision = {"proceed_to_gate3": False}
    arm_names = list(cfg["plan"]["train"])
    for ds in common.datasets(cfg):
        labels = _labels(cfg, ds)
        y = common.attack_set_labels(cfg, ds)
        arms = _collect(cfg, ds, arm_names, None, labels, y)
        if not arms:
            continue
        lines += ["=" * 112, ds, "=" * 112]
        _arms_table(lines, arms, labels)
        lines.append(HEADER)
        cmp = {}
        for label in labels:
            k = (label, "deployed")
            tags = [(f"{'PRIMARY ' if label == labels[0] else ''}RA qhead - fourier @ {label}", "g2_qhead_at", "g2_fourier_at", k),
                    (f"RA qhead - mlp @ {label}", "g2_qhead_at", "g2_mlp_at", k),
                    (f"RA qhead - cnn_at @ {label}", "g2_qhead_at", "g2_cnn_at", k),
                    (f"RA fourier - cnn_at @ {label}", "g2_fourier_at", "g2_cnn_at", k)]
            for tag, A, B, key in tags:
                res = _diff(arms, A, B, key)
                cmp[tag] = res
                lines.append(_cmp_line(tag, res))
        k = (labels[0], "clean")
        for tag, A, B in (("clean acc (attack set) qhead - cnn_at", "g2_qhead_at", "g2_cnn_at"),
                          ("clean acc (attack set) qhead - fourier", "g2_qhead_at", "g2_fourier_at")):
            res = _diff(arms, A, B, k)
            cmp[tag] = res
            lines.append(_cmp_line(tag, res))
        prim = cmp.get(f"PRIMARY RA qhead - fourier @ {labels[0]}")
        n_seeds = len(cfg["plan"]["train"].get("g2_qhead_at", []))
        complete = prim is not None and len(prim["paired_seeds"]) == n_seeds
        proceed = bool(prim) and complete and (prim["hierarchical"][0] >= 1.0 or prim["hierarchical"][1] > 0.0)
        decision.update({"primary": prim["hierarchical"] if prim else None, "complete": complete,
                         "proceed_to_gate3": proceed,
                         "rule": "proceed if the point estimate >= 1.0 pp or the 95% CI lower bound > 0"})
        lines.append("")
        lines.append(f"  Decision rule: primary difference {common.fmt_ci(prim['hierarchical']) if prim else '-'}; "
                     f"complete: {complete}; proceed to gate 3: {proceed}")
        out[ds] = {"arms": {a: v["records"] for a, v in arms.items()}, "comparisons": cmp}
    out["decision"] = decision
    common.write_outputs(cfg, "G2_heads_cifar", "\n".join(lines) + "\n", out)
    utils.write_json(os.path.join(common.out_dir(cfg), "G2_decision.json"), decision)
    return out


def gate3(cfg):
    lines = ["REDESIGN GATE 3: FULL TEST (all datasets; PGD-AT arms seeds 0-4, TRADES pair seeds 0-2)",
             "Claim 'beats adversarial training' on a dataset: vs g2_cnn_at AND vs g3_cnn_trades, RA lower bound > 0 and",
             "clean-accuracy lower bound >= -0.5 pp (two-level bootstrap; clean accuracy on the attack set).",
             "Claim 'quantum-attributable': additionally RA lower bound > 0 vs g2_fourier_at.", ""]
    out = {}
    arm_names = list(cfg["plan"]["train"])
    for ds in common.datasets(cfg):
        labels = _labels(cfg, ds)
        y = common.attack_set_labels(cfg, ds)
        arms = _collect(cfg, ds, arm_names, None, labels, y)
        if not arms:
            continue
        lines += ["=" * 112, ds, "=" * 112]
        _arms_table(lines, arms, labels)
        lines.append(HEADER)
        cmp = {}
        for label in labels:
            k = (label, "deployed")
            for A, B in (("g2_qhead_at", "g2_cnn_at"), ("g2_qhead_at", "g3_cnn_trades"), ("g2_qhead_at", "g2_fourier_at"),
                         ("g3_qhead_trades", "g3_cnn_trades"), ("g2_fourier_at", "g2_cnn_at")):
                tag = f"RA {A} - {B} @ {label}"
                cmp[tag] = _diff(arms, A, B, k)
                lines.append(_cmp_line(tag, cmp[tag]))
        kc = (labels[0], "clean")
        for A, B in (("g2_qhead_at", "g2_cnn_at"), ("g2_qhead_at", "g3_cnn_trades")):
            tag = f"clean {A} - {B}"
            cmp[tag] = _diff(arms, A, B, kc)
            lines.append(_cmp_line(tag, cmp[tag]))
        L0 = labels[0]

        def ok_ra(t):
            r = cmp.get(t)
            return bool(r) and r["hierarchical"][1] > 0

        def ok_ca(t):
            r = cmp.get(t)
            return bool(r) and r["hierarchical"][1] >= -0.5
        beats = (ok_ra(f"RA g2_qhead_at - g2_cnn_at @ {L0}") and ok_ra(f"RA g2_qhead_at - g3_cnn_trades @ {L0}")
                 and ok_ca("clean g2_qhead_at - g2_cnn_at") and ok_ca("clean g2_qhead_at - g3_cnn_trades"))
        quantum = beats and ok_ra(f"RA g2_qhead_at - g2_fourier_at @ {L0}")
        lines.append("")
        lines.append(f"  Claim criteria at the training budget ({L0}): beats adversarial training: {beats}; "
                     f"quantum-attributable: {quantum}")
        out[ds] = {"arms": {a: v["records"] for a, v in arms.items()}, "comparisons": cmp,
                   "claims": {"beats_adversarial_training": beats, "quantum_attributable": quantum}}
    common.write_outputs(cfg, "G3_full", "\n".join(lines) + "\n", out)
    return out


def run(cfg):
    gate = cfg["plan"].get("gate")
    if gate == 1:
        return gate1(cfg)
    if gate == 2:
        return gate2(cfg)
    if gate == 3:
        return gate3(cfg)
    raise SystemExit(f"analysis.redesign: unknown gate {gate!r}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Rebuild the redesign analysis from the saved results.")
    ap.add_argument("--plan", default="readout_redesign", help="readout_redesign or reuploading_head")
    ap.add_argument("--set", nargs="+", default=None)
    args = ap.parse_args()
    run(utils.load_config(args.plan, args.set))


if __name__ == "__main__":
    main()
