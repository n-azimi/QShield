#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Runs every analysis and writes results/analysis/REPORT.md: for each experiment, the question it answers, where it
appears in the manuscript, where the result files are, and the key numbers (no interpretation is generated; the
pre-specified decision rules are in preregistration/attribution_calibration_plan.md).

Usage:  python -m analysis.make_report --plan core      (or: python run_pipeline.py --plan core --only analysis)
"""

import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from qshield_exp import utils  # noqa: E402

from . import attack_strength, common, eps_sweep, provenance, seeds_and_controls, training_dynamics, validate_core_suite  # noqa: E402

MODULES = [
    ("validate_core_suite", validate_core_suite, "validate_core_suite"),
    ("E0_provenance", provenance, "E0_provenance"),
    ("E1_E2_E3_E6_seeds_and_controls", seeds_and_controls, "E1_E2_E3_E6_seeds_and_controls"),
    ("E4_attack_strength", attack_strength, "E4_attack_strength"),
    ("E5_eps_sweep", eps_sweep, "E5_eps_sweep"),
    ("E7_training_dynamics", training_dynamics, "E7_training_dynamics"),
]

CLAIMS = [
    ("validate_core_suite", "The reduced core and sweep suites reach the worst case of the full adaptive suite",
     "Appendix C.3"),
    ("E0_provenance", "Clean accuracy of the original models on the full test set and on class-balanced subsets",
     "Appendix I, Table I14"),
    ("E1", "Gain of QShield-Net over the CNN with seed-level uncertainty", "Section 7.4, Fig. 4, Table 6"),
    ("E2", "Which component produces the gain (input noise, prior, its randomness, its class bias, alpha)",
     "Section 7.4, Table 6"),
    ("E3", "Gain relative to adversarial training", "Section 7.5, Table 6"),
    ("E4_attack_strength", "Worst case of the original models over all 30 adaptive attacks",
     "Section 7.2, Tables 4, 5, and F8"),
    ("E5_eps_sweep", "Robust accuracy across budgets, including the standard ones", "Section 7.5, Fig. 5"),
    ("E6", "Topology differences across seeds", "Section 7.4, Table 6"),
    ("E7_training_dynamics", "When the backbone defers class 0 to the prior during training", "Appendix G.2, Table G10"),
    ("E8", "Effect of the circuit noise when retrained without it (eta = 0) or with much more (eta = 0.1)",
     "Section 7.4, Table 6"),
]


def _key_numbers(cfg, name, data):
    out = []
    try:
        if name == "E1_E2_E3_E6_seeds_and_controls":
            for ds, d in data.items():
                for lab in ("E1 total gain", "E1 backbone effect (term i)", "E2 QShield vs noise-only",
                            "E2 noise-only control", "E2 effect of input noise within QShield",
                            "E2 random vs constant prior", "E2 class-0 prior vs uniform prior",
                            "E2 input-dependent vs global alpha", "E3 adversarial training vs QShield",
                            "E3 QShield + AT vs AT", "E6 None vs Linear", "E6 Star vs Linear", "E6 Full vs Linear",
                            "E8 configured vs noiseless circuit", "E8 strong vs configured circuit noise"):
                    c = d["comparisons"].get(lab)
                    if c:
                        out.append(f"{ds} | {lab}: paired {common.fmt_ci(c.get('paired_t'))} pp, "
                                   f"2-level bootstrap {common.fmt_ci(c['hierarchical'])} pp, seeds "
                                   f"{len(c['seeds_A'])}/{len(c['seeds_B'])}")
        elif name == "E4_attack_strength":
            for ds, d in data.items():
                for k, r in d["models"].items():
                    if k.endswith(":deployed"):
                        out.append(f"{ds} | {k}: RA {r['RA_old']:.2f} -> {r['RA_merged']:.2f} (drop {r['drop_pp']:.2f} pp)")
                m = d.get("decomposition", {}).get("mean:total")
                if m:
                    out.append(f"{ds} | mean gain over CNN with merged worst case: {common.fmt_ci(m)} pp")
        elif name == "E0_provenance":
            for ds, d in data.items():
                for w, r in d["models"].items():
                    if "reported" in r:
                        out.append(f"{ds} | {w}: reported {r['reported']}, full test {r['acc_full_test']:.2f}, "
                                   f"attainable on balanced subsets {r['attainable_range_any_balanced_subset'][0]:.2f}-"
                                   f"{r['attainable_range_any_balanced_subset'][1]:.2f}")
        elif name == "E5_eps_sweep":
            for ds, d in data.items():
                for k, ci in d.get("_diffs", {}).items():
                    out.append(f"{ds} | {k}: {common.fmt_ci(ci)} pp")
        elif name == "E7_training_dynamics":
            for ds, d in data.items():
                for arm, r in d.items():
                    sr = r["series"]
                    b0, a0 = sr.get("backbone_acc_class0") or [], sr.get("alpha_below_half_class0") or []
                    if b0 and b0[-1] is not None:
                        out.append(f"{ds} | {arm}: backbone class-0 accuracy by epoch "
                                   + " ".join(common.fmt(x, 1) for x in b0)
                                   + ("; share alpha<0.5 on class 0 " + " ".join(common.fmt(x, 2) for x in a0) if a0 else ""))
        elif name == "validate_core_suite":
            g = [r["gap_core"] for d in data.values() for r in d.values()]
            if g:
                out.append(f"largest gap of the core suite to the 22-attack worst case: {max(g):.2f} pp")
    except Exception as e:  # the report must never fail because of one summary line
        out.append(f"(could not summarize: {e})")
    return out


def run_all(cfg):
    adir = common.out_dir(cfg)
    results, errors = {}, {}
    for name, mod, _ in MODULES:
        try:
            results[name] = mod.run(cfg)
            utils.log(f"analysis {name}: written")
        except Exception as e:
            errors[name] = traceback.format_exc()
            utils.log(f"analysis {name} failed: {type(e).__name__}: {e}")
    L = [f"# Retraining experiments: results report", "",
         f"Plan `{cfg['plan']['name']}`, generated {time.strftime('%Y-%m-%d %H:%M')}. Results folder: "
         f"`{os.path.relpath(cfg['paths']['results_dir'], HERE)}`.", "",
         "This report lists numbers only. Interpret them with the pre-specified questions and decision rules in "
         "`preregistration/attribution_calibration_plan.md`; every number is traceable to the JSON files named below.", "",
         "## Experiment map", "", "| Experiment | Question | Manuscript | Files |",
         "|---|---|---|---|"]
    files = {"E1": "E1_E2_E3_E6_seeds_and_controls", "E2": "E1_E2_E3_E6_seeds_and_controls",
             "E3": "E1_E2_E3_E6_seeds_and_controls", "E6": "E1_E2_E3_E6_seeds_and_controls",
             "E8": "E1_E2_E3_E6_seeds_and_controls"}
    for key, q, loc in CLAIMS:
        f = files.get(key, key)
        L.append(f"| {key} | {q} | {loc} | `analysis/{f}.txt`, `.json` |")
    L += ["", "## Key numbers", ""]
    for name, _, _ in MODULES:
        nums = _key_numbers(cfg, name, results.get(name) or {})
        L.append(f"### {name}")
        L += [f"- {n}" for n in nums] if nums else ["- no results yet"]
        L.append("")
    if errors:
        L += ["## Analysis errors", ""] + [f"- `{k}`: see `analysis/errors_{k}.txt`" for k in errors]
        for k, tb in errors.items():
            utils.write_text(os.path.join(adir, f"errors_{k}.txt"), tb)
    L += ["", "Figure data for pgfplots: `analysis/dat/*.dat`."]
    utils.write_text(os.path.join(adir, "REPORT.md"), "\n".join(L) + "\n")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="core")
    ap.add_argument("--set", nargs="+", default=None)
    args = ap.parse_args()
    cfg = utils.load_config(args.plan, args.set)
    run_all(cfg)
    print(os.path.join(common.out_dir(cfg), "REPORT.md"))


if __name__ == "__main__":
    main()
