#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Build the plain-text report QSHIELD_VERIFICATION_RESULTS.txt from the saved raw results."""

import glob
import json
import os
import time

import config

DEFINITIONS = """\
DEFINITIONS
  Attack set A           samples whose majority prediction over the clean passes is correct (same images for all models)
  ASR_expected           mean over A of the misclassification rate over `eval_passes` forward passes of the adversarial input
  ASR_single             misclassification in one forward pass (the protocol of the paper)
  ASR_majority           majority prediction on the adversarial input is wrong
  floor                  mean over A of the misclassification rate of the CLEAN input (randomness alone)
  RA_expected            accuracy under attack over all attacked-set candidates (non-attacked samples count as errors)
  paper_PGD / paper_APGD the exact 10-step configurations of the paper (torchattacks), single gradient sample
  PGD<S>                 L_inf PGD, S steps, step 2.5*eps/S, random start, one gradient sample per step
  PGD<S>_EOT<m>          as PGD<S>, each step averages m input gradients from m independent forward passes
  APGD / APGD_EOT<m>     torchattacks APGD-CE with S_apgd steps and eot_iter = m
  transfer_from_CNN      PGD<S> adversarial examples crafted on the CNN baseline, evaluated on the target model
  Variants of each QShield checkpoint (no retraining):
    stochastic           as deployed: fresh random projection at every forward pass, branch not differentiated
    fixed                one projection drawn once and reused (deterministic)
    mean_prior           quantum output replaced by its mean over projections (deterministic)
    backbone             the QShield checkpoint's own ResNet-18 prediction, without quantum branch and fusion
"""

FOLLOWUP_DEFINITIONS = """\
FOLLOW-UP PLAN (same attack set as the default run: same seed and n_attack)
  Variants (no retraining):
    stochastic           as deployed, INCLUDING the checkpoint's input-noise injection (sigma = 0.01)
    stochastic_noiseoff  as deployed but without input-noise injection
    fixed_noiseoff       one fixed projection and no input noise: a fully deterministic hybrid model
    backbone_noiseoff    the checkpoint's own ResNet-18 without input noise: a deterministic classifier
  Attacks:
    PGD<S>_target0[_EOT<m>]  PGD towards class 0 (the quantum prior) for y != 0, untargeted for y == 0
    PGD<S>_alpha[_EOT<m>]    PGD on the pre-sigmoid logit of alpha: y != 0 drives alpha -> 0 (output -> prior),
                             y == 0 drives alpha -> 1 and maximizes the backbone's cross-entropy
    APGD_DLR[_EOT<m>]        torchattacks APGD with the DLR loss
    APGDT                    torchattacks targeted APGD (DLR), all K-1 target classes, S_apgd steps each
    Square                   torchattacks Square Attack (score-based, gradient-free), margin loss
    <attack>@<source>        adversarial examples crafted by <attack> on variant <source> of the same checkpoint
                             (or on the CNN), evaluated on the target model without further optimization
  Worst case (section [9]): for every sample, the attack with the lowest stored adversarial accuracy is
    selected, and the selected adversarial inputs are evaluated again with fresh forward passes, so the
    reported ASR has no selection bias. ASR_at_selection is the (optimistically biased) value at selection.
    AA_components restricts the selection to APGD-CE, APGD-DLR, APGD-T and Square, the components of
    AutoAttack implemented here with S_apgd steps (torchattacks' AutoAttack uses 10 APGD steps; FAB is not run).
"""


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def table(rows, header):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)] if rows else [len(h) for h in header]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths))
    return "\n".join([line(header), line(["-" * w for w in widths])] + [line(r) for r in rows])


def paper_label(key):
    if key in ("CNN", "DNN"):
        return key
    return key.split("-")[1]


def write_report(out_dir):
    info_path = os.path.join(out_dir, "run_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    stores = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "raw", "*.json")))}
    L = []
    L.append("QSHIELD: EOT AND CONTROL EVALUATION OF THE RELEASED CHECKPOINTS")
    L.append(f"report generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    for k in ("command", "preset", "started", "finished", "device", "gpu", "python", "torch", "torchattacks",
              "pennylane", "qshield_commit", "seed", "batch_size"):
        L.append(f"{k}: {info.get(k, '-')}")
    L.append(f"config: {json.dumps(info.get('config', {}))}")
    L.append("")
    L.append(DEFINITIONS)
    followup = info.get("config", {}).get("plan") == "followup"
    if followup:
        L.append(FOLLOWUP_DEFINITIONS)

    for ds, s in stores.items():
        L.append("=" * 100)
        L.append(f"DATASET {ds}   preset={s.get('preset')}   code_version={s.get('code_version', 1)}   "
                 f"setup={json.dumps(s.get('setup', {}))}")
        L.append("=" * 100)
        if s.get("code_version", 1) != config.CODE_VERSION:
            L.append("WARNING: written by code version 1, which evaluated the QShield variants with BatchNorm in "
                     "training mode after their first torchattacks attack. Sections [6] and [7] (adversarial rows) "
                     "are invalid for all QShield variants; sections [1]-[5], [8] and the CNN/DNN rows are unaffected.")

        meta = s.get("metadata", {})
        rows = [[t, m.get("entanglement_type"), m.get("encoding_method"), m.get("noise_model"),
                 fmt(m.get("noise_strength"), 4), m.get("circuit_depth"), m.get("num_qubits"),
                 m.get("input_noise_injection"), m.get("use_dynamic_weights"), ",".join(m.get("hooked_layers", [])),
                 m.get("feature_dim"), m.get("dynamic_weight_module_params")] for t, m in meta.items()]
        L.append("\n[1] CHECKPOINT METADATA (verifies the implementation facts of Section 5.1)")
        L.append(table(rows, ["topology", "entanglement_type", "encoding", "noise_model", "eta", "depth", "qubits",
                              "input_noise", "dyn_weights", "hooked_layer", "feature_dim", "DWM_params"]))

        eq = s.get("equivalence", {})
        rows = [[t, f"{r['max_abs_diff_logprob']:.3e}", f"{r['max_abs_diff_prob']:.3e}",
                 f"{r['argmax_identical_runs']}/{r['runs']}", r["n_samples"]] for t, r in eq.items()]
        L.append("\n[2] EQUIVALENCE: closed-form fast model vs original PennyLane model, identical random draws")
        L.append(table(rows, ["topology", "max|dlogp|", "max|dp|", "argmax_identical", "n"]) if rows else "  (skipped)")

        cl = s.get("clean", {})
        pap = config.PAPER.get(ds, {}).get("CA", {})
        rows = [[k, r["n"], r["passes"], fmt(r["acc_single_pass"]), fmt(r["acc_expected"]), fmt(r["acc_majority"]),
                 fmt(r["prediction_flip_rate"]), fmt(pap.get(paper_label(k))) if k in ("CNN", "DNN") or k.endswith("-stochastic") else "-"]
                for k, r in cl.items()]
        L.append("\n[3] CLEAN ACCURACY on the class-balanced test set (%)")
        L.append(table(rows, ["model", "n", "passes", "acc_single", "acc_expected", "acc_majority", "flip_rate", "paper_CA"]))

        br = s.get("branch", {})
        rows = [[t, fmt(r["mean_pq0"], 4), fmt(r["sd_pq0_over_projections"], 4), fmt(r["min_pq0"], 4),
                 fmt(r["argmax_is_class0_fraction"], 4), fmt(r["max_TV_between_class_conditional_means"], 4),
                 r["passes"], r["n"]] for t, r in br.items()]
        L.append("\n[4] QUANTUM-BRANCH OUTPUT ON REAL INPUTS (Theorem 5 and Proposition 4 predict: mean p_q0 0.86-0.89, "
                 "min >= 0.774/0.749, argmax always class 0, class-conditional TV ~ 0)")
        L.append(table(rows, ["topology", "mean_pq0", "sd_pq0", "min_pq0", "argmax=0", "max_TV_class_means", "passes", "n"]))

        gc = s.get("gradcheck", {})
        rows = [[t, r["n"], r["m"], fmt(r["median_cos(mean_detached, mean_full)"], 4), fmt(r["median_rel_diff"], 4),
                 fmt(r.get("median_rel_diff_detached_halves"), 4), fmt(r["median_cos(single_detached, mean_detached)"], 4)]
                for t, r in gc.items()]
        L.append("\n[5] GRADIENT CHECK (Proposition 3): mean detached gradient vs mean gradient through the branch "
                 "(rel_diff should be about 0.71 x rel_diff_halves if they agree)")
        L.append(table(rows, ["topology", "n", "m", "cos(means)", "rel_diff", "rel_diff_halves", "cos(single,mean)"]))

        at = s.get("attacks", {})
        papPGD, papAPGD = config.PAPER.get(ds, {}).get("PGD", {}), config.PAPER.get(ds, {}).get("APGD", {})
        rows = []
        for k, attacks in at.items():
            for name, r in attacks.items():
                ref = "-"
                deployed = k in ("CNN", "DNN") or k.endswith(("-stochastic", "-stochastic_noiseoff"))
                if name == "paper_PGD" and deployed:
                    ref = fmt(papPGD.get(paper_label(k)))
                if name == "paper_APGD" and deployed:
                    ref = fmt(papAPGD.get(paper_label(k)))
                rows.append([k, name, r.get("n_attacked"), fmt(r.get("ASR_expected")), fmt(r.get("ASR_single")),
                             fmt(r.get("ASR_majority")), fmt(r.get("floor_clean_misclassification")),
                             fmt(r.get("RA_expected")), fmt(r.get("ASR_expected_class0")),
                             fmt(r.get("ASR_expected_other_classes")), r.get("eval_passes"),
                             fmt(r.get("sec_per_sample"), 4), ref])
        L.append("\n[6] ATTACK RESULTS (%, eps as in the paper)")
        L.append(table(rows, ["model", "attack", "n_att", "ASR_exp", "ASR_single", "ASR_major", "floor", "RA_exp",
                              "ASR_cls0", "ASR_other", "passes", "s/sample", "paper_ASR"]))

        rows = []
        for k, v in s.get("alpha", {}).items():
            c = v.get("clean")
            if c:
                rows.append([k, "clean", fmt(c["mean"], 4), fmt(c["median"], 4), fmt(c["q05"], 4), fmt(c["q95"], 4),
                             fmt(c["frac_above_0.99"], 4)])
        for k, attacks in at.items():
            for name, r in attacks.items():
                a = r.get("alpha_adv")
                if a:
                    rows.append([k, name, fmt(a["mean"], 4), fmt(a["median"], 4), fmt(a["q05"], 4), fmt(a["q95"], 4),
                                 fmt(a["frac_above_0.99"], 4)])
        L.append("\n[7] FUSION COEFFICIENT alpha (clean attack set vs adversarial inputs)")
        L.append(table(rows, ["model", "inputs", "mean", "median", "q05", "q95", "frac>0.99"]))

        rows = [[k, f"{v:.4e}"] for k, v in s.get("gradnorm", {}).items()]
        L.append("\n[8] MEDIAN L2 NORM OF THE INPUT GRADIENT (cross-entropy, single pass, clean attack set)")
        L.append(table(rows, ["model", "median_grad_norm"]))
        L.append(f"\nthroughput (input-gradient evaluations per second): {json.dumps(s.get('throughput', {}))}")

        wc = s.get("worst_case", {})
        if wc:
            rows, wins = [], []
            for k, subsets in wc.items():
                for subset, r in subsets.items():
                    own = {n: v for n, v in at.get(k, {}).items() if n in r["attacks"] and v.get("ASR_expected") is not None}
                    best = max(own, key=lambda n: own[n]["ASR_expected"]) if own else "-"
                    rows.append([k, subset, len(r["attacks"]), fmt(cl.get(k, {}).get("acc_expected")), r.get("n_attacked"),
                                 fmt(r.get("ASR_expected")), fmt(r.get("ASR_expected_at_selection")),
                                 fmt(r.get("ASR_single")), fmt(r.get("RA_expected")), fmt(r.get("ASR_expected_class0")),
                                 fmt(r.get("ASR_expected_other_classes")), best,
                                 fmt(own[best]["ASR_expected"]) if own else "-"])
                    if subset == "all_attacks":
                        top = sorted(r.get("wins", {}).items(), key=lambda kv: -kv[1])[:4]
                        wins.append([k, ", ".join(f"{n}:{c}" for n, c in top if c > 0) or "-"])
            L.append("\n[9] PER-SAMPLE WORST CASE OVER ATTACKS (re-evaluated with fresh passes; %)")
            L.append(table(rows, ["model", "attack_subset", "n_attacks", "clean_acc", "n_att", "ASR_worst", "ASR_at_selection",
                                  "ASR_single", "RA_worst", "ASR_cls0", "ASR_other", "best_single_attack", "its_ASR"]))
            L.append("\n    samples won per attack (worst case over all attacks; first four)")
            L.append(table(wins, ["model", "attack:samples"]))

            rows = []
            for t in meta:
                g = lambda v, sub="all_attacks": wc.get(f"QS-{t}-{v}", {}).get(sub, {}).get("ASR_expected")
                rows.append([t, fmt(cl.get(f"QS-{t}-stochastic", {}).get("acc_expected")),
                             fmt(cl.get(f"QS-{t}-stochastic_noiseoff", {}).get("acc_expected")),
                             fmt(cl.get(f"QS-{t}-fixed_noiseoff", {}).get("acc_expected")),
                             fmt(cl.get(f"QS-{t}-backbone_noiseoff", {}).get("acc_expected")),
                             fmt(g("stochastic")), fmt(g("stochastic_noiseoff")), fmt(g("fixed_noiseoff")),
                             fmt(g("backbone_noiseoff")), fmt(wc.get("CNN", {}).get("all_attacks", {}).get("ASR_expected"))])
            L.append("\n[10] SUMMARY BY VARIANT: clean accuracy and worst-case ASR over all attacks (%)")
            L.append(table(rows, ["topology", "CA_stoch", "CA_stoch_noiseoff", "CA_fixed_noiseoff", "CA_backbone_noiseoff",
                                  "ASR_stoch", "ASR_stoch_noiseoff", "ASR_fixed_noiseoff", "ASR_backbone_noiseoff", "ASR_CNN"]))
        L.append("")

    name = "QSHIELD_ADAPTIVE_RESULTS.txt" if followup else "QSHIELD_VERIFICATION_RESULTS.txt"
    path = os.path.join(out_dir, name)
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return path


if __name__ == "__main__":
    import sys
    write_report(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
