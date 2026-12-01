# Pre-specified analysis plans

These plans define the experiments of `retraining_experiments`: their questions, models, comparisons, and decision rules. The comparisons and decision rules were fixed before the corresponding models were trained or evaluated.

| File | Content | Plans in `configs/plans/` |
|---|---|---|
| `attribution_calibration_plan.md` | Experiments E0–E8: clean accuracy of the original models, retrained models and controls, adversarial training, convergence attacks, budget sweep, topologies, and circuit noise | `core`, `extended` |
| `redesign_plan.md` | Gates 1–3: the readout-bias redesign, the re-uploading quantum head, and its follow-up study | `readout_redesign`, `reuploading_head`, `reuploading_followup` |

The analysis code implements these comparisons and rules: `analysis/seeds_and_controls.py` (E1–E3, E6, E8) and `analysis/redesign.py` (gates 1–3). The decision files `results_redesign/analysis/G1_decision.json` and `G2_decision.json` record the outcome of each rule.

Gate 3 was not run, because the re-uploading head did not meet the decision rule of gate 2. The primary difference to the Fourier head was +0.3 pp, with a 95% interval of [−0.9, 1.5] (Section 8 of the manuscript).
