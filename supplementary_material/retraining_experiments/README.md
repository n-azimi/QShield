# Retraining experiments

This folder contains a resumable pipeline for the experiments that train models from scratch or extend the adaptive evaluation of the original models. Its results support the following parts of the manuscript:

- **Attribution with retrained classical controls** (Section 7.4): QShield-Net and one control per component, trained over several seeds.
- **Calibration** (Section 7.5): adversarially trained models and the budget sweep.
- **Convergence attacks** (Section 7.2, Appendix C.2): the 8 attacks that complete the 30-attack adaptive suite on the original models.
- **Redesign** (Sections 7.6 and 8): the readout-bias redesign and the re-uploading quantum head.

The comparisons and decision rules were fixed before the corresponding models were trained or evaluated. They are documented in `preregistration/`.

## Experiments

| ID | Question | Plan | Manuscript |
|---|---|---|---|
| E0 | Clean accuracy of the original models on the full test set and on class-balanced subsets | core | Appendix I |
| E1 | Gain of QShield-Net over the CNN across 5 training seeds | core | Section 7.4, Fig. 4, Table 6 |
| E2 | Which component produces the gain: input noise, the prior, its randomness, its class bias, the input-dependent α | core, extended | Section 7.4, Table 6 |
| E3 | Gain relative to adversarial training | core, extended | Section 7.5, Table 6 |
| E4 | Convergence attacks on the original models, merged with the adaptive evaluation | core | Section 7.2, Tables 4, 5, F8 |
| E5 | Robust accuracy across budgets | extended | Section 7.5, Fig. 5 |
| E6 | Topology differences across seeds | extended | Section 7.4, Table 6 |
| E7 | When the backbone defers class 0 to the prior during training | core | Appendix G.2, Table G10 |
| E8 | Retraining without circuit noise (η = 0) or with stronger noise (η = 0.1) | extended | Section 7.4, Table 6 |
| Gate 1 | Readout-bias redesign | `readout_redesign` | Section 7.6, Tables H12–H13 |
| Gate 2 | Re-uploading quantum head under adversarial training | `reuploading_head` | Section 8, Table 7, Appendix H |
| Gate 3 | Follow-up study of the re-uploading head | `reuploading_followup` | Not run: the pre-specified rule of gate 2 was not met |

## Reproducing the analyses from the stored results

The analyses read only the stored JSON results and need numpy and scipy, but no GPU or PyTorch. Run from this folder:

```bash
python -m analysis.make_report --plan extended            # all E0–E8 analysis files and results/analysis/REPORT.md
python -m analysis.redesign --plan readout_redesign       # results_redesign/analysis/G1_*
cd analysis/worst_case_30 && python u30c.py && python fus.py && python gap.py   # 30-attack worst case
```

The analysis of the re-uploading head (`python -m analysis.redesign --plan reuploading_head`) evaluates 1,000 CIFAR-10 test images. It therefore needs PyTorch and the CIFAR-10 test set to recover their labels.

Rebuilt files match the stored ones. The only exception is the t-based intervals of the paired comparisons, which can differ in the last digits between scipy versions.

## Re-running the experiments

### Requirements

- **Software:** Python 3.12 with the packages of `../requirements.txt`. The experiments ran with torch 2.5.1, torchattacks 3.5.1, PennyLane 0.42.1, and MedMNIST 3.0.2.
- **Hardware:** a CUDA GPU. The experiments ran on one NVIDIA GeForce RTX 4050 Laptop GPU.
- **Shared resources:** the pipeline reuses the resources of `../adaptive_evaluation`: the datasets in `data/`, the original checkpoints in `checkpoints/`, the QShield clone in `third_party/QShield/`, and the results in `results_adaptive/`. Run `../adaptive_evaluation/run_experiments.py` once first, or set the paths in `configs/base.json`.
- **Downloads:** training from scratch additionally downloads the ImageNet-pretrained ResNet-18 weights through torchvision.

### Commands

Run from this folder:

```bash
python check_env.py                                   # packages, GPU, data, checkpoints, closed form vs PennyLane
python tests/test_equivalence.py                      # closed-form QShield-Net equals the PennyLane model
python tests/test_data.py                             # evaluation images equal those of the adaptive evaluation
python tests/test_redesign.py                         # CPU checks of the redesigned models

python run_pipeline.py --plan core --results-dir results_rerun
python run_pipeline.py --plan extended --results-dir results_rerun
python run_pipeline.py --plan readout_redesign --results-dir results_redesign_rerun --set plan.reference_results_dir=results_rerun
python run_pipeline.py --plan reuploading_head --results-dir results_redesign_rerun
```

The plans are resumable: rerunning a command after an interruption skips finished jobs and continues unfinished ones from their last epoch or attack batch. Use a new results folder, as above, to recompute results instead of reusing the stored ones.

`extended` includes everything in `core`, so finished `core` jobs are reused. `readout_redesign` compares its models with the `core` models of `reference_results_dir`. `reuploading_followup` starts only if the decision file of `reuploading_head` allows it.

| Option | Effect |
|---|---|
| `--dry-run` | List the jobs in order without running them |
| `--status` | Progress, failures, time per job type, and remaining time |
| `--datasets CIFAR10` | Run one dataset |
| `--only train eval` | Run only some job types: `provenance`, `train`, `eval`, `strengthen`, `sweep`, `analysis` |
| `--arms cnn qshield --seeds 0 1` | Restrict the training and evaluation jobs |
| `--max-hours 8` | Start no new job after 8 hours; rerun to continue |
| `--set evaluation.batch_size=32` | Override a configuration value, for example if the GPU runs out of memory |
| `--results-dir PATH` | Results folder |

Each job stores its full configuration and a hash of it. A folder started with another configuration is never resumed or overwritten.

(Most of the disk space is taken by adversarial examples, which are kept so that transfers and the worst case can be recomputed without attacking again.)

## Folder layout

```
run_pipeline.py          resumable runner (plans, status, dry run)
check_env.py             preflight check of the environment
configs/base.json        all parameters: datasets and budgets, architecture, training and evaluation protocols,
                         attack suites, models, budget grid
configs/plans/           core, extended, readout_redesign, reuploading_head, reuploading_followup
qshield_exp/             library
  data.py                datasets, class-balanced subsets, evaluation images
  models.py              ResNet-18, QShield-Net in closed form, retrained controls, inference-time variants
  redesign.py            redesigned models: readout-bias redesign, re-uploading head and classical heads
  released.py            loading of the original checkpoints
  train.py               training with epoch checkpoints, adversarial training, training-dynamics probes
  attacks.py             attack-name grammar, EOT-PGD, APGD, APGD-T, Square; batch-level resumable crafting
  evaluate.py            attack suites, per-sample worst case, re-evaluation
  metrics.py, jobs.py, utils.py
analysis/                one module per experiment; make_report.py writes REPORT.md; redesign.py
analysis/worst_case_30/  30-attack worst case of the original models
tests/                   test_equivalence.py, test_data.py, test_redesign.py
preregistration/         plans of the comparisons and decision rules, written before the experiments
```

## Stored results

```
results/
  analysis/                 REPORT.md and one .txt/.json pair per experiment; dat/ holds the figure data
  <dataset>/provenance/     clean accuracy of the original models (E0)
  <dataset>/models/<model>/seed<k>/       config.json, history.json, clean_test.json, DONE.json
  <dataset>/eval/<model>/seed<k>/main_eps<e>/    per-attack, per-sample outcomes and worst case
  <dataset>/eval/<model>/seed<k>/sweep_eps<e>/   budget sweep (E5)
  <dataset>/eval/released/<CNN|QS-topology>/strengthen_eps<e>/   convergence attacks on the original models (E4)
results_redesign/
  analysis/                 G1_class0_fix, G1_decision (readout-bias redesign); G2_heads_cifar, G2_decision (re-uploading head)
  <dataset>/models/..., <dataset>/eval/...   as above
```

Model weights (`model.pt`), adversarial examples (`adv/`), logs, and dataset caches are not included. The pipeline regenerates them from the seeds in the configurations. Every reported number can be computed from the stored JSON files without them.

## Names used in the code

**Models** (`configs/base.json`, `arms`):

| Name | Manuscript |
|---|---|
| `cnn`, `cnn_noise`, `qshield` | CNN, CNN with input noise, QShield-Net (Linear topology) |
| `qshield_nonoise`, `qshield_constprior`, `qshield_uniform`, `qshield_globalalpha` | QShield-Net without input noise, with a constant prior, with a uniform prior, with a scalar α |
| `qshield_none`, `qshield_star`, `qshield_full` | QShield-Net with the other topologies |
| `qshield_noiseless`, `qshield_strongnoise` | Circuit noise η = 0 and η = 0.1 |
| `cnn_at`, `qshield_at` | CNN-AT, QShield-Net-AT |
| `g1_fix`, `g1_resid_probs`, `g1_gate_pauli` | Redesigned QShield-Net; residual, class-indexed prior; Pauli prior, gated |
| `g2_cnn_at`, `g2_qhead_at`, `g2_fourier_at`, `g2_mlp_at` | AT with a linear classifier; with the quantum, Fourier, and MLP head |
| `g3_*` | Models of the follow-up study (not run) |

**Variants:**

- `deployed` is the complete model.
- `backbone` is the backbone alone or, for the headed models, the head-ablated model (γ = 0).
- `fixed` and `fixeddiff` are the deterministic fixed-projection variant, attacked with gradients through the closed form.
- `noiseoff` means without input noise.

**Original models.** The folder name `released` and the `QS-<topology>` labels refer to the original models of the manuscript.

**Attack names.** Attack names follow the grammar documented in `qshield_exp/attacks.py`. For example, `APGDT_R3@fixed` is APGD-T with three restarts, crafted on the fixed-projection variant and transferred.

## Reproducibility

- **Seeding.** All randomness is seeded. Seeds derive from the dataset, model, attack, and batch, not from the order of execution, so an interrupted and resumed run produces the same results as an uninterrupted one. On a GPU, some CUDA kernels are nondeterministic; `--set training.deterministic_cudnn=true` makes training stricter at some cost in speed.
- **Closed form.** QShield-Net is trained and evaluated with the closed form of Corollary 1. By Corollary 2, this defines the same training process as the PennyLane simulation. `tests/test_equivalence.py` confirms this numerically.
- **Evaluation images.** The evaluation images equal those of `../adaptive_evaluation`, so the results pair image by image with the adaptive evaluation.
