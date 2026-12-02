# Adaptive evaluation of the original models

This folder evaluates the 18 original models of the manuscript with the attacks and controls that the exact analysis requires. The models are the DNN, the CNN, and QShield-Net with the None, Linear, Star, and Full topologies, on MNIST, OrganAMNIST, and CIFAR-10. Its results support Section 7.2 (adaptive evaluation), Section 7.3 (inference-time attribution), Appendix B.3 (verification on the trained models), Appendix F, and Appendix G.

The quantum branch is computed in closed form (Corollary 1). Before any attack, the code checks this closed form against the original PennyLane implementation under identical random draws. Attacking QShield-Net therefore costs about as much as attacking the CNN.

## Runs and stored results

| Folder | Run | Content |
|---|---|---|
| `results_verification/` | `run_experiments.py --preset default` | Checks on the trained models (report sections [1]–[8]): checkpoint configuration, closed form against PennyLane, clean accuracy, quantum-branch statistics (Proposition 4, Theorem 5), gradient check (Proposition 3), PGD-100 with 1, 10, and 30 gradient samples per step, the benchmark's 10-step PGD and APGD, the fusion coefficient α, and input-gradient norms |
| `results_adaptive/` | `run_experiments.py --preset followup` | 22 of the 30 adaptive attacks on every original model and its variants. It stores per-attack and per-sample outcomes, transfers between variants, and the per-sample worst case (report sections [9]–[10]) |
| `results_cnn_10step/` | `cnn_tenstep_persample.py` | Per-sample outcomes of the CNN's 10-step PGD and APGD on the same images. The `followup` preset stores these attacks for the CNN only in aggregate |

The remaining 8 attacks of the 30-attack suite are the convergence checks. They are run by `../retraining_experiments` (job type `strengthen`) and merged per sample in `../retraining_experiments/analysis/worst_case_30/`.

Each folder contains `raw/<dataset>.json` (all numbers), a text report, and `run_info.json` (command and software versions).

### Model variants

Every QShield-Net model is evaluated in several variants, without retraining:

| Name in the results | Manuscript |
|---|---|
| `stochastic` | complete model: random projection at every pass and input noise |
| `stochastic_noiseoff` | complete model without input noise |
| `fixed_noiseoff` | deterministic fixed-projection variant, without input noise |
| `backbone_noiseoff` | backbone alone, without input noise |
| `fixed`, `mean_prior`, `backbone` (verification run) | fixed projection, quantum output replaced by its mean, backbone alone, all with input noise |

Attack names follow the pattern `<attack>[_<loss>][_EOT<m>]`. For example, `APGD_DLR_EOT10` is APGD with the DLR loss and 10 gradient samples per step. `<attack>@<variant>` denotes examples crafted on another variant of the same model and transferred. `paper_PGD` and `paper_APGD` are the benchmark's 10-step attacks.

## Analyses of the stored results

These scripts read `results_adaptive/raw/` and write their output next to it.

| Script | Output | Manuscript | Needs |
|---|---|---|---|
| `paired_analysis.py` | `PAIRED_ANALYSIS.txt` | Inference-time decomposition (Table 5) and paired bootstrap intervals | numpy |
| `class_split_analysis.py` | `CLASS_SPLIT_ANALYSIS.txt` | Gains split into class-0 and other images (Appendix G.2) | numpy |
| `attack_suite_analysis.py` | `ATTACK_SUITE_ANALYSIS.txt` | Cumulative worst case as attacks are added (Fig. F7) | numpy |
| `alpha_by_class.py` | `ALPHA_BY_CLASS.txt` | α and backbone accuracy by class (Fig. G8) | models, data |
| `branch_stochasticity.py` | `BRANCH_STOCHASTICITY.txt` | Randomness of the branch and of the input noise, fusion displacement (Table G9) | models, data |

The numpy-only scripts read the labels of the 500 evaluation images from `../retraining_experiments/analysis/worst_case_30/attack_set_labels.json` when the test sets are not available. `alpha_by_class.py` and `branch_stochasticity.py` run the original models on clean inputs.

## Re-running the evaluation

Install the packages of `../requirements.txt`. `git` must be available. A CUDA GPU is strongly recommended.

On the first run, the script does three things:

- downloads the original checkpoints from https://huggingface.co/QShield-hf/Model into `checkpoints/`;
- downloads the datasets into `data/`;
- clones https://github.com/n-azimi/QShield at commit `9c4c85b` into `third_party/QShield/`, which provides `qnn_toolkit.py` for loading the checkpoints.

Run from this folder:

```bash
python run_experiments.py --preset default          # verification run, results_verification/
python run_experiments.py --preset followup --datasets MNIST
python run_experiments.py --preset followup --datasets OrganAMNIST
python run_experiments.py --preset followup --datasets CIFAR10
python cnn_tenstep_persample.py                     # CNN 10-step attacks per sample, results_cnn_10step/
python tests/check_saved_adversarials.py --out-dir results_adaptive   # must print ALL CONSISTENT
```

Both runs are resumable: rerunning a command continues where it stopped. The `followup` preset saves the adversarial examples in `results_adaptive/adv/`. This lets transfers and the worst case be computed after an interruption. `tests/check_saved_adversarials.py` re-evaluates the saved examples of the deterministic models in a fresh process and confirms that each lies in the ε-ball.

| Option | Meaning |
|---|---|
| `--preset default` / `followup` | Verification run or adaptive run (see `config.py`). `quick` and `full` are smaller and larger variants that the manuscript does not use |
| `--datasets`, `--topologies` | Run a subset |
| `--models-dir PATH` | Folder that already contains the `clean_model-*.pt` checkpoints, to skip the download |
| `--batch-size N` | Default 64; reduce it if the GPU runs out of memory |
| `--report-only` | Rebuild the text report from `<out-dir>/raw/` |
| `--out-dir PATH` | Results folder |

If the checkpoint download is blocked on your network, download the files from https://huggingface.co/QShield-hf/Model/tree/main/clean_models and pass their folder with `--models-dir`.

## Protocol

- **Evaluation images.** The class-balanced test sets are drawn with a fixed seed. The evaluation images are a stratified sample of 500 test images per dataset, the same for every model.
- **Randomized models.** Each input is classified in 20 forward passes. An image is attacked if the majority of its clean predictions are correct. Robust accuracy averages the correctness under attack over the passes and counts images that are not attacked as errors.
- **Benchmark accuracies.** The benchmark evaluation drew its class-balanced subsets without a seed, so clean accuracies measured here can differ slightly from the benchmark's. Appendix I of the manuscript compares the two.

## Files

```
run_experiments.py        runner of both presets (resumable)
config.py                 datasets, budgets, presets
qshield_fast.py           loading of the checkpoints; closed-form QShield-Net and its variants
attacks.py, metrics.py    attacks (EOT-PGD, torchattacks wrappers) and metrics
data.py                   test sets, class-balanced subsets, evaluation images
report.py                 text reports
paired_analysis.py, class_split_analysis.py, attack_suite_analysis.py, alpha_by_class.py,
branch_stochasticity.py, cnn_tenstep_persample.py
tests/check_saved_adversarials.py
```
