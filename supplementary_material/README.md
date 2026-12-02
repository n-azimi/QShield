# QShield: Supplementary Material

This package accompanies the manuscript *QShield: Analysis-Guided Robustness Auditing of Hybrid Quantum–Classical Neural Networks*. It contains the code, configurations, pre-specified analysis plans, and raw results behind the reported findings.

- **Formats:** plain Python, JSON, and text.
- **Paths:** all paths are relative to the package.
- **Running the analyses:** every analysis of the stored results runs on a CPU with numpy and scipy only.

## Contents

| Folder | Content |
|---|---|
| `theory_checks/` | Numerical checks of the exact analysis with an independent density-matrix implementation (Sections 4.2 and 5.2) |
| `adaptive_evaluation/` | Verification and adaptive evaluation of the 18 original models, and the inference-time attribution (Sections 7.2 and 7.3; Appendices B.3, F, and G) |
| `retraining_experiments/` | Resumable pipeline and results for the retrained models and controls, adversarial training and the budget sweep, the convergence attacks of the adaptive suite, and the two redesign experiments (Sections 7.2 and 7.4–7.6, Section 8) |
| `retraining_experiments/preregistration/` | The plans that fixed the comparisons and decision rules before the experiments were run |
| `manuscript_figure_data/` | The data plotted in the manuscript's figures, with the source of each file |
| `requirements.txt` | Python packages for re-running the experiments |

Each folder has its own README with details.

## Where each result comes from

| Manuscript result | Script | Stored output |
|---|---|---|
| Theorem 1, Corollary 1, Propositions 3 and 4, Theorem 5, Remark 1 | `theory_checks/` | printed checks |
| Verification on the trained models (Appendix B.3) | `adaptive_evaluation/run_experiments.py --preset default` | `adaptive_evaluation/results_verification/` |
| Robust accuracy and intervals of the benchmark (Fig. 3 caption, Table E7) | `theory_checks/derived_metrics.py` | printed |
| Adaptive evaluation over 30 attacks (Section 7.2, Tables 4 and F8) | `adaptive_evaluation/run_experiments.py --preset followup`; `retraining_experiments/analysis/worst_case_30/` | `adaptive_evaluation/results_adaptive/`; `retraining_experiments/analysis/worst_case_30/u30.json` |
| Inference-time decomposition (Section 7.3, Table 5) | `adaptive_evaluation/paired_analysis.py` | `adaptive_evaluation/results_adaptive/PAIRED_ANALYSIS.txt` |
| Cumulative attack suite (Fig. F7) | `adaptive_evaluation/attack_suite_analysis.py` | `adaptive_evaluation/results_adaptive/ATTACK_SUITE_ANALYSIS.txt` |
| Routing of the favored class, randomness of the branch (Fig. G8, Table G9, Appendix G.2) | `adaptive_evaluation/alpha_by_class.py`, `branch_stochasticity.py`, `class_split_analysis.py` | `adaptive_evaluation/results_adaptive/` |
| Retrained models and controls (Section 7.4, Fig. 4, Tables 6, G10, G11) | `retraining_experiments/run_pipeline.py --plan core` and `extended` | `retraining_experiments/results/analysis/` |
| Adversarial training and budget sweep (Section 7.5, Fig. 5) | same | same |
| Agreement of the core and sweep suites with the full suite (Appendix C.3) | `retraining_experiments/analysis/worst_case_30/gap.py` | printed |
| Clean accuracy of the original models (Appendix I) | same pipeline, experiment E0 | `retraining_experiments/results/analysis/E0_provenance.*` |
| Readout-bias redesign (Section 7.6, Tables H12–H13) | `run_pipeline.py --plan readout_redesign` | `retraining_experiments/results_redesign/analysis/G1_*` |
| Re-uploading quantum head (Section 8, Table 7, Appendix H) | `run_pipeline.py --plan reuploading_head` | `retraining_experiments/results_redesign/analysis/G2_*` |
| Benchmark evaluation (Fig. 3, Figs. E6 and J9–J11) | results notebook of https://github.com/n-azimi/QShield/blob/main/docs/Results.ipynb | `manuscript_figure_data/` |

## Reproducing the analyses from the stored results

The stored results contain the per-attack and per-sample outcomes of every evaluated model. The following commands recompute the reported numbers from them without a GPU, PyTorch, or the datasets. The labels of the 500 evaluation images per dataset are included in `retraining_experiments/analysis/worst_case_30/attack_set_labels.json`.

```bash
pip install numpy scipy

cd theory_checks
python verify_quantum_branch.py
python verify_extended_theory.py
python derived_metrics.py
cd ../adaptive_evaluation
python paired_analysis.py
python class_split_analysis.py
python attack_suite_analysis.py
cd ../retraining_experiments
python -m analysis.make_report --plan extended
python -m analysis.redesign --plan readout_redesign
cd analysis/worst_case_30
python u30c.py && python fus.py && python gap.py
```

The scripts overwrite their stored outputs with the recomputed ones. These match the stored files, except that t-based intervals can differ in the last digits between scipy versions. Four analyses run the models or need the test sets, and therefore require the full environment: `alpha_by_class.py` and `branch_stochasticity.py` in `adaptive_evaluation/`, the analysis of the re-uploading head, and the experiments themselves.

## Re-running the experiments

1. Create a Python 3.12 environment and run `pip install -r requirements.txt`. A CUDA GPU is strongly recommended. The experiments ran on one NVIDIA GeForce RTX 4050 Laptop GPU.
2. Run the adaptive evaluation from `adaptive_evaluation/` (see its README). On its first run, it downloads the original checkpoints and the datasets and clones the QShield-Net source code.
3. Run the retraining experiments from `retraining_experiments/` (see its README). They reuse the downloads of step 2.

## External resources

| Resource | Purpose | How to obtain |
|---|---|---|
| Original model checkpoints (about 660 MB) | Adaptive evaluation, inference-time attribution, convergence attacks | https://huggingface.co/QShield-hf/Model; downloaded automatically |
| QShield-Net source code (`qnn_toolkit.py`) | Loading the original checkpoints | https://github.com/n-azimi/QShield at commit `9c4c85b`; cloned automatically |
| MNIST and CIFAR-10 (torchvision), OrganAMNIST (MedMNIST) | All experiments | Downloaded automatically; also at https://huggingface.co/datasets/QShield-hf/Dataset |
| ImageNet-pretrained ResNet-18 weights | Training the retrained models | Downloaded by torchvision |
| Weights of the retrained and redesigned models, saved adversarial examples | Not needed for any reported number | Regenerated by the pipeline from the seeds in its configurations |

## Terms used in the code

Folder names, model names, and result keys keep the identifiers under which the experiments were run, so that the stored results remain readable by the code.

| In the code and results | In the manuscript |
|---|---|
| released models, `released/`, `QS-<topology>` | original models, QShield-Net-\<topology\> |
| `stochastic`, `deployed` | complete model |
| `fixed_noiseoff`, `fixed`, `fixeddiff` | fixed-projection variant |
| `backbone_noiseoff`, `backbone` | backbone alone; for the re-uploading head, the head-ablated model (γ = 0) |
| `paper_PGD`, `paper_APGD` | the benchmark's 10-step PGD and APGD |
| `followup` preset | adaptive evaluation |
| E0–E8 | experiments defined in `retraining_experiments/preregistration/attribution_calibration_plan.md` |
| gate 1, gate 2, gate 3; `g1_*`, `g2_*`, `g3_*` | readout-bias redesign, re-uploading head, and its follow-up study (not run) |

## License

The source code is licensed under the GNU General Public License v3.0 (`SPDX-License-Identifier: GPL-3.0`). Copyright (C) 2026 Navid Azimi.
