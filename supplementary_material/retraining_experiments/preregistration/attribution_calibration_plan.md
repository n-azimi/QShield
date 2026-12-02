# Plan of the retraining, calibration, and convergence experiments

This plan specifies experiments E0–E8 of `retraining_experiments`. The experiments, comparisons, and decision rules were fixed before any of these experiments was evaluated. Results are reported however they come out. The decision rules say how a result is read; they do not predict an outcome.

All experiments use the same setup as the original models:

- preprocessing, training protocol, and architecture;
- the primary budgets: MNIST 32/255, OrganAMNIST 8/255, and CIFAR-10 2/255;
- the 500 evaluation images of the adaptive evaluation (`../../adaptive_evaluation/results_adaptive/`).

New results therefore pair image by image with the adaptive evaluation.

## Scope

The adaptive evaluation of the original models already provides five results, which are not repeated:

- the closed-form equivalence;
- the EOT, transfer, and AutoAttack-component attacks;
- the per-sample worst case;
- the inference-time decomposition;
- the per-class statistics of α.

The experiments below add three things:

- training from scratch, with several seeds and controls;
- stronger versions of attacks whose convergence the adaptive evaluation leaves open;
- budgets other than the primary ones.

`analysis/validate_core_suite.py` checks on the stored per-sample results that the reduced attack suites used for the retrained models reach the 22-attack worst case of the adaptive evaluation. The largest gap is 0.13 pp for the core suite and 0.75 pp for the sweep suite.

## E0. Clean accuracy of the original models

**Motivation.** The benchmark evaluation drew its class-balanced test subsets without a seed. E0 checks whether the clean accuracies measured in the benchmark are consistent with the original models, and therefore whether the benchmark and the adaptive evaluation evaluate the same models.

**Design.** For every original model, the job reports:

- the accuracy on the full test set;
- the accuracy on the seeded balanced subset;
- the distribution over 1,000 random class-balanced subsets drawn with the benchmark's unseeded procedure;
- the exact range of accuracies attainable on any class-balanced subset.

**Reading.** A benchmark value inside the central 95% of the random-subset distribution is consistent with unseeded subsampling. A value outside that interval but inside the attainable range requires a specific subset. A value outside the attainable range cannot come from the model.

**Output.** `analysis/E0_provenance.txt`. **Manuscript:** Appendix I.

## E1. Training-seed replication (CNN and QShield-Net, 5 seeds each)

**Motivation.** Each original model is a single training run, and intervals over test images do not include the variability between training runs. The four topologies, which the analysis shows to be near-equivalent models, differ in worst-case robust accuracy by up to 8 pp, which is of the same order as the gain.

**Design.**

- `cnn` and `qshield` are each trained with seeds 0–4. `qshield` uses the Linear topology; by Corollary 1 the topology only relabels outcomes, and E6 tests the choice separately.
- Seed `s` fixes the class-balanced training subset, the batch order, and the initialization of the shared layers, so models with the same seed are paired.
- Each model is evaluated with the core adaptive suite on the 500 evaluation images. For QShield-Net, this includes the backbone, fixed-projection, and noise-off variants, which reproduce the inference-time decomposition on every seed.

**Analysis.**

- Mean ± SD over seeds.
- Paired-by-seed differences, with a t-based interval and an exact sign-flip p-value.
- A two-level bootstrap over images and seeds.
- Seed SD compared with the image-bootstrap SE.
- The position of the original models within the retrained distributions.

**Reading.** The difference QShield-Net − CNN is reported with seed-level uncertainty. If the two-level interval excludes 0, the gain is systematic at this budget; if it includes 0, the gain is not distinguishable from training variability. A seed SD much larger than the image SE means that single-run differences between topologies cannot be interpreted.

**Output.** `analysis/E1_E2_E3_E6_seeds_and_controls.txt`, `dat/seeds_<dataset>.dat`. **Manuscript:** Section 7.4, Fig. 4, Table 6.

## E2. Retrained controls: which component produces the gain?

**Motivation.** On OrganAMNIST and CIFAR-10, the inference-time decomposition places most of the gain in the backbone weights (term (i)), which reflects training and not inference. On CIFAR-10, σ/ε = 1.28, so input-noise training alone is a candidate explanation. QShield-Net itself is trained with the exact closed form (Corollary 2), so it is already the classical sampler of its prior.

**Models.** All models use the backbone, initialization, and protocol of QShield-Net. Each changes one component:

| Model | Change from `qshield` | Isolates |
|---|---|---|
| `cnn_noise` (5 seeds) | no fusion; σ = 0.01 in training and inference | input noise alone |
| `qshield_nonoise` (3) | σ = 0 | fusion with the random circuit prior, without input noise |
| `qshield_constprior` (3) | prior replaced by its mean (no per-pass randomness) | randomness of the prior |
| `qshield_uniform` (3) | prior replaced by the uniform distribution | the class-0 bias of the prior |
| `qshield_globalalpha` (3, extended plan) | one learned scalar α instead of the weighting MLP | input-dependent routing |

**Reading.** Each pre-specified comparison (`COMPARISONS` in `analysis/seeds_and_controls.py`) is read on all images and on the classes other than 0:

- If `cnn_noise` matches `qshield` (the interval of the difference includes 0) and exceeds `cnn`, the gain is attributed to input-noise training.
- If `qshield` − `cnn_noise` > 0 with an interval that excludes 0, the fusion contributes beyond the noise.
- `qshield_nonoise` − `cnn` measures the fusion without noise.
- `qshield` vs. `qshield_constprior` tests the randomness of the prior, and `qshield` vs. `qshield_uniform` tests its class bias.
- The class-0 routing statistics (backbone accuracy on class 0, share of passes with α < 0.5 on class 0) show whether the routing requires the class-0 prior and the input-dependent α.

The comparisons are not adjusted for multiplicity; their number is reported with the results.

**Output.** As E1. **Manuscript:** Section 7.4, Table 6.

## E3. Adversarially trained baseline

**Motivation.** The practical value of a gain of a few percentage points can only be judged against an established defense at the same budget.

**Design.**

- `cnn_at`: PGD adversarial training (10 steps of 2.5ε/10, random start), otherwise the same protocol, 1 seed.
- `qshield_at` (extended plan): the same for QShield-Net, to test whether hybrid training adds to adversarial training.
- Both are evaluated with the core suite and, in the extended plan, across budgets (E5).

**Reading.** `cnn_at` − `qshield` places the gain of QShield-Net on the scale of adversarial training, and `qshield_at` − `cnn_at` tests whether the two combine. With one seed, E3 calibrates the gain and is not a significance test.

**Manuscript:** Section 7.5, Table 6.

## E4. Convergence attacks on the original models

**Motivation.** Several properties of the adaptive evaluation leave its convergence open:

- The fixed-projection variant was attacked with the detached gradient, which ignores the input dependence of a fixed projection.
- APGD-T ran only on deterministic surrogates.
- Every attack used one restart, and on MNIST the last step of the suite still lowered the worst case by 3.5–9.9 pp.
- APGD-DLR is unusually weak against QShield-Net.
- On MNIST, class-0 images remain robust, although raising α would expose the backbone, which classifies 0–26% of them correctly.

**Design.**

- The fixed-projection variant with gradients through the closed form (`@fixeddiff`), attacked with APGD-CE (3 restarts), APGD-DLR, and APGD-T (3 restarts).
- APGD-CE and APGD-T with 3 restarts on the backbone.
- APGD-T with EOT over 5 passes directly on the complete model.
- PGD with the Carlini–Wagner margin loss and EOT.
- A class-0 fusion attack: 200 steps, EOT, 5 restarts, maximizing the logit of α plus the backbone's cross-entropy.
- For the CNN: APGD-CE and APGD-T with 3 restarts, and the margin loss.

The results are merged image by image with those of the adaptive evaluation, on its attacked images.

**Reading.**

- If the merged worst case is close to that of the adaptive evaluation, the worst case has converged for these attack families.
- If it drops, the merged values replace the earlier ones, and the drop and the attacks that cause it are reported.
- The class-0 attack shows whether the class-0 robustness on MNIST survives an attack aimed at the fusion.

**Output:** `analysis/E4_attack_strength.txt`. **Manuscript:** Section 7.2, Tables 4, 5, and F8.

## E5. Budget sweep (extended plan)

**Motivation.** The primary budgets are smaller than the standard ones, and a gain measured at one budget may be specific to it.

**Design.**

- The sweep suite (validated gap at most 0.75 pp) at MNIST {8, 16, 32, 48, 64, 76}/255, OrganAMNIST {2, 4, 8, 12, 16}/255, and CIFAR-10 {1, 2, 4, 8}/255. These include the standard budgets 0.3 (≈ 76/255) and 8/255.
- Models: the original CNN, QShield-Net-Linear, and QShield-Net-Star, and seed 0 of `cnn`, `cnn_noise`, `qshield`, and `cnn_at`.

**Reading.** Robust accuracy is reported as a function of ε, with paired differences at each budget. Whether the gain persists, grows, or vanishes with ε is reported as measured.

**Manuscript:** Section 7.5, Fig. 5.

## E6. Topology replication (extended plan)

**Motivation.** The analysis predicts that the topology acts only through a relabeling (I4). The large gain of the original QShield-Net-Star on OrganAMNIST lies in its backbone. E6 tests whether differences between topologies are stable across seeds.

**Design.** QShield-Net-None, -Star, and -Full with seeds 0–2, compared with `qshield` (Linear, seeds 0–4). A one-way ANOVA over topologies uses the seeds as replicates.

**Reading.** If topology differences are not distinguishable from seed variation, single-run topology differences reflect training variability, consistent with (I4).

**Manuscript:** Section 7.4, Table 6.

## E7. Training dynamics (logged during training, no extra jobs)

**Motivation.** E7 measures when during training the backbone hands class 0 over to the prior, and whether a robustness difference appears early.

**Design.** At the end of every epoch, on a fixed probe set of 1,000 test images, the pipeline records:

- the accuracy of the complete model and of the backbone, by class;
- α by class (mean, and share below 0.5).

For seed 0, it also records the PGD-20 robust accuracy of the complete model and the backbone on 200 probe images.

**Output.** `analysis/E7_training_dynamics.txt`, `dat/dynamics_<dataset>.dat`. **Manuscript:** Appendix G.2, Table G10.

## E8. Circuit noise (extended plan)

**Motivation.** Remark 1 bounds the direct effect of the configured circuit noise at 0.011 in total variation. A retrained comparison tests whether training with the noise changes robustness.

**Design.** `qshield_noiseless` (η = 0) and `qshield_strongnoise` (η = 0.1, total-variation bound 0.23), each with 3 seeds.

**Reading.** If `qshield` and `qshield_noiseless` are indistinguishable, this supports (I4) empirically. The strong-noise model shows whether noise of non-negligible strength changes robustness.

**Manuscript:** Section 7.4, Table 6.
