# Plan of the redesign experiments

This plan specifies the two redesign experiments and their follow-up study. The questions, models, comparisons, and decision rules were fixed before any model of these experiments was trained or evaluated. Results are reported however they come out. The decision rules say how a result is read and whether the next stage is run; they do not predict an outcome.

All results are written to `results_redesign/`. The results in `results/` are only read, never modified.

## Questions

- **Q1 (gate 1, plan `readout_redesign`).** Does removing the outcome-to-class readout and the input-dependent routing of QShield-Net remove the routing of class 0 to the prior without lowering robustness? Tested with the original architecture and protocol.
- **Q2 (gate 2, plan `reuploading_head`).** With an adversarially trained, CIFAR-style backbone, does a trainable, differentiable quantum head add robustness beyond a classical head of the same functional form? Does it add robustness beyond adversarial training alone?
- **Q3 (gate 3, plan `reuploading_followup`, only if gate 2 passes).** Does the result of gate 2 hold on all three datasets, with 5 seeds, the standard budgets, and both PGD-AT and TRADES as baselines?

## Gate 1: readout-bias redesign

**Protocol.** Identical to the `qshield` model of the core plan:

- **Training:** ImageNet-pretrained ResNet-18 with the single-channel stem for grayscale inputs; Adam (learning rate 10⁻³, weight decay 10⁻⁴); 10 epochs; batch size 128; no augmentation.
- **Noise and branch:** input noise σ = 0.01; logit interface with a projection redrawn at every pass, κ = 0.1; closed-form 4-qubit circuit (Linear topology, mixed noise η = 0.005); branch angles detached.
- **Evaluation:** primary budgets; core suite; the same 500 evaluation images.
- **Seeds:** 0–2. A seed gives the same training subset and batch order as in the core plan, so the comparisons are paired by seed.

| Model | Readout | Fusion | Isolates |
| --- | --- | --- | --- |
| `g1_fix` | Pauli expectations ⟨Zᵢ⟩, ⟨ZᵢZᵢ₊₁⟩ (ring; 8 features from all 16 outcomes) → trainable linear map to K logits | Residual in logit space: y = y_c + γ·W_q·q, with γ learned and starting at 0 | The full redesign |
| `g1_resid_probs` | Logarithm of the original truncated, renormalized outcome probabilities (K values) → trainable linear map | Residual, as above | The change of fusion alone (the outcome-to-class readout stays) |
| `g1_gate_pauli` | Pauli expectations → trainable linear map → softmax: a learned prior that favors no class at initialization | Original α-gated amplitude fusion with the weighting MLP | The change of readout alone (routing remains possible) |

References, read from `results/` with the same seeds: `qshield`, `cnn_noise`, `qshield_uniform`, and `qshield_globalalpha`.

**Measures.**

- **Clean accuracy** on the full class-balanced test set, overall and per class.
- **Backbone accuracy on class 0, and the routing gap:** the backbone's mean accuracy on classes 1 to K−1 minus its accuracy on class 0.
- **Routing** (gated model): share of passes with α < 0.5 on class 0.
- **Robustness:** worst-case robust accuracy (RA) under the core suite, overall, on class 0, and on the other classes.
- **Size of the quantum term** (residual models): |γ| and the per-class mean of γ·W_q·q.

**Pre-specified comparisons** (paired by seed; two-level bootstrap over images and seeds; not adjusted for multiplicity):

1. `g1_fix` − `qshield`: RA (all images, class 0, other classes), clean accuracy, and the routing gap.
2. `g1_fix` − `cnn_noise`: RA. Is there any effect beyond input-noise training once the routing is removed?
3. `g1_resid_probs` − `qshield` and `g1_gate_pauli` − `qshield`: the routing gap and RA.

**Decision rule.** Gate 1 passes if both of the following hold:

- On every dataset and every seed, `g1_fix` has a routing gap below 10 pp.
- On every dataset, the lower bound of the two-level 95% interval of RA(`g1_fix`) − RA(`qshield`) is above −3 pp.

The non-inferiority margin of −3 pp is about the half-width of a three-seed interval. The result is reported either way, and gate 2 runs regardless of gate 1, because it uses a different backbone.

## Gate 2: re-uploading quantum head under adversarial training (CIFAR-10)

**Protocol, shared by all models.**

- **Backbone:** CIFAR-style ResNet-18 (3×3, stride-1 stem without max pooling; BasicBlocks [2, 2, 2, 2]; 512-dimensional penultimate features h), trained from scratch with per-channel input normalization inside the model.
- **Optimization:** SGD with Nesterov momentum 0.9, learning rate 0.1, weight decay 5·10⁻⁴, cosine decay to 0 over 30 epochs, batch size 128.
- **Data:** random crops (padding 4) and horizontal flips; mixed precision in training only.
- **Adversarial training:** PGD-AT at ε = 8/255 (10 steps of 2/255, random start, crafted in evaluation mode).
- **Seeds:** 0–2.

**Heads.** Every head has the logits W_c·h + γ·W_q·q(u), with γ a learned scalar that starts at 0. The exception is `g2_cnn_at`, which has no second term. The angles are u = s ⊙ (LayerNorm(h)·W) ∈ ℝ¹², where W (512×12) and the per-angle scales s are learned and fixed after training.

| Model | q(u) | Trainable head parameters (besides W, s, W_q, γ) |
| --- | --- | --- |
| `g2_cnn_at` | none (linear classifier) | — |
| `g2_qhead_at` | 6-qubit statevector circuit with 2 re-uploading layers. Each layer applies R_Y(π/2 + u) to every qubit, a ring of CZ gates, and trainable R_Y and R_Z rotations on every qubit. Readout: ⟨Zᵢ⟩ and ⟨ZᵢZᵢ₊₁⟩ (12 values); exact and differentiable, without circuit noise or shot sampling | 24 rotation angles |
| `g2_fourier_at` | Classical surrogate: tanh(M·[cos u, sin u, cos 2u, sin 2u]), with a trainable 12×48 matrix M; the same bounded trigonometric form and frequencies as the 2-layer re-uploading circuit | 588 |
| `g2_mlp_at` | Classical MLP: tanh(Linear(32→12)(GELU(Linear(12→32)(u)))) | 812 |

The classical heads have more trainable parameters than the circuit, which favors the classical side.

**Evaluation.**

- **Images:** 1,000 stratified CIFAR-10 test images (test seed 0); clean accuracy on the full test set.
- **Budgets:** ε = 8/255 (the training budget; primary) and 2/255 (the primary budget of the QShield-Net evaluation).
- **Attacks:** APGD-CE, APGD-DLR, and APGD-T (9 target classes), each with 100 steps, and Square Attack with 5,000 queries. APGD-CE and APGD-T are also crafted on the head-ablated model (γ = 0) and transferred.
- **Worst case:** per sample, over all attacks.
- **Gradient masking:** all models are deterministic and differentiable end to end, so no gradient approximation is needed. Square Attack provides the gradient-free check.

**Pre-specified comparisons** (at 8/255 unless stated otherwise; paired by seed; two-level bootstrap):

1. **Primary:** RA(`g2_qhead_at`) − RA(`g2_fourier_at`).
2. RA(`g2_qhead_at`) − RA(`g2_mlp_at`).
3. RA and clean accuracy of `g2_qhead_at` − `g2_cnn_at`.
4. Comparisons 1–3 at 2/255.
5. The learned |γ| of each model, and the RA of the head-ablated model against the complete model, to show whether the second term is used at all.

**Decision rule.** Gate 3 runs if either of the following holds for the primary comparison:

- the point estimate is at least 1.0 pp;
- the lower bound of its 95% interval is above 0.

Otherwise, the experiments stop after gate 2, with the conclusion that the quantum head adds nothing beyond its classical surrogate.

## Gate 3: follow-up study (only if gate 2 passes)

**Datasets and budgets.**

| Dataset | Training budget | Evaluation budgets | Epochs |
| --- | --- | --- | --- |
| CIFAR-10 | 8/255 | 8/255 and 2/255 | 30 |
| MNIST | 0.3 | 0.3 and 32/255 | 20 |
| OrganAMNIST | 8/255 | 8/255 and 2/255 | 20 |

MNIST and OrganAMNIST use the same backbone with one input channel, and random crops without flips. On MNIST, the training budget is ramped linearly from 0 to 0.3 over the first 5 epochs, a common safeguard against PGD-AT failing to start at large budgets. The ramp applies to all models.

**Models.**

- `g3_cnn_at`, `g3_qhead_at`, `g3_fourier_at`: PGD-AT, seeds 0–4.
- `g3_cnn_trades`, `g3_qhead_trades`: TRADES (β = 6, 10-step KL attack), seeds 0–2.

**Evaluation.** As in gate 2, on 1,000 images per dataset. FAB-T is not included; Square Attack is the gradient-free component.

**Claim criteria** (two-level bootstrap):

- **"The quantum head improves on adversarial training"** requires, on a given dataset and against both `g3_cnn_at` and `g3_cnn_trades`:
  - a robust-accuracy difference whose lower 95% bound is above 0;
  - a clean-accuracy difference whose lower bound is at or above −0.5 pp.
- **"The gain is attributable to the quantum circuit"** additionally requires the same robust-accuracy criterion against `g3_fourier_at`.

Results are reported per dataset, without pooling across datasets.

## Reporting

- **Gate 1** is reported as a test of the design implications of the analysis of QShield-Net, in either outcome.
- **Gates 2 and 3** are reported as a test of whether a hybrid head that avoids the properties identified in QShield-Net adds robustness under adversarial training. The wording follows the decision rules above.
