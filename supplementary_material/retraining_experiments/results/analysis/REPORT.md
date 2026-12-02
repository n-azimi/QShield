# Retraining experiments: results report

Plan `extended`. Results folder: `results`.

This report lists numbers only. Interpret them with the pre-specified questions and decision rules in `preregistration/attribution_calibration_plan.md`; every number is traceable to the JSON files named below.

## Experiment map

| Experiment | Question | Manuscript | Files |
|---|---|---|---|
| validate_core_suite | The reduced core and sweep suites reach the worst case of the full adaptive suite | Appendix C.3 | `analysis/validate_core_suite.txt`, `.json` |
| E0_provenance | Clean accuracy of the original models on the full test set and on class-balanced subsets | Appendix I, Table I14 | `analysis/E0_provenance.txt`, `.json` |
| E1 | Gain of QShield-Net over the CNN with seed-level uncertainty | Section 7.4, Fig. 4, Table 6 | `analysis/E1_E2_E3_E6_seeds_and_controls.txt`, `.json` |
| E2 | Which component produces the gain (input noise, prior, its randomness, its class bias, alpha) | Section 7.4, Table 6 | `analysis/E1_E2_E3_E6_seeds_and_controls.txt`, `.json` |
| E3 | Gain relative to adversarial training | Section 7.5, Table 6 | `analysis/E1_E2_E3_E6_seeds_and_controls.txt`, `.json` |
| E4_attack_strength | Worst case of the original models over all 30 adaptive attacks | Section 7.2, Tables 4, 5, and F8 | `analysis/E4_attack_strength.txt`, `.json` |
| E5_eps_sweep | Robust accuracy across budgets, including the standard ones | Section 7.5, Fig. 5 | `analysis/E5_eps_sweep.txt`, `.json` |
| E6 | Topology differences across seeds | Section 7.4, Table 6 | `analysis/E1_E2_E3_E6_seeds_and_controls.txt`, `.json` |
| E7_training_dynamics | When the backbone defers class 0 to the prior during training | Appendix G.2, Table G10 | `analysis/E7_training_dynamics.txt`, `.json` |
| E8 | Effect of the circuit noise when retrained without it (eta = 0) or with much more (eta = 0.1) | Section 7.4, Table 6 | `analysis/E1_E2_E3_E6_seeds_and_controls.txt`, `.json` |

## Key numbers

### validate_core_suite
- largest gap of the core suite to the 22-attack worst case: 0.13 pp

### E0_provenance
- CIFAR10 | CNN: reported 79.7, full test 79.69, attainable on balanced subsets 79.69-79.69
- CIFAR10 | DNN: reported 48.3, full test 48.30, attainable on balanced subsets 48.30-48.30
- CIFAR10 | None: reported 77.61, full test 77.61, attainable on balanced subsets 77.55-77.55
- CIFAR10 | Linear: reported 75.27, full test 75.26, attainable on balanced subsets 75.01-75.01
- CIFAR10 | Star: reported 79.53, full test 79.82, attainable on balanced subsets 79.67-79.67
- CIFAR10 | Full: reported 79.59, full test 79.39, attainable on balanced subsets 79.07-79.07
- OrganAMNIST | CNN: reported 89.2, full test 89.03, attainable on balanced subsets 77.39-96.81
- OrganAMNIST | DNN: reported 63.89, full test 63.23, attainable on balanced subsets 39.99-84.72
- OrganAMNIST | None: reported 84.31, full test 86.15, attainable on balanced subsets 71.17-93.59
- OrganAMNIST | Linear: reported 87.94, full test 86.71, attainable on balanced subsets 72.47-94.45
- OrganAMNIST | Star: reported 86.08, full test 85.99, attainable on balanced subsets 71.45-95.86
- OrganAMNIST | Full: reported 85.85, full test 84.90, attainable on balanced subsets 68.63-96.49
- MNIST | CNN: reported 99.15, full test 97.89, attainable on balanced subsets 97.63-99.87
- MNIST | DNN: reported 97.09, full test 97.63, attainable on balanced subsets 97.34-99.66
- MNIST | None: reported 98.21, full test 98.08, attainable on balanced subsets 97.84-99.65
- MNIST | Linear: reported 98.88, full test 99.04, attainable on balanced subsets 98.92-99.93
- MNIST | Star: reported 98.65, full test 98.67, attainable on balanced subsets 98.50-99.90
- MNIST | Full: reported 99.06, full test 99.11, attainable on balanced subsets 98.98-99.82

### E1_E2_E3_E6_seeds_and_controls
- CIFAR10 | E1 total gain: paired +5.18 [+2.24, +8.11] pp, 2-level bootstrap +5.18 [+2.91, +7.50] pp, seeds 5/5
- CIFAR10 | E1 backbone effect (term i): paired +2.20 [-1.79, +6.19] pp, 2-level bootstrap +2.20 [-0.32, +4.76] pp, seeds 5/5
- CIFAR10 | E2 QShield vs noise-only: paired +0.54 [-1.49, +2.57] pp, 2-level bootstrap +0.54 [-1.78, +2.90] pp, seeds 5/5
- CIFAR10 | E2 noise-only control: paired +4.64 [+2.40, +6.88] pp, 2-level bootstrap +4.64 [+2.16, +7.19] pp, seeds 5/5
- CIFAR10 | E2 effect of input noise within QShield: paired +4.37 [-2.80, +11.55] pp, 2-level bootstrap +4.05 [+1.19, +6.85] pp, seeds 5/3
- CIFAR10 | E2 random vs constant prior: paired -1.05 [-8.98, +6.88] pp, 2-level bootstrap -1.37 [-4.35, +1.80] pp, seeds 5/3
- CIFAR10 | E2 class-0 prior vs uniform prior: paired +2.04 [+1.17, +2.91] pp, 2-level bootstrap +1.72 [-0.81, +4.21] pp, seeds 5/3
- CIFAR10 | E2 input-dependent vs global alpha: paired +1.08 [-4.36, +6.52] pp, 2-level bootstrap +0.76 [-1.84, +3.37] pp, seeds 5/3
- CIFAR10 | E3 adversarial training vs QShield: paired - pp, 2-level bootstrap +41.82 [+37.81, +45.87] pp, seeds 1/5
- CIFAR10 | E3 QShield + AT vs AT: paired - pp, 2-level bootstrap -0.88 [-4.33, +2.48] pp, seeds 1/1
- CIFAR10 | E6 None vs Linear: paired -0.57 [-5.00, +3.86] pp, 2-level bootstrap -0.25 [-2.66, +2.12] pp, seeds 3/5
- CIFAR10 | E6 Star vs Linear: paired +0.64 [-1.03, +2.32] pp, 2-level bootstrap +0.96 [-1.32, +3.31] pp, seeds 3/5
- CIFAR10 | E6 Full vs Linear: paired +3.78 [-1.46, +9.03] pp, 2-level bootstrap +4.10 [+0.84, +7.26] pp, seeds 3/5
- CIFAR10 | E8 configured vs noiseless circuit: paired -1.09 [-3.36, +1.17] pp, 2-level bootstrap -1.41 [-3.73, +0.91] pp, seeds 5/3
- CIFAR10 | E8 strong vs configured circuit noise: paired +2.38 [-0.30, +5.06] pp, 2-level bootstrap +2.70 [+0.06, +5.36] pp, seeds 3/5
- OrganAMNIST | E1 total gain: paired +4.17 [-2.15, +10.49] pp, 2-level bootstrap +4.17 [+0.39, +8.39] pp, seeds 5/5
- OrganAMNIST | E1 backbone effect (term i): paired +3.00 [-2.70, +8.70] pp, 2-level bootstrap +3.00 [-0.80, +7.12] pp, seeds 5/5
- OrganAMNIST | E2 QShield vs noise-only: paired +1.25 [-1.02, +3.51] pp, 2-level bootstrap +1.25 [-1.80, +4.32] pp, seeds 5/5
- OrganAMNIST | E2 noise-only control: paired +2.92 [-4.09, +9.93] pp, 2-level bootstrap +2.92 [-1.42, +7.45] pp, seeds 5/5
- OrganAMNIST | E2 effect of input noise within QShield: paired +1.93 [-6.72, +10.59] pp, 2-level bootstrap +1.60 [-1.81, +4.84] pp, seeds 5/3
- OrganAMNIST | E2 random vs constant prior: paired -1.78 [-7.15, +3.60] pp, 2-level bootstrap -2.11 [-6.48, +2.23] pp, seeds 5/3
- OrganAMNIST | E2 class-0 prior vs uniform prior: paired -4.96 [-12.99, +3.07] pp, 2-level bootstrap -5.29 [-8.24, -2.20] pp, seeds 5/3
- OrganAMNIST | E2 input-dependent vs global alpha: paired +3.51 [-6.69, +13.70] pp, 2-level bootstrap +3.17 [-1.07, +7.85] pp, seeds 5/3
- OrganAMNIST | E3 adversarial training vs QShield: paired - pp, 2-level bootstrap +37.83 [+33.90, +41.78] pp, seeds 1/5
- OrganAMNIST | E3 QShield + AT vs AT: paired - pp, 2-level bootstrap +2.95 [+0.14, +5.72] pp, seeds 1/1
- OrganAMNIST | E6 None vs Linear: paired -0.23 [-7.37, +6.91] pp, 2-level bootstrap +0.10 [-3.43, +3.61] pp, seeds 3/5
- OrganAMNIST | E6 Star vs Linear: paired -0.80 [-5.16, +3.56] pp, 2-level bootstrap -0.47 [-4.19, +2.97] pp, seeds 3/5
- OrganAMNIST | E6 Full vs Linear: paired +0.03 [-10.29, +10.35] pp, 2-level bootstrap +0.36 [-4.46, +4.81] pp, seeds 3/5
- OrganAMNIST | E8 configured vs noiseless circuit: paired +0.07 [-12.34, +12.48] pp, 2-level bootstrap -0.26 [-5.30, +5.91] pp, seeds 5/3
- OrganAMNIST | E8 strong vs configured circuit noise: paired +1.19 [-15.83, +18.20] pp, 2-level bootstrap +1.52 [-4.13, +7.04] pp, seeds 3/5
- MNIST | E1 total gain: paired +3.31 [-2.10, +8.72] pp, 2-level bootstrap +3.31 [-0.08, +7.01] pp, seeds 5/5
- MNIST | E1 backbone effect (term i): paired +1.80 [-3.05, +6.65] pp, 2-level bootstrap +1.80 [-1.20, +5.04] pp, seeds 5/5
- MNIST | E2 QShield vs noise-only: paired +2.12 [-3.01, +7.25] pp, 2-level bootstrap +2.12 [-0.98, +5.71] pp, seeds 5/5
- MNIST | E2 noise-only control: paired +1.19 [-1.39, +3.76] pp, 2-level bootstrap +1.19 [-0.89, +3.03] pp, seeds 5/5
- MNIST | E2 effect of input noise within QShield: paired +5.16 [-8.55, +18.86] pp, 2-level bootstrap +3.10 [-0.54, +7.24] pp, seeds 5/3
- MNIST | E2 random vs constant prior: paired +4.11 [-4.54, +12.76] pp, 2-level bootstrap +2.05 [-1.03, +5.53] pp, seeds 5/3
- MNIST | E2 class-0 prior vs uniform prior: paired +3.85 [-6.94, +14.64] pp, 2-level bootstrap +1.79 [-1.43, +5.43] pp, seeds 5/3
- MNIST | E2 input-dependent vs global alpha: paired +1.35 [-10.67, +13.36] pp, 2-level bootstrap -0.71 [-4.33, +3.13] pp, seeds 5/3
- MNIST | E3 adversarial training vs QShield: paired - pp, 2-level bootstrap +87.09 [+82.90, +90.69] pp, seeds 1/5
- MNIST | E3 QShield + AT vs AT: paired - pp, 2-level bootstrap +1.24 [+0.13, +2.50] pp, seeds 1/1
- MNIST | E6 None vs Linear: paired -3.77 [-12.94, +5.40] pp, 2-level bootstrap -1.71 [-5.86, +2.16] pp, seeds 3/5
- MNIST | E6 Star vs Linear: paired +0.06 [-7.32, +7.44] pp, 2-level bootstrap +2.11 [-4.05, +9.07] pp, seeds 3/5
- MNIST | E6 Full vs Linear: paired -0.23 [-5.53, +5.07] pp, 2-level bootstrap +1.83 [-1.94, +5.26] pp, seeds 3/5
- MNIST | E8 configured vs noiseless circuit: paired +0.73 [-3.57, +5.02] pp, 2-level bootstrap -1.33 [-5.72, +3.23] pp, seeds 5/3
- MNIST | E8 strong vs configured circuit noise: paired -1.90 [-3.28, -0.52] pp, 2-level bootstrap +0.15 [-4.40, +4.88] pp, seeds 3/5

### E4_attack_strength
- CIFAR10 | CNN:deployed: RA 16.00 -> 15.80 (drop 0.20 pp)
- CIFAR10 | None:deployed: RA 20.49 -> 20.32 (drop 0.17 pp)
- CIFAR10 | Linear:deployed: RA 24.83 -> 24.62 (drop 0.21 pp)
- CIFAR10 | Star:deployed: RA 23.38 -> 23.11 (drop 0.27 pp)
- CIFAR10 | Full:deployed: RA 24.04 -> 23.83 (drop 0.21 pp)
- CIFAR10 | mean gain over CNN with merged worst case: +7.17 [+4.63, +9.75] pp
- OrganAMNIST | CNN:deployed: RA 24.60 -> 24.40 (drop 0.20 pp)
- OrganAMNIST | None:deployed: RA 25.20 -> 25.16 (drop 0.04 pp)
- OrganAMNIST | Linear:deployed: RA 25.95 -> 25.60 (drop 0.35 pp)
- OrganAMNIST | Star:deployed: RA 33.40 -> 33.24 (drop 0.16 pp)
- OrganAMNIST | Full:deployed: RA 28.14 -> 28.02 (drop 0.12 pp)
- OrganAMNIST | mean gain over CNN with merged worst case: +3.60 [+1.30, +5.92] pp
- MNIST | CNN:deployed: RA 3.40 -> 3.00 (drop 0.40 pp)
- MNIST | None:deployed: RA 7.00 -> 6.89 (drop 0.11 pp)
- MNIST | Linear:deployed: RA 4.55 -> 4.30 (drop 0.25 pp)
- MNIST | Star:deployed: RA 7.11 -> 6.40 (drop 0.71 pp)
- MNIST | Full:deployed: RA 5.44 -> 5.18 (drop 0.26 pp)
- MNIST | mean gain over CNN with merged worst case: +2.69 [+0.94, +4.46] pp

### E5_eps_sweep
- CIFAR10 | released/QS-Linear - released/CNN @ 1: +2.23 [-2.17, +6.59] pp
- CIFAR10 | released/QS-Linear - released/CNN @ 2: +8.94 [+5.34, +12.58] pp
- CIFAR10 | released/QS-Linear - released/CNN @ 4: +1.91 [+0.59, +3.37] pp
- CIFAR10 | released/QS-Linear - released/CNN @ 8: +0.08 [+0.00, +0.24] pp
- CIFAR10 | released/QS-Star - released/CNN @ 1: +0.49 [-3.73, +4.63] pp
- CIFAR10 | released/QS-Star - released/CNN @ 2: +7.41 [+4.10, +10.67] pp
- CIFAR10 | released/QS-Star - released/CNN @ 4: +0.39 [-0.55, +1.34] pp
- CIFAR10 | released/QS-Star - released/CNN @ 8: +0.00 [+0.00, +0.00] pp
- CIFAR10 | qshield/seed0 - cnn/seed0 @ 1: +10.03 [+5.88, +14.27] pp
- CIFAR10 | qshield/seed0 - cnn/seed0 @ 2: +4.39 [+1.48, +7.37] pp
- CIFAR10 | qshield/seed0 - cnn/seed0 @ 4: +0.14 [-0.46, +0.80] pp
- CIFAR10 | qshield/seed0 - cnn/seed0 @ 8: +0.04 [+0.00, +0.12] pp
- CIFAR10 | cnn_noise/seed0 - cnn/seed0 @ 1: +6.67 [+3.01, +10.40] pp
- CIFAR10 | cnn_noise/seed0 - cnn/seed0 @ 2: +6.11 [+3.17, +9.06] pp
- CIFAR10 | cnn_noise/seed0 - cnn/seed0 @ 4: +0.04 [-0.49, +0.48] pp
- CIFAR10 | cnn_noise/seed0 - cnn/seed0 @ 8: +0.00 [+0.00, +0.00] pp
- CIFAR10 | cnn_at/seed0 - cnn/seed0 @ 1: +32.00 [+27.60, +36.60] pp
- CIFAR10 | cnn_at/seed0 - cnn/seed0 @ 2: +46.40 [+41.80, +51.00] pp
- CIFAR10 | cnn_at/seed0 - cnn/seed0 @ 4: +34.60 [+30.60, +39.00] pp
- CIFAR10 | cnn_at/seed0 - cnn/seed0 @ 8: +6.80 [+4.60, +9.00] pp
- CIFAR10 | qshield/seed0 - cnn_noise/seed0 @ 1: +3.36 [-0.36, +6.97] pp
- CIFAR10 | qshield/seed0 - cnn_noise/seed0 @ 2: -1.72 [-4.67, +1.29] pp
- CIFAR10 | qshield/seed0 - cnn_noise/seed0 @ 4: +0.10 [-0.24, +0.51] pp
- CIFAR10 | qshield/seed0 - cnn_noise/seed0 @ 8: +0.04 [+0.00, +0.12] pp
- CIFAR10 | cnn_at/seed0 - qshield/seed0 @ 1: +21.97 [+17.88, +26.23] pp
- CIFAR10 | cnn_at/seed0 - qshield/seed0 @ 2: +42.01 [+37.69, +46.43] pp
- CIFAR10 | cnn_at/seed0 - qshield/seed0 @ 4: +34.46 [+30.40, +38.80] pp
- CIFAR10 | cnn_at/seed0 - qshield/seed0 @ 8: +6.76 [+4.60, +9.00] pp
- OrganAMNIST | released/QS-Linear - released/CNN @ 2: +0.15 [-3.33, +3.57] pp
- OrganAMNIST | released/QS-Linear - released/CNN @ 4: +2.24 [-1.69, +6.13] pp
- OrganAMNIST | released/QS-Linear - released/CNN @ 8: +1.32 [-1.57, +4.23] pp
- OrganAMNIST | released/QS-Linear - released/CNN @ 12: -1.09 [-3.10, +0.82] pp
- OrganAMNIST | released/QS-Linear - released/CNN @ 16: +0.10 [-1.68, +1.90] pp
- OrganAMNIST | released/QS-Star - released/CNN @ 2: +1.18 [-2.75, +5.00] pp
- OrganAMNIST | released/QS-Star - released/CNN @ 4: +5.16 [+0.52, +9.83] pp
- OrganAMNIST | released/QS-Star - released/CNN @ 8: +8.55 [+4.90, +12.35] pp
- OrganAMNIST | released/QS-Star - released/CNN @ 12: +0.20 [-2.31, +2.68] pp
- OrganAMNIST | released/QS-Star - released/CNN @ 16: -0.84 [-2.44, +0.70] pp
- OrganAMNIST | qshield/seed0 - cnn/seed0 @ 2: +16.30 [+12.05, +20.46] pp
- OrganAMNIST | qshield/seed0 - cnn/seed0 @ 4: +21.15 [+16.55, +25.73] pp
- OrganAMNIST | qshield/seed0 - cnn/seed0 @ 8: +12.57 [+9.00, +16.21] pp
- OrganAMNIST | qshield/seed0 - cnn/seed0 @ 12: +5.84 [+3.57, +8.27] pp
- OrganAMNIST | qshield/seed0 - cnn/seed0 @ 16: +3.32 [+1.32, +5.40] pp
- OrganAMNIST | cnn_noise/seed0 - cnn/seed0 @ 2: +15.37 [+10.91, +19.94] pp
- OrganAMNIST | cnn_noise/seed0 - cnn/seed0 @ 4: +18.64 [+13.90, +23.42] pp
- OrganAMNIST | cnn_noise/seed0 - cnn/seed0 @ 8: +12.94 [+9.32, +16.62] pp
- OrganAMNIST | cnn_noise/seed0 - cnn/seed0 @ 12: +6.45 [+3.60, +9.38] pp
- OrganAMNIST | cnn_noise/seed0 - cnn/seed0 @ 16: +1.84 [-0.30, +4.03] pp
- OrganAMNIST | cnn_at/seed0 - cnn/seed0 @ 2: +19.60 [+15.20, +24.00] pp
- OrganAMNIST | cnn_at/seed0 - cnn/seed0 @ 4: +34.20 [+29.60, +38.60] pp
- OrganAMNIST | cnn_at/seed0 - cnn/seed0 @ 8: +48.40 [+43.80, +53.00] pp
- OrganAMNIST | cnn_at/seed0 - cnn/seed0 @ 12: +43.60 [+39.20, +48.00] pp
- OrganAMNIST | cnn_at/seed0 - cnn/seed0 @ 16: +30.20 [+26.20, +34.40] pp
- OrganAMNIST | qshield/seed0 - cnn_noise/seed0 @ 2: +0.93 [-2.10, +3.97] pp
- OrganAMNIST | qshield/seed0 - cnn_noise/seed0 @ 4: +2.51 [-1.05, +6.07] pp
- OrganAMNIST | qshield/seed0 - cnn_noise/seed0 @ 8: -0.37 [-3.92, +3.16] pp
- OrganAMNIST | qshield/seed0 - cnn_noise/seed0 @ 12: -0.61 [-3.21, +2.02] pp
- OrganAMNIST | qshield/seed0 - cnn_noise/seed0 @ 16: +1.48 [-0.35, +3.40] pp
- OrganAMNIST | cnn_at/seed0 - qshield/seed0 @ 2: +3.30 [-0.20, +6.76] pp
- OrganAMNIST | cnn_at/seed0 - qshield/seed0 @ 4: +13.05 [+9.50, +16.72] pp
- OrganAMNIST | cnn_at/seed0 - qshield/seed0 @ 8: +35.83 [+31.71, +39.99] pp
- OrganAMNIST | cnn_at/seed0 - qshield/seed0 @ 12: +37.76 [+33.44, +42.21] pp
- OrganAMNIST | cnn_at/seed0 - qshield/seed0 @ 16: +26.88 [+22.99, +30.93] pp
- MNIST | released/QS-Linear - released/CNN @ 8: +8.24 [+5.61, +11.01] pp
- MNIST | released/QS-Linear - released/CNN @ 16: +17.17 [+12.34, +21.99] pp
- MNIST | released/QS-Linear - released/CNN @ 32: +1.54 [-0.68, +3.82] pp
- MNIST | released/QS-Linear - released/CNN @ 48: +0.00 [+0.00, +0.00] pp
- MNIST | released/QS-Linear - released/CNN @ 64: +0.00 [+0.00, +0.00] pp
- MNIST | released/QS-Linear - released/CNN @ 76: +0.00 [+0.00, +0.00] pp
- MNIST | released/QS-Star - released/CNN @ 8: +6.33 [+3.38, +9.33] pp
- MNIST | released/QS-Star - released/CNN @ 16: +17.35 [+12.41, +22.28] pp
- MNIST | released/QS-Star - released/CNN @ 32: +3.58 [+1.20, +5.99] pp
- MNIST | released/QS-Star - released/CNN @ 48: +0.00 [+0.00, +0.00] pp
- MNIST | released/QS-Star - released/CNN @ 64: +0.00 [+0.00, +0.00] pp
- MNIST | released/QS-Star - released/CNN @ 76: +0.00 [+0.00, +0.00] pp
- MNIST | qshield/seed0 - cnn/seed0 @ 8: -0.47 [-2.43, +1.54] pp
- MNIST | qshield/seed0 - cnn/seed0 @ 16: +0.97 [-3.01, +4.90] pp
- MNIST | qshield/seed0 - cnn/seed0 @ 32: -0.25 [-2.52, +2.00] pp
- MNIST | qshield/seed0 - cnn/seed0 @ 48: +0.00 [+0.00, +0.00] pp
- MNIST | qshield/seed0 - cnn/seed0 @ 64: +0.00 [+0.00, +0.00] pp
- MNIST | qshield/seed0 - cnn/seed0 @ 76: +0.00 [+0.00, +0.00] pp
- MNIST | cnn_noise/seed0 - cnn/seed0 @ 8: -0.35 [-2.26, +1.58] pp
- MNIST | cnn_noise/seed0 - cnn/seed0 @ 16: -2.02 [-5.78, +1.82] pp
- MNIST | cnn_noise/seed0 - cnn/seed0 @ 32: -2.12 [-4.02, -0.41] pp
- MNIST | cnn_noise/seed0 - cnn/seed0 @ 48: +0.00 [+0.00, +0.00] pp
- MNIST | cnn_noise/seed0 - cnn/seed0 @ 64: +0.00 [+0.00, +0.00] pp
- MNIST | cnn_noise/seed0 - cnn/seed0 @ 76: +0.00 [+0.00, +0.00] pp
- MNIST | cnn_at/seed0 - cnn/seed0 @ 8: +3.80 [+2.20, +5.60] pp
- MNIST | cnn_at/seed0 - cnn/seed0 @ 16: +23.60 [+20.00, +27.20] pp
- MNIST | cnn_at/seed0 - cnn/seed0 @ 32: +87.40 [+84.40, +90.20] pp
- MNIST | cnn_at/seed0 - cnn/seed0 @ 48: +71.20 [+67.00, +75.20] pp
- MNIST | cnn_at/seed0 - cnn/seed0 @ 64: +17.80 [+14.60, +21.20] pp
- MNIST | cnn_at/seed0 - cnn/seed0 @ 76: +0.40 [+0.00, +1.00] pp
- MNIST | qshield/seed0 - cnn_noise/seed0 @ 8: -0.12 [-2.36, +2.21] pp
- MNIST | qshield/seed0 - cnn_noise/seed0 @ 16: +2.99 [-1.10, +7.06] pp
- MNIST | qshield/seed0 - cnn_noise/seed0 @ 32: +1.87 [-0.27, +4.03] pp
- MNIST | qshield/seed0 - cnn_noise/seed0 @ 48: +0.00 [+0.00, +0.00] pp
- MNIST | qshield/seed0 - cnn_noise/seed0 @ 64: +0.00 [+0.00, +0.00] pp
- MNIST | qshield/seed0 - cnn_noise/seed0 @ 76: +0.00 [+0.00, +0.00] pp
- MNIST | cnn_at/seed0 - qshield/seed0 @ 8: +4.27 [+2.42, +6.26] pp
- MNIST | cnn_at/seed0 - qshield/seed0 @ 16: +22.63 [+19.06, +26.28] pp
- MNIST | cnn_at/seed0 - qshield/seed0 @ 32: +87.65 [+84.74, +90.44] pp
- MNIST | cnn_at/seed0 - qshield/seed0 @ 48: +71.20 [+67.00, +75.20] pp
- MNIST | cnn_at/seed0 - qshield/seed0 @ 64: +17.80 [+14.60, +21.20] pp
- MNIST | cnn_at/seed0 - qshield/seed0 @ 76: +0.40 [+0.00, +1.00] pp

### E7_training_dynamics
- CIFAR10 | qshield: backbone class-0 accuracy by epoch 1.4 12.8 18.0 15.0 21.0 17.2 17.8 20.6 21.4 18.4; share alpha<0.5 on class 0 0.43 0.43 0.43 0.62 0.62 0.68 0.65 0.64 0.66 0.65
- CIFAR10 | qshield_nonoise: backbone class-0 accuracy by epoch 12.3 33.3 29.0 29.0 29.3 30.7 29.3 39.3 29.0 23.7; share alpha<0.5 on class 0 0.38 0.48 0.39 0.53 0.61 0.55 0.55 0.54 0.58 0.58
- CIFAR10 | qshield_constprior: backbone class-0 accuracy by epoch 23.3 27.7 30.0 23.7 24.7 27.7 29.0 31.7 30.3 31.0; share alpha<0.5 on class 0 0.29 0.47 0.51 0.51 0.52 0.49 0.56 0.54 0.58 0.49
- CIFAR10 | qshield_uniform: backbone class-0 accuracy by epoch 76.7 92.7 88.3 90.7 88.3 88.3 89.7 91.3 89.7 90.7; share alpha<0.5 on class 0 0.02 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
- CIFAR10 | qshield_globalalpha: backbone class-0 accuracy by epoch 0.0 0.0 0.0 0.0 30.7 71.0 71.7 76.7 84.0 86.7; share alpha<0.5 on class 0 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
- CIFAR10 | qshield_at: backbone class-0 accuracy by epoch 44.0 80.0 73.0 85.0 44.0 83.0 84.0 74.0 89.0 88.0; share alpha<0.5 on class 0 0.12 0.29 0.08 0.13 0.01 0.07 0.07 0.00 0.00 0.00
- CIFAR10 | qshield_none: backbone class-0 accuracy by epoch 4.0 23.3 9.0 11.7 0.3 0.0 7.0 16.0 7.3 23.0; share alpha<0.5 on class 0 0.65 0.75 0.56 0.80 0.77 0.89 0.88 0.90 0.85 0.89
- CIFAR10 | qshield_star: backbone class-0 accuracy by epoch 0.0 9.0 7.0 7.0 3.3 19.0 0.7 2.0 12.7 0.7; share alpha<0.5 on class 0 0.66 0.72 0.73 0.69 0.79 0.84 0.81 0.86 0.87 0.84
- CIFAR10 | qshield_full: backbone class-0 accuracy by epoch 24.7 34.0 50.3 57.3 47.3 51.7 53.3 56.0 57.0 49.3; share alpha<0.5 on class 0 0.43 0.30 0.29 0.28 0.30 0.23 0.28 0.28 0.30 0.29
- CIFAR10 | qshield_noiseless: backbone class-0 accuracy by epoch 11.7 10.3 0.0 0.0 0.3 3.0 8.3 5.3 7.0 24.0; share alpha<0.5 on class 0 0.42 0.63 0.68 0.64 0.74 0.81 0.81 0.82 0.84 0.79
- CIFAR10 | qshield_strongnoise: backbone class-0 accuracy by epoch 22.7 37.3 43.7 16.3 37.7 42.0 26.3 41.3 31.3 39.3; share alpha<0.5 on class 0 0.57 0.52 0.51 0.51 0.58 0.52 0.58 0.72 0.46 0.58
- OrganAMNIST | qshield: backbone class-0 accuracy by epoch 7.0 7.0 15.6 8.4 2.6 0.9 3.5 5.5 10.1 17.8; share alpha<0.5 on class 0 0.62 0.74 0.78 0.75 0.79 0.81 0.84 0.84 0.86 0.91
- OrganAMNIST | qshield_nonoise: backbone class-0 accuracy by epoch 0.0 1.1 8.8 8.8 13.9 15.4 0.0 3.7 0.0 0.0; share alpha<0.5 on class 0 0.64 0.80 0.84 0.88 0.82 0.82 0.77 0.81 0.87 0.86
- OrganAMNIST | qshield_constprior: backbone class-0 accuracy by epoch 21.2 27.8 5.9 24.5 15.8 30.0 12.8 17.9 30.4 35.9; share alpha<0.5 on class 0 0.67 0.81 0.74 0.81 0.79 0.81 0.79 0.87 0.71 0.58
- OrganAMNIST | qshield_uniform: backbone class-0 accuracy by epoch 57.5 73.3 70.7 74.7 74.4 77.7 78.4 83.2 89.7 90.1; share alpha<0.5 on class 0 0.22 0.12 0.15 0.03 0.04 0.03 0.03 0.00 0.00 0.00
- OrganAMNIST | qshield_globalalpha: backbone class-0 accuracy by epoch 15.4 19.4 26.4 19.4 45.1 42.1 51.6 61.5 69.6 64.1; share alpha<0.5 on class 0 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
- OrganAMNIST | qshield_at: backbone class-0 accuracy by epoch 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; share alpha<0.5 on class 0 0.87 0.66 0.48 0.79 0.74 0.78 0.70 0.69 0.88 0.90
- OrganAMNIST | qshield_none: backbone class-0 accuracy by epoch 15.0 0.0 0.0 6.2 17.6 1.8 19.8 8.1 5.9 2.2; share alpha<0.5 on class 0 0.66 0.84 0.68 0.82 0.85 0.87 0.86 0.85 0.79 0.83
- OrganAMNIST | qshield_star: backbone class-0 accuracy by epoch 30.4 0.7 26.7 47.3 30.4 13.9 43.6 23.4 27.8 18.7; share alpha<0.5 on class 0 0.65 0.79 0.76 0.85 0.63 0.74 0.68 0.67 0.63 0.82
- OrganAMNIST | qshield_full: backbone class-0 accuracy by epoch 0.4 14.7 0.0 12.5 13.6 2.9 0.0 5.9 3.7 0.4; share alpha<0.5 on class 0 0.57 0.69 0.66 0.81 0.73 0.72 0.79 0.87 0.85 0.85
- OrganAMNIST | qshield_noiseless: backbone class-0 accuracy by epoch 0.4 5.9 19.0 0.0 2.6 6.2 0.0 8.8 0.0 2.2; share alpha<0.5 on class 0 0.64 0.67 0.80 0.64 0.84 0.86 0.87 0.83 0.72 0.82
- OrganAMNIST | qshield_strongnoise: backbone class-0 accuracy by epoch 11.7 11.7 10.3 20.9 0.7 37.7 44.7 33.7 42.9 42.9; share alpha<0.5 on class 0 0.68 0.73 0.85 0.81 0.82 0.82 0.80 0.75 0.61 0.52
- MNIST | qshield: backbone class-0 accuracy by epoch 22.0 0.2 16.0 16.0 0.0 11.6 21.2 0.0 31.8 12.6; share alpha<0.5 on class 0 0.92 0.97 0.99 0.99 0.93 0.99 0.99 0.99 0.99 0.98
- MNIST | qshield_nonoise: backbone class-0 accuracy by epoch 8.7 22.0 0.0 16.3 2.3 31.0 40.7 28.0 33.0 13.3; share alpha<0.5 on class 0 0.65 0.90 0.99 0.96 0.88 0.99 0.98 0.98 0.81 0.92
- MNIST | qshield_constprior: backbone class-0 accuracy by epoch 0.0 12.3 13.0 8.3 4.0 28.3 25.7 1.7 0.0 16.3; share alpha<0.5 on class 0 0.92 0.98 0.98 0.99 0.99 0.97 0.99 0.99 0.99 0.99
- MNIST | qshield_uniform: backbone class-0 accuracy by epoch 94.0 98.0 99.0 98.7 98.7 99.3 99.0 99.3 99.3 98.3; share alpha<0.5 on class 0 0.03 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
- MNIST | qshield_globalalpha: backbone class-0 accuracy by epoch 93.0 96.3 98.3 96.0 98.3 90.3 98.7 99.0 99.0 98.7; share alpha<0.5 on class 0 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
- MNIST | qshield_at: backbone class-0 accuracy by epoch 3.0 72.0 32.0 91.0 84.0 71.0 86.0 99.0 99.0 99.0; share alpha<0.5 on class 0 0.82 0.97 0.82 0.56 0.18 0.40 0.13 0.00 0.00 0.00
- MNIST | qshield_none: backbone class-0 accuracy by epoch 0.0 30.0 26.0 43.7 35.3 33.3 33.0 33.0 33.0 79.7; share alpha<0.5 on class 0 0.99 0.98 0.98 0.96 0.86 0.69 0.67 0.66 0.66 0.66
- MNIST | qshield_star: backbone class-0 accuracy by epoch 0.0 0.0 0.0 26.3 59.0 1.3 0.0 8.7 26.0 27.0; share alpha<0.5 on class 0 0.98 0.90 0.99 0.99 0.99 0.98 0.98 0.99 0.99 0.99
- MNIST | qshield_full: backbone class-0 accuracy by epoch 37.0 26.3 63.0 30.7 0.0 22.0 0.0 27.0 0.3 32.7; share alpha<0.5 on class 0 0.98 0.97 0.99 0.99 0.98 0.99 0.95 0.99 0.98 0.99
- MNIST | qshield_noiseless: backbone class-0 accuracy by epoch 0.0 4.3 15.7 33.3 33.3 63.7 92.3 33.3 45.7 58.7; share alpha<0.5 on class 0 0.97 0.99 0.99 0.66 0.65 0.66 0.66 0.66 0.66 0.66
- MNIST | qshield_strongnoise: backbone class-0 accuracy by epoch 36.7 37.0 6.0 27.3 3.7 76.7 37.0 64.3 55.7 66.7; share alpha<0.5 on class 0 0.98 0.98 0.98 0.99 0.98 0.99 0.78 0.70 0.65 0.66


Figure data for pgfplots: `analysis/dat/*.dat`.
