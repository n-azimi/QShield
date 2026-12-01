#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Quantities derived deterministically from the values plotted in the benchmark
result figures (figures/Result-*.pdf). No new experiment is involved.

  robust accuracy  RA = CA * (1 - ASR)   (accuracy under the given attack, on the full test set)
  absolute change  dASR = ASR_CNN - ASR_model                     (percentage points)
  relative change  rASR = (ASR_CNN - ASR_model) / ASR_CNN          (percent)
  95% Wilson half-width of ASR from test-set sampling only (training-seed variance not included)

Test-set sizes follow the class-balanced subsampling in the released notebook
(MNIST 8,920; OrganAMNIST 8,624; CIFAR-10 10,000); the number of attacked
samples is CA * N_test. The script also checks that the per-sample runtimes in
the appendix table equal total runtime / number of attacked samples.

Usage:  python derived_metrics.py
"""

import math

MODELS = ["DNN", "CNN", "None", "Linear", "Star", "Full"]
ATTACKS = ["FGSM", "PGD", "APGD", "VMI-FGSM", "C&W", "DeepFool", "One-Pixel", "Square"]

CA = {  # clean test accuracy (%), Fig. E6 and Fig. 3
    "MNIST":       [97.09, 99.15, 98.21, 98.88, 98.65, 99.06],
    "OrganAMNIST": [63.89, 89.20, 84.31, 87.94, 86.08, 85.85],
    "CIFAR-10":    [48.30, 79.70, 77.61, 75.27, 79.53, 79.59],
}
NTEST = {"MNIST": 8920, "OrganAMNIST": 8624, "CIFAR-10": 10000}

ASR = {  # attack success rate (%), Figs. Result-*-ASR
    "MNIST": [
        [78.06, 47.29, 40.64, 33.33, 31.36, 23.76],
        [62.36, 53.39, 45.66, 35.83, 33.18, 28.73],
        [91.92, 89.82, 81.96, 74.15, 75.45, 75.57],
        [47.34, 38.91, 29.68, 22.00, 22.50, 16.29],
        [91.22, 89.82, 18.49, 19.05, 9.77, 11.09],
        [69.05, 83.26, 72.15, 71.20, 75.00, 76.02],
        [1.15, 2.94, 0.68, 0.68, 0.45, 0.68],
        [76.67, 51.81, 9.82, 5.90, 7.50, 5.66],
    ],
    "OrganAMNIST": [
        [52.73, 53.37, 51.65, 37.84, 42.05, 43.01],
        [54.91, 64.77, 62.09, 51.35, 53.91, 59.10],
        [55.64, 65.80, 63.74, 51.62, 56.06, 57.52],
        [53.82, 63.99, 62.64, 48.38, 53.10, 57.52],
        [90.18, 94.04, 35.44, 19.19, 19.68, 22.16],
        [89.45, 95.08, 90.11, 92.43, 90.84, 88.13],
        [5.09, 4.92, 5.49, 4.05, 4.85, 5.54],
        [39.27, 36.79, 7.42, 3.78, 5.93, 5.80],
    ],
    "CIFAR-10": [
        [26.48, 60.45, 56.48, 48.97, 54.75, 51.13],
        [26.88, 72.14, 69.43, 63.92, 68.50, 64.66],
        [26.88, 74.63, 68.39, 63.40, 66.50, 63.91],
        [26.48, 75.37, 72.28, 66.49, 72.25, 65.91],
        [70.75, 98.51, 67.62, 69.07, 72.50, 66.67],
        [98.81, 96.27, 70.21, 67.53, 71.25, 76.69],
        [4.35, 25.62, 21.76, 19.07, 19.75, 16.79],
        [19.37, 30.10, 1.81, 1.29, 2.75, 2.51],
    ],
}

RUNTIME_TOTAL = {  # seconds, Figs. Result-*-Attacks-Runtime (Square attack, most precise)
    "MNIST":       [85.14, 345.73, 65571.85, 77340.18, 75271.27, 85337.92],
    "OrganAMNIST": [73.59, 346.18, 54237.82, 66483.11, 65924.09, 73938.02],
    "CIFAR-10":    [52.48, 413.44, 63265.49, 70273.39, 71364.94, 78155.01],
}
RUNTIME_PER_SAMPLE = {  # seconds, appendix table (Square attack)
    "MNIST":       [0.00983, 0.03910, 7.48537, 8.76872, 8.55355, 9.65361],
    "OrganAMNIST": [0.01338, 0.04484, 7.45025, 8.98420, 8.88464, 9.75435],
    "CIFAR-10":    [0.01037, 0.05142, 8.19501, 9.05584, 8.92061, 9.79386],
}


def wilson_half_width(p, n, z=1.96):
    denom = 1 + z * z / n
    return 100 * z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom


def main():
    for ds in CA:
        print(f"\n=== {ds} (N_test = {NTEST[ds]}) ===")
        print("Robust accuracy RA = CA * (1 - ASR)  [%]")
        print(f"{'attack':10s}" + "".join(f"{m:>8s}" for m in MODELS))
        for a, row in zip(ATTACKS, ASR[ds]):
            ra = [CA[ds][j] * (1 - row[j] / 100) for j in range(6)]
            best = max(range(6), key=lambda j: ra[j])
            print(f"{a:10s}" + "".join(f"{v:8.2f}" + ("*" if j == best else " ")
                                         for j, v in enumerate(ra)))
        print("Best hybrid vs CNN: absolute (pp) / relative (%) ASR reduction")
        for a, row in zip(ATTACKS, ASR[ds]):
            j = min(range(2, 6), key=lambda k: row[k])
            d = row[1] - row[j]
            print(f"  {a:10s} best={MODELS[j]:6s} ASR {row[1]:6.2f} -> {row[j]:6.2f}: "
                  f"{d:6.2f} pp, {100 * d / row[1]:6.2f} %")
        hw = max(wilson_half_width(row[j] / 100, round(CA[ds][j] / 100 * NTEST[ds]))
                 for row in ASR[ds] for j in range(6))
        print(f"Max 95% Wilson half-width of any ASR (test sampling only): {hw:.2f} pp")
        print("Runtime check (Square): total / (CA * N_test) vs appendix per-sample value")
        for j, m in enumerate(MODELS):
            n_att = CA[ds][j] / 100 * NTEST[ds]
            print(f"  {m:6s} implied {RUNTIME_TOTAL[ds][j] / n_att:.5f}  table {RUNTIME_PER_SAMPLE[ds][j]:.5f}")


if __name__ == "__main__":
    main()
