#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Experiment configuration: datasets, model files, presets, and the values reported in the paper."""

DATASETS = {
    # name: L_inf budget used in the paper, number of classes, file tag used by the released checkpoints
    "MNIST": {"eps": 32 / 255, "n_classes": 10, "tag": "MNIST"},
    "OrganAMNIST": {"eps": 8 / 255, "n_classes": 11, "tag": "OrganAMNIST"},
    "CIFAR10": {"eps": 2 / 255, "n_classes": 10, "tag": "CIFAR10"},
}

# Paper label -> checkpoint suffix
TOPOLOGIES = {
    "None": "no_entanglement_ansatz",
    "Linear": "linear_entanglement_ansatz",
    "Star": "star_entanglement_ansatz",
    "Full": "full_entanglement_ansatz",
}

# Stored in every results file. Version 1 evaluated the QShield variants with BatchNorm in training mode
# after their first torchattacks attack; its attack results must not be resumed or reused.
CODE_VERSION = 2

HF_MODEL_REPO = "QShield-hf/Model"
QSHIELD_GIT_URL = "https://github.com/n-azimi/QShield"
QSHIELD_COMMIT = "9c4c85b"


def checkpoint_name(dataset, model, topology=None):
    tag = DATASETS[dataset]["tag"]
    if model in ("cnn", "dnn"):
        return f"clean_model-{tag}-{model}_model.pt"
    return f"clean_model-{tag}-qnn_model-{TOPOLOGIES[topology]}.pt"


# Values reported in the manuscript (clean accuracy and the 10-step PGD/APGD ASR, in %),
# used only to check that the downloaded checkpoints reproduce the reported behaviour.
PAPER = {
    "MNIST": {
        "CA": {"DNN": 97.09, "CNN": 99.15, "None": 98.21, "Linear": 98.88, "Star": 98.65, "Full": 99.06},
        "PGD": {"DNN": 62.36, "CNN": 53.39, "None": 45.66, "Linear": 35.83, "Star": 33.18, "Full": 28.73},
        "APGD": {"DNN": 91.92, "CNN": 89.82, "None": 81.96, "Linear": 74.15, "Star": 75.45, "Full": 75.57},
    },
    "OrganAMNIST": {
        "CA": {"DNN": 63.89, "CNN": 89.20, "None": 84.31, "Linear": 87.94, "Star": 86.08, "Full": 85.85},
        "PGD": {"DNN": 54.91, "CNN": 64.77, "None": 62.09, "Linear": 51.35, "Star": 53.91, "Full": 59.10},
        "APGD": {"DNN": 55.64, "CNN": 65.80, "None": 63.74, "Linear": 51.62, "Star": 56.06, "Full": 57.52},
    },
    "CIFAR10": {
        "CA": {"DNN": 48.30, "CNN": 79.70, "None": 77.61, "Linear": 75.27, "Star": 79.53, "Full": 79.59},
        "PGD": {"DNN": 26.88, "CNN": 72.14, "None": 69.43, "Linear": 63.92, "Star": 68.50, "Full": 64.66},
        "APGD": {"DNN": 26.88, "CNN": 74.63, "None": 68.39, "Linear": 63.40, "Star": 66.50, "Full": 63.91},
    },
}

# n_attack:    stratified test samples attacked per dataset (same samples for every model)
# eval_passes: independent forward passes used to evaluate each (clean or adversarial) input
# pgd_steps:   steps of the strong PGD; step size = 2.5 * eps / steps
# eot_list:    numbers of gradient samples averaged per step for the stochastic models
# apgd_*:      APGD-CE configuration (eot only applies to the stochastic models)
PRESETS = {
    "quick": dict(n_attack=200, eval_passes=10, pgd_steps=50, eot_list=[10], restarts=1,
                  apgd_steps=50, apgd_eot=10, grad_check_n=16, grad_check_m=100,
                  branch_passes=50, prior_draws=100, equivalence_n=16, autoattack=False, square=False,
                  square_queries=1000),
    "default": dict(n_attack=500, eval_passes=20, pgd_steps=100, eot_list=[10, 30], restarts=1,
                    apgd_steps=100, apgd_eot=10, grad_check_n=32, grad_check_m=200,
                    branch_passes=100, prior_draws=200, equivalence_n=16, autoattack=False, square=False,
                    square_queries=5000),
    "full": dict(n_attack=1000, eval_passes=20, pgd_steps=100, eot_list=[10, 30, 100], restarts=3,
                 apgd_steps=100, apgd_eot=20, grad_check_n=64, grad_check_m=500,
                 branch_passes=200, prior_draws=500, equivalence_n=32, autoattack=True, square=True,
                 square_queries=5000),
}

# Follow-up evaluation (plan "followup", see run_experiments.plan_followup): the same attack set as
# "default" (same seed and n_attack), per-sample worst case over all attacks, attacks aimed at the class-0
# prior and at alpha, APGD-DLR, targeted APGD, Square, and variants without input-noise injection.
# The diagnostics of the default run (equivalence, branch statistics, gradient check) are not repeated.
FOLLOWUP = dict(plan="followup", diagnostics=False, autoattack=False, square=False, restarts=1,
                grad_check_n=0, grad_check_m=0, branch_passes=0, prior_draws=0, equivalence_n=0)
PRESETS["followup"] = dict(FOLLOWUP, n_attack=500, eval_passes=20, pgd_steps=100, eot_list=[10],
                           apgd_steps=100, apgd_eot=10, square_queries=5000)
