#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Loading the released checkpoints (pickled notebook objects) and wrapping them as models of this package."""

import importlib
import os
import pickle
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models


class _CNN(nn.Module):
    """Forward of the notebook's CNN classes (identical for the grayscale and CIFAR-10 variants)."""

    def forward(self, x):
        return self.logsoftmax(self.resnet18(x))


class _DNN(nn.Module):
    def forward(self, x):
        x = x.view(x.size(0), -1)
        i = 1
        while hasattr(self, f"bn{i}"):
            x = F.relu(getattr(self, f"bn{i}")(getattr(self, f"fc{i}")(x)))
            x = getattr(self, f"drop{i}")(x)
            i += 1
        return F.log_softmax(getattr(self, f"fc{i}")(x), dim=1)


def import_qnn_toolkit(repo_path):
    if not os.path.exists(os.path.join(repo_path, "qnn_toolkit.py")):
        raise SystemExit(f"qnn_toolkit.py not found in {repo_path} (paths.qshield_repo). Run ../adaptive_evaluation once "
                         f"or clone https://github.com/n-azimi/QShield at commit 9c4c85b there.")
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    return importlib.import_module("qnn_toolkit")


def _pickle_module(qnn_toolkit):
    remap = {"CNN": _CNN, "CNN_Grayscale": _CNN, "CNN_CIFAR10": _CNN,
             "DNN": _DNN, "DNN_Grayscale": _DNN, "DNN_CIFAR10": _DNN}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if name in remap:
                return remap[name]
            if name in ("QNN", "FeatureExtractor", "DynamicWeightingModule"):
                return getattr(qnn_toolkit, name)
            return super().find_class(module, name)

    mod = types.ModuleType("qshield_pickle")
    mod.Unpickler, mod.load, mod.loads, mod.dump, mod.dumps = Unpickler, pickle.load, pickle.loads, pickle.dump, pickle.dumps
    return mod


def checkpoint_name(tag, model, entanglement_type=None):
    if model in ("cnn", "dnn"):
        return f"clean_model-{tag}-{model}_model.pt"
    return f"clean_model-{tag}-qnn_model-{entanglement_type}.pt"


def load_raw(path, device, qnn_toolkit):
    if not os.path.exists(path):
        raise SystemExit(f"Released checkpoint not found: {path} (paths.released_models_dir). Download it from "
                         f"https://huggingface.co/QShield-hf/Model/tree/main/clean_models or run ../adaptive_evaluation once.")
    m = torch.load(path, map_location=device, weights_only=False, pickle_module=_pickle_module(qnn_toolkit))
    m.to(device).eval()
    if hasattr(m, "device"):
        m.device = device
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_released(cfg, ds, which, device, qtk):
    """
    which: "CNN", "DNN", or a topology label ("None", "Linear", "Star", "Full").
    Returns (model, raw_object); the model is a models.CNNModel or models.HybridQShield sharing the raw weights.
    """
    tag = cfg["datasets"][ds]["tag"]
    d = cfg["paths"]["released_models_dir"]
    if which in ("CNN", "DNN"):
        raw = load_raw(os.path.join(d, checkpoint_name(tag, which.lower())), device, qtk)
        return models.CNNModel(raw, 0.0).to(device).eval(), raw
    raw = load_raw(os.path.join(d, checkpoint_name(tag, "qnn", cfg["topologies"][which])), device, qtk)
    m = models.from_released_qnn(raw, cfg["qshield"]["projection_scale"], cfg["qshield"]["input_noise_sigma"])
    return m.to(device).eval(), raw
