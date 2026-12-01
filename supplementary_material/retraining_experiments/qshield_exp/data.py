#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Datasets, class-balanced subsets, and the stratified attack set.

`balanced_indices` and `stratified_sample` are identical to ../adaptive_evaluation/data.py, so with
evaluation.test_seed = 0 and n_attack = 500 the attack set is exactly the one of the follow-up evaluation
(checked against the stored indices by tests/test_data.py and at run time by `check_attack_set`). That makes
every new result pairable, image by image, with the results of the adaptive evaluation.
"""

import os

import torch
from torch.utils.data import DataLoader

from . import utils


def _to_tensors(dataset, batch_size=2000):
    xs, ys = [], []
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        xs.append(x)
        ys.append(torch.as_tensor(y).view(-1).long())
    return torch.cat(xs), torch.cat(ys)


def _dataset(name, root, train):
    from torchvision import datasets, transforms
    tf = transforms.ToTensor()   # the only preprocessing of the released notebook: pixels in [0, 1]
    split = "train" if train else "test"
    if name == "MNIST":
        mk = lambda dl: datasets.MNIST(os.path.join(root, "MNIST"), train=train, download=dl, transform=tf)
    elif name == "CIFAR10":
        mk = lambda dl: datasets.CIFAR10(os.path.join(root, "CIFAR10"), train=train, download=dl, transform=tf)
    elif name == "OrganAMNIST":
        from medmnist import OrganAMNIST
        path = utils.ensure_dir(os.path.join(root, "OrganAMNIST"))
        mk = lambda dl: OrganAMNIST(split=split, transform=tf, download=dl, root=path)
    else:
        raise ValueError(name)
    try:
        return mk(False)
    except Exception:
        utils.log(f"{name} ({split}) not found under {root}; downloading")
        return mk(True)


def load_split(name, root, train, cache_dir=None):
    """(X, y) with X in [0, 1] as float32 (N, C, H, W). Cached as a tensor file for fast reloads."""
    cache = os.path.join(cache_dir, f"{name}_{'train' if train else 'test'}.pt") if cache_dir else None
    if cache and os.path.exists(cache):
        d = torch.load(cache, weights_only=True)
        return d["X"], d["y"]
    X, y = _to_tensors(_dataset(name, root, train))
    if cache:
        utils.torch_save({"X": X, "y": y}, cache)
    return X, y


def balanced_indices(y, seed):
    """Undersample every class to the size of the smallest class (the notebook's procedure, but seeded)."""
    g = torch.Generator().manual_seed(seed)
    classes = torch.unique(y)
    m = min(int((y == c).sum()) for c in classes)
    idx = []
    for c in classes:
        cls = torch.where(y == c)[0]
        idx.append(cls[torch.randperm(len(cls), generator=g)[:m]])
    return torch.sort(torch.cat(idx)).values


def stratified_sample(indices, y, n, seed):
    """Draw n indices from `indices` with (as nearly as possible) equal counts per class."""
    g = torch.Generator().manual_seed(seed + 1)
    classes = torch.unique(y[indices])
    per = [n // len(classes) + (1 if i < n % len(classes) else 0) for i in range(len(classes))]
    out = []
    for c, k in zip(classes, per):
        cls = indices[y[indices] == c]
        out.append(cls[torch.randperm(len(cls), generator=g)[:k]])
    return torch.sort(torch.cat(out)).values


def _cache_dir(cfg):
    """Tensor cache of the datasets; the redesign plans reuse the cache of results/ (paths.data_cache_dir)."""
    return cfg["paths"].get("data_cache_dir") or os.path.join(cfg["paths"]["results_dir"], "_cache", "data")


class DatasetBundle:
    """Everything a job needs about one dataset; tensors stay on the CPU and are moved per batch."""

    def __init__(self, cfg, name):
        self.name = name
        self.cfg = cfg
        root = cfg["paths"]["data_dir"]
        cache = utils.ensure_dir(_cache_dir(cfg))
        ev = cfg["evaluation"]
        self.X_test, self.y_test = load_split(name, root, False, cache)
        self.bal_test = balanced_indices(self.y_test, ev["test_seed"])
        self.att = stratified_sample(self.bal_test, self.y_test, ev["n_attack"], ev["test_seed"])
        tr = cfg["training"]
        self.probe = stratified_sample(self.bal_test, self.y_test, min(tr["probe_n"], len(self.bal_test)),
                                       tr["probe_seed"])
        self._train = None

    # test-side views
    @property
    def Xa(self):
        return self.X_test[self.att]

    @property
    def ya(self):
        return self.y_test[self.att]

    @property
    def Xb(self):
        return self.X_test[self.bal_test]

    @property
    def yb(self):
        return self.y_test[self.bal_test]

    def train_split(self):
        if self._train is None:
            cache = utils.ensure_dir(_cache_dir(self.cfg))
            self._train = load_split(self.name, self.cfg["paths"]["data_dir"], True, cache)
        return self._train

    def balanced_train_indices(self, data_seed):
        _, y = self.train_split()
        idx = balanced_indices(y, data_seed)
        cap = self.cfg["training"].get("max_train_samples")
        if cap:   # quick tests only: a stratified subset of the balanced training set
            idx = stratified_sample(idx, y, int(cap), data_seed)
        return idx

    def setup_record(self):
        return {"n_test_total": int(self.y_test.numel()), "n_balanced_test": int(self.bal_test.numel()),
                "n_attack": int(self.att.numel()), "test_seed": self.cfg["evaluation"]["test_seed"],
                "attack_set_indices_head": [int(i) for i in self.att[:10]],
                "attack_set_class_counts": torch.bincount(self.ya).tolist()}


def check_attack_set(bundle, followup_dir):
    """Confirm that the attack set equals the one of the adaptive evaluation (if its results are present)."""
    path = os.path.join(followup_dir, "raw", f"{bundle.name}.json")
    ref = utils.read_json(path)
    if ref is None or bundle.cfg["evaluation"]["n_attack"] != ref["setup"]["n_attack"] \
            or bundle.cfg["evaluation"]["test_seed"] != ref["setup"]["seed"]:
        return None
    same = [int(i) for i in bundle.att[:10]] == ref["setup"]["attack_set_indices_head"]
    if not same:
        raise SystemExit(f"The attack set of {bundle.name} differs from the follow-up run ({path}); "
                         f"pairing with the results of the adaptive evaluation would be invalid.")
    return True
