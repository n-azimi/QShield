#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Test sets, class-balanced subsets, and stratified attack samples (all seeded)."""

import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def _to_tensors(dataset, batch_size=1000):
    xs, ys = [], []
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        xs.append(x)
        ys.append(torch.as_tensor(y).view(-1).long())
    return torch.cat(xs), torch.cat(ys)


def load_test_set(name, root):
    """Return (X, y) with X in [0, 1], exactly the preprocessing of the released notebook (ToTensor only)."""
    tf = transforms.ToTensor()
    if name == "MNIST":
        ds = datasets.MNIST(os.path.join(root, "MNIST"), train=False, download=True, transform=tf)
    elif name == "CIFAR10":
        ds = datasets.CIFAR10(os.path.join(root, "CIFAR10"), train=False, download=True, transform=tf)
    elif name == "OrganAMNIST":
        from medmnist import OrganAMNIST
        path = os.path.join(root, "OrganAMNIST")
        os.makedirs(path, exist_ok=True)
        ds = OrganAMNIST(split="test", transform=tf, download=True, root=path)
    else:
        raise ValueError(name)
    return _to_tensors(ds)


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
