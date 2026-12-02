#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from ptload import load
class Gen:
    def __init__(self, seed):
        self.rs = np.random.RandomState(seed & 0xffffffff)
    def u32(self):
        return int(self.rs.randint(0, 2**32, dtype=np.uint64))
def randperm(n, g):
    r = list(range(n))
    for i in range(n - 1):
        z = g.u32() % (n - i)
        r[i], r[z + i] = r[z + i], r[i]
    return np.array(r)
def balanced_indices(y, seed):
    g = Gen(seed); classes = np.unique(y)
    m = min(int((y == c).sum()) for c in classes)
    idx = [np.where(y == c)[0][randperm(int((y == c).sum()), g)[:m]] for c in classes]
    return np.sort(np.concatenate(idx))
def stratified_sample(indices, y, n, seed):
    g = Gen(seed + 1); classes = np.unique(y[indices])
    per = [n // len(classes) + (1 if i < n % len(classes) else 0) for i in range(len(classes))]
    out = []
    for c, k in zip(classes, per):
        cls = indices[y[indices] == c]
        out.append(cls[randperm(len(cls), g)[:k]])
    return np.sort(np.concatenate(out))
def attack_labels(ds):
    """Attack-set test indices, labels, and balanced-test size. Uses attack_set_labels.json (shipped next to
    this file) when present; otherwise recomputes them from the cached test tensors of the pipeline."""
    import json
    j = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attack_set_labels.json")
    if os.path.exists(j):
        d = json.load(open(j))[ds]
        return np.array(d["test_indices"]), np.array(d["labels"]), d["n_balanced_test"]
    y = load(os.path.join(ROOT, "retraining_experiments", "results", "_cache", "data", f"{ds}_test.pt"))["y"]
    b = balanced_indices(y, 0); a = stratified_sample(b, y, 500, 0)
    return a, y[a], len(b)
if __name__ == "__main__":
    print(randperm(10, Gen(0)))
    for ds in ["MNIST", "OrganAMNIST", "CIFAR10"]:
        a, ya, nb = attack_labels(ds); print(ds, nb, a[:10], np.bincount(ya))
