#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Loading the original checkpoints and an exact, fast re-implementation of the QShield forward pass.

The released `qnn_toolkit.hybrid_forward` simulates the circuit sample by sample with PennyLane on
detached NumPy copies of the angles. By Corollary 1 of the manuscript, the measured distribution of that
circuit equals T^{(x)n} Pi_C pi, which is computed here in closed form (float64, vectorized). Every other
step (feature hook, per-sample standardization, the per-call random projection drawn with the same
`torch.randn` call, the angle map, truncation, dynamic weighting, and amplitude fusion) is reproduced
from `qnn_toolkit.py` line by line. `check_equivalence` compares this implementation with the original
model under identical random draws before any attack is run.

Modes of `FastQShield`:
  stochastic : as deployed (fresh random projection at every forward pass, quantum branch not differentiated)
  fixed      : one projection drawn once with a fixed seed and reused (deterministic model)
  mean_prior : the quantum output replaced by its mean over projections (deterministic model)
  backbone   : the QShield model's own backbone prediction, without the quantum branch and fusion
Setting differentiable=True lets gradients flow through the closed-form branch (used only for the
gradient check of Proposition 3). input_noise=None follows the checkpoint's `input_noise_injection` flag;
input_noise=False removes the Gaussian input noise (sigma = 0.01) in every mode.
"""

import importlib
import itertools
import math
import pickle
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


# ---------------------------------------------------------------------------
# Classes needed to unpickle the checkpoints (saved from the notebook as __main__.CNN / __main__.DNN)
# ---------------------------------------------------------------------------
class CNN(nn.Module):
    """Forward of the notebook's CNN classes (identical for the grayscale and CIFAR-10 variants)."""

    def forward(self, x):
        return self.logsoftmax(self.resnet18(x))


class DNN(nn.Module):
    """Forward of the notebook's DNN classes (fc_i -> bn_i -> ReLU -> dropout_i, then the last fc)."""

    def forward(self, x):
        x = x.view(x.size(0), -1)
        i = 1
        while hasattr(self, f"bn{i}"):
            x = F.relu(getattr(self, f"bn{i}")(getattr(self, f"fc{i}")(x)))
            x = getattr(self, f"drop{i}")(x)
            i += 1
        return F.log_softmax(getattr(self, f"fc{i}")(x), dim=1)


def _pickle_module(qnn_toolkit):
    remap = {"CNN": CNN, "CNN_Grayscale": CNN, "CNN_CIFAR10": CNN,
             "DNN": DNN, "DNN_Grayscale": DNN, "DNN_CIFAR10": DNN}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if name in remap:
                return remap[name]
            if name in ("QNN", "FeatureExtractor", "DynamicWeightingModule"):
                return getattr(qnn_toolkit, name)
            return super().find_class(module, name)

    mod = types.ModuleType("qshield_pickle")
    mod.Unpickler = Unpickler
    mod.load = pickle.load
    mod.loads = pickle.loads
    mod.dump = pickle.dump
    mod.dumps = pickle.dumps
    return mod


def import_qnn_toolkit(repo_path):
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    return importlib.import_module("qnn_toolkit")


def load_checkpoint(path, device, qnn_toolkit):
    model = torch.load(path, map_location=device, weights_only=False, pickle_module=_pickle_module(qnn_toolkit))
    model.to(device)
    model.eval()
    if hasattr(model, "device"):
        model.device = device
    if getattr(model, "dynamic_weight_module", None) is not None:
        model.dynamic_weight_module.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def hooked_layers(qnn):
    return [name for name, m in qnn.cnn_model.model.named_modules() if len(m._forward_hooks) > 0]


# ---------------------------------------------------------------------------
# Closed-form circuit (Corollary 1 of the manuscript)
# ---------------------------------------------------------------------------
def cnot_sequence(entanglement_type, n):
    if entanglement_type == "no_entanglement_ansatz":
        return []
    if entanglement_type == "linear_entanglement_ansatz":
        return [(i, i + 1) for i in range(n - 1)]
    if entanglement_type == "full_entanglement_ansatz":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if entanglement_type == "star_entanglement_ansatz":
        return [(0, i) for i in range(1, n)]
    raise ValueError(entanglement_type)


def population_map(noise_model, eta):
    """2x2 column-stochastic map of one qubit's populations for the PennyLane channels used by qnn_toolkit."""
    def dep(p):
        f = 2 * p / 3
        return torch.tensor([[1 - f, f], [f, 1 - f]], dtype=torch.float64)

    def amp(g):
        return torch.tensor([[1.0, g], [0.0, 1 - g]], dtype=torch.float64)

    eye = torch.eye(2, dtype=torch.float64)
    if noise_model is None:
        return eye
    if noise_model == "depolarizing":
        return dep(eta)
    if noise_model == "amplitude_damping":
        return amp(eta)
    if noise_model == "phase_damping":
        return eye
    if noise_model == "mixed":  # Depolarizing(0.4 eta) -> AmplitudeDamping(0.3 eta) -> PhaseDamping(0.3 eta)
        return amp(0.3 * eta) @ dep(0.4 * eta)
    raise ValueError(noise_model)


class ClosedFormCircuit:
    def __init__(self, n, entanglement_type, depth, noise_model, eta, device):
        self.n, self.depth = n, depth
        bits = list(itertools.product([0, 1], repeat=n))           # wire 0 is the most significant bit
        self.bits = torch.tensor(bits, dtype=torch.float64, device=device)
        seq = cnot_sequence(entanglement_type, n)
        inv = [0] * (2 ** n)
        for idx, b in enumerate(bits):
            b = list(b)
            for c, t in seq:
                b[t] ^= b[c]
            inv[sum(v << (n - 1 - w) for w, v in enumerate(b))] = idx   # inv[C(s)] = s
        self.inv_perm = torch.tensor(inv, device=device)
        T1 = population_map(noise_model, float(eta))
        T = T1
        for _ in range(n - 1):
            T = torch.kron(T, T1)
        self.T_t = T.t().contiguous().to(device)

    def probs(self, rx, ry):
        """Born probabilities (B, 2^n) of the circuit for angle tensors rx, ry of shape (B, n)."""
        c = torch.cos(rx.double()) * torch.cos(ry.double())
        p0 = ((1 + c) / 2)[:, None, :]
        pi = torch.where(self.bits[None] == 0, p0, 1 - p0).prod(-1)
        for _ in range(self.depth):
            pi = pi[:, self.inv_perm] @ self.T_t
        return pi


def enhanced_angles(features, n, G=None):
    """`qnn_toolkit.angle_encoding_enhanced` for D < 3n; G=None draws it exactly as the original does."""
    B, D = features.shape
    z = (features - features.mean(dim=1, keepdim=True)) / (features.std(dim=1, keepdim=True) + EPS)
    total = 3 * n
    if D >= total:
        raise NotImplementedError("Only the D < 3n branch (used by all released checkpoints) is implemented.")
    if G is None:
        G = torch.randn(D, total, device=features.device)
    q, _ = torch.linalg.qr(G)
    W = q * 0.1
    if W.size(1) < total:
        W = torch.cat([W, torch.zeros(D, total - W.size(1), device=features.device)], dim=1)
    u = (z @ W).view(B, n, 3)
    return math.pi * torch.tanh(u[:, :, 0]), math.pi * torch.tanh(u[:, :, 1]), math.pi * torch.tanh(u[:, :, 2])


class FastQShield(nn.Module):
    def __init__(self, qnn, mode="stochastic", differentiable=False, fixed_seed=0, prior=None, input_noise=None):
        super().__init__()
        self.qnn = qnn
        self.mode = mode
        self.differentiable = differentiable
        self.input_noise = qnn.input_noise_injection if input_noise is None else bool(input_noise)
        dwm = qnn.dynamic_weight_module
        if dwm is not None and not hasattr(dwm.network[-1], "_qs_hooked"):
            # the pre-sigmoid logit of alpha, used by the alpha-targeted attack (the sigmoid saturates)
            dwm.network[-1].register_forward_hook(lambda m, i, o: setattr(m, "_qs_logit", i[0]))
            dwm.network[-1]._qs_hooked = True
        if qnn.encoding_method != "enhanced_angle":
            raise NotImplementedError(f"encoding_method={qnn.encoding_method}")
        dev = next(qnn.parameters()).device
        self.n = qnn.num_qubits
        self.circuit = ClosedFormCircuit(self.n, qnn.entanglement_type, qnn.circuit_depth,
                                         qnn.noise_model, qnn.raw_noise.item(), dev)
        self.fixed_G = None
        if mode == "fixed":
            g = torch.Generator(device=dev).manual_seed(fixed_seed)
            self.fixed_G = torch.randn(qnn.output_dim, 3 * self.n, generator=g, device=dev)
        self.register_buffer("prior", None if prior is None else prior.to(dev))
        self.last_alpha = None
        self.last_alpha_logit = None
        self.last_classical = None
        self.last_qprob = None
        self.train(False)

    def train(self, mode=True):
        # Always inference mode: torchattacks calls model.train() after an attack if it found the model in
        # training mode, which would switch the shared checkpoint's BatchNorm layers to batch statistics.
        return super().train(False)

    def quantum_probs(self, features):
        K = self.qnn.output_dim
        if self.mode == "mean_prior":
            return self.prior.unsqueeze(0).expand(features.size(0), K)
        src = features if self.differentiable else features.detach()
        rx, ry, _ = enhanced_angles(src, self.n, self.fixed_G)
        b = self.circuit.probs(rx, ry)
        b = b[:, :K] if b.size(1) >= K else F.pad(b, (0, K - b.size(1)))
        q = b.float()
        return q if self.differentiable else q.detach()

    def forward(self, x):
        qnn = self.qnn
        if self.input_noise:
            x = x + torch.randn_like(x) * 0.01
        classical_output = qnn.cnn_model(x)                 # log-probabilities; the hook stores the logits
        self.last_classical = classical_output
        if self.mode == "backbone":
            return classical_output
        features = qnn.cnn_model.get_features()
        if features.dim() > 2:
            features = features.flatten(1)
        qprob = self.quantum_probs(features)
        self.last_qprob = qprob.detach()
        quantum_logits = torch.log(qprob)
        if qnn.dynamic_weight_module is not None:
            alpha = torch.clamp(qnn.dynamic_weight_module(classical_output, quantum_logits), 0.0, 1.0)
            cp = torch.clamp(F.softmax(classical_output, dim=1), min=EPS)
            qp = torch.clamp(qprob / (qprob.sum(dim=1, keepdim=True) + EPS), min=EPS)
            beta = torch.sqrt(torch.clamp(1 - alpha ** 2, min=EPS, max=1.0))
            amp = alpha * torch.sqrt(cp) + beta * torch.sqrt(qp)
            hp = amp ** 2
            hp = torch.clamp(hp / (hp.sum(dim=1, keepdim=True) + EPS), min=EPS)
            self.last_alpha = alpha.detach().view(-1)
            self.last_alpha_logit = qnn.dynamic_weight_module.network[-1]._qs_logit.view(-1)
        else:  # entropy-based weighting of qnn_toolkit (not used by the released checkpoints)
            c_conf = F.softmax(classical_output, dim=1)
            q_conf = qprob.clamp(min=EPS)
            q_conf = q_conf / (q_conf.sum(dim=1, keepdim=True) + EPS)
            c_ent = -(c_conf * torch.log(c_conf + EPS)).sum(dim=1, keepdim=True)
            q_ent = -(q_conf * torch.log(q_conf + EPS)).sum(dim=1, keepdim=True)
            tot = c_ent + q_ent + EPS
            cf, qf = torch.sqrt(q_ent / tot), torch.sqrt(c_ent / tot)
            norm = torch.sqrt(cf ** 2 + qf ** 2 + EPS)
            amp = (cf / norm) * torch.sqrt(c_conf) + (qf / norm) * torch.sqrt(q_conf)
            hp = amp ** 2
            hp = hp / (hp.sum(dim=1, keepdim=True) + EPS)
            self.last_alpha = None
        return torch.log(hp)


@torch.no_grad()
def check_equivalence(qnn, x, seeds=(11, 12, 13)):
    """Max |log p| difference between the original PennyLane model and FastQShield under identical draws."""
    fast = FastQShield(qnn, mode="stochastic")
    worst_log, worst_p, agree = 0.0, 0.0, 0
    for s in seeds:
        torch.manual_seed(s)
        ref = qnn(x)
        torch.manual_seed(s)
        out = fast(x)
        worst_log = max(worst_log, (ref - out).abs().max().item())
        worst_p = max(worst_p, (ref.exp() - out.exp()).abs().max().item())
        agree += int((ref.argmax(1) == out.argmax(1)).all())
    return {"max_abs_diff_logprob": worst_log, "max_abs_diff_prob": worst_p,
            "argmax_identical_runs": agree, "runs": len(seeds), "n_samples": int(x.size(0))}


@torch.no_grad()
def estimate_prior(qnn, X, draws, batch_size):
    """Mean of the truncated quantum output over projections and inputs (used by mode='mean_prior')."""
    fast = FastQShield(qnn, mode="stochastic")
    acc, count = None, 0
    for _ in range(draws):
        for i in range(0, X.size(0), batch_size):
            xb = X[i:i + batch_size]
            qnn.cnn_model(xb)
            f = qnn.cnn_model.get_features().flatten(1)
            q = fast.quantum_probs(f).double()
            acc = q.sum(0) if acc is None else acc + q.sum(0)
            count += q.size(0)
    return (acc / count).float()
