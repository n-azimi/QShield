#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Models: the notebook's ResNet-18 classifier, the QShield hybrid in closed form, its classical controls, and
inference-time views (variants) of every model.

QShield's forward pass is reproduced from `qnn_toolkit.hybrid_forward` (commit 9c4c85b) step by step:

    input noise (sigma, every call) -> ResNet-18 logits (the forward hook's features) and log-probabilities
    -> per-sample standardization -> random orthogonal projection G (drawn with the same torch.randn call,
       in the same order, so identical seeds give identical draws) -> angles pi*tanh(.)
    -> Born probabilities of the circuit, here by the closed form of Corollary 1 instead of PennyLane
       (exact; tests/test_equivalence.py compares both under identical draws) -> first K outcomes
    -> dynamic weighting MLP (same module, same state_dict keys) -> amplitude-space fusion -> log-probabilities.

By Corollary 2(a) of the manuscript, training with the closed form defines the same training process as
training with the PennyLane simulation, at a fraction of the cost.

Controls (Section 7.4 of the manuscript, "Attribution with Retrained Classical Controls"):
    prior = "constant": the quantum output is replaced by the mean of its law (input- and pass-independent)
    prior = "uniform" : the quantum output is the uniform distribution (no class-specific bias)
    alpha = "global"  : the dynamic weighting MLP is replaced by one learned, input-independent scalar
    input noise off   : sigma = 0 in training and at inference
"""

import copy
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


# ---------------------------------------------------------------------------
# Classical backbone (the notebook's CNN classes)
# ---------------------------------------------------------------------------
class CNN(nn.Module):
    """ResNet-18 with ImageNet weights; for grayscale inputs conv1 has one channel initialized with the
    channel mean of the pretrained filters; the stride-2 stem and max pooling are kept (as in the notebook)."""

    def __init__(self, n_classes, channels, pretrained=True):
        super().__init__()
        from torchvision import models
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet18 = models.resnet18(weights=weights)
        if channels == 1:
            old = self.resnet18.conv1
            self.resnet18.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                self.resnet18.conv1.weight[:] = old.weight.mean(dim=1, keepdim=True)
        self.resnet18.fc = nn.Linear(self.resnet18.fc.in_features, n_classes)
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        return self.logsoftmax(self.resnet18(x))


# ---------------------------------------------------------------------------
# Dynamic weighting module (identical to qnn_toolkit.DynamicWeightingModule; same state_dict keys)
# ---------------------------------------------------------------------------
class DynamicWeightingModule(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=3):
        super().__init__()
        layers = [nn.Linear(input_dim * 2 + 1, hidden_dim), nn.LeakyReLU(0.2)]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.2), nn.BatchNorm1d(hidden_dim)]
        layers += [nn.Linear(hidden_dim, 1), nn.Sigmoid()]
        self.network = nn.Sequential(*layers)

    @staticmethod
    def features(classical_output, quantum_output):
        c_mean = classical_output.mean(dim=1, keepdim=True)
        q_mean = quantum_output.mean(dim=1, keepdim=True)
        c_std = classical_output.std(dim=1, keepdim=True)
        c_max = classical_output.max(dim=1, keepdim=True)[0]
        c_kurt = ((classical_output - c_mean) ** 4).mean(dim=1, keepdim=True) / (c_std ** 4 + 1e-8)
        q_std = quantum_output.std(dim=1, keepdim=True)
        q_max = quantum_output.max(dim=1, keepdim=True)[0]
        q_kurt = ((quantum_output - q_mean) ** 4).mean(dim=1, keepdim=True) / (q_std ** 4 + 1e-8)
        c_norm = classical_output - c_mean
        q_norm = quantum_output - q_mean
        cross = torch.sum(c_norm * q_norm, dim=1, keepdim=True) / (
            torch.norm(c_norm, dim=1, keepdim=True) * torch.norm(q_norm, dim=1, keepdim=True) + 1e-8)
        return torch.cat([c_std, c_max, c_kurt, q_std, q_max, q_kurt, cross], dim=1)

    def forward(self, classical_output, quantum_output):
        return dwm_alpha_and_logit(self, classical_output, quantum_output)[0]


def dwm_alpha_and_logit(dwm, classical_output, quantum_output):
    """Alpha and its pre-sigmoid logit for this module or a released qnn_toolkit.DynamicWeightingModule
    (both have the same `network`: ... -> Linear(H, 1) -> Sigmoid)."""
    h = DynamicWeightingModule.features(classical_output, quantum_output)
    logit = dwm.network[:-1](h)
    return dwm.network[-1](logit), logit


# ---------------------------------------------------------------------------
# Closed-form circuit (Corollary 1)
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
    """2x2 column-stochastic population map of one qubit for the PennyLane channels of qnn_toolkit."""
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
    if noise_model == "mixed":   # Depolarizing(0.4 eta) -> AmplitudeDamping(0.3 eta) -> PhaseDamping(0.3 eta)
        return amp(0.3 * eta) @ dep(0.4 * eta)
    raise ValueError(noise_model)


class ClosedFormCircuit(nn.Module):
    def __init__(self, n, entanglement_type, depth, noise_model, eta):
        super().__init__()
        self.n, self.depth = n, depth
        bits = list(itertools.product([0, 1], repeat=n))          # wire 0 is the most significant bit
        seq = cnot_sequence(entanglement_type, n)
        inv = [0] * (2 ** n)
        for idx, b in enumerate(bits):
            b = list(b)
            for c, t in seq:
                b[t] ^= b[c]
            inv[sum(v << (n - 1 - w) for w, v in enumerate(b))] = idx    # inv[C(s)] = s
        T1 = population_map(noise_model, float(eta))
        T = T1
        for _ in range(n - 1):
            T = torch.kron(T, T1)
        self.register_buffer("bits", torch.tensor(bits, dtype=torch.float64), persistent=False)
        self.register_buffer("inv_perm", torch.tensor(inv), persistent=False)
        self.register_buffer("T_t", T.t().contiguous(), persistent=False)

    def probs(self, rx, ry):
        """Born probabilities (B, 2^n) for angle tensors of shape (B, n); depends only on cos(rx)cos(ry)."""
        c = torch.cos(rx.double()) * torch.cos(ry.double())
        p0 = ((1 + c) / 2)[:, None, :]
        pi = torch.where(self.bits[None] == 0, p0, 1 - p0).prod(-1)
        for _ in range(self.depth):
            pi = pi[:, self.inv_perm] @ self.T_t
        return pi


def enhanced_angles(features, n, G=None, scale=0.1):
    """`qnn_toolkit.angle_encoding_enhanced` for D < 3n. G=None draws G exactly as the original does."""
    B, D = features.shape
    z = (features - features.mean(dim=1, keepdim=True)) / (features.std(dim=1, keepdim=True) + EPS)
    total = 3 * n
    if D >= total:
        raise NotImplementedError("Only the D < 3n branch (used by all released checkpoints) is implemented.")
    if G is None:
        G = torch.randn(D, total, device=features.device)
    q, _ = torch.linalg.qr(G)
    W = q * scale
    if W.size(1) < total:
        W = torch.cat([W, torch.zeros(D, total - W.size(1), device=features.device, dtype=W.dtype)], dim=1)
    u = (z @ W).view(B, n, 3)
    return math.pi * torch.tanh(u[:, :, 0]), math.pi * torch.tanh(u[:, :, 1]), math.pi * torch.tanh(u[:, :, 2])


@torch.no_grad()
def estimate_constant_prior(n_classes, circuit, scale, draws, seed, batch=20000):
    """
    Mean of the (truncated, unnormalized) quantum output over random projections. By Theorem 5 the law of the
    branch output depends on the input only through ||z|| = sqrt(K-1) (up to delta), so a single standardized
    vector suffices.
    """
    n = circuit.n
    g = torch.Generator().manual_seed(seed)
    K = n_classes
    z = torch.linspace(-1.0, 1.0, K, dtype=torch.float64)
    z = (z - z.mean()) / z.std()
    acc, count = torch.zeros(K, dtype=torch.float64), 0
    cpu_circ = copy.deepcopy(circuit).cpu()
    while count < draws:
        m = min(batch, draws - count)
        G = torch.randn(m, K, 3 * n, generator=g, dtype=torch.float64)
        Q, _ = torch.linalg.qr(G)                                 # (m, K, K)
        u = torch.einsum("k,mkj->mj", z, Q) * scale               # first K coordinates; the rest are zero
        u = torch.cat([u, torch.zeros(m, 3 * n - K, dtype=torch.float64)], 1).view(m, n, 3)
        b = cpu_circ.probs(math.pi * torch.tanh(u[:, :, 0]), math.pi * torch.tanh(u[:, :, 1]))
        acc += b[:, :K].sum(0)
        count += m
    return (acc / count).float()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class CNNModel(nn.Module):
    """A ResNet-18 classifier, optionally with Gaussian input noise at every call (the 'cnn_noise' control)."""

    kind = "cnn"

    def __init__(self, backbone, sigma=0.0):
        super().__init__()
        self.backbone = backbone
        self.sigma = float(sigma)

    def run(self, x, noise=True, **_):
        if noise and self.sigma > 0:
            x = x + torch.randn_like(x) * self.sigma
        return self.backbone(x)

    def forward(self, x):
        return self.run(x)


class HybridQShield(nn.Module):
    kind = "hybrid"

    def __init__(self, backbone, n_classes, entanglement_type, circuit_depth=1, noise_model="mixed",
                 noise_strength=0.005, projection_scale=0.1, sigma=0.01, prior="circuit", alpha="dwm",
                 dwm=None, dwm_hidden=128, dwm_layers=3, constant_prior=None):
        super().__init__()
        self.backbone = backbone
        self.K = n_classes
        self.n = max(2, int(math.ceil(math.log2(n_classes))))
        self.entanglement_type = entanglement_type
        self.scale = projection_scale
        self.sigma = float(sigma)
        self.prior_mode = prior
        self.alpha_mode = alpha
        self.circuit = ClosedFormCircuit(self.n, entanglement_type, circuit_depth, noise_model, noise_strength)
        if alpha == "dwm":
            self.dwm = dwm if dwm is not None else DynamicWeightingModule(hidden_dim=dwm_hidden, num_layers=dwm_layers)
        elif alpha == "global":
            self.alpha_logit = nn.Parameter(torch.zeros(1))
        else:
            raise ValueError(alpha)
        if prior == "constant":
            if constant_prior is None:
                raise ValueError("prior='constant' requires constant_prior")
            self.register_buffer("constant_prior", constant_prior.float().clone())
        elif prior == "uniform":
            self.register_buffer("constant_prior", torch.full((n_classes,), 1.0 / n_classes))
        elif prior != "circuit":
            raise ValueError(prior)
        self.last = {}

    # -- quantum branch -------------------------------------------------------
    def quantum_probs(self, logits, G=None, differentiable=False):
        if self.prior_mode != "circuit":
            return self.constant_prior.unsqueeze(0).expand(logits.size(0), self.K)
        src = logits if differentiable else logits.detach()
        rx, ry, _ = enhanced_angles(src, self.n, G, self.scale)
        b = self.circuit.probs(rx, ry)
        b = b[:, :self.K] if b.size(1) >= self.K else F.pad(b, (0, self.K - b.size(1)))
        q = b.float()
        return q if differentiable else q.detach()

    # -- forward --------------------------------------------------------------
    def run(self, x, mode="stochastic", noise=True, differentiable=False, G=None):
        """
        mode: stochastic (projection redrawn every call) | fixed (projection G given) | backbone (ResNet-18 alone)
        noise: apply the Gaussian input noise (if the model has sigma > 0)
        differentiable: let gradients flow through the closed-form branch (used for the fixed-projection
                        surrogate, where the implementation's detached gradient would be biased)
        """
        if noise and self.sigma > 0:
            x = x + torch.randn_like(x) * self.sigma
        logits = self.backbone.resnet18(x)                    # = the features recorded by the forward hook
        classical = F.log_softmax(logits, dim=1)              # = backbone(x)
        self.last = {"classical": classical}
        if mode == "backbone":
            return classical
        qprob = self.quantum_probs(logits, G if mode == "fixed" else None, differentiable)
        quantum_logits = torch.log(qprob)
        if self.alpha_mode == "dwm":
            alpha, alpha_logit = dwm_alpha_and_logit(self.dwm, classical, quantum_logits)
        else:
            alpha_logit = self.alpha_logit.expand(x.size(0), 1)
            alpha = torch.sigmoid(alpha_logit)
        alpha = torch.clamp(alpha, 0.0, 1.0)
        cp = torch.clamp(F.softmax(classical, dim=1), min=EPS)
        qp = torch.clamp(qprob / (qprob.sum(dim=1, keepdim=True) + EPS), min=EPS)
        beta = torch.sqrt(torch.clamp(1 - alpha ** 2, min=EPS, max=1.0))
        amp = alpha * torch.sqrt(cp) + beta * torch.sqrt(qp)
        hp = amp ** 2
        hp = torch.clamp(hp / (hp.sum(dim=1, keepdim=True) + EPS), min=EPS)
        self.last.update({"alpha": alpha.view(-1), "alpha_logit": alpha_logit.view(-1), "qprob": qprob.detach()})
        return torch.log(hp)

    def forward(self, x):
        return self.run(x)


# ---------------------------------------------------------------------------
# Inference-time views (variants). All views of a model share its weights and are always in eval mode.
# ---------------------------------------------------------------------------
class ModelView(nn.Module):
    """
    A fixed inference configuration of a CNNModel or HybridQShield. `stochastic` tells the evaluation whether
    the output is random (then predictions use several passes and gradient attacks average EOT samples).
    """

    def __init__(self, base, name, mode="stochastic", noise=True, differentiable=False, fixed_seed=None):
        super().__init__()
        self.base = base
        self.view_name = name
        self.mode = mode
        self.noise = noise
        self.differentiable = differentiable
        self.G = None
        if isinstance(base, HybridQShield) and mode == "fixed":
            dev = next(base.parameters()).device
            g = torch.Generator(device=dev).manual_seed(int(fixed_seed))
            self.G = torch.randn(base.K, 3 * base.n, generator=g, device=dev)
        has_noise = noise and base.sigma > 0
        random_branch = isinstance(base, HybridQShield) and mode == "stochastic" and base.prior_mode == "circuit"
        self.stochastic = bool(has_noise or random_branch)
        super().train(False)

    def train(self, mode=True):
        # Always inference mode: torchattacks calls model.train() after an attack if it found the model in
        # training mode, which would switch BatchNorm to batch statistics (the bug of adaptive_evaluation v1).
        return super().train(False)

    @property
    def last(self):
        return getattr(self.base, "last", {})

    def forward(self, x):
        if isinstance(self.base, HybridQShield):
            return self.base.run(x, mode=self.mode, noise=self.noise, differentiable=self.differentiable, G=self.G)
        if hasattr(self.base, "run_view"):           # redesigned models (qshield_exp/redesign.py)
            return self.base.run_view(x, self.mode)
        return self.base.run(x, noise=self.noise)


def views_for(model, fixed_seed):
    """The standard variants of a model, named as in the manuscript's inference-time attribution (Section 7.3)."""
    if hasattr(model, "run_view"):                   # redesigned models (qshield_exp/redesign.py)
        from . import redesign
        return redesign.views(model)
    if isinstance(model, HybridQShield):
        v = {"deployed": ModelView(model, "deployed", "stochastic", noise=True),
             "backbone": ModelView(model, "backbone", "backbone", noise=False),
             "fixed": ModelView(model, "fixed", "fixed", noise=False, differentiable=True, fixed_seed=fixed_seed),
             "fixeddet": ModelView(model, "fixeddet", "fixed", noise=False, differentiable=False, fixed_seed=fixed_seed)}
        if model.sigma > 0:
            v["noiseoff"] = ModelView(model, "noiseoff", "stochastic", noise=False)
        v["fixeddiff"] = v["fixed"]
        return v
    v = {"deployed": ModelView(model, "deployed", noise=True)}
    if model.sigma > 0:
        v["noiseoff"] = ModelView(model, "noiseoff", noise=False)
    return v


# ---------------------------------------------------------------------------
# Construction, saving, loading
# ---------------------------------------------------------------------------
def build_from_arm(arm, ds_cfg, qcfg, topologies, pretrained, constant_prior=None):
    from . import redesign
    if arm["kind"] in redesign.KINDS:                # redesigned models (preregistration/redesign_plan.md)
        return redesign.build(arm, ds_cfg, qcfg, topologies, pretrained)
    qcfg = dict(qcfg, **arm.get("qshield_overrides", {}))
    backbone = CNN(ds_cfg["n_classes"], ds_cfg["channels"], pretrained=pretrained)
    sigma = qcfg["input_noise_sigma"] if arm.get("input_noise") else 0.0
    if arm["kind"] == "cnn":
        return CNNModel(backbone, sigma)
    return HybridQShield(backbone, ds_cfg["n_classes"], topologies[arm["topology"]], qcfg["circuit_depth"],
                         qcfg["noise_model"], qcfg["noise_strength"], qcfg["projection_scale"], sigma,
                         prior=arm["prior"], alpha=arm["alpha"], dwm_hidden=qcfg["dwm_hidden"],
                         dwm_layers=qcfg["dwm_layers"], constant_prior=constant_prior)


def save_trained(path, model, build_info):
    from . import utils
    utils.torch_save({"state_dict": model.state_dict(), "build": build_info}, path)


def load_trained(path, device, ds_cfg, qcfg, topologies):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    b = ck["build"]
    cp = torch.tensor(b["constant_prior"]) if b.get("constant_prior") is not None else None
    model = build_from_arm(b["arm"], ds_cfg, qcfg, topologies, pretrained=False, constant_prior=cp)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def from_released_qnn(qnn, kappa=0.1, sigma=0.01):
    """Wrap a released (unpickled) qnn_toolkit.QNN checkpoint without copying weights."""
    if qnn.encoding_method != "enhanced_angle" or not qnn.use_dynamic_weights:
        raise NotImplementedError("only the released configuration (enhanced_angle, dynamic weights) is supported")
    backbone = qnn.cnn_model.model
    return HybridQShield(backbone, qnn.output_dim, qnn.entanglement_type, qnn.circuit_depth, qnn.noise_model,
                         float(qnn.raw_noise.item()), kappa, sigma if qnn.input_noise_injection else 0.0,
                         prior="circuit", alpha="dwm", dwm=qnn.dynamic_weight_module)
