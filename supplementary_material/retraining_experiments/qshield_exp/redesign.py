#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Redesigned models (preregistration/redesign_plan.md): the readout-bias redesign (gate 1) and the re-uploading head
with its classical surrogates (gates 2 and 3).

Gate 1, kind "hybrid_fix": the released QShield architecture (ImageNet ResNet-18 with the notebook stem, input
noise, logit interface, redrawn random projection, closed-form 4-qubit circuit with detached angles) with the
class-0 mechanism changed at one of two places:
    readout "pauli": <Z_i> and <Z_i Z_{i+1}> (ring) from all 2^n Born probabilities -> trainable linear map
    readout "probs": log of the original truncated, renormalized outcome probabilities -> trainable linear map
    fusion "residual": logits = y_c + gamma * W_q q   (gamma learned, starts at 0; no alpha, no prior)
    fusion "gated":    softmax(W_q q) is a learned prior inside the original alpha-gated amplitude fusion
The class is a subclass of HybridQShield so that the inference views (deployed, backbone, fixed, noiseoff) and the
core attack suite apply unchanged.

Gates 2 and 3, kind "headed": a CIFAR-style ResNet-18 (3x3 stride-1 stem, no max-pool) whose 512-d penultimate
features feed
    head "linear":  logits = W_c h
    head "quantum": logits = W_c h + gamma * W_q q(u),  q = Pauli readout of a statevector circuit
    head "fourier": the same with q = tanh(M [cos u, sin u, cos 2u, sin 2u])  (classical surrogate)
    head "mlp":     the same with q = tanh(MLP(u))                             (classical control)
with angles u = s * (LayerNorm(h) W), W and s learned and never redrawn. The models are deterministic and
differentiable end to end (no input noise, no random projection, no detached path).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models

KINDS = ("hybrid_fix", "headed")
EPS = 1e-8

NORMALIZATION = {"CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
                 "MNIST": ((0.1307,), (0.3081,)),
                 "OrganAMNIST": ((0.4680,), (0.2975,))}


# ---------------------------------------------------------------------------
# Pauli readout of a probability vector over 2^n basis states (wire 0 = most significant bit)
# ---------------------------------------------------------------------------
def pauli_signs(n, pairs="ring"):
    """(2^n, F) matrix S with S[s, f] = eigenvalue of observable f on basis state s (Z_i, then Z_i Z_j)."""
    idx = torch.arange(2 ** n)
    bits = torch.stack([(idx >> (n - 1 - w)) & 1 for w in range(n)], 1)
    z = 1.0 - 2.0 * bits.double()                      # (2^n, n)
    if pairs == "ring":
        prs = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    elif pairs == "chain":
        prs = [(i, i + 1) for i in range(n - 1)]
    else:
        prs = []
    cols = [z[:, i] for i in range(n)] + [z[:, i] * z[:, j] for i, j in prs]
    return torch.stack(cols, 1)


# ---------------------------------------------------------------------------
# Gate 1: the released architecture with the class-0 mechanism changed
# ---------------------------------------------------------------------------
class HybridFix(models.HybridQShield):
    kind = "hybrid_fix"

    def __init__(self, backbone, n_classes, entanglement_type, circuit_depth=1, noise_model="mixed",
                 noise_strength=0.005, projection_scale=0.1, sigma=0.01, readout="pauli", fusion="residual",
                 dwm_hidden=128, dwm_layers=3):
        nn.Module.__init__(self)
        self.backbone = backbone
        self.K = n_classes
        self.n = max(2, int(math.ceil(math.log2(n_classes))))
        self.entanglement_type = entanglement_type
        self.scale = projection_scale
        self.sigma = float(sigma)
        self.prior_mode = "circuit"          # the branch is random (redrawn projection), as in QShield
        self.alpha_mode = "dwm" if fusion == "gated" else "none"
        self.readout, self.fusion = readout, fusion
        self.circuit = models.ClosedFormCircuit(self.n, entanglement_type, circuit_depth, noise_model, noise_strength)
        if readout == "pauli":
            self.register_buffer("signs", pauli_signs(self.n).float(), persistent=False)
            n_feat = self.signs.size(1)
        elif readout == "probs":
            n_feat = n_classes
        else:
            raise ValueError(readout)
        self.wq = nn.Linear(n_feat, n_classes)
        if fusion == "residual":
            self.gamma = nn.Parameter(torch.zeros(1))
        elif fusion == "gated":
            self.dwm = models.DynamicWeightingModule(hidden_dim=dwm_hidden, num_layers=dwm_layers)
        else:
            raise ValueError(fusion)
        self.last = {}

    def quantum_features(self, logits, G=None, differentiable=False):
        src = logits if differentiable else logits.detach()
        rx, ry, _ = models.enhanced_angles(src, self.n, G, self.scale)
        b = self.circuit.probs(rx, ry).float()                    # (B, 2^n), all outcomes
        if self.readout == "pauli":
            q = b @ self.signs
        else:
            t = b[:, :self.K] if b.size(1) >= self.K else F.pad(b, (0, self.K - b.size(1)))
            q = torch.log(torch.clamp(t / (t.sum(1, keepdim=True) + EPS), min=EPS))
        return q if differentiable else q.detach()

    def run(self, x, mode="stochastic", noise=True, differentiable=False, G=None):
        if noise and self.sigma > 0:
            x = x + torch.randn_like(x) * self.sigma
        logits = self.backbone.resnet18(x)
        classical = F.log_softmax(logits, dim=1)
        self.last = {"classical": classical}
        if mode == "backbone":
            return classical
        q = self.quantum_features(logits, G if mode == "fixed" else None, differentiable)
        qlog = self.wq(q)
        if self.fusion == "residual":
            term = self.gamma * qlog
            out = F.log_softmax(logits + term, dim=1)
            self.last.update({"quantum_term": term.detach()})
            return out
        prior = F.softmax(qlog, dim=1)
        alpha, alpha_logit = models.dwm_alpha_and_logit(self.dwm, classical, torch.log(torch.clamp(prior, min=EPS)))
        alpha = torch.clamp(alpha, 0.0, 1.0)
        cp = torch.clamp(F.softmax(classical, dim=1), min=EPS)
        qp = torch.clamp(prior, min=EPS)
        beta = torch.sqrt(torch.clamp(1 - alpha ** 2, min=EPS, max=1.0))
        amp = alpha * torch.sqrt(cp) + beta * torch.sqrt(qp)
        hp = amp ** 2
        hp = torch.clamp(hp / (hp.sum(dim=1, keepdim=True) + EPS), min=EPS)
        self.last.update({"alpha": alpha.view(-1), "alpha_logit": alpha_logit.view(-1), "qprob": prior.detach()})
        return torch.log(hp)

    @torch.no_grad()
    def probe_info(self):
        """Size of the quantum term, for the training-dynamics log."""
        info = {}
        if self.fusion == "residual":
            info["gamma"] = float(self.gamma.item())
        return info


# ---------------------------------------------------------------------------
# Gates 2 and 3: CIFAR-style ResNet-18 and the heads
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Sequential()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CifarResNet18(nn.Module):
    """The standard CIFAR ResNet-18 (3x3 stride-1 stem, no max-pool); returns the 512-d penultimate features."""

    def __init__(self, channels, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))
        self.conv1 = nn.Conv2d(channels, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        cfg, layers, cin = [(64, 1), (128, 2), (256, 2), (512, 2)], [], 64
        for cout, stride in cfg:
            layers += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.out_dim = 512

    def forward(self, x):
        x = (x - self.mean) / self.std
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layers(out)
        return F.adaptive_avg_pool2d(out, 1).flatten(1)


def _apply_1q(state, mats, wire, n):
    """Apply per-sample 2x2 matrices (B, 2, 2) to `wire` of a batched statevector (B, 2^n)."""
    B = state.size(0)
    s = state.view(B, 2 ** wire, 2, 2 ** (n - wire - 1))
    s = torch.einsum("bij,bajc->baic", mats, s)
    return s.reshape(B, 2 ** n)


def _ry(theta):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def _rz(theta):
    e = torch.exp(-0.5j * theta)
    z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


class ReuploadingCircuit(nn.Module):
    """
    Exact statevector simulation (complex64, autograd) of n qubits and L layers. Layer l applies, on every
    qubit i: RY(pi/2 + u[l, i]); then CZ on the ring (i, i+1 mod n); then the trainable RY(a[l, i]) and RZ(b[l, i]).
    Output: <Z_i> and <Z_i Z_{i+1}> (ring), 2n real values in [-1, 1].
    """

    def __init__(self, n=6, layers=2, offset=math.pi / 2):
        super().__init__()
        self.n, self.L, self.offset = n, layers, offset
        self.a = nn.Parameter(torch.zeros(layers, n))
        self.b = nn.Parameter(torch.zeros(layers, n))
        nn.init.uniform_(self.a, -math.pi, math.pi)
        nn.init.uniform_(self.b, -math.pi, math.pi)
        idx = torch.arange(2 ** n)
        bits = torch.stack([(idx >> (n - 1 - w)) & 1 for w in range(n)], 1)
        prs = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
        cz = torch.ones(2 ** n)
        for i, j in prs:
            cz = cz * (1 - 2 * (bits[:, i] & bits[:, j])).float()
        self.register_buffer("cz", cz.to(torch.complex64), persistent=False)
        self.register_buffer("signs", pauli_signs(n, "ring").float(), persistent=False)
        self.n_out = self.signs.size(1)

    def forward(self, u):
        """u: (B, L*n) data angles. Returns (B, 2n) float32."""
        with torch.autocast(device_type=u.device.type, enabled=False):
            u = u.float().view(-1, self.L, self.n)
            B = u.size(0)
            state = torch.zeros(B, 2 ** self.n, dtype=torch.complex64, device=u.device)
            state[:, 0] = 1.0
            for l in range(self.L):
                for i in range(self.n):
                    state = _apply_1q(state, _ry(self.offset + u[:, l, i]).to(torch.complex64), i, self.n)
                state = state * self.cz
                for i in range(self.n):
                    m = (_rz(self.b[l, i].float()) @ _ry(self.a[l, i].float()).to(torch.complex64)).expand(B, 2, 2)
                    state = _apply_1q(state, m, i, self.n)
            prob = state.real ** 2 + state.imag ** 2
            return prob @ self.signs

    @torch.no_grad()
    def dense_reference(self, u):
        """Same circuit by explicit 2^n x 2^n matrices (tests only)."""
        n, L = self.n, self.L
        u = u.double().view(-1, L, n)
        I2 = torch.eye(2, dtype=torch.complex128)

        def kron_on(m, wire):
            out = torch.ones(1, 1, dtype=torch.complex128)
            for w in range(n):
                out = torch.kron(out, m if w == wire else I2)
            return out
        res = []
        for bi in range(u.size(0)):
            psi = torch.zeros(2 ** n, dtype=torch.complex128)
            psi[0] = 1
            for l in range(L):
                for i in range(n):
                    psi = kron_on(_ry(torch.tensor(self.offset) + u[bi, l, i]).to(torch.complex128), i) @ psi
                psi = self.cz.to(torch.complex128) * psi
                for i in range(n):
                    m = _rz(self.b[l, i].double()).to(torch.complex128) @ _ry(self.a[l, i].double()).to(torch.complex128)
                    psi = kron_on(m, i) @ psi
            p = psi.abs() ** 2
            res.append(p @ self.signs.double())
        return torch.stack(res)


class FourierFeatures(nn.Module):
    """Classical surrogate of the 2-layer re-uploading circuit: bounded trigonometric features of the angles."""

    def __init__(self, d_in, n_out):
        super().__init__()
        self.mix = nn.Linear(4 * d_in, n_out)
        self.n_out = n_out

    def forward(self, u):
        u = u.float()
        phi = torch.cat([torch.cos(u), torch.sin(u), torch.cos(2 * u), torch.sin(2 * u)], 1)
        return torch.tanh(self.mix(phi))


class MLPFeatures(nn.Module):
    def __init__(self, d_in, n_out, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, n_out))
        self.n_out = n_out

    def forward(self, u):
        return torch.tanh(self.net(u.float()))


class HeadedModel(nn.Module):
    """CIFAR-style ResNet-18 + linear classifier + optional second head (quantum / fourier / mlp)."""

    kind = "headed"

    def __init__(self, n_classes, channels, mean, std, head="linear", n_qubits=6, layers=2, angle_init_std=1.0):
        super().__init__()
        self.K = n_classes
        self.sigma = 0.0
        self.head_type = head
        self.features = CifarResNet18(channels, mean, std)
        d = self.features.out_dim
        self.fc = nn.Linear(d, n_classes)
        self.has_head = head != "linear"
        if self.has_head:
            n_angles = n_qubits * layers
            self.norm = nn.LayerNorm(d)
            self.proj = nn.Linear(d, n_angles, bias=False)
            nn.init.normal_(self.proj.weight, std=angle_init_std / math.sqrt(d))
            self.angle_scale = nn.Parameter(torch.ones(n_angles))
            if head == "quantum":
                self.q = ReuploadingCircuit(n_qubits, layers)
            elif head == "fourier":
                self.q = FourierFeatures(n_angles, 2 * n_qubits)
            elif head == "mlp":
                self.q = MLPFeatures(n_angles, 2 * n_qubits)
            else:
                raise ValueError(head)
            self.wq = nn.Linear(self.q.n_out, n_classes)
            self.gamma = nn.Parameter(torch.zeros(1))
        self.last = {}

    def angles(self, h):
        return self.angle_scale * self.proj(self.norm(h))

    def run_view(self, x, mode="deployed"):
        h = self.features(x)
        logits = self.fc(h)
        if self.has_head and mode != "backbone":
            term = self.gamma * self.wq(self.q(self.angles(h)))
            logits = logits + term
            self.last = {"quantum_term": term.detach()}
        return F.log_softmax(logits, dim=1)

    def run(self, x, noise=True, **_):
        return self.run_view(x, "deployed")

    def forward(self, x):
        return self.run_view(x, "deployed")

    @torch.no_grad()
    def probe_info(self):
        return {"gamma": float(self.gamma.item())} if self.has_head else {}


# ---------------------------------------------------------------------------
# Construction from an arm specification (all hyperparameters live in the arm, hence in the job hash)
# ---------------------------------------------------------------------------
def build(arm, ds_cfg, qcfg, topologies, pretrained):
    if arm["kind"] == "hybrid_fix":
        q = dict(qcfg, **arm.get("qshield_overrides", {}))
        backbone = models.CNN(ds_cfg["n_classes"], ds_cfg["channels"], pretrained=pretrained)
        sigma = q["input_noise_sigma"] if arm.get("input_noise") else 0.0
        return HybridFix(backbone, ds_cfg["n_classes"], topologies[arm["topology"]], q["circuit_depth"],
                         q["noise_model"], q["noise_strength"], q["projection_scale"], sigma,
                         readout=arm["readout"], fusion=arm["fusion"], dwm_hidden=q["dwm_hidden"],
                         dwm_layers=q["dwm_layers"])
    if arm["kind"] == "headed":
        mean, std = NORMALIZATION[ds_cfg["tag"]]
        h = arm.get("head_cfg", {})
        return HeadedModel(ds_cfg["n_classes"], ds_cfg["channels"], mean, std, head=arm["head"],
                           n_qubits=h.get("n_qubits", 6), layers=h.get("layers", 2),
                           angle_init_std=h.get("angle_init_std", 1.0))
    raise ValueError(arm["kind"])


def views(model):
    """Inference views of a HeadedModel: the full model and its classical-only part (gamma = 0)."""
    v = {"deployed": models.ModelView(model, "deployed", "deployed", noise=False)}
    if model.has_head:
        v["backbone"] = models.ModelView(model, "backbone", "backbone", noise=False)
    return v


def trades_loss(model, x, y, eps, steps, step, beta):
    """TRADES (Zhang et al., 2019): CE on clean inputs + beta * KL(p(x) || p(x')) with x' maximizing the KL."""
    model.eval()
    with torch.no_grad():
        logp_clean = model(x).float()
    adv = (x + 0.001 * torch.randn_like(x)).clamp(0, 1).detach()
    for _ in range(steps):
        adv.requires_grad_(True)
        kl = F.kl_div(model(adv).float(), logp_clean, reduction="sum", log_target=True)
        g = torch.autograd.grad(kl * 1024.0, adv)[0]          # constant scale: avoids float16 underflow; sign unchanged
        adv = adv.detach() + step * g.sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1).detach()
    model.train()
    out_clean = model(x).float()
    out_adv = model(adv).float()
    # KL(p(x) || p(x')) with log-probability targets: numerically stable where probabilities underflow to 0
    loss = F.nll_loss(out_clean, y) + beta * F.kl_div(out_adv, out_clean, reduction="batchmean", log_target=True)
    return loss, out_clean
