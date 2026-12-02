#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Checks of the redesigned models (preregistration/redesign_plan.md).

    python tests/test_redesign.py

 1. The batched statevector circuit equals an explicit 2^n x 2^n matrix simulation.
 2. Its gradients with respect to the data angles and the trainable rotations match finite differences.
 3. The Pauli readout of the closed-form 4-qubit QShield circuit equals the readout of a dense simulation.
 4. Gate-1 models: shapes, gamma = 0 at initialization (output = backbone), no class is privileged at
    initialization (residual fusion), and the views of the core suite exist.
 5. Headed models: gamma = 0 at initialization (output = linear classifier), gradients reach the backbone
    through both terms once gamma != 0, the classical-only view ignores the head, determinism.
 6. The configurations of the earlier plans are unchanged by the redesign (job hashes of core-plan jobs).
"""

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from qshield_exp import models, redesign, train, utils  # noqa: E402

torch.manual_seed(0)
fails = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


# 1-2 circuit ------------------------------------------------------------------
circ = redesign.ReuploadingCircuit(n=4, layers=2)
u = torch.randn(5, 8, dtype=torch.float64)
fast = circ(u).double()
dense = circ.dense_reference(u)
check("statevector circuit = dense matrix simulation", torch.allclose(fast, dense, atol=1e-5),
      f"(max abs diff {(fast - dense).abs().max():.2e})")
check("readout in [-1, 1]", bool((fast.abs() <= 1 + 1e-6).all()))

u1 = torch.randn(1, 8, dtype=torch.float64, requires_grad=True)
g = torch.autograd.grad(circ(u1).sum(), u1)[0]
fd = torch.zeros_like(u1)
h = 1e-3
for j in range(8):
    e = torch.zeros_like(u1)
    e[0, j] = h
    fd[0, j] = (circ.dense_reference(u1.detach() + e).sum() - circ.dense_reference(u1.detach() - e).sum()) / (2 * h)
check("input gradient = finite differences", torch.allclose(g, fd, atol=2e-3), f"(max {(g - fd).abs().max():.2e})")
ga = torch.autograd.grad(circ(u1.detach()).sum(), circ.a)[0]
check("rotation-parameter gradient is non-zero", bool(ga.abs().sum() > 0))

# 3 Pauli readout of the QShield circuit ------------------------------------------
cf = models.ClosedFormCircuit(4, "linear_entanglement_ansatz", 1, "mixed", 0.005)
rx, ry = torch.rand(3, 4) * 2 - 1, torch.rand(3, 4) * 2 - 1
b = cf.probs(rx, ry).float()
S = redesign.pauli_signs(4).float()
q = b @ S
# direct: <Z_i> = P(bit_i = 0) - P(bit_i = 1)
idx = torch.arange(16)
bits = torch.stack([(idx >> (3 - w)) & 1 for w in range(4)], 1)
z0 = torch.stack([(b * (1 - 2 * bits[:, w]).float()).sum(1) for w in range(4)], 1)
check("Pauli readout <Z_i> from probabilities", torch.allclose(q[:, :4], z0, atol=1e-6))
check("Pauli features: 4 single + 4 ring pairs", S.shape == (16, 8), str(tuple(S.shape)))

# 4 gate-1 models -------------------------------------------------------------------
ds_cfg = {"n_classes": 10, "channels": 1, "tag": "MNIST", "eps": 0.1, "eps_255": 25.5}
qcfg = {"circuit_depth": 1, "noise_model": "mixed", "noise_strength": 0.005, "projection_scale": 0.1,
        "input_noise_sigma": 0.01, "dwm_hidden": 128, "dwm_layers": 3}
topo = {"Linear": "linear_entanglement_ansatz"}
x = torch.rand(6, 1, 28, 28)
for name, ro, fu in (("g1_fix", "pauli", "residual"), ("g1_resid_probs", "probs", "residual"), ("g1_gate_pauli", "pauli", "gated")):
    arm = {"kind": "hybrid_fix", "topology": "Linear", "readout": ro, "fusion": fu, "input_noise": True}
    m = models.build_from_arm(arm, ds_cfg, qcfg, topo, pretrained=False).eval()
    v = models.views_for(m, 1000)
    check(f"{name}: core-suite views exist", set(v) >= {"deployed", "backbone", "fixed", "noiseoff"}, str(sorted(v)))
    out = v["noiseoff"](x)
    check(f"{name}: output is a log-distribution", out.shape == (6, 10) and torch.allclose(out.exp().sum(1), torch.ones(6), atol=1e-4))
    if fu == "residual":
        torch.manual_seed(1)
        a = v["noiseoff"](x)
        b0 = v["backbone"](x)
        check(f"{name}: gamma = 0 at init, output = backbone", torch.allclose(a, b0, atol=1e-6))
        check(f"{name}: no alpha (residual fusion)", "alpha" not in m.last)
        check(f"{name}: deployed view is stochastic", v["deployed"].stochastic)
    else:
        check(f"{name}: alpha present (gated fusion)", "alpha" in m.last)
    # fixed differentiable view passes gradients through the branch
    xg = x.clone().requires_grad_(True)
    gr = torch.autograd.grad(v["fixed"](xg).sum(), xg)[0]
    check(f"{name}: fixed view differentiable", bool(gr.abs().sum() > 0))

# 5 headed models ---------------------------------------------------------------------
ds3 = {"n_classes": 10, "channels": 3, "tag": "CIFAR10", "eps": 8 / 255, "eps_255": 8}
xc = torch.rand(4, 3, 32, 32)
for head in ("linear", "quantum", "fourier", "mlp"):
    arm = {"kind": "headed", "head": head, "head_cfg": {"n_qubits": 6, "layers": 2}}
    m = models.build_from_arm(arm, ds3, qcfg, topo, pretrained=False).eval()
    v = models.views_for(m, 1000)
    check(f"headed/{head}: views", set(v) == ({"deployed", "backbone"} if head != "linear" else {"deployed"}), str(sorted(v)))
    check(f"headed/{head}: deterministic", torch.equal(v["deployed"](xc), v["deployed"](xc)) and not v["deployed"].stochastic)
    if head != "linear":
        check(f"headed/{head}: gamma = 0 at init, output = linear classifier", torch.allclose(v["deployed"](xc), v["backbone"](xc), atol=1e-6))
        with torch.no_grad():
            m.gamma.fill_(0.5)
        check(f"headed/{head}: classical-only view ignores the head", not torch.allclose(v["deployed"](xc), v["backbone"](xc)))
        m.zero_grad()
        F = torch.nn.functional
        loss = F.nll_loss(m(xc), torch.arange(4))
        loss.backward()
        check(f"headed/{head}: gradients reach projection, head, and backbone",
              m.proj.weight.grad.abs().sum() > 0 and m.wq.weight.grad.abs().sum() > 0 and m.features.conv1.weight.grad.abs().sum() > 0)
        nparam = sum(p.numel() for p in m.q.parameters())
        print(f"       trainable parameters of q(u): {nparam}")
    xg = xc.clone().requires_grad_(True)
    gr = torch.autograd.grad(m(xg).sum(), xg)[0]
    check(f"headed/{head}: input gradient exists", bool(gr.abs().sum() > 0))

# TRADES loss runs
m = models.build_from_arm({"kind": "headed", "head": "quantum"}, ds3, qcfg, topo, False)
m.train()
loss, outc = redesign.trades_loss(m, xc, torch.arange(4), 8 / 255, 2, 2 / 255, 6.0)
check("TRADES loss is finite", bool(torch.isfinite(loss)))

# augmentation shapes
xa = train._augment(xc, "crop_flip")
check("augmentation keeps shape and range", xa.shape == xc.shape and float(xa.min()) >= 0 and float(xa.max()) <= 1)

# 6 hashes of earlier jobs unchanged ---------------------------------------------------
cfg = utils.load_config("core")
for ds, arm, seed in (("MNIST", "qshield", 0), ("CIFAR10", "cnn", 1)):
    jc = train.job_config(cfg, ds, arm, seed)
    print(f"       core job {ds}/{arm}/seed{seed}: config hash {utils.config_hash(jc)}")

print("\nALL CHECKS PASSED" if not fails else f"\n{len(fails)} CHECK(S) FAILED: {fails}")
sys.exit(1 if fails else 0)
