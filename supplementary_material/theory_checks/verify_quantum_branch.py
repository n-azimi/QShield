#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Independent numerical check of the analytical statements about the QShield
quantum branch that are made in Section "Exact Analysis of the Quantum Branch" of the
manuscript.

The circuit is re-implemented from scratch with an exact density-matrix
simulator that follows PennyLane conventions (wire 0 is the most significant
bit; RX/RY/RZ = exp(-i theta sigma / 2); DepolarizingChannel(p) with Kraus
operators sqrt(1-p) I, sqrt(p/3) X, Y, Z; AmplitudeDamping(g); PhaseDamping(g)).
The encoding follows `angle_encoding_enhanced` in the released `qnn_toolkit.py`
for the case D < 3n, which is the case reached in all reported experiments
because the default feature hook selects the K-dimensional output of
`resnet18.fc` (D = K = 10 or 11, while 3n = 12).

Checks:
  P1  computational-basis output equals the closed-form classical model
      (product of Bernoulli marginals with <Z_i> = cos(th_x) cos(th_y),
      relabelled by the GF(2)-linear CNOT map, followed by local stochastic
      bit-flip / decay maps); R_Z angles and phase damping have no effect.
  P2  in the reported configuration the first computational basis state
      receives probability >= 1 - pi^2 * 0.01 * (K-1) / 4 (minus a small noise
      correction) for every input, so the truncated quantum readout always has
      its maximum on class index 0.
  N   total-variation distance between noisy (eta = 0.005) and noiseless
      outputs is at most n * (2 p_dep / 3 + g_amp).

Usage:  python verify_quantum_branch.py
"""

import itertools
import numpy as np

rng = np.random.default_rng(12345)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def rot(sigma, theta):
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * sigma


def kron_all(ops):
    out = np.array([[1.0 + 0j]])
    for op in ops:
        out = np.kron(out, op)
    return out


def single_qubit_op(op, wire, n):
    return kron_all([op if w == wire else I2 for w in range(n)])


def cnot(control, target, n):
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim):
        bits = [(idx >> (n - 1 - w)) & 1 for w in range(n)]
        if bits[control] == 1:
            bits[target] ^= 1
        j = sum(b << (n - 1 - w) for w, b in enumerate(bits))
        U[j, idx] = 1.0
    return U


def cnot_sequence(topology, n):
    if topology == "none":
        return []
    if topology == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if topology == "star":
        return [(0, i) for i in range(1, n)]
    if topology == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(topology)


def apply_channel(rho, kraus, wire, n):
    out = np.zeros_like(rho)
    for K in kraus:
        Kf = single_qubit_op(K, wire, n)
        out += Kf @ rho @ Kf.conj().T
    return out


def kraus_depolarizing(p):
    return [np.sqrt(1 - p) * I2, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z]


def kraus_amplitude_damping(g):
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex),
            np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)]


def kraus_phase_damping(g):
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex),
            np.array([[0, 0], [0, np.sqrt(g)]], dtype=complex)]


def simulate(rx, ry, rz, topology, eta, n=4, depth=1, phase_damping=True):
    """Exact density-matrix simulation of the released circuit."""
    dim = 2 ** n
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0
    rho = np.outer(psi, psi.conj())
    for i in range(n):
        for sigma, th in ((X, rx[i]), (Y, ry[i]), (Z, rz[i])):
            U = single_qubit_op(rot(sigma, th), i, n)
            rho = U @ rho @ U.conj().T
    for _ in range(depth):
        for (c, t) in cnot_sequence(topology, n):
            U = cnot(c, t, n)
            rho = U @ rho @ U.conj().T
        for w in range(n):
            rho = apply_channel(rho, kraus_depolarizing(0.4 * eta), w, n)
            rho = apply_channel(rho, kraus_amplitude_damping(0.3 * eta), w, n)
            if phase_damping:
                rho = apply_channel(rho, kraus_phase_damping(0.3 * eta), w, n)
    return np.real(np.diag(rho)).copy()


def gf2_map(topology, n):
    """Return function x(bits) -> y(bits) implemented by the CNOT network."""
    seq = cnot_sequence(topology, n)

    def f(bits):
        b = list(bits)
        for (c, t) in seq:
            b[t] ^= b[c]
        return tuple(b)
    return f


def closed_form(rx, ry, topology, eta, n=4):
    """Classical model of Corollary 1."""
    zexp = np.cos(rx) * np.cos(ry)              # <Z_i> after the rotation layer
    p0 = (1 + zexp) / 2                          # Pr(bit_i = 0)
    f = gf2_map(topology, n)
    dist = np.zeros(2 ** n)
    for bits in itertools.product([0, 1], repeat=n):
        pr = np.prod([p0[i] if b == 0 else 1 - p0[i] for i, b in enumerate(bits)])
        y = f(bits)
        dist[sum(b << (n - 1 - w) for w, b in enumerate(y))] += pr
    # local population maps: depolarizing flips with prob 2p/3; amplitude damping 1 -> 0 with prob g
    p_dep, g_amp = 0.4 * eta, 0.3 * eta
    T_dep = np.array([[1 - 2 * p_dep / 3, 2 * p_dep / 3], [2 * p_dep / 3, 1 - 2 * p_dep / 3]])
    T_amp = np.array([[1, g_amp], [0, 1 - g_amp]])
    T = T_amp @ T_dep                             # column-stochastic, acts on (P0, P1)
    T_full = kron_all([T.astype(complex)] * n).real
    return T_full @ dist


def released_encoding(logits, n=4):
    """angle_encoding_enhanced for D < 3n (fresh random orthogonal map per call)."""
    D = logits.shape[0]
    z = (logits - logits.mean()) / (logits.std(ddof=1) + 1e-8)
    total = 3 * n
    A = rng.standard_normal((D, total))
    q, _ = np.linalg.qr(A)                       # reduced mode: D x D
    W = np.concatenate([0.1 * q, np.zeros((D, total - q.shape[1]))], axis=1)
    feats = (z @ W).reshape(n, 3)
    ang = np.pi * np.tanh(feats)
    return ang[:, 0], ang[:, 1], ang[:, 2]


def main():
    n, eta = 4, 0.005
    topologies = ["none", "linear", "star", "full"]

    # P1: closed form vs exact simulation; RZ and phase damping are inert
    max_err, max_rz, max_pd = 0.0, 0.0, 0.0
    for _ in range(200):
        rx, ry, rz = (rng.uniform(-np.pi, np.pi, n) for _ in range(3))
        for top in topologies:
            exact = simulate(rx, ry, rz, top, eta)
            max_err = max(max_err, np.abs(exact - closed_form(rx, ry, top, eta)).max())
            max_rz = max(max_rz, np.abs(exact - simulate(rx, ry, rng.uniform(-np.pi, np.pi, n), top, eta)).max())
            max_pd = max(max_pd, np.abs(exact - simulate(rx, ry, rz, top, eta, phase_damping=False)).max())
    print(f"[P1] max |exact - closed form|          = {max_err:.2e}")
    print(f"[P1] max change when R_Z angles redrawn = {max_rz:.2e}")
    print(f"[P1] max change when phase damping off  = {max_pd:.2e}")

    # sign invariance of the encoding (cos is even)
    rx, ry, rz = (rng.uniform(-np.pi, np.pi, n) for _ in range(3))
    d_sign = np.abs(simulate(rx, ry, rz, "full", eta) - simulate(-rx, -ry, rz, "full", eta)).max()
    print(f"[P1] max change when (th_x, th_y) -> (-th_x, -th_y) = {d_sign:.2e}")

    # topologies differ only by a permutation of outcomes
    rx, ry, rz = (rng.uniform(-np.pi, np.pi, n) for _ in range(3))
    base = np.sort(simulate(rx, ry, rz, "none", 0.0))
    for top in topologies[1:]:
        print(f"[P1] noiseless sorted outcome multiset equal ({top} vs none): "
              f"{np.allclose(np.sort(simulate(rx, ry, rz, top, 0.0)), base)}")

    # P2: concentration on |0000> in the reported configuration
    for K in (10, 11):
        bound_noiseless = 1 - (np.pi ** 2) * 0.01 * (K - 1) / 4
        worst, argmax_nonzero = 1.0, 0
        for trial in range(3000):
            scale = 10 ** rng.uniform(-2, 3)
            logits = rng.standard_normal(K) * scale
            if trial % 3 == 0:                       # near one-hot logits
                logits = np.full(K, -scale); logits[rng.integers(K)] = scale
            rx, ry, rz = released_encoding(logits)
            for top in topologies:
                p = closed_form(rx, ry, top, eta)
                worst = min(worst, p[0])
                trunc = p[:K]
                argmax_nonzero += int(np.argmax(trunc) != 0)
        print(f"[P2] K={K}: analytic noiseless lower bound on Pr(|0000>) = {bound_noiseless:.4f}; "
              f"empirical minimum over 12000 draws (eta=0.005) = {worst:.4f}; "
              f"cases with argmax != class 0: {argmax_nonzero}")

    # N: effect of the noise channel
    tv_max = 0.0
    for _ in range(500):
        rx, ry, rz = (rng.uniform(-np.pi, np.pi, n) for _ in range(3))
        for top in topologies:
            tv = 0.5 * np.abs(closed_form(rx, ry, top, eta) - closed_form(rx, ry, top, 0.0)).sum()
            tv_max = max(tv_max, tv)
    bound = n * (2 * 0.4 * eta / 3 + 0.3 * eta)
    print(f"[N]  max TV(noisy, noiseless) = {tv_max:.4f}; analytic bound n(2p/3+g) = {bound:.4f}")

    # Input dependence of the quantum output when the projection is redrawn per call
    K, draws = 10, 20000
    inputs = {
        "near one-hot logits": np.array([8.0] + [-1.0] * (K - 1)),
        "Gaussian logits A  ": rng.standard_normal(K) * 3,
        "Gaussian logits B  ": rng.standard_normal(K) * 3,
        "linear ramp logits ": np.arange(K, dtype=float),
    }
    means, stds = {}, {}
    for name, logits in inputs.items():
        samples = np.array([closed_form(*released_encoding(logits)[:2], "linear", eta)[:K]
                            for _ in range(draws)])
        means[name], stds[name] = samples.mean(0), samples.std(0)
    names = list(inputs)
    ref = means[names[0]]
    for name in names[1:]:
        print(f"[R]  TV(mean output | {names[0].strip()}, mean output | {name.strip()}) = "
              f"{0.5 * np.abs(means[name] - ref).sum():.4f}")
    print(f"[R]  per-draw std of class-0 probability for a fixed input: "
          f"{min(s[0] for s in stds.values()):.4f}-{max(s[0] for s in stds.values()):.4f}; "
          f"mean class-0 probability {ref[0]:.4f}")

    # GF(2) maps used in the manuscript
    for top in topologies[1:]:
        f = gf2_map(top, n)
        print(f"[map] {top:6s}: e0->{f((1,0,0,0))} e1->{f((0,1,0,0))} e2->{f((0,0,1,0))} e3->{f((0,0,0,1))}")


if __name__ == "__main__":
    main()
