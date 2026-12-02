#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
Numerical checks of the results of the section "Exact Analysis of the Quantum Branch" (Theorem 1, Theorem 5, Proposition 3).

  T1  Theorem 1 (general sufficient condition). If every operation applied after
      a product state has Kraus operators with at most one nonzero entry per row
      in the computational basis, the measured distribution is M * pi, where pi
      is the product of the single-qubit populations and M is the product of the
      column-stochastic matrices M_op[s, t] = sum_k |K_k[s, t]|^2. A Hadamard after
      the entangler violates the condition and breaks the identity.

  T2  Theorem 5 (input independence). The QShield output depends on u only through
      |u_j|, so the sign ambiguity of Householder QR is immaterial and the output
      law equals the one obtained with Haar-distributed Q; it therefore does not
      depend on the input direction. Checked by (a) identical outputs for LAPACK Q
      and sign-corrected Q and (b) two-sample Kolmogorov-Smirnov statistics
      between very different inputs.

  T3  Proposition 3 (unbiased EOT gradients). For a toy backbone and the QShield
      fusion, the mean over projections of the detached-branch gradient equals
      the gradient of the expected loss.

Usage:  python verify_extended_theory.py
"""

import itertools
import numpy as np

rng = np.random.default_rng(2026)
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def kron(*ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


def embed(op, wire, n):
    return kron(*[op if w == wire else I2 for w in range(n)])


def basis_perm(n, fn):
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim):
        bits = [(idx >> (n - 1 - w)) & 1 for w in range(n)]
        out = fn(bits)
        U[sum(b << (n - 1 - w) for w, b in enumerate(out)), idx] = 1
    return U


def cnot(c, t, n):
    return basis_perm(n, lambda b: [b[i] ^ (b[c] if i == t else 0) for i in range(n)])


def toffoli(c1, c2, t, n):
    return basis_perm(n, lambda b: [b[i] ^ (b[c1] & b[c2] if i == t else 0) for i in range(n)])


def swap(a, b_, n):
    def f(b):
        b = list(b)
        b[a], b[b_] = b[b_], b[a]
        return b
    return basis_perm(n, f)


def cz(a, b_, n):
    dim = 2 ** n
    d = np.ones(dim, dtype=complex)
    for idx in range(dim):
        if (idx >> (n - 1 - a)) & 1 and (idx >> (n - 1 - b_)) & 1:
            d[idx] = -1
    return np.diag(d)


def rz(theta):
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])


def random_unitary2():
    A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    q, r = np.linalg.qr(A)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def channel_ops(n):
    p, g, l, f = rng.uniform(0, 0.3, 4)
    single = {
        "depol": [np.sqrt(1 - p) * I2, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z],
        "ampdamp": [np.array([[1, 0], [0, np.sqrt(1 - g)]]), np.array([[0, np.sqrt(g)], [0, 0]])],
        "phasedamp": [np.array([[1, 0], [0, np.sqrt(1 - l)]]), np.array([[0, 0], [0, np.sqrt(l)]])],
        "bitflip": [np.sqrt(1 - f) * I2, np.sqrt(f) * X],
    }
    name = rng.choice(list(single))
    w = int(rng.integers(n))
    return [embed(k.astype(complex), w, n) for k in single[name]]


def random_row_monomial_op(n):
    choice = rng.integers(7)
    if choice == 0:
        c, t = rng.choice(n, 2, replace=False); return [cnot(c, t, n)]
    if choice == 1:
        a, b = rng.choice(n, 2, replace=False); return [cz(a, b, n)]
    if choice == 2:
        c1, c2, t = rng.choice(n, 3, replace=False); return [toffoli(c1, c2, t, n)]
    if choice == 3:
        a, b = rng.choice(n, 2, replace=False); return [swap(a, b, n)]
    if choice == 4:
        return [embed(rz(rng.uniform(-np.pi, np.pi)), int(rng.integers(n)), n)]
    if choice == 5:
        return [embed(X, int(rng.integers(n)), n)]
    return channel_ops(n)


def apply(rho, kraus):
    return sum(K @ rho @ K.conj().T for K in kraus)


def check_theorem1(n=4, trials=300):
    max_err, violated = 0.0, 0.0
    for _ in range(trials):
        singles = [random_unitary2() for _ in range(n)]
        psi0 = np.zeros(2 ** n, dtype=complex); psi0[0] = 1
        psi = kron(*singles) @ psi0
        rho = np.outer(psi, psi.conj())
        pops = [np.abs(u[:, 0]) ** 2 for u in singles]
        pi = np.array([np.prod([pops[i][b] for i, b in enumerate(bits)])
                       for bits in itertools.product([0, 1], repeat=n)])
        M = np.eye(2 ** n)
        for _ in range(int(rng.integers(3, 9))):
            ops = random_row_monomial_op(n)
            rho = apply(rho, ops)
            M = sum(np.abs(K) ** 2 for K in ops) @ M
        max_err = max(max_err, np.abs(np.real(np.diag(rho)) - M @ pi).max())
        rho_h = apply(rho, [embed(H, 0, n)])
        violated = max(violated, np.abs(np.real(np.diag(rho_h)) - np.abs(embed(H, 0, n)) ** 2 @ (M @ pi)).max())
    print(f"[T1] max |exact - M pi| over {trials} random row-monomial circuits = {max_err:.2e}")
    print(f"[T1] with a Hadamard appended (condition violated): max deviation = {violated:.3f}")


# ---------------------------------------------------------------------------
# QShield quantum branch in closed form (Corollary 1), vectorized over draws
# ---------------------------------------------------------------------------
N_Q, ETA = 4, 0.005
LIN = [(0, 1), (1, 2), (2, 3)]


def bit_table(n=N_Q):
    return np.array(list(itertools.product([0, 1], repeat=n)))


BITS = bit_table()


def gf2_perm(seq):
    perm = np.zeros(2 ** N_Q, dtype=int)
    for idx, bits in enumerate(BITS):
        b = list(bits)
        for c, t in seq:
            b[t] ^= b[c]
        perm[idx] = sum(v << (N_Q - 1 - w) for w, v in enumerate(b))
    return perm


PERM = gf2_perm(LIN)
d, gam = 2 * 0.4 * ETA / 3, 0.3 * ETA
T1q = np.array([[1, gam], [0, 1 - gam]]) @ np.array([[1 - d, d], [d, 1 - d]])
T_FULL = kron(*[T1q.astype(complex)] * N_Q).real


def branch_from_u(u):
    """u: (..., 12) -> truncated quantum probabilities (..., K) for K=10."""
    th = np.pi * np.tanh(u.reshape(*u.shape[:-1], N_Q, 3))
    c = np.cos(th[..., 0]) * np.cos(th[..., 1])
    p0 = (1 + c) / 2
    pi = np.prod(np.where(BITS == 0, p0[..., None, :], 1 - p0[..., None, :]), axis=-1)
    b = np.zeros_like(pi)
    b[..., PERM] = pi
    b = b @ T_FULL.T
    return b


def standardize(y):
    return (y - y.mean()) / (y.std(ddof=1) + 1e-8)


def projection(K, sign_fix):
    G = rng.standard_normal((K, 3 * N_Q))
    q, r = np.linalg.qr(G)
    if sign_fix:
        q = q * np.sign(np.diag(r))
    return np.concatenate([0.1 * q, np.zeros((K, 3 * N_Q - K))], axis=1), G


def ks_stat(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return np.abs(np.searchsorted(a, grid, side="right") / a.size
                  - np.searchsorted(b, grid, side="right") / b.size).max()


def check_theorem2(K=10, draws=20000):
    logits = {
        "near one-hot": np.array([9.0] + [-1.0] * (K - 1)),
        "Gaussian": rng.standard_normal(K) * 4,
        "linear ramp": np.arange(K, dtype=float),
    }
    max_sign_diff, samples = 0.0, {k: [] for k in logits}
    for _ in range(draws):
        G = rng.standard_normal((K, 3 * N_Q))
        q, r = np.linalg.qr(G)
        q_haar = q * np.sign(np.diag(r))
        for name, y in logits.items():
            z = standardize(y)
            W1 = np.concatenate([0.1 * q, np.zeros((K, 2))], axis=1)
            W2 = np.concatenate([0.1 * q_haar, np.zeros((K, 2))], axis=1)
            b1, b2 = branch_from_u(z @ W1), branch_from_u(z @ W2)
            max_sign_diff = max(max_sign_diff, np.abs(b1 - b2).max())
            samples[name].append(b1[:K])
    print(f"[T2] max |output(LAPACK Q) - output(sign-corrected Haar Q)| = {max_sign_diff:.2e}")
    names = list(logits)
    # Bonferroni over the K marginals; the draws share G across inputs, so this is a consistency check only
    crit = np.sqrt(-np.log(0.05 / K / 2) / 2) * np.sqrt(2 / draws)
    for a, b in itertools.combinations(names, 2):
        A, B = np.array(samples[a]), np.array(samples[b])
        ks = max(ks_stat(A[:, k], B[:, k]) for k in range(K))
        print(f"[T2] max_k KS({a}, {b}) = {ks:.4f}   (Bonferroni 5% threshold over {K} marginals: {crit:.4f})")


def check_corollary3(K=10, dim=6, draws=40000, h=1e-5):
    A = rng.standard_normal((K, dim))
    x0 = rng.standard_normal(dim)
    label = 3
    w_alpha = np.array([2.0, -1.0])

    def loss(x, W):
        y = A @ x
        pc = np.exp(y - y.max()); pc /= pc.sum()
        alpha = 1 / (1 + np.exp(-(w_alpha @ np.array([pc.max(), pc.std(ddof=1)]) + 1.5)))
        return lambda pq: -np.log(max(((alpha * np.sqrt(max(pc[label], 1e-8))
                                         + np.sqrt(max(1 - alpha ** 2, 1e-8)) * np.sqrt(pq[label])) ** 2)
                                        / (((alpha * np.sqrt(np.maximum(pc, 1e-8))
                                             + np.sqrt(max(1 - alpha ** 2, 1e-8)) * np.sqrt(pq)) ** 2).sum()
                                           + 1e-8), 1e-8))

    def pq_of(x, W):
        b = branch_from_u(standardize(A @ x) @ W)[:K]
        return np.maximum(b / (b.sum() + 1e-8), 1e-8)

    g_det, g_full = np.zeros(dim), np.zeros(dim)
    for _ in range(draws):
        W, _ = projection(K, sign_fix=False)
        pq0 = pq_of(x0, W)
        for j in range(dim):
            e = np.zeros(dim); e[j] = h
            g_det[j] += (loss(x0 + e, W)(pq0) - loss(x0 - e, W)(pq0)) / (2 * h)
            g_full[j] += (loss(x0 + e, W)(pq_of(x0 + e, W)) - loss(x0 - e, W)(pq_of(x0 - e, W))) / (2 * h)
    g_det, g_full = g_det / draws, g_full / draws
    rel = np.linalg.norm(g_det - g_full) / np.linalg.norm(g_full)
    print(f"[C3] mean detached gradient     = {np.round(g_det, 4)}")
    print(f"[C3] gradient of expected loss  = {np.round(g_full, 4)}")
    print(f"[C3] relative difference = {rel:.4f} (Monte Carlo, {draws} projections)")


if __name__ == "__main__":
    check_theorem1()
    check_theorem2()
    check_corollary3()
