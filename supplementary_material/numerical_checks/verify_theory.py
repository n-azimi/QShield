#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""Numerical checks of the results on coherence-blind circuits.

Checks, in order:
  1. Proposition 2(c): the two-Kraus single-qubit operation of Appendix B is
     trace preserving and coherence-blind (its output populations do not depend
     on input coherences), although none of its Kraus representations has at
     most one nonzero entry per row (that part is proved analytically).
  2. Section 4.1: a Hadamard gate applied to R_Y(theta)|0> gives outcome 0 with
     probability (1 + sin theta)/2, whereas the Hadamard population map predicts 1/2.
  3. Proposition 3: zeta(R_X(theta)) = zeta(R_Y(theta)) = |sin theta|.
  4. Proposition 3: on random circuits mixing coherence-blind operations (CNOT,
     depolarizing noise, R_Z) with rotations that are not coherence-blind
     (R_X, R_Y), the total-variation distance between the measured distribution
     and the classical Markov chain of population maps never exceeds
     (1/2) * sum_j zeta(F_j).

Requires only numpy.  Usage:  python verify_theory.py [--trials N] [--seed S]
"""
import argparse
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def rx(t):
    return np.array([[np.cos(t / 2), -1j * np.sin(t / 2)],
                     [-1j * np.sin(t / 2), np.cos(t / 2)]])


def ry(t):
    return np.array([[np.cos(t / 2), -np.sin(t / 2)],
                     [np.sin(t / 2), np.cos(t / 2)]], dtype=complex)


def rz(t):
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


def apply(kraus, rho):
    return sum(k @ rho @ k.conj().T for k in kraus)


def population_map(kraus, dim):
    """(M)_{s,t} = <s| E(|t><t|) |s>  (Eq. 4)."""
    return np.array([[sum(abs(k[s, t]) ** 2 for k in kraus) for t in range(dim)]
                     for s in range(dim)])


def random_state(dim, rng):
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def zeta_unitary_1q(u):
    """Exact zeta for a single-qubit unitary (proof of Proposition 3):
    the diagonal of U(rho - Delta(rho))U^dagger is 2 Re(U_s0 conj(U_s1) rho_01),
    maximized over |rho_01| <= 1/2 and its phase."""
    c0 = u[0, 0] * np.conj(u[0, 1])
    c1 = u[1, 0] * np.conj(u[1, 1])
    phases = np.linspace(0, 2 * np.pi, 20001)
    vals = [abs(2 * np.real(c0 * 0.5 * np.exp(1j * p))) + abs(2 * np.real(c1 * 0.5 * np.exp(1j * p)))
            for p in phases]
    return max(vals)


def zeta_sampled(kraus, dim, rng, trials=4000):
    """Lower estimate of zeta(F) = max_rho ||Delta F(rho) - Delta F(Delta rho)||_1
    by sampling pure states (the maximum is attained on pure states)."""
    best = 0.0
    for _ in range(trials):
        v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        v /= np.linalg.norm(v)
        r = np.outer(v, v.conj())
        out = np.real(np.diag(apply(kraus, r) - apply(kraus, np.diag(np.diag(r)))))
        best = max(best, np.abs(out).sum())
    return best


def check_counterexample(rng):
    k1 = np.array([[1, 0], [1, 1]], dtype=complex) / np.sqrt(3)
    k2 = np.array([[0, 1], [1, -1]], dtype=complex) / np.sqrt(3)
    tp = np.allclose(k1.conj().T @ k1 + k2.conj().T @ k2, I2)
    dev = 0.0
    for _ in range(1000):
        r = random_state(2, rng)
        dev = max(dev, np.abs(np.diag(apply([k1, k2], r)) - np.diag(apply([k1, k2], np.diag(np.diag(r))))).max())
    print(f"[1] Prop. 2(c) counterexample: trace preserving = {tp}; "
          f"max change of output populations due to input coherences = {dev:.2e}")
    return tp and dev < 1e-12


def check_hadamard():
    worst = 0.0
    for th in np.linspace(-np.pi, np.pi, 101):
        psi = ry(th) @ np.array([1, 0], dtype=complex)
        p0 = abs((H @ psi)[0]) ** 2
        worst = max(worst, abs(p0 - (1 + np.sin(th)) / 2))
    m = population_map([H], 2)
    print(f"[2] Hadamard example: max |p0 - (1+sin th)/2| = {worst:.2e}; population map = {m.real.round(3).tolist()}")
    return worst < 1e-12


def check_zeta_rotations(rng):
    worst = 0.0
    for th in [0.05, 0.1, 0.5, 1.0, 2.0, 3.0]:
        for name, u in (("R_X", rx(th)), ("R_Y", ry(th))):
            z = zeta_unitary_1q(u)
            worst = max(worst, abs(z - abs(np.sin(th))))
    zs = zeta_sampled([ry(0.7)], 2, rng)
    print(f"[3] zeta(R_X), zeta(R_Y) vs |sin th|: max abs difference = {worst:.2e}; "
          f"sampled zeta(R_Y(0.7)) = {zs:.4f}, |sin 0.7| = {abs(np.sin(0.7)):.4f}")
    return worst < 1e-6


def embed(u, q, n):
    ops = [I2] * n
    ops[q] = u
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


def cnot(c, t, n):
    d = 2 ** n
    m = np.zeros((d, d), dtype=complex)
    for s in range(d):
        bits = [(s >> (n - 1 - i)) & 1 for i in range(n)]
        if bits[c]:
            bits[t] ^= 1
        m[sum(b << (n - 1 - i) for i, b in enumerate(bits)), s] = 1
    return m


def depolarizing(p, q, n):
    return [np.sqrt(1 - p) * embed(I2, q, n)] + [np.sqrt(p / 3) * embed(P, q, n) for P in (X, Y, Z)]


def check_bound(rng, trials, n=3, layers=6):
    d = 2 ** n
    worst_gap, worst_ratio = -np.inf, 0.0
    for _ in range(trials):
        psi = np.array([[1.0 + 0j]])
        for _ in range(n):
            psi = np.kron(psi, (ry(rng.uniform(-np.pi, np.pi)) @ rx(rng.uniform(-np.pi, np.pi))
                                @ np.array([[1], [0]], dtype=complex)))
        rho = psi @ psi.conj().T
        q = np.real(np.diag(rho)).copy()
        zetas = []
        for _ in range(layers):
            kind = rng.integers(5)
            if kind == 0:
                c, t = rng.choice(n, 2, replace=False)
                kraus, z = [cnot(c, t, n)], 0.0
            elif kind == 1:
                kraus, z = depolarizing(rng.uniform(0, 0.3), rng.integers(n), n), 0.0
            elif kind == 2:
                kraus, z = [embed(rz(rng.uniform(-np.pi, np.pi)), rng.integers(n), n)], 0.0
            elif kind == 3:
                th = rng.normal(0, 0.3)
                kraus, z = [embed(ry(th), rng.integers(n), n)], abs(np.sin(th))
            else:
                th = rng.uniform(-np.pi, np.pi)
                kraus, z = [embed(rx(th), rng.integers(n), n)], abs(np.sin(th))
            q = population_map(kraus, d) @ q
            rho = apply(kraus, rho)
            zetas.append(z)
        tv = 0.5 * np.abs(np.real(np.diag(rho)) - q).sum()
        bound = 0.5 * sum(zetas)
        worst_gap = max(worst_gap, tv - bound)
        if bound > 0:
            worst_ratio = max(worst_ratio, tv / bound)
    print(f"[4] Prop. 3 on {trials} random {n}-qubit circuits: max(TV - bound) = {worst_gap:.2e}; "
          f"max TV/bound = {worst_ratio:.3f}")
    return worst_gap <= 1e-10


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    ok = [check_counterexample(rng), check_hadamard(), check_zeta_rotations(rng), check_bound(rng, args.trials)]
    print("ALL CHECKS PASSED" if all(ok) else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
