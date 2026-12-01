# Numerical checks of the exact analysis

These scripts check the analytical results of Sections 4.2 and 5.2 of the manuscript with an independent implementation. They need only numpy. 

```bash
python verify_quantum_branch.py
python verify_extended_theory.py
python derived_metrics.py
```

| Script | Checks | Manuscript |
|---|---|---|
| `verify_quantum_branch.py` | An exact density-matrix simulation of the QShield-Net circuit, following PennyLane's conventions, equals the closed form for every topology. The rotation about Z and the phase damping have no effect. The all-zero outcome satisfies the concentration bound, so class index 0 is the mode. The total-variation effect of the noise stays within its bound | Corollary 1, Proposition 4, Remark 1 |
| `verify_extended_theory.py` | The Markov-kernel formula holds for basis-preserving operations and fails after a Hadamard gate. The output law does not depend on the direction of the input and is unaffected by the sign convention of the QR factorization. Averaged detached gradients equal the gradient of the expected loss | Theorem 1, Theorem 5, Proposition 3 |
| `derived_metrics.py` | Robust accuracy under the benchmark attacks, computed as RA = CA × (1 − ASR). The 95% Wilson half-width of the attack success rates from test sampling alone. The consistency of the per-sample attack runtimes | Fig. 3 caption, Table E7, Appendix J |

The verification on the trained models (Appendix B.3) is part of `../adaptive_evaluation` (verification run, report sections [2], [4], and [5]) and `../retraining_experiments/tests/test_equivalence.py`.
