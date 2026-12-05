# Supplementary Material: Numerical Checks of the Theory

This directory contains the program that numerically checks the theoretical results on coherence-blind (detection-incoherent) circuits in Section 4 and Appendix B of the manuscript.

The experiments on QShield-Net and the re-uploading head (benchmark evaluation, adaptive attacks, attribution, calibration, and redesign) are reproduced by the code and results in the public repository https://github.com/n-azimi/QShield (folder `supplementary_material/`). This directory covers only the results specific to the manuscript's theory section that are not part of that repository.

## Content

| File | Purpose |
|---|---|
| `verify_theory.py` | Numerical checks of Proposition 2(c), the Hadamard example of Section 4.1, and Proposition 3 |

## Requirements

Python 3.9 or later and NumPy. Tested with Python 3.12 and NumPy 2.1. No GPU, PyTorch, or quantum-simulation library is needed; all circuits are simulated exactly as density matrices with NumPy.

## Usage

```bash
python verify_theory.py                 # default: 300 random circuits, seed 1
python verify_theory.py --trials 2000 --seed 7
```

## What is checked

| Check | Manuscript result | What the script computes |
|---|---|---|
| [1] | Proposition 2(c), counterexample in Appendix B | The single-qubit operation with Kraus operators K1 = (1/√3)[[1,0],[1,1]] and K2 = (1/√3)[[0,1],[1,−1]] is trace preserving, and its output populations do not change when the input coherences are removed (1,000 random input states). That no Kraus representation of it has at most one nonzero entry per row is proved analytically in Appendix B. |
| [2] | Section 4.1, Hadamard example | A Hadamard gate applied to R_Y(θ)\|0⟩ gives outcome 0 with probability (1 + sin θ)/2 for all θ, whereas the Hadamard population map is the uniform matrix and would predict 1/2. |
| [3] | Proposition 3, ζ of single-qubit rotations | ζ(R_X(θ)) = ζ(R_Y(θ)) = \|sin θ\|, computed from the closed-form expression in the proof and confirmed by sampling pure input states. |
| [4] | Proposition 3, Eq. (approx) | For random 3-qubit circuits with product encodings and six layers mixing coherence-blind operations (CNOT, depolarizing noise, R_Z) with rotations that are not coherence-blind (small R_Y over-rotations and arbitrary R_X), the total-variation distance between the exact measured distribution and the classical chain of population maps M_m⋯M_1π never exceeds ½Σ_j ζ(F_j). The script reports the largest violation (≤ 0 up to rounding) and the largest ratio TV/bound. |

## Expected output

```
[1] Prop. 2(c) counterexample: trace preserving = True; max change of output populations due to input coherences = 2.22e-16
[2] Hadamard example: max |p0 - (1+sin th)/2| = 4.44e-16; population map = [[0.5, 0.5], [0.5, 0.5]]
[3] zeta(R_X), zeta(R_Y) vs |sin th|: max abs difference = 1.11e-16; sampled zeta(R_Y(0.7)) = 0.6442, |sin 0.7| = 0.6442
[4] Prop. 3 on 300 random 3-qubit circuits: max(TV - bound) = 1.58e-16; max TV/bound = 0.990
ALL CHECKS PASSED
```

Values at the level of 10⁻¹⁶ are floating-point rounding. A ratio TV/bound close to 1 shows that the bound of Proposition 3 can be nearly attained.
