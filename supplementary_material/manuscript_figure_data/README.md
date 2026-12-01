# Figure data of the manuscript

These files hold the data plotted in the manuscript's figures, as whitespace-separated tables for pgfplots. Each row of the table below gives the figure a file feeds and the stored result it comes from. `<dataset>` is `mnist`, `organamnist`, or `cifar10`.

| Files | Figure | Source |
|---|---|---|
| `asr-<dataset>.dat` | Fig. 3: attack success rate under the benchmark attacks | Benchmark evaluation (results notebook of https://github.com/n-azimi/QShield) |
| `retrained-<dataset>.dat`, `retrained-mean-<dataset>.dat` | Fig. 4: worst-case robust accuracy of the retrained models, per seed and as mean ± SD | `retraining_experiments/results/analysis/dat/seeds_<dataset>.dat` |
| `sweep-<dataset>.dat` | Fig. 5: robust accuracy versus budget | `retraining_experiments/results/analysis/dat/eps_sweep_<dataset>.dat` |
| `tva-<dataset>.dat` | Fig. E6: training and test accuracy of the original models | Benchmark evaluation |
| `suite-<dataset>.dat` | Fig. F7: cumulative worst case as attacks are added | `adaptive_evaluation/results_adaptive/ATTACK_SUITE_ANALYSIS.txt` |
| `alpha-<dataset>.dat` | Fig. G8: fusion coefficient and backbone accuracy by class | `adaptive_evaluation/results_adaptive/ALPHA_BY_CLASS.txt` |
| `ttc.dat`, `runtime-<dataset>.dat`, `runtime-sample-<dataset>.dat` | Figs. J9–J11: training time and attack-generation time of the circuit simulation | Benchmark evaluation |

In `suite-*.dat`, the CNN's first two steps include its 10-step APGD and PGD per sample (`adaptive_evaluation/results_cnn_10step/`), so every curve is a cumulative per-sample worst case.
