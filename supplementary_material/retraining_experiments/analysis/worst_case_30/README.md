# Worst case over the 30 adaptive attacks

These scripts combine the per-sample outcomes of all adaptive attacks on the original models into the worst case reported in the manuscript:

- the 22 attacks of `../../../adaptive_evaluation/results_adaptive/`;
- the 8 convergence attacks of `../../results/<dataset>/eval/released/*/strengthen_eps*/`;
- for the CNN, its 10-step attacks from `../../../adaptive_evaluation/results_cnn_10step/`.

The CNN is evaluated with 11 of these attacks. The results support Tables 4, 5, and F8 and the text of Section 7.2.

The scripts need only numpy. Run them from this folder:

```bash
python u30c.py    # worst-case robust accuracy and attack success rate, cumulative steps, class-0 results -> u30.json
python fus.py     # contribution of the fusion-targeted attacks, APGD-T with EOT, and the restarts
python gap.py     # agreement of the core and sweep suites with the full worst case (0.71 and 0.76 pp; Appendix C.3)
```

| File | Content |
|---|---|
| `u30.py` | Loads the per-sample results of all attacks |
| `labels.py` | Numpy re-implementation of the seeded class-balanced sampling, for recovering the evaluation images and their labels |
| `attack_set_labels.json` | Test indices and labels of the 500 evaluation images per dataset, so that the datasets are not needed |
| `ptload.py` | Minimal reader of the pipeline's cached label tensors, used only if `attack_set_labels.json` is missing |
| `u30.json` | Stored output of `u30c.py` |
