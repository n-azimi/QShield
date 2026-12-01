#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""E5: worst-case robust accuracy as a function of the L_inf budget (reduced 'sweep' suites)."""

import glob
import os
import re

import numpy as np

from qshield_exp import utils

from . import common


def run(cfg):
    lines = ["E5  ROBUST ACCURACY VERSUS BUDGET (sweep suites; worst case over the suite, 500 attack-set images)",
             "Values: RA (%) of the deployed model [95% bootstrap CI over images]; differences are paired on images.", ""]
    out = {}
    for ds in common.datasets(cfg):
        base = common.results(cfg, ds, "eval")
        dirs = glob.glob(os.path.join(base, "**", "sweep_eps*", "DONE.json"), recursive=True)
        if not dirs:
            continue
        y = common.attack_set_labels(cfg, ds)
        idx = common.boot_idx(len(y))
        table = {}
        for f in dirs:
            d = os.path.dirname(f)
            e = float(re.search(r"sweep_eps([\d.]+)$", d).group(1))
            mid = os.path.relpath(os.path.dirname(d), base).replace(os.sep, "/")
            w = utils.read_json(os.path.join(d, "worst_case", "deployed.json"))
            if w is None:
                continue
            table.setdefault(mid, {})[e] = np.asarray(w["per_sample_robust"], float)
        out[ds] = {}
        grid = sorted({e for t in table.values() for e in t})
        lines += [ds, "  " + f"{'model':38s}" + "".join(f"{('eps ' + format(e, 'g') + '/255'):>22s}" for e in grid)]
        for mid in sorted(table):
            cells = []
            for e in grid:
                v = table[mid].get(e)
                if v is None:
                    cells.append("-")
                    continue
                ci = common.ci_of_vector(v, idx)
                out[ds].setdefault(mid, {})[str(e)] = ci
                cells.append(f"{ci[0]:.1f} [{ci[1]:.1f}, {ci[2]:.1f}]")
            lines.append("  " + f"{mid:38s}" + "".join(f"{c:>22s}" for c in cells))
        # paired differences with respect to the CNN of the same family
        refs = [(m, "released/CNN") for m in sorted(table) if m.startswith("released/QS-")]
        refs += [(f"{a}/seed0", f"{b}/seed0") for a, b in (("qshield", "cnn"), ("cnn_noise", "cnn"), ("cnn_at", "cnn"),
                                                          ("qshield", "cnn_noise"), ("cnn_at", "qshield"))]
        lines.append("  paired differences (pp):")
        out[ds]["_diffs"] = {}
        for a, b in refs:
            if a in table and b in table:
                cells = []
                for e in grid:
                    if e in table[a] and e in table[b]:
                        ci = common.ci_of_vector(table[a][e] - table[b][e], idx)
                        out[ds]["_diffs"][f"{a} - {b} @ {e:g}"] = ci
                        cells.append(f"{ci[0]:+.1f} [{ci[1]:+.1f}, {ci[2]:+.1f}]")
                    else:
                        cells.append("-")
                lines.append("  " + f"{a + ' - ' + b:38s}" + "".join(f"{c:>22s}" for c in cells))
        lines.append("")
        rows = [[mid, e, out[ds][mid][str(e)][0], out[ds][mid][str(e)][1], out[ds][mid][str(e)][2]]
                for mid in sorted(table) for e in grid if str(e) in out[ds].get(mid, {})]
        common.write_dat(cfg, f"eps_sweep_{ds}", ["model", "eps255", "RA", "lo", "hi"], rows)
    common.write_outputs(cfg, "E5_eps_sweep", "\n".join(lines) + "\n", out)
    return out
