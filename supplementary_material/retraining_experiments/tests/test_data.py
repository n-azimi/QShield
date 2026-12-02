#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
The attack set must be identical to the one of the adaptive evaluation, so that new results pair image by
image with the results of the adaptive evaluation.

    python tests/test_data.py
"""

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from qshield_exp import data, utils  # noqa: E402

if __name__ == "__main__":
    cfg = utils.load_config("core")
    for ds in cfg["datasets"]:
        b = data.DatasetBundle(cfg, ds)
        ok = data.check_attack_set(b, cfg["paths"]["followup_results_dir"])
        print(f"{ds}: attack set {b.att.numel()} images, class counts {b.setup_record()['attack_set_class_counts']}, "
              f"identical to the adaptive evaluation: {ok}")
        assert ok is not False
    print("DATA OK")
