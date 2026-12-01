#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0
# Copyright (C) 2026 Navid Azimi

"""
The closed-form QShield of qshield_exp.models must reproduce the original qnn_toolkit (PennyLane) forward pass under
identical random draws: input noise, projection, circuit, weighting module, and fusion.

    python tests/test_equivalence.py   # fresh model, one released checkpoint (if present), one training step
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from qshield_exp import models, released, utils  # noqa: E402


def _compare(qnn, hyb, x, seeds=(11, 12, 13)):
    worst_p, worst_log, agree = 0.0, 0.0, 0
    with torch.no_grad():
        for s in seeds:
            torch.manual_seed(s)
            ref = qnn(x)
            torch.manual_seed(s)
            out = hyb.run(x, mode="stochastic", noise=True)
            worst_p = max(worst_p, (ref.exp() - out.exp()).abs().max().item())
            worst_log = max(worst_log, (ref - out).abs().max().item())
            agree += int((ref.argmax(1) == out.argmax(1)).all())
    return {"max_abs_diff_prob": worst_p, "max_abs_diff_logprob": worst_log, "argmax_identical": agree,
            "runs": len(seeds), "n": int(x.size(0))}


def check_fresh_model(device="cpu", repo=None):
    """A freshly built QNN (qnn_toolkit) with random weights versus HybridQShield sharing its modules."""
    cfg = utils.load_config("core")
    qtk = released.import_qnn_toolkit(repo or cfg["paths"]["qshield_repo"])
    torch.manual_seed(0)
    cnn = models.CNN(10, 1, pretrained=False)
    qnn = qtk.QNN(cnn_model=cnn, device=torch.device(device), output_dim=10, circuit_depth=1, noise_strength=0.005,
                  input_noise_injection=True, entanglement_type="linear_entanglement_ansatz", use_dynamic_weights=True,
                  encoding_method="enhanced_angle", noise_model="mixed")
    qnn.eval()
    hyb = models.from_released_qnn(qnn).eval()
    x = torch.rand(6, 1, 28, 28)
    return _compare(qnn, hyb, x)


def check_released(cfg, device="cpu", ds=None, which=None):
    qtk = released.import_qnn_toolkit(cfg["paths"]["qshield_repo"])
    for d in ([ds] if ds else list(cfg["datasets"])):
        for w in ([which] if which else ["Linear", "None", "Star", "Full"]):
            f = released.checkpoint_name(cfg["datasets"][d]["tag"], "qnn", cfg["topologies"][w])
            if os.path.exists(os.path.join(cfg["paths"]["released_models_dir"], f)):
                model, raw = released.load_released(cfg, d, w, torch.device(device), qtk)
                ch = cfg["datasets"][d]["channels"]
                hw = 32 if ch == 3 else 28
                x = torch.rand(8, ch, hw, hw)
                r = _compare(raw, model, x)
                r["checkpoint"] = f
                return r
    return None


def check_training_step(device="cpu"):
    """Training mode (BatchNorm batch statistics) and gradients: loss and parameter gradients must match."""
    cfg = utils.load_config("core")
    qtk = released.import_qnn_toolkit(cfg["paths"]["qshield_repo"])
    torch.manual_seed(1)
    cnn = models.CNN(10, 1, pretrained=False)
    qnn = qtk.QNN(cnn_model=cnn, device=torch.device(device), output_dim=10, circuit_depth=1, noise_strength=0.005,
                  input_noise_injection=True, entanglement_type="star_entanglement_ansatz", use_dynamic_weights=True,
                  encoding_method="enhanced_angle", noise_model="mixed")
    hyb = models.from_released_qnn(qnn)
    x, y = torch.rand(16, 1, 28, 28), torch.randint(0, 10, (16,))
    import copy
    state = copy.deepcopy(qnn.state_dict())
    res = {}
    for name, f in (("ref", lambda: qnn(x)), ("ours", lambda: hyb.run(x))):
        qnn.load_state_dict(state)
        qnn.train()
        hyb.train()
        qnn.zero_grad()
        torch.manual_seed(5)
        loss = torch.nn.functional.nll_loss(f(), y)
        loss.backward()
        res[name] = (loss.item(), torch.cat([p.grad.flatten() for p in qnn.parameters() if p.grad is not None]).clone())
    d = (res["ref"][1] - res["ours"][1]).abs().max().item()
    return {"loss_ref": res["ref"][0], "loss_ours": res["ours"][0], "max_abs_grad_diff": d}


if __name__ == "__main__":
    r = check_fresh_model()
    print("fresh model:", r)
    assert r["max_abs_diff_prob"] < 1e-5 and r["argmax_identical"] == r["runs"], r
    r2 = check_released(utils.load_config("core"))
    print("released:", r2)
    if r2:
        assert r2["max_abs_diff_prob"] < 1e-4, r2
    print("EQUIVALENCE OK")
    r3 = check_training_step()
    print("training step:", r3)
    assert abs(r3["loss_ref"] - r3["loss_ours"]) < 1e-5 and r3["max_abs_grad_diff"] < 1e-5, r3
    print("TRAINING EQUIVALENCE OK")
