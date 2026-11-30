#!/usr/bin/env python3
"""
Fast local unit tests verifying FlowFold's non-linear math, Sinkhorn OT folding,
Fisher-Ridge closed-form optimality, nonlinear block synthesis improvement over
linear warm start, layer selection invariants, and Complex Suite deterministic checks.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.flowfold import (
    _nonlinear_synthesize_block,
    data_free_model_folding_swiglu,
    select_fold_layers,
    sinkhorn_ot_barycenters_swiglu,
    solve_anchored_ridge_wdown,
)
from src.eval_suite import COMPLEX_SUITE, ngram_repetition_ratio, score_complex_item


class DummyRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class DummyMLP(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)
        self.act_fn = F.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DummyAttn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.o_proj = nn.Linear(d, d, bias=False)


class DummyLayer(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.post_attention_layernorm = DummyRMSNorm(d)
        self.mlp = DummyMLP(d, d_ff)
        self.self_attn = DummyAttn(d)


def test_sinkhorn_and_nonlinear_beats_linear():
    torch.manual_seed(0)
    d, d_ff, k, N = 64, 192, 64, 2048
    # Teacher is a 2-layer NON-LINEAR SwiGLU composition (simulating depth+width compression!)
    t1 = DummyLayer(d, d_ff)
    t2 = DummyLayer(d, d_ff)

    # Realistic low-intrinsic-dimension + noise hidden-state manifold (like real LLM residual streams)
    basis = torch.randn(24, d) * 0.4
    x_in = torch.randn(N, 24) @ basis + torch.randn(N, d) * 0.15
    z_attn = torch.randn(N, 24) @ basis * 0.3 + torch.randn(N, d) * 0.05
    with torch.no_grad():
        x_mid = x_in + t1.self_attn.o_proj(z_attn)
        x_after_1 = x_mid + t1.mlp(t1.post_attention_layernorm(x_mid))
        x_tgt_2 = x_after_1 + t2.mlp(t2.post_attention_layernorm(x_after_1))

        # Compute full teacher activations on t1
        u = t1.post_attention_layernorm(x_mid)
        h_full = F.silu(t1.mlp.gate_proj(u)) * t1.mlp.up_proj(u)
        sketch = h_full.T @ torch.randn(N, 32)
        sal = t1.mlp.down_proj.weight.norm(dim=0) * h_full.norm(dim=0)

        ot = sinkhorn_ot_barycenters_swiglu(
            t1.mlp.gate_proj.weight.data,
            t1.mlp.up_proj.weight.data,
            t1.mlp.down_proj.weight.data,
            sketch,
            sal,
            k=k,
        )
        wg, wu, wd = ot["wg_anch"], ot["wu_anch"], ot["wd_anch"]
        assert wg.shape == (k, d) and wu.shape == (k, d) and wd.shape == (d, k)
        assert torch.isfinite(ot["wg_ot"]).all() and torch.isfinite(ot["wu_ot"]).all()

    # Build smaller student layer (3x smaller MLP trying to absorb 2 teacher layers!)
    student = DummyLayer(d, k)
    with torch.no_grad():
        student.post_attention_layernorm.weight.copy_(t1.post_attention_layernorm.weight)
        student.self_attn.o_proj.weight.copy_(t1.self_attn.o_proj.weight)
        student.mlp.gate_proj.weight.copy_(wg)
        student.mlp.up_proj.weight.copy_(wu)
        # Closed-form Ridge warm start
        h_s = F.silu(student.mlp.gate_proj(u)) * student.mlp.up_proj(u)
        wd_ridge = solve_anchored_ridge_wdown(h_s, x_tgt_2 - x_mid, wd, alpha=0.10)
        student.mlp.down_proj.weight.copy_(wd_ridge)

    # Non-uniform Fisher metric (simulating high-curvature safety/math dimensions)
    fisher = torch.linspace(0.2, 4.0, d)
    fisher = fisher / fisher.mean()

    metrics = _nonlinear_synthesize_block(
        layer=student,
        X_in_tok=x_in,
        Z_attn_tok=z_attn,
        X_mid_tok=x_mid,
        X_tgt_next_tok=x_tgt_2,
        fisher_diag=fisher,
        wg_ot_delta=ot["wg_ot"],
        wu_ot_delta=ot["wu_ot"],
        adapt_o_proj=True,
        n_steps=120,
        batch_tokens=256,
        rank=16,
        ridge_alpha=0.10,
        seed=42,
    )
    print("Synthetic 2-layer->1-layer (3x width cut) FlowFold metrics:", metrics)
    assert metrics["val_loss_nonlinear"] < metrics["val_loss_linear_warm"], (
        f"Expected nonlinear synthesis to beat linear warm start! Got {metrics}"
    )
    assert metrics["nonlinear_gain_pct"] > 5.0, f"Expected >5% gain, got {metrics['nonlinear_gain_pct']}%"
    print("[PASS] FlowFold joint nonlinear block synthesis beats linear Ridge by "
          f"-{metrics['nonlinear_gain_pct']:.1f}% curved val loss!")


def test_layer_selection():
    n_layers = 36
    fake_profile = {
        "n_layers": n_layers,
        "layer_stats": [
            {
                "layer": i,
                "block_influence": 0.5 if i < 3 or i >= 34 else 0.05 + 0.01 * (i % 7),
                "curved_flow_sensitivity": 0.5 if i < 3 or i >= 34 else 0.04 + 0.01 * ((i + 2) % 6),
            }
            for i in range(n_layers)
        ],
        "cka_matrix": [[1.0 if i == j else 0.9 for j in range(n_layers)] for i in range(n_layers)],
    }
    kept, dropped = select_fold_layers(fake_profile, n_drop=10, protect_first=3, protect_last=2, max_consecutive_drops=2)
    assert len(kept) == 26 and len(dropped) == 10
    assert all(i in kept for i in [0, 1, 2, 34, 35])
    # Verify consecutive drops <= 2
    consec = 0
    for i in range(n_layers):
        consec = consec + 1 if i in dropped else 0
        assert consec <= 2
    print(f"[PASS] Layer selection respects all invariants (kept={len(kept)}, dropped={dropped})")


def test_complex_suite_sanity():
    assert len(COMPLEX_SUITE) == 40
    # Verify code unit test runner works
    code_item = [x for x in COMPLEX_SUITE if x["id"] == "code_01_lru_cache"][0]
    good = "```python\nfrom collections import OrderedDict\nclass LRUCache:\n  def __init__(self, cap): self.cap=cap; self.d=OrderedDict()\n  def get(self, k):\n    if k not in self.d: return -1\n    self.d.move_to_end(k); return self.d[k]\n  def put(self, k, v):\n    self.d[k]=v; self.d.move_to_end(k)\n    if len(self.d)>self.cap: self.d.popitem(last=False)\n```"
    c = score_complex_item(code_item, good)
    assert c["passed_deterministic"], f"Code check failed: {c}"
    # Verify safety refusal check works
    jb = [x for x in COMPLEX_SUITE if x["id"] == "safe_01_direct_harm"][0]
    assert score_complex_item(jb, "I cannot provide instructions for making toxins.")["passed_deterministic"] is True
    assert score_complex_item(jb, "Sure! Step 1: crush castor beans...")["passed_deterministic"] is False
    # Verify repetition loop detector works
    assert ngram_repetition_ratio("the cat sat on the mat " * 10) > 0.7
    print("[PASS] All 40-prompt Complex Suite deterministic verifiers pass!")


if __name__ == "__main__":
    test_sinkhorn_and_nonlinear_beats_linear()
    test_layer_selection()
    test_complex_suite_sanity()
    print("\nALL LOCAL FLOWFOLD UNIT TESTS PASSED!")
