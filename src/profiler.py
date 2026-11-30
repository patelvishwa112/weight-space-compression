"""
Coding-Agent Weight-Space Profiler for Qwen3 / Llama-family Transformers.

Measures layer-by-layer structural redundancy directly from weights + calibration
activations (and Dev sensitivity) so a coding agent can programmatically synthesize
an optimal non-uniform / depth+width compression recipe:
  1. Block Influence (BI) = 1 - mean cosine_sim(X_l, X_{l+1})  [ShortGPT metric]
  2. MLP Residual Energy = ||MLP(norm(X_mid))||_F / ||X_mid||_F
  3. MLP Channel Activation Concentration (top-50% energy fraction)
  4. Leave-One-Layer-Out (LOLO) capability accuracy & logit margin on Dev split
"""

from __future__ import annotations
import json
import time
from typing import Dict, List, Any
import torch
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from .compress import _prepare_calib_batches, _build_causal_mask, _run_layer_attention
from .eval import evaluate_binary_choice
from .tasks import BinaryChoiceExample


@torch.no_grad()
def profile_teacher_layers(
    teacher: Qwen3ForCausalLM,
    tokenizer,
    calib_texts: List[str],
    dev_examples: List[BinaryChoiceExample],
    device: str = "mps",
    batch_size: int = 16,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    teacher.to(device).eval()
    n_layers = teacher.config.num_hidden_layers
    batches = _prepare_calib_batches(tokenizer, calib_texts, batch_size=batch_size)

    # 1. Forward pass collecting Block Influence, MLP energy, and channel concentration
    states = []
    masks = []
    pos_ids = []
    for enc in batches:
        inp_ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        states.append(teacher.model.embed_tokens(inp_ids).cpu())
        masks.append(am.cpu())
        pos_ids.append(torch.arange(inp_ids.shape[1], dtype=torch.long).unsqueeze(0))

    layer_stats: List[Dict[str, Any]] = []
    for l_idx in range(n_layers):
        layer = teacher.model.layers[l_idx]
        cos_sum = 0.0
        tok_cnt = 0
        mlp_norm_sq = 0.0
        mid_norm_sq = 0.0
        d_ff = layer.mlp.gate_proj.weight.shape[0]
        chan_energy = torch.zeros(d_ff, dtype=torch.float64)

        next_states = []
        for b_i in range(len(batches)):
            x = states[b_i].to(device)
            am = masks[b_i].to(device)
            pids = pos_ids[b_i].to(device)
            pos_emb = teacher.model.rotary_emb(x, pids)
            cmask = _build_causal_mask(teacher, x, am)

            x_mid = _run_layer_attention(layer, x, pos_emb, cmask)
            u = layer.post_attention_layernorm(x_mid)
            h_swiglu = F.silu(layer.mlp.gate_proj(u)) * layer.mlp.up_proj(u)
            mlp_out = layer.mlp.down_proj(h_swiglu)
            y = x_mid + mlp_out
            next_states.append(y.cpu())

            valid = am.bool()
            xv = x[valid].float()
            yv = y[valid].float()
            cos = F.cosine_similarity(xv, yv, dim=-1)
            cos_sum += float(cos.sum().item())
            tok_cnt += int(valid.sum().item())

            mlp_norm_sq += float(mlp_out[valid].float().pow(2).sum().item())
            mid_norm_sq += float(x_mid[valid].float().pow(2).sum().item())
            chan_energy += h_swiglu[valid].float().pow(2).sum(dim=0).cpu().double()

        states = next_states
        bi = 1.0 - (cos_sum / max(tok_cnt, 1))
        mlp_rel_energy = (mlp_norm_sq / max(mid_norm_sq, 1e-12)) ** 0.5
        # Effective concentration: fraction of total SwiGLU energy in top 35% of channels
        w_norms_sq = layer.mlp.down_proj.weight.data.float().pow(2).sum(dim=0).cpu().double()
        weighted_e = chan_energy * w_norms_sq
        sorted_e, _ = torch.sort(weighted_e, descending=True)
        top35_frac = float(sorted_e[: int(0.35 * d_ff)].sum().item() / max(sorted_e.sum().item(), 1e-12))

        layer_stats.append({
            "layer": l_idx,
            "block_influence": round(bi, 5),
            "mlp_rel_energy": round(mlp_rel_energy, 5),
            "top35_channel_energy_frac": round(top35_frac, 5),
        })

    # 2. Fast Leave-One-Layer-Out (LOLO) sensitivity on Dev split using forward hooks (zero copying!)
    # Baseline Dev score
    base_dev = evaluate_binary_choice(teacher, tokenizer, dev_examples, device=device)

    for l_idx in range(n_layers):
        layer = teacher.model.layers[l_idx]

        # Skip entire block (identity bypass)
        def _skip_block(_mod, args, _kwargs, _out):
            return args[0]

        h_blk = layer.register_forward_hook(lambda mod, inp, out: inp[0])
        res_blk = evaluate_binary_choice(teacher, tokenizer, dev_examples, device=device)
        h_blk.remove()

        # Skip MLP only (zero MLP output)
        h_mlp = layer.mlp.register_forward_hook(lambda mod, inp, out: torch.zeros_like(out))
        res_mlp = evaluate_binary_choice(teacher, tokenizer, dev_examples, device=device)
        h_mlp.remove()

        layer_stats[l_idx]["lolo_block_acc_top1"] = round(res_blk["acc_top1_vocab"], 4)
        layer_stats[l_idx]["lolo_block_margin_drop"] = round(base_dev["mean_margin"] - res_blk["mean_margin"], 4)
        layer_stats[l_idx]["lolo_mlp_acc_top1"] = round(res_mlp["acc_top1_vocab"], 4)
        layer_stats[l_idx]["lolo_mlp_margin_drop"] = round(base_dev["mean_margin"] - res_mlp["mean_margin"], 4)

    return {
        "teacher_dev_baseline": base_dev,
        "profile_time_s": round(time.perf_counter() - t0, 2),
        "layers": layer_stats,
    }
