"""
Weight-space structured compression toolkit for Qwen3 / Llama-family Transformers.

Produces genuinely smaller, dense same-architecture models (smaller MLP intermediate_size
and/or fewer transformer layers) directly from teacher weights without multi-hour distillation.

Implemented methods:
1. naive_slice       : Keep first k MLP channels per layer.
2. magnitude         : Structured L2 weight-norm channel pruning.
3. wanda_struct      : Calibration activation-weighted structured pruning (||W_down||_2 * ||H||_2).
4. neuron_fold       : Data-free weight-space k-means / cosine Neuron Folding of SwiGLU channels.
5. seq_ridge         : Sequential Residual-Healing Anchored Ridge Weight-Space Distillation
                       (float64 Cholesky solve on CPU, trace-normalized lambda, zero SGD).
6. fold_ridge        : Weight-space Neuron Folding + Sequential Residual-Healing Anchored Ridge.
7. lora_kd_heal      : Fast time-boxed LoRA / down_proj Logit-KL Distillation baseline for
                       head-to-head compute-vs-quality comparison.
"""

from __future__ import annotations
import copy
import gc
import time
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM


def _replace_mlp_weights(
    mlp: nn.Module,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> None:
    """Physically replace MLP Linear layers with smaller dense Linear modules."""
    d_ff, d_model = w_gate.shape
    dtype = w_gate.dtype
    device = w_gate.device

    new_gate = nn.Linear(d_model, d_ff, bias=False, dtype=dtype, device=device)
    new_up = nn.Linear(d_model, d_ff, bias=False, dtype=dtype, device=device)
    new_down = nn.Linear(d_ff, d_model, bias=False, dtype=dtype, device=device)

    with torch.no_grad():
        new_gate.weight.copy_(w_gate)
        new_up.weight.copy_(w_up)
        new_down.weight.copy_(w_down)

    mlp.intermediate_size = d_ff
    mlp.gate_proj = new_gate
    mlp.up_proj = new_up
    mlp.down_proj = new_down


def instantiate_smaller_qwen3(
    teacher: Qwen3ForCausalLM,
    kept_layers: List[int],
    intermediate_sizes: List[int],
) -> Qwen3ForCausalLM:
    """
    Create a genuinely smaller Qwen3ForCausalLM initialized by copying kept layers
    from teacher. If all intermediate_sizes are identical, the resulting model's
    config is 100% stock Qwen3Config compatible (can be saved and reloaded with
    AutoModelForCausalLM.from_pretrained without custom code).
    """
    assert len(kept_layers) == len(intermediate_sizes)
    new_cfg = copy.deepcopy(teacher.config)
    new_cfg.num_hidden_layers = len(kept_layers)
    if getattr(new_cfg, "layer_types", None) is not None:
        new_cfg.layer_types = [teacher.config.layer_types[i] for i in kept_layers]
    is_uniform = len(set(intermediate_sizes)) == 1
    if is_uniform:
        new_cfg.intermediate_size = intermediate_sizes[0]

    student = copy.deepcopy(teacher)
    student.config = new_cfg
    student.model.config = new_cfg

    new_layers = nn.ModuleList()
    for new_idx, old_idx in enumerate(kept_layers):
        layer = student.model.layers[old_idx]
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        new_layers.append(layer)
    student.model.layers = new_layers
    return student


def _prepare_calib_batches(
    tokenizer,
    texts: List[str],
    batch_size: int = 16,
    max_length: int = 128,
) -> List[Dict[str, torch.Tensor]]:
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    batches = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        batches.append(enc)
    return batches


def _run_layer_attention(layer: nn.Module, x: torch.Tensor, pos_emb, attn_mask) -> torch.Tensor:
    """Run input_layernorm + self_attn + residual connection of a Qwen3DecoderLayer."""
    residual = x
    h = layer.input_layernorm(x)
    attn_out, _ = layer.self_attn(
        hidden_states=h,
        position_embeddings=pos_emb,
        attention_mask=attn_mask,
    )
    return residual + attn_out


def _build_causal_mask(model: Qwen3ForCausalLM, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
    """Build standard 4D additive causal mask matching Qwen3Model."""
    B, L, _ = hidden_states.shape
    device = hidden_states.device
    dtype = hidden_states.dtype
    min_val = torch.finfo(dtype).min
    causal = torch.triu(torch.full((L, L), min_val, device=device, dtype=dtype), diagonal=1)
    mask = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, L, L).clone()
    if attention_mask is not None:
        pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        mask = mask.masked_fill(pad, min_val)
    return mask


def _kmeans_fold_swiglu(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    k: int,
    n_iters: int = 8,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Data-free weight-space Neuron Folding for SwiGLU MLPs (inspired by Model Folding, ICLR 2025/2026).

    Clusters the d_ff neurons in normalized joint (W_gate, W_up) weight space into k
    clusters via spherical mini-k-means (fast GPU/CPU cosine similarity), merges each
    cluster's (W_gate, W_up) rows by unweighted cluster mean, and sums the corresponding
    W_down columns so identical neurons fold with exact functional preservation.
    """
    d_ff, d_model = w_gate.shape
    if k >= d_ff:
        return w_gate.clone(), w_up.clone(), w_down.clone()

    # Joint neuron descriptor: normalized [W_gate, W_up]
    feat = torch.cat([w_gate, w_up], dim=1).float()  # [d_ff, 2*d_model]
    norms = feat.norm(dim=1, keepdim=True).clamp(min=1e-8)
    feat_unit = feat / norms

    # Importance-seeded initialization (top-k highest-importance neurons as initial centroids)
    imp = w_down.float().norm(dim=0) * norms.squeeze(1)
    top_idx = torch.topk(imp, k).indices
    centroids = feat_unit[top_idx].clone()  # [k, 2*d_model]

    assign = torch.zeros(d_ff, dtype=torch.long, device=feat.device)
    for _ in range(n_iters):
        # Cosine similarity [d_ff, k]
        sim = feat_unit @ centroids.T
        assign = sim.argmax(dim=1)
        # Update centroids
        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, feat_unit)
        c_norms = new_c.norm(dim=1, keepdim=True)
        empty = (c_norms.squeeze(1) < 1e-8)
        new_c = new_c / c_norms.clamp(min=1e-8)
        if empty.any():
            new_c[empty] = centroids[empty]
        centroids = new_c

    # Fold weights per cluster:
    # For neurons in cluster c, W_gate_c = mean(W_gate_i), W_up_c = mean(W_up_i), W_down_c = sum(W_down_i)
    # Using importance-weighted average for gate/up and weighted sum for down preserves signal scale.
    counts = torch.bincount(assign, minlength=k).float().to(feat.device)
    w_g_new = torch.zeros((k, d_model), dtype=torch.float32, device=feat.device)
    w_u_new = torch.zeros((k, d_model), dtype=torch.float32, device=feat.device)
    w_d_new = torch.zeros((d_model, k), dtype=torch.float32, device=feat.device)

    w_g_new.index_add_(0, assign, w_gate.float())
    w_u_new.index_add_(0, assign, w_up.float())
    w_d_new.index_add_(1, assign, w_down.float())

    non_empty = counts > 0
    w_g_new[non_empty] /= counts[non_empty].unsqueeze(1)
    w_u_new[non_empty] /= counts[non_empty].unsqueeze(1)

    return w_g_new.to(w_gate.dtype), w_u_new.to(w_up.dtype), w_d_new.to(w_down.dtype)


@torch.no_grad()
def compress_model(
    teacher: Qwen3ForCausalLM,
    tokenizer,
    method: str,
    kept_layers: Optional[List[int]] = None,
    intermediate_sizes: Optional[List[int]] = None,
    calib_texts: Optional[List[str]] = None,
    ridge_alpha: float = 0.02,
    device: str = "mps",
    batch_size: int = 16,
    seed: int = 42,
) -> Tuple[Qwen3ForCausalLM, Dict[str, float]]:
    """
    Compress teacher Qwen3ForCausalLM into a physically smaller Qwen3ForCausalLM.

    Supported methods:
      - 'random_mlp'   : random init for smaller MLPs (lower bound)
      - 'naive_slice'  : first-k channels
      - 'magnitude'    : L2 weight-norm structured pruning
      - 'neuron_fold'  : data-free weight-space k-means Neuron Folding
      - 'wanda_struct' : calibration Wanda structured pruning (no weight update)
      - 'seq_ridge'    : Wanda selection + Sequential Residual-Healing Anchored Ridge
      - 'fold_ridge'   : Weight-space Neuron Folding + Sequential Residual-Healing Anchored Ridge
    """
    t0 = time.perf_counter()
    n_layers = teacher.config.num_hidden_layers
    d_ff_orig = teacher.config.intermediate_size

    if kept_layers is None:
        kept_layers = list(range(n_layers))
    if intermediate_sizes is None:
        intermediate_sizes = [d_ff_orig] * len(kept_layers)
    assert len(kept_layers) == len(intermediate_sizes)

    student = instantiate_smaller_qwen3(teacher, kept_layers, intermediate_sizes)
    teacher.cpu().eval()
    student.cpu().eval()

    # Fast data-free methods (run on CPU to keep MPS memory tiny, then move student to device)
    if method in ("random_mlp", "naive_slice", "magnitude", "neuron_fold"):
        g = torch.Generator(device="cpu").manual_seed(seed)
        for new_idx, k in enumerate(intermediate_sizes):
            mlp = student.model.layers[new_idx].mlp
            wg, wu, wd = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
            if k == wg.shape[0] and method != "random_mlp":
                continue
            if method == "random_mlp":
                std = 0.02
                _replace_mlp_weights(
                    mlp,
                    torch.randn((k, wg.shape[1]), generator=g).to(dtype=wg.dtype) * std,
                    torch.randn((k, wu.shape[1]), generator=g).to(dtype=wu.dtype) * std,
                    torch.randn((wd.shape[0], k), generator=g).to(dtype=wd.dtype) * std,
                )
            elif method == "naive_slice":
                _replace_mlp_weights(mlp, wg[:k], wu[:k], wd[:, :k])
            elif method == "magnitude":
                scores = wd.float().norm(dim=0) * (wg.float().norm(dim=1) + wu.float().norm(dim=1))
                idx = torch.topk(scores, k).indices.sort().values
                _replace_mlp_weights(mlp, wg[idx], wu[idx], wd[:, idx])
            elif method == "neuron_fold":
                wgn, wun, wdn = _kmeans_fold_swiglu(wg.to(device), wu.to(device), wd.to(device), k=k, n_iters=8, seed=seed)
                _replace_mlp_weights(mlp, wgn.cpu(), wun.cpu(), wdn.cpu())
        student.to(device).eval()
        elapsed = time.perf_counter() - t0
        return student, {"compress_time_s": elapsed, "mean_rel_recon_err": float("nan")}

    # Calibration-based streaming methods: wanda_struct, seq_ridge, fold_ridge
    # Stream ONE layer at a time onto `device` so peak unified RAM stays < 1.5 GB!
    assert calib_texts is not None and len(calib_texts) > 0, f"Method {method} requires calib_texts"
    batches = _prepare_calib_batches(tokenizer, calib_texts, batch_size=batch_size)
    kept_map = {old_idx: new_idx for new_idx, old_idx in enumerate(kept_layers)}

    # Embed all calibration batches once on CPU
    t_states: List[torch.Tensor] = []
    s_states: List[torch.Tensor] = []
    masks_cpu: List[torch.Tensor] = []
    pos_ids_cpu: List[torch.Tensor] = []

    for enc in batches:
        inp_ids = enc["input_ids"]
        attn_m = enc["attention_mask"]
        h0 = teacher.model.embed_tokens(inp_ids).cpu()
        t_states.append(h0)
        s_states.append(h0.clone())
        masks_cpu.append(attn_m.cpu())
        pos_ids_cpu.append(torch.arange(inp_ids.shape[1], dtype=torch.long).unsqueeze(0))

    rotary_emb = teacher.model.rotary_emb.to(device)
    rel_errs: List[float] = []

    for old_idx in range(n_layers):
        t_layer = teacher.model.layers[old_idx].to(device)

        # Step 1: Advance teacher through old_idx
        t_next_states: List[torch.Tensor] = []
        for b_i in range(len(batches)):
            xt = t_states[b_i].to(device)
            am = masks_cpu[b_i].to(device)
            pids = pos_ids_cpu[b_i].to(device)
            pos_emb = rotary_emb(xt, pids)
            cmask = _build_causal_mask(teacher, xt, am)
            yt = t_layer(xt, attention_mask=cmask, position_embeddings=pos_emb)
            if isinstance(yt, tuple):
                yt = yt[0]
            t_next_states.append(yt.cpu())
        t_states = t_next_states
        t_layer.cpu()

        if old_idx not in kept_map:
            # Dropped layer: student state is NOT advanced; next kept layer's
            # residual-healing ridge objective will absorb this layer's delta!
            continue

        new_idx = kept_map[old_idx]
        k = intermediate_sizes[new_idx]
        s_layer = student.model.layers[new_idx].to(device)
        mlp = s_layer.mlp
        wg, wu, wd = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
        d_ff, d_model = wg.shape

        # Step 2: Run student attention on s_states -> s_mid, and collect post-attn norm inputs
        s_mids: List[torch.Tensor] = []
        h_sq_sum = torch.zeros(d_ff, dtype=torch.float64, device="cpu")

        for b_i in range(len(batches)):
            xs = s_states[b_i].to(device)
            am = masks_cpu[b_i].to(device)
            pids = pos_ids_cpu[b_i].to(device)
            pos_emb = rotary_emb(xs, pids)
            cmask = _build_causal_mask(student, xs, am)
            x_mid = _run_layer_attention(s_layer, xs, pos_emb, cmask)
            s_mids.append(x_mid.cpu())

            if method in ("wanda_struct", "seq_ridge"):
                u = s_layer.post_attention_layernorm(x_mid)
                h_full = F.silu(F.linear(u, wg)) * F.linear(u, wu)  # [B, L, d_ff]
                valid = am.bool()
                h_valid = h_full[valid].float()  # [N_tok, d_ff]
                h_sq_sum += h_valid.pow(2).sum(dim=0).cpu().double()

        # Step 3: Choose surviving/folded (wg_s, wu_s, wd_anchor)
        if method == "fold_ridge":
            wg_s, wu_s, wd_anchor = _kmeans_fold_swiglu(wg, wu, wd, k=k, n_iters=8, seed=seed)
        else:
            # Wanda structured importance: ||W_down[:, j]||_2 * ||H_j||_2
            w_norms = wd.float().norm(dim=0).cpu().double()
            scores = w_norms * torch.sqrt(h_sq_sum.clamp(min=1e-12))
            idx = torch.topk(scores, k).indices.sort().values.to(device)
            wg_s = wg[idx]
            wu_s = wu[idx]
            wd_anchor = wd[:, idx]

        # Step 4: For wanda_struct, no weight update; for seq_ridge / fold_ridge, solve Residual-Healing Ridge!
        if method == "wanda_struct":
            wd_new = wd_anchor
        else:
            # Accumulate Gram matrix G = H_S^T H_S [k, k] and cross-term C = Y_target^T H_S [d, k] in float64 on CPU
            G = torch.zeros((k, k), dtype=torch.float64, device="cpu")
            C = torch.zeros((d_model, k), dtype=torch.float64, device="cpu")
            y_norm_sq = 0.0

            for b_i in range(len(batches)):
                x_mid = s_mids[b_i].to(device)
                am = masks_cpu[b_i].to(device)
                valid = am.bool()
                u = s_layer.post_attention_layernorm(x_mid)
                hs = (F.silu(F.linear(u, wg_s)) * F.linear(u, wu_s))[valid].float().cpu().double()  # [N_tok, k]
                # Residual-healing target: X_teacher_{l+1} - X_student_mid
                yt_full = t_states[b_i][valid.cpu()].float().double()
                xm_full = s_mids[b_i][valid.cpu()].float().double()
                y_target = yt_full - xm_full  # [N_tok, d_model]

                G += hs.T @ hs
                C += y_target.T @ hs
                y_norm_sq += float((y_target.pow(2)).sum().item())

            # Trace-normalized scale-invariant regularization (per Neon High recommendation)
            trace_mean = float(torch.trace(G).item()) / max(k, 1)
            lam = ridge_alpha * max(trace_mean, 1e-8)

            A = G + lam * torch.eye(k, dtype=torch.float64)
            B_rhs = (C + lam * wd_anchor.float().cpu().double()).T  # [k, d_model]
            wd_hat_T = torch.linalg.solve(A, B_rhs)  # [k, d_model]
            wd_new = wd_hat_T.T.to(device=device, dtype=wd.dtype)

            # Compute relative reconstruction error for diagnostics
            W64 = wd_hat_T.T  # [d_model, k]
            recon_sq = y_norm_sq - 2.0 * float((C * W64).sum().item()) + float(((W64 @ G) * W64).sum().item())
            rel_err = (max(recon_sq, 0.0) / max(y_norm_sq, 1e-12)) ** 0.5
            rel_errs.append(rel_err)

        _replace_mlp_weights(mlp, wg_s, wu_s, wd_new)

        # Step 5: Propagate student states through the newly compressed MLP!
        s_next_states: List[torch.Tensor] = []
        for b_i in range(len(batches)):
            x_mid = s_mids[b_i].to(device)
            u = s_layer.post_attention_layernorm(x_mid)
            mlp_out = mlp(u)
            s_next_states.append((x_mid + mlp_out).cpu())
        s_states = s_next_states
        s_layer.cpu()

    rotary_emb.cpu()
    student.to(device).eval()
    elapsed = time.perf_counter() - t0
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    mean_err = sum(rel_errs) / len(rel_errs) if rel_errs else float("nan")
    return student, {"compress_time_s": elapsed, "mean_rel_recon_err": mean_err}


def heal_down_proj_kd(
    student: Qwen3ForCausalLM,
    teacher: Qwen3ForCausalLM,
    tokenizer,
    calib_texts: List[str],
    time_budget_s: float = 60.0,
    lr: float = 1e-4,
    batch_size: int = 8,
    device: str = "mps",
    lora_rank: int = 16,
) -> Tuple[Qwen3ForCausalLM, Dict[str, float]]:
    """
    Time-boxed lightweight LoRA Logit-KL Distillation baseline on identical calibration data.
    Attaches rank-r LoRA adapters to every MLP down_proj, trains with KL(teacher || student)
    on next-token logits for `time_budget_s` seconds, and merges adapters back into dense
    down_proj weights so the final model remains 100% stock Qwen3ForCausalLM.
    """
    t0 = time.perf_counter()
    student.cpu()
    teacher.to(device).eval()

    # Precompute teacher logits on calibration batches using left-padding so the final
    # 8 positions are always real (non-pad) tokens even on variable-length batches.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    batches = []
    for i in range(0, len(calib_texts), batch_size):
        batches.append(
            tokenizer(
                calib_texts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
        )
    teacher_logits_list: List[torch.Tensor] = []
    with torch.no_grad():
        for enc in batches:
            inp = {k: v.to(device) for k, v in enc.items()}
            # Match logits on the final non-pad decision token + last 8 tokens to keep memory small
            out = teacher(**inp).logits[:, -8:, :].float().cpu()
            teacher_logits_list.append(out)
    teacher.cpu()
    if device == "mps":
        torch.mps.empty_cache()
    student.to(device)

    # Freeze all student weights and attach lightweight trainable LoRA A/B pairs to MLP down_proj
    for p in student.parameters():
        p.requires_grad_(False)

    lora_params: List[nn.Parameter] = []
    adapters: List[Tuple[nn.Linear, nn.Parameter, nn.Parameter, float]] = []
    hooks = []
    scale = 2.0  # alpha / r

    for layer in student.model.layers:
        down = layer.mlp.down_proj
        d_out, d_in = down.weight.shape
        r = min(lora_rank, d_in, d_out)
        A = nn.Parameter(torch.randn(r, d_in, device=device, dtype=torch.float32) * (1.0 / (d_in ** 0.5)))
        B = nn.Parameter(torch.zeros(d_out, r, device=device, dtype=torch.float32))
        lora_params.extend([A, B])
        adapters.append((down, A, B, scale))

        def _make_hook(a_p, b_p, sc):
            def _hook(_mod, inp, out):
                x = inp[0].float()
                delta = F.linear(F.linear(x, a_p), b_p) * sc
                return out + delta.to(out.dtype)
            return _hook

        hooks.append(down.register_forward_hook(_make_hook(A, B, scale)))

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    student.train()

    steps = 0
    last_loss = float("nan")
    b_idx = 0
    while (time.perf_counter() - t0) < time_budget_s:
        enc = batches[b_idx % len(batches)]
        t_log = teacher_logits_list[b_idx % len(batches)].to(device)
        b_idx += 1

        inp = {k: v.to(device) for k, v in enc.items()}
        s_log = student(**inp).logits[:, -8:, :].float()

        # Temperature-scaled KL divergence (T=2.0)
        T = 2.0
        log_p_s = F.log_softmax(s_log / T, dim=-1)
        p_t = F.softmax(t_log / T, dim=-1)
        loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        steps += 1
        last_loss = float(loss.item())

    # Remove hooks and merge LoRA weights directly into dense down_proj
    for h in hooks:
        h.remove()
    with torch.no_grad():
        for down, A, B, sc in adapters:
            down.weight.data.add_((B @ A).to(down.weight.dtype) * sc)

    student.eval()
    elapsed = time.perf_counter() - t0
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return student, {"heal_time_s": elapsed, "heal_steps": steps, "final_kl_loss": last_loss}
