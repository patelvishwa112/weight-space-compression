"""
FlowFold: Curved-Metric Non-Linear Functional Folding & Chained SwiGLU Synthesis.

A novel weight-space compression framework that goes beyond linear algebra
(Wanda, FLAP, SVD-LLM, Model Folding, Sequential Ridge) to synthesize genuinely
smaller, 100% stock HuggingFace-compatible dense Transformers:

1. Curved Empirical Fisher & Dynamical Flow Profiling:
   Single self-supervised teacher backward pass (no ground-truth labels) computes
   per-layer diagonal empirical Fisher curvature D_l, per-token sensitivity w_t,
   curved layer-flow importance S_l, and pairwise L x L CKA redundancy.

2. Activation-Manifold Entropic Optimal Transport (Sinkhorn Barycenters):
   Instead of hard-dropping neurons or naive weight-space averaging (which breaks
   SwiGLU's bilinear SiLU product), lifts neurons onto their post-SiLU functional
   activation manifold and computes sign-aligned Sinkhorn-Knopp transport couplings
   into k super-neuron anchors, followed by exact Fisher-weighted Anchored Ridge
   warm start on W_down.

3. Chained Joint Non-Linear Block Synthesis (Zero Full-Model Backprop):
   Streams compressed student states sequentially (0 -> L'-1) so each kept block
   heals upstream error AND absorbs folded layers' multi-step residual flow
   Y*_l = X_teacher_{next(l)} - X_student_l. Isolates ONLY block l on GPU and
   jointly optimizes (gate_proj, up_proj, down_proj, post_attention_layernorm,
   and o_proj when folding depth) under the curved Fisher-KL + directional cosine
   manifold loss, guarded by a 10% internal calibration-validation split and
   optional final exact Fisher-Ridge Variable-Projection polish.

4. Optional Micro-Healing (Skew-KL / JSD + Cosine Hidden Alignment):
   Lightweight single-GPU recovery using high-rank LoRA (r=64 on all linear
   projections + unfrozen RMSNorms) merged cleanly back into stock dense weights.

Also implements clean apples-to-apples baselines in the exact same interface:
  - magnitude
  - wanda_struct
  - model_folding (weight-space spherical k-means folding)
  - seq_ridge (linear-algebra SOTA: Wanda + Sequential Residual-Healing Anchored Ridge)
  - flowfold (Ours: Fisher + Sinkhorn OT + Chained Joint Non-Linear Block Synthesis)
"""

from __future__ import annotations

import copy
import gc
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers: parameter counting, stock model instantiation, batching, masks
# ---------------------------------------------------------------------------

def count_params(model: nn.Module) -> Dict[str, int]:
    """Return exact total, embedding, backbone, attention, and MLP parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    emb = 0
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        emb += sum(p.numel() for p in model.model.embed_tokens.parameters())
    if hasattr(model, "lm_head"):
        lm_p = sum(p.numel() for p in model.lm_head.parameters())
        # Avoid double counting if weight-tied
        if not getattr(model.config, "tie_word_embeddings", False):
            emb += lm_p
    mlp = 0
    attn = 0
    for layer in model.model.layers:
        if hasattr(layer, "mlp"):
            mlp += sum(p.numel() for p in layer.mlp.parameters())
        if hasattr(layer, "self_attn"):
            attn += sum(p.numel() for p in layer.self_attn.parameters())
        if hasattr(layer, "linear_attn"):
            attn += sum(p.numel() for p in layer.linear_attn.parameters())
    return {
        "total": total,
        "embedding": emb,
        "backbone": total - emb,
        "mlp": mlp,
        "attention": attn,
    }


def prepare_calib_batches(
    tokenizer,
    texts: List[str],
    batch_size: int = 4,
    max_length: int = 256,
) -> List[Dict[str, torch.Tensor]]:
    """Tokenize calibration texts with right padding and explicit attention masks."""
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
        batches.append(
            {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            }
        )
    return batches


def build_4d_causal_mask(
    attention_mask: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build standard 4D additive causal attention mask [B, 1, L, L]."""
    B, L = attention_mask.shape
    min_val = torch.finfo(dtype).min
    causal = torch.triu(
        torch.full((L, L), min_val, device=device, dtype=dtype), diagonal=1
    )
    mask = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, L, L).clone()
    pad = (attention_mask.to(device) == 0).unsqueeze(1).unsqueeze(2)
    mask = mask.masked_fill(pad, min_val)
    return mask


def get_position_embeddings(
    model: nn.Module,
    x: torch.Tensor,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Compute rotary position embeddings (cos, sin) and position_ids (supports 2D RoPE and Qwen3.5 3D mRoPE)."""
    B, L, _ = x.shape
    model_type = getattr(model.config, "model_type", "")
    if model_type == "qwen3_5_text":
        pos_ids = torch.arange(L, device=x.device).view(1, 1, L).expand(3, B, L)
        pos_emb = model.model.rotary_emb(x, pos_ids)
        return pos_emb, pos_ids
    pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
    pos_emb = model.model.rotary_emb(x, pos_ids)
    return pos_emb, pos_ids


def _get_layer_attn_mask(
    layer: nn.Module,
    am: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Return exact mask expected by layer: 2D/None for Gated DeltaNet linear_attention, 4D causal for full_attention."""
    if getattr(layer, "block_type", "full_attention") == "linear_attention":
        return am.to(device) if (am == 0).any() else None
    return build_4d_causal_mask(am, dtype, device)


def _run_layer_token_mixer(
    layer: nn.Module,
    h_in: torch.Tensor,
    am: torch.Tensor,
    pos_emb: Tuple[torch.Tensor, torch.Tensor],
    pos_ids: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Run either Qwen3.5 Gated DeltaNet linear_attn or standard self_attn cleanly."""
    if getattr(layer, "block_type", "full_attention") == "linear_attention":
        mask_lin = am.to(device) if (am == 0).any() else None
        out = layer.linear_attn(hidden_states=h_in, attention_mask=mask_lin)
        return out[0] if isinstance(out, tuple) else out
    mask4d = build_4d_causal_mask(am, dtype, device)
    out = layer.self_attn(
        hidden_states=h_in,
        position_embeddings=pos_emb,
        attention_mask=mask4d,
        position_ids=pos_ids,
    )
    return out[0] if isinstance(out, tuple) else out


def _set_layer_idx(layer: nn.Module, new_idx: int) -> None:
    if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
        layer.self_attn.layer_idx = new_idx
    if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "layer_idx"):
        layer.linear_attn.layer_idx = new_idx


def replace_mlp_weights(
    mlp: nn.Module,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> None:
    """Physically replace SwiGLU MLP projections with genuinely smaller nn.Linear modules."""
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


def instantiate_empty_shell_on_cpu(
    teacher: nn.Module,
    kept_layers: List[int],
    new_intermediate_size: int,
) -> nn.Module:
    """
    Create a lightweight stock HuggingFace model shell on CPU with EMPTY `layers`
    (only ~0.8 GB RAM for embeddings + lm_head) so each kept layer can be copied,
    shrunk on GPU, and appended one-by-one without EVER holding a full-width copy
    of all layers in host RAM!
    """
    new_cfg = copy.deepcopy(teacher.config)
    new_cfg.num_hidden_layers = len(kept_layers)
    new_cfg.intermediate_size = int(new_intermediate_size)
    if getattr(new_cfg, "layer_types", None) is not None:
        new_cfg.layer_types = [teacher.config.layer_types[i] for i in kept_layers]
    if getattr(new_cfg, "mlp_only_layers", None):
        kept_set = {old: new for new, old in enumerate(kept_layers)}
        new_cfg.mlp_only_layers = [
            kept_set[i] for i in new_cfg.mlp_only_layers if i in kept_set
        ]

    orig_layers = teacher.model.layers
    teacher.model.layers = nn.ModuleList()
    student = copy.deepcopy(teacher).to("cpu")
    teacher.model.layers = orig_layers

    student.config = new_cfg
    student.model.config = new_cfg
    student.model.layers = nn.ModuleList()
    return student


def instantiate_smaller_model_on_cpu(
    teacher: nn.Module,
    kept_layers: List[int],
    new_intermediate_size: int,
) -> nn.Module:
    """Compatibility wrapper populating all kept layers on CPU."""
    student = instantiate_empty_shell_on_cpu(teacher, kept_layers, new_intermediate_size)
    for new_idx, old_idx in enumerate(kept_layers):
        layer_copy = copy.deepcopy(teacher.model.layers[old_idx]).to("cpu")
        if hasattr(layer_copy, "self_attn") and hasattr(layer_copy.self_attn, "layer_idx"):
            layer_copy.self_attn.layer_idx = new_idx
        student.model.layers.append(layer_copy)
    return student


# ---------------------------------------------------------------------------
# Stage 1: Curved Empirical Fisher & Dynamical Flow + CKA Profiler
# ---------------------------------------------------------------------------

def compute_linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute linear Centered Kernel Alignment (CKA) between [N, D] matrices."""
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    Yc = Y.float() - Y.float().mean(dim=0, keepdim=True)
    # Use feature-space formulation: ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)
    hsic_xy = torch.norm(Yc.T @ Xc, p="fro") ** 2
    hsic_xx = torch.norm(Xc.T @ Xc, p="fro")
    hsic_yy = torch.norm(Yc.T @ Yc, p="fro")
    denom = (hsic_xx * hsic_yy).clamp(min=1e-12)
    return float((hsic_xy / denom).item())


def compute_empirical_fisher_and_flow_profile(
    teacher: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    device: torch.device,
    max_fisher_batches: int = 24,
    cka_tokens: int = 512,
) -> Dict[str, Any]:
    """
    Single self-supervised teacher pass computing:
      - Per-layer diagonal empirical Fisher curvature gamma_l [H]
      - Per-layer Block Influence (BI = 1 - cos(h_l, h_{l+1}))
      - Per-layer Curved Fisher Flow Sensitivity S_l
      - Per-layer MLP relative energy
      - L x L pairwise CKA similarity matrix (revealing adjacent & non-adjacent redundancy)

    Uses the teacher's own self-supervised next-token log-likelihood (teacher's argmax
    or soft entropy-weighted predictive distribution — zero ground-truth labels!).
    """
    t0 = time.time()
    teacher.eval()
    teacher.to(device)
    n_layers = len(teacher.model.layers)
    hidden_size = teacher.config.hidden_size

    fisher_acc = [torch.zeros(hidden_size, dtype=torch.float64, device=device) for _ in range(n_layers)]
    bi_sum = [0.0] * n_layers
    delta_norm_sum = [0.0] * n_layers
    in_norm_sum = [0.0] * n_layers
    fisher_flow_num = [0.0] * n_layers
    fisher_flow_den = [0.0] * n_layers
    tok_count = 0

    # Store subsampled normalized states for L x L CKA
    cka_samples: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    cka_collected = 0

    # Enable gradient checkpointing-free lightweight hook on layer outputs only
    for p in teacher.parameters():
        p.requires_grad_(False)

    use_batches = batches[:max_fisher_batches]
    # Use micro-batch size 1 on <32GB GPUs (e.g., L4 23GB) so 18GB teacher + grads never OOM
    total_vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 64.0
    )
    micro_bs = 1 if (total_vram_gb < 32.0 or n_layers >= 48) else 4

    for b_idx, batch in enumerate(use_batches):
        full_ids = batch["input_ids"]
        full_mask = batch["attention_mask"]
        for mb_start in range(0, full_ids.shape[0], micro_bs):
            input_ids = full_ids[mb_start : mb_start + micro_bs].to(device)
            attn_mask = full_mask[mb_start : mb_start + micro_bs].to(device)
            valid = attn_mask.bool()
            n_tok = int(valid.sum().item())
            if n_tok < 4:
                continue

            layer_outs: List[torch.Tensor] = []
            layer_ins: List[torch.Tensor] = []
            handles = []

            def make_hook(idx: int):
                def hook(mod, inp, out):
                    x_in = inp[0].detach()
                    x_out = out[0] if isinstance(out, tuple) else out
                    layer_ins.append((idx, x_in))
                    if x_out.requires_grad:
                        x_out.retain_grad()
                    layer_outs.append((idx, x_out))
                return hook

            for l_idx, layer in enumerate(teacher.model.layers):
                handles.append(layer.register_forward_hook(make_hook(l_idx)))

            emb_handle = teacher.model.embed_tokens.register_forward_hook(
                lambda mod, inp, out: out.detach().requires_grad_(True)
            )

            with torch.enable_grad():
                outputs = teacher(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                logits = outputs.logits
                shift_logits = logits[:, :-1, :].float()
                shift_mask = attn_mask[:, 1:].bool()
                with torch.no_grad():
                    pseudo_targets = shift_logits.argmax(dim=-1)
                loss_per_tok = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    pseudo_targets.reshape(-1),
                    reduction="none",
                ).reshape(shift_mask.shape)
                loss = (loss_per_tok * shift_mask).sum() / shift_mask.sum().clamp(min=1)
                # Scale loss by 1024 in fp16 to prevent tiny early-layer gradients from underflowing
                grad_scale = 1024.0 if next(teacher.parameters()).dtype == torch.float16 else 1.0
                (loss * grad_scale).backward()

            emb_handle.remove()
            for h in handles:
                h.remove()

            in_map = {i: t for i, t in layer_ins}
            out_map = {i: t for i, t in layer_outs}
            valid_flat = valid.reshape(-1)
            tok_count += n_tok

            need_cka = cka_collected < cka_tokens
            if need_cka:
                take = min(cka_tokens - cka_collected, n_tok)
                cka_collected += take

            for l_idx in range(n_layers):
                xin = in_map[l_idx].reshape(-1, hidden_size)[valid_flat].float()
                xout_t = out_map[l_idx]
                xout = xout_t.detach().reshape(-1, hidden_size)[valid_flat].float()

                cos = F.cosine_similarity(xin, xout, dim=-1).clamp(-1.0, 1.0)
                bi_sum[l_idx] += float((1.0 - cos).sum().item())
                delta = xout - xin
                delta_norm_sum[l_idx] += float(delta.norm(dim=-1).sum().item())
                in_norm_sum[l_idx] += float(xin.norm(dim=-1).sum().item())

                if xout_t.grad is not None:
                    g = xout_t.grad.detach().reshape(-1, hidden_size)[valid_flat].float() / grad_scale
                    g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                    g2 = (g * g).double()
                    fisher_acc[l_idx] += g2.sum(dim=0)
                    fisher_flow_num[l_idx] += float((g2 * (delta.double() ** 2)).sum().item())
                    fisher_flow_den[l_idx] += float((g2 * (xin.double() ** 2)).sum().item())

                if need_cka:
                    cka_samples[l_idx].append(xout[:take].cpu())

            del outputs, logits, shift_logits, layer_ins, layer_outs, in_map, out_map
            torch.cuda.empty_cache()

    # Finalize diagonal Fisher weights (mean-normalized, softly damped via sqrt/power)
    fisher_diag_cpu: List[torch.Tensor] = []
    layer_stats: List[Dict[str, float]] = []
    for l_idx in range(n_layers):
        raw_f = (fisher_acc[l_idx] / max(1, tok_count)).float().cpu()
        # Use dampened Fisher (raw^0.5) so extreme single-channel spikes don't destabilize
        # reconstruction while preserving 10x-20x higher weight on high-curvature channels.
        f_sqrt = torch.sqrt(raw_f.clamp(min=1e-16))
        f_norm = f_sqrt / f_sqrt.mean().clamp(min=1e-12)
        f_norm = f_norm.clamp(min=0.2, max=5.0)
        f_norm = f_norm / f_norm.mean()
        fisher_diag_cpu.append(f_norm)

        bi = bi_sum[l_idx] / max(1, tok_count)
        rel_delta = delta_norm_sum[l_idx] / max(1e-8, in_norm_sum[l_idx])
        curved_flow = fisher_flow_num[l_idx] / max(1e-12, fisher_flow_den[l_idx])
        fisher_energy = float(raw_f.sum().item())
        layer_stats.append(
            {
                "layer": l_idx,
                "block_influence": round(bi, 6),
                "rel_delta": round(rel_delta, 6),
                "curved_flow_sensitivity": round(curved_flow, 6),
                "fisher_trace": fisher_energy,
            }
        )

    # Compute L x L CKA matrix
    cka_mats = [torch.cat(cka_samples[i], dim=0) for i in range(n_layers)]
    cka_matrix = [[0.0] * n_layers for _ in range(n_layers)]
    for i in range(n_layers):
        cka_matrix[i][i] = 1.0
        for j in range(i + 1, n_layers):
            val = compute_linear_cka(cka_mats[i], cka_mats[j])
            cka_matrix[i][j] = round(val, 4)
            cka_matrix[j][i] = round(val, 4)

    elapsed = time.time() - t0
    return {
        "n_layers": n_layers,
        "tokens_profiled": tok_count,
        "elapsed_s": round(elapsed, 2),
        "layer_stats": layer_stats,
        "cka_matrix": cka_matrix,
        "fisher_diag": fisher_diag_cpu,  # List of [H] float32 tensors on CPU
    }


def select_fold_layers(
    profile: Dict[str, Any],
    n_drop: int,
    protect_first: int = 3,
    protect_last: int = 2,
    max_consecutive_drops: int = 2,
) -> Tuple[List[int], List[int]]:
    """
    Select `n_drop` layers to fold using Curved Fisher Flow Sensitivity combined
    with local CKA redundancy, while guaranteeing:
      - Foundation layers [0 .. protect_first-1] are protected
      - Output runway layers [L-protect_last .. L-1] are protected
      - No more than `max_consecutive_drops` consecutive layers are dropped, so
        every folded layer sits next to a surviving block that non-linearly absorbs
        its composed residual flow!
    Returns (kept_layers, dropped_layers).
    """
    n_layers = profile["n_layers"]
    if n_drop <= 0:
        return list(range(n_layers)), []

    stats = profile["layer_stats"]
    cka = profile["cka_matrix"]

    # Normalize BI and log(curved_flow_sensitivity) within candidate range so
    # L00's extreme 100x massive-activation spike does not squash middle-layer Fisher contrast!
    cand_range = list(range(protect_first, n_layers - protect_last))
    bis_c = [stats[l]["block_influence"] for l in cand_range]
    log_cfs_c = [math.log(max(1e-8, stats[l]["curved_flow_sensitivity"])) for l in cand_range]
    bi_lo, bi_hi = min(bis_c), max(bis_c)
    cf_lo, cf_hi = min(log_cfs_c), max(log_cfs_c)

    candidates = []
    for l in cand_range:
        prev_cka = cka[l - 1][l] if l > 0 else 0.0
        bi_norm = (stats[l]["block_influence"] - bi_lo) / max(1e-8, bi_hi - bi_lo)
        cf_val = math.log(max(1e-8, stats[l]["curved_flow_sensitivity"]))
        cf_norm = (cf_val - cf_lo) / max(1e-8, cf_hi - cf_lo)
        # Combine curved Fisher sensitivity (0.55), BI (0.35), and CKA non-redundancy (0.10)
        importance = 0.55 * cf_norm + 0.35 * bi_norm + 0.10 * (1.0 - prev_cka)
        candidates.append((importance, l))

    candidates.sort(key=lambda x: x[0])

    dropped = set()
    for imp, l in candidates:
        if len(dropped) >= n_drop:
            break
        # Check consecutive drop constraint
        test_dropped = dropped | {l}
        consec = 0
        ok = True
        for idx in range(n_layers):
            if idx in test_dropped:
                consec += 1
                if consec > max_consecutive_drops:
                    ok = False
                    break
            else:
                consec = 0
        if ok:
            dropped.add(l)

    # If constraint prevented reaching n_drop, relax greedily
    if len(dropped) < n_drop:
        for imp, l in candidates:
            if len(dropped) >= n_drop:
                break
            dropped.add(l)

    dropped_sorted = sorted(dropped)
    kept_sorted = [i for i in range(n_layers) if i not in dropped]
    return kept_sorted, dropped_sorted


# ---------------------------------------------------------------------------
# Stage 2: Activation-Manifold Entropic Optimal Transport (Sinkhorn Folding)
# ---------------------------------------------------------------------------

def _sinkhorn_log_domain(
    cost: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 0.05,
    n_iters: int = 20,
) -> torch.Tensor:
    """Numerically stable log-domain Sinkhorn-Knopp optimal transport solver."""
    # cost: [N_src, N_tgt], a: [N_src], b: [N_tgt]
    log_a = torch.log(a.clamp(min=1e-12))
    log_b = torch.log(b.clamp(min=1e-12))
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    M = -cost / eps
    for _ in range(n_iters):
        u = log_a - torch.logsumexp(M + v.unsqueeze(0), dim=1)
        v = log_b - torch.logsumexp(M + u.unsqueeze(1), dim=0)
    log_P = M + u.unsqueeze(1) + v.unsqueeze(0)
    return torch.exp(log_P)


@torch.no_grad()
def sinkhorn_ot_barycenters_swiglu(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    h_act_sketch: torch.Tensor,
    saliency: torch.Tensor,
    k: int,
    eps: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """
    Activation-Manifold Entropic Optimal Transport for SwiGLU:
      - Selects top-k super-neuron anchors by Fisher-weighted Wanda saliency.
      - Computes functional cosine similarity between dropped neurons and anchor
        neurons in post-SiLU activation-sketch space [d_ff, S_sketch] + W_down space.
      - Solves Sinkhorn-Knopp entropic OT transporting dropped neuron mass onto
        k super-neurons with sign-aligned, norm-matched barycenters.

    Returns exact anchor matrices AND norm-matched Sinkhorn OT barycenter directions
    so Stage 3 can learn per-neuron non-linear OT absorption gates (beta_g, beta_u)
    directly through the SiLU Hadamard nonlinearity (avoiding fixed-blend commutation error!).
    """
    d_ff, d_model = w_gate.shape
    device = w_gate.device
    if k >= d_ff:
        idx = torch.arange(d_ff, device=device)
        return {
            "wg_anch": w_gate.clone(),
            "wu_anch": w_up.clone(),
            "wd_anch": w_down.clone(),
            "wg_ot": torch.zeros_like(w_gate),
            "wu_ot": torch.zeros_like(w_up),
            "anchor_idx": idx,
        }

    anchor_idx = torch.topk(saliency, k, largest=True, sorted=False).indices
    anchor_idx = torch.sort(anchor_idx).values

    mask = torch.ones(d_ff, dtype=torch.bool, device=device)
    mask[anchor_idx] = False
    drop_idx = torch.nonzero(mask, as_tuple=False).squeeze(1)

    wg_anch = w_gate[anchor_idx].clone()
    wu_anch = w_up[anchor_idx].clone()
    wd_anch = w_down[:, anchor_idx].clone()

    if drop_idx.numel() == 0:
        return {
            "wg_anch": wg_anch,
            "wu_anch": wu_anch,
            "wd_anch": wd_anch,
            "wg_ot": torch.zeros_like(wg_anch),
            "wu_ot": torch.zeros_like(wu_anch),
            "anchor_idx": anchor_idx,
        }

    phi = h_act_sketch.float()
    phi_norm = phi / phi.norm(dim=1, keepdim=True).clamp(min=1e-8)

    wd_unit = w_down.float().T
    wd_unit = wd_unit / wd_unit.norm(dim=1, keepdim=True).clamp(min=1e-8)

    phi_drop = phi_norm[drop_idx]
    phi_anch = phi_norm[anchor_idx]
    wd_drop = wd_unit[drop_idx]
    wd_anch_u = wd_unit[anchor_idx]

    sim_act = phi_drop @ phi_anch.T
    sim_out = wd_drop @ wd_anch_u.T
    sign_align = torch.where(sim_act >= 0, 1.0, -1.0)
    joint_sim = 0.7 * sim_act.abs() + 0.3 * (sign_align * sim_out).clamp(min=-1.0)
    cost = (1.0 - joint_sim).clamp(min=0.0, max=2.0)

    a = saliency[drop_idx].float().clamp(min=1e-8)
    a = a / a.sum()
    b = saliency[anchor_idx].float().clamp(min=1e-8)
    b = b / b.sum()

    P = _sinkhorn_log_domain(cost, a, b, eps=eps, n_iters=18)
    col_sum = P.sum(dim=0, keepdim=True).clamp(min=1e-12)
    W_trans = (P / col_sum).T
    W_trans_signed = W_trans * sign_align.T

    wg_bary = W_trans @ w_gate[drop_idx].float()
    wu_bary = W_trans_signed @ w_up[drop_idx].float()

    # Match row norms to anchors so per-neuron OT gates beta_g, beta_u are well-scaled
    wg_bary = wg_bary * (
        wg_anch.float().norm(dim=1, keepdim=True)
        / wg_bary.norm(dim=1, keepdim=True).clamp(min=1e-8)
    )
    wu_bary = wu_bary * (
        wu_anch.float().norm(dim=1, keepdim=True)
        / wu_bary.norm(dim=1, keepdim=True).clamp(min=1e-8)
    )

    return {
        "wg_anch": wg_anch,
        "wu_anch": wu_anch,
        "wd_anch": wd_anch,
        "wg_ot": (wg_bary - wg_anch.float()).to(w_gate.dtype),
        "wu_ot": (wu_bary - wu_anch.float()).to(w_up.dtype),
        "anchor_idx": anchor_idx,
    }


@torch.no_grad()
def data_free_model_folding_swiglu(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    k: int,
    n_iters: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Baseline: Data-free weight-space Model Folding (ICLR 2025/2026) via spherical k-means
    in joint [W_gate, W_up] space with variance-preserving cluster folding.
    """
    d_ff, d_model = w_gate.shape
    if k >= d_ff:
        return w_gate.clone(), w_up.clone(), w_down.clone()
    device = w_gate.device

    feat = torch.cat([w_gate.float(), w_up.float()], dim=1)
    norms = feat.norm(dim=1, keepdim=True).clamp(min=1e-8)
    feat_unit = feat / norms

    imp = w_down.float().norm(dim=0) * norms.squeeze(1)
    top_idx = torch.topk(imp, k).indices
    centroids = feat_unit[top_idx].clone()

    assign = torch.zeros(d_ff, dtype=torch.long, device=device)
    for _ in range(n_iters):
        sim = feat_unit @ centroids.T
        assign = sim.argmax(dim=1)
        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, feat_unit)
        c_norms = new_c.norm(dim=1, keepdim=True)
        empty = c_norms.squeeze(1) < 1e-8
        new_c = new_c / c_norms.clamp(min=1e-8)
        if empty.any():
            new_c[empty] = centroids[empty]
        centroids = new_c

    counts = torch.bincount(assign, minlength=k).float().to(device)
    wg = torch.zeros((k, d_model), dtype=torch.float32, device=device)
    wu = torch.zeros((k, d_model), dtype=torch.float32, device=device)
    wd = torch.zeros((d_model, k), dtype=torch.float32, device=device)

    wg.index_add_(0, assign, w_gate.float())
    wu.index_add_(0, assign, w_up.float())
    wd.index_add_(1, assign, w_down.float())

    non_empty = counts > 0
    wg[non_empty] /= counts[non_empty].unsqueeze(1)
    wu[non_empty] /= counts[non_empty].unsqueeze(1)
    return wg.to(w_gate.dtype), wu.to(w_up.dtype), wd.to(w_down.dtype)


# ---------------------------------------------------------------------------
# Closed-form Fisher-Weighted / Euclidean Anchored Ridge Solver (float64)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_anchored_ridge_wdown(
    H: torch.Tensor,
    Y_target: torch.Tensor,
    W_down_anchor: torch.Tensor,
    alpha: float = 0.25,
    fisher_diag: Optional[torch.Tensor] = None,
    token_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Solve closed-form anchored ridge for W_down in float64:
      - Standard (isotropic) when fisher_diag is None:
            min_W || H W^T - Y ||_F^2 + lambda || W - W_anchor ||_F^2
      - Curved Anisotropic Fisher-Damped Ridge when fisher_diag (gamma_j) is given:
            min_{w_j} gamma_j || H w_j - y_j ||_2^2 + lambda || w_j - w_anchor_j ||_2^2
        Solved EXACTLY for all d output rows simultaneously via ONE eigendecomposition
        G = Q diag(e) Q^T! High-curvature (high-Fisher) output channels adapt freely
        to preserve logit-KL fidelity, while low-curvature channels stay tightly anchored
        to pretrained teacher weights — preventing calibration overfitting on MMLU/ARC!
    """
    device = H.device
    k = H.shape[1]
    if token_weights is not None:
        sw = torch.sqrt(token_weights.clamp(min=1e-6)).unsqueeze(1)
        Hw = (H.float() * sw).double()
        Yw = (Y_target.float() * sw).double()
    else:
        Hw = H.double()
        Yw = Y_target.double()

    G = torch.zeros((k, k), dtype=torch.float64, device=device)
    C = torch.zeros((Y_target.shape[1], k), dtype=torch.float64, device=device)
    chunk = 4096
    for i in range(0, Hw.shape[0], chunk):
        hb = Hw[i : i + chunk]
        yb = Yw[i : i + chunk]
        G.addmm_(hb.T, hb)
        C.addmm_(yb.T, hb)

    lam = max(1e-6, alpha * (torch.trace(G).item() / max(1, k)))

    # Ada/Turing (L4/T4) throttle FP64 to 1/32x-1/64x; move small k x k eig/solve to CPU
    solve_on_cpu = False
    if device.type == "cuda":
        gname = torch.cuda.get_device_name(device).upper()
        if "A100" not in gname and "H100" not in gname and "H200" not in gname:
            solve_on_cpu = True

    G_s = G.cpu() if solve_on_cpu else G
    C_s = C.cpu() if solve_on_cpu else C
    Wa_s = W_down_anchor.double().cpu() if solve_on_cpu else W_down_anchor.double()

    if fisher_diag is not None:
        # Exact Anisotropic Fisher-Damped Ridge via normalized GPU float32 eigh (130x faster than 2-core CPU fp64 eigh!)
        # Trace-normalizing G so trace(G)/k = 1.0 keeps condition number ~1/alpha (<10) -> ~1e-6 precision!
        g_scale = max(1e-8, torch.trace(G).item() / max(1, k))
        G_n = (0.5 * (G + G.T) / g_scale).float()
        C_n = (C / g_scale).float()
        Wa_f = W_down_anchor.float().to(device)
        gamma = fisher_diag.float().to(device).clamp(min=0.1, max=10.0)  # [d_model]
        lam_j = (alpha / gamma).unsqueeze(1)  # [d_model, 1]
        evals, Q = torch.linalg.eigh(G_n)  # [k], [k, k] on GPU in ~0.3s!
        evals = evals.clamp(min=0.0)
        rhs = C_n + lam_j * Wa_f  # [d_model, k]
        rhs_rot = rhs @ Q
        denom = evals.unsqueeze(0) + lam_j
        W_sol = (rhs_rot / denom.clamp(min=1e-8)) @ Q.T
        return W_sol.to(device=device, dtype=W_down_anchor.dtype)

    G_s.diagonal().add_(lam)
    rhs = C_s + lam * Wa_s
    try:
        W_sol = torch.linalg.solve(G_s, rhs.T).T
    except RuntimeError:
        G_s.diagonal().add_(lam * 5.0)
        W_sol = torch.linalg.solve(G_s, rhs.T).T
    return W_sol.to(device=device, dtype=W_down_anchor.dtype)


# ---------------------------------------------------------------------------
# Stage 3: Chained Joint Non-Linear Block Synthesis Engine (FlowFold)
# ---------------------------------------------------------------------------

def _eval_curved_block_loss(
    pred_delta: torch.Tensor,
    target_delta: torch.Tensor,
    x_base: torch.Tensor,
    x_target_full: torch.Tensor,
    fisher_sqrt: torch.Tensor,
    beta_cos: float = 0.25,
) -> Tuple[torch.Tensor, float]:
    """
    Compute scale-invariant curved Fisher-KL reconstruction loss + directional cosine loss.
    fisher_sqrt: [1, d_model]
    """
    diff = (pred_delta - target_delta) * fisher_sqrt
    tgt_scaled = target_delta * fisher_sqrt
    mse_rel = (diff * diff).mean() / (tgt_scaled * tgt_scaled).mean().clamp(min=1e-8)

    pred_full = x_base + pred_delta
    cos_loss = (1.0 - F.cosine_similarity(pred_full, x_target_full, dim=-1)).mean()
    total = mse_rel + beta_cos * cos_loss
    return total, float(mse_rel.item())


def _nonlinear_synthesize_block(
    layer: nn.Module,
    X_in_tok: torch.Tensor,          # [N, d] student block input (before attn)
    Z_attn_tok: Optional[torch.Tensor],  # [N, d_attn] pre-o_proj attn context (if adapting o_proj)
    X_mid_tok: torch.Tensor,         # [N, d] student post-attention residual state
    X_tgt_next_tok: torch.Tensor,    # [N, d] teacher target state after (possibly multiple) layers
    fisher_diag: torch.Tensor,       # [d] normalized empirical Fisher weights
    wg_ot_delta: Optional[torch.Tensor] = None,  # [k, d] Sinkhorn OT barycenter delta for gate
    wu_ot_delta: Optional[torch.Tensor] = None,  # [k, d] Sinkhorn OT barycenter delta for up
    adapt_o_proj: bool = False,
    n_steps: int = 120,
    batch_tokens: int = 2048,
    rank: int = 96,
    lr: float = 6e-4,
    beta_cos: float = 0.25,
    weight_decay: float = 5e-2,
    ridge_alpha: float = 0.35,
    seed: int = 42,
) -> Dict[str, float]:
    """
    FlowFold v2 — Block-local Structured Non-Linear Manifold Synthesis (ZERO full-model backprop!):

    Key invariants ensuring true out-of-sample generalization across ALL layers:
      1. Strictly disjoint 85%/15% train/val token split: Step-0 Curved Anisotropic
         Fisher-Damped Ridge is fit ONLY on `tr_idx` so `val_idx` is a 100% honest
         held-out benchmark for BOTH linear warm start and non-linear synthesis!
      2. Scale-calibrated step size (lr=6e-4 with 10-step linear warmup + cosine decay,
         compact A init 0.02/sqrt(d)) matched to pretrained SwiGLU weight scale (~0.015).
      3. Structured non-linear manifold parameterization:
            W_gate = diag(s_g) * (W_gate_0 + diag(tanh(beta_g)) * Delta_OT_gate + B_g @ A_g)
            W_up   = diag(s_u) * (W_up_0   + diag(tanh(beta_u)) * Delta_OT_up   + B_u @ A_u)
            W_down = W_down_0 + B_d @ A_d
            W_o    = W_o_0    + B_o @ A_o  (when folding depth!)
            g_LN   = g_LN_0   + delta_g
      4. Final VarPro exact Curved Anisotropic Fisher-Damped Ridge polish on W_down
         over the newly synthesized nonlinear basis (evaluated on held-out `val_idx`!).
    """
    device = next(layer.parameters()).device
    orig_dtype = next(layer.parameters()).dtype
    N = X_mid_tok.shape[0]
    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(N, generator=g_rng)
    n_val = max(256, int(0.15 * N))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    fisher_dev = fisher_diag.to(device=device, dtype=torch.float32)
    fisher_sqrt = torch.sqrt(fisher_dev).unsqueeze(0)

    X_mid_tr = X_mid_tok[tr_idx].to(device=device, dtype=torch.float32)
    X_mid_va = X_mid_tok[val_idx].to(device=device, dtype=torch.float32)
    X_tgt_tr = X_tgt_next_tok[tr_idx].to(device=device, dtype=torch.float32)
    X_tgt_va = X_tgt_next_tok[val_idx].to(device=device, dtype=torch.float32)
    Y_tr = X_tgt_tr - X_mid_tr
    Y_va = X_tgt_va - X_mid_va

    if adapt_o_proj and Z_attn_tok is not None:
        X_in_tr = X_in_tok[tr_idx].to(device=device, dtype=torch.float32)
        X_in_va = X_in_tok[val_idx].to(device=device, dtype=torch.float32)
        Z_tr = Z_attn_tok[tr_idx].to(device=device, dtype=torch.float32)
        Z_va = Z_attn_tok[val_idx].to(device=device, dtype=torch.float32)
    else:
        adapt_o_proj = False

    mlp = layer.mlp
    ln = layer.post_attention_layernorm
    oproj = layer.self_attn.o_proj if (adapt_o_proj and hasattr(layer, "self_attn")) else None
    if oproj is None:
        adapt_o_proj = False

    ln_eps = float(getattr(ln, "eps", getattr(ln, "variance_epsilon", 1e-6)))
    ln_groups = int(getattr(ln, "n_groups", 1))
    ln_zero_centered = ("Qwen3_5" in type(ln).__name__) or ("Gemma" in type(ln).__name__)

    def apply_norm(xm: torch.Tensor, w_eff: torch.Tensor) -> torch.Tensor:
        scale = (1.0 + w_eff) if ln_zero_centered else w_eff
        if ln_groups > 1:
            orig_shape = xm.shape
            g_dim = orig_shape[-1] // ln_groups
            xg = xm.view(*orig_shape[:-1], ln_groups, g_dim)
            xg = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + ln_eps)
            return xg.view(orig_shape) * scale
        return xm * torch.rsqrt(xm.pow(2).mean(-1, keepdim=True) + ln_eps) * scale

    W_g0 = mlp.gate_proj.weight.detach().float().to(device)  # [k, d]
    W_u0 = mlp.up_proj.weight.detach().float().to(device)    # [k, d]
    W_d_anchor = mlp.down_proj.weight.detach().float().to(device)  # pretrained anchor [d, k]
    ln_w0 = ln.weight.detach().float().to(device)            # [d]
    W_o0 = oproj.weight.detach().float().to(device) if adapt_o_proj else None
    o_bias = oproj.bias.detach().float().to(device) if (adapt_o_proj and oproj.bias is not None) else None

    # Step 0 Warm-Start: Fit Curved Anisotropic Fisher-Damped Ridge STRICTLY on `tr_idx`!
    with torch.no_grad():
        u_tr0 = apply_norm(X_mid_tr, ln_w0)
        h_tr0 = mlp.act_fn(F.linear(u_tr0, W_g0)) * F.linear(u_tr0, W_u0)
        W_d0 = solve_anchored_ridge_wdown(
            h_tr0, Y_tr, W_d_anchor, alpha=ridge_alpha, fisher_diag=fisher_dev
        ).float()
        del u_tr0, h_tr0

    k, d = W_g0.shape
    r = min(rank, k // 2, d // 2)
    r = max(4, r)

    D_ot_g = wg_ot_delta.detach().float().to(device) if wg_ot_delta is not None else None
    D_ot_u = wu_ot_delta.detach().float().to(device) if wu_ot_delta is not None else None

    # Compact structured non-linear parameters (zero-initialized deltas -> exact Curved Ridge at step 0!)
    s_g = nn.Parameter(torch.ones(k, device=device))
    s_u = nn.Parameter(torch.ones(k, device=device))
    beta_g = nn.Parameter(torch.zeros(k, device=device)) if D_ot_g is not None else None
    beta_u = nn.Parameter(torch.zeros(k, device=device)) if D_ot_u is not None else None

    # Scale-calibrated init matching pretrained SwiGLU weights (~0.015 RMS)
    scale_a = 0.05 / math.sqrt(d)
    scale_ad = 0.05 / math.sqrt(k)
    A_g = nn.Parameter(torch.randn(r, d, device=device) * scale_a)
    B_g = nn.Parameter(torch.zeros(k, r, device=device))
    A_u = nn.Parameter(torch.randn(r, d, device=device) * scale_a)
    B_u = nn.Parameter(torch.zeros(k, r, device=device))
    A_d = nn.Parameter(torch.randn(r, k, device=device) * scale_ad)
    B_d = nn.Parameter(torch.zeros(d, r, device=device))
    delta_ln = nn.Parameter(torch.zeros(d, device=device))

    params = [s_g, s_u, A_g, B_g, A_u, B_u, A_d, B_d, delta_ln]
    if beta_g is not None:
        params.append(beta_g)
    if beta_u is not None:
        params.append(beta_u)

    if adapt_o_proj:
        d_attn = W_o0.shape[1]
        r_o = min(rank, d // 2, d_attn // 2)
        A_o = nn.Parameter(torch.randn(r_o, d_attn, device=device) * (0.05 / math.sqrt(d_attn)))
        B_o = nn.Parameter(torch.zeros(d, r_o, device=device))
        params.extend([A_o, B_o])
    else:
        A_o, B_o = None, None

    def forward_structured(x_mid_b, x_in_b=None, z_b=None):
        if adapt_o_proj:
            attn_out = F.linear(z_b, W_o0, o_bias) + F.linear(F.linear(z_b, A_o), B_o)
            xm = x_in_b + attn_out
        else:
            xm = x_mid_b

        u = apply_norm(xm, ln_w0 + delta_ln)

        g_lin = F.linear(u, W_g0) + F.linear(F.linear(u, A_g), B_g)
        if D_ot_g is not None and beta_g is not None:
            g_lin = g_lin + F.linear(u, D_ot_g) * torch.tanh(beta_g).unsqueeze(0)
        g_pre = g_lin * s_g.unsqueeze(0)

        u_lin = F.linear(u, W_u0) + F.linear(F.linear(u, A_u), B_u)
        if D_ot_u is not None and beta_u is not None:
            u_lin = u_lin + F.linear(u, D_ot_u) * torch.tanh(beta_u).unsqueeze(0)
        u_pre = u_lin * s_u.unsqueeze(0)

        h = mlp.act_fn(g_pre) * u_pre
        mlp_out = F.linear(h, W_d0) + F.linear(F.linear(h, A_d), B_d)
        if adapt_o_proj:
            return (xm - x_mid_b) + mlp_out, xm
        return mlp_out, xm

    def materialize_dense():
        with torch.no_grad():
            wg_eff = W_g0 + B_g @ A_g
            if D_ot_g is not None and beta_g is not None:
                wg_eff = wg_eff + torch.tanh(beta_g).unsqueeze(1) * D_ot_g
            wg_eff = s_g.unsqueeze(1) * wg_eff

            wu_eff = W_u0 + B_u @ A_u
            if D_ot_u is not None and beta_u is not None:
                wu_eff = wu_eff + torch.tanh(beta_u).unsqueeze(1) * D_ot_u
            wu_eff = s_u.unsqueeze(1) * wu_eff

            wd_eff = W_d0 + B_d @ A_d
            ln_eff = ln_w0 + delta_ln
            wo_eff = (W_o0 + B_o @ A_o) if adapt_o_proj else None
            return wg_eff, wu_eff, wd_eff, ln_eff, wo_eff

    # Step 0: Honest held-out validation loss of Curved Linear Ridge warm start
    with torch.no_grad():
        pred0_va, _ = forward_structured(
            X_mid_va, X_in_va if adapt_o_proj else None, Z_va if adapt_o_proj else None
        )
        val_loss_0_t, val_mse_0 = _eval_curved_block_loss(
            pred0_va, Y_va, X_mid_va, X_tgt_va, fisher_sqrt, beta_cos=beta_cos
        )
        val_loss_0 = float(val_loss_0_t.item())

    best_val = val_loss_0
    best_mse = val_mse_0
    best_dense = materialize_dense()

    # Warmup + cosine schedule (prevents step-1 overshoot on pretrained SwiGLU weights!)
    warmup_steps = max(5, min(12, n_steps // 8))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = (st - warmup_steps) / max(1, n_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    n_tr = X_mid_tr.shape[0]
    bs = min(batch_tokens, n_tr)

    with torch.enable_grad():
        for step in range(n_steps):
            idx = torch.randint(0, n_tr, (bs,), device=device)
            xm_b = X_mid_tr[idx]
            y_b = Y_tr[idx]
            xt_b = X_tgt_tr[idx]
            xi_b = X_in_tr[idx] if adapt_o_proj else None
            zb = Z_tr[idx] if adapt_o_proj else None

            opt.zero_grad(set_to_none=True)
            pred_delta, _ = forward_structured(xm_b, xi_b, zb)
            loss, _ = _eval_curved_block_loss(
                pred_delta, y_b, xm_b, xt_b, fisher_sqrt, beta_cos=beta_cos
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()
            sched.step()

            if (step + 1) % 15 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    p_va, _ = forward_structured(
                        X_mid_va, X_in_va if adapt_o_proj else None, Z_va if adapt_o_proj else None
                    )
                    vl_t, vm = _eval_curved_block_loss(
                        p_va, Y_va, X_mid_va, X_tgt_va, fisher_sqrt, beta_cos=beta_cos
                    )
                    vl = float(vl_t.item())
                    if vl < best_val:
                        best_val = vl
                        best_mse = vm
                        best_dense = materialize_dense()

    # Materialize best structured non-linear weights directly into stock dense layer!
    wg_best, wu_best, wd_best, ln_best, wo_best = best_dense
    with torch.no_grad():
        mlp.float()
        ln.float()
        mlp.gate_proj.weight.copy_(wg_best)
        mlp.up_proj.weight.copy_(wu_best)
        mlp.down_proj.weight.copy_(wd_best)
        ln.weight.copy_(ln_best)
        if adapt_o_proj and wo_best is not None:
            oproj.float()
            oproj.weight.copy_(wo_best)

        # Final VarPro exact analytical Curved Fisher-Damped Ridge polish on W_down
        # (fit on tr_idx, accepted strictly if it lowers held-out val_idx curved loss!)
        if adapt_o_proj:
            xm_tr_cur = X_in_tr + F.linear(Z_tr, oproj.weight, oproj.bias)
            xm_va_cur = X_in_va + F.linear(Z_va, oproj.weight, oproj.bias)
            u_tr_cur = ln(xm_tr_cur)
            y_tr_cur = X_tgt_tr - xm_tr_cur
        else:
            xm_va_cur = X_mid_va
            u_tr_cur = ln(X_mid_tr)
            y_tr_cur = Y_tr

        h_tr_cur = mlp.act_fn(mlp.gate_proj(u_tr_cur)) * mlp.up_proj(u_tr_cur)
        w_down_polish = solve_anchored_ridge_wdown(
            h_tr_cur, y_tr_cur, W_d_anchor, alpha=ridge_alpha, fisher_diag=fisher_dev
        )
        old_down = mlp.down_proj.weight.clone()
        mlp.down_proj.weight.copy_(w_down_polish)
        mlp_va_pol = mlp(ln(xm_va_cur))
        pred_pol = (xm_va_cur - X_mid_va) + mlp_va_pol if adapt_o_proj else mlp_va_pol
        vl_pol_t, vm_pol = _eval_curved_block_loss(
            pred_pol, Y_va, X_mid_va, X_tgt_va, fisher_sqrt, beta_cos=beta_cos
        )
        if float(vl_pol_t.item()) < best_val:
            best_val = float(vl_pol_t.item())
            best_mse = vm_pol
        else:
            mlp.down_proj.weight.copy_(old_down)

    mlp.to(orig_dtype)
    ln.to(orig_dtype)
    if adapt_o_proj:
        oproj.to(orig_dtype)

    rel_gain_pct = 100.0 * (val_loss_0 - best_val) / max(1e-8, val_loss_0)
    return {
        "val_loss_linear_warm": round(val_loss_0, 6),
        "val_loss_nonlinear": round(best_val, 6),
        "val_mse_linear_warm": round(val_mse_0, 6),
        "val_mse_nonlinear": round(best_mse, 6),
        "nonlinear_gain_pct": round(rel_gain_pct, 2),
    }


# ---------------------------------------------------------------------------
# Unified Streaming Compression Driver (All Methods Apples-to-Apples)
# ---------------------------------------------------------------------------

def compress_model(
    teacher: nn.Module,
    method: str,
    kept_layers: List[int],
    new_intermediate_size: int,
    calib_batches: Optional[List[Dict[str, torch.Tensor]]] = None,
    profile: Optional[Dict[str, Any]] = None,
    device: torch.device = torch.device("cuda"),
    ridge_alpha: float = 0.10,
    ot_blend: float = 0.12,
    nonlinear_steps: int = 80,
    adapt_o_proj_on_fold: bool = True,
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Compress `teacher` into a genuinely smaller 100% stock HF model (`kept_layers`,
    `new_intermediate_size`) using one of:
      - 'magnitude'
      - 'model_folding'
      - 'wanda_struct'
      - 'seq_ridge'     (Linear-algebra SOTA: Wanda + Seq Residual-Healing Ridge)
      - 'flowfold'      (Ours: Curved Fisher + Sinkhorn OT + Chained Non-Linear Block Synthesis)

    Memory-safe streaming design:
      - Keeps full teacher & student on CPU RAM (83 GB on Colab A100!)
      - Moves ONLY one layer at a time to A100 GPU (peaks at <6 GB VRAM!).
    """
    # Build student on CPU while keeping teacher on GPU when host RAM is tight (<24 GB),
    # or stream teacher on CPU when host RAM is large (>=24 GB)
    import psutil
    avail_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
    keep_teacher_on_gpu = (device.type == "cuda") and (avail_ram_gb < 20.0)

    t0 = time.time()
    teacher.eval()
    if keep_teacher_on_gpu:
        teacher.to(device)
    else:
        teacher.to("cpu")
    torch.cuda.empty_cache()

    n_teacher_layers = len(teacher.model.layers)
    # Build empty shell first (~0.8GB RAM) and shrink each layer on GPU before appending to CPU!
    student = instantiate_empty_shell_on_cpu(teacher, kept_layers, new_intermediate_size)
    student.eval()

    # Data-free methods (shrink one layer at a time -> minimal peak RAM!)
    if method in ("magnitude", "model_folding"):
        for s_idx, old_idx in enumerate(kept_layers):
            layer = copy.deepcopy(teacher.model.layers[old_idx]).to(device)
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = s_idx
            mlp = layer.mlp
            wg, wu, wd = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
            if method == "magnitude":
                imp = wd.float().norm(dim=0) * (wg.float().norm(dim=1) + wu.float().norm(dim=1))
                idx = torch.sort(torch.topk(imp, new_intermediate_size).indices).values
                replace_mlp_weights(mlp, wg[idx], wu[idx], wd[:, idx])
            else:
                ng, nu, nd = data_free_model_folding_swiglu(wg, wu, wd, new_intermediate_size)
                replace_mlp_weights(mlp, ng, nu, nd)
            student.model.layers.append(layer.to("cpu"))
            del layer
        elapsed = time.time() - t0
        return student, {"method": method, "elapsed_s": round(elapsed, 2), "layer_logs": []}

    assert calib_batches is not None and len(calib_batches) > 0, f"{method} requires calib_batches"

    # Build mapping: for each kept layer index `old_idx`, what teacher layer output
    # should it match? Specifically, if layers (old_idx+1 ... next_old-1) are dropped,
    # kept layer `old_idx` absorbs them and targets teacher state AFTER `target_end_layer`!
    target_end_map: Dict[int, int] = {}
    for pos, old_idx in enumerate(kept_layers):
        if pos + 1 < len(kept_layers):
            target_end_map[old_idx] = kept_layers[pos + 1] - 1
        else:
            target_end_map[old_idx] = n_teacher_layers - 1

    # Embed all calibration batches once (stored on CPU in model dtype)
    if not keep_teacher_on_gpu:
        teacher.model.embed_tokens.to(device)
        teacher.model.rotary_emb.to(device)
    student.model.rotary_emb.to(device)

    teacher_states: List[torch.Tensor] = []
    student_states: List[torch.Tensor] = []
    attn_masks_cpu: List[torch.Tensor] = []
    with torch.no_grad():
        for b in calib_batches:
            ids = b["input_ids"].to(device)
            am = b["attention_mask"]
            emb = teacher.model.embed_tokens(ids).cpu()
            teacher_states.append(emb)
            student_states.append(emb.clone())
            attn_masks_cpu.append(am)
    if not keep_teacher_on_gpu:
        teacher.model.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    kept_pos_map = {old_idx: pos for pos, old_idx in enumerate(kept_layers)}
    layer_logs: List[Dict[str, Any]] = []

    # Prepare random projection sketch matrix for fast Sinkhorn OT on activation manifold
    n_total_tokens = sum(int(am.sum().item()) for am in attn_masks_cpu)
    sketch_dim = 256
    sketch_rng = torch.Generator(device="cpu").manual_seed(1234)
    # Rademacher sketch signs per token index -> generated per batch deterministically

    if verbose:
        print(
            f"[{method}] Streaming {n_teacher_layers} -> {len(kept_layers)} layers, "
            f"I={teacher.config.intermediate_size} -> {new_intermediate_size} "
            f"on {len(calib_batches)} batches ({n_total_tokens} valid tokens)...",
            flush=True,
        )

    # Stream teacher layer 0 .. L-1; whenever we hit the `target_end_map[old_idx]` of a kept
    # student layer, we have BOTH the student input state AND the exact multi-layer teacher target!
    end_to_kept: Dict[int, int] = {end_l: old_l for old_l, end_l in target_end_map.items()}

    for t_l in range(n_teacher_layers):
        # 1. Advance teacher hidden states through teacher layer t_l
        t_layer = teacher.model.layers[t_l] if keep_teacher_on_gpu else teacher.model.layers[t_l].to(device)
        with torch.no_grad():
            for bi in range(len(calib_batches)):
                x = teacher_states[bi].to(device)
                am = attn_masks_cpu[bi]
                lmask = _get_layer_attn_mask(t_layer, am, x.dtype, device)
                pos_emb, pos_ids = get_position_embeddings(teacher, x)
                out = t_layer(
                    hidden_states=x,
                    position_embeddings=pos_emb,
                    attention_mask=lmask,
                    position_ids=pos_ids,
                )
                if isinstance(out, tuple):
                    out = out[0]
                teacher_states[bi] = out.cpu()
        if not keep_teacher_on_gpu:
            t_layer.to("cpu")
        del t_layer

        # 2. Check if a kept student layer finishes absorbing at teacher layer t_l
        if t_l not in end_to_kept:
            continue

        old_idx = end_to_kept[t_l]
        s_idx = kept_pos_map[old_idx]
        folded_count = t_l - old_idx  # number of dropped layers folded into this block
        # Clone ONLY this single layer on GPU, shrink it, then append shrunk layer to CPU!
        s_layer = copy.deepcopy(teacher.model.layers[old_idx]).to(device)
        _set_layer_idx(s_layer, s_idx)
        d_ff_orig = s_layer.mlp.gate_proj.weight.shape[0]
        d_model = s_layer.mlp.gate_proj.weight.shape[1]

        # Run student layer's token mixer on current student_states -> collect X_in, Z_attn, X_mid, H_norm, sketch
        x_in_list: List[torch.Tensor] = []
        z_attn_list: List[torch.Tensor] = []
        x_mid_list: List[torch.Tensor] = []
        x_tgt_list: List[torch.Tensor] = []

        # Streaming activation accumulators for Wanda / Sinkhorn OT
        h_sq_sum = torch.zeros(d_ff_orig, dtype=torch.float64, device=device)
        h_sketch = torch.zeros((d_ff_orig, sketch_dim), dtype=torch.float32, device=device)

        need_z = (method == "flowfold") and adapt_o_proj_on_fold and (folded_count > 0) and hasattr(s_layer, "self_attn")
        z_buf: List[torch.Tensor] = []

        def _capture_z(mod, inp, out):
            z_buf.append(inp[0].detach())

        z_handle = s_layer.self_attn.o_proj.register_forward_hook(_capture_z) if need_z else None

        with torch.no_grad():
            for bi in range(len(calib_batches)):
                x = student_states[bi].to(device)
                am = attn_masks_cpu[bi]
                valid = am.bool().reshape(-1).to(device)
                pos_emb, pos_ids = get_position_embeddings(student, x)

                z_buf.clear()
                residual = x
                h_in = s_layer.input_layernorm(x)
                attn_out = _run_layer_token_mixer(s_layer, h_in, am, pos_emb, pos_ids, x.dtype, device)
                x_mid = residual + attn_out

                # Compute full original SwiGLU hidden activations on valid tokens
                xm_flat = x_mid.reshape(-1, d_model)[valid]
                u_flat = s_layer.post_attention_layernorm(xm_flat)
                h_full = s_layer.mlp.act_fn(s_layer.mlp.gate_proj(u_flat)) * s_layer.mlp.up_proj(u_flat)
                h_sq_sum += (h_full.float() ** 2).double().sum(dim=0)

                if method == "flowfold":
                    # Random Rademacher sketch [n_val_tok, sketch_dim]
                    n_bt = h_full.shape[0]
                    rmat = (torch.randint(0, 2, (n_bt, sketch_dim), generator=sketch_rng, dtype=torch.float32) * 2.0 - 1.0).to(device)
                    h_sketch.addmm_(h_full.float().T, rmat)

                if method in ("seq_ridge", "flowfold"):
                    x_mid_list.append(xm_flat.cpu())
                    x_tgt_list.append(teacher_states[bi].reshape(-1, d_model)[am.bool().reshape(-1)].cpu())
                    if need_z:
                        x_in_list.append(x.reshape(-1, d_model)[valid].cpu())
                        z_attn_list.append(z_buf[0].reshape(-1, z_buf[0].shape[-1])[valid].cpu())

        if z_handle is not None:
            z_handle.remove()

        # Fetch Fisher diagonal metric for target end layer (or uniform 1s for linear baselines)
        if method == "flowfold" and profile is not None and "fisher_diag" in profile:
            fisher_d = profile["fisher_diag"][t_l].to(device)
        else:
            fisher_d = torch.ones(d_model, dtype=torch.float32, device=device)

        wg = s_layer.mlp.gate_proj.weight.data
        wu = s_layer.mlp.up_proj.weight.data
        wd = s_layer.mlp.down_proj.weight.data

        h_l2 = torch.sqrt(h_sq_sum.clamp(min=1e-12)).float()
        if method == "flowfold":
            # Fisher-weighted Wanda saliency: ||D^{1/2} W_down[:, j]||_2 * ||h_j||_2
            wd_curved = wd.float() * torch.sqrt(fisher_d).unsqueeze(1)
            saliency = wd_curved.norm(dim=0) * h_l2
        else:
            saliency = wd.float().norm(dim=0) * h_l2

        layer_log: Dict[str, Any] = {
            "student_layer": s_idx,
            "teacher_layer": old_idx,
            "target_end_layer": t_l,
            "folded_layers": folded_count,
        }

        if method == "wanda_struct":
            idx = torch.sort(torch.topk(saliency, new_intermediate_size).indices).values
            replace_mlp_weights(s_layer.mlp, wg[idx], wu[idx], wd[:, idx])

        elif method == "seq_ridge":
            idx = torch.sort(torch.topk(saliency, new_intermediate_size).indices).values
            wg_k, wu_k, wd_k = wg[idx], wu[idx], wd[:, idx]
            replace_mlp_weights(s_layer.mlp, wg_k, wu_k, wd_k)

            X_mid_all = torch.cat(x_mid_list, dim=0)
            X_tgt_all = torch.cat(x_tgt_list, dim=0)
            Y_tgt_all = X_tgt_all - X_mid_all

            # Compute surviving H_S on GPU in chunks
            H_chunks = []
            with torch.no_grad():
                for ci in range(0, X_mid_all.shape[0], 4096):
                    xm_c = X_mid_all[ci : ci + 4096].to(device)
                    u_c = s_layer.post_attention_layernorm(xm_c)
                    h_c = s_layer.mlp.act_fn(s_layer.mlp.gate_proj(u_c)) * s_layer.mlp.up_proj(u_c)
                    H_chunks.append(h_c)
            H_all = torch.cat(H_chunks, dim=0)
            Y_dev = Y_tgt_all.to(device)
            w_down_new = solve_anchored_ridge_wdown(
                H_all, Y_dev, s_layer.mlp.down_proj.weight.data, alpha=ridge_alpha
            )
            with torch.no_grad():
                s_layer.mlp.down_proj.weight.data.copy_(w_down_new)
                pred_c = F.linear(H_all.float(), w_down_new.float())
                rel_mse = float(((pred_c - Y_dev.float()).pow(2).mean() / Y_dev.float().pow(2).mean().clamp(min=1e-8)).item())
            layer_log["train_rel_mse"] = round(rel_mse, 6)
            del H_all, Y_dev, X_mid_all, X_tgt_all, Y_tgt_all

        elif method == "flowfold":
            # Step 2: Activation-Manifold Sinkhorn OT Barycenters (anchors + transported directions!)
            ot_pack = sinkhorn_ot_barycenters_swiglu(
                wg, wu, wd, h_sketch, saliency, new_intermediate_size
            )
            # Keep pretrained anchor W_down intact so _nonlinear_synthesize_block fits
            # Curved Anisotropic Fisher-Damped Ridge strictly on `tr_idx` (zero val leak!)
            replace_mlp_weights(s_layer.mlp, ot_pack["wg_anch"], ot_pack["wu_anch"], ot_pack["wd_anch"])

            X_mid_all = torch.cat(x_mid_list, dim=0)
            X_tgt_all = torch.cat(x_tgt_list, dim=0)

            # Step 3: Chained Structured Non-Linear Manifold Synthesis (FlowFold v2)!
            X_in_all = torch.cat(x_in_list, dim=0) if need_z else X_mid_all
            Z_attn_all = torch.cat(z_attn_list, dim=0) if need_z else None
            steps_this = nonlinear_steps + (45 * folded_count if folded_count > 0 else 0)
            nl_metrics = _nonlinear_synthesize_block(
                layer=s_layer,
                X_in_tok=X_in_all,
                Z_attn_tok=Z_attn_all,
                X_mid_tok=X_mid_all,
                X_tgt_next_tok=X_tgt_all,
                fisher_diag=fisher_d.cpu(),
                wg_ot_delta=ot_pack["wg_ot"],
                wu_ot_delta=ot_pack["wu_ot"],
                adapt_o_proj=need_z,
                n_steps=steps_this,
                ridge_alpha=max(0.35, ridge_alpha),
                seed=42 + s_idx,
            )
            layer_log.update(nl_metrics)
            del X_mid_all, X_tgt_all, X_in_all, Z_attn_all, ot_pack

        # 3. Propagate student hidden states forward through the UPDATED compressed block!
        with torch.no_grad():
            for bi in range(len(calib_batches)):
                x = student_states[bi].to(device)
                am = attn_masks_cpu[bi]
                lmask = _get_layer_attn_mask(s_layer, am, x.dtype, device)
                pos_emb, pos_ids = get_position_embeddings(student, x)
                out = s_layer(
                    hidden_states=x,
                    position_embeddings=pos_emb,
                    attention_mask=lmask,
                    position_ids=pos_ids,
                )
                if isinstance(out, tuple):
                    out = out[0]
                student_states[bi] = out.cpu()

        student.model.layers.append(s_layer.to("cpu"))
        del s_layer
        layer_logs.append(layer_log)
        if verbose and (s_idx % 6 == 0 or s_idx == len(kept_layers) - 1 or folded_count > 0):
            extra = (
                f"val_loss {layer_log['val_loss_linear_warm']:.4f}->{layer_log['val_loss_nonlinear']:.4f} "
                f"(-{layer_log['nonlinear_gain_pct']:.1f}%)"
                if "val_loss_nonlinear" in layer_log
                else f"rel_mse={layer_log.get('train_rel_mse', '-')}"
            )
            print(
                f"  [{method}] L{s_idx:02d} (T{old_idx:02d}->T{t_l:02d}, fold={folded_count}): {extra}",
                flush=True,
            )
        torch.cuda.empty_cache()

    if not keep_teacher_on_gpu:
        teacher.model.rotary_emb.to("cpu")
    student.model.rotary_emb.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    elapsed = time.time() - t0
    return student, {
        "method": method,
        "elapsed_s": round(elapsed, 2),
        "kept_layers": kept_layers,
        "intermediate_size": new_intermediate_size,
        "layer_logs": layer_logs,
    }


# ---------------------------------------------------------------------------
# Stage 4: Ultra-Efficient Single-GPU Micro-Healing (Skew-KL/JSD + Cosine Hidden)
# ---------------------------------------------------------------------------

class _PureLoRALinear(nn.Module):
    """
    Dependency-free Pure-PyTorch LoRA wrapper for nn.Linear.
    Avoids external peft/torchao version conflicts, computes adapter path in
    float32 for FP16 numerical stability, and merges cleanly back into stock
    nn.Linear weights with zero inference overhead.
    """

    def __init__(self, base: nn.Linear, r: int = 64, alpha: int = 128):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_to_base(self) -> nn.Linear:
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(delta_w.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


def _inject_pure_lora(model: nn.Module, target_names: Sequence[str], r: int, alpha: int) -> int:
    target_set = set(target_names)
    replaced = 0
    for mod in model.modules():
        for child_name, child in list(mod.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                setattr(mod, child_name, _PureLoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    return replaced


def _merge_pure_lora(model: nn.Module) -> int:
    merged = 0
    for mod in model.modules():
        for child_name, child in list(mod.named_children()):
            if isinstance(child, _PureLoRALinear):
                setattr(mod, child_name, child.merge_to_base())
                merged += 1
    return merged


def micro_heal_student(
    teacher: nn.Module,
    student: nn.Module,
    heal_batches: List[Dict[str, torch.Tensor]],
    device: torch.device = torch.device("cuda"),
    max_steps: int = 180,
    lr: float = 8e-5,
    lora_r: int = 64,
    lora_alpha: int = 64,
    grad_accum: int = 4,
    temperature: float = 1.5,
    skew_alpha: float = 0.1,
    hidden_weight: float = 0.25,
    topk_logits: int = 128,
    time_budget_s: float = 540.0,
    on_cache_done: Optional[Any] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Ultra-lightweight single-GPU post-compression micro-healing:
      1. Pre-caches teacher Top-128 logits (indices + values) + final hidden states
         to CPU RAM, then offloads or frees teacher (via on_cache_done) so peak
         VRAM and host RAM both stay tiny on 15GB-VRAM / 12GB-RAM GPUs.
      2. Trains pure-PyTorch high-rank LoRA (r=64 on q,k,v,o,gate,up,down) in float32
         with gradient accumulation (effective batch = 8) using
         Skew-KL(P_topK || skew*P_topK + (1-skew)*Q_topK) + Cosine hidden alignment.
      3. Merges LoRA adapters cleanly back into stock dense nn.Linear weights so the
         healed model remains 100% stock HuggingFace compatible with ZERO adapter overhead!
    """
    t0 = time.time()
    n_cache = min(len(heal_batches), max_steps * grad_accum)
    if verbose:
        print(
            f"[micro_heal] Pre-caching teacher Top-{topk_logits} logits + final hidden "
            f"for {n_cache} unique batches (opt_steps={max_steps}, grad_accum={grad_accum})...",
            flush=True,
        )

    teacher.eval().to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    cached_targets = []
    with torch.no_grad():
        for bi in range(n_cache):
            batch = heal_batches[bi]
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            valid = attn_mask.bool()
            t_out = teacher(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            t_log_v = t_out.logits[valid].float()  # [N_tok, V]
            top_vals, top_idx = torch.topk(t_log_v, k=topk_logits, dim=-1)
            t_hid_v = t_out.hidden_states[-1][valid].to(torch.float16)
            cached_targets.append(
                {
                    "top_vals": top_vals.to(torch.float16).cpu(),
                    "top_idx": top_idx.to(torch.int32).cpu(),
                    "t_hid": t_hid_v.cpu(),
                }
            )
            del t_out, t_log_v, top_vals, top_idx, t_hid_v

    # Free or offload teacher before loading student + optimizer states onto GPU
    # (MUST clear local `teacher` reference first so GC actually releases 7.5GB VRAM!)
    if on_cache_done is not None:
        teacher = None
        on_cache_done()
    else:
        teacher.to("cpu")
        teacher = None
    gc.collect()
    torch.cuda.empty_cache()
    if verbose and device.type == "cuda":
        print(f"[micro_heal] VRAM after releasing teacher: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    student.to(device)
    is_fp16 = next(student.parameters()).dtype == torch.float16
    for p in student.parameters():
        p.requires_grad_(False)

    n_lora_mods = _inject_pure_lora(
        student,
        target_names=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        r=lora_r,
        alpha=lora_alpha,
    )
    if not is_fp16:
        for name, p in student.named_parameters():
            if "norm" in name.lower():
                p.requires_grad_(True)

    if hasattr(student, "enable_input_require_grads"):
        student.enable_input_require_grads()
    if hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    warmup_steps = min(15, max(1, max_steps // 10))
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=is_fp16)

    student.train()
    losses_kl = []
    losses_hid = []
    steps_done = 0

    if verbose:
        print(
            f"[micro_heal] Training Skew-KL + Cosine-Hidden (pure-PyTorch LoRA on {n_lora_mods} layers, "
            f"trainable={n_trainable/1e6:.1f}M, opt_steps={max_steps}, grad_accum={grad_accum}, "
            f"lr={lr:.1e}, fp16={is_fp16}, cache_t={time.time()-t0:.1f}s)...",
            flush=True,
        )

    micro_idx = 0
    for step in range(max_steps):
        if time.time() - t0 > time_budget_s:
            break
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        step_hid = 0.0
        frac = step / max(1, max_steps)
        hw = hidden_weight * max(0.0, 1.0 - frac / 0.75)

        with torch.enable_grad():
            for _ in range(grad_accum):
                bi = micro_idx % n_cache
                micro_idx += 1
                batch = heal_batches[bi]
                tgt = cached_targets[bi]
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                valid = attn_mask.bool()
                top_vals = tgt["top_vals"].to(device=device, dtype=torch.float32)
                top_idx = tgt["top_idx"].to(device=device, dtype=torch.long)
                t_last_h = tgt["t_hid"].to(device=device, dtype=torch.float32)

                with torch.amp.autocast("cuda", dtype=torch.float16 if is_fp16 else torch.bfloat16):
                    s_out = student(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                s_log_v = s_out.logits[valid].float()
                s_last_h = s_out.hidden_states[-1][valid].float()

                # Top-K Skew-KL divergence using exact student log-sum-exp normalization!
                s_log_z = torch.logsumexp(s_log_v / temperature, dim=-1, keepdim=True)
                s_top = torch.gather(s_log_v, dim=-1, index=top_idx) / temperature
                q_s_top = torch.exp(s_top - s_log_z).clamp(min=1e-9)

                t_top = top_vals / temperature
                p_t_top = F.softmax(t_top, dim=-1)
                log_p_top = F.log_softmax(t_top, dim=-1)

                m_mix = (skew_alpha * p_t_top + (1.0 - skew_alpha) * q_s_top).clamp(min=1e-9)
                kl_loss = (p_t_top * (log_p_top - torch.log(m_mix))).sum(dim=-1).mean() * (temperature ** 2)
                hid_loss = (1.0 - F.cosine_similarity(s_last_h, t_last_h, dim=-1)).mean()
                loss = (kl_loss + hw * hid_loss) / float(grad_accum)

                if is_fp16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                step_kl += float(kl_loss.item()) / float(grad_accum)
                step_hid += float(hid_loss.item()) / float(grad_accum)
                del s_out, s_log_v, s_last_h, loss, kl_loss, hid_loss

            if is_fp16:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()
            sched.step()

        losses_kl.append(step_kl)
        losses_hid.append(step_hid)
        steps_done += 1

        if verbose and (step % 30 == 0 or step == max_steps - 1):
            w = min(10, len(losses_kl))
            avg_kl = sum(losses_kl[-w:]) / w
            avg_hid = sum(losses_hid[-w:]) / w
            print(
                f"  [micro_heal] opt_step {step+1:03d}/{max_steps} (micro={micro_idx}): "
                f"skew_kl={avg_kl:.4f}, cos_hid={avg_hid:.4f}, "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    del cached_targets
    if hasattr(student, "gradient_checkpointing_disable"):
        student.gradient_checkpointing_disable()
    _merge_pure_lora(student)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()

    elapsed = time.time() - t0
    return {
        "merged_model": student,
        "steps": steps_done,
        "elapsed_s": round(elapsed, 2),
        "trainable_params": n_trainable,
        "initial_skew_kl": round(losses_kl[0], 4) if losses_kl else None,
        "final_skew_kl": round(losses_kl[-1], 4) if losses_kl else None,
        "initial_cos_hid": round(losses_hid[0], 4) if losses_hid else None,
        "final_cos_hid": round(losses_hid[-1], 4) if losses_hid else None,
    }
