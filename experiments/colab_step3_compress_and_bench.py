"""
Step 3 on Colab L4: Weight-Space Compression & Standard Public Benchmark Suite
on ibm-granite/granite-4.2-3b (Aug 25, 2026; 3.66B -> 2.91B / 2.40B / 2.08B).

All compressed students are 100% stock `GraniteForCausalLM` checkpoints with
genuinely smaller dense weight matrices (verified via save_pretrained / from_pretrained).
Saves complete results to /content/granite_results.json.
"""

import copy
import gc
import json
import os
import tempfile
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

with open("/content/granite_profile.json") as f:
    prof = json.load(f)
with open("/content/granite_results.json") as f:
    ALL_RES = json.load(f)

BI_DROP = prof["bi_drop_order"]
GREEDY_DROP = prof["greedy_drop_order"]

# Calibration corpora (strictly disjoint from ARC-val, ARC-test, MMLU-test, WT2-test!)
arc_train_texts = [format_arc(x)[0] for x in arc_train[:256]]
general_calib = wt2_calib_texts[:192]
mixed_calib = arc_train_texts[:128] + wt2_calib_texts[:64]

# Move teacher to CPU during streaming compression to keep L4 24GB VRAM super comfortable
teacher.cpu()
torch.cuda.empty_cache()


def _replace_granite_mlp(mlp, wg, wu, wd):
    d_ff, d_model = wg.shape
    dtype, dev = wg.dtype, wg.device
    new_g = nn.Linear(d_model, d_ff, bias=False, dtype=dtype, device=dev)
    new_u = nn.Linear(d_model, d_ff, bias=False, dtype=dtype, device=dev)
    new_d = nn.Linear(d_ff, d_model, bias=False, dtype=dtype, device=dev)
    with torch.no_grad():
        new_g.weight.copy_(wg)
        new_u.weight.copy_(wu)
        new_d.weight.copy_(wd)
    mlp.gate_proj = new_g
    mlp.up_proj = new_u
    mlp.down_proj = new_d


def _build_causal_mask_4d(x, attn_mask):
    B, L, _ = x.shape
    min_val = torch.finfo(x.dtype).min
    causal = torch.triu(torch.full((L, L), min_val, device=x.device, dtype=x.dtype), diagonal=1)
    mask = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, L, L).clone()
    if attn_mask is not None:
        pad = (attn_mask == 0).unsqueeze(1).unsqueeze(2)
        mask = mask.masked_fill(pad, min_val)
    return mask


@torch.no_grad()
def compress_granite(method, kept_layers, k_mlp, calib_texts=None, ridge_alpha=0.10, batch_size=16):
    t0 = time.perf_counter()
    n_layers = teacher.config.num_hidden_layers
    new_cfg = copy.deepcopy(teacher.config)
    new_cfg.num_hidden_layers = len(kept_layers)
    new_cfg.intermediate_size = k_mlp
    if getattr(new_cfg, "layer_types", None) is not None:
        new_cfg.layer_types = [teacher.config.layer_types[i] for i in kept_layers]

    student = copy.deepcopy(teacher)
    student.config = new_cfg
    student.model.config = new_cfg
    new_layers = nn.ModuleList()
    for new_i, old_i in enumerate(kept_layers):
        ly = student.model.layers[old_i]
        if hasattr(ly, "self_attn") and hasattr(ly.self_attn, "layer_idx"):
            ly.self_attn.layer_idx = new_i
        new_layers.append(ly)
    student.model.layers = new_layers
    student.cpu().eval()

    # Fast data-free baselines
    if method in ("naive_slice", "magnitude"):
        for ly in student.model.layers:
            mlp = ly.mlp
            wg, wu, wd = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
            if method == "naive_slice":
                _replace_granite_mlp(mlp, wg[:k_mlp], wu[:k_mlp], wd[:, :k_mlp])
            else:
                scores = wd.float().norm(dim=0) * (wg.float().norm(dim=1) + wu.float().norm(dim=1))
                idx = torch.topk(scores, k_mlp).indices.sort().values
                _replace_granite_mlp(mlp, wg[idx], wu[idx], wd[:, idx])
        student.to(DEVICE).eval()
        return student, {"compress_time_s": round(time.perf_counter() - t0, 2), "mean_rel_recon_err": None}

    # Streaming layer-by-layer calibration methods: wanda_struct, seq_ridge
    tok.padding_side = "right"
    batches = []
    for i in range(0, len(calib_texts), batch_size):
        batches.append(tok(calib_texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256))

    kept_map = {old_i: new_i for new_i, old_i in enumerate(kept_layers)}
    emb_layer = teacher.model.embed_tokens.to(DEVICE)
    rotary = teacher.model.rotary_emb.to(DEVICE)

    t_states, s_states, masks_cpu, pids_cpu = [], [], [], []
    for enc in batches:
        ids = enc["input_ids"].to(DEVICE)
        h0 = emb_layer(ids).cpu()
        t_states.append(h0)
        s_states.append(h0.clone())
        masks_cpu.append(enc["attention_mask"].cpu())
        pids_cpu.append(torch.arange(ids.shape[1], dtype=torch.long).unsqueeze(0))
    emb_layer.cpu()

    rel_errs = []
    for old_i in range(n_layers):
        # 1. Advance teacher through old_i on L4
        t_ly = teacher.model.layers[old_i].to(DEVICE)
        t_next = []
        for b in range(len(batches)):
            xt = t_states[b].to(DEVICE)
            am = masks_cpu[b].to(DEVICE)
            pe = rotary(xt, pids_cpu[b].to(DEVICE))
            cm = _build_causal_mask_4d(xt, am)
            yt = t_ly(xt, attention_mask=cm, position_embeddings=pe)
            if isinstance(yt, tuple):
                yt = yt[0]
            t_next.append(yt.cpu())
        t_states = t_next
        t_ly.cpu()

        if old_i not in kept_map:
            continue

        new_i = kept_map[old_i]
        s_ly = student.model.layers[new_i].to(DEVICE)
        mlp = s_ly.mlp
        wg, wu, wd = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
        d_ff, d_model = wg.shape

        # 2. Student attention + Wanda channel norm accumulation
        s_mids = []
        h_sq_sum = torch.zeros(d_ff, dtype=torch.float64, device=DEVICE)
        for b in range(len(batches)):
            xs = s_states[b].to(DEVICE)
            am = masks_cpu[b].to(DEVICE)
            pe = rotary(xs, pids_cpu[b].to(DEVICE))
            cm = _build_causal_mask_4d(xs, am)
            h_in = s_ly.input_layernorm(xs)
            attn_out, _ = s_ly.self_attn(hidden_states=h_in, position_embeddings=pe, attention_mask=cm)
            x_mid = xs + attn_out
            s_mids.append(x_mid.cpu())

            u = s_ly.post_attention_layernorm(x_mid)
            h_full = F.silu(F.linear(u, wg)) * F.linear(u, wu)
            hv = h_full[am.bool()].float()
            h_sq_sum += hv.pow(2).sum(dim=0).double()

        scores = wd.float().norm(dim=0).double() * torch.sqrt(h_sq_sum.clamp(min=1e-12))
        idx = torch.topk(scores, k_mlp).indices.sort().values
        wg_s, wu_s, wd_anchor = wg[idx], wu[idx], wd[:, idx]

        # 3. Residual-Healing Anchored Ridge in float64 directly on CUDA L4!
        if method == "wanda_struct":
            wd_new = wd_anchor
        else:
            G = torch.zeros((k_mlp, k_mlp), dtype=torch.float64, device=DEVICE)
            C = torch.zeros((d_model, k_mlp), dtype=torch.float64, device=DEVICE)
            y_norm_sq = 0.0
            for b in range(len(batches)):
                xm = s_mids[b].to(DEVICE)
                am = masks_cpu[b].to(DEVICE)
                valid = am.bool()
                u = s_ly.post_attention_layernorm(xm)
                hs = (F.silu(F.linear(u, wg_s)) * F.linear(u, wu_s))[valid].double()
                yt = t_states[b].to(DEVICE)[valid].double()
                y_tgt = yt - xm[valid].double()
                G += hs.T @ hs
                C += y_tgt.T @ hs
                y_norm_sq += float(y_tgt.pow(2).sum().item())

            trace_mean = float(torch.trace(G).item()) / max(k_mlp, 1)
            lam = ridge_alpha * max(trace_mean, 1e-8)
            G.diagonal().add_(lam)
            B_rhs = (C + lam * wd_anchor.double()).T
            wd_hat_T = torch.linalg.solve(G, B_rhs)
            wd_new = wd_hat_T.T.to(dtype=wd.dtype)

            # Relative recon error
            W64 = wd_hat_T.T
            G.diagonal().sub_(lam)
            recon_sq = y_norm_sq - 2.0 * float((C * W64).sum().item()) + float(((W64 @ G) * W64).sum().item())
            rel_errs.append((max(recon_sq, 0.0) / max(y_norm_sq, 1e-12)) ** 0.5)
            del G, C, B_rhs, wd_hat_T, W64

        _replace_granite_mlp(mlp, wg_s, wu_s, wd_new)

        # 4. Propagate student states
        s_next = []
        for b in range(len(batches)):
            xm = s_mids[b].to(DEVICE)
            u = s_ly.post_attention_layernorm(xm)
            s_next.append((xm + mlp(u)).cpu())
        s_states = s_next
        s_ly.cpu()
        torch.cuda.empty_cache()

    rotary.cpu()
    student.to(DEVICE).eval()
    mean_err = round(sum(rel_errs) / len(rel_errs), 4) if rel_errs else None
    return student, {"compress_time_s": round(time.perf_counter() - t0, 2), "mean_rel_recon_err": mean_err}


def heal_lora_kd_cuda(student, calib_texts, time_budget_s=180.0, lr=1.5e-4, batch_size=8, lora_rank=16):
    """Time-boxed LoRA Logit-KL healing on L4 CUDA with left-padded non-pad token matching."""
    t0 = time.perf_counter()
    student.cpu()
    torch.cuda.empty_cache()
    teacher.to(DEVICE).eval()

    tok.padding_side = "left"
    batches = []
    for i in range(0, len(calib_texts), batch_size):
        batches.append(tok(calib_texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256))

    t_logits = []
    with torch.no_grad():
        for enc in batches:
            inp = {k: v.to(DEVICE) for k, v in enc.items()}
            # Left-padded: last 16 tokens are always real non-pad tokens!
            t_logits.append(teacher(**inp).logits[:, -16:, :].float().cpu())
    teacher.cpu()
    torch.cuda.empty_cache()

    student.to(DEVICE)
    for p in student.parameters():
        p.requires_grad_(False)

    lora_params, adapters, hooks = [], [], []
    scale = 2.0
    for ly in student.model.layers:
        down = ly.mlp.down_proj
        d_out, d_in = down.weight.shape
        r = min(lora_rank, d_in, d_out)
        A = nn.Parameter(torch.randn(r, d_in, device=DEVICE, dtype=torch.float32) * (1.0 / (d_in ** 0.5)))
        B = nn.Parameter(torch.zeros(d_out, r, device=DEVICE, dtype=torch.float32))
        lora_params.extend([A, B])
        adapters.append((down, A, B, scale))

        def _mk(ap, bp, sc):
            def _hk(_m, inp, out):
                return out + (F.linear(F.linear(inp[0].float(), ap), bp) * sc).to(out.dtype)
            return _hk
        hooks.append(down.register_forward_hook(_mk(A, B, scale)))

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    student.train()
    steps, b_idx, last_loss = 0, 0, float("nan")
    T = 2.0
    while (time.perf_counter() - t0) < time_budget_s:
        enc = batches[b_idx % len(batches)]
        tl = t_logits[b_idx % len(batches)].to(DEVICE)
        b_idx += 1
        inp = {k: v.to(DEVICE) for k, v in enc.items()}
        sl = student(**inp).logits[:, -16:, :].float()
        loss = F.kl_div(F.log_softmax(sl / T, dim=-1), F.softmax(tl / T, dim=-1), reduction="batchmean") * (T * T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        steps += 1
        last_loss = float(loss.item())

    for h in hooks:
        h.remove()
    with torch.no_grad():
        for down, A, B, sc in adapters:
            down.weight.data.add_((B @ A).to(down.weight.dtype) * sc)
    student.eval()
    torch.cuda.empty_cache()
    return student, {"heal_time_s": round(time.perf_counter() - t0, 1), "heal_steps": steps, "final_kl_loss": round(last_loss, 4)}


def run_and_log(tag, label, method, kept_layers, k_mlp, calib_texts, do_lora_s=0.0, verify_stock=False):
    stu, c_info = compress_granite(method, kept_layers, k_mlp, calib_texts=calib_texts, ridge_alpha=0.10)
    h_info = {}
    if do_lora_s > 0:
        stu, h_info = heal_lora_kd_cuda(stu, calib_texts, time_budget_s=do_lora_s)

    n_tot = sum(p.numel() for p in stu.parameters())
    n_emb = sum(p.numel() for n, p in stu.named_parameters() if "embed_tokens" in n or "lm_head" in n)
    arc_r = eval_mc(stu, arc_test, format_arc, batch_size=16)
    mmlu_r = eval_mc(stu, mmlu_test, format_mmlu, batch_size=16)
    ppl_r = eval_wikitext2_ppl(stu, wt2_test_ids, seq_len=512, n_chunks=40)
    spd_r = measure_gpu_speed(stu)

    stock_ok = False
    if verify_stock:
        with tempfile.TemporaryDirectory() as td:
            stu.save_pretrained(td)
            reloaded = AutoModelForCausalLM.from_pretrained(td, dtype=torch.bfloat16).to(DEVICE)
            r1 = eval_mc(reloaded, arc_val[:32], format_arc, batch_size=16)
            r0 = eval_mc(stu, arc_val[:32], format_arc, batch_size=16)
            assert abs(r1["mean_margin"] - r0["mean_margin"]) < 1e-2, f"Reload mismatch: {r1} vs {r0}"
            stock_ok = True
            del reloaded

    row = {
        "scale_tag": tag,
        "method": label,
        "num_layers": len(kept_layers),
        "intermediate_size": k_mlp,
        "params_total": n_tot,
        "params_non_emb": n_tot - n_emb,
        "stock_reload_verified": stock_ok,
        **c_info,
        **h_info,
        "arc_test": arc_r,
        "mmlu_test": mmlu_r,
        "wikitext2_ppl": ppl_r,
        **spd_r,
    }
    ALL_RES["runs"].append(row)
    with open("/content/granite_results.json", "w") as f:
        json.dump(ALL_RES, f, indent=2)

    tot_t = c_info["compress_time_s"] + h_info.get("heal_time_s", 0.0)
    print(
        f"  [{tag}] {label:26s} | {n_tot/1e9:.2f}B ({(n_tot-n_emb)/1e9:.2f}B nb) | t={tot_t:5.1f}s | "
        f"ARC={arc_r['acc_mc']*100:5.1f}% (top1={arc_r['acc_top1_vocab']*100:5.1f}%) | "
        f"MMLU={mmlu_r['acc_mc']*100:5.1f}% | PPL={ppl_r:6.2f} | "
        f"pre={spd_r['prefill_tok_s']:6.0f} | dec={spd_r['decode_tok_s']:4.1f} tok/s | "
        f"VRAM={spd_r['weight_vram_gb']:.2f}GB" + (" [STOCK OK]" if stock_ok else ""),
        flush=True,
    )
    del stu
    gc.collect()
    torch.cuda.empty_cache()


all_40 = list(range(40))
kept_34_bi = sorted(set(all_40) - set(BI_DROP[:6]))
kept_34_agent = sorted(set(all_40) - set(GREEDY_DROP[:6]))

print("\n=== SCALE 1: 3.66B -> 2.91B (40L, I=5734, 30% MLP pruned, -20.6% total / -23.9% non-emb) ===", flush=True)
run_and_log("2.91B_30%MLP", "magnitude", "magnitude", all_40, 5734, None)
run_and_log("2.91B_30%MLP", "wanda_struct", "wanda_struct", all_40, 5734, mixed_calib)
run_and_log("2.91B_30%MLP", "seq_ridge_general", "seq_ridge", all_40, 5734, general_calib)
run_and_log("2.91B_30%MLP", "seq_ridge_mixed", "seq_ridge", all_40, 5734, mixed_calib, verify_stock=True)

print("\n=== SCALE 2: 3.66B -> 2.40B (40L, I=4096, 50% MLP pruned, -34.4% total / -39.8% non-emb) ===", flush=True)
run_and_log("2.40B_50%MLP", "naive_slice", "naive_slice", all_40, 4096, None)
run_and_log("2.40B_50%MLP", "magnitude", "magnitude", all_40, 4096, None)
run_and_log("2.40B_50%MLP", "wanda_struct", "wanda_struct", all_40, 4096, mixed_calib)
run_and_log("2.40B_50%MLP", "seq_ridge_general", "seq_ridge", all_40, 4096, general_calib)
run_and_log("2.40B_50%MLP", "seq_ridge_mixed", "seq_ridge", all_40, 4096, mixed_calib, verify_stock=True)
run_and_log("2.40B_50%MLP", "seq_ridge_mixed+lora180s", "seq_ridge", all_40, 4096, mixed_calib, do_lora_s=180.0)

print("\n=== SCALE 3: 3.66B -> 2.08B (34L, I=4096, -43.2% total / -50.0% non-emb BACKBONE!) ===", flush=True)
run_and_log("2.08B_34L_50%MLP", "shortgpt_bi_ridge", "seq_ridge", kept_34_bi, 4096, mixed_calib)
run_and_log("2.08B_34L_50%MLP", "agentic_stock_ridge_mixed", "seq_ridge", kept_34_agent, 4096, mixed_calib, verify_stock=True)
run_and_log("2.08B_34L_50%MLP", "agentic_ridge+lora180s", "seq_ridge", kept_34_agent, 4096, mixed_calib, do_lora_s=180.0)

print("\n[ALL DONE] Saved /content/granite_results.json")
