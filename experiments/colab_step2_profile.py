"""
Step 2 on Colab L4: 40-layer Weight-Space & ARC-Challenge Validation Profiler
for ibm-granite/granite-4.2-3b (Aug 25, 2026).

Inspects:
  1. GraniteDecoderLayer & GraniteMLP structure (confirming standard gate/up/down_proj).
  2. Block Influence (BI = 1 - cos_sim(X_l, X_{l+1})) on calibration texts.
  3. Leave-One-Layer-Out (LOLO) sensitivity on official ARC-Challenge validation split (n=299).
  4. Greedy Iterative Layer-Drop Search (6 steps) on ARC-val to discover the safest
     depth-pruned sub-architecture without consecutive-block collapse.

Saves results to /content/granite_profile.json.
"""

import json
import time
import torch
import torch.nn.functional as F

t0 = time.perf_counter()
n_layers = teacher.config.num_hidden_layers
print(f"[Profile] Inspecting layer 0 of {MODEL_ID} ({n_layers} layers):")
print("  Layer attrs:", [k for k in dict(teacher.model.layers[0].named_children()).keys()])
print("  MLP attrs:  ", [k for k in dict(teacher.model.layers[0].mlp.named_children()).keys()])

# 1. Measure Block Influence (BI) using forward hooks in a single pass on 128 calib prompts
#    (64 ARC-train + 64 WikiText-2, strictly disjoint from validation & test!)
arc_train_prompts = [format_arc(x)[0] for x in arc_train[:256]]
mixed_calib_256 = arc_train_prompts[:128] + wt2_calib_texts[:128]

cos_sums = [0.0] * n_layers
tok_cnts = [0] * n_layers
mlp_e_sq = [0.0] * n_layers
inp_e_sq = [0.0] * n_layers

def make_bi_hook(idx):
    def _hook(mod, inp, out):
        x = inp[0]
        y = out[0] if isinstance(out, tuple) else out
        # Use non-pad mask from current batch
        valid = cur_mask.bool()
        xv = x[valid].float()
        yv = y[valid].float()
        cos_sums[idx] += float(F.cosine_similarity(xv, yv, dim=-1).sum().item())
        tok_cnts[idx] += int(valid.sum().item())
        inp_e_sq[idx] += float(xv.pow(2).sum().item())
    return _hook

def make_mlp_hook(idx):
    def _hook(mod, inp, out):
        valid = cur_mask.bool()
        mlp_e_sq[idx] += float(out[valid].float().pow(2).sum().item())
    return _hook

hooks = []
for i in range(n_layers):
    hooks.append(teacher.model.layers[i].register_forward_hook(make_bi_hook(i)))
    hooks.append(teacher.model.layers[i].mlp.register_forward_hook(make_mlp_hook(i)))

tok.padding_side = "right"
with torch.no_grad():
    for start in range(0, 128, 16):
        enc = tok(mixed_calib_256[start : start + 16], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        cur_mask = enc["attention_mask"]
        _ = teacher(**enc)

for h in hooks:
    h.remove()

# 2. Baseline on ARC-Challenge validation (n=299)
val_base = eval_mc(teacher, arc_val, format_arc, batch_size=32)
print(f"[Profile] ARC-val (299) teacher baseline: acc_mc={val_base['acc_mc']:.4f}, top1={val_base['acc_top1_vocab']:.4f}, margin={val_base['mean_margin']:.3f}")

layer_stats = []
for i in range(n_layers):
    h_skip = teacher.model.layers[i].register_forward_hook(lambda mod, inp, out: inp[0])
    res = eval_mc(teacher, arc_val, format_arc, batch_size=32)
    h_skip.remove()

    bi = 1.0 - (cos_sums[i] / max(tok_cnts[i], 1))
    mlp_rel = (mlp_e_sq[i] / max(inp_e_sq[i], 1e-12)) ** 0.5
    acc_drop = val_base["acc_mc"] - res["acc_mc"]
    mgn_drop = val_base["mean_margin"] - res["mean_margin"]
    row = {
        "layer": i,
        "block_influence": round(bi, 5),
        "mlp_rel_energy": round(mlp_rel, 5),
        "lolo_val_acc": round(res["acc_mc"], 4),
        "lolo_val_top1": round(res["acc_top1_vocab"], 4),
        "lolo_acc_drop": round(acc_drop, 4),
        "lolo_margin_drop": round(mgn_drop, 4),
    }
    layer_stats.append(row)
    if i % 4 == 0 or acc_drop > 0.03 or i == n_layers - 1:
        print(f"  L{i:2d} | BI={bi:.4f} | MLP_E={mlp_rel:.3f} | LOLO_val_acc={res['acc_mc']:.3f} (drop={acc_drop:+.3f}) | mgn_drop={mgn_drop:+.3f}", flush=True)

# 3. Greedy Iterative Layer-Drop Search (6 steps) on ARC-val over top-14 lowest-impact candidate layers
candidates = [r for r in layer_stats if r["layer"] not in (0, 1, n_layers - 1)]
by_bi = [r["layer"] for r in sorted(candidates, key=lambda r: r["block_influence"])]
pool = [r["layer"] for r in sorted(candidates, key=lambda r: (r["lolo_acc_drop"], r["lolo_margin_drop"]))[:14]]
print("\n[Profile] ShortGPT-BI top-8 drop order:", by_bi[:8])
print("[Profile] Greedy search candidate pool (14 lowest LOLO drop):", pool, flush=True)

dropped = []
remaining = list(pool)
greedy_hist = []
for step in range(6):
    best_l = None
    best_key = (-1.0, -1e9)
    best_res = None
    perm_hooks = [
        teacher.model.layers[l].register_forward_hook(lambda mod, inp, out: inp[0])
        for l in dropped
    ]
    for cand in remaining:
        h_tmp = teacher.model.layers[cand].register_forward_hook(lambda mod, inp, out: inp[0])
        res = eval_mc(teacher, arc_val, format_arc, batch_size=32)
        h_tmp.remove()
        key = (res["acc_mc"], res["mean_margin"])
        if key > best_key:
            best_key = key
            best_l = cand
            best_res = res
    for h in perm_hooks:
        h.remove()
    dropped.append(best_l)
    remaining.remove(best_l)
    rec = {
        "step": step + 1,
        "dropped_layer": best_l,
        "dropped_so_far": list(dropped),
        "val_acc_mc": round(best_res["acc_mc"], 4),
        "val_top1": round(best_res["acc_top1_vocab"], 4),
        "val_margin": round(best_res["mean_margin"], 4),
    }
    greedy_hist.append(rec)
    print(f"  [Greedy Step {step+1}] drop L{best_l:2d} -> val_acc={rec['val_acc_mc']:.4f} | top1={rec['val_top1']:.4f} | margin={rec['val_margin']:.3f}", flush=True)

profile_out = {
    "model_id": MODEL_ID,
    "profile_time_s": round(time.perf_counter() - t0, 1),
    "val_baseline": val_base,
    "bi_drop_order": by_bi[:10],
    "greedy_drop_order": dropped,
    "greedy_history": greedy_hist,
    "layers": layer_stats,
}
with open("/content/granite_profile.json", "w") as f:
    json.dump(profile_out, f, indent=2)
print(f"\n[Profile] Done in {profile_out['profile_time_s']}s! Saved /content/granite_profile.json")
