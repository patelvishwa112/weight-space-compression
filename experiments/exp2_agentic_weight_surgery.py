"""
Experiment 2: Coding-Agent Iterative Depth + Width Weight-Space Surgery.

Discovery from first pass:
  One-shot LOLO dropped 7 consecutive late layers (20-26) simultaneously, causing
  residual-stream norm collapse before lm_head (valid_prob_mass -> 0.008).

Agentic refinement (strictly on Dev split, zero access to Locked Test):
  1. Greedy Iterative Layer Selection on Dev: drop layers one-by-one (up to 6 layers)
     via fast forward-hook bypassing, always choosing the layer whose removal preserves
     the highest Dev top-1 accuracy and logit margin (preventing consecutive-block collapse).
  2. Compare at two aggressive backbone-reduction regimes on Locked Test (n=256):
     - Regime A: 24 layers (drop 4) + k=614 (-55.4% non-emb, 196.4M vs 440.5M)
     - Regime B: 22 layers (drop 6) + k=614 (-59.1% non-emb, 180.0M vs 440.5M)
     Comparing:
       * naive_last_wanda       (drop last D layers + Wanda)
       * shortgpt_bi_ridge      (drop D lowest Block-Influence layers + Seq-Ridge)
       * agentic_stock_ridge_target / _mixed (Greedy-Dev kept layers + Seq-Ridge, 100% stock HF)
       * agentic_nonuniform_ridge (Same exact param budget, non-uniform per-layer MLP widths)
  3. Hybrid Depth+Width + 60s LoRA KD Healing (22L, k=614, -59.1% non-emb):
     Tests whether 60s of LoRA Logit-KL healing recovers the remaining top-1 accuracy gap.
"""

from __future__ import annotations
import gc
import json
import os
import tempfile
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tasks import (
    get_binding_splits,
    get_control_capitals,
    GENERAL_CALIB_TEXTS,
    GENERAL_EVAL_TEXTS,
)
from src.compress import compress_model, heal_down_proj_kd
from src.eval import evaluate_binary_choice, full_evaluate


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total / (1024 * 1024)


@torch.no_grad()
def greedy_iterative_layer_drop_dev(
    teacher,
    tokenizer,
    dev_examples,
    candidate_pool: list[int],
    n_drop: int,
    device: str = "mps",
) -> list[dict]:
    """
    Fast greedy iterative layer-drop search on Dev using forward hooks (zero weight copying!).
    At each step, evaluates dropping each remaining candidate layer on top of already-dropped
    layers, and permanently drops the one with highest (acc_top1, mean_margin).
    """
    teacher.to(device).eval()
    dropped: list[int] = []
    history: list[dict] = []
    remaining = list(candidate_pool)

    # Use a 64-example Dev subset for fast iterative search (~0.8s per candidate)
    dev_sub = dev_examples[:64]

    for step in range(n_drop):
        best_l = None
        best_key = (-1.0, -1e9)
        best_res = None

        # Register hooks for already-dropped layers
        perm_hooks = [
            teacher.model.layers[l].register_forward_hook(lambda mod, inp, out: inp[0])
            for l in dropped
        ]

        for cand in remaining:
            h_tmp = teacher.model.layers[cand].register_forward_hook(lambda mod, inp, out: inp[0])
            res = evaluate_binary_choice(teacher, tokenizer, dev_sub, device=device)
            h_tmp.remove()
            key = (res["acc_top1_vocab"], res["mean_margin"])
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
            "dev64_top1": round(best_res["acc_top1_vocab"], 4),
            "dev64_mass": round(best_res["valid_prob_mass"], 4),
            "dev64_margin": round(best_res["mean_margin"], 4),
        }
        history.append(rec)
        print(
            f"  [Greedy Dev Step {step+1}] drop L{best_l:2d} -> "
            f"dev64_top1={rec['dev64_top1']:.3f} | mass={rec['dev64_mass']:.3f} | margin={rec['dev64_margin']:.2f}"
        )

    teacher.cpu()
    if device == "mps":
        torch.mps.empty_cache()
    return history


def main():
    os.makedirs("results", exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "Qwen/Qwen3-0.6B"

    with open("results/layer_profile_dev.json") as f:
        prof = json.load(f)
    layers_meta = prof["layers"]

    ridge_alpha = 0.15
    if os.path.exists("results/exp1_results.json"):
        with open("results/exp1_results.json") as f:
            ridge_alpha = json.load(f).get("selected_alpha", 0.15)

    print(f"[Exp 2] Loading {model_id} on {device} (bfloat16), ridge_alpha={ridge_alpha}...")
    tok = AutoTokenizer.from_pretrained(model_id)
    teacher = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16
    )

    calib, dev, test = get_binding_splits(128, 128, 256, tokenizer=tok)
    caps = get_control_capitals(tokenizer=tok)
    target_calib = [ex.prompt for ex in calib]
    mixed_calib = target_calib[:96] + GENERAL_CALIB_TEXTS[:32]

    # Candidate pool for greedy iterative search: the 14 lowest LOLO-drop layers (excludes L0, L1, L2, L4, L11, L13-15, L27)
    candidates = [r for r in layers_meta if r["layer"] not in (0, 1, 2, 27)]
    by_bi = [r["layer"] for r in sorted(candidates, key=lambda r: r["block_influence"])]
    by_lolo_pool = [r["layer"] for r in sorted(candidates, key=lambda r: r["lolo_block_margin_drop"])[:14]]

    print("\n[Phase 1] Coding-Agent Greedy Iterative Layer-Drop Search on Dev (6 steps)...")
    greedy_hist = greedy_iterative_layer_drop_dev(
        teacher, tok, dev, candidate_pool=by_lolo_pool, n_drop=6, device=device
    )
    greedy_drop_order = [h["dropped_layer"] for h in greedy_hist]
    print("  ShortGPT-BI top-6 drop order:    ", by_bi[:6])
    print("  Agentic-Greedy top-6 drop order: ", greedy_drop_order)

    results = {
        "model_id": model_id,
        "ridge_alpha": ridge_alpha,
        "bi_drop_order": by_bi[:10],
        "agentic_greedy_history": greedy_hist,
        "agentic_greedy_drop_order": greedy_drop_order,
        "runs": [],
    }

    # Regimes A & B: 24L (-4 layers) + k=614 (-55.4% non-emb) and 22L (-6 layers) + k=614 (-59.1% non-emb)
    regimes = [
        ("24L_k614_(-55%_nonemb)", 4, 614),
        ("22L_k614_(-59%_nonemb)", 6, 614),
    ]

    for tag, n_drop, k_unif in regimes:
        print(f"\n=== Regime: {tag} ===")
        kept_naive = list(range(28 - n_drop))
        kept_bi = sorted(set(range(28)) - set(by_bi[:n_drop]))
        kept_agent = sorted(set(range(28)) - set(greedy_drop_order[:n_drop]))

        # Non-uniform per-layer MLP widths at EXACT same total MLP param budget
        kept_meta = [r for r in layers_meta if r["layer"] in kept_agent]
        top_mlp_layers = set(
            r["layer"] for r in sorted(kept_meta, key=lambda r: r["lolo_mlp_margin_drop"], reverse=True)[:6]
        )
        n_kept = len(kept_agent)
        k_high = min(3072, int(round(k_unif * 1.8)))
        rem_total = k_unif * n_kept - k_high * len(top_mlp_layers)
        k_low = max(128, int(round(rem_total / (n_kept - len(top_mlp_layers)))))
        nonunif_widths = [k_high if l in top_mlp_layers else k_low for l in kept_agent]

        specs = [
            ("naive_last_wanda", "wanda_struct", kept_naive, [k_unif] * n_kept, target_calib, True),
            ("shortgpt_bi_ridge", "seq_ridge", kept_bi, [k_unif] * n_kept, target_calib, True),
            ("agentic_stock_ridge_target", "seq_ridge", kept_agent, [k_unif] * n_kept, target_calib, True),
            ("agentic_stock_ridge_mixed", "seq_ridge", kept_agent, [k_unif] * n_kept, mixed_calib, True),
            ("agentic_nonuniform_ridge", "seq_ridge", kept_agent, nonunif_widths, target_calib, False),
        ]

        for label, method, k_layers, widths, c_texts, is_stock in specs:
            stu, info = compress_model(
                teacher, tok, method=method,
                kept_layers=k_layers, intermediate_sizes=widths,
                calib_texts=c_texts, ridge_alpha=ridge_alpha, device=device,
            )
            ev = full_evaluate(stu, tok, test, caps, GENERAL_EVAL_TEXTS, device=device)

            stock_verified = False
            disk_mb = None
            if is_stock and label == "agentic_stock_ridge_mixed":
                with tempfile.TemporaryDirectory() as td:
                    stu.save_pretrained(td)
                    disk_mb = round(dir_size_mb(td), 1)
                    reloaded = AutoModelForCausalLM.from_pretrained(td, dtype=torch.bfloat16).to(device)
                    r_check = evaluate_binary_choice(reloaded, tok, test[:16], device=device)
                    r_orig = evaluate_binary_choice(stu, tok, test[:16], device=device)
                    assert abs(r_check["mean_margin"] - r_orig["mean_margin"]) < 1e-2, (
                        f"Reload mismatch: {r_check} vs {r_orig}"
                    )
                    stock_verified = True
                    del reloaded

            row = {
                "regime": tag,
                "method": label,
                "stock_compatible": is_stock,
                "stock_reload_verified": stock_verified,
                "disk_size_mb": disk_mb,
                "kept_layers": k_layers,
                "intermediate_sizes": widths,
                **info,
                **ev,
            }
            results["runs"].append(row)
            print(
                f"  {label:27s} | t={info['compress_time_s']:4.1f}s | non_emb={ev['params_non_emb']/1e6:5.1f}M | "
                f"top1={ev['target_acc_top1']:.3f} | 2way={ev['target_acc_2way']:.3f} | "
                f"mass={ev['target_valid_mass']:.3f} | mgn={ev['target_margin']:5.2f} | "
                f"ppl={ev['general_ppl']:7.2f} | tok/s={ev['throughput_tok_s']:4.0f}"
                + (f" | disk={disk_mb}MB (stock OK)" if stock_verified else "")
            )
            del stu
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()

    # Phase 3: Depth-Cliff Recovery Test (22L_k614 + 60s LoRA KD AND 18L_k922 + 60s LoRA KD)
    print("\n=== Phase 3: Hybrid Depth+Width + 60s LoRA KD Healing ===")
    kept_22 = sorted(set(range(28)) - set(greedy_drop_order[:6]))
    stu, c_info = compress_model(
        teacher, tok, method="seq_ridge",
        kept_layers=kept_22, intermediate_sizes=[614] * len(kept_22),
        calib_texts=target_calib, ridge_alpha=ridge_alpha, device=device,
    )
    stu, h_info = heal_down_proj_kd(
        stu, teacher, tok, calib_texts=target_calib,
        time_budget_s=60.0, lr=2e-4, batch_size=8, device=device, lora_rank=16,
    )
    ev = full_evaluate(stu, tok, test, caps, GENERAL_EVAL_TEXTS, device=device)
    row = {
        "regime": "22L_k614_(-59%_nonemb)",
        "method": "agentic_stock_ridge+lora60s",
        "stock_compatible": True,
        "kept_layers": kept_22,
        "intermediate_sizes": [614] * len(kept_22),
        **c_info,
        **h_info,
        "total_time_s": c_info["compress_time_s"] + h_info["heal_time_s"],
        **ev,
    }
    results["runs"].append(row)
    print(
        f"  {'agentic_stock_ridge+lora60s':27s} | total_t={row['total_time_s']:4.1f}s | non_emb={ev['params_non_emb']/1e6:5.1f}M | "
        f"top1={ev['target_acc_top1']:.3f} | 2way={ev['target_acc_2way']:.3f} | "
        f"mass={ev['target_valid_mass']:.3f} | mgn={ev['target_margin']:5.2f} | "
        f"ppl={ev['general_ppl']:7.2f} | tok/s={ev['throughput_tok_s']:4.0f}"
    )
    del stu
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    out_path = "results/exp2_agentic_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Exp 2] Saved all results to {out_path}")


if __name__ == "__main__":
    main()
