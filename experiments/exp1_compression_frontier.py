"""
Experiment 1: Weight-Space Compression Frontier, 2x2 Specificity Matrix,
and Closed-Form Ridge vs. Matched-Time LoRA Logit-KL Distillation.

Strict 3-way split hygiene:
  - Calib (128): activation collection & closed-form ridge / LoRA KD
  - Dev (128):   hyperparameter selection (ridge_alpha) ONLY
  - Test (256):  locked final evaluation (disjoint names & roles)

Saves full structured results to results/exp1_results.json.
"""

from __future__ import annotations
import gc
import json
import os
import time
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


def main():
    os.makedirs("results", exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "Qwen/Qwen3-0.6B"
    print(f"[Exp 1] Loading {model_id} on {device} (bfloat16)...")

    tok = AutoTokenizer.from_pretrained(model_id)
    teacher = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16
    )

    calib, dev, test = get_binding_splits(128, 128, 256, tokenizer=tok)
    caps = get_control_capitals(tokenizer=tok)
    target_calib_texts = [ex.prompt for ex in calib]
    # Mixed calibration: 96 target + 32 general prose (75% / 25% per D-Pruner)
    mixed_calib_texts = target_calib_texts[:96] + GENERAL_CALIB_TEXTS[:32]

    results = {
        "model_id": model_id,
        "device": device,
        "splits": {"calib": len(calib), "dev": len(dev), "test": len(test), "caps": len(caps)},
        "alpha_tuning_dev": [],
        "frontier_test": [],
        "lora_comparison_test": [],
    }

    # ------------------------------------------------------------------
    # 0. Teacher Baseline (Locked Test + Control + General PPL)
    # ------------------------------------------------------------------
    teacher.to(device).eval()
    teacher_eval = full_evaluate(teacher, tok, test, caps, GENERAL_EVAL_TEXTS, device=device)
    teacher.cpu()
    if device == "mps":
        torch.mps.empty_cache()
    results["teacher_test"] = teacher_eval
    print(
        f"[Teacher] non_emb={teacher_eval['params_non_emb']/1e6:.1f}M | "
        f"test_top1={teacher_eval['target_acc_top1']:.3f} | mass={teacher_eval['target_valid_mass']:.3f} | "
        f"margin={teacher_eval['target_margin']:.2f} | ctrl_top1={teacher_eval['ctrl_acc_top1']:.3f} | "
        f"ppl={teacher_eval['general_ppl']:.2f} | tok/s={teacher_eval['throughput_tok_s']:.0f}"
    )

    # ------------------------------------------------------------------
    # 1. Tune ridge_alpha on Dev ONLY (at 70% MLP pruning, k=922)
    # ------------------------------------------------------------------
    print("\n[Phase 1] Tuning trace-normalized ridge_alpha on Dev split (70% MLP pruned, k=922)...")
    best_alpha = 0.05
    best_score = -1.0
    for alpha in [0.005, 0.02, 0.05, 0.15]:
        stu, info = compress_model(
            teacher, tok, method="seq_ridge",
            kept_layers=list(range(28)), intermediate_sizes=[922] * 28,
            calib_texts=target_calib_texts, ridge_alpha=alpha, device=device,
        )
        dev_res = evaluate_binary_choice(stu, tok, dev, device=device)
        entry = {"alpha": alpha, **info, **dev_res}
        results["alpha_tuning_dev"].append(entry)
        print(
            f"  alpha={alpha:<5} | recon={info['mean_rel_recon_err']:.3f} | "
            f"dev_top1={dev_res['acc_top1_vocab']:.3f} | dev_2way={dev_res['acc_2way']:.3f} | "
            f"mass={dev_res['valid_prob_mass']:.3f} | margin={dev_res['mean_margin']:.2f}"
        )
        score = dev_res["acc_top1_vocab"] + 0.01 * dev_res["mean_margin"]
        if score > best_score:
            best_score = score
            best_alpha = alpha
        del stu
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    results["selected_alpha"] = best_alpha
    print(f"  -> Selected ridge_alpha={best_alpha} from Dev split.")

    # ------------------------------------------------------------------
    # 2. Compression Frontier Sweep on Locked Test (50%, 70%, 85% MLP pruned)
    # ------------------------------------------------------------------
    print("\n[Phase 2] Compression Frontier Sweep on Locked Test...")
    # MLP widths: 3072 -> 1536 (50%), 922 (70%), 460 (85%)
    width_configs = [
        ("50%_mlp", 1536),
        ("70%_mlp", 922),
        ("85%_mlp", 460),
    ]

    for tag, k in width_configs:
        print(f"\n--- Width Config: {tag} (intermediate_size={k}/3072) ---")
        method_specs = [
            ("naive_slice", "naive_slice", None),
            ("magnitude", "magnitude", None),
            ("neuron_fold", "neuron_fold", None),
            ("wanda_struct", "wanda_struct", target_calib_texts),
            ("fold_ridge", "fold_ridge", target_calib_texts),
            ("seq_ridge_target", "seq_ridge", target_calib_texts),
            ("seq_ridge_mixed", "seq_ridge", mixed_calib_texts),
        ]
        for label, m_name, c_texts in method_specs:
            stu, info = compress_model(
                teacher, tok, method=m_name,
                kept_layers=list(range(28)), intermediate_sizes=[k] * 28,
                calib_texts=c_texts, ridge_alpha=best_alpha, device=device,
            )
            ev = full_evaluate(stu, tok, test, caps, GENERAL_EVAL_TEXTS, device=device)
            row = {"config": tag, "intermediate_size": k, "method": label, **info, **ev}
            results["frontier_test"].append(row)
            print(
                f"  {label:17s} | t={info['compress_time_s']:5.1f}s | "
                f"top1={ev['target_acc_top1']:.3f} | 2way={ev['target_acc_2way']:.3f} | "
                f"mass={ev['target_valid_mass']:.3f} | mgn={ev['target_margin']:5.2f} | "
                f"ctrl={ev['ctrl_acc_top1']:.3f} | ppl={ev['general_ppl']:7.2f} | "
                f"tok/s={ev['throughput_tok_s']:.0f}"
            )
            del stu
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # 3. Matched-Time LoRA Logit-KL Distillation Comparison (at 70% MLP pruned, k=922)
    # ------------------------------------------------------------------
    print("\n[Phase 3] Closed-Form Ridge vs. Matched-Time (60s) LoRA Logit-KL Distillation (k=922)...")
    for init_method, do_lora in [
        ("wanda_struct", True),
        ("seq_ridge", True),
    ]:
        stu, c_info = compress_model(
            teacher, tok, method=init_method,
            kept_layers=list(range(28)), intermediate_sizes=[922] * 28,
            calib_texts=target_calib_texts, ridge_alpha=best_alpha, device=device,
        )
        stu, h_info = heal_down_proj_kd(
            stu, teacher, tok, calib_texts=target_calib_texts,
            time_budget_s=60.0, lr=2e-4, batch_size=8, device=device, lora_rank=16,
        )
        ev = full_evaluate(stu, tok, test, caps, GENERAL_EVAL_TEXTS, device=device)
        label = f"{init_method}+lora60s"
        row = {
            "config": "70%_mlp",
            "intermediate_size": 922,
            "method": label,
            **c_info,
            **h_info,
            "total_time_s": c_info["compress_time_s"] + h_info["heal_time_s"],
            **ev,
        }
        results["lora_comparison_test"].append(row)
        print(
            f"  {label:22s} | total_t={row['total_time_s']:5.1f}s (steps={h_info['heal_steps']}) | "
            f"top1={ev['target_acc_top1']:.3f} | 2way={ev['target_acc_2way']:.3f} | "
            f"mass={ev['target_valid_mass']:.3f} | mgn={ev['target_margin']:5.2f} | "
            f"ctrl={ev['ctrl_acc_top1']:.3f} | ppl={ev['general_ppl']:7.2f}"
        )
        del stu
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    out_path = "results/exp1_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Exp 1] Saved all results to {out_path}")


if __name__ == "__main__":
    main()
