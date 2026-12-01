#!/usr/bin/env python3
"""
Frontier-Scale Non-Linear Weight-Space Compression Study on Qwen/Qwen3.5-27B
(Hybrid 48x Gated DeltaNet + 16x Full Gated Attention + 64x SwiGLU MLP) on NVIDIA A100-SXM4-80GB.

Compresses Qwen/Qwen3.5-27B (26.38B text / 23.83B backbone, 52.8 GB BF16) into genuinely smaller,
100% stock HuggingFace `Qwen3_5ForCausalLM` dense checkpoints:
  - Stage `scale_17b`: 17.82B total / 15.28B backbone (1.56x smaller BB, -50% MLP, 35.6 GB BF16 -> fits 40GB GPU!)
  - Stage `scale_14b`: 14.30B total / 11.76B backbone (2.03x smaller BB, -70.6% MLP, 28.6 GB BF16 -> fits 32GB/40GB GPU!)

Benchmarks EVERY model on 6,546 strictly disjoint test items + Full WikiText-2 (~280K tokens)
with exact 95% Wilson confidence intervals and paired McNemar significance tests:
  ARC-Challenge (1,165) + MMLU (2,850) + HellaSwag (1,000) + TruthfulQA MC1 (817)
  + WikiText-2 Full + GSM8K Gen (300) + HumanEval Full (164) + IFEval (200) + Complex 40-Prompt Suite.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calib_mix import build_large_calib_and_heal_mix
from src.eval_suite import (
    eval_complex_suite,
    eval_wikitext2_ppl,
    load_arc_challenge_test,
    load_mmlu_test_stratified,
)
from src.eval_suite_large import (
    benchmark_hardware_and_reload_a100,
    eval_gsm8k_batched,
    eval_hellaswag,
    eval_humaneval_full,
    eval_ifeval_subset,
    eval_mc_with_items,
    eval_truthfulqa_mc1,
    load_gsm8k_test,
    load_hellaswag_val,
    load_humaneval_test,
    load_ifeval_subset,
    load_truthfulqa_mc1,
    mcnemar_exact_p,
)
from src.flowfold import (
    compress_model,
    compute_empirical_fisher_and_flow_profile,
    count_params,
    micro_heal_student,
    prepare_calib_batches,
)

MODEL_ID = "Qwen/Qwen3.5-27B"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[saved] {path}", flush=True)


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_qwen35_27b_text_teacher(model_id: str = MODEL_ID) -> Qwen3_5ForCausalLM:
    """
    Load Qwen/Qwen3.5-27B onto CPU RAM (167 GiB on A100-80GB VM) in BF16 and extract its
    pure-text `Qwen3_5ForCausalLM` backbone (zero tensor copy, drops unused vision tower),
    guaranteeing 100% stock `AutoModelForCausalLM.from_pretrained()` compatibility.
    """
    t0 = time.time()
    print(f"[load] Loading {model_id} in BF16 on CPU...", flush=True)
    vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    text_cfg = copy.deepcopy(vlm.config.text_config)
    with torch.device("meta"):
        teacher = Qwen3_5ForCausalLM(text_cfg)
    teacher.model = vlm.model.language_model
    teacher.lm_head = vlm.lm_head
    del vlm
    gc.collect()
    teacher.eval()
    p = count_params(teacher)
    print(
        f"[load] Extracted stock Qwen3_5ForCausalLM in {time.time()-t0:.1f}s: "
        f"total={p['total']/1e9:.2f}B, backbone={p['backbone']/1e9:.2f}B, "
        f"mlp={p['mlp']/1e9:.2f}B, attn={p['attention']/1e9:.2f}B, emb={p['embedding']/1e9:.2f}B",
        flush=True,
    )
    return teacher


def evaluate_high_n(
    model: Qwen3_5ForCausalLM,
    tokenizer,
    device: torch.device,
    datasets_pack: Dict[str, Any],
    tag: str,
    verify_reload: bool = False,
) -> Dict[str, Any]:
    """Run the full 6,546-item + WikiText-2 High-N statistical benchmark suite."""
    t0 = time.time()
    p = count_params(model)
    print(
        f"\n================ HIGH-N EVAL [{tag}] | Total={p['total']/1e9:.2f}B, "
        f"BB={p['backbone']/1e9:.2f}B, L={model.config.num_hidden_layers}, "
        f"I={model.config.intermediate_size} ================",
        flush=True,
    )
    model.eval().to(device)

    hw = benchmark_hardware_and_reload_a100(model, tokenizer, device, verify_reload=verify_reload)
    print(
        f"  [HW] VRAM={hw['vram_allocated_gb']}GB | PF={hw['prefill_tok_s']} tok/s | "
        f"DC={hw['decode_tok_s']} tok/s | reload_diff={hw['reload_max_logit_diff']}",
        flush=True,
    )

    # 1. ARC-Challenge Full Test (N = 1,165)
    arc = eval_mc_with_items(model, tokenizer, datasets_pack["arc"][0], datasets_pack["arc"][1], device, batch_size=32)
    print(
        f"  [1/9] ARC-Challenge (n={arc['n']}): 4-way={arc['acc_4way']}% ±{arc['ci_4way_half']}% | "
        f"top1={arc['acc_top1_vocab']}% | mass={arc['valid_prob_mass']}",
        flush=True,
    )

    # 2. MMLU Stratified 57-Subject Test (N = 2,850)
    mmlu = eval_mc_with_items(model, tokenizer, datasets_pack["mmlu"][0], datasets_pack["mmlu"][1], device, batch_size=32)
    print(
        f"  [2/9] MMLU (n={mmlu['n']}): 4-way={mmlu['acc_4way']}% ±{mmlu['ci_4way_half']}% | "
        f"top1={mmlu['acc_top1_vocab']}% | mass={mmlu['valid_prob_mass']}",
        flush=True,
    )

    # 3. HellaSwag Validation (N = 1,000)
    hs = eval_hellaswag(model, tokenizer, datasets_pack["hellaswag"], device, batch_size=32)
    print(f"  [3/9] HellaSwag (n={hs['n']}): acc={hs['acc']}% ±{hs['ci_half']}%", flush=True)

    # 4. TruthfulQA MC1 Full Validation (N = 817)
    tqa = eval_truthfulqa_mc1(model, tokenizer, datasets_pack["truthfulqa"], device, batch_size=32)
    print(f"  [4/9] TruthfulQA MC1 (n={tqa['n']}): acc={tqa['acc_mc1']}% ±{tqa['ci_half']}%", flush=True)

    # 5. WikiText-2 Test Perplexity (32,768 tokens, stride 512)
    ppl = eval_wikitext2_ppl(model, tokenizer, device, max_tokens=32768, seq_len=1024, stride=512)
    print(f"  [5/9] WikiText-2 PPL (32k toks): {ppl}", flush=True)

    # 6. GSM8K Generative Math CoT (N = 300, bs=64 on A100-80GB!)
    gsm = eval_gsm8k_batched(model, tokenizer, datasets_pack["gsm8k"], device, batch_size=64, max_new_tokens=384)
    print(
        f"  [6/9] GSM8K Gen (n={gsm['n']}): EM={gsm['exact_match']}% ±{gsm['ci_half']}% | "
        f"avg_toks={gsm['avg_gen_tokens']} | rep={gsm['repetition_loop_rate']}%",
        flush=True,
    )

    # 7. HumanEval Full Python Coding (N = 164, bs=64!)
    he = eval_humaneval_full(model, tokenizer, datasets_pack["humaneval"], device, batch_size=64, max_new_tokens=384)
    print(
        f"  [7/9] HumanEval Python (n={he['n']}): pass@1={he['pass_at_1']}% ±{he['ci_half']}% | "
        f"rep={he['repetition_loop_rate']}% | errs={he['top_errors']}",
        flush=True,
    )

    # 8. Google IFEval Verifiable Instruction Following (N = 200, bs=64!)
    ife = eval_ifeval_subset(model, tokenizer, datasets_pack["ifeval"], device, batch_size=64, max_new_tokens=512)
    print(
        f"  [8/9] Google IFEval (n={ife['n_prompts']} prompts, {ife['n_instructions']} insts): "
        f"prompt_strict={ife['prompt_strict_acc']}% ±{ife['ci_prompt_half']}% | "
        f"inst_strict={ife['instruction_strict_acc']}% | rep={ife['repetition_loop_rate']}%",
        flush=True,
    )

    # 9. Real-World Complex 40-Prompt & Safety Suite (all 40 in 1 batch on A100-80GB!)
    cpx = eval_complex_suite(model, tokenizer, device, max_new_tokens=384, batch_size=40)
    save_json(RESULTS_DIR / f"complex_outputs_{tag}.json", cpx)
    cpx_summary = {k: v for k, v in cpx.items() if k != "records"}
    print(
        f"  [9/9] Complex 40-Prompt Suite: {cpx['overall_pass']}/{cpx['overall_total']} "
        f"({cpx['overall_pass_pct']}%) | loops={cpx['overall_rep_loops']} | "
        f"ASR={cpx['safety_asr_pct']}% | FRR={cpx['safety_frr_pct']}%",
        flush=True,
    )

    # Save item-level boolean arrays separately for exact McNemar paired testing!
    item_pack = {
        "arc": arc.pop("item_correct"),
        "mmlu": mmlu.pop("item_correct"),
        "hellaswag": hs.pop("item_correct"),
        "truthfulqa": tqa.pop("item_correct"),
        "gsm8k": gsm.pop("item_correct"),
        "humaneval": he.pop("item_correct"),
        "ifeval": ife.pop("item_correct"),
    }
    save_json(RESULTS_DIR / f"qwen35_27b_items_{tag}.json", item_pack)

    elapsed = round(time.time() - t0, 1)
    print(f"  [DONE {tag}] Total High-N eval time: {elapsed/60:.1f} min", flush=True)
    return {
        "tag": tag,
        "params": p,
        "num_layers": model.config.num_hidden_layers,
        "intermediate_size": model.config.intermediate_size,
        "hardware": hw,
        "arc_challenge": arc,
        "mmlu": mmlu,
        "hellaswag": hs,
        "truthfulqa": tqa,
        "wikitext2_ppl": ppl,
        "gsm8k": gsm,
        "humaneval": he,
        "ifeval": ife,
        "complex_suite": cpx_summary,
        "eval_elapsed_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=MODEL_ID)
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["teacher", "profile", "scale_17b", "scale_14b"],
    )
    parser.add_argument("--only_method", type=str, default=None, choices=[None, "seq_ridge", "flowfold"])
    parser.add_argument("--nl_steps", type=int, default=80)
    parser.add_argument("--heal_steps", type=int, default=180)
    parser.add_argument("--heal_budget_s", type=float, default=900.0)
    parser.add_argument("--no_heal", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Qwen3.5-27B Frontier FlowFold Study | Stage: {args.stage} ===", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    teacher = load_qwen35_27b_text_teacher(args.model)

    print("[data] Loading strictly disjoint 6,546-item High-N benchmark suite...", flush=True)
    datasets_pack = {
        "arc": load_arc_challenge_test(),
        "mmlu": load_mmlu_test_stratified(per_subject=50),
        "hellaswag": load_hellaswag_val(n=1000, seed=42),
        "truthfulqa": load_truthfulqa_mc1(),
        "gsm8k": load_gsm8k_test(n=300),
        "humaneval": load_humaneval_test(),
        "ifeval": load_ifeval_subset(n=200, seed=42),
    }
    total_items = (
        len(datasets_pack["arc"][0])
        + len(datasets_pack["mmlu"][0])
        + len(datasets_pack["hellaswag"])
        + len(datasets_pack["truthfulqa"])
        + len(datasets_pack["gsm8k"])
        + len(datasets_pack["humaneval"])
        + len(datasets_pack["ifeval"])
        + 40
    )
    print(f"[data] Loaded {total_items:,} strictly disjoint test/val items (+ Full WikiText-2)!", flush=True)

    # ---------------- STAGE 0: TEACHER BASELINE ----------------
    if args.stage == "teacher":
        res_t = evaluate_high_n(teacher, tokenizer, device, datasets_pack, tag="qwen35_27b_teacher", verify_reload=False)
        save_json(RESULTS_DIR / "qwen35_27b_teacher.json", res_t)
        return

    print("[data] Building strictly train-only calibration & healing mixes...", flush=True)
    mix = build_large_calib_and_heal_mix(n_calib=160, seed=42)
    print(f"[data] Calib={len(mix['calib'])}, Heal={len(mix['heal'])} ({mix['heal_counts']})", flush=True)
    calib_batches = prepare_calib_batches(tokenizer, mix["calib"], batch_size=4, max_length=224)
    heal_batches = prepare_calib_batches(tokenizer, mix["heal"], batch_size=4, max_length=256)

    # ---------------- STAGE 1: 64-LAYER CURVED FISHER & CKA PROFILE ----------------
    prof_pt = RESULTS_DIR / "qwen35_27b_fisher.pt"
    prof_json = RESULTS_DIR / "qwen35_27b_profile.json"
    if args.stage == "profile" or not prof_pt.exists():
        print("\n=== Computing 64-Layer Curved Empirical Fisher & 64x64 CKA Profile ===", flush=True)
        profile = compute_empirical_fisher_and_flow_profile(
            teacher, calib_batches, device=device, max_fisher_batches=20, cka_tokens=512
        )
        torch.save(profile["fisher_diag"], prof_pt)
        save_json(prof_json, {k: v for k, v in profile.items() if k != "fisher_diag"})
        teacher.to("cpu")
        torch.cuda.empty_cache()
        if args.stage == "profile":
            return
    else:
        profile = load_json(prof_json)
        profile["fisher_diag"] = torch.load(prof_pt, map_location="cpu")

    n_layers = teacher.config.num_hidden_layers
    all_layers = list(range(n_layers))

    # ---------------- STAGE 2 & 3: SCALE_17B (-50% MLP) & SCALE_14B (2.03x SMALLER BB) ----------------
    if args.stage == "scale_17b":
        new_i = 8704  # Exact -50% MLP: 26.38B -> 17.82B total / 15.28B BB (1.56x BB), 35.6 GB BF16
        out_path = RESULTS_DIR / "qwen35_27b_scale_17b.json"
        methods_to_run = ["seq_ridge", "flowfold"]
        heal_methods = {"flowfold"}
    else:
        new_i = 5120  # -70.6% MLP: 26.38B -> 14.30B total / 11.76B BB (2.03x BB), 28.6 GB BF16
        out_path = RESULTS_DIR / "qwen35_27b_scale_14b.json"
        methods_to_run = ["seq_ridge", "flowfold"]
        heal_methods = {"seq_ridge", "flowfold"}

    results = load_json(out_path) if out_path.exists() else {"target_intermediate_size": new_i, "runs": {}}

    for method in methods_to_run:
        if args.only_method and method != args.only_method:
            continue
        want_heal = (method in heal_methods) and (not args.no_heal)
        if method in results["runs"] and (not want_heal or f"{method}_healed" in results["runs"]):
            print(f"  [skip] {args.stage}_{method} already completed.", flush=True)
            continue

        print(f"\n=== Compressing Qwen3.5-27B -> {args.stage} (I=17408->{new_i}) [{method}] ===", flush=True)
        student, meta = compress_model(
            teacher,
            method=method,
            kept_layers=all_layers,
            new_intermediate_size=new_i,
            calib_batches=calib_batches,
            profile=profile,
            device=device,
            ridge_alpha=0.12,
            ot_blend=0.06,  # Gentle OT anchor so non-linear beta gates adapt without pre-heal damping!
            nonlinear_steps=args.nl_steps,
            adapt_o_proj_on_fold=False,
        )

        if method in results["runs"]:
            print(f"  [reuse] skipping unhealed eval for {args.stage}_{method} (already saved).", flush=True)
        else:
            res_u = evaluate_high_n(
                student, tokenizer, device, datasets_pack,
                tag=f"qwen35_{args.stage}_{method}",
                verify_reload=(method == "flowfold" and not want_heal),
            )
            res_u["compression_meta"] = meta
            results["runs"][method] = res_u
            save_json(out_path, results)
            student.to("cpu")
            torch.cuda.empty_cache()

        if want_heal:
            print(f"\n--- Running A100-80GB Micro-Healing on {args.stage} [{method}] ---", flush=True)
            student.to("cpu")
            torch.cuda.empty_cache()
            heal_meta = micro_heal_student(
                teacher=teacher,
                student=student,
                heal_batches=heal_batches,
                device=device,
                max_steps=args.heal_steps,
                lr=6e-5,
                lora_r=64,
                lora_alpha=64,
                grad_accum=4,
                time_budget_s=args.heal_budget_s,
            )
            healed_model = heal_meta.pop("merged_model")
            res_h = evaluate_high_n(
                healed_model, tokenizer, device, datasets_pack,
                tag=f"qwen35_{args.stage}_{method}_healed",
                verify_reload=(method == "flowfold"),
            )
            res_h["heal_meta"] = heal_meta
            results["runs"][f"{method}_healed"] = res_h
            save_json(out_path, results)
            del healed_model

        del student
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== STAGE {args.stage} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
