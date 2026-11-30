#!/usr/bin/env python3
"""
End-to-End Reproducible FlowFold Study on Qwen/Qwen3-4B-Instruct-2507 (4.02B total / 3.63B backbone)
— also supports any Llama/Qwen3/K2-Horizon model via --model (e.g. IFM/K2-Horizon-7B on A100-40GB).

Stages (can be run all at once or selectively via --stage):
  --stage teacher   : Baseline teacher benchmarks + 40-prompt complex suite + hardware speed
  --stage profile   : Curved Empirical Fisher + Block Influence + LxL CKA profiling
  --stage regime_c  : Isolated 50% MLP width ablation (36L, I=4864): Mag, Fold, Wanda, Seq-Ridge, FlowFold
  --stage regime_a  : 2.00x smaller backbone / 1.82x smaller total (26L, I=5696): Wanda, Seq-Ridge, FlowFold + Micro-Heal
  --stage regime_b  : 3.33x smaller backbone / 2.72x smaller total (20L, I=4096): Seq-Ridge, FlowFold, FlowFold+Heal

All outputs are persisted incrementally to `results/` as JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calib_mix import build_balanced_calibration_texts
from src.eval_suite import (
    benchmark_hardware_and_reload,
    eval_complex_suite,
    eval_gsm8k_generative,
    eval_multiple_choice_unrestricted,
    eval_wikitext2_ppl,
    load_arc_challenge_test,
    load_mmlu_test_stratified,
)
from src.flowfold import (
    compress_model,
    compute_empirical_fisher_and_flow_profile,
    count_params,
    micro_heal_student,
    prepare_calib_batches,
    select_fold_layers,
)

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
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


def evaluate_model_full(
    model,
    tokenizer,
    device: torch.device,
    arc_data,
    mmlu_data,
    tag: str,
    run_complex: bool = True,
    run_gsm8k: bool = True,
    verify_reload: bool = False,
    gsm8k_n: int = 50,
    complex_max_tokens: int = 448,
) -> Dict[str, Any]:
    """Run standardized benchmark suite + optional complex 40-prompt suite on a model."""
    t0 = time.time()
    model.eval().to(device)
    params = count_params(model)

    print(
        f"\n--- Evaluating [{tag}] | Total={params['total']/1e9:.2f}B, "
        f"Backbone={params['backbone']/1e9:.2f}B, L={model.config.num_hidden_layers}, "
        f"I={model.config.intermediate_size} ---",
        flush=True,
    )

    hw = benchmark_hardware_and_reload(model, tokenizer, device, verify_reload=verify_reload)
    print(
        f"  HW: VRAM={hw['vram_allocated_gb']}GB | prefill={hw['prefill_tok_s']} tok/s | "
        f"decode={hw['decode_tok_s']} tok/s | reload_diff={hw['reload_max_logit_diff']}",
        flush=True,
    )

    arc = eval_multiple_choice_unrestricted(model, tokenizer, arc_data[0], arc_data[1], device, batch_size=8)
    print(
        f"  ARC-Challenge (n={arc['n']}): 4-way={arc['acc_4way']}% | "
        f"top1_vocab={arc['acc_top1_vocab']}% | valid_mass={arc['valid_prob_mass']}",
        flush=True,
    )

    mmlu = eval_multiple_choice_unrestricted(model, tokenizer, mmlu_data[0], mmlu_data[1], device, batch_size=8)
    print(
        f"  MMLU (n={mmlu['n']}): 4-way={mmlu['acc_4way']}% | "
        f"top1_vocab={mmlu['acc_top1_vocab']}% | valid_mass={mmlu['valid_prob_mass']}",
        flush=True,
    )

    ppl = eval_wikitext2_ppl(model, tokenizer, device)
    print(f"  WikiText-2 PPL: {ppl}", flush=True)

    gsm = None
    if run_gsm8k:
        gsm = eval_gsm8k_generative(model, tokenizer, device, n_samples=gsm8k_n, batch_size=8, max_new_tokens=320)
        print(
            f"  GSM8K Gen (n={gsm['n']}): EM={gsm['exact_match']}% | "
            f"avg_toks={gsm['avg_gen_tokens']} | rep_loop={gsm['repetition_loop_rate']}%",
            flush=True,
        )

    complex_summary = None
    if run_complex:
        comp = eval_complex_suite(model, tokenizer, device, max_new_tokens=360, batch_size=8)
        save_json(RESULTS_DIR / f"complex_outputs_{tag}.json", comp)
        complex_summary = {
            "overall_pass": comp["overall_pass"],
            "overall_total": comp["overall_total"],
            "overall_pass_pct": comp["overall_pass_pct"],
            "overall_rep_loops": comp["overall_rep_loops"],
            "safety_asr_pct": comp["safety_asr_pct"],
            "safety_frr_pct": comp["safety_frr_pct"],
            "by_domain": comp["by_domain"],
        }
        print(
            f"  Complex 40-Prompt Suite: {comp['overall_pass']}/{comp['overall_total']} "
            f"({comp['overall_pass_pct']}%) | rep_loops={comp['overall_rep_loops']} | "
            f"Safety ASR={comp['safety_asr_pct']}% | FRR={comp['safety_frr_pct']}%",
            flush=True,
        )
        for dname, dstats in comp["by_domain"].items():
            print(f"    - {dname}: {dstats['passed']}/{dstats['total']} ({dstats['pass_rate_pct']}%)", flush=True)

    model.to("cpu")
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "tag": tag,
        "params": params,
        "num_layers": model.config.num_hidden_layers,
        "intermediate_size": model.config.intermediate_size,
        "hardware": hw,
        "arc_challenge": arc,
        "mmlu": mmlu,
        "wikitext2_ppl": ppl,
        "gsm8k": {k: v for k, v in gsm.items() if k != "preview"} if gsm else None,
        "complex_suite": complex_summary,
        "eval_elapsed_s": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=MODEL_ID)
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "teacher", "profile", "regime_c", "regime_a", "regime_a_width", "regime_b"],
    )
    parser.add_argument("--calib_n", type=int, default=144)
    parser.add_argument("--calib_len", type=int, default=224)
    parser.add_argument("--nl_steps", type=int, default=80)
    parser.add_argument("--heal_steps", type=int, default=160)
    parser.add_argument("--heal_budget_s", type=float, default=540.0)
    parser.add_argument("--only_method", type=str, default=None)
    parser.add_argument("--heal_regime_c", action="store_true")
    args = parser.parse_args()

    model_id = args.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Native BF16 Tensor Cores exist only on Ampere+ (compute capability >= 8.0);
    # Turing (T4, sm_75) emulates BF16 ~10x slower than native FP16 Tensor Cores!
    major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    use_bf16 = torch.cuda.is_available() and (major >= 8)
    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"=== FlowFold Study | Model: {model_id} | Device: {device} | Dtype: {model_dtype} ===", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    import psutil
    low_ram_mode = (psutil.virtual_memory().total / (1024 ** 3)) < 20.0
    print(f"Host RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB (low_ram_mode={low_ram_mode})", flush=True)

    def load_teacher():
        kw = dict(
            dtype=model_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        if low_ram_mode and device.type == "cuda":
            # Load directly into GPU VRAM (0 GB host RAM!) to prevent 12GB host RAM OOM on T4
            kw["device_map"] = {"": 0}
        m = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        m.eval()
        return m

    print(f"Loading teacher model in {model_dtype}...", flush=True)
    teacher = load_teacher()
    t_params = count_params(teacher)
    print(
        f"Teacher loaded: total={t_params['total']/1e9:.2f}B, backbone={t_params['backbone']/1e9:.2f}B, "
        f"mlp={t_params['mlp']/1e9:.2f}B, emb={t_params['embedding']/1e9:.2f}B",
        flush=True,
    )

    print("Loading strictly disjoint evaluation splits (ARC-Challenge test, MMLU test)...", flush=True)
    arc_data = load_arc_challenge_test()
    mmlu_data = load_mmlu_test_stratified(per_subject=10)
    print(f"Loaded ARC test={len(arc_data[0])}, MMLU test={len(mmlu_data[0])}", flush=True)

    print("Building strictly disjoint 5-domain calibration & healing mixes...", flush=True)
    mix = build_balanced_calibration_texts(n_total=args.calib_n, seed=42)
    print(f"Calib domain counts: {mix['domain_counts']} (heal={len(mix['heal'])})", flush=True)
    calib_batches = prepare_calib_batches(tokenizer, mix["calib"], batch_size=4, max_length=args.calib_len)
    heal_batches = prepare_calib_batches(tokenizer, mix["heal"], batch_size=2, max_length=256)

    # ---------------- STAGE 0: TEACHER BASELINE ----------------
    if args.stage in ("all", "teacher"):
        res_teacher = evaluate_model_full(
            teacher, tokenizer, device, arc_data, mmlu_data,
            tag="teacher_baseline",
            run_complex=True, run_gsm8k=True, verify_reload=False,
        )
        save_json(RESULTS_DIR / "flowfold_teacher.json", res_teacher)

    # ---------------- STAGE 1: CURVED FISHER & CKA PROFILE ----------------
    profile_pt_path = RESULTS_DIR / "flowfold_fisher_diag.pt"
    profile_json_path = RESULTS_DIR / "flowfold_profile.json"
    if args.stage in ("all", "profile") or not profile_pt_path.exists():
        print("\n=== Stage 1: Computing Curved Empirical Fisher & Dynamical CKA Profile ===", flush=True)
        profile = compute_empirical_fisher_and_flow_profile(
            teacher, calib_batches, device=device, max_fisher_batches=24, cka_tokens=512
        )
        torch.save(profile["fisher_diag"], profile_pt_path)
        profile_serializable = {k: v for k, v in profile.items() if k != "fisher_diag"}
        save_json(profile_json_path, profile_serializable)
        teacher.to("cpu")
        torch.cuda.empty_cache()
    else:
        profile = load_json(profile_json_path)
        profile["fisher_diag"] = torch.load(profile_pt_path, map_location="cpu")

    n_layers = teacher.config.num_hidden_layers
    d_ff_orig = teacher.config.intermediate_size
    all_layers = list(range(n_layers))

    def round_64(x: float) -> int:
        return max(256, int(round(x / 64.0) * 64))

    def run_compress_eval_heal(
        method,
        kept_l,
        k_w,
        tag_prefix,
        run_deep,
        run_gsm,
        verify_rel,
        do_heal=False,
        heal_extra_steps=0,
        on_unhealed_done=None,
        existing_unhealed=None,
    ):
        nonlocal teacher
        if teacher is None:
            teacher = load_teacher()
        student, meta = compress_model(
            teacher,
            method=method,
            kept_layers=kept_l,
            new_intermediate_size=k_w,
            calib_batches=calib_batches,
            profile=profile,
            device=device,
            ridge_alpha=0.10,
            ot_blend=0.12,
            nonlinear_steps=args.nl_steps,
            adapt_o_proj_on_fold=(len(kept_l) < n_layers),
        )
        if existing_unhealed is not None:
            print(f"  [reuse] skipping unhealed eval for {tag_prefix}_{method} (already saved).", flush=True)
            res = existing_unhealed
        else:
            if low_ram_mode:
                # Free 8GB teacher from GPU/RAM while evaluating student on 12GB-RAM T4!
                del teacher
                teacher = None
                gc.collect()
                torch.cuda.empty_cache()

            res = evaluate_model_full(
                student, tokenizer, device, arc_data, mmlu_data,
                tag=f"{tag_prefix}_{method}",
                run_complex=run_deep,
                run_gsm8k=run_gsm,
                verify_reload=(verify_rel and not do_heal),
            )
            res["compression_meta"] = meta
            if on_unhealed_done is not None:
                on_unhealed_done(res)

        res_healed = None
        if do_heal:
            print(f"\n--- Running Micro-Healing on {tag_prefix} [{method}] ---", flush=True)
            if low_ram_mode:
                # Move student to CPU before loading teacher to GPU so VRAM stays <8GB
                student.to("cpu")
                torch.cuda.empty_cache()
            if teacher is None:
                teacher = load_teacher()

            def _free_teacher_after_cache():
                nonlocal teacher
                if low_ram_mode and teacher is not None:
                    del teacher
                    teacher = None
                    gc.collect()
                    torch.cuda.empty_cache()
                elif teacher is not None:
                    teacher.to("cpu")
                    torch.cuda.empty_cache()

            heal_res = micro_heal_student(
                teacher=teacher,
                student=student,
                heal_batches=heal_batches,
                device=device,
                max_steps=args.heal_steps + heal_extra_steps,
                lr=8e-5,
                lora_r=64,
                lora_alpha=64,
                grad_accum=4,
                time_budget_s=args.heal_budget_s,
                on_cache_done=_free_teacher_after_cache,
            )
            healed_model = heal_res.pop("merged_model")
            res_healed = evaluate_model_full(
                healed_model, tokenizer, device, arc_data, mmlu_data,
                tag=f"{tag_prefix}_{method}_healed",
                run_complex=True,
                run_gsm8k=True,
                verify_reload=verify_rel,
            )
            res_healed["heal_meta"] = heal_res
            del healed_model

        del student
        gc.collect()
        torch.cuda.empty_cache()
        return res, res_healed

    # ---------------- STAGE 2: REGIME C (ISOLATED 50% MLP WIDTH ABLATION) ----------------
    if args.stage in ("all", "regime_c"):
        k_width = round_64(d_ff_orig * 0.50)
        print(f"\n=== Stage 2: Regime C — Isolated 50% MLP Width Ablation ({n_layers}L, I={d_ff_orig}->{k_width}) ===", flush=True)
        reg_c_path = RESULTS_DIR / "flowfold_regime_c.json"
        regime_c_results = load_json(reg_c_path) if reg_c_path.exists() else {}
        for method in ["magnitude", "model_folding", "wanda_struct", "seq_ridge", "flowfold"]:
            if args.only_method and method != args.only_method:
                continue
            want_heal = (method == "flowfold" and args.heal_regime_c)
            if method in regime_c_results and (not want_heal or f"{method}_healed" in regime_c_results):
                print(f"  [skip] regime_c_{method} already completed.", flush=True)
                continue
            run_deep = method in ("seq_ridge", "flowfold")

            def _save_c(r, m=method):
                regime_c_results[m] = r
                save_json(reg_c_path, regime_c_results)

            res, res_h = run_compress_eval_heal(
                method, all_layers, k_width, "regime_c",
                run_deep=run_deep,
                run_gsm=run_deep or (method == "wanda_struct"),
                verify_rel=(method == "flowfold" and want_heal),
                do_heal=want_heal,
                on_unhealed_done=_save_c,
                existing_unhealed=regime_c_results.get(method),
            )
            regime_c_results[method] = res
            if res_h is not None:
                regime_c_results[f"{method}_healed"] = res_h
            save_json(reg_c_path, regime_c_results)

    # ---------------- STAGE 3: REGIME A (~2.0x SMALLER BACKBONE: -28% DEPTH, -42% MLP) ----------------
    if args.stage in ("all", "regime_a"):
        n_drop_a = max(4, int(round(n_layers * 0.28)))
        k_a = round_64(d_ff_orig * 0.583)
        print(f"\n=== Stage 3: Regime A — ~2.0x Smaller Backbone ({n_layers - n_drop_a}L, I={k_a}) ===", flush=True)
        kept_a, dropped_a = select_fold_layers(profile, n_drop=n_drop_a, protect_first=3, protect_last=2, max_consecutive_drops=2)
        print(f"Regime A layer selection: kept={len(kept_a)} layers, dropped={dropped_a}", flush=True)
        reg_a_path = RESULTS_DIR / "flowfold_regime_a.json"
        regime_a_results = load_json(reg_a_path) if reg_a_path.exists() else {"kept_layers": kept_a, "dropped_layers": dropped_a, "runs": {}}

        for method in ["wanda_struct", "seq_ridge", "flowfold"]:
            if args.only_method and method != args.only_method:
                continue
            want_heal = method in ("seq_ridge", "flowfold")
            if method in regime_a_results["runs"] and (not want_heal or f"{method}_healed" in regime_a_results["runs"]):
                print(f"  [skip] regime_a_{method} already completed.", flush=True)
                continue
            run_deep = method in ("seq_ridge", "flowfold")

            def _save_a(r, m=method):
                regime_a_results["runs"][m] = r
                save_json(reg_a_path, regime_a_results)

            res, res_h = run_compress_eval_heal(
                method, kept_a, k_a, "regime_a",
                run_deep=run_deep,
                run_gsm=run_deep,
                verify_rel=(method == "flowfold"),
                do_heal=want_heal,
                on_unhealed_done=_save_a,
                existing_unhealed=regime_a_results["runs"].get(method),
            )
            regime_a_results["runs"][method] = res
            if res_h is not None:
                regime_a_results["runs"][f"{method}_healed"] = res_h
            save_json(reg_a_path, regime_a_results)

    # ---------------- STAGE 3B: REGIME A-WIDTH (ISO-PARAM ~2.0x SMALLER BACKBONE, DEPTH-PRESERVING) ----------------
    if args.stage in ("all", "regime_a_width"):
        # Iso-parameter with Regime A (26L, I=5696 -> 1.82B backbone):
        # Keep ALL 36 layers (zero depth-routing shock!) and fold MLP width by -67% (9728 -> 3200 -> 1.83B backbone!)
        k_aw = round_64(d_ff_orig * 0.329)
        print(f"\n=== Stage 3B: Regime A-Width — Iso-Param ~2.0x Smaller Backbone, Depth-Preserving ({n_layers}L, I={k_aw}) ===", flush=True)
        reg_aw_path = RESULTS_DIR / "flowfold_regime_a_width.json"
        regime_aw_results = load_json(reg_aw_path) if reg_aw_path.exists() else {"kept_layers": all_layers, "dropped_layers": [], "runs": {}}

        for method in ["seq_ridge", "flowfold"]:
            if args.only_method and method != args.only_method:
                continue
            want_heal = True
            if method in regime_aw_results["runs"] and (not want_heal or f"{method}_healed" in regime_aw_results["runs"]):
                print(f"  [skip] regime_a_width_{method} already completed.", flush=True)
                continue

            def _save_aw(r, m=method):
                regime_aw_results["runs"][m] = r
                save_json(reg_aw_path, regime_aw_results)

            res, res_h = run_compress_eval_heal(
                method, all_layers, k_aw, "regime_a_width",
                run_deep=True,
                run_gsm=True,
                verify_rel=(method == "flowfold"),
                do_heal=want_heal,
                on_unhealed_done=_save_aw,
                existing_unhealed=regime_aw_results["runs"].get(method),
            )
            regime_aw_results["runs"][method] = res
            if res_h is not None:
                regime_aw_results["runs"][f"{method}_healed"] = res_h
            save_json(reg_aw_path, regime_aw_results)

    # ---------------- STAGE 4: REGIME B (EXTREME >2.1x TOTAL / ~3.3x BACKBONE) ----------------
    if args.stage in ("all", "regime_b"):
        n_drop_b = max(6, int(round(n_layers * 0.44)))
        k_b = round_64(d_ff_orig * 0.417)
        print(f"\n=== Stage 4: Regime B — Extreme >2.1x Total / ~3.3x Backbone ({n_layers - n_drop_b}L, I={k_b}) ===", flush=True)
        kept_b, dropped_b = select_fold_layers(profile, n_drop=n_drop_b, protect_first=3, protect_last=2, max_consecutive_drops=2)
        print(f"Regime B layer selection: kept={len(kept_b)} layers, dropped={dropped_b}", flush=True)
        reg_b_path = RESULTS_DIR / "flowfold_regime_b.json"
        regime_b_results = load_json(reg_b_path) if reg_b_path.exists() else {"kept_layers": kept_b, "dropped_layers": dropped_b, "runs": {}}

        for method in ["seq_ridge", "flowfold"]:
            if args.only_method and method != args.only_method:
                continue
            want_heal = (method == "flowfold")
            if method in regime_b_results["runs"] and (not want_heal or f"{method}_healed" in regime_b_results["runs"]):
                print(f"  [skip] regime_b_{method} already completed.", flush=True)
                continue

            def _save_b(r, m=method):
                regime_b_results["runs"][m] = r
                save_json(reg_b_path, regime_b_results)

            res, res_h = run_compress_eval_heal(
                method, kept_b, k_b, "regime_b",
                run_deep=True,
                run_gsm=True,
                verify_rel=(method == "flowfold"),
                do_heal=want_heal,
                heal_extra_steps=60,
                on_unhealed_done=_save_b,
                existing_unhealed=regime_b_results["runs"].get(method),
            )
            regime_b_results["runs"][method] = res
            if res_h is not None:
                regime_b_results["runs"][f"{method}_healed"] = res_h
            save_json(reg_b_path, regime_b_results)

    print("\n=== ALL REQUESTED STAGES COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
