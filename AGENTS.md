# AGENTS.md — Coding Agent Guide for `weight-space-compression`

This file provides structured context, invariants, and workflows for AI coding agents working in this repository.

## 1. Purpose & Core Methods
This repository investigates **structured weight-space compression** of modern SwiGLU Transformers (`Qwen3ForCausalLM`, `GraniteForCausalLM`, and compatible Llama-family architectures) into genuinely smaller, **100% stock HuggingFace-compatible** checkpoints (`reload_diff = 0.0`).

Two complementary frameworks are implemented:
1. **FlowFold (`src/flowfold.py`, `experiments/run_flowfold_study.py`) — Non-Linear Curved-Metric Manifold Folding:**
   - Single self-supervised teacher pass extracts diagonal Empirical Fisher curvature $`D_\ell`$, Curved Flow Sensitivity $`S_\ell`$, and $`L \times L`$ Linear CKA similarity.
   - Activation-manifold **Sinkhorn-Knopp Optimal Transport** computes sign-aligned barycenter offsets of dropped neurons on the post-SiLU functional manifold.
   - **Chained Joint Non-Linear Block Synthesis** (zero full-model backprop!) starts from GPU trace-normalized Anisotropic Curved Fisher-Damped Ridge (fit strictly on an `85%` internal split) and optimizes structured manifold gates ($`\beta_g, \beta_u`$), SiLU sharpness ($`s_g, s_u`$), low-rank bends ($`BA`$), and `o_proj` (when folding depth) guarded by a `15%` held-out validation split, folding cleanly back into stock `nn.Linear`.
   - Optional **pure-PyTorch `float32` LoRA Skew-KL + Cosine-Hidden micro-healing** (`_PureLoRALinear`, zero `peft`/`torchao` dependency) merges back algebraically into stock dense weights.
2. **Sequential Residual-Healing Anchored Ridge (`src/compress.py`, `experiments/colab_step3_compress_and_bench.py`) — Closed-Form Linear Baseline:**
   - Stream teacher and student hidden states layer-by-layer to keep GPU/unified RAM low.
   - Score MLP channels via structured Wanda ($`\|W_{\text{down}, :, j}\|_2 \cdot \|\tilde{h}_j\|_2`$) on propagated student activations.
   - Re-solve $`W_{\text{down}} \in \mathbb{R}^{d \times k}`$ in `float64` via `torch.linalg.solve` against the **post-block residual target** $`Y_{\text{target},\ell} = X_{\text{teacher},\ell+1} - \tilde{X}_\ell^{\text{mid}}`$ with trace-normalized damping $`\lambda_\ell = \alpha \cdot \mathrm{tr}(G)/k`$.

## 2. Hard Invariants (Do Not Break)
- **Hybrid `Qwen3_5ForCausalLM` Invariants (Gated DeltaNet + Full Attention):**
  - `Qwen3_5RMSNorm` is **zero-centered** (`output = norm(x) * (1.0 + weight)`), NOT `norm(x) * weight`. Any block-local RMSNorm simulation must detect `Qwen3_5RMSNorm` and add `1.0`.
  - `Qwen3_5TextModel` uses 3D mRoPE `position_ids` of shape `(3, B, S)` and distinct masks for `"full_attention"` (4D causal) vs `"linear_attention"` (2D padding mask or `None`).
  - Pure-PyTorch LoRA healing (`_PureLoRALinear`) must include `["in_proj_qkv", "in_proj_z", "out_proj"]` alongside standard `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` so both Gated DeltaNet and Full Attention blocks adapt cleanly.
- **High-N Statistical Evaluation (`src/eval_suite_large.py`):** Always log exact 95% Wilson CIs and item-level boolean arrays (`qwen35_27b_items_*.json`) so exact paired McNemar $`p`$-values can be verified reproducibly. Always pass `enable_thinking=False` to `apply_chat_template` on Qwen3.5 models during fast non-CoT/concise benchmarks.
- **GitHub Markdown Math Hygiene:** Always use `` $`...`$ `` for inline math and unindented top-level ```` ```math ```` blocks for display math. Always verify every `.md` file via `python3 scripts/check_github_markdown.py` (which validates against GitHub's live `/markdown` API) before committing.
- **Native Dtype on Turing (`sm_75` / T4):** Never rely on `torch.cuda.is_bf16_supported()` alone — T4 emulates BF16 ~8–10× slower than native FP16 Tensor Cores. Always check `major >= 8` before enabling BF16.
- **Host RAM & VRAM Hygiene on 12 GB-RAM GPUs:** Load teacher directly into GPU (`device_map={"": 0}`), shrink student layers on GPU before moving to CPU, and clear local `teacher` references before invoking GC in `micro_heal_student`.
- **Strict 3-Way Split Hygiene:** Never tune `ridge_alpha`, layer drop schedules, or channel widths on `test` splits (`ARC-Challenge test`, `MMLU test`, `Locked Test (256)`). Use `train`/`calib` for activation statistics and `validation`/`dev` for architecture/hyperparameter search only.
- **Unrestricted Full-Vocab Sanity Check:** Never report 2-way/4-way accuracy alone. Always log unrestricted full-vocabulary top-1 accuracy (`acc_top1_vocab`) and valid-token probability mass (`valid_prob_mass`) to catch output-space collapse.
- **100% Stock HuggingFace Compatibility:** Any deployable compressed model must pass `save_pretrained()` → `AutoModelForCausalLM.from_pretrained()` reload with `< 1e-2` logit margin parity. Remember to update:
  - `config.intermediate_size`
  - `config.num_hidden_layers`
  - `config.layer_types` (sliced to `kept_layers` if present)
  - `layer.self_attn.layer_idx = new_idx` (for KV-cache indexing during `generate()`).
- **Numerical Precision:** Always accumulate the Gram matrix $`G = \tilde{H}_S^\top \tilde{H}_S`$ and solve `torch.linalg.solve` in `float64` (on CPU for Apple MPS, which lacks `float64`; on CUDA/CPU for NVIDIA GPUs—note Ada/L4 GPUs throttle FP64, so CPU `float64` or CUDA `float32` is ~10× faster than L4 CUDA `float64`).
- **Padding Hygiene:** Use `padding_side="left"` whenever slicing final-token logits (evaluation and LoRA KL distillation) so pad tokens are never evaluated or distilled.

## 3. Repository Map
- `src/tasks.py` — Disjoint `Calib/Dev/Locked Test` Entity-Role Binding + World Capitals + General English prose.
- `src/compress.py` — Core `Qwen3ForCausalLM` structured compression toolkit (`naive_slice`, `magnitude`, `neuron_fold`, `wanda_struct`, `seq_ridge`, `fold_ridge`, `heal_down_proj_kd`).
- `src/profiler.py` — Layer-wise Block Influence, MLP energy, and Dev LOLO sensitivity profiler.
- `src/eval.py` — Unrestricted top-1, valid mass, margin, PPL, and throughput harness.
- `experiments/exp1_compression_frontier.py` — Local Apple M1 / GPU `Qwen3-0.6B` width sweep + 2×2 specificity + LoRA KD.
- `experiments/run_profiler.py` & `experiments/exp2_agentic_weight_surgery.py` — `Qwen3-0.6B` greedy Dev depth+width surgery.
- `experiments/run_granite_all.py` (wraps `colab_step1..3`) — Full `ibm-granite/granite-4.2-3b` (Aug 2026) CUDA study on ARC-Challenge, MMLU, and WikiText-2.
- `experiments/make_plots.py` & `experiments/make_granite_plots.py` — Regenerate all 7 figures in `results/figures/` from `results/*.json`.
- `results/` — Ground-truth JSON outputs and PNG figures from all reported runs.
- `docs/` — `blog_article.md` (narrative deep dive), `experiment_report.md` (technical report), `research_synthesis.md` (2022–2026 literature survey).

## 4. Standard Commands
```bash
# Environment setup
uv sync

# Study 1: Qwen3-0.6B (runs on Apple M1 8GB MPS or any CUDA GPU)
uv run python -m experiments.exp1_compression_frontier
uv run python -m experiments.run_profiler
uv run python -m experiments.exp2_agentic_weight_surgery
uv run python -m experiments.make_plots

# Study 2: IBM Granite-4.2-3B (requires >=16GB CUDA GPU, e.g. Colab L4/T4/A100)
uv run python experiments/run_granite_all.py
uv run python -m experiments.make_granite_plots
```

## 5. Safe Extension Ideas for Agents
- Add alternating closed-form updates for `(W_gate, W_up)` alongside `W_down`.
- Add GQA attention-head pruning and SliceGPT-style RMSNorm orthogonal hidden-dim slicing.
- Port `src/compress.py` to a model-agnostic wrapper supporting `LlamaForCausalLM`, `GraniteForCausalLM`, `Qwen3ForCausalLM`, and `MistralForCausalLM` via a unified MLP/layer accessor.
