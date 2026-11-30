# Weight-Space Compression & Agentic Weight Surgery: Experimental Report

## Executive Summary
We investigate whether expensive multi-hour/multi-day knowledge distillation can be replaced by **direct weight-space math + a coding agent** to produce genuinely smaller, faster, 100% stock-compatible same-architecture models for a target capability. On **`Qwen/Qwen3-0.6B`** (`596.0M` total / `440.5M` non-embedding backbone, 28 layers, `intermediate_size=3072`) evaluated on a strictly non-lexical **2-Shot Entity-Role Binding** benchmark (disjoint person names and occupation vocabularies across `Calib=128`, `Dev=128`, `Locked Test=256`, scored via **unrestricted 151,936-token vocabulary top-1 accuracy** and valid-token probability mass):

1. **Closed-Form Weight-Space Math (`Sequential Residual-Healing Anchored Ridge`) Survives 85% MLP Deletion in 25 Seconds (Zero SGD):**
   At **85% MLP width compression** (`intermediate_size: 3072 → 460`, cutting **51.0% of non-embedding** / **37.7% of total** parameters and accelerating batched M1 MPS prefill by **1.34×–1.35×**), `naive_slice`, `magnitude`, `neuron_fold`, and `wanda_struct` all collapse to **`0.0%` unrestricted top-1 accuracy** (`valid_prob_mass ≤ 0.003`), whereas our training-free **`seq_ridge_mixed`** achieves **`96.9%` unrestricted top-1 accuracy** (`valid_prob_mass = 0.987`, `margin = +5.64`) in **24.7 seconds** on an Apple M1 laptop with **zero gradient steps**.
2. **Closed-Form Math Beats a Matched-Time (60s) LoRA Logit-KL Budget in 2.8× Less Time:**
   At 70% MLP pruning (`k=922`), **`seq_ridge` (31.3s, 0 SGD)** outperforms a matched-time **`wanda_struct + 60s LoRA Logit-KL Distillation` (86.6s, 14 AdamW steps on M1 MPS)** on Locked Test (`99.2%` vs. `96.9%` top-1; `+6.84` vs. `+5.93` logit margin). Combining both (**`seq_ridge + 60s LoRA`**, 93.2s) recovers **`100.0%` unrestricted top-1** with a higher logit margin (`+7.58`) than the unpruned teacher (`+7.25`). *(Note: 60s on M1 MPS corresponds to 14–15 steps, not converged multi-hour distillation.)*
3. **A Coding Agent Inspecting Weight-Space & Circuit Sensitivity Dramatically Beats Static Heuristics:**
   Our 28-layer weight-space profiler (one-time amortized cost: **`777.6s` / ~13 min** + ~1 min greedy Dev search) exposed why **ShortGPT Block Influence (`BI`) fails** on capability-targeted depth pruning: critical binding-circuit **Layer 13** has low cosine `BI = 0.0483` (6th lowest in the model) despite a massive Dev LOLO margin drop (`+6.42`). At **-55.4% non-embedding / -41.0% total** reduction (`24L, k=614`, `196.3M` non-emb / `351.9M` total, **1.46× M1 prefill speedup**, **671.2 MB**, 100% stock `Qwen3ForCausalLM` verified via `save_pretrained`/`from_pretrained`), `shortgpt_bi_ridge` collapses to **`14.5%` top-1**, while our **Agentic Greedy-Dev Depth+Width + Seq-Ridge** achieves **`97.3%` unrestricted top-1** (`margin = +7.66`) in **23.4s synthesis time (zero SGD)**. At **-59.1% non-embedding / -43.7% total** reduction (`22L, k=614`, `180.0M` non-emb / `335.5M` total, **1.55× M1 speedup**, **640.0 MB**), Agentic Stock Ridge hits **`90.2%` top-1** (0 SGD) and **`95.7%` top-1** with 60s LoRA healing.
4. **Honest Boundaries & Capability-Specificity:**
   On the orthogonal **World Capitals** control, `ctrl_acc_top1` falls from `87.8%` to `0.0%` while `ctrl_acc_2way` remains **`97.6%`** at 50% MLP (`82.9%` at 85% MLP)—showing that target-calibrated Ridge shifts the unrestricted output prior (`valid_mass ≤ 0.076`) rather than completely erasing latent factual ranking. Mixing 25% general prose into calibration (`seq_ridge_mixed`) cuts General English PPL by **10–12×** with minimal target accuracy trade-off (`+0.0%` at 50%, `-0.4%` at 70%, `+0.4%` at 85%, `-1.9%` at 22L), though General PPL remains elevated (`143–4,192` vs. teacher `28.4`).

---

## 1. Method: Residual-Healing Sequential Anchored Ridge + Agentic Depth/Width Surgery

### 1.1 Mathematical Formulation
For each kept Qwen3 SwiGLU layer $`\ell`$, given surviving (or folded) channel subset $`S`$ of size $`k < d_{\text{ff}}`$ and student post-attention residual state $`\tilde{X}_\ell^{\text{mid}}`$ on all valid calibration tokens ($`N_{\text{tokens}} \approx 8{,}500 > 2k`$, ensuring a well-conditioned Gram matrix):

```math
\tilde{H}_S = \mathrm{SiLU}\!\left(W_{\text{gate}, S}\,\mathrm{RMSNorm}(\tilde{X}_\ell^{\text{mid}})\right) \odot \left(W_{\text{up}, S}\,\mathrm{RMSNorm}(\tilde{X}_\ell^{\text{mid}})\right)
```

Instead of matching isolated teacher MLP outputs, we match the **post-block residual target**:

```math
Y_{\text{target}, \ell} = X_{\text{teacher}, \ell+1} - \tilde{X}_\ell^{\text{mid}}
```

and solve the **anchored ridge problem** in **float64 on CPU** via `torch.linalg.solve` with scale-invariant trace-normalized regularization $`\lambda_\ell = \alpha \cdot \frac{\mathrm{tr}(\tilde{H}_S^\top \tilde{H}_S)}{k}`$:

```math
\widehat{W}_{\text{down}} = \arg\min_{W \in \mathbb{R}^{d \times k}} \left\| W \tilde{H}_S^\top - Y_{\text{target}, \ell}^\top \right\|_F^2 + \lambda_\ell \left\| W - W_{\text{down}, S} \right\|_F^2
```

```math
\widehat{W}_{\text{down}} = \left( Y_{\text{target}, \ell}^\top \tilde{H}_S + \lambda_\ell W_{\text{down}, S} \right) \left( \tilde{H}_S^\top \tilde{H}_S + \lambda_\ell I_k \right)^{-1}
```

Key properties:
- **Zero SGD / zero backprop**, **zero extra parameters or adapters**, **100% stock `Qwen3ForCausalLM`** (verified via `save_pretrained` and `AutoModelForCausalLM.from_pretrained`, slicing `config.layer_types` and re-indexing `self_attn.layer_idx`).
- **Simultaneous upstream + dropped-layer healing:** When layer $`\ell-1`$ is dropped during depth pruning, $`X_{\text{student}}`$ skips $`\ell-1`$, so layer $`\ell`$'s residual target $`X_{\text{teacher}, \ell+1} - \tilde{X}_\ell^{\text{mid}}`$ automatically absorbs the dropped layer's representation delta in closed form.

### 1.2 Experimental Hygiene
- **Strict 3-way disjoint splits** (`src/tasks.py`): `Calib (128)`, `Dev (128)`, `Locked Test (256)` use strictly disjoint person names AND strictly disjoint occupation vocabularies, with reserved few-shot names (`Tom`, `Sam`, `Lisa`, `Amy`) that never appear in any split.
- **No 2-way metric trap:** Every model is scored on **unrestricted 151,936-token vocabulary top-1 accuracy** (`acc_top1_vocab`) and **valid-token probability mass** $`P(\text{correct}) + P(\text{wrong})`$, plus 2-way accuracy, logit margin, orthogonal Control Capitals (`n=41`), General English PPL (`n=16`), and real M1 MPS **batched prefill** throughput (`batch_size=8`, `tok/s`).
- **Dev-only hyperparameter & architecture selection:** Trace-normalized $`\alpha`$ was tuned on `Dev` at `k=922` (`0.005 → 0.992`, `0.02 → 0.992`, `0.05 → 1.000 [mgn 7.76]`, `0.15 → 1.000 [mgn 7.91]`, selecting `alpha=0.15`). All layer profiling and greedy layer-drop search touched `Calib` and `Dev` only.

---

## 2. Experiment 1: Width Compression Frontier & Matched-Time LoRA Comparison

**Teacher Baseline (`Qwen/Qwen3-0.6B`, `bfloat16` on Apple M1 MPS):**
`params_total = 596.0M` (tied embeddings = `155.6M`, 26.1%), `params_non_emb = 440.5M`, `params_mlp = 264.2M` (60.0% of non-emb), Locked Test `top1 = 100.0%`, `valid_mass = 0.998`, `margin = +7.25`, Control Capitals `top1 = 87.8%` (`2-way = 97.6%`), General PPL = `28.38`, Batched Prefill Throughput = `673 tok/s`.

### 2.1 Locked Test (`n=256`) Across 50%, 70%, and 85% MLP Pruning

| Compression | Method | Time (M1) | Total / Non-Emb | Top-1 (151k) | 2-Way | Valid Mass | Margin | Ctrl Top-1 (2-Way) | Gen PPL | M1 Prefill tok/s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0% (Teacher)** | `Qwen3-0.6B` | — | 596.0M / 440.5M | **100.0%** | 100.0% | 0.998 | +7.25 | 87.8% (97.6%) | 28.4 | 673 |
| **50% MLP** (`k=1536`) | `naive_slice` | 1.1s | 463.9M / 308.3M | 78.1% | 77.7% | 0.898 | +1.92 | 0.0% (95.1%) | 1,389 | 786 |
| **50% MLP** (`k=1536`) | `magnitude` | 1.5s | 463.9M / 308.3M | 0.0% | 51.6% | 0.000 | -0.03 | 0.0% (53.7%) | >1e7 | 799 |
| **50% MLP** (`k=1536`) | `neuron_fold` | 6.2s | 463.9M / 308.3M | 0.0% | 51.6% | 0.000 | -0.05 | 0.0% (51.2%) | >1e8 | 802 |
| **50% MLP** (`k=1536`) | `wanda_struct` | 24.7s | 463.9M / 308.3M | 72.3% | 71.9% | 0.961 | +1.18 | 0.0% (95.1%) | 1,378 | 791 |
| **50% MLP** (`k=1536`) | `fold_ridge` | 41.4s | 463.9M / 308.3M | 62.5% | 89.5% | 0.507 | +4.35 | 0.0% (73.2%) | 2.1e5 | 798 |
| **50% MLP** (`k=1536`) | **`seq_ridge_target`** | **39.7s** | **463.9M / 308.3M** | **99.6%** | **99.6%** | **0.997** | **+7.38** | 2.4% (97.6%) | 1,416 | 787 |
| **50% MLP** (`k=1536`) | **`seq_ridge_mixed`** | **35.6s** | **463.9M / 308.3M** | **99.6%** | **99.6%** | **0.997** | **+7.69** | 0.0% (97.6%) | **143** | 788 |
| **70% MLP** (`k=922`) | `naive_slice` | 1.5s | 411.1M / 255.5M | 0.0% | 43.0% | 0.017 | -0.48 | 0.0% (92.7%) | 4,458 | 851 |
| **70% MLP** (`k=922`) | `magnitude` / `neuron_fold` | 1.2–4.7s | 411.1M / 255.5M | 0.0% | 48–50% | 0.000 | -0.1 | 0.0% (51–54%) | >1e7 | 846 |
| **70% MLP** (`k=922`) | `wanda_struct` | 24.2s | 411.1M / 255.5M | 38.3% | 43.8% | 0.511 | -0.11 | 0.0% (92.7%) | 3,847 | 847 |
| **70% MLP** (`k=922`) | `fold_ridge` | 31.0s | 411.1M / 255.5M | 36.7% | 82.0% | 0.240 | +2.83 | 0.0% (63.4%) | 3.1e5 | 848 |
| **70% MLP** (`k=922`) | **`seq_ridge_target`** | **31.3s** | **411.1M / 255.5M** | **99.2%** | **99.2%** | **0.995** | **+6.84** | 0.0% (92.7%) | 4,015 | 852 |
| **70% MLP** (`k=922`) | **`seq_ridge_mixed`** | **29.3s** | **411.1M / 255.5M** | **98.8%** | **98.8%** | **0.995** | **+6.68** | 0.0% (92.7%) | **380** | **859** |
| **85% MLP** (`k=460`) | `naive` / `mag` / `fold` / `wanda` | 1–24s | 371.4M / 215.8M | **0.0%** | 43–50% | ≤0.003 | ≤0.06 | 0.0% (49–83%) | >9e4 | 904 |
| **85% MLP** (`k=460`) | `fold_ridge` | 26.9s | 371.4M / 215.8M | 13.3% | 63.3% | 0.114 | +0.89 | 0.0% (53.7%) | 1.9e5 | 898 |
| **85% MLP** (`k=460`) | **`seq_ridge_target`** | **27.5s** | **371.4M / 215.8M** | **96.5%** | **96.5%** | **0.985** | **+5.76** | 0.0% (82.9%) | 16,409 | **911** |
| **85% MLP** (`k=460`) | **`seq_ridge_mixed`** | **24.7s** | **371.4M / 215.8M** | **96.9%** | **96.9%** | **0.987** | **+5.64** | 0.0% (82.9%) | **1,330** | 904 |

### 2.2 Closed-Form Ridge vs. Matched-Time (60s) LoRA Logit-KL Distillation (`k=922`, 70% MLP Pruned)

| Method | Total Time | Grad Steps | Top-1 (151k) | Valid Mass | Margin | Gen PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `wanda_struct` (baseline) | 24.2s | 0 | 38.3% | 0.511 | -0.11 | 3,847 |
| `wanda_struct + 60s LoRA KD` | 86.6s | 14 | 96.9% | 0.997 | +5.93 | 3,639 |
| **`seq_ridge_target` (Ours, 0 SGD)** | **31.3s** | **0** | **99.2%** | **0.995** | **+6.84** | 4,015 |
| **`seq_ridge + 60s LoRA KD` (Hybrid)** | **93.2s** | **15** | **100.0%** | **0.996** | **+7.58** | 3,972 |

**Why did `neuron_fold` fail on SwiGLU while `seq_ridge` excelled?**
In SwiGLU, averaging two neurons' `gate` and `up` weights does **not** commute with the bilinear SiLU product: $`\mathrm{SiLU}(\frac{w_{g1}+w_{g2}}{2}x)\cdot(\frac{w_{u1}+w_{u2}}{2}x) \neq \frac{1}{2}[\mathrm{SiLU}(w_{g1}x)(w_{u1}x) + \mathrm{SiLU}(w_{g2}x)(w_{u2}x)]`$. Without calibration, this nonlinear distortion explodes hidden norms (`ppl > 1e8`). `fold_ridge` recovers substantial 2-way accuracy (`89.5%` at 50%), but keeping exact Wanda-selected SwiGLU channels and solving `W_down` via Residual-Healing Ridge (`seq_ridge`) achieves nearly half the reconstruction error at `alpha=0.15` (`0.061` vs. `0.113`) and `99.6%` top-1.

---

## 3. Experiment 2: Coding-Agent Weight-Space Profiling & Adaptive Depth + Width Surgery

### 3.1 Mechanistic Anatomy Discovered by the Agent (`Dev` Only)
Profiling all 28 layers (`results/layer_profile_dev.json`, one-time amortized discovery cost: **`777.6s` / ~13 min** on M1 MPS) revealed three distinct functional zones:
1. **Irreplaceable Foundation (Layers 0–2):** Dropping L0, L1, or L2 drops Dev accuracy to `0.0%–3.9%`. Layer 2 is a massive-activation scaling layer (`MLP_E = 71.92`, `Top35% = 100.0%`).
2. **Core Binding Circuit (Layers 4, 11, 13, 14, 15):** High Dev LOLO margin drops (`+4.78` to `+7.10`). Crucially, **Layer 13 has low Block Influence (`BI = 0.0483`)**, causing ShortGPT-BI to mistakenly prune it!
3. **Redundant / Anti-Helpful Late Layers (Layers 20–26):** Dropping L20, L24, L25, or L26 individually *increases* the binding margin (`-1.46` to `-2.40` drop).

### 3.2 Agentic Failure Diagnosis & Refinement
- **Exploratory Pass 1 (Falsified Hypothesis):** Naive one-shot LOLO dropped 10 layers including 7 consecutive late layers (`20–26`) simultaneously, causing residual-norm collapse before `lm_head` (`valid_prob_mass = 0.008`, `top1 = 0.0%`).
- **Pass 2 (Greedy Iterative Dev Search, ~1 min):** Dropping layers greedily one-by-one on `dev[:64]` produced drop order `[25, 20, 23, 22, 3, 24]` — automatically protecting Layer 26 and jumping to Layer 3 at Step 5 to prevent a consecutive late-layer cliff. On `dev[:64]`, margin peaked at **`+12.02`** (Step 2, `100%` top-1), stayed at `+11.11` (Step 4 / 24L, `100%` top-1), and finished at `+10.38` (Step 6 / 22L, `93.8%` top-1).

### 3.3 Locked Test (`n=256`) Results for Joint Depth + Width Compression

*(Synthesis times below are per-model closed-form compression times; one-time amortized discovery cost for the 28-layer Dev profile + 6-step greedy search is ~14 min on M1 MPS.)*

| Regime | Method | Stock HF? | Synth Time | Total / Non-Emb | Top-1 (151k) | 2-Way | Mass | Margin | Gen PPL | M1 Prefill tok/s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher** | `Qwen3-0.6B` (28L, 3072) | Yes | — | 596.0M / 440.5M | **100.0%** | 100.0% | 0.998 | +7.25 | 28.4 | 673 (1.00×) |
| **24L, k=614** (`-55.4%` non-emb / `-41.0%` total) | `naive_last_wanda` | Yes | 22.2s | 351.9M / 196.3M | 0.0% | 52.3% | 0.002 | +0.07 | 1.0e5 | 981 (1.46×) |
| **24L, k=614** | `shortgpt_bi_ridge` | Yes | 26.0s | 351.9M / 196.3M | 14.5% | 82.8% | 0.069 | +3.15 | 29,403 | 981 (1.46×) |
| **24L, k=614** | **`agentic_stock_ridge_target`** | **Yes** | **26.0s** | **351.9M / 196.3M** | **96.9%** | **96.5%** | **0.914** | **+8.18** | 20,081 | 982 (1.46×) |
| **24L, k=614** | **`agentic_stock_ridge_mixed`** | **Yes (671.2MB)** | **23.4s** | **351.9M / 196.3M** | **97.3%** | **97.3%** | **0.901** | **+7.66** | **2,643** | **983 (1.46×)** |
| **24L, k=614** | `agentic_nonuniform_ridge` | No | 26.2s | 351.9M / 196.3M | 96.1% | 96.1% | 0.909 | +8.22 | 10,010 | 980 (1.46×) |
| **22L, k=614** (`-59.1%` non-emb / `-43.7%` total) | `naive_last_wanda` | Yes | 20.9s | 335.5M / 180.0M | 0.0% | 55.5% | 0.001 | +0.23 | 4.9e5 | 1033 (1.53×) |
| **22L, k=614** | `shortgpt_bi_ridge` | Yes | 24.8s | 335.5M / 180.0M | 14.5% | 77.7% | 0.055 | +2.60 | 91,327 | 1037 (1.54×) |
| **22L, k=614** | **`agentic_stock_ridge_target`** | **Yes** | **24.5s** | **335.5M / 180.0M** | **90.2%** | **95.3%** | **0.771** | **+8.15** | 53,075 | 1035 (1.54×) |
| **22L, k=614** | `agentic_stock_ridge_mixed` | Yes (640.0MB) | 22.0s | 335.5M / 180.0M | 88.3% | 94.1% | 0.779 | +8.04 | **4,192** | 1038 (1.54×) |
| **22L, k=614** | `agentic_nonuniform_ridge` | No | 27.1s | 335.5M / 180.0M | 91.0% | 95.7% | 0.757 | +8.02 | 31,314 | 1040 (1.55×) |
| **22L, k=614** | **`agentic_stock_ridge + 60s LoRA`** | **Yes** | **86.1s** | **335.5M / 180.0M** | **95.7%** | **97.3%** | **0.796** | **+7.82** | 35,653 | **1041 (1.55×)** |

**Key Architectural Finding:** Once the coding agent selects the right kept layers and applies Residual-Healing Ridge, **100% stock uniform width (`97.3%` at 24L, `90.2%` at 22L)** matches non-uniform per-layer width (`96.1%` at 24L, `91.0%` at 22L), so deployable models do **not** need to sacrifice stock HuggingFace `AutoModelForCausalLM` compatibility!

---

## 4. Limitations & Scope
1. **Single Model & Single Seed:** Evaluated on `Qwen/Qwen3-0.6B` with seed `42`; larger scales (7B–70B) and multi-seed variance remain future work.
2. **Narrow Algorithmic Capability Scope:** All splits share a fixed 2-shot binding template with disjoint names/roles. Even with 25% general mixed calibration, General English PPL remains `5×–148×` worse than the dense teacher (`143–4,192` vs. `28.4`), confirming that aggressive (`>50%` backbone) zero-SGD weight-space compression is best suited for **specialized single-capability extractors**, not general-purpose assistants.
3. **Matched-Time vs. Converged Distillation:** Our 60s LoRA baseline completes 14–15 AdamW steps on M1 MPS; it demonstrates superior **speed-to-quality** of closed-form weight math under tight compute budgets, not superiority over multi-hour GPU distillation.
4. **Throughput Metric:** `tok/s` measures batched prefill (`batch_size=8`) on M1 MPS rather than single-token autoregressive KV-cache decode.
