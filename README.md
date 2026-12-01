# `weight-space-compression`

**Can we shrink a near-frontier LLM directly in weight space—going *beyond* pure linear algebra—while preserving real-world reasoning, agentic tool-use, math, science, and safety?**

This repository presents an open, fully reproducible research program spanning **non-linear curved-metric weight-space compression (`FlowFold`)**, **training-free (zero-SGD) closed-form linear compression (`Seq-Ridge`)**, and **lightweight single-GPU micro-healing**. Every method outputs **100% stock HuggingFace-compatible dense checkpoints** with zero custom adapters, verified bit-exact (`0.0` logit diff) save-and-reload parity, and real GPU memory/speed gains.

> **NEW — Frontier `Qwen/Qwen3.5-27B` High-N (`6,536` items) Breakthrough Study (`26.9B → 18.3B / 14.8B`):** [`docs/qwen35_27b_breakthrough.md`](docs/qwen35_27b_breakthrough.md)  
> **Full Non-Linear `FlowFold` Deep Dive (`Qwen3-4B`, intuition → math → iso-param law):** [`docs/flowfold_article.md`](docs/flowfold_article.md)  
> **Non-Linear Research Synthesis & Design Notes:** [`docs/nonlinear_research_synthesis.md`](docs/nonlinear_research_synthesis.md)  
> **Earlier Linear-Algebra Blog Article (Studies 1 & 2):** [`docs/blog_article.md`](docs/blog_article.md)  
> **For AI coding agents working in this repo:** [`AGENTS.md`](AGENTS.md)  
> **For the 2022–2026 literature survey:** [`docs/research_synthesis.md`](docs/research_synthesis.md)  
> **For the peer-reviewed Qwen3-0.6B technical report:** [`docs/experiment_report.md`](docs/experiment_report.md)

---

## Headline Results

### Study 4 (NEW — Frontier Scale, `6,536` Test Items): `Qwen/Qwen3.5-27B` (`26.9B → 18.3B & 14.8B`) on NVIDIA A100-80GB

Scaling **FlowFold** to a **27B hybrid Gated DeltaNet + Full Attention frontier model** (`50.1 GB` BF16 — too large for any 40 GB or 32 GB GPU) and benchmarking every model across **`6,536` strictly disjoint test items + `32K` WikiText-2** (`52,288` total scored evaluations!) with **95% Wilson CIs** and **exact paired McNemar $`p`$-values**:

![Qwen3.5-27B Frontier-Scale High-N Compression Frontier](results/figures/fig_q27b_1_highn_frontier.png)

![Qwen3.5-27B 14.82B 2.0x Backbone Apples-to-Apples Head-to-Head](results/figures/fig_q27b_3_headtohead_14b_2x.png)

| Model & Method (`Qwen/Qwen3.5-27B`, `64L`) | Total / BB | VRAM (PF tok/s) | ARC (`1,165`) 4-way / Top-1 | MMLU (`2,850`) 4-way / Top-1 | HellaSwag (`1,000`) | GSM8K (`300`) | HumanEval (`164`) | IFEval (`200`) P / I | Complex (`40`) (Loops) | Reload Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher (`I=17408`)** | 26.90B / 24.35B | 50.1 GB (`3481`) | **97.51%** / 97.51% | **87.16%** / 87.12% | **81.50%** | 61.0%* (0%) | **85.37%** | **81.5%** / **87.5%** | 72.5% (0) | stock |
| **`18.34B` (`-50%` MLP, `-8.56B` params — fits 40 GB GPU!)** | | | | | | | | | | |
| `seq_ridge` (Linear, 0 Heal) | 18.34B / 15.80B | 34.2 GB (`4539`) | 88.24% / 86.95% | 60.95% / 59.26% | 58.30% | **79.0%** (0%) | 37.20% | 31.5% / 70.5% | 60.0% (12) | stock |
| **`flowfold` (Non-Linear, 0 Heal)** | **18.34B / 15.80B** | **34.2 GB (`4510`)** | **88.93%** / **88.93%** | **61.44%** / **61.40%** | **60.00%** | 78.3% (0.3%) | **50.61%** (`+13.4`!) | **34.5%** / **71.8%** | **67.5%** (7) | stock |
| **`flowfold + 13m Heal` (Ours)** | **18.34B / 15.80B** | **34.2 GB (`4501`)** | **91.24%** / **91.24%** | **68.25%** / **68.21%** | **64.20%** | 75.3% (**0%**) | **53.05%** (`+15.9`!) | **53.5%** / **78.5%** | **75.0%** (**0**) | **0.0** |
| **`14.82B` (`1.98×` BB, `-12.08B` params — fits 32 GB GPU!)** | | | | | | | | | | |
| `seq_ridge + 15m Heal` (Linear) | 14.82B / 12.27B | 27.6 GB (`5325`) | 75.62% / 66.78% | 46.28% / 41.51% | 50.20% | 73.3% (1%) | 9.76% | 13.0% / 52.6% | 45.0% (15) | stock |
| **`flowfold + 15m Heal` (Ours)** | **14.82B / 12.27B** | **27.6 GB (`5320`)** | **78.03%** / **77.94%** | **50.67%** / **49.89%** | **51.80%** | **77.0%** (**0%**) | **11.59%** | **20.0%** / **60.6%** | **55.0%** (12) | **0.0** |

*Statistical Proof (Exact Paired McNemar across `6,496` items):* At `18.34B`, zero-heal `FlowFold` beats linear `Seq-Ridge` significantly (**`p = 1.35e-3`** pooled; **`+13.41 pts`** HumanEval **`p = 3.13e-4`**), and `FlowFold + 13m Heal` reaches **`91.24%` ARC**, **`53.05%` HumanEval**, and **`30/40 (75.0%)` Complex Suite (`0` loops, `0%` ASR, `0%` FRR)** (**`p = 4.58e-41`**). At `14.82B` (`~2.0×` smaller backbone), `FlowFold + 15m Heal` beats identical-budget `Seq-Ridge + 15m Heal` across every benchmark (**`p = 3.29e-14`** pooled; **`p = 5.85e-10`** on MMLU `n=2,850`; **`+11.16 pts`** unrestricted ARC top-1; **`2×`** Agentic tool-use `6/8` vs `3/8`). *Raw data:* [`results/qwen35_27b_*.json`](results/).

---

### Study 3 (Non-Linear `FlowFold` & Iso-Param Law): `Qwen/Qwen3-4B-Instruct-2507` on NVIDIA T4

Going **beyond linear algebra** (Wanda, Model Folding, Sequential Ridge) by combining **Curved Empirical Fisher & $`36 \times 36`$ CKA profiling**, **Activation-Manifold Sinkhorn Optimal Transport barycenters**, **Chained Joint Non-Linear SwiGLU Block Synthesis** (zero full-model backprop!), and optional **8-minute pure-PyTorch LoRA Skew-KL micro-healing** merged cleanly back into stock dense weights (`reload_diff = 0.0`):

![FlowFold Architecture Infographic](results/figures/fig_ff1_architecture_infographic.png)

![Compression Frontier and Iso-Parameter 2.00x Backbone Law](results/figures/fig_ff4_compression_frontier.png)

| Regime & Method | Total / BB | VRAM (PF / DC) | ARC 4-way (Top-1) | MMLU (Top-1) | Wiki2 PPL | GSM8K EM (Rep%) | Complex 40 (Loops) | Reload Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher (`36L, I=9728`)** | 4.02B / 3.63B | 7.55 GB (`2415 / 16.3`) | **90.04%** (89.7%) | **74.74%** (73.0%) | **12.17** | **96.0%** (0%) | **77.5%** (0) | stock |
| **Regime C (`36L, I=4864`, `-50%` MLP)** | | | | | | | | |
| `magnitude` / `model_folding` | 2.68B / 2.29B | 5.02 GB (`2744 / 18.1`) | 20.6%–22.6% (0.0%–0.5%) | 24.6%–26.1% | >66,935 | — | — | stock |
| `wanda_struct` | 2.68B / 2.29B | 5.02 GB (`2730 / 16.4`) | 63.52% (63.6%) | 41.05% (40.7%) | 33.63 | 20.0% (8%) | — | stock |
| `seq_ridge` (Linear SOTA) | 2.68B / 2.29B | 5.02 GB (`2881 / 18.6`) | 61.12% (59.7%) | 37.37% (31.1%) | 28.98 | 58.0% (0%) | 55.0% (8) | stock |
| **`flowfold` (Non-Linear, 0 Heal)** | **2.68B / 2.29B** | **5.03 GB (`2897 / 16.7`)** | **64.64%** (64.4%) | **41.58%** (40.5%) | **27.79** | **70.0%** (0%) | 50.0% (3) | stock |
| **`flowfold + 8.6m Heal` (Ours)** | **2.68B / 2.29B** | **5.00 GB (`2861 / 16.3`)** | **68.15%** (67.8%) | **45.44%** (38.1%) | 38.35 | **72.0%** (0%) | 52.5% (4) | **0.0** |
| **Regime A-Width (`36L, I=3200`, `1.99×` BB, Iso-Param)** | | | | | | | | |
| `seq_ridge` + 8.4m Heal | 2.22B / 1.83B | 4.15 GB (`3195 / 16.1`) | 49.10% (49.1%) | 33.51% (33.3%) | 99.20 | 42.0% (46%) | 52.5% (15) | stock |
| **`flowfold + 8.4m Heal` (Ours)** | **2.22B / 1.83B** | **4.15 GB (`3197 / 15.9`)** | **52.27%** (52.2%) | **36.84%** (36.8%) | **74.61** | **44.0%** (**2%**) | 50.0% (11) | **0.0** |
| **Regime A-Depth (`26L, I=5696`, `2.00×` BB, 10 Dropped)** | | | | | | | | |
| `seq_ridge` + Heal | 2.21B / 1.82B | 4.13 GB (`3476 / 23.9`) | 29.87% (30.0%) | 26.32% (26.1%) | 84.62 | 0.0% (28%) | 7.5% (31) | stock |
| **`flowfold` + Heal** | 2.21B / 1.82B | 4.13 GB (`3513 / 22.1`) | **33.05%** (33.1%) | **28.77%** (28.3%) | **79.40** | **10.0%** (12%) | 10.0% (30) | **0.0** |
| **Regime B (`20L, I=4032`, `3.18×` BB, 16 Dropped)** | | | | | | | | |
| `seq_ridge` (0 Heal) | 1.53B / 1.14B | 2.86 GB (`5353 / 31.8`) | 23.09% (1.6%) | 26.84% (0.0%) | 273.35 | 0.0% (68%) | 2.5% (23) | stock |
| **`flowfold + 7m Heal`** | 1.53B / 1.14B | 2.87 GB (`5110 / 29.4`) | 22.40% (21.1%) | 25.79% (20.2%) | 180.32 | 2.0% (78%) | 20.0% (34) | **0.0** |

*Key Takeaways:* (1) With **zero full-model backprop**, `FlowFold` beats linear `Seq-Ridge` by **`+12.0 pts` on GSM8K** (`70.0%` vs `58.0%`) and **`+9.48 pts` unrestricted MMLU top-1** at `-50%` MLP. (2) At identical **`2.00×` smaller backbone (`2.2B / 4.14 GB VRAM`)**, **depth-preserving `36L, I=3200`** obliterates depth-dropping `26L, I=5696` (`+19.2 pts` ARC, `+34.0 pts` GSM8K, `5×` Complex Suite, `50%` Deep Science) and **`FlowFold + 8.4m Heal` cuts GSM8K repetition loops `23×` vs linear `Seq-Ridge + 8.4m Heal` (`46% → 2%`)** while refusing `5/5` jailbreaks on manual audit. *Raw data:* [`results/flowfold_*.json`](results/) and [`results/complex_outputs_*.json`](results/).

---

### Study 1: Broad Real-World Benchmarks — `ibm-granite/granite-4.2-3b` (Aug 25, 2026) on NVIDIA L4

Shrinking **IBM Granite-4.2-3B** (`3.66B` total / `3.15B` backbone, 40 layers, `I=8192`) into genuinely smaller, **100% stock `GraniteForCausalLM`** models using only 192 calibration sequences (strictly disjoint from all test splits) and **zero SGD**:

![Granite-4.2-3B Public Benchmarks and L4 Speedup](results/figures/fig5_granite_benchmarks.png)

| Model Scale | Method | SGD? | Total / Backbone | VRAM | ARC-Challenge (1,172) | Unrestricted Top-1 | MMLU (570) | WikiText-2 PPL | L4 Prefill (Speedup) | L4 Decode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher** (`40L, 8192`) | `Granite-4.2-3B` | — | 3.66B / 3.15B | 7.32 GB | **72.2%** | 72.5% | **56.8%** | **19.42** | 6,529 tok/s (1.00×) | 20.9 tok/s |
| **2.90B** (`-30% MLP`) | `magnitude` | 0 | 2.90B / 2.39B | 5.81 GB | 22.5% | 9.4% | 24.9% | 2,337.3 | 7,131 (1.09×) | 21.3 tok/s |
| **2.90B** (`-30% MLP`) | `wanda_struct` | 0 | 2.90B / 2.39B | 5.81 GB | 60.7% | 59.0% | 40.7% | 34.36 | 7,198 (1.10×) | 20.7 tok/s |
| **2.90B** (`-30% MLP`) | `seq_ridge_general` (WT2) | 0 | 2.90B / 2.39B | 5.81 GB | 32.5% | 32.6% | 33.9% | **26.94** | 7,227 (1.11×) | 20.7 tok/s |
| **2.90B** (`-30% MLP`) | **`seq_ridge_mixed` (Ours)** | **0** | **2.90B / 2.39B** | **5.81 GB** | **66.3%** *(91.9%)* | **66.3%** | **43.7%** | **31.62** | **7,244 (1.11×)** | 20.6 tok/s |
| **2.40B** (`-50% MLP`) | `naive_slice` / `magnitude` | 0 | 2.40B / 1.89B | 4.80 GB | 22.4%–22.7% | 0.0%–2.0% | 26.8%–27.4% | >8,470 | 9,087 (1.39×) | 20.8 tok/s |
| **2.40B** (`-50% MLP`) | `wanda_struct` | 0 | 2.40B / 1.89B | 4.80 GB | 45.8% | 46.2% | 32.1% | 66.75 | 9,092 (1.39×) | 20.6 tok/s |
| **2.40B** (`-50% MLP`) | **`seq_ridge_mixed` (Ours)** | **0** | **2.40B / 1.89B** | **4.80 GB** | **53.9%** *(+8.1 pts)* | **54.2%** | **34.2%** | **48.46** | **9,136 (1.40×)** | 20.6 tok/s |
| **2.12B** (`34L, -50% MLP`) | **`shortgpt_bi_ridge`** | **0** | **2.12B / 1.60B (-49%)** | **4.24 GB** | **49.8%** | **49.4%** | **35.8%** | **57.23** | **10,561 (1.62×)** | **24.3 (1.16×)** |
| **2.12B** (`34L, -50% MLP`) | `agentic_stock_ridge_mixed` | 0 | 2.12B / 1.60B (-49%) | 4.24 GB | 47.4% | 47.0% | 31.4% | 90.49 | 10,572 (1.62×) | 24.1 (1.15×) |

*Raw data:* [`results/granite_results.json`](results/granite_results.json) and [`results/granite_profile.json`](results/granite_profile.json).

### Study 2: Single Algorithmic Capability — `Qwen/Qwen3-0.6B` on Apple M1 (8 GB)

Targeting a strictly non-lexical **2-Shot Entity-Role Binding** task (disjoint person names & occupation roles across `Calib=128`, `Dev=128`, `Locked Test=256`, scored via **unrestricted 151,936-token vocabulary top-1 accuracy**):

![Qwen3-0.6B Compression Frontier](results/figures/fig1_compression_frontier.png)

| Model | Stock HF? | Total / Non-Emb Params | Synth Time* | Unrestricted 151k Top-1 | Valid Prob Mass | M1 Prefill tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher (`Qwen3-0.6B`)** | Yes | 596.0M / 440.5M | — | **100.0%** | 0.998 | 673 (1.00×) |
| `wanda_struct` (85% MLP pruned) | Yes | 371.4M / 215.8M (-51%) | 23.7s (0 SGD) | 0.0% | 0.003 | 899 (1.34×) |
| **`seq_ridge_mixed` (85% MLP, Ours)** | **Yes** | **371.4M / 215.8M (-51%)** | **24.7s (0 SGD)** | **96.9%** | **0.987** | **904 (1.34×)** |
| `shortgpt_bi_ridge` (24L, `k=614`) | Yes | 351.9M / 196.3M (-55%) | 26.0s (0 SGD) | 14.5% | 0.069 | 981 (1.46×) |
| **`agentic_stock_ridge_mixed` (24L, `k=614`)** | **Yes** | **351.9M / 196.3M (-55%)** | **23.4s (0 SGD)** | **97.3%** | **0.901** | **983 (1.46×)** |
| **`agentic_stock_ridge + 60s LoRA` (22L, `k=614`)** | **Yes** | **335.5M / 180.0M (-59%)** | **86.1s** | **95.7%** | **0.796** | **1041 (1.55×)** |

*\*Agentic depth selection (24L/22L) uses a one-time amortized ~14-min Dev profiling/search pass on M1 MPS; width-only `seq_ridge` requires zero profiling. Raw data:* [`results/exp1_results.json`](results/exp1_results.json), [`results/exp2_agentic_results.json`](results/exp2_agentic_results.json), [`results/layer_profile_dev.json`](results/layer_profile_dev.json).

---

## Key Insights & Honest Verdict

1. **Sequential Residual-Healing Anchored Ridge works with zero SGD:** Re-solving $`W_{\text{down}}`$ layer-by-layer in closed form against the post-block residual target $`Y_{\text{target},\ell} = X_{\text{teacher},\ell+1} - \tilde{X}_\ell^{\text{mid}}`$ simultaneously projects dropped neurons onto surviving neurons *and* heals upstream pruning and dropped-layer drift.
2. **The Calibration Laser Effect:** Calibrating Ridge on Wikipedia prose alone drops WikiText-2 PPL to `26.94` on 2.90B Granite—nearly matching the teacher's `19.42`—but hurts ARC-Challenge (`32.5%`). A simple 2:1 mixed calibration (`ARC-train + WikiText-2`) recovers **`66.3%` ARC (91.9% of teacher)** while keeping PPL clean (`31.62`).
3. **Algorithmic Circuits Compress 5× Further Than World Knowledge:** Narrow in-context circuits survive **85% MLP deletion** (`96.9%` top-1 in 25s), whereas broad parametric knowledge (`ARC-Challenge`, `MMLU`) compresses cleanly to **~20–30% (`3.66B → 2.90B`, 92% ARC retention)** before hitting a superposition knowledge cliff at 50% MLP pruning.
4. **Leave "Healing Runway" When Dropping Layers:** On broad benchmarks (`Granite-4.2-3B` at `2.12B`), dropping middle-late low-BI layers (`L24–29`) beat greedy near-output dropping (`L38`) because Residual-Healing Ridge had 10 downstream layers left to repair the residual stream before `lm_head`.

---

## Reproducing All Experiments

### Requirements
- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- **Study 2 (`Qwen3-0.6B`):** Runs locally on any Apple Silicon Mac (8 GB RAM+) or CUDA GPU.
- **Study 1 (`Granite-4.2-3B`):** Requires a CUDA GPU with ≥16 GB VRAM (tested on Google Colab NVIDIA L4 24 GB).

### Setup
```bash
git clone https://github.com/patelvishwa112/weight-space-compression.git
cd weight-space-compression
uv sync
```

### Run Study 3 (`FlowFold` Non-Linear Compression on `Qwen/Qwen3-4B-Instruct-2507` — Colab T4/L4/A100)
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 experiments/run_flowfold_study.py --stage teacher
python3 experiments/run_flowfold_study.py --stage profile
python3 experiments/run_flowfold_study.py --stage regime_c --only_method flowfold --heal_regime_c --nl_steps 90 --heal_steps 150
python3 experiments/run_flowfold_study.py --stage regime_a_width --nl_steps 90 --heal_steps 150
python3 experiments/run_flowfold_study.py --stage regime_a --nl_steps 90 --heal_steps 220
python3 experiments/run_flowfold_study.py --stage regime_b --nl_steps 90 --heal_steps 150
python3 experiments/make_flowfold_plots.py
python3 scripts/check_github_markdown.py
```

### Run Study 2 (`Qwen/Qwen3-0.6B` — Local Mac / GPU)
```bash
uv run python -m experiments.exp1_compression_frontier
uv run python -m experiments.run_profiler
uv run python -m experiments.exp2_agentic_weight_surgery
uv run python -m experiments.make_plots
```

### Run Study 1 (`ibm-granite/granite-4.2-3b` — Colab L4 / CUDA GPU)
```bash
uv run python experiments/run_granite_all.py
uv run python -m experiments.make_granite_plots
```

---

## Repository Structure

```text
weight-space-compression/
├── AGENTS.md                         # Structured guide & invariants for AI coding agents
├── README.md                         # Human + agent overview, results, and reproduction guide
├── LICENSE                           # MIT License
├── pyproject.toml                    # Dependencies (PyTorch, Transformers, Datasets, Matplotlib)
├── src/
│   ├── compress.py                   # Structured SwiGLU compression + Seq-Ridge + Fold + LoRA KD
│   ├── profiler.py                   # Layer-wise Block Influence & LOLO sensitivity profiler
│   ├── eval.py                       # Unrestricted top-1, valid mass, margin, PPL, throughput
│   └── tasks.py                      # Disjoint Calib/Dev/Test splits (Entity-Role Binding + Capitals)
├── experiments/
│   ├── exp1_compression_frontier.py  # Qwen3-0.6B width sweep, 2x2 specificity, LoRA KD comparison
│   ├── run_profiler.py               # Qwen3-0.6B 28-layer Dev profiler
│   ├── exp2_agentic_weight_surgery.py# Qwen3-0.6B greedy Dev depth+width surgery + stock reload check
│   ├── run_granite_all.py            # One-command Granite-4.2-3B CUDA/Colab runner
│   ├── colab_step1_teacher.py        # Granite-4.2-3B teacher baseline (ARC, MMLU, WT2, L4 speed)
│   ├── colab_step2_profile.py        # Granite-4.2-3B 40-layer profile + greedy ARC-val search
│   ├── colab_step3_compress_and_bench.py # Granite-4.2-3B 2.90B / 2.40B / 2.12B compression suite
│   ├── make_plots.py                 # Generates fig1–fig4 (Qwen3-0.6B)
│   └── make_granite_plots.py         # Generates fig5–fig7 (Granite-4.2-3B)
├── docs/
│   ├── blog_article.md               # Full storytelling research article (intuition -> deep dive)
│   ├── experiment_report.md          # Peer-reviewed Qwen3-0.6B technical report
│   └── research_synthesis.md         # 2022–2026 literature synthesis
└── results/
    ├── granite_results.json          # Raw Granite-4.2-3B Colab L4 benchmark results
    ├── granite_profile.json          # Raw Granite-4.2-3B 40-layer profile
    ├── exp1_results.json             # Raw Qwen3-0.6B Exp 1 results
    ├── exp2_agentic_results.json     # Raw Qwen3-0.6B Exp 2 results
    ├── layer_profile_dev.json        # Raw Qwen3-0.6B 28-layer profile
    └── figures/                      # All 7 publication-ready PNG charts
```

## License
MIT License — see [`LICENSE`](LICENSE).
