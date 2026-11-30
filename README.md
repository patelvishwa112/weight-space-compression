# `weight-space-compression`

**Can we shrink a modern LLM directly from its weight matrices—without days of knowledge distillation?**

This repository presents an open, fully reproducible experimental study of **training-free (zero-SGD) structured weight-space compression** and **agentic weight surgery**. Using closed-form linear algebra (**Sequential Residual-Healing Anchored Ridge**) and layer-wise weight-space profiling, we physically shrink pretrained SwiGLU Transformers into genuinely smaller, faster, **100% stock HuggingFace-compatible** checkpoints—with zero adapters, zero sparse masks, and zero gradient descent.

> **Start here for the full story (intuition → math → charts → verdict):** [`docs/blog_article.md`](docs/blog_article.md)  
> **For AI coding agents working in this repo:** [`AGENTS.md`](AGENTS.md)  
> **For the 2022–2026 literature survey:** [`docs/research_synthesis.md`](docs/research_synthesis.md)  
> **For the peer-reviewed Qwen3-0.6B technical report:** [`docs/experiment_report.md`](docs/experiment_report.md)

---

## Headline Results

We ran two complementary studies—one on a freshly released **August 2026 3.66B model** across standard public benchmarks, and one on a **0.6B model** targeting a single non-lexical algorithmic circuit—to map the exact boundary between what pure weight-space math can and cannot preserve.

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
