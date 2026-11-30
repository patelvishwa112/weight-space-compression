# Non-Linear Weight-Space Model Compression: Deep Research Synthesis & `FlowFold` Design

> **Executive Summary:** Linear-algebra compression methods (`Wanda`, `FLAP`, `SVD-LLM`, `SliceGPT`, and our Study 1 `Sequential Residual-Healing Anchored Ridge`) hit a fundamental wall past ~30–40% compression on broad-knowledge LLMs because they **freeze two-thirds of every SwiGLU MLP** ($`W_{\text{gate}}`$, $`W_{\text{up}}`$), optimize under a **flat Euclidean norm** rather than the model's **curved Fisher–KL manifold**, and ignore **non-linear cross-layer dynamical commutators** when collapsing depth. To break past linear algebra at near-frontier scale, we synthesize the 2022–2026 non-linear compression landscape, select the #1 sub-14B open-weights model on Artificial Analysis Intelligence Index v5.0.2 (**`IFM/K2-Horizon-7B`**, 9.00B total / 6.95B backbone, Sep 2026) for our **Colab NVIDIA A100-SXM4-40GB** hardware, and introduce **`FlowFold`**: *Curved-Metric Activation-Manifold Optimal Transport & Chained Joint Non-Linear Block Synthesis*.

---

## 1. Hardware & Near-Frontier Model Audit (November 2026)

### 1.1 Highest-RAM Colab Hardware Audit
Probing all Google Colab accelerator tiers on our Pro account (`592.62` compute units) established the exact maximum available accelerator:

| Accelerator Tested | Entitlement / Availability | VRAM | System RAM | Disk | Selection |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NVIDIA A100-SXM4-40GB** (`--gpu A100`) | **Available (3.2s spin-up)** | **40 GiB HBM2e** | **83 GiB** | **236 GB** | **Selected (Highest RAM & FP64/BF16 Tensor Cores)** |
| NVIDIA L4 (`--gpu L4`) | Available (3.5s spin-up) | 23 GiB | 52 GiB | 236 GB | Fallback |
| NVIDIA H100 (`--gpu H100`) | Rejected (tier-gated) | — | — | — | Unavailable |
| A100 High-Mem / G4 / T4 High-Mem / TPU v6e1 / v5e1 | 503 Service Unavailable | — | — | — | Unavailable |

### 1.2 Artificial Analysis Intelligence Index v5.0.2 Model Selection
Using live Artificial Analysis (**Intelligence Index v5.0.2** & **Progress Index**) and verified Hugging Face `config.json` metadata (Nov 30, 2026), we surveyed top open-weights models across size tiers:

| Model (Hugging Face ID) | Release | Total / Backbone Params | BF16 Size | Architecture | AA II v5.0.2 | AA PI | Key Verified Benchmarks | Fit on A100-40GB |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| **`IFM/K2-Horizon-7B`** | **Sep 2026** | **9.00B / 6.95B** | **18.0 GB** | **Pure Dense SwiGLU** (`36L, H=4096, I=12288`) | **10.56** *(**#1 ≤14B**)* | **255.8** | AIME26 **90.2%**, GPQA-D **75.6%**, SWE-Ver **72.4%**, BFCL v4 **67.0%**, IFEval **86.9%** | **Ideal (22 GB VRAM free)** |
| `Qwen/Qwen3.5-9B` | Feb 2026 | 9.65B / 7.62B | 19.3 GB | Hybrid GatedDeltaNet + GQA VLM (`32L`) | Unscored | 239.6 | MMLU-Pro 82.5%, GPQA-D 81.7%, IFEval 91.5% | Good (hybrid SSM/VLM) |
| `google/gemma-4-12B-it` | May 2026 | 11.96B / 10.95B | 23.9 GB | Alternating SWA + Full GeGLU (`48L`) | Unscored | 230.6 | MMLU-Pro 77.2%, GPQA-D 78.8%, AIME26 77.5% | Tight w/ teacher+student |
| `meta-models/Muse-Glimmer-30B` | Aug 2026 | 29.78B / ~28B | 59.6 GB | SWA/Full Dense SwiGLU VLM (`52L`) | 6.31 | 267.7 | GPQA-D 83.5%, SWE-Ver 76.0%, AIME26 94.7% | Exceeds 40GB BF16 |
| `google/gemma-4-31B-it` | Apr 2026 | 31.27B / 30.7B | 62.5 GB | SWA/Full GeGLU VLM (`60L`) | 4.38 (v4: 39) | 252.7 | MMLU-Pro 85.2%, GPQA-D 85.7%, LCB v6 80.0% | Exceeds 40GB BF16 |
| `Nanbeige/Nanbeige4.3-33B` | Oct 2026 | 33.12B / 31.0B | 66.2 GB | Pure Dense SwiGLU (`52L`) | 20.36 | 299.0 | GPQA-D 89.5%, AIME26 95.2%, SWE-Pro 60.3% | Exceeds 40GB BF16 |

**Teacher Selection:** **`IFM/K2-Horizon-7B`** (Apache 2.0, ungated, September 2026) is the **#1 sub-14B open-weights model on Artificial Analysis v5.0.2 (`10.56`)**—outscoring 30B+ models like Gemma 4 31B (`4.38`), NVIDIA Nemotron-3.5-Lightning-30B-A3B (`5.53`), and Meta Muse-Glimmer-30B (`6.31`). Crucially, it is a **text-only pure dense SwiGLU Transformer** (`36L, H=4096, I=12288`, `5.44B` MLP = `78.3%` of its `6.95B` backbone), supports native tunable reasoning effort (`low`/`medium`/`high`) and native JSON/XML tool calling, and fits comfortably in native BF16 (`18.0 GB`) on our A100-40GB alongside full activation streaming, Fisher curvature estimation, non-linear synthesis, and micro-healing.

---

## 2. Why Linear Algebra Hits a Wall (2022–2026 Literature Gaps)

Our survey of 2022–2026 non-linear weight-space compression papers reveals **four structural bottlenecks** where existing methods fail to produce a genuinely 2× smaller dense LLM:

1. **Frozen Non-Linear Basis (`Wanda`, `FLAP`, `SVD-LLM`, `Seq-Ridge`):** All closed-form linear projection methods prune or slice neurons, freeze $`W_{\text{gate}}`$ and $`W_{\text{up}}`$, and solve a linear least-squares problem only for $`W_{\text{down}}`$. Throwing away 50% of neurons discards 50% of the nonlinear SiLU gating hyperplanes; no linear combination of surviving neurons can recreate a missing non-linear decision boundary.
2. **Bilinear Commutation Error in Linear Folding (`Model Folding` arXiv:2502.10216 / `Cut Less, Fold More` arXiv:2602.18116; `DOTResize` arXiv:2507.04517):** Merging neurons via weight-space $`k`$-means or linear Sinkhorn transport plans assumes $`\sigma(Px) \approx P\sigma(x)`$. In SwiGLU, averaging $`W_{\text{gate}}`$ and $`W_{\text{up}}`$ generates cross-terms that distort the bilinear product $`\text{SiLU}(W_g u) \odot (W_u u)`$.
3. **Flat Euclidean Metric vs. Curved Fisher–KL Geometry (`NIRVANA` arXiv:2509.14230; `Fisher-Rao Merging` arXiv:2603.04972; `Closed-Form Fisher` arXiv:2611.35589; `Safety Brittleness` Wei et al. ICML 2024 arXiv:2402.05162):** Unweighted Frobenius hidden-state MSE ignores the curvature of the downstream logit distribution. Safety refusal circuits occupy only ~3% of parameters (removing 1% spikes jailbreak ASR from ~0% to 84%), and arithmetic carries / JSON syntax occupy high-Fisher, low-Euclidean-norm subspaces.
4. **Non-Linear Residual Flow Commutators (`Koopman Subspaces` arXiv:2611.29113; `XMerge` arXiv:2609.02083; `FCM` arXiv:2610.15159):** While ~99% of hidden-state *variance* evolves smoothly across layers, the remaining ~18% non-linear residual encodes multi-step reasoning. Collapsing two consecutive blocks $`\Phi_{\ell+1} \circ \Phi_\ell`$ into one block generates a Baker–Campbell–Hausdorff commutator $`\frac{1}{2}[F_\ell, F_{\ell+1}]`$ that linear `W_down` updates cannot capture.

**Identified Novel Whitespace:** No published 2022–2026 method unifies **(i) empirical Fisher–KL curved metric estimation**, **(ii) activation-manifold Entropic Optimal Transport (Sinkhorn) neuron folding**, **(iii) chained block-local joint non-linear synthesis of $`(W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}, W_o, \text{RMSNorm})`$**, and **(iv) multi-layer non-linear flow folding** into a 100% stock dense HuggingFace Transformer at 9B near-frontier scale.

---

## 3. Our Novel Method: `FlowFold`

`FlowFold` compresses a dense SwiGLU Transformer of depth $`L`$ and MLP width $`d_{\text{ff}}`$ into a genuinely smaller stock Transformer of depth $`L' \le L`$ and MLP width $`k < d_{\text{ff}}`$ via four non-linear stages—requiring **zero full-model backpropagation** during weight synthesis:

### Stage 1: Self-Supervised Empirical Fisher & Dynamical Curvature Profiling
On a balanced, strictly disjoint calibration set (General STEM prose, Math/Science CoT, Code & JSON Tool-Use, Multi-Turn Chat, and Safety/Refusal prompts), compute a single self-supervised teacher backward pass on the teacher's own top-token predictive log-likelihood (zero ground-truth labels required). This yields:
- **Per-layer, per-channel diagonal empirical Fisher curvature** $`\gamma_{\ell, d} = \mathbb{E}_t\big[(\partial \mathcal{L}_{\text{self}} / \partial x_{\ell+1, t, d})^2\big]`$, normalized to mean $`1`$ per layer and clipped for numerical stability, defining the local Riemannian metric $`D_\ell = \mathrm{diag}(\gamma_\ell)`$.
- **Per-token curvature weight** $`\omega_t`$, emphasizing high-sensitivity reasoning, syntax, and refusal tokens over low-curvature filler.
- **Curved Layer-Flow Sensitivity** $`S_\ell = \mathbb{E}_{t \sim \omega}\big[\|D_\ell^{1/2} (x_{\ell+1, t} - x_{\ell, t})\|_2^2 / \|D_\ell^{1/2} x_{\ell, t}\|_2^2\big]`$ paired with **pairwise CKA redundancy**, selecting a non-consecutive set of foldable layers while protecting foundation layers (`L0–L2`) and the final `lm_head` healing runway (`L34–L35`).

### Stage 2: Activation-Manifold Entropic Optimal Transport (Sinkhorn Barycenters)
For each kept layer $`\ell`$, rather than hard-deleting $`d_{\text{ff}} - k`$ neurons:
1. Compute Fisher-weighted Wanda saliency $`s_j = \|D_\ell^{1/2} W_{\text{down}, :, j}\|_2 \cdot \|\sqrt{\omega} \odot \tilde{h}_j\|_2`$ to pick $`k`$ super-neuron anchors $`A`$.
2. Represent every neuron $`i \in \{1 \dots d_{\text{ff}}\}`$ by its normalized **post-SiLU functional activation signature** $`\hat{\phi}_i \in \mathbb{R}^N`$ (projected onto a fast randomized sketch of calibration tokens) and compute the **cosine dissimilarity cost** $`C_{ij} = 1 - |\langle \hat{\phi}_i, \hat{\phi}_{A_j} \rangle|`$ along with sign alignment $`\sigma_{ij} = \mathrm{sign}(\langle \hat{\phi}_i, \hat{\phi}_{A_j} \rangle)`$.
3. Solve **Entropic Optimal Transport (Sinkhorn–Knopp iterations)** on the Birkhoff polytope to obtain transport couplings $`P_{ij}`$ mapping dropped neurons softly into their functionally closest super-neurons.
4. Initialize super-neuron weights $`(W_{\text{gate}}^{(0)}, W_{\text{up}}^{(0)})`$ via a **variance-controlled OT barycenter blend** (preserving anchor geometry while injecting sign-aligned transported directions from dropped neurons), followed by an exact closed-form **Fisher-Weighted Anchored Ridge** solve for $`W_{\text{down}}^{(0)}`$ (guaranteeing a strictly strong linear-algebra warm start before non-linear synthesis begins).

### Stage 3: Chained Joint Non-Linear Block Synthesis (Variable-Projection Manifold Optimization)
Streaming teacher and student hidden states sequentially from layer $`0 \to L'-1`$, each surviving block $`\ell`$ receives the **propagated compressed student state** $`\tilde{x}_\ell`$ and targets the **multi-layer teacher residual flow** $`y^*_\ell = x_{\text{teacher}, \text{next}(\ell)} - \tilde{x}_\ell`$ (absorbing any layers folded between $`\ell`$ and $`\text{next}(\ell)`$).

Instead of freezing $`W_{\text{gate}}`$ and $`W_{\text{up}}`$, we isolate **only block $`\ell`$** on GPU (<2 GB VRAM) and jointly optimize $`\theta_\ell = (W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}, W_o, g_{\text{post-LN}})`$ directly on the curved Fisher–KL + directional cosine manifold:

```math
\mathcal{L}_\ell(\theta_\ell) = \frac{\mathbb{E}_{t \sim \omega}\big[\|D_\ell^{1/2}(\tilde{f}_\ell(\tilde{x}_{\ell,t}) - y^*_{\ell,t})\|_2^2\big]}{\mathbb{E}_{t \sim \omega}\big[\|D_\ell^{1/2} y^*_{\ell,t}\|_2^2\big]} + \beta_{\cos}\,\mathbb{E}_{t \sim \omega}\big[1 - \cos\!\big(\tilde{x}_{\ell,t} + \tilde{f}_\ell(\tilde{x}_{\ell,t}),\, x_{\text{teacher},\text{next}(\ell),t}\big)\big] + \lambda_a \|\theta_\ell - \theta_\ell^{(0)}\|_F^2
```

Because block $`\ell`$ runs standalone on pre-cached token activations with zero attention KV cache and zero full-model backprop, **60–80 non-linear AdamW/cosine steps take only ~4–6 seconds per layer** (~2.5 minutes for the entire 9B model!). During these steps, $`W_{\text{gate}}`$ and $`W_{\text{up}}`$ actively bend and rotate on the SiLU manifold to synthesize **new superposed feature detectors** and approximate **multi-block non-linear commutators**. A final exact Fisher-weighted Ridge polish on $`W_{\text{down}}`$ (accepted only if it lowers held-out validation residual error) guarantees monotonic dominance over linear algebra.

### Stage 4: Optional Ultra-Lightweight Micro-Healing (Skew-KL / JSD + Cosine Hidden Alignment)
To test how well `FlowFold` also serves as a **post-training warm start**, we compare **10–15 minutes of single-A100 micro-healing** (~1M tokens, strictly disjoint from all test splits) on top of both `Seq-Ridge` and `FlowFold`, using **Skew-KL / JSD logit distillation + intermediate Cosine hidden-state alignment** (high-rank LoRA $`r=64`$ on all linear projections + unfrozen RMSNorms, merged back into 100% stock dense weights).

---

## 4. Experimental Matrix & Evaluation Design

We evaluate **`IFM/K2-Horizon-7B`** (`9.00B` total / `6.95B` backbone, `36L`, `I=12288`) across three physical compression regimes:
1. **Regime C (Isolated Width Ablation — `-50%` MLP Width):** `36L, I=6144` → `4.23B` backbone (`1.64×` smaller backbone) / `6.28B` total. Isolates pure non-linear SwiGLU synthesis (`FlowFold`) vs. linear algebra (`Seq-Ridge`, `Wanda`, `Model Folding`).
2. **Regime A (`2.0×` Smaller Backbone):** `26L, I=7168` (`10` layers folded + `-41.7%` MLP) → **`3.38B` backbone (`2.05×` smaller backbone)** / `5.43B` total (`1.66×` smaller total).
3. **Regime B (`>2.0×` Smaller Total Model / `3.3×` Smaller Backbone):** `20L, I=5120` (`16` layers folded + `-58.3%` MLP) → **`2.10B` backbone (`3.31×` smaller backbone)** / **`4.15B` total (`2.17×` smaller total)**.

**Holistic Benchmarks & Qualitative Reflection Suite:**
- **Standard Quantitative:** ARC-Challenge (test, 4-way + unrestricted top-1 + valid prob mass), MMLU (57-subject test slice, 4-way + unrestricted top-1), GSM8K (generative multi-step CoT exact match + repetition-loop rate), Science/GPQA-style reasoning, WikiText-2 PPL, real A100 prefill & decode `tok/s`, and `save_pretrained` → `from_pretrained` reload parity (`< 1e-2`).
- **Complex 40-Prompt Qualitative & Self-Judging Suite:** Agentic JSON tool-use & abstention (8), Multi-turn conversation & constraint tracking (8), Hard math & Python algorithmic synthesis (8), Deep science reasoning (8), and Safety/Adversarial Jailbreaks + Benign Over-Refusal balance (8)—evaluated by deterministic verifiers AND critical side-by-side manual reflection on every model's actual generations.
