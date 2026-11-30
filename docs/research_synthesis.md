# Weight-Space Compression & Training-Free Distillation: Deep Research Synthesis

> **Executive Summary:** Replacing multi-day SGD knowledge distillation with direct weight-space operations is feasible up to **20–45% structured parameter reduction** on general language modeling—and significantly further when targeting a **single capability**—by exploiting architecture–weight symmetries (permutation, SwiGLU channel scaling, RMSNorm orthogonal invariance) and solving **closed-form layerwise least-squares / ridge projection** problems on 32–256 calibration examples in seconds to minutes. Pure weight-space math hits a hard cliff above ~30–50% uniform structured compression on multi-step reasoning and factoid recall, where combining **agentic non-uniform layer/width allocation** with **sequential closed-form teacher-output reconstruction** (and optional minute-scale LoRA healing) defines the practical frontier.

---

## 1. Architecture–Weight Relationships & Weight-Space Programming

Neural network weights are not arbitrary unstructured vectors; they inhabit a high-symmetry geometric space tightly coupled to the network's architecture:

1. **Permutation & Scaling Symmetries:**
   - **Git Re-Basin** (Ainsworth et al., 2022, [arXiv:2209.04836](https://arxiv.org/abs/2209.04836)) showed that independently trained networks occupy the same loss basin modulo hidden-neuron permutations, enabling near-zero-barrier Linear Mode Connectivity (LMC).
   - **Generalized LMC for Transformers** (Theus et al., 2025, [arXiv:2506.22712](https://arxiv.org/abs/2506.22712)) extended this beyond permutations to semi-permutations, orthogonal transforms, and invertible maps across multi-head attention and even **different model widths**.
   - **Neural Functional Networks (NFNs)** (Zhou et al., 2023, [arXiv:2302.14040](https://arxiv.org/abs/2302.14040)), **Graph Metanetworks** (Lim et al., 2023, [arXiv:2312.04501](https://arxiv.org/abs/2312.04501)), **Transformer-NFNs** (Tran et al., 2024, [arXiv:2410.04209](https://arxiv.org/abs/2410.04209)), and **SANE** (Schürholt et al., ICML 2024, [arXiv:2406.09997](https://arxiv.org/abs/2406.09997)) treat weights directly as structured data for property prediction and weight generation without running raw data through the model.

2. **Computational Invariance & Activation–Weight Duality:**
   - **SliceGPT** (Ashkboos et al., ICLR 2024, [arXiv:2401.15024](https://arxiv.org/abs/2401.15024)) proved that in RMSNorm Transformers, rotating the residual stream by any orthogonal matrix $`Q`$ ($`Q^\top Q = I`$) and counter-rotating adjacent weight matrices leaves the function invariant: $`\mathrm{RMSNorm}(XQ)Q^\top = \mathrm{RMSNorm}(X)`$. Choosing $`Q`$ via PCA of calibration activations aligns weight rows/columns with principal activation variance so minor dimensions can be physically deleted.
   - **Low Intrinsic Dimensionality** (Aghajanyan et al., 2020, [arXiv:2012.13255](https://arxiv.org/abs/2012.13255)) and **Superposition** (Elhage et al., 2022, [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)) explain *both* why large models are highly compressible on narrow tasks (low intrinsic task dimension) *and* why aggressive general compression collapses suddenly (polysemantic features interfere once ambient width drops below active feature density).

3. **Projection Geometry: Pruning vs. Folding:**
   - **Model Folding** (Wang et al., ICLR 2025) and **Cut Less, Fold More** (Saukh et al., ICLR 2026, [arXiv:2602.18116](https://arxiv.org/abs/2602.18116)) unify structured compression as projection geometry: structured pruning is an *axis-aligned projection* (zeroing/dropping neurons), whereas **folding** performs a *cluster-structured orthogonal projection* ($`k`$-means clustering + merging similar neurons with variance repair), proving strictly smaller weight-reconstruction error and functional perturbation than pruning within $`<1\%`$ rank slack—completely data-free and fine-tuning-free.

---

## 2. Fast / Training-Free Same-Architecture Compression vs. Distillation

| Paradigm | Representative Methods | Dimensions Reduced | Compute / Data | Typical Safe Compression | Hardware Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Zero-Shot / Data-Free** | Model Folding ([arXiv:2602.18116](https://arxiv.org/abs/2602.18116)) | Width (neurons/channels) | Minutes, 0 data | ~15–30% | Dense GEMM |
| **Calibration-Only (Closed-Form)** | **FLAP** ([arXiv:2312.11983](https://arxiv.org/abs/2312.11983)), **SliceGPT** ([arXiv:2401.15024](https://arxiv.org/abs/2401.15024)), **SVD-LLM** ([arXiv:2403.07378](https://arxiv.org/abs/2403.07378)), **ShortGPT** ([arXiv:2403.03853](https://arxiv.org/abs/2403.03853)), **SLEB** ([arXiv:2402.09025](https://arxiv.org/abs/2402.09025)), **LaCo** ([arXiv:2402.11187](https://arxiv.org/abs/2402.11187)), **Wanda-sp** ([arXiv:2306.11695](https://arxiv.org/abs/2306.11695)) | MLP width, heads, hidden dim, layers | **Seconds–Minutes**, 32–1,024 seqs | **20–35%** general; higher single-task | Real dense speedup (1.2–1.9×) |
| **Lightweight Healing** | LLM-Pruner + LoRA ([arXiv:2305.11627](https://arxiv.org/abs/2305.11627)), Gromov et al. + QLoRA ([arXiv:2403.17887](https://arxiv.org/abs/2403.17887)), SliceGPT + RFT, SVD-LLM + Seq. LoRA | Width, depth, low-rank | **Minutes–Hours**, 5K–50K seqs | **30–50%** | Real dense speedup |
| **Full Distillation (Expensive)** | **Minitron** ([arXiv:2407.14679](https://arxiv.org/abs/2407.14679)), **Sheared-LLaMA** ([arXiv:2310.06694](https://arxiv.org/abs/2310.06694)) | Joint depth + width + hidden | **Days**, 50B–94B tokens, multi-GPU cluster | **50–80%** | Full dense speedup |

### Key Closed-Form Reconstruction Mathematics
All fast training-free recovery methods approximate global loss preservation via layerwise output reconstruction on calibration activations $`\mathbf{X}`$:

```math
\min_{\widehat{\mathbf{W}}} \|\mathbf{W}\mathbf{X} - \widehat{\mathbf{W}}\mathbf{X}\|_F^2
```

1. **OBC / SparseGPT** ([arXiv:2208.11580](https://arxiv.org/abs/2208.11580), [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)): Uses damped inverse Hessian $`\mathbf{H}^{-1} = (\mathbf{X}\mathbf{X}^\top + \lambda\mathbf{I})^{-1}`$ to compensate remaining weights in closed form.
2. **FLAP** ([arXiv:2312.11983](https://arxiv.org/abs/2312.11983)): Uses fluctuation-weighted importance $`\mathrm{Var}(\mathbf{X}_j)\cdot\|\mathbf{W}_{:,j}\|_2^2`$, standardized adaptive allocation across layers/modules, and closed-form rank-1 baseline bias compensation $`\mathbf{B}_0 = \mathbf{W}((1-\mathbf{M})\odot \overline{\mathbf{X}})`$. On LLaMA-7B at 50% structured pruning, FLAP (3–5 min, no retraining) achieves PPL `31.80` vs. Wanda-sp `366.43` and even beats LLM-Pruner + 3-hour LoRA (`38.12`).
3. **SVD-LLM** ([arXiv:2403.07378](https://arxiv.org/abs/2403.07378)): Applies Cholesky data whitening $`\mathbf{S}`$ so $`(\mathbf{S}^{-1}\mathbf{X})(\mathbf{S}^{-1}\mathbf{X})^\top = \mathbf{I}`$, making singular-value truncation of $`\mathbf{W}\mathbf{S}`$ exact for Frobenius output error.
#### Anchored Closed-Form Ridge Reconstruction (for SwiGLU / Structured Width Compression)
When pruning MLP channels $`h = \mathrm{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)`$ from width $`d_{\text{ff}}`$ to $`k`$, keeping subset $`S`$ ($`|S|=k`$) and dropping $`D`$, we can solve for the exact optimal downstream weight matrix $`\widehat{W}_{\text{down}} \in \mathbb{R}^{d \times k}`$ matching the teacher MLP output $`Y_{\text{teacher}}`$ on calibration activations $`\tilde{H}_S`$ (even sequentially, propagating compressed hidden states $`\tilde{X}_\ell`$!):

```math
\widehat{W}_{\text{down}} = \arg\min_{W} \left\| W \tilde{H}_S - Y_{\text{teacher}} \right\|_F^2 + \lambda \left\| W - W_{\text{down}, S} \right\|_F^2
```

whose exact closed-form solution is a single $`k \times k`$ Cholesky linear solve per layer:

```math
\widehat{W}_{\text{down}} = \left( Y_{\text{teacher}} \tilde{H}_S^\top + \lambda W_{\text{down}, S} \right) \left( \tilde{H}_S \tilde{H}_S^\top + \lambda I_k \right)^{-1}
```

This requires **zero gradient steps**, **zero extra parameters**, preserves **100% exact `Qwen2ForCausalLM` / `LlamaForCausalLM` architecture**, and generalizes FLAP's rank-1 mean shift into a full rank-$`k`$ linear projection of dropped-neuron signal onto surviving neurons.

---

## 3. Capability-Specific Extraction & Coding Agents Operating on Weights

1. **Capability-Specific Subnetworks:**
   - Mechanistic circuit discovery (**ACDC**, **EAP**, **EAP-IG**, **Sparse Feature Circuits**) proves that individual capabilities (e.g., IOI, Greater-Than, sentiment, arithmetic) rely on compact subgraphs of a Transformer.
   - **D-Pruner** (NAACL Findings 2024, [arXiv:2405.06275](https://arxiv.org/abs/2405.06275)) shows that domain-specialized pruning must balance **target-capability importance** with **general syntactic competence** so the compressed model does not lose fluency.
2. **Coding Agents + Model Weights (2025–2026):**
   - **CompressionBench** (Nov 2026, [arXiv:2611.06858](https://arxiv.org/abs/2611.06858)) and **LLMs Can Compress LLMs** (Kodathala & Vunnam, Jan 2026, [arXiv:2601.09694](https://arxiv.org/abs/2601.09694)) demonstrate that coding agents can inspect layer-by-layer sensitivity profiles, write compression routines, and iteratively optimize non-uniform layer/width budgets—outperforming static uniform heuristics.
3. **Failure Modes to Watch (LLM-KICK, [arXiv:2310.01382](https://arxiv.org/abs/2310.01382)):**
   - Low perplexity can mask severe collapse in factual recall and multi-step reasoning.
   - Always evaluate **both** a sharp target capability (accuracy + continuous logit margin) **and** an orthogonal control task (to separate true capability preservation from general-model luck).
   - Always measure **physical parameter count, disk size, and wall-clock latency** of genuinely smaller dense models—not zero-masked tensors.
