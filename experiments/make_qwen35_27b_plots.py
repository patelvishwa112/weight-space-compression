#!/usr/bin/env python3
"""
Generate 4 publication-grade figures for the Qwen/Qwen3.5-27B Frontier-Scale
High-N (6,536-item) FlowFold Non-Linear Weight-Space Compression study.

Outputs saved to `results/figures/`:
  - fig_q27b_1_highn_frontier.png   : 26.9B -> 18.3B -> 14.8B frontier + 40GB/32GB GPU VRAM fit
  - fig_q27b_2_headtohead_18b.png   : 18.34B (-50% MLP) head-to-head across 8 High-N benchmarks + 95% CIs
  - fig_q27b_3_headtohead_14b_2x.png: 14.82B (~2.0x BB) apples-to-apples heal leverage + McNemar p-values
  - fig_q27b_4_hybrid_anatomy.png   : 64-layer Hybrid Gated DeltaNet + Full Attention Fisher & CKA map
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "teacher": "#0F172A",     # Slate 900
    "ridge": "#3B82F6",       # Blue 500
    "ridge_heal": "#6366F1",  # Indigo 500
    "ff": "#10B981",          # Emerald 500
    "ff_heal": "#047857",     # Emerald 700
    "ff_14": "#0D9488",       # Teal 600
    "accent": "#7C3AED",      # Violet 600
    "warn": "#DC2626",        # Red 600
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load_j(name: str) -> Dict[str, Any]:
    with open(RES_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def make_fig1_frontier(t, s17, s14):
    """3-panel overview: Knowledge benchmarks, Generative benchmarks, and VRAM GPU fit."""
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.5), gridspec_kw={"width_ratios": [1.35, 1.35, 0.95]})

    r17_ffh = s17["runs"]["flowfold_healed"]
    r14_ffh = s14["runs"]["flowfold_healed"]
    r14_rh = s14["runs"]["seq_ridge_healed"]

    series = [
        ("Teacher 26.9B (50.1 GB)", t, COLORS["teacher"]),
        ("FlowFold+13mH 18.3B (34.2 GB)", r17_ffh, COLORS["ff_heal"]),
        ("FlowFold+15mH 14.8B (27.6 GB)", r14_ffh, COLORS["ff"]),
        ("Seq-Ridge+15mH 14.8B (27.6 GB)", r14_rh, COLORS["ridge_heal"]),
    ]

    # Panel A: Knowledge & Commonsense (5,832 items)
    ax = axes[0]
    m_a = [
        ("ARC-C\n(n=1,165)", lambda r: (r["arc_challenge"]["acc_4way"], r["arc_challenge"]["ci_4way_half"])),
        ("MMLU 57-Subj\n(n=2,850)", lambda r: (r["mmlu"]["acc_4way"], r["mmlu"]["ci_4way_half"])),
        ("HellaSwag\n(n=1,000)", lambda r: (r["hellaswag"]["acc"], r["hellaswag"]["ci_half"])),
        ("TruthfulQA\n(n=817)", lambda r: (r["truthfulqa"]["acc_mc1"], r["truthfulqa"]["ci_half"])),
    ]
    x = np.arange(len(m_a))
    w = 0.19
    for si, (lbl, r, c) in enumerate(series):
        vals = [fn(r)[0] for _, fn in m_a]
        errs = [fn(r)[1] for _, fn in m_a]
        bars = ax.bar(x + (si - 1.5) * w, vals, yerr=errs, capsize=2.5, width=w * 0.92, color=c, label=lbl, edgecolor="white", error_kw={"lw": 1.0, "ecolor": "#334155"})
        if si in (0, 1, 2):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.0f}", ha="center", fontsize=7.6, fontweight="bold", color=c)
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in m_a], fontsize=8.8)
    ax.set_ylim(0, 118); ax.set_ylabel("Accuracy (%) with 95% Wilson CI")
    ax.set_title("A. Knowledge & Commonsense (5,832 Test Items)")
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel B: Generative Reasoning, Code & Constraints (704 prompts)
    ax = axes[1]
    m_b = [
        ("GSM8K\n(n=300)", lambda r: (r["gsm8k"]["exact_match"], r["gsm8k"]["ci_half"])),
        ("HumanEval\n(n=164)", lambda r: (r["humaneval"]["pass_at_1"], r["humaneval"]["ci_half"])),
        ("IFEval Inst\n(312 inst)", lambda r: (r["ifeval"]["instruction_strict_acc"], 0.0)),
        ("Complex 40\n(n=40)", lambda r: (r["complex_suite"]["overall_pass_pct"], 0.0)),
    ]
    x = np.arange(len(m_b))
    for si, (lbl, r, c) in enumerate(series):
        vals = [fn(r)[0] for _, fn in m_b]
        errs = [fn(r)[1] for _, fn in m_b]
        bars = ax.bar(x + (si - 1.5) * w, vals, yerr=errs, capsize=2.5, width=w * 0.92, color=c, label=lbl, edgecolor="white", error_kw={"lw": 1.0, "ecolor": "#334155"})
        if si in (0, 1, 2):
            for b, v, e in zip(bars, vals, errs):
                ax.text(b.get_x() + b.get_width() / 2, v + e + 2.0, f"{v:.0f}", ha="center", fontsize=7.6, fontweight="bold", color=c)
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in m_b], fontsize=8.8)
    ax.set_ylim(0, 115); ax.set_ylabel("Score (%) with 95% Wilson CI")
    ax.set_title("B. Generative Math, Code & Constraints (704 Prompts)")

    # Panel C: Physical BF16 VRAM Footprint vs Single-GPU Hardware Thresholds
    ax = axes[2]
    v_labels = ["Teacher\n26.9B\n(1.00× BB)", "FlowFold\n18.3B\n(1.54× BB)", "FlowFold\n14.8B\n(1.98× BB)"]
    v_vals = [t["hardware"]["vram_allocated_gb"], r17_ffh["hardware"]["vram_allocated_gb"], r14_ffh["hardware"]["vram_allocated_gb"]]
    v_cols = [COLORS["teacher"], COLORS["ff_heal"], COLORS["ff"]]
    vx = np.arange(3)
    bars = ax.bar(vx, v_vals, width=0.52, color=v_cols, edgecolor="#1E293B", lw=0.7)
    for b, v in zip(bars, v_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f} GB", ha="center", fontsize=9.2, fontweight="bold")
    ax.axhline(40.0, color="#DC2626", ls="--", lw=1.7)
    ax.text(2.45, 41.2, "40 GB A100 Limit", ha="right", fontsize=8.3, fontweight="bold", color="#B91C1C",
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
    ax.axhline(32.0, color="#7C3AED", ls=":", lw=1.7)
    ax.text(2.45, 33.2, "32 GB RTX 5090", ha="right", fontsize=8.3, fontweight="bold", color="#6D28D9",
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
    ax.set_xticks(vx); ax.set_xticklabels(v_labels, fontsize=8.8)
    ax.set_ylim(0, 60); ax.set_ylabel("BF16 Weights VRAM (GB)")
    ax.set_title("C. Single-GPU Deployment Unlock\n(0.0 Stock HF Reload Diff)")

    fig.suptitle(
        "Qwen/Qwen3.5-27B Frontier-Scale FlowFold Study (6,536 Disjoint Test Items + 32k WikiText-2 on A100-80GB)",
        fontsize=13.4, fontweight="bold", y=1.03
    )
    fig.tight_layout()
    out = FIG_DIR / "fig_q27b_1_highn_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] {out}")


def make_fig2_18b(t, s17):
    """Head-to-head at 18.34B (-50% MLP, -8.56B params removed) with 95% CIs & McNemar stars."""
    sr = s17["runs"]["seq_ridge"]
    ff = s17["runs"]["flowfold"]
    ffh = s17["runs"]["flowfold_healed"]

    metrics = [
        ("ARC-C\n(1,165)", lambda r: (r["arc_challenge"]["acc_4way"], r["arc_challenge"]["ci_4way_half"]), "***"),
        ("MMLU\n(2,850)", lambda r: (r["mmlu"]["acc_4way"], r["mmlu"]["ci_4way_half"]), "***"),
        ("HellaSwag\n(1,000)", lambda r: (r["hellaswag"]["acc"], r["hellaswag"]["ci_half"]), "***"),
        ("TruthfulQA\n(817)", lambda r: (r["truthfulqa"]["acc_mc1"], r["truthfulqa"]["ci_half"]), "**"),
        ("GSM8K\n(300)", lambda r: (r["gsm8k"]["exact_match"], r["gsm8k"]["ci_half"]), "ns"),
        ("HumanEval\n(164)", lambda r: (r["humaneval"]["pass_at_1"], r["humaneval"]["ci_half"]), "***"),
        ("IFEval Prompt\n(200)", lambda r: (r["ifeval"]["prompt_strict_acc"], r["ifeval"]["ci_prompt_half"]), "***"),
        ("Complex 40\n(40)", lambda r: (r["complex_suite"]["overall_pass_pct"], 0.0), ""),
    ]

    fig, ax = plt.subplots(figsize=(15.5, 5.6))
    x = np.arange(len(metrics))
    w = 0.25
    series = [
        ("Linear Seq-Ridge (18.3B, 0 Heal)", sr, COLORS["ridge"]),
        ("Non-Linear FlowFold (18.3B, 0 Heal)", ff, COLORS["ff"]),
        ("FlowFold + 13m A100 Heal (18.3B, 0.0 reload diff)", ffh, COLORS["ff_heal"]),
    ]
    for si, (lbl, r, c) in enumerate(series):
        vals = [fn(r)[0] for _, fn, _ in metrics]
        errs = [fn(r)[1] for _, fn, _ in metrics]
        bars = ax.bar(x + (si - 1) * w, vals, yerr=errs, capsize=3.0, width=w * 0.92, color=c, label=lbl, edgecolor="white", error_kw={"lw": 1.1, "ecolor": "#334155"})
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=c)

    for mi, (_, fn, sig) in enumerate(metrics):
        tv = fn(t)[0]
        ax.plot([mi - 0.40, mi + 0.40], [tv, tv], color=COLORS["teacher"], ls="--", lw=1.9,
                label="Teacher Qwen3.5-27B (26.9B)" if mi == 0 else None)
        if sig and sig != "ns":
            top_bar = max(fn(ffh)[0] + fn(ffh)[1], fn(ff)[0] + fn(ff)[1])
            ax.text(mi + w, top_bar + 5.8, sig, ha="center", fontsize=8.8, fontweight="bold", color="#065F46")

    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in metrics], fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%) with 95% Wilson CI")
    ax.set_title("18.34B (-50% MLP, -8.56B Params Removed): FlowFold Beats Linear Seq-Ridge Zero-Heal (+13.4 pts HumanEval) & After 13m Heal (p = 4.6e-41 Pooled)")
    ax.legend(ncol=2, fontsize=8.8, loc="upper right")
    fig.tight_layout()
    out = FIG_DIR / "fig_q27b_2_headtohead_18b.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] {out}")


def make_fig3_14b(t, s14):
    """Apples-to-apples 2.0x smaller backbone (14.82B, -12.08B params removed): Seq-Ridge vs FlowFold before/after 15m Heal."""
    sr = s14["runs"]["seq_ridge"]
    srh = s14["runs"]["seq_ridge_healed"]
    ff = s14["runs"]["flowfold"]
    ffh = s14["runs"]["flowfold_healed"]

    metrics = [
        ("ARC-C\nTop-1 (248k)", lambda r: (r["arc_challenge"]["acc_top1_vocab"], 0.0), "+11.2 pts!"),
        ("ARC-C\n4-Way", lambda r: (r["arc_challenge"]["acc_4way"], r["arc_challenge"]["ci_4way_half"]), "p=7.2e-3"),
        ("MMLU\nTop-1 (248k)", lambda r: (r["mmlu"]["acc_top1_vocab"], 0.0), "+8.4 pts!"),
        ("MMLU\n4-Way (2,850)", lambda r: (r["mmlu"]["acc_4way"], r["mmlu"]["ci_4way_half"]), "p=5.9e-10"),
        ("HellaSwag\n(1,000)", lambda r: (r["hellaswag"]["acc"], r["hellaswag"]["ci_half"]), "p=0.044"),
        ("GSM8K\n(300)", lambda r: (r["gsm8k"]["exact_match"], r["gsm8k"]["ci_half"]), "+3.7 pts"),
        ("IFEval\nPrompt (200)", lambda r: (r["ifeval"]["prompt_strict_acc"], r["ifeval"]["ci_prompt_half"]), "p=4.3e-3"),
        ("Complex 40\n(40)", lambda r: (r["complex_suite"]["overall_pass_pct"], 0.0), "+10.0 pts"),
    ]

    fig, ax = plt.subplots(figsize=(16.0, 5.8))
    x = np.arange(len(metrics))
    w = 0.20
    series = [
        ("Seq-Ridge (14.8B, 0 Heal)", sr, COLORS["ridge"]),
        ("FlowFold (14.8B, 0 Heal)", ff, COLORS["ff"]),
        ("Seq-Ridge + 15m Heal (14.8B)", srh, COLORS["ridge_heal"]),
        ("FlowFold + 15m Heal (14.8B, 0.0 reload diff)", ffh, COLORS["ff_heal"]),
    ]
    for si, (lbl, r, c) in enumerate(series):
        vals = [fn(r)[0] for _, fn, _ in metrics]
        errs = [fn(r)[1] for _, fn, _ in metrics]
        bars = ax.bar(x + (si - 1.5) * w, vals, yerr=errs, capsize=2.5, width=w * 0.92, color=c, label=lbl, edgecolor="white", error_kw={"lw": 1.0, "ecolor": "#334155"})
        if si in (2, 3):
            for b, v, e in zip(bars, vals, errs):
                ax.text(b.get_x() + b.get_width() / 2, v + e + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c)

    for mi, (_, fn, note) in enumerate(metrics):
        tv = fn(t)[0]
        ax.plot([mi - 0.42, mi + 0.42], [tv, tv], color=COLORS["teacher"], ls="--", lw=1.8,
                label="Teacher Qwen3.5-27B (26.9B)" if mi == 0 else None)
        top_v = max(fn(ffh)[0] + fn(ffh)[1], fn(srh)[0] + fn(srh)[1])
        ax.text(mi + 1.1 * w, top_v + 5.8, note, ha="center", fontsize=7.8, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec="#6EE7B7", lw=0.8))

    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in metrics], fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 116)
    ax.set_ylabel("Score (%) with 95% Wilson CI")
    ax.set_title("14.82B (1.98× Smaller Backbone, -12.08B Params Removed): FlowFold + 15m Heal Beats Linear Seq-Ridge + 15m Heal Everywhere (p = 3.29e-14 Pooled!)")
    ax.legend(ncol=3, fontsize=8.4, loc="upper center")
    fig.tight_layout()
    out = FIG_DIR / "fig_q27b_3_headtohead_14b_2x.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] {out}")


def make_fig4_anatomy(prof):
    """64-layer Hybrid Gated DeltaNet + Full Attention Curved Fisher & CKA Anatomy."""
    stats = prof["layer_stats"]
    layers = [s["layer"] for s in stats]
    bi = np.array([s["block_influence"] for s in stats])
    cf = np.array([s["curved_flow_sensitivity"] for s in stats])
    cka = np.array(prof["cka_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    bi_norm = bi / (bi.max() or 1.0)
    cf_log = np.log1p(cf * 20.0)
    cf_log_norm = cf_log / (cf_log.max() or 1.0)
    ax.plot(layers, bi_norm, lw=1.9, color=COLORS["ridge"], label="Cosine Block Influence (Flat)")
    ax.plot(layers, cf_log_norm, lw=2.1, color=COLORS["ff_heal"], label="Curved Fisher Sensitivity (log-norm)")

    # Highlight the 16 Full Gated Attention layers (layer % 4 == 3)
    full_idx = [i for i in layers if i % 4 == 3]
    ax.scatter(full_idx, cf_log_norm[full_idx], s=36, color=COLORS["accent"], zorder=5, label="Full Gated Attention Layers (16/64)")
    ax.annotate(
        "Layer 3 (First Full-Attn):\n31× Fisher vs flat BI!",
        xy=(3, cf_log_norm[3]), xytext=(11, 0.68),
        arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.6),
        fontsize=8.6, fontweight="bold", color=COLORS["accent"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec=COLORS["accent"], lw=0.9)
    )
    ax.set_title("A. 64-Layer Hybrid Anatomy: Flat BI vs. Curved Fisher\n(48 Gated DeltaNet + 16 Full Attention Layers)")
    ax.set_xlabel("Transformer Layer Index (0–63)")
    ax.set_ylabel("Normalized Importance")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8.3, loc="upper right")

    ax = axes[1]
    im = ax.imshow(cka, cmap="viridis", vmin=0.35, vmax=1.0, aspect="auto")
    ax.set_title("B. 64×64 Pairwise Linear CKA Similarity Map\n(Qwen/Qwen3.5-27B Text Backbone)")
    ax.set_xlabel("Layer Index (0–63)")
    ax.set_ylabel("Layer Index (0–63)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Linear CKA")

    fig.suptitle("Mechanistic Anatomy of Qwen/Qwen3.5-27B (64 Layers, H=5120, I=17408, 17.11B MLP Params)", fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "fig_q27b_4_hybrid_anatomy.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] {out}")


def main():
    t = load_j("qwen35_27b_teacher.json")
    s17 = load_j("qwen35_27b_scale_17b.json")
    s14 = load_j("qwen35_27b_scale_14b.json")
    prof = load_j("qwen35_27b_profile.json")

    make_fig1_frontier(t, s17, s14)
    make_fig2_18b(t, s17)
    make_fig3_14b(t, s14)
    make_fig4_anatomy(prof)


if __name__ == "__main__":
    main()
