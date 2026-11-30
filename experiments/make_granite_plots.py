"""Generate storytelling charts for the Granite-4.2-3B (Aug 2026) Colab L4 study."""

from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    os.makedirs("results/figures", exist_ok=True)
    with open("results/granite_results.json") as f:
        gres = json.load(f)
    with open("results/granite_profile.json") as f:
        gprof = json.load(f)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    t = gres["teacher"]
    runs = gres["runs"]

    # ------------------------------------------------------------------
    # Fig 5: Granite-4.2-3B Public Benchmarks (ARC-Challenge, MMLU, Speed)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=180)

    def get_run(scale, method):
        return [r for r in runs if r["scale_tag"] == scale and r["method"] == method][0]

    labels = [
        "Teacher\n3.66B\n(7.32 GB)",
        "Magnitude\n2.90B\n(30% MLP)",
        "Wanda\n2.90B\n(30% MLP)",
        "Seq-Ridge\n2.90B\n(Ours, 0 SGD)",
        "Wanda\n2.40B\n(50% MLP)",
        "Seq-Ridge\n2.40B\n(Ours, 0 SGD)",
        "ShortGPT-BI\n+Ridge 2.12B\n(34L, -49% nb)",
    ]
    sel = [
        t,
        get_run("2.91B_30%MLP", "magnitude"),
        get_run("2.91B_30%MLP", "wanda_struct"),
        get_run("2.91B_30%MLP", "seq_ridge_mixed"),
        get_run("2.40B_50%MLP", "wanda_struct"),
        get_run("2.40B_50%MLP", "seq_ridge_mixed"),
        get_run("2.08B_34L_50%MLP", "shortgpt_bi_ridge"),
    ]
    arc_vals = [r["arc_test"]["acc_mc"] * 100 for r in sel]
    mmlu_vals = [r["mmlu_test"]["acc_mc"] * 100 for r in sel]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, arc_vals, w, label="ARC-Challenge (1,172 test)", color="#1b7837")
    b2 = ax1.bar(x + w / 2, mmlu_vals, w, label="MMLU (570 test, 57 subj)", color="#2166ac")
    ax1.axhline(25.0, color="#b2182b", linestyle=":", linewidth=1.1, label="Random Chance (25%)")
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b7837")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Official Test Accuracy (%)")
    ax1.set_title("IBM Granite-4.2-3B (Aug 2026): Weight-Space Compression\nZero SGD — 100% Stock GraniteForCausalLM")
    ax1.set_ylim(0, 86)
    ax1.legend(fontsize=8, loc="upper right")

    # Panel B: Real L4 GPU Prefill Speedup + VRAM Reduction
    sp_labels = ["Teacher\n3.66B\n(40L, 8192)", "Seq-Ridge\n2.90B\n(40L, 5734)", "Seq-Ridge\n2.40B\n(40L, 4096)", "BI+Ridge\n2.12B\n(34L, 4096)"]
    sp_runs = [t, get_run("2.91B_30%MLP", "seq_ridge_mixed"), get_run("2.40B_50%MLP", "seq_ridge_mixed"), get_run("2.08B_34L_50%MLP", "shortgpt_bi_ridge")]
    prefill = [r["prefill_tok_s"] for r in sp_runs]
    vram = [r["weight_vram_gb"] for r in sp_runs]
    decode = [r["decode_tok_s"] for r in sp_runs]

    bars_sp = ax2.bar(range(len(sp_labels)), prefill, color=["#636363", "#74add1", "#2166ac", "#1b7837"])
    for idx_b, bar in enumerate(bars_sp):
        mult = prefill[idx_b] / prefill[0]
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 220,
            f"{mult:.2f}× prefill\n{vram[idx_b]:.2f} GB\n{decode[idx_b]:.1f} dec/s",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
        )
    ax2.set_xticks(range(len(sp_labels)))
    ax2.set_xticklabels(sp_labels, fontsize=8.2)
    ax2.set_ylabel("NVIDIA L4 Batched Prefill Throughput (tok/s)")
    ax2.set_title("Real NVIDIA L4 GPU Speedup & VRAM Footprint")
    ax2.set_ylim(0, max(prefill) * 1.28)

    fig.tight_layout()
    fig.savefig("results/figures/fig5_granite_benchmarks.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 6: Granite-4.2-3B 40-Layer Anatomy (BI vs. ARC-val LOLO Drop)
    # ------------------------------------------------------------------
    ly = [r["layer"] for r in gprof["layers"]]
    bis = [r["block_influence"] for r in gprof["layers"]]
    drops = [r["lolo_acc_drop"] * 100 for r in gprof["layers"]]
    bi_set = set(gprof["bi_drop_order"][:6])
    gr_set = set(gprof["greedy_drop_order"][:6])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.4), sharex=True, dpi=180)
    c1 = ["#d95f02" if l in bi_set else "#7570b3" for l in ly]
    ax1.bar(ly, bis, color=c1, alpha=0.88)
    ax1.set_ylabel("Block Influence (1 - cos sim)")
    ax1.set_title("40-Layer Anatomy of IBM Granite-4.2-3B (Aug 2026) on ARC-Challenge Validation")
    ax1.annotate("ShortGPT-BI drops L24–29\n(middle-late layers; 10 layers left to heal!)",
                 xy=(26, bis[26]), xytext=(16, 0.35),
                 arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.4),
                 fontsize=8.5, color="#d95f02", fontweight="bold")

    c2 = ["#1b7837" if l in gr_set else ("#b2182b" if drops[l] > 20 else "#4393c3") for l in ly]
    ax2.bar(ly, drops, color=c2, alpha=0.88)
    ax2.set_ylabel("Single-Layer LOLO\nARC-val Acc Drop (%)")
    ax2.set_xlabel("Transformer Layer Index (0–39)")
    ax2.set_xticks(range(0, 40, 2))
    ax2.annotate("L6: Massive-Activation\nScaling Layer (MLP_E=74!)",
                 xy=(6, drops[6]), xytext=(8.5, 48),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.3),
                 fontsize=8.5, color="#b2182b", fontweight="bold")
    ax2.annotate("L28–32: Reasoning Core\n(L32 alone = -47% drop!)",
                 xy=(32, drops[32]), xytext=(20.5, 42),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.3),
                 fontsize=8.5, color="#b2182b", fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/figures/fig6_granite_anatomy.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 7: Calibration Laser Effect (General Prose vs Mixed on Granite 2.90B & 2.40B)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=180)
    scales = ["2.90B (30% MLP)", "2.40B (50% MLP)"]
    arc_gen = [get_run("2.91B_30%MLP", "seq_ridge_general")["arc_test"]["acc_mc"] * 100,
               get_run("2.40B_50%MLP", "seq_ridge_general")["arc_test"]["acc_mc"] * 100]
    arc_mix = [get_run("2.91B_30%MLP", "seq_ridge_mixed")["arc_test"]["acc_mc"] * 100,
               get_run("2.40B_50%MLP", "seq_ridge_mixed")["arc_test"]["acc_mc"] * 100]
    ppl_gen = [get_run("2.91B_30%MLP", "seq_ridge_general")["wikitext2_ppl"],
               get_run("2.40B_50%MLP", "seq_ridge_general")["wikitext2_ppl"]]
    ppl_mix = [get_run("2.91B_30%MLP", "seq_ridge_mixed")["wikitext2_ppl"],
               get_run("2.40B_50%MLP", "seq_ridge_mixed")["wikitext2_ppl"]]

    x = np.arange(2)
    w = 0.34
    ax1.bar(x - w / 2, arc_gen, w, label="WikiText-2 Only Calib", color="#7570b3")
    ax1.bar(x + w / 2, arc_mix, w, label="Mixed Calib (ARC + WT2)", color="#1b7837")
    ax1.axhline(t["arc_test"]["acc_mc"] * 100, color="black", linestyle="--", lw=1.0, label=f"Teacher ({t['arc_test']['acc_mc']*100:.1f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scales)
    ax1.set_ylabel("ARC-Challenge Test Accuracy (%)")
    ax1.set_title("The Calibration Laser Effect: Reasoning")
    ax1.set_ylim(0, 82)
    ax1.legend(fontsize=8)

    ax2.bar(x - w / 2, ppl_gen, w, label="WikiText-2 Only Calib", color="#7570b3")
    ax2.bar(x + w / 2, ppl_mix, w, label="Mixed Calib (ARC + WT2)", color="#1b7837")
    ax2.axhline(t["wikitext2_ppl"], color="black", linestyle="--", lw=1.0, label=f"Teacher PPL ({t['wikitext2_ppl']:.1f})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scales)
    ax2.set_ylabel("WikiText-2 Perplexity (lower is better)")
    ax2.set_title("The Calibration Laser Effect: Language Modeling")
    ax2.set_ylim(0, 60)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("results/figures/fig7_calibration_laser.png")
    plt.close(fig)

    print("Saved fig5, fig6, fig7 to results/figures/")


if __name__ == "__main__":
    main()
