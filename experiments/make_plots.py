"""Generate publication-quality plots from Experiment 1, Layer Profile, and Experiment 2."""

from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    os.makedirs("results/figures", exist_ok=True)
    with open("results/exp1_results.json") as f:
        exp1 = json.load(f)
    with open("results/layer_profile_dev.json") as f:
        prof = json.load(f)
    with open("results/exp2_agentic_results.json") as f:
        exp2 = json.load(f)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    teacher = exp1["teacher_test"]
    t_nonemb = teacher["params_non_emb"] / 1e6

    # ------------------------------------------------------------------
    # Figure 1: Compression Frontier (Locked Test Top-1 vs. Non-Emb Params)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=180)
    methods_plot = [
        ("seq_ridge_mixed", "Seq-Ridge Mixed (Ours, 0 SGD)", "#1b7837", "o", 2.4),
        ("seq_ridge_target", "Seq-Ridge Target (Ours, 0 SGD)", "#2166ac", "s", 2.0),
        ("fold_ridge", "Fold + Ridge (0 SGD)", "#762a83", "^", 1.8),
        ("wanda_struct", "Wanda Structured (no ridge)", "#e08214", "D", 1.8),
        ("naive_slice", "Naive First-k Slicing", "#999999", "v", 1.4),
        ("magnitude", "L2 Magnitude Pruning", "#d6604d", "x", 1.4),
        ("neuron_fold", "Neuron Folding (data-free)", "#b2182b", "+", 1.4),
    ]

    for m_key, label, color, marker, lw in methods_plot:
        rows = [r for r in exp1["frontier_test"] if r["method"] == m_key]
        xs = [t_nonemb] + [r["params_non_emb"] / 1e6 for r in rows]
        ys = [teacher["target_acc_top1"] * 100] + [r["target_acc_top1"] * 100 for r in rows]
        ax.plot(xs, ys, label=label, color=color, marker=marker, linewidth=lw, markersize=6.5)

    # Overlay Experiment 2 Agentic Depth+Width points!
    for r in exp2["runs"]:
        if r["method"] == "agentic_stock_ridge_mixed" and "24L" in r["regime"]:
            ax.scatter(
                [r["params_non_emb"] / 1e6], [r["target_acc_top1"] * 100],
                color="#00441b", marker="*", s=180, zorder=10,
                label="Agentic Depth+Width Stock (Ours, 24L, 0 SGD)",
            )
        elif r["method"] == "agentic_stock_ridge+lora60s":
            ax.scatter(
                [r["params_non_emb"] / 1e6], [r["target_acc_top1"] * 100],
                color="#053061", marker="P", s=130, zorder=10,
                label="Agentic Depth+Width + 60s LoRA (22L, -59%)",
            )
        elif r["method"] == "shortgpt_bi_ridge" and "24L" in r["regime"]:
            ax.scatter(
                [r["params_non_emb"] / 1e6], [r["target_acc_top1"] * 100],
                color="#b35806", marker="X", s=110, zorder=9,
                label="ShortGPT-BI + Ridge (24L, -55%)",
            )

    ax.invert_xaxis()
    ax.set_xlabel("Non-Embedding Backbone Parameters (Millions) — Smaller is Right →")
    ax.set_ylabel("Locked Test Unrestricted 151k-Vocab Top-1 Accuracy (%)")
    ax.set_title("Weight-Space Compression Frontier on Qwen3-0.6B (Entity-Role Binding, n=256)")
    ax.set_ylim(-5, 108)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig("results/figures/fig1_compression_frontier.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: 28-Layer Weight-Space Anatomy (BI vs. LOLO Sensitivity)
    # ------------------------------------------------------------------
    layers = [r["layer"] for r in prof["layers"]]
    bis = [r["block_influence"] for r in prof["layers"]]
    drops = [r["lolo_block_margin_drop"] for r in prof["layers"]]
    bi_dropped = set(exp2["bi_drop_order"][:6])
    agent_dropped = set(exp2["agentic_greedy_drop_order"][:6])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True, dpi=180)
    colors_bi = ["#d95f02" if l in bi_dropped else "#7570b3" for l in layers]
    ax1.bar(layers, bis, color=colors_bi, alpha=0.85)
    ax1.set_ylabel("Block Influence (1 - cos sim)")
    ax1.set_title("28-Layer Weight-Space Anatomy of Qwen3-0.6B (Dev Split Only)")
    ax1.annotate("Layer 13: Low BI (0.048)\nShortGPT-BI wrongly drops it!",
                 xy=(13, bis[13]), xytext=(8.5, 0.45),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.4),
                 fontsize=8.5, color="#b2182b", fontweight="bold")
    ax1.set_ylim(0, 1.05)

    colors_lolo = ["#1b7837" if l in agent_dropped else ("#b2182b" if drops[l] > 4.5 else "#4393c3") for l in layers]
    ax2.bar(layers, drops, color=colors_lolo, alpha=0.88)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Dev LOLO Margin Drop\n(+ = critical, - = anti-helpful)")
    ax2.set_xlabel("Transformer Layer Index (0–27)")
    ax2.set_xticks(layers)
    ax2.annotate("Binding Circuit\n(L4, L11, L13–15)", xy=(13, drops[13]), xytext=(14.8, 7.2),
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.3),
                 fontsize=8.5, color="#b2182b", fontweight="bold")
    ax2.annotate("Agentic Greedy Drops\n(green: L3, 20, 22–25)", xy=(25, drops[25]), xytext=(18.2, -2.5),
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.3),
                 fontsize=8.5, color="#1b7837", fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/figures/fig2_layer_profile.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Compute-Time vs. Quality Pareto (Closed-Form vs. LoRA KD)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=180)
    r_w70 = [r for r in exp1["frontier_test"] if r["config"] == "70%_mlp" and r["method"] == "wanda_struct"][0]
    r_sr70 = [r for r in exp1["frontier_test"] if r["config"] == "70%_mlp" and r["method"] == "seq_ridge_target"][0]
    r_w_lora = [r for r in exp1["lora_comparison_test"] if r["method"] == "wanda_struct+lora60s"][0]
    r_sr_lora = [r for r in exp1["lora_comparison_test"] if r["method"] == "seq_ridge+lora60s"][0]
    r_ag22 = [r for r in exp2["runs"] if r["regime"].startswith("22L") and r["method"] == "agentic_stock_ridge_target"][0]
    r_ag22_lora = [r for r in exp2["runs"] if r["method"] == "agentic_stock_ridge+lora60s"][0]

    pts = [
        ("Wanda 70% MLP\n(0 SGD)", r_w70["compress_time_s"], r_w70["target_acc_top1"] * 100, "#e08214", "D"),
        ("Wanda + 60s LoRA KD\n(70% MLP, 14 steps)", r_w_lora["total_time_s"], r_w_lora["target_acc_top1"] * 100, "#b35806", "s"),
        ("Seq-Ridge 70% MLP\n(Ours, 0 SGD)", r_sr70["compress_time_s"], r_sr70["target_acc_top1"] * 100, "#1b7837", "o"),
        ("Seq-Ridge + 60s LoRA\n(70% MLP, 100%!)", r_sr_lora["total_time_s"], r_sr_lora["target_acc_top1"] * 100, "#00441b", "*"),
        ("Agentic 22L (-59%)\n(Ours, 0 SGD)", r_ag22["compress_time_s"], r_ag22["target_acc_top1"] * 100, "#2166ac", "^"),
        ("Agentic 22L + 60s LoRA\n(-59% non-emb)", r_ag22_lora["total_time_s"], r_ag22_lora["target_acc_top1"] * 100, "#053061", "P"),
    ]
    for lbl, x, y, c, mk in pts:
        ax.scatter([x], [y], color=c, marker=mk, s=150, zorder=5)
        dx = 2.5 if x < 70 else -3.0
        ha = "left" if x < 70 else "right"
        dy = -5.0 if "Agentic 22L\n" in lbl else (2.5 if y < 98 else -5.5)
        ax.annotate(f"{lbl}\n({x:.0f}s, {y:.1f}%)", xy=(x, y), xytext=(x + dx, y + dy),
                    fontsize=8.2, ha=ha, color=c, fontweight="bold")

    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_xlabel("Total Compression + Healing Wall-Clock Time on Apple M1 (seconds)")
    ax.set_ylabel("Locked Test Unrestricted Top-1 Accuracy (%)")
    ax.set_title("Compute-vs-Quality Pareto: Closed-Form Weight-Space Math vs. LoRA KD")
    ax.set_xlim(10, 105)
    ax.set_ylim(30, 108)
    fig.tight_layout()
    fig.savefig("results/figures/fig3_compute_pareto.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: 2x2 Specificity (PPL) + Real M1 MPS Speedup
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=180)

    # Panel A: Target-Only vs Mixed Calibration General PPL (log scale)
    cfgs = ["50% MLP\n(k=1536)", "70% MLP\n(k=922)", "85% MLP\n(k=460)"]
    ppl_t = [r["general_ppl"] for r in exp1["frontier_test"] if r["method"] == "seq_ridge_target"]
    ppl_m = [r["general_ppl"] for r in exp1["frontier_test"] if r["method"] == "seq_ridge_mixed"]
    x = np.arange(len(cfgs))
    w = 0.35
    ax1.bar(x - w / 2, ppl_t, w, label="Target-Only Calib", color="#2166ac")
    ax1.bar(x + w / 2, ppl_m, w, label="Mixed Calib (75/25)", color="#1b7837")
    ax1.axhline(teacher["general_ppl"], color="black", linestyle="--", lw=1.0, label=f"Teacher PPL ({teacher['general_ppl']:.1f})")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cfgs)
    ax1.set_ylabel("Held-Out General English PPL (log, lower better)")
    ax1.set_title("Mixed Calib Cuts General PPL 10–12×\n(Zero Target Accuracy Loss)")
    ax1.legend(fontsize=8)

    # Panel B: Real Measured M1 MPS Dense Throughput (tok/s)
    r_50 = [r for r in exp1["frontier_test"] if r["config"] == "50%_mlp" and r["method"] == "seq_ridge_mixed"][0]
    r_70 = [r for r in exp1["frontier_test"] if r["config"] == "70%_mlp" and r["method"] == "seq_ridge_mixed"][0]
    r_85 = [r for r in exp1["frontier_test"] if r["config"] == "85%_mlp" and r["method"] == "seq_ridge_mixed"][0]
    r_24 = [r for r in exp2["runs"] if r["regime"].startswith("24L") and r["method"] == "agentic_stock_ridge_mixed"][0]
    r_22 = [r for r in exp2["runs"] if r["regime"].startswith("22L") and r["method"] == "agentic_stock_ridge+lora60s"][0]

    labels_sp = ["Teacher\n(28L, 3072)", "50% MLP\n(28L, 1536)", "70% MLP\n(28L, 922)", "85% MLP\n(28L, 460)", "Agentic 24L\n(24L, 614)", "Agentic 22L\n(22L, 614)"]
    vals_sp = [teacher["throughput_tok_s"], r_50["throughput_tok_s"], r_70["throughput_tok_s"], r_85["throughput_tok_s"], r_24["throughput_tok_s"], r_22["throughput_tok_s"]]
    bars = ax2.bar(range(len(labels_sp)), vals_sp, color=["#636363", "#74add1", "#4575b4", "#313695", "#1b7837", "#00441b"])
    for idx_b, b in enumerate(bars):
        sp = vals_sp[idx_b] / vals_sp[0]
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 18, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(range(len(labels_sp)))
    ax2.set_xticklabels(labels_sp, fontsize=7.8)
    ax2.set_ylabel("Dense Throughput on Apple M1 MPS (tok/s)")
    ax2.set_title("Real Dense Speedup (100% Stock Qwen3)")
    ax2.set_ylim(0, max(vals_sp) * 1.15)

    fig.tight_layout()
    fig.savefig("results/figures/fig4_specificity_and_speedup.png")
    plt.close(fig)

    print("Saved all 4 figures to results/figures/")


if __name__ == "__main__":
    main()
