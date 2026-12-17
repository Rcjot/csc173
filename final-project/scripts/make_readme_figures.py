"""Generate README figures from artifacts on disk (no invented numbers)."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(r"C:/Users/joshua/vsjycode/csc173/CV/color-engarde")
OUT = ROOT / "docs" / "images"
EXP = ROOT / "outputs" / "experiments"

INK = "#1b1b1b"
MUTED = "#6b6b6b"
ACCENT = "#c0392b"
BLUE = "#1f4e79"
FILL = "#f4f1ea"
FILL2 = "#e3ecf5"
FILL3 = "#f7e0dc"


def box(ax, x, y, w, h, text, fc=FILL, ec=INK, fs=9, bold=False, lw=1.0, tc=INK):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, weight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.3, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 color=color, lw=lw, linestyle=ls, zorder=1,
                                 shrinkA=0, shrinkB=0))


def architecture_figure():
    fig, ax = plt.subplots(figsize=(14, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.005, 0.985, "A. Data path (one fixed contract, versioned with every checkpoint)",
            fontsize=11.5, weight="bold", color=INK, va="top")
    # provenance rows
    box(ax, 0.01, 0.86, 0.13, 0.085, "original DNG\n(MITAboveFiveK)", fs=8.5)
    box(ax, 0.175, 0.845, 0.20, 0.115,
        "rawpy render\nAHD · camera WB · no auto-bright\n16-bit sRGB", fc=FILL2, fs=8)
    box(ax, 0.405, 0.86, 0.10, 0.085, "X\ninput [3,H,W]", fc=FILL3, fs=8.5, bold=True)

    box(ax, 0.01, 0.71, 0.13, 0.085, "expert TIFF\n(A–E)", fs=8.5)
    box(ax, 0.175, 0.70, 0.20, 0.095, "ICC → sRGB\nROMM profile, LittleCMS2", fc=FILL2, fs=8)
    box(ax, 0.405, 0.71, 0.10, 0.085, "Y\ntarget [3,H,W]", fc=FILL3, fs=8.5, bold=True)

    box(ax, 0.01, 0.555, 0.13, 0.095, "fivek.lrcat\n(read-only SQLite)", fs=8.5)
    box(ax, 0.175, 0.545, 0.20, 0.115,
        "A–E collection membership\n→ active XMP (crs:HasSettings)\n→ 7 Develop values + expert",
        fc=FILL2, fs=7.8)
    box(ax, 0.405, 0.545, 0.10, 0.10, "P [7]\nE ∈ {A…E}", fc=FILL3, fs=8.5, bold=True)

    arrow(ax, 0.14, 0.902, 0.175, 0.902)
    arrow(ax, 0.375, 0.902, 0.405, 0.902)
    arrow(ax, 0.14, 0.752, 0.175, 0.752)
    arrow(ax, 0.375, 0.752, 0.405, 0.752)
    arrow(ax, 0.14, 0.602, 0.175, 0.602)
    arrow(ax, 0.375, 0.602, 0.405, 0.602)

    box(ax, 0.535, 0.70, 0.185, 0.245,
        "geometry + crops\n\nSIFT/RANSAC verified\ncentre-crop to common frame\nvalidity mask\n\nsynchronised 256² / 512²",
        fc=FILL2, fs=7.8)
    arrow(ax, 0.505, 0.902, 0.535, 0.902)
    arrow(ax, 0.505, 0.752, 0.535, 0.752)

    box(ax, 0.755, 0.80, 0.235, 0.10,
        "tensors\nX, Y  [3,H,W] ∈ [0,1]\nmask [1,H,W]", fc=FILL2, fs=7.8)
    arrow(ax, 0.72, 0.875, 0.755, 0.875)

    box(ax, 0.535, 0.545, 0.235, 0.10,
        "normalise P\nμ, σ fitted on TRAIN sources only\n(saved in the model package)",
        fc=FILL2, fs=7.8)
    arrow(ax, 0.505, 0.595, 0.535, 0.595)

    # ---- model panel
    ax.text(0.005, 0.49, "B. Conditioned U-Net fθ(X, P, E)  —  M3, base_channels = 16, 2,041,139 trainable parameters",
            fontsize=11.5, weight="bold", color=INK, va="top")

    # encoder
    stages = [
        (0.035, "enc1\n3→16\nH×W"),
        (0.145, "enc2\n16→32\nH/2"),
        (0.255, "enc3\n32→64\nH/4"),
        (0.365, "enc4\n64→128\nH/8"),
        (0.475, "bottleneck\n128→256\nH/16"),
    ]
    for i, (x, label) in enumerate(stages):
        box(ax, x, 0.245, 0.085, 0.15, label, fc=FILL, fs=7.6)
        box(ax, x, 0.405, 0.085, 0.032, "FiLM", fc="#ffe9a8", fs=7.4, bold=True)
        if i < len(stages) - 1:
            arrow(ax, x + 0.085, 0.32, stages[i + 1][0], 0.32)
    # decoder
    dec = [(0.60, "dec4\n256→128"), (0.70, "dec3\n128→64"), (0.79, "dec2\n64→32"), (0.875, "dec1\n32→16")]
    for x, label in dec:
        box(ax, x, 0.245, 0.075, 0.15, label, fc=FILL, fs=7.6)
    arrow(ax, 0.56, 0.32, 0.60, 0.32)
    for i in range(len(dec) - 1):
        arrow(ax, dec[i][0] + 0.075, 0.32, dec[i + 1][0], 0.32)
    box(ax, 0.875, 0.10, 0.075, 0.10, "1×1\nsigmoid", fc=FILL3, fs=7.6, bold=True)
    arrow(ax, 0.9125, 0.245, 0.9125, 0.20)
    ax.text(0.9125, 0.055, "Ŷ  [3,H,W]", ha="center", fontsize=9, color=ACCENT, weight="bold")

    # skips
    for x, src, dst in [(0.035, 0.395, 0.875), (0.145, 0.395, 0.79), (0.255, 0.395, 0.70), (0.365, 0.395, 0.60)]:
        pass
    ax.annotate("", xy=(0.875, 0.22), xytext=(0.06, 0.22),
                arrowprops=dict(arrowstyle="-", color="#b9b9b9", lw=7, alpha=0.35), zorder=0)
    ax.text(0.47, 0.196, "skip concats (4)", fontsize=7.2, color=MUTED, ha="center")

    # conditioning path
    box(ax, 0.035, 0.055, 0.14, 0.075, "P [7]  (normalised)", fc=FILL3, fs=8, bold=True)
    box(ax, 0.195, 0.05, 0.125, 0.085, "MLP\n7→64→64", fc=FILL2, fs=8)
    box(ax, 0.335, 0.05, 0.115, 0.085, "Embedding\n5→64", fc=FILL2, fs=8)
    box(ax, 0.47, 0.05, 0.175, 0.085, "concat [128] → Linear\n→ c [64]", fc=FILL2, fs=8)
    box(ax, 0.665, 0.05, 0.30, 0.085,
        "FiLM:  F′ = F · (1 + γ(c)) + β(c)\nat all 5 stages / bottleneck", fc="#ffe9a8", fs=8, bold=True)
    arrow(ax, 0.175, 0.0925, 0.195, 0.0925)
    arrow(ax, 0.32, 0.0925, 0.335, 0.0925)
    arrow(ax, 0.45, 0.0925, 0.47, 0.0925)
    arrow(ax, 0.645, 0.0925, 0.665, 0.0925)
    arrow(ax, 0.815, 0.135, 0.50, 0.245, color="#c9a227", lw=1.4, ls="--")
    ax.text(0.665, 0.152, "γ, β → every FiLM block", fontsize=7.4, color="#8a6d1b")

    fig.savefig(OUT / "architecture.png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curves_figure():
    runs = [
        ("notebook07_5_image_only_baseline", "M0  X", "#8c8c8c"),
        ("notebook07_6_expert_only_baseline", "M1  X, E", "#2e8b57"),
        ("notebook08_conditioned_full_training", "M3  X, P, E (FiLM)", BLUE),
        ("notebook09_semantic_conditioned_full_training", "M4  M3 + SegFormer prior", "#8e44ad"),
        ("notebook10_segformer_unet", "M7  SegFormer encoder", "#d68910"),
        ("notebook10_1_segformer_unet_detail", "M7.1  M7 + detail skip", ACCENT),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    ax = axes[0]
    for run, label, color in runs:
        p = EXP / run / "training_history.csv"
        rows = list(csv.DictReader(open(p)))
        ep = [int(r["epoch"]) for r in rows]
        val = [float(r["val_masked_l1"]) for r in rows]
        ax.plot(ep, val, label=label, color=color, lw=1.7)
        best_i = int(np.argmin(val))
        ax.plot([ep[best_i]], [val[best_i]], "o", ms=4.5, color=color)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation masked L1")
    ax.set_title("Validation masked L1 (256² crops, seed 42)", fontsize=10.5, color=INK)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=7.6, frameon=False)
    ax.set_ylim(0.07, 0.20)

    # 512-crop rescoring table
    p = EXP / "notebook10_2_segformer_unet_detail_512_detloss" / "package_comparison_512crops.csv"
    rows = list(csv.DictReader(open(p)))
    short = {"M3 conv U-Net @256": "M3\n256²", "M4 semantic @256": "M4\n256²",
             "M7 SegFormer @256": "M7\n256²", "M7.1 SegFormer+detail @256": "M7.1\n256²",
             "M7.1 + detail loss @512": "M7.1+det\n512²"}
    names = [r["model"] for r in rows]
    l1 = [float(r["masked_l1"]) for r in rows]
    det = [float(r["masked_detail_l1"]) for r in rows]
    ret = [float(r["detail_retained_pct"]) for r in rows]
    labels = [short.get(n, n) for n in names]
    colors = [BLUE, "#8e44ad", "#d68910", ACCENT, "#7d3c98"]

    ax = axes[1]
    bars = ax.bar(range(len(l1)), l1, color=colors, width=0.66)
    ax.set_xticks(range(len(l1)))
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel("masked L1 (lower is better)")
    ax.set_title("All packages re-scored on identical 512² centre crops", fontsize=10.5)
    ax.set_ylim(0.06, 0.092)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for b, v in zip(bars, l1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.4f}", ha="center", fontsize=7.6)

    ax = axes[2]
    bars = ax.bar(range(len(ret)), ret, color=colors, width=0.66)
    ax.axhline(100, color=MUTED, ls="--", lw=1)
    ax.set_xticks(range(len(ret)))
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel("% of target gradient energy retained")
    ax.set_title("High-frequency detail retained", fontsize=10.5)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for b, v in zip(bars, ret):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    from draw_model_architecture import main as draw_model_architecture
    from draw_extended_architectures import main as draw_extended_architectures

    draw_model_architecture()
    draw_extended_architectures()
    curves_figure()
    print("wrote", OUT / "architecture.png", OUT / "training_curves.png")
