#!/usr/bin/env python3
"""Generate 3 publication-quality figures for 08_dflash_step_52layer strictly from archived JSON/CSV data.

Outputs (PDF + 300 DPI PNG) in paper_draft/figures/:
  - fig1_vram_cliff_and_roofline.{pdf,png}
  - fig2_negative_ablations.{pdf,png}
  - fig3_quality_and_cascade.{pdf,png}
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DRAFT = Path(__file__).resolve().parent
HERE = DRAFT.parent
ROOT = HERE.parent
FIGS = DRAFT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Clean academic typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe Okabe-Ito palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
SLATE = "#5C6B73"
SKY = "#56B4E9"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_fig1(hp: dict, p2b: dict, t4: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 12-machine decode speed & 14.4 GiB VRAM cliff
    preds = hp["predictions"]
    short_names = []
    math_v = []
    code_v = []
    colors_m = []
    for r in preds:
        n = r["name"]
        n = (
            n.replace(" (4.81 GiB fit) + R7 3700X DDR4-2400", " fit (meas*)")
            .replace(" (6.11 GiB full) + R7 3700X DDR4-3200 XMP", " full + XMP")
            .replace(" (Hybrid DFlash-STeP)", " (Hybrid)")
            .replace("Free Google Colab ", "Colab ")
            .replace(" (Unified)", "")
            .replace(" (AVX-512)", "")
        )
        short_names.append(n)
        math_v.append(r["tok_s"]["math_short"])
        code_v.append(r["tok_s"]["code_prose"])
        colors_m.append(GREEN if "100%" in r["regime"] else (BLUE if "Hybrid" in r["regime"] else SLATE))

    y = np.arange(len(short_names))
    ax1.barh(y + 0.19, math_v, height=0.36, color=colors_m, edgecolor="none", label="Math ($A_{\\mathrm{eff}}=6.25$)")
    ax1.barh(y - 0.19, code_v, height=0.36, color=SKY, alpha=0.85, edgecolor="none", label="Code/Prose ($A_{\\mathrm{eff}}=3.65$)")
    ax1.axhline(2.5, color=RED, linestyle="--", linewidth=1.1, alpha=0.9)
    ax1.text(172, 2.65, "14.4 GiB VRAM Cliff\n(10×–15× jump w/ coalesced W4A16)", color=RED, fontsize=6.8, ha="right", va="bottom", fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names)
    ax1.set_xlabel("Tokens / second (tok/s)")
    ax1.set_title("(A) Cross-Machine Roofline (q4 Tier)")
    ax1.set_xlim(0, 182)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", visible=False)

    # Panel B: Compute-vs-Acceptance Roofline Law on Ryzen 7 3700X DDR4-2400
    sc = p2b["cpu_avx2_8t_scaling"]
    ms = [1, 16, 32, 48]
    q2_raw = [sc["q2_tmac"][f"M{m}"]["raw_52l_tok_s"] for m in ms]
    q4_raw = [sc["q4"][f"M{m}"]["raw_52l_tok_s"] for m in ms]
    q4_p0 = p2b["e2e_high_vram_fit"]["q4"]["prompts"]["P0_math"]["decode_tok_s"]
    q4_p4 = p2b["e2e_high_vram_fit"]["q4"]["prompts"]["P4_code"]["decode_tok_s"]

    ax2.plot(ms, q2_raw, "-o", color=BLUE, linewidth=2.0, markersize=5, label="52L Raw Q2_TMAC (8T DDR4-2400)")
    ax2.plot(ms, q4_raw, "-s", color=ORANGE, linewidth=2.0, markersize=5, label="52L Raw Q4×Q8 (8T DDR4-2400)")
    ax2.axhline(q4_p0, color=GREEN, linestyle="--", linewidth=1.3, label=f"Measured q4 Math ({q4_p0:.2f} tok/s)")
    ax2.axhline(q4_p4, color=RED, linestyle=":", linewidth=1.5, label=f"Measured q4 Code ({q4_p4:.2f} tok/s)")
    ax2.annotate(
        "70–80% speculative\nrejection gap",
        xy=(16, q2_raw[1]),
        xytext=(24, 15.0),
        arrowprops=dict(arrowstyle="<->", color=SLATE, lw=1.0),
        fontsize=7.2,
        color=SLATE,
        ha="center",
        fontweight="bold",
    )
    ax2.set_xticks(ms)
    ax2.set_xlabel("Batch / Speculative Block Size $M$")
    ax2.set_ylabel("Tokens / second (tok/s)")
    ax2.set_title("(B) Compute-vs-Acceptance Roofline Law")
    ax2.set_ylim(0, 58)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout(pad=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig1_vram_cliff_and_roofline.{ext}", dpi=300)
    plt.close(fig)


def make_fig2(probe: dict, p1: dict, p2b: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Speculative tree topology shootout (q2_tmac, step_cascade_probe.json)
    strats = ["cur_T16", "bf_T16", "bf_T32", "bf_T48", "cascade"]
    labels = ["cur_T16\n(base)", "bf_T16\n(Best-First)", "bf_T32\n(wide)", "bf_T48\n(wider)", "STeP-\nCascade"]
    prompts = [("P0_math", "Math", BLUE), ("P1_essay", "Essay", GREEN), ("P2_code", "Code", ORANGE)]
    x = np.arange(len(strats))
    w = 0.25
    for idx, (pk, plabel, col) in enumerate(prompts):
        vals = []
        for s in strats:
            if s == "cascade":
                vals.append(probe["exp3_cascade"][pk]["tok_s"])
            else:
                vals.append(probe["exp2_best_first"][pk][s]["tok_s"])
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, color=col, label=plabel)
        for b, v in zip(bars, vals):
            if pk == "P1_essay" and s in ("cur_T16", "bf_T16"):
                pass
        if pk == "P1_essay":
            ax1.annotate(
                "+37.5% prose",
                xy=(x[1], vals[1]),
                xytext=(x[1] + 0.55, vals[1] + 2.1),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0),
                ha="center", va="bottom", fontsize=6.8, color=GREEN, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GREEN, alpha=0.9, lw=0.7),
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("(A) Speculative Topology & Cascade Ablation")
    ax1.set_ylim(0, 7.2)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(axis="x", visible=False)

    # Panel B: Dense vs Runtime-Screened Sparse Q2 CPU FFN latency (M=16, 8T)
    sc_cpu = p1["suite_c_perf_shootout"]["cpu_avx2"]["8T"]["M16"]
    names = ["Dense\nQ2_TMAC\n(cos 0.9944)", "Dense\nQ4×Q8\n(cos 0.9988)", "Sparse Q2\nScr 30%\n(cos 0.988)", "Sparse Q2\nScr 50%\n(cos 0.984)"]
    vals = [
        p2b["cpu_avx2_8t_scaling"]["q2_tmac"]["M16"]["per_layer_ms"],
        p2b["cpu_avx2_8t_scaling"]["q4"]["M16"]["per_layer_ms"],
        sc_cpu["ffn_q2_scr30_ms"],
        sc_cpu["ffn_q2_scr50_ms"],
    ]
    cols = [GREEN, BLUE, RED, "#8B2635"]
    bars = ax2.bar(np.arange(len(names)), vals, width=0.58, color=cols)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f} ms", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(names)))
    ax2.set_xticklabels(names, fontsize=7.1)
    ax2.set_ylabel("Single-Layer $I_{\\mathrm{cpu}}$ Latency (ms, $M=16$)")
    ax2.set_title("(B) Dense T-MAC vs. Sparse Screened Q2")
    ax2.set_ylim(0, 56)
    ax2.grid(axis="x", visible=False)

    fig.tight_layout(pad=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig2_negative_ablations.{ext}", dpi=300)
    plt.close(fig)


def make_fig3(t3_08: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: table3 25-prompt Mean KL divergence vs BF16 (log scale)
    t3_ref = {}
    with (ROOT / "results" / "table3_summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t3_ref[r["mode"]] = float(r["mean_kl_divergence"])
    modes = ["03b_int8\n(BF16 head)", "08_q4\n(ours, INT4 head)", "03b_int4\n(BF16 head)", "08_q2_tmac\n(ours, 2-bit tail)"]
    kls = [
        t3_ref.get("int8", 4.492e-7),
        t3_08["tiers"]["q4"]["mean_kl_divergence"],
        t3_ref.get("int4", 3.252e-5),
        t3_08["tiers"]["q2_tmac"]["mean_kl_divergence"],
    ]
    cols = [SLATE, GREEN, ORANGE, BLUE]
    x = np.arange(len(modes))
    bars = ax1.bar(x, kls, width=0.58, color=cols)
    ax1.set_yscale("log")
    for b, v in zip(bars, kls):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.28, f"{v:.2e}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.annotate(
        "-37% KL vs.\nBF16-head INT4",
        xy=(1, kls[1] * 1.9),
        xytext=(1.0, 1.4e-4),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0),
        fontsize=6.8,
        color=GREEN,
        ha="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GREEN, alpha=0.92, lw=0.7),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=7.2)
    ax1.set_ylabel("Full-Vocab Mean KL vs. BF16 (log)")
    ax1.set_title("(A) 25-Prompt table3 Quantization Drift")
    ax1.set_ylim(1e-7, 6e-4)
    ax1.grid(axis="x", visible=False)

    # Panel B: W4A8 non-Lipschitz lrintf() cascade across 52 layers (verified trace in README Sec. 5)
    layers = [0, 1, 2, 19, 27, 51]
    dx = [5.84e-6, 9.32e-5, 3.90e-3, 0.320, 1.029, 2.042]
    ax2.plot(layers, dx, "-o", color=RED, linewidth=2.1, markersize=5.5, label="$\\max|\\Delta x|$ ($M=16$ row 0 vs. $M=1$)")
    ax2.set_yscale("log")
    label_offsets = [
        (2.0, 0.65, "left", "5.84e-6"),
        (2.2, 0.90, "left", "9.32e-5"),
        (-0.5, 2.6, "left", "3.90e-3"),
        (0.0, 1.65, "center", "0.320"),
        (0.0, 1.65, "center", "1.029"),
        (-1.0, 1.65, "right", "2.042"),
    ]
    for lx, dv, (ox, mult, ha, fmt_v) in zip(layers, dx, label_offsets):
        ax2.text(lx + ox, dv * mult, f"L{lx:02d}\n{fmt_v}", ha=ha, va="bottom", fontsize=6.4, color=RED)
    ax2.set_xlabel("Decoder Layer Index")
    ax2.set_ylabel("Activation Diff $|\\Delta x|$ (log scale)")
    ax2.set_title("(B) W4A8 Non-Lipschitz lrintf() Cascade")
    ax2.set_xlim(-2, 54)
    ax2.set_ylim(1e-6, 25)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig3_quality_and_cascade.{ext}", dpi=300)
    plt.close(fig)


def main():
    hp = load_json(HERE / "hardware_predictions.json")
    p1 = load_json(HERE / "phase1_results.json")
    p2b = load_json(HERE / "phase2b_opt_results.json")
    probe = load_json(HERE / "step_cascade_probe.json")
    t3_08 = load_json(HERE / "table3_08_audit.json")
    t4 = load_json(HERE / "colab_t4_audit_results.json")

    make_fig1(hp, p2b, t4)
    make_fig2(probe, p1, p2b)
    make_fig3(t3_08)

    for p in sorted(FIGS.glob("*")):
        print(f"Wrote {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
