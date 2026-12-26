#!/usr/bin/env python3
"""Exact 52-Layer VRAM/DDR4 Byte Ledger & Measured-Kernel Extrapolation.

Reads phase1_results.json (measured in Phase 1) plus results/table1_summary.csv
and results/table3_summary.csv (read-only baselines). Explicitly separates
[MEASURED] values from [PROJECTED] 52-layer extrapolations and prints the
exact formula for every projected number.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P1 = HERE / "phase1_results.json"
T1 = ROOT / "results" / "table1_summary.csv"
T3 = ROOT / "results" / "table3_summary.csv"

L = 52
H = 6656
D_FF = 19968
I_GPU = 4096
I_CPU = D_FF - I_GPU  # 15872
GIB = 1024**3


def fmt_gib(b: float) -> str:
    return f"{b / GIB:.3f} GiB ({b / 1e9:.2f} GB)"


def main():
    d = json.loads(P1.read_text(encoding="utf-8"))
    sb = d["suite_b_bf16_drift"]
    sc = d["suite_c_perf_shootout"]
    sd = d["suite_d_vram_residency"]

    # Read-only paper baselines
    t3_rows = list(csv.DictReader(T3.open(encoding="utf-8")))
    t1_rows = list(csv.DictReader(T1.open(encoding="utf-8")))

    # ---- Exact 52-Layer VRAM Ledger (INT4-g128 + FP16 scales) ----
    # Per layer: q=4096, k=256, v=256, gate=4096, o=4096->6656 => 85,196,800 params
    attn_params_52 = L * ((4096 + 256 + 256 + 4096) * H + H * 4096)
    igpu_params_52 = L * (3 * I_GPU * H)
    lm_head_params = 202048 * H
    q4_bpp = 0.5 + 2.0 / 128.0  # 0.515625 B/param (INT4 + FP16 scale per g=128)
    dflash_q4_bytes = 1271009792  # measured on-disk INT4 DFlash-2 (07_glimmer_300tps)
    kv_8k_bytes = (39 * 2048 + 13 * 8192) * 1024  # 52 KiB/tok hybrid @ 8K
    ws_bytes = int(0.60 * GIB)

    vram_items = [
        ("52L INT4-g128 Attention (incl. gate_proj)", attn_params_52 * q4_bpp),
        ("Untrimmed 5L INT4 DFlash-2", dflash_q4_bytes),
        ("Full 202,048-vocab INT4-g128 lm_head", lm_head_params * q4_bpp),
        (f"52L INT4-g128 I_gpu FFN ({I_GPU}/{D_FF} = {100*I_GPU/D_FF:.1f}%)", igpu_params_52 * q4_bpp),
        ("Hybrid KV cache (8K ctx, 39x2K + 13x8K)", kv_8k_bytes),
        ("Compute / scratch workspace", ws_bytes),
    ]
    vram_total = sum(v for _, v in vram_items)

    print("# `08_dflash_step_52layer` Phase 1 — Verified Byte Ledger & Extrapolation\n")
    print("## 1. Paper Reference Baselines (`[MEASURED]` from `results/`)")
    for r in t3_rows:
        print(f"- **table3 `{r['mode']}` g={r['group_size']} ({r['prompts']} prompts):** mean KL=`{float(r['mean_kl_divergence']):.3e}`, max |dlogit|=`{r['max_abs_logit_error']}`, **top-1 flip=`{r['top1_greedy_flip_rate_percent']}%`**")
    for r in t1_rows:
        if r["config"] in ("C_double_buffer_avx2", "D_dflash2_k8"):
            print(f"- **table1 `{r['config']}`:** {float(r['mean_effective_s_per_tok']):.2f} s/tok (`{float(r['mean_tok_s']):.3f} tok/s`), mean_acc_tok/sweep=`{r['mean_tokens_per_sweep'] or '1'}`")

    print("\n## 2. Exact 52-Layer VRAM Allocation Ledger (`<= 6.50–6.80 GiB` cap)")
    print("| Component | Bytes |")
    print("|---|---:|")
    for name, b in vram_items:
        print(f"| {name} | {fmt_gib(b)} |")
    print(f"| **TOTAL DEDICATED VRAM** | **{fmt_gib(vram_total)}** |")
    print(f"- **WDDM Residency Test `[MEASURED]`:** Adapter Ded before={sd.get('adapter_dedicated_before_gib', 0):.2f} GiB (other apps≈{sd.get('other_apps_holding_vram_gib', 0):.2f} GiB) | Tested={sd['requested_gib']:.2f} GiB, Proc Ded={sd['during']['dedicated_mib']/1024:.2f} GiB, Shared delta={sd['shared_spill_delta_mib']:+.1f} MiB, **PASS={sd['pass_zero_spill']}**\n")

    # ---- Measured 1-Layer GPU & CPU Components ----
    g = sc["gpu_ocl"]
    gpu_attn_16 = g["attn_qkvg"]["M16"]["best_gpu_ms"] + g["attn_o"]["M16"]["best_gpu_ms"]
    gpu_igpu_16 = g["igpu_gu"]["M16"]["best_gpu_ms"] + g["igpu_down"]["M16"]["best_gpu_ms"]
    gpu_dflash_16 = 5 * (g["dflash_qkvg"]["M16"]["best_gpu_ms"] + g["attn_o"]["M16"]["best_gpu_ms"] + g["dflash_gu"]["M16"]["best_gpu_ms"] + g["dflash_down"]["M16"]["best_gpu_ms"])
    gpu_head_16 = g["lm_head_202k"]["M16"]["best_gpu_ms"]
    pcie_rt = sc["pcie"]["m16_fp16_208kib"]["rt_ms"]

    # Pick fastest CPU thread count per mode at M=16 across all measured thread counts (4T, 6T, 8T)
    def best_cpu(key):
        best = None
        for nt_key, entry in sc["cpu_avx2"].items():
            m16 = entry["M16"]
            cand = (m16[f"{key}_ms"], m16[f"{key}_gbps"], m16[f"{key}_bytes"], nt_key)
            if best is None or cand[0] < best[0]:
                best = cand
        return best

    print("## 3. `[MEASURED]` Phase 1 BF16 Drift (Layer 14, All Answer Tokens Across 8 Seqs)")
    print("| Tier | Post-FFN Cos (min) | Post-FFN Rel L2 | Full Residual Cos | SNR (dB) |")
    print("|---|---:|---:|---:|---:|")
    for label, key in [
        ("Tier 1/2: Q4 GPU + Q4xQ8 CPU (100%)", "tier1_2_q4_dense"),
        ("Tier 3: Q4 GPU + Q2 H256 T-MAC CPU (100%)", "tier3_q2_had256_tmac_dense"),
        ("Ref: Q4 GPU + Q2 H256 FP32-ref (100%)", "tier3_q2_had256_fp32ref_dense"),
        ("Tier 4a: Q4 GPU + Q2 Runtime-Scr 30%", "tier4a_q2_screened_30pct"),
        ("Tier 4b: Q4 GPU + Q2 Runtime-Scr 50%", "tier4b_q2_screened_50pct"),
    ]:
        m = sb[key]
        print(
            f"| {label} | {m['post_ffn_norm']['cosine_mean']:.5f} ({m['post_ffn_norm']['cosine_min']:.5f}) | "
            f"{m['post_ffn_norm']['rel_l2_mean']:.4f} | {m['full_residual']['cosine_mean']:.5f} | {m['full_residual']['snr_db_mean']:.1f} |"
        )

    print("\n## 4. `[MEASURED]` Single-Layer GPU Components (`M=16` OpenCL INT4-g128)")
    print(f"- **52L Attn projection:** `{gpu_attn_16:.3f} ms/L × 52 = {52*gpu_attn_16:.1f} ms`")
    print(f"- **52L I_gpu FFN projection:** `{gpu_igpu_16:.3f} ms/L × 52 = {52*gpu_igpu_16:.1f} ms` *(overlapped w/ CPU FFN)*")
    print(f"- **Untrimmed 5L INT4 DFlash-2 projection:** `{gpu_dflash_16:.1f} ms/block` *(linear-GEMM proxy; attn/conv extra)*")
    print(f"- **Full 202k INT4 `lm_head`:** `{gpu_head_16:.2f} ms/sweep`")
    print(f"- **PCIe FP16 round-trip `[16, 6656]` × 52:** `{pcie_rt:.4f} ms/L × 52 = {52*pcie_rt:.2f} ms`")

    # ---- Extrapolated 52-Layer Sweep & tok/s (explicit formula!) ----
    # Note: Formula = A_eff / (52*gpu_attn_16 + 52*pcie_rt + 52*max(gpu_igpu_16, cpu_ms) + gpu_head_16 + gpu_dflash_16)
    # XMP projection scales ONLY the CPU time by (26.73 / 35.60) = 0.7508 if CPU BW-bound (honestly noted!).
    xmp_scale = 26.73 / 35.60
    print("\n## 5. `[PROJECTED]` 52-Layer Sweep Latency & Decode `tok/s`")
    print("> Formula: `tok/s = A_eff / (52*gpu_attn + 52*pcie_rt + 52*max(gpu_igpu, cpu_layer) + lm_head + dflash_5L)`  ")
    print("> Linear chain `A_eff = 7.2` (extrapolated from measured `5.37` @ K=8); 16-node tree `A_eff = 9.4` (est.).  ")
    print("> A-XMP 3200 MT/s column multiplies `cpu_layer` by `26.73 / 35.60 = 0.751` (exact dual-channel ratio).\n")
    print("| Tier | CPU 1-Layer `[MEASURED]` | 52L DDR4 GB | Sweep ms (2400 MT/s) | **`tok/s` (2400)** | **`tok/s` (A-XMP 3200 est.)** |")
    print("|---|---|---:|---:|---:|---:|")
    configs = [
        ("Tier 1: Q4xQ8 dense (chain 7.2)", "ffn_q4", 7.2),
        ("Tier 2: Q4xQ8 dense (tree 9.4)", "ffn_q4", 9.4),
        ("Tier 3: Q2 H256 T-MAC dense (tree 9.4)", "ffn_q2_tmac", 9.4),
        ("Tier 4a: Q2 Runtime-Scr 30% (tree 9.4)", "ffn_q2_scr30", 9.4),
        ("Tier 4b: Q2 Runtime-Scr 50% (tree 9.4)", "ffn_q2_scr50", 9.4),
    ]
    for label, key, a_eff in configs:
        c_ms, c_gbps, c_bytes, nt = best_cpu(key)
        fixed_ms = 52 * (gpu_attn_16 + pcie_rt) + gpu_head_16 + gpu_dflash_16
        sw_2400 = fixed_ms + 52 * max(gpu_igpu_16, c_ms)
        sw_3200 = fixed_ms + 52 * max(gpu_igpu_16, c_ms * xmp_scale)
        print(
            f"| {label} | {c_ms:.2f} ms ({nt}, {c_gbps:.1f} GB/s) | {52*c_bytes/1e9:.2f} GB | "
            f"{sw_2400:.1f} ms | **{a_eff / (sw_2400/1e3):.1f}** | **{a_eff / (sw_3200/1e3):.1f}** |"
        )


if __name__ == "__main__":
    main()
