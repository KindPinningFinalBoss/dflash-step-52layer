#!/usr/bin/env python3
"""Calibrated Cross-Machine Speed Predictor for 08_dflash_step_52layer (Muse Glimmer 1.5 27.85B + DFlash-2 5L).

Self-calibrates against archived RX 570 + Ryzen 7 3700X measurements in:
  - phase1_results.json
  - phase2_audit_results.json
  - phase2b_opt_results.json
  - step_cascade_probe.json
and optionally recalibrates CUDA/T4 efficiency from a live colab_t4_audit_results.json.

Clearly separates [MEASURED] anchors from [PREDICTED] cross-machine estimates.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 1024**3

# ---- Exact Muse Glimmer 1.5 (27.85B text trunk) + 5L DFlash-2 constants ----
L = 52
H = 6656
D_FF = 19968
V = 202048

Q4_G128_BPP = 0.5 + 2.0 / 128.0     # 0.515625 B/param (INT4 + FP16 scale/128)
CPU_Q4_BPP = 0.5 + 4.0 / 128.0      # 0.531250 B/param (INT4 + FP32 scale/128)
CPU_Q2_BPP = 0.25 + 4.0 / 64.0      # 0.312500 B/param (INT2 + FP32 scale/64)

LM_HEAD_PARAMS = V * H                                      # 1,344,831,488
ATTN_PARAMS_52 = L * ((4096 + 256 + 256 + 4096) * H + H * 4096)  # 4,430,233,600
FFN_PARAMS_PER_CH_52 = L * 3 * H                            # 1,038,336 params/ch across 52L
FFN_PARAMS_52 = FFN_PARAMS_PER_CH_52 * D_FF                 # 20,733,493,248
TARGET_TRUNK_PARAMS = ATTN_PARAMS_52 + FFN_PARAMS_52        # 25,163,726,848
DFLASH_Q4_BYTES = int(1.280 * GIB)                          # 1.227 GiB DFlash-2 + 0.053 GiB 10 convs
DFLASH_PARAMS = int(DFLASH_Q4_BYTES / Q4_G128_BPP)          # ~2.66B effective INT4 params
KV_SCRATCH_GIB = 0.35                                       # 2K ctx KV + activations/scratch reserve

LM_HEAD_GIB = (LM_HEAD_PARAMS * Q4_G128_BPP) / GIB          # 0.646 GiB
DFLASH_GIB = DFLASH_Q4_BYTES / GIB                          # 1.280 GiB
ATTN_GIB = (ATTN_PARAMS_52 * Q4_G128_BPP) / GIB             # 2.127 GiB
FFN_GIB = (FFN_PARAMS_52 * Q4_G128_BPP) / GIB               # 9.954 GiB
ALL_GPU_MIN_GIB = LM_HEAD_GIB + DFLASH_GIB + ATTN_GIB + FFN_GIB + KV_SCRATCH_GIB  # ~14.36 GiB

# Acceptance rate bands (A_eff = published tokens per sweep, grounded in phase2 & probe audits)
A_EFF_BANDS = {
    "m1_ar": 1.00,
    "code_prose": 3.65,
    "math_short": 6.25,
    "high_accept": 9.40,
}


@dataclass
class MachineSpec:
    name: str
    kind: str                  # "discrete_gpu", "unified_gpu", "cpu_only"
    backend: str               # "cuda", "opencl", "metal", "cpu"
    vram_usable_gib: float     # Usable GPU VRAM (for unified, set equal to gpu-allocatable share)
    gpu_bw_gbps: float         # Peak GPU memory bandwidth (GB/s)
    gpu_tflops_fp16: float     # Effective peak FP16/FP32 compute for W4A16 GEMMs (TFLOP/s)
    ram_usable_gib: float      # Usable system DDR/RAM (GiB)
    ram_bw_gbps: float         # Sustained peak memory bandwidth (GB/s)
    cpu_simd_factor: float = 1.0   # Compute scaling vs Zen 2 AVX2 (1.0=AVX2, 1.35=AVX-512, 1.6=AMX)
    is_anchor: bool = False
    note: str = ""


CATALOG: list[MachineSpec] = [
    MachineSpec(
        "RX 570 8GB (4.81 GiB fit) + R7 3700X DDR4-2400",
        "discrete_gpu", "opencl", 4.81, 224.0, 5.19, 26.0, 25.2, 1.0,
        is_anchor=True, note="[MEASURED ANCHOR] phase2b_opt_results.json (q4)",
    ),
    MachineSpec(
        "RX 570 8GB (6.11 GiB full) + R7 3700X DDR4-3200 XMP",
        "discrete_gpu", "opencl", 6.46, 224.0, 5.19, 26.0, 33.6, 1.0,
        note="Desktop GPU apps closed + BIOS A-XMP 3200 MT/s",
    ),
    MachineSpec(
        "RTX 3060 12GB + DDR4-3200 (Hybrid DFlash-STeP)",
        "discrete_gpu", "cuda", 11.2, 360.0, 51.0, 26.0, 35.0, 1.1,
        note="Hybrid: ~6.8 GiB I_gpu in VRAM + ~3.1 GiB I_cpu in RAM",
    ),
    MachineSpec(
        "Free Google Colab Tesla T4 16GB",
        "discrete_gpu", "cuda", 15.0, 320.0, 65.0, 12.0, 25.0, 1.0,
        note="100% VRAM INT4-g128 (fused Triton W4A16)",
    ),
    MachineSpec(
        "RTX 4060 Ti 16GB",
        "discrete_gpu", "cuda", 15.2, 288.0, 88.0, 26.0, 40.0, 1.2,
        note="100% VRAM INT4-g128 (Ada Tensor Cores)",
    ),
    MachineSpec(
        "RTX 4070 Ti Super 16GB",
        "discrete_gpu", "cuda", 15.2, 672.0, 176.0, 26.0, 55.0, 1.25,
        note="100% VRAM INT4-g128 (high GDDR6X bandwidth)",
    ),
    MachineSpec(
        "RTX 3090 24GB",
        "discrete_gpu", "cuda", 23.0, 936.0, 142.0, 26.0, 45.0, 1.2,
        note="100% VRAM INT4-g128 + long KV context",
    ),
    MachineSpec(
        "RTX 4090 24GB",
        "discrete_gpu", "cuda", 23.0, 1008.0, 330.0, 26.0, 60.0, 1.35,
        note="100% VRAM INT4-g128 + fast prefill",
    ),
    MachineSpec(
        "Apple M2 Pro 32GB (Unified)",
        "unified_gpu", "metal", 24.0, 200.0, 13.6, 24.0, 200.0, 1.0,
        note="Unified Metal memory (zero PCIe copy)",
    ),
    MachineSpec(
        "Apple M4 Pro 24GB (Unified)",
        "unified_gpu", "metal", 18.0, 273.0, 18.4, 18.0, 273.0, 1.15,
        note="Unified Metal memory (100% INT4-g128 fit)",
    ),
    MachineSpec(
        "Apple M4 Max 48GB (Unified)",
        "unified_gpu", "metal", 36.0, 546.0, 36.8, 36.0, 546.0, 1.3,
        note="Unified Metal memory (high bandwidth)",
    ),
    MachineSpec(
        "CPU-Only 32GB DDR5-5600 (AVX-512)",
        "cpu_only", "cpu", 0.0, 0.0, 0.0, 26.0, 65.0, 1.35,
        note="No discrete GPU; full 52L + DFlash-2 in DDR5",
    ),
]


def load_calibration() -> dict:
    p1 = json.loads((HERE / "phase1_results.json").read_text(encoding="utf-8"))
    p2 = json.loads((HERE / "phase2_audit_results.json").read_text(encoding="utf-8"))
    p2b = json.loads((HERE / "phase2b_opt_results.json").read_text(encoding="utf-8"))

    # Measured RX 570 CPU 8T M=16 raw FFN sweep (I_cpu = 15,872)
    cpu_q4_m16_ms = p2b["cpu_avx2_8t_scaling"]["q4"]["M16"]["total_52l_ms"]
    cpu_q2_m16_ms = p2b["cpu_avx2_8t_scaling"]["q2_tmac"]["M16"]["total_52l_ms"]
    cpu_q4_m1_ms = p2b["cpu_avx2_8t_scaling"]["q4"]["M1"]["total_52l_ms"]
    cpu_q2_m1_ms = p2b["cpu_avx2_8t_scaling"]["q2_tmac"]["M1"]["total_52l_ms"]

    # Measured RX 570 GPU OpenCL INT4-g128 bandwidth efficiency
    lm_m1_gbps = p1["suite_c_perf_shootout"]["gpu_ocl"]["lm_head_202k"]["M1"]["best_eff_gbps"]
    lm_m16_ms = p1["suite_c_perf_shootout"]["gpu_ocl"]["lm_head_202k"]["M16"]["best_gpu_ms"]

    return {
        "ref_ram_bw_gbps": 25.2,
        "cpu_q4_m16_52l_ms": cpu_q4_m16_ms,
        "cpu_q2_m16_52l_ms": cpu_q2_m16_ms,
        "cpu_q4_m1_52l_ms": cpu_q4_m1_ms,
        "cpu_q2_m1_52l_ms": cpu_q2_m1_ms,
        "gpu_ocl_m1_eta_bw": lm_m1_gbps / 224.0,
        "gpu_ocl_lm_m16_ms": lm_m16_ms,
        "anchors": {
            "q4_low_1_78": {
                "vram_gib": p2["tiers"]["q4"]["vram_used_gib"],
                "draft_ms": 1000.0 * p2["tiers"]["q4"]["audit3_five_prompts"][0]["draft_s"] / p2["tiers"]["q4"]["audit3_five_prompts"][0]["sweeps"],
                "verify_ms": 1000.0 * p2["tiers"]["q4"]["audit3_five_prompts"][0]["verify_s"] / p2["tiers"]["q4"]["audit3_five_prompts"][0]["sweeps"],
                "p0_tok_s": p2["tiers"]["q4"]["audit3_five_prompts"][0]["decode_tok_s"],
                "p0_acc": p2["tiers"]["q4"]["audit3_five_prompts"][0]["mean_published_per_sweep"],
            },
            "q2_low_1_81": {
                "vram_gib": p2["tiers"]["q2_tmac"]["vram_used_gib"],
                "draft_ms": 1000.0 * p2["tiers"]["q2_tmac"]["audit3_five_prompts"][0]["draft_s"] / p2["tiers"]["q2_tmac"]["audit3_five_prompts"][0]["sweeps"],
                "verify_ms": 1000.0 * p2["tiers"]["q2_tmac"]["audit3_five_prompts"][0]["verify_s"] / p2["tiers"]["q2_tmac"]["audit3_five_prompts"][0]["sweeps"],
                "p0_tok_s": p2["tiers"]["q2_tmac"]["audit3_five_prompts"][0]["decode_tok_s"],
                "p0_acc": p2["tiers"]["q2_tmac"]["audit3_five_prompts"][0]["mean_published_per_sweep"],
            },
            "q4_opt_4_81": {
                "vram_gib": p2b["e2e_high_vram_fit"]["q4"]["vram_used_gib"],
                "draft_ms": p2b["e2e_high_vram_fit"]["q4"]["prompts"]["P0_math"]["draft_ms"],
                "verify_ms": p2b["e2e_high_vram_fit"]["q4"]["prompts"]["P0_math"]["verify_ms"],
                "p0_tok_s": p2b["e2e_high_vram_fit"]["q4"]["prompts"]["P0_math"]["decode_tok_s"],
                "p0_acc": p2b["e2e_high_vram_fit"]["q4"]["prompts"]["P0_math"]["mean_published_per_sweep"],
            },
            "q2_opt_4_58": {
                "vram_gib": p2b["e2e_high_vram_fit"]["q2_tmac"]["vram_used_gib"],
                "draft_ms": p2b["e2e_high_vram_fit"]["q2_tmac"]["prompts"]["P0_math"]["draft_ms"],
                "verify_ms": p2b["e2e_high_vram_fit"]["q2_tmac"]["prompts"]["P0_math"]["verify_ms"],
                "p0_tok_s": p2b["e2e_high_vram_fit"]["q2_tmac"]["prompts"]["P0_math"]["decode_tok_s"],
                "p0_acc": p2b["e2e_high_vram_fit"]["q2_tmac"]["prompts"]["P0_math"]["mean_published_per_sweep"],
            },
        },
    }


def _place_weights(spec: MachineSpec, tier: str) -> dict:
    """Priority placement matching dag_engine.py: lm_head -> DFlash-2 -> 52L Attn -> I_gpu FFN."""
    if spec.kind == "cpu_only":
        return {"regime": "CPU RAM Only", "i_gpu": 0, "i_cpu": D_FF, "vram_used_gib": 0.0,
                "ram_used_gib": LM_HEAD_GIB + DFLASH_GIB + ATTN_GIB + (FFN_PARAMS_52 * (CPU_Q4_BPP if tier == "q4" else CPU_Q2_BPP)) / GIB}

    usable = max(0.0, spec.vram_usable_gib - KV_SCRATCH_GIB)
    if usable >= LM_HEAD_GIB + DFLASH_GIB + ATTN_GIB + FFN_GIB:
        regime = "Unified GPU (100%)" if spec.kind == "unified_gpu" else "100% GPU VRAM"
        return {"regime": regime, "i_gpu": D_FF, "i_cpu": 0,
                "vram_used_gib": LM_HEAD_GIB + DFLASH_GIB + ATTN_GIB + FFN_GIB + KV_SCRATCH_GIB,
                "ram_used_gib": 0.0}

    # Hybrid VRAM + RAM (DFlash-STeP)
    rem = usable
    placed_ovf_gib = 0.0
    for sz in (LM_HEAD_GIB, DFLASH_GIB, ATTN_GIB):
        if rem >= sz:
            rem -= sz
        else:
            placed_ovf_gib += sz
    per_ch_gib = (FFN_PARAMS_PER_CH_52 * Q4_G128_BPP) / GIB
    i_gpu = min(D_FF, int(rem // per_ch_gib) // 256 * 256)
    i_cpu = D_FF - i_gpu
    cpu_bpp = CPU_Q4_BPP if tier == "q4" else CPU_Q2_BPP
    ram_used_gib = placed_ovf_gib + (FFN_PARAMS_PER_CH_52 * i_cpu * cpu_bpp) / GIB
    if ram_used_gib > spec.ram_usable_gib:
        return {"regime": "Cannot Fit", "i_gpu": i_gpu, "i_cpu": i_cpu,
                "vram_used_gib": usable - rem + KV_SCRATCH_GIB, "ram_used_gib": ram_used_gib}
    return {
        "regime": "Hybrid VRAM+RAM (DFlash-STeP)",
        "i_gpu": i_gpu,
        "i_cpu": i_cpu,
        "vram_used_gib": (usable - rem) + i_gpu * per_ch_gib + KV_SCRATCH_GIB,
        "ram_used_gib": ram_used_gib,
        "ovf_fixed_gib": placed_ovf_gib,
    }


def predict_machine(spec: MachineSpec, tier: str, calib: dict, t4_scale: float = 1.0) -> dict:
    pl = _place_weights(spec, tier)
    if pl["regime"] == "Cannot Fit":
        return {"name": spec.name, "tier": tier, **pl, "fits": False, "note": spec.note}

    if pl["regime"] in ("100% GPU VRAM", "Unified GPU (100%)"):
        # Fused W4A16 GPU execution: bytes / eff_bw vs flops / eff_tflops
        if spec.backend == "cuda":
            eta_bw = 0.78 * t4_scale
            eta_flop = 0.35 * t4_scale
            fixed_ovh_ms = 14.0  # RMSNorm, RoPE, SDPA attention, kernel launches (52L)
            df_ovh_ms = 3.5      # 5L DFlash-2 conv/attn/norm
        elif spec.backend == "metal":
            eta_bw = 0.76
            eta_flop = 0.38
            fixed_ovh_ms = 18.0
            df_ovh_ms = 4.5
        else:
            eta_bw = calib["gpu_ocl_m1_eta_bw"]
            eta_flop = 0.25
            fixed_ovh_ms = 40.0
            df_ovh_ms = 10.0

        def _gemm_ms(bytes_cnt: float, params: float, M: int) -> float:
            t_bw = (bytes_cnt / 1e9) / (spec.gpu_bw_gbps * eta_bw) * 1000.0
            t_fl = (2.0 * params * M / 1e12) / (spec.gpu_tflops_fp16 * eta_flop) * 1000.0
            return max(t_bw, t_fl)

        target_bytes = (LM_HEAD_PARAMS + TARGET_TRUNK_PARAMS) * Q4_G128_BPP
        target_params = LM_HEAD_PARAMS + TARGET_TRUNK_PARAMS
        df_bytes = DFLASH_Q4_BYTES + LM_HEAD_PARAMS * Q4_G128_BPP  # draft 5L + lm_head
        df_params = DFLASH_PARAMS + LM_HEAD_PARAMS

        m1_ms = _gemm_ms(target_bytes, target_params, 1) + fixed_ovh_ms
        verify_ms = _gemm_ms(target_bytes, target_params, 16) + fixed_ovh_ms
        draft_ms = _gemm_ms(df_bytes, df_params, 16) + df_ovh_ms
        sweep_ms = draft_ms + verify_ms
    elif pl["regime"] == "CPU RAM Only":
        cpu_bpp = CPU_Q4_BPP if tier == "q4" else CPU_Q2_BPP
        bw_scale = spec.ram_bw_gbps / calib["ref_ram_bw_gbps"]
        # Scale measured M=16 15,872-ch FFN sweep to all target + DFlash weights
        ref_m16_ms = calib["cpu_q4_m16_52l_ms"] if tier == "q4" else calib["cpu_q2_m16_52l_ms"]
        ref_bytes = FFN_PARAMS_PER_CH_52 * 15872 * cpu_bpp
        all_target_bytes = (LM_HEAD_PARAMS + ATTN_PARAMS_52 + FFN_PARAMS_52) * cpu_bpp
        df_bytes = (DFLASH_PARAMS + LM_HEAD_PARAMS) * cpu_bpp
        eff_scale = min(bw_scale, spec.cpu_simd_factor * 1.45)
        verify_ms = ref_m16_ms * (all_target_bytes / ref_bytes) / eff_scale + 35.0
        draft_ms = ref_m16_ms * (df_bytes / ref_bytes) / eff_scale + 15.0
        ref_m1_ms = calib["cpu_q4_m1_52l_ms"] if tier == "q4" else calib["cpu_q2_m1_52l_ms"]
        m1_ms = ref_m1_ms * (all_target_bytes / ref_bytes) / bw_scale + 15.0
        sweep_ms = draft_ms + verify_ms
    else:
        # Hybrid VRAM + RAM (DFlash-STeP): anchored directly to measured RX 570 + Zen 2 phase2b_opt_results.json!
        i_gpu, i_cpu = pl["i_gpu"], pl["i_cpu"]
        cpu_bpp = CPU_Q4_BPP if tier == "q4" else CPU_Q2_BPP
        ref_i_cpu = 15872.0
        ref_m16_ms = calib["cpu_q4_m16_52l_ms"] if tier == "q4" else calib["cpu_q2_m16_52l_ms"]
        bw_ratio = spec.ram_bw_gbps / calib["ref_ram_bw_gbps"]
        # Effective CPU scaling balances bandwidth (dominant on DDR4) with SIMD compute ceiling
        cpu_eff_scale = bw_ratio if bw_ratio <= 1.5 else min(bw_ratio, 1.5 * spec.cpu_simd_factor)
        ovf_fixed_gib = pl.get("ovf_fixed_gib", 0.0)
        ovf_ratio = (ovf_fixed_gib * GIB) / (FFN_PARAMS_PER_CH_52 * ref_i_cpu * cpu_bpp)

        # In current dag_engine.py, overflowed Attn/I_gpu Q4 tensors also run on CPU Q4xQ8
        cpu_icpu_ms = ref_m16_ms * (i_cpu / ref_i_cpu) / cpu_eff_scale
        cpu_ovf_ms = calib["cpu_q4_m16_52l_ms"] * ovf_ratio / cpu_eff_scale

        # GPU work (Attn + lm_head + I_gpu overlapped with CPU)
        eta_bw_m16 = 0.22 if spec.backend == "opencl" else 0.72
        attn_head_bytes = (ATTN_PARAMS_52 + LM_HEAD_PARAMS) * Q4_G128_BPP
        gpu_attn_ms = ((attn_head_bytes / 1e9) / (spec.gpu_bw_gbps * eta_bw_m16)) * 1000.0 if ovf_fixed_gib == 0 else 65.0
        igpu_bytes = FFN_PARAMS_PER_CH_52 * i_gpu * Q4_G128_BPP
        gpu_igpu_ms = ((igpu_bytes / 1e9) / (spec.gpu_bw_gbps * eta_bw_m16)) * 1000.0

        # Non-FFN host overhead (CPU eager norms/RoPE/SDPA + sync): ~430–500 ms measured in phase2b (scaled mildly with CPU)
        host_ovh_ms = (460.0 if tier == "q4" else 390.0) / (spec.cpu_simd_factor ** 0.5)
        ffn_ms = max(cpu_icpu_ms, gpu_igpu_ms)
        verify_ms = ffn_ms + cpu_ovf_ms + gpu_attn_ms + host_ovh_ms

        # DFlash-2 draft (141-160 ms measured when resident on RX 570 GPU)
        draft_ms = (150.0 * (224.0 / spec.gpu_bw_gbps)) if ovf_fixed_gib < 1.0 else 310.0
        m1_ms = (calib["cpu_q4_m1_52l_ms"] if tier == "q4" else calib["cpu_q2_m1_52l_ms"]) * ((i_cpu / ref_i_cpu) / cpu_eff_scale) + 120.0
        sweep_ms = draft_ms + verify_ms

    tok_s = {k: (1000.0 * a / sweep_ms if k != "m1_ar" else 1000.0 / m1_ms) for k, a in A_EFF_BANDS.items()}
    return {
        "name": spec.name,
        "tier": tier,
        "fits": True,
        "regime": pl["regime"],
        "i_gpu": pl["i_gpu"],
        "i_cpu": pl["i_cpu"],
        "vram_used_gib": round(pl["vram_used_gib"], 2),
        "ram_used_gib": round(pl["ram_used_gib"], 2),
        "m1_ms": round(m1_ms, 1),
        "draft_ms": round(draft_ms, 1),
        "verify_ms": round(verify_ms, 1),
        "sweep_ms": round(sweep_ms, 1),
        "tok_s": {k: round(v, 2) for k, v in tok_s.items()},
        "note": spec.note,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["q4", "q2_tmac"], default="q4")
    ap.add_argument("--t4-json", type=Path, default=None, help="Optional live colab_t4_audit_results.json for CUDA recalibration")
    ap.add_argument("--custom", action="store_true")
    ap.add_argument("--name", default="Custom Machine")
    ap.add_argument("--kind", choices=["discrete_gpu", "unified_gpu", "cpu_only"], default="discrete_gpu")
    ap.add_argument("--backend", choices=["cuda", "opencl", "metal", "cpu"], default="cuda")
    ap.add_argument("--vram-gib", type=float, default=15.0)
    ap.add_argument("--gpu-bw", type=float, default=320.0)
    ap.add_argument("--gpu-tflops", type=float, default=65.0)
    ap.add_argument("--ram-gib", type=float, default=16.0)
    ap.add_argument("--ram-bw", type=float, default=32.0)
    args = ap.parse_args()

    calib = load_calibration()
    t4_scale = 1.0
    if args.t4_json and args.t4_json.is_file():
        t4_data = json.loads(args.t4_json.read_text(encoding="utf-8"))
        fp = t4_data.get("five_prompts") or t4_data.get("coalesced_col_i32_triton", {}).get("five_prompts", {})
        p0_t4 = fp.get("P0_math", {}).get("tree", {})
        if p0_t4.get("draft_ms") and p0_t4.get("verify_ms"):
            t4_spec = next(m for m in CATALOG if "T4" in m.name)
            base_pred = predict_machine(t4_spec, "q4", calib, t4_scale=1.0)
            t4_scale = base_pred["sweep_ms"] / (p0_t4["draft_ms"] + p0_t4["verify_ms"])
            print(f"[recalibrated] Live T4 scale factor = {t4_scale:.3f}")

    # Validate predictor directly against measured RX 570 anchors (phase2b_opt_results.json)
    rx_q4_spec = CATALOG[0]
    rx_q4_pred = predict_machine(rx_q4_spec, "q4", calib)
    rx_q4_meas = calib["anchors"]["q4_opt_4_81"]
    q4_err_pct = 100.0 * (rx_q4_pred["tok_s"]["math_short"] - rx_q4_meas["p0_tok_s"]) / rx_q4_meas["p0_tok_s"]

    rx_q2_spec = MachineSpec("RX 570 8GB (4.58 GiB fit) + R7 3700X DDR4-2400", "discrete_gpu", "opencl", 4.58, 224.0, 5.19, 26.0, 25.2, 1.0, is_anchor=True)
    rx_q2_pred = predict_machine(rx_q2_spec, "q2_tmac", calib)
    rx_q2_meas = calib["anchors"]["q2_opt_4_58"]
    q2_err_pct = 100.0 * (rx_q2_pred["sweep_ms"] - (rx_q2_meas["draft_ms"] + rx_q2_meas["verify_ms"])) / (rx_q2_meas["draft_ms"] + rx_q2_meas["verify_ms"])

    print(f"=== Calibration Check vs Measured RX 570 (`phase2b_opt_results.json`) ===")
    print(f"  q4 (4.81 GiB): pred={rx_q4_pred['sweep_ms']:.1f} ms ({rx_q4_pred['tok_s']['math_short']:.2f} tok/s @ A=6.25) vs meas={rx_q4_meas['draft_ms']+rx_q4_meas['verify_ms']:.1f} ms ({rx_q4_meas['p0_tok_s']:.2f} tok/s) | err={q4_err_pct:+.1f}%")
    print(f"  q2 (4.58 GiB): pred={rx_q2_pred['sweep_ms']:.1f} ms vs meas={rx_q2_meas['draft_ms']+rx_q2_meas['verify_ms']:.1f} ms | err={q2_err_pct:+.1f}%\n")

    specs = [MachineSpec(args.name, args.kind, args.backend, args.vram_gib, args.gpu_bw, args.gpu_tflops, args.ram_gib, args.ram_bw)] if args.custom else CATALOG
    rows = [predict_machine(s, args.tier, calib, t4_scale=t4_scale) for s in specs]

    print(f"{'Machine':<48} | {'Regime':<26} | {'M=1 AR':>6} | {'Code':>6} | {'Math':>6} | {'A=9.4':>6}")
    print("-" * 116)
    for r in rows:
        if not r["fits"]:
            print(f"{r['name']:<48} | {'Cannot Fit':<26} | {'-':>6} | {'-':>6} | {'-':>6} | {'-':>6}")
        else:
            ts = r["tok_s"]
            print(f"{r['name']:<48} | {r['regime']:<26} | {ts['m1_ar']:6.1f} | {ts['code_prose']:6.1f} | {ts['math_short']:6.1f} | {ts['high_accept']:6.1f}")

    out_path = HERE / "hardware_predictions.json"
    out_path.write_text(json.dumps({
        "tier": args.tier,
        "t4_recalibration_scale": t4_scale,
        "calibration_check": {
            "rx570_q4_4_81_err_pct": round(q4_err_pct, 2),
            "rx570_q2_4_58_sweep_err_pct": round(q2_err_pct, 2),
        },
        "constants": {
            "lm_head_gib": round(LM_HEAD_GIB, 3),
            "dflash_gib": round(DFLASH_GIB, 3),
            "attn_gib": round(ATTN_GIB, 3),
            "ffn_gib": round(FFN_GIB, 3),
            "all_gpu_min_gib": round(ALL_GPU_MIN_GIB, 2),
        },
        "predictions": rows,
    }, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
