#!/usr/bin/env python3
"""Phase 1 Audit-Grade Shootout for 08_dflash_step_52layer.

Independently reproducible, deterministic (seed=42), read-only against all
workspace models/datasets. Measures:
  Suite A: Kernel parity vs Python FP32 dequantized reference.
  Suite B: Honest drift vs unmodified BF16 layer_14 across all 8 Q&A sequences
           (including actual runtime W_gate-screened Tier 4, never oracle).
  Suite C: Single-layer GPU (OpenCL INT4-g128), CPU (AVX2 Q4xQ8, Q2 T-MAC,
           Q2 screened capsules), PCIe H2D/D2H, and concurrent overlap timings.
  Suite D: 6.20 GiB WDDM VRAM residency & zero Shared-GPU spill audit.
"""
from __future__ import annotations

import ctypes as C
import datetime as dt
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

SEED = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAYER_PATH = Path(r"C:\glimmer-nvme-hot\layers\layer_14.safetensors")
TAPS_PATH = ROOT / "07_glimmer_300tps" / "qa_chunks" / "chunk_000.pt"
GPU_DLL = HERE / "gpu_opencl_q4.dll"
CPU_DLL = HERE / "cpu_avx2_morsel.dll"
OUT_JSON = HERE / "phase1_results.json"

H = 6656
D_FF = 19968
I_GPU = 4096
I_CPU = D_FF - I_GPU  # 15872 (divisible by 32, 64, 128, 256)
N_CALIB_SEQS = 8


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crms_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    r = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * r) * (1.0 + w)


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    diff = a - b
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    nd = np.linalg.norm(diff)
    cos = float(np.dot(a, b) / (na * nb + 1e-30))
    rel = float(nd / (nb + 1e-30))
    snr = float(20.0 * math.log10((nb + 1e-30) / (nd + 1e-30))) if nd > 0 else 999.0
    return {
        "cosine": cos,
        "rel_l2": rel,
        "max_abs_err": float(np.max(np.abs(diff))),
        "snr_db": snr,
    }


def row_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean per-token cosine / rel_l2 / SNR (matches transformer token evaluation)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 1:
        return metrics(a, b)
    coss, rels, snrs = [], [], []
    for i in range(a.shape[0]):
        m = metrics(a[i], b[i])
        coss.append(m["cosine"])
        rels.append(m["rel_l2"])
        snrs.append(m["snr_db"])
    return {
        "cosine_mean": float(np.mean(coss)),
        "cosine_min": float(np.min(coss)),
        "rel_l2_mean": float(np.mean(rels)),
        "snr_db_mean": float(np.mean(snrs)),
        "max_abs_err": float(np.max(np.abs(a - b))),
        "tokens": int(a.shape[0]),
    }


def fwht_mat(n: int = 256) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


H256 = fwht_mat(256)


def fwht256_np(x: np.ndarray) -> np.ndarray:
    s = x.shape
    return (x.astype(np.float32).reshape(-1, 256) @ H256).reshape(s)


# ---- Quantization & Packing Helpers ----
def pack_q4_ocl(W: np.ndarray):
    """Pack W [N, K] for gpu_opencl_q4.dll: [N/64, K/128, 16, 64] uint32 + fp16 scales."""
    N, K = W.shape
    assert N % 64 == 0 and K % 128 == 0
    ng = K // 128
    Wg = W.astype(np.float32).reshape(N, ng, 128)
    amax = np.max(np.abs(Wg), axis=-1, keepdims=True).clip(min=1e-12)
    scale_f16 = (amax / 7.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    q = np.clip(np.rint(Wg / scale_f32), -8, 7).astype(np.int32)
    deq = (q.astype(np.float32) * scale_f32).reshape(N, K)

    u = (q + 8).astype(np.uint32).reshape(N // 64, 64, ng, 16, 8)
    pk = np.zeros((N // 64, 64, ng, 16), dtype=np.uint32)
    for j in range(8):
        pk |= u[..., j] << (j * 4)
    w_packed = np.ascontiguousarray(pk.transpose(0, 2, 3, 1))  # [N/64, ng, 16, 64]
    s_packed = np.ascontiguousarray(scale_f16.reshape(N // 64, 64, ng).transpose(0, 2, 1)).view(np.uint16)
    return w_packed, s_packed, deq


def pack_q4_cpu(W: np.ndarray):
    """Pack W [N, K] for cpu_avx2_morsel.dll Q4xQ8: [N, K/128, 64] uint8 + fp32 scales."""
    N, K = W.shape
    assert K % 128 == 0
    ng = K // 128
    Wg = W.astype(np.float32).reshape(N, ng, 128)
    amax = np.max(np.abs(Wg), axis=-1, keepdims=True).clip(min=1e-12)
    scale = (amax / 7.0).astype(np.float32)
    q = np.clip(np.rint(Wg / scale), -8, 7).astype(np.int32)
    deq = (q.astype(np.float32) * scale).reshape(N, K)

    u = (q + 8).astype(np.uint8)
    b0 = u[:, :, 0:32] | (u[:, :, 32:64] << 4)
    b1 = u[:, :, 64:96] | (u[:, :, 96:128] << 4)
    w_packed = np.ascontiguousarray(np.concatenate([b0, b1], axis=-1))  # [N, ng, 64]
    s_packed = np.ascontiguousarray(scale.reshape(N, ng))
    return w_packed, s_packed, deq


def quant_q2_had256(W: np.ndarray):
    """FWHT-256 rotate along K, then 4-level symmetric Lloyd-Max-uniform Q2 g=64."""
    N, K = W.shape
    assert N % 32 == 0 and K % 256 == 0
    ng = K // 64
    Wr = fwht256_np(W).reshape(N, ng, 64)
    std = np.std(Wr, axis=-1, keepdims=True).clip(min=1e-12)
    half_step = (std * (0.9957 * 0.5)).astype(np.float32)
    codes = np.clip(np.rint((Wr / half_step + 3.0) * 0.5), 0, 3).astype(np.uint8)
    deq_rot = ((2.0 * codes.astype(np.float32) - 3.0) * half_step).reshape(N, K)

    c5 = codes.reshape(N // 32, 32, ng, 16, 4).transpose(0, 2, 3, 1, 4)  # [N/32, ng, 16, 32, 4]
    p0 = c5[..., 0] | (c5[..., 1] << 2)
    p1 = c5[..., 2] | (c5[..., 3] << 2)
    w_tmac = np.ascontiguousarray((p0 | (p1 << 4)).astype(np.uint8))  # [N/32, ng, 16, 32]
    s_tmac = np.ascontiguousarray(half_step.reshape(N // 32, 32, ng).transpose(0, 2, 1))
    return w_tmac, s_tmac, deq_rot, codes, half_step.reshape(N, ng)


def pack_capsules_q2(up_codes, up_hs, dn_codes, dn_hs):
    """Pack per-channel contiguous [up_q, up_s, dn_q, dn_s] capsules."""
    Icpu, ng, _ = up_codes.shape
    uc = up_codes.reshape(Icpu, ng, 16, 4)
    up_q = (uc[..., 0] | (uc[..., 1] << 2) | (uc[..., 2] << 4) | (uc[..., 3] << 6)).astype(np.uint8).reshape(Icpu, -1)
    dc = dn_codes.reshape(Icpu, ng, 16, 4)
    dn_q = (dc[..., 0] | (dc[..., 1] << 2) | (dc[..., 2] << 4) | (dc[..., 3] << 6)).astype(np.uint8).reshape(Icpu, -1)
    up_s = up_hs.astype(np.float32).view(np.uint8)
    dn_s = dn_hs.astype(np.float32).view(np.uint8)
    caps = np.ascontiguousarray(np.concatenate([up_q, up_s, dn_q, dn_s], axis=1))
    return caps


def query_wddm_gpu_mem_mib(pid: int) -> dict:
    ps = (
        f"$p = 'pid_{pid}_*'; "
        "$ded = (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Where-Object { $_.InstanceName -like $p } | Measure-Object CookedValue -Sum | Select-Object -ExpandProperty Sum; "
        "$shr = (Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Where-Object { $_.InstanceName -like $p } | Measure-Object CookedValue -Sum | Select-Object -ExpandProperty Sum; "
        "$aded = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Measure-Object CookedValue -Maximum | Select-Object -ExpandProperty Maximum; "
        "Write-Output \"$([double]$ded),$([double]$shr),$([double]$aded)\""
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True).strip()
    ded, shr, aded = [float(x) if x else 0.0 for x in out.split(",")]
    return {
        "dedicated_mib": ded / (1024**2),
        "shared_mib": shr / (1024**2),
        "adapter_dedicated_mib": aded / (1024**2),
    }


def load_gpu_dll():
    lib = C.CDLL(str(GPU_DLL))
    lib.ocl_init.argtypes = [C.c_int]
    lib.ocl_init.restype = C.c_int
    lib.ocl_shutdown.argtypes = []
    lib.ocl_last_error.restype = C.c_char_p
    lib.ocl_get_device_info.restype = C.c_char_p
    lib.ocl_alloc_buf.argtypes = [C.c_uint64, C.c_int]
    lib.ocl_alloc_buf.restype = C.c_void_p
    lib.ocl_free_buf.argtypes = [C.c_void_p]
    lib.ocl_upload.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_uint64]
    lib.ocl_upload.restype = C.c_int
    lib.ocl_download.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_uint64]
    lib.ocl_download.restype = C.c_int
    lib.ocl_gemm_q4.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]
    lib.ocl_gemm_q4.restype = C.c_int
    lib.ocl_bench_gemm_q4.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
        C.POINTER(C.c_double), C.POINTER(C.c_double),
    ]
    lib.ocl_bench_gemm_q4.restype = C.c_int
    lib.ocl_bench_pcie.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_double)]
    lib.ocl_bench_pcie.restype = C.c_int
    return lib


def load_cpu_dll():
    lib = C.CDLL(str(CPU_DLL))
    lib.pool_init.argtypes = [C.c_int, C.c_int]
    lib.pool_init.restype = C.c_int
    lib.pool_shutdown.argtypes = []
    lib.fwht256_batch.argtypes = [C.c_void_p, C.c_int, C.c_int]
    lib.cpu_gemm_q4.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int]
    lib.cpu_bench_gemm_q4.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
    lib.cpu_bench_gemm_q4.restype = C.c_double
    lib.cpu_gemm_q2_tmac.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int]
    lib.cpu_bench_gemm_q2_tmac.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
    lib.cpu_bench_gemm_q2_tmac.restype = C.c_double
    lib.cpu_bench_ffn_q4.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
    ]
    lib.cpu_bench_ffn_q4.restype = C.c_double
    lib.cpu_bench_ffn_q2_tmac.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
    ]
    lib.cpu_bench_ffn_q2_tmac.restype = C.c_double
    lib.cpu_profile_ffn_q4.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
        C.POINTER(C.c_double), C.POINTER(C.c_double), C.POINTER(C.c_double),
    ]
    lib.cpu_profile_ffn_q4.restype = C.c_double
    lib.cpu_profile_ffn_q2_tmac.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
        C.POINTER(C.c_double), C.POINTER(C.c_double), C.POINTER(C.c_double),
    ]
    lib.cpu_profile_ffn_q2_tmac.restype = C.c_double
    lib.cpu_bench_ffn_q2_screened.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
    ]
    lib.cpu_bench_ffn_q2_screened.restype = C.c_double
    return lib


def bench_ocl_shape(gpu, N, K, M, variants, warmup=5, iters=30):
    rng = np.random.default_rng(SEED)
    ng = K // 128
    w_bytes = (N // 64) * ng * 16 * 64 * 4
    s_bytes = (N // 64) * ng * 64 * 2
    x = rng.standard_normal((M, K), dtype=np.float32) * 0.5
    # Deterministic non-zero dummy packed weights for speed bench (no 6-second numpy pack for 202k lm_head)
    w_buf = gpu.ocl_alloc_buf(w_bytes, 1)
    s_buf = gpu.ocl_alloc_buf(s_bytes, 1)
    x_buf = gpu.ocl_alloc_buf(x.nbytes, 1)
    y_buf = gpu.ocl_alloc_buf(M * N * 4, 2)
    assert w_buf and s_buf and x_buf and y_buf, gpu.ocl_last_error().decode()

    # Touch buffers with small deterministic pattern (scales=1.0 fp16=0x3C00)
    s_pat = np.full(s_bytes // 2, np.float16(0.01), dtype=np.float16)
    gpu.ocl_upload(s_buf, s_pat.ctypes.data, s_bytes, 0)
    gpu.ocl_upload(x_buf, x.ctypes.data, x.nbytes, 0)
    total_bytes = w_bytes + s_bytes

    out = {"shape": [N, K], "M": M, "weight_bytes": total_bytes, "variants": {}}
    best_ms = 1e9
    best_v = None
    for vname, vid in variants:
        gms, wms = C.c_double(0.0), C.c_double(0.0)
        rc = gpu.ocl_bench_gemm_q4(w_buf, s_buf, x_buf, y_buf, N, K, M, vid, warmup, iters, C.byref(gms), C.byref(wms))
        assert rc == 0, f"{vname} failed: {gpu.ocl_last_error().decode()}"
        gbps = (total_bytes / 1e9) / (gms.value / 1e3)
        out["variants"][vname] = {"gpu_ms": gms.value, "wall_ms": wms.value, "eff_gbps": gbps}
        if gms.value < best_ms:
            best_ms = gms.value
            best_v = vname
    out["best_variant"] = best_v
    out["best_gpu_ms"] = best_ms
    out["best_wall_ms"] = out["variants"][best_v]["wall_ms"]
    out["best_eff_gbps"] = out["variants"][best_v]["eff_gbps"]

    gpu.ocl_free_buf(w_buf)
    gpu.ocl_free_buf(s_buf)
    gpu.ocl_free_buf(x_buf)
    gpu.ocl_free_buf(y_buf)
    return out


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("=== [08_dflash_step_52layer] Phase 1 Audit-Grade Shootout ===")
    gpu = load_gpu_dll()
    rc = gpu.ocl_init(1)
    assert rc == 0, f"ocl_init failed: {gpu.ocl_last_error().decode()}"
    gpu_info = gpu.ocl_get_device_info().decode()
    print(f"GPU: {gpu_info}")

    cpu = load_cpu_dll()
    nt_init = cpu.pool_init(8, 0)
    print(f"CPU pool initialized: {nt_init} threads (CCX-spread affinity)")

    # Record full provenance
    provenance = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": SEED,
        "os": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gpu_opencl": gpu_info,
        "layer_path": str(LAYER_PATH),
        "layer_bytes": LAYER_PATH.stat().st_size,
        "taps_path": str(TAPS_PATH),
        "taps_bytes": TAPS_PATH.stat().st_size,
        "sha256": {
            "gpu_opencl_q4.c": sha256_file(HERE / "gpu_opencl_q4.c"),
            "gpu_opencl_q4.dll": sha256_file(GPU_DLL),
            "cpu_avx2_morsel.c": sha256_file(HERE / "cpu_avx2_morsel.c"),
            "cpu_avx2_morsel.dll": sha256_file(CPU_DLL),
            "phase1_shootout.py": sha256_file(HERE / "phase1_shootout.py"),
        },
        "reproduce_cmds": [
            r"cmd /c .\build_gpu_opencl.cmd",
            r"cmd /c .\build_cpu_avx2.cmd",
            r"python -u .\phase1_shootout.py",
            r"python -u .\catalyst_ledger.py",
        ],
    }

    # Load real layer_14 weights and real layer-13 tap states
    print("\nLoading real layer_14.safetensors + chunk_000.pt (read-only)...")
    with safe_open(str(LAYER_PATH), framework="pt") as f:
        w_pre = f.get_tensor("pre_feedforward_layernorm.weight").float().numpy()
        w_post = f.get_tensor("post_feedforward_layernorm.weight").float().numpy()
        Wq = f.get_tensor("self_attn.q_proj.weight").float().numpy()
        Wg = f.get_tensor("mlp.gate_proj.weight").float().numpy()
        Wu = f.get_tensor("mlp.up_proj.weight").float().numpy()
        Wd = f.get_tensor("mlp.down_proj.weight").float().numpy()

    seqs = torch.load(str(TAPS_PATH), map_location="cpu", weights_only=False)["qa_sequences"][:N_CALIB_SEQS]
    # Use tap index 1 (layer 13 output, exact input manifold for layer 14)
    all_x, all_u, seq_ans = [], [], []
    for s in seqs:
        x = s["taps"][:, 1 * H : 2 * H].float().numpy()
        u = crms_np(x, w_pre)
        plen = int(s["prompt_len"])
        all_x.append(x)
        all_u.append(u)
        seq_ans.append((x[plen:], u[plen:]))
    U_all = np.concatenate(all_u, axis=0)
    X_ans_all = np.concatenate([a[0] for a in seq_ans], axis=0)
    U_ans_all = np.concatenate([a[1] for a in seq_ans], axis=0)

    # Exact post-norm saliency split across 19,968 FFN channels
    print(f"Computing post-norm saliency split over {U_all.shape[0]} real tokens (I_gpu={I_GPU}, I_cpu={I_CPU})...")
    wd_post_norm = np.linalg.norm((1.0 + w_post)[:, None] * Wd, axis=0)  # [19968]
    G_all = torch.from_numpy(U_all) @ torch.from_numpy(Wg).T
    U_all_p = torch.from_numpy(U_all) @ torch.from_numpy(Wu).T
    act_all = (F.silu(G_all) * U_all_p).abs().mean(0).numpy()
    sal = act_all * wd_post_norm
    order = np.argsort(-sal)
    idx_gpu = np.sort(order[:I_GPU])
    idx_cpu = np.sort(order[I_GPU:])

    # Test batch: first 16 consecutive answer tokens of seq 0 (and M=1 token 0)
    X16 = np.ascontiguousarray(X_ans_all[:16], dtype=np.float32)
    U16 = np.ascontiguousarray(U_ans_all[:16], dtype=np.float32)
    U1 = np.ascontiguousarray(U16[:1], dtype=np.float32)

    # Pack split weights
    print("Packing I_gpu (OpenCL INT4-g128) & I_cpu (AVX2 Q4xQ8, Q2_Hadamard256 T-MAC, Q2 Capsules)...")
    wq_ocl, sq_ocl, wq_deq = pack_q4_ocl(Wq)
    wg_gpu_ocl, sg_gpu_ocl, wg_gpu_deq = pack_q4_ocl(Wg[idx_gpu])
    wu_gpu_ocl, su_gpu_ocl, wu_gpu_deq = pack_q4_ocl(Wu[idx_gpu])
    wd_gpu_ocl, sd_gpu_ocl, wd_gpu_deq = pack_q4_ocl(Wd[:, idx_gpu])  # [6656, 4096]

    wg_cpu_q4, sg_cpu_q4, wg_cpu_q4_deq = pack_q4_cpu(Wg[idx_cpu])
    wu_cpu_q4, su_cpu_q4, wu_cpu_q4_deq = pack_q4_cpu(Wu[idx_cpu])
    wd_cpu_q4, sd_cpu_q4, wd_cpu_q4_deq = pack_q4_cpu(Wd[:, idx_cpu])

    wg_cpu_tmac, sg_cpu_tmac, wg_cpu_q2_rot, _, _ = quant_q2_had256(Wg[idx_cpu])
    wu_cpu_tmac, su_cpu_tmac, wu_cpu_q2_rot, wu_codes, wu_hs = quant_q2_had256(Wu[idx_cpu])
    # Down rotated along output dim H=6656 (rows are I_cpu channels during quant, then transpose back)
    _, _, wd_rot_T, wd_codes, wd_hs = quant_q2_had256(Wd[:, idx_cpu].T)  # [15872, 6656]
    wd_rot_full = np.ascontiguousarray(fwht256_np(Wd[:, idx_cpu].T).T)  # exact rotated [6656, 15872]
    # For T-MAC dense down_proj [6656, 15872], quantize along K=15872!
    wd_cpu_tmac, sd_cpu_tmac, wd_cpu_down_deq, _, _ = quant_q2_had256(wd_rot_full)
    # Contiguous per-channel Q2 capsules for screened sparse path (use rotated-along-H up & down_T)
    caps_q2 = pack_capsules_q2(wu_codes, wu_hs, wd_codes, wd_hs)
    wd_post_norm_cpu = np.ascontiguousarray(wd_post_norm[idx_cpu], dtype=np.float32)

    # =========================================================================
    # SUITE A: Kernel Implementation Parity vs Python FP32 Dequantized Ref
    # =========================================================================
    print("\n=== Suite A: Kernel Implementation Parity [MEASURED] ===")
    suite_a = {}

    # A1: GPU OpenCL Q4 on real q_proj [4096, 6656]
    def run_ocl_ref_check(name, w_pk, s_pk, deq, x_in, variants):
        M, K = x_in.shape
        N = deq.shape[0]
        wb = gpu.ocl_alloc_buf(w_pk.nbytes, 1)
        sb = gpu.ocl_alloc_buf(s_pk.nbytes, 1)
        xb = gpu.ocl_alloc_buf(x_in.nbytes, 1)
        yb = gpu.ocl_alloc_buf(M * N * 4, 2)
        gpu.ocl_upload(wb, w_pk.ctypes.data, w_pk.nbytes, 0)
        gpu.ocl_upload(sb, s_pk.ctypes.data, s_pk.nbytes, 0)
        gpu.ocl_upload(xb, x_in.ctypes.data, x_in.nbytes, 0)
        ref = x_in @ deq.T
        res = {}
        for vname, vid in variants:
            rc = gpu.ocl_gemm_q4(wb, sb, xb, yb, N, K, M, vid)
            assert rc == 0, f"{name}/{vname} failed: {gpu.ocl_last_error().decode()}"
            out = np.empty((M, N), dtype=np.float32)
            gpu.ocl_download(yb, out.ctypes.data, out.nbytes, 0)
            m = row_metrics(out, ref)
            res[vname] = m
            print(f"  OCL {name}/{vname} (M={M}): cos={m['cosine_mean']:.6f} rel_l2={m['rel_l2_mean']:.6f} max_err={m['max_abs_err']:.5f}")
            assert m["cosine_mean"] >= 0.9999, f"FAIL OCL {name}/{vname} cos={m['cosine_mean']}"
        gpu.ocl_free_buf(wb); gpu.ocl_free_buf(sb); gpu.ocl_free_buf(xb); gpu.ocl_free_buf(yb)
        return res

    suite_a["ocl_qproj_m1"] = run_ocl_ref_check("q_proj", wq_ocl, sq_ocl, wq_deq, U1, [("m1", 0), ("m1_ks", 1), ("mt4", 2)])
    suite_a["ocl_qproj_m16"] = run_ocl_ref_check("q_proj", wq_ocl, sq_ocl, wq_deq, U16, [("mt4", 2), ("mt4_ks", 3), ("mt8", 4), ("mt8_nr2", 5)])

    # A2: CPU AVX2 Q4xQ8 on real I_cpu gate_proj [15872, 6656]
    for M_cur, X_cur in [(1, U1), (16, U16)]:
        y_q4 = np.empty((M_cur, I_CPU), dtype=np.float32)
        cpu.cpu_gemm_q4(wg_cpu_q4.ctypes.data, sg_cpu_q4.ctypes.data, X_cur.ctypes.data, y_q4.ctypes.data, I_CPU, H, M_cur)
        ref = X_cur @ wg_cpu_q4_deq.T
        m = row_metrics(y_q4, ref)
        suite_a[f"cpu_q4_gate_m{M_cur}"] = m
        print(f"  CPU Q4xQ8 gate (M={M_cur}): cos={m['cosine_mean']:.6f} rel_l2={m['rel_l2_mean']:.6f} max_err={m['max_abs_err']:.5f}")
        assert m["cosine_mean"] >= 0.9995, f"FAIL CPU Q4xQ8 M={M_cur}"

    # A3: CPU AVX2 Q2_Hadamard256 T-MAC on real I_cpu gate_proj [15872, 6656]
    for M_cur, X_cur in [(1, U1), (16, U16)]:
        xh = np.ascontiguousarray(X_cur.copy(), dtype=np.float32)
        cpu.fwht256_batch(xh.ctypes.data, M_cur, H)
        xh_np = fwht256_np(X_cur)
        fwht_err = float(np.max(np.abs(xh - xh_np)))
        y_q2 = np.empty((M_cur, I_CPU), dtype=np.float32)
        cpu.cpu_gemm_q2_tmac(wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data, xh.ctypes.data, y_q2.ctypes.data, I_CPU, H, M_cur)
        ref = xh_np @ wg_cpu_q2_rot.T
        m = row_metrics(y_q2, ref)
        m["fwht_max_err"] = fwht_err
        suite_a[f"cpu_q2_tmac_gate_m{M_cur}"] = m
        print(f"  CPU Q2 T-MAC gate (M={M_cur}): cos={m['cosine_mean']:.6f} rel_l2={m['rel_l2_mean']:.6f} max_err={m['max_abs_err']:.5f} fwht_err={fwht_err:.2e}")
        assert m["cosine_mean"] >= 0.998, f"FAIL CPU Q2 T-MAC M={M_cur}"

    # =========================================================================
    # SUITE B: Exact Drift vs Unmodified BF16 layer_14 (ALL 8 seqs answer tokens)
    # =========================================================================
    print(f"\n=== Suite B: Honest Drift vs Unmodified BF16 layer_14 ({U_ans_all.shape[0]} answer tokens across {N_CALIB_SEQS} seqs) [MEASURED] ===")
    N_ANS = U_ans_all.shape[0]
    # Exact unmodified BF16 reference (computed in FP32 from BF16 weights matching modeling_muse_glimmer.py)
    G_bf = torch.from_numpy(U_ans_all) @ torch.from_numpy(Wg).T
    U_bf = torch.from_numpy(U_ans_all) @ torch.from_numpy(Wu).T
    Y_bf16 = ((F.silu(G_bf) * U_bf) @ torch.from_numpy(Wd).T).numpy()
    Yn_bf16 = crms_np(Y_bf16, w_post)
    Res_bf16 = X_ans_all + Yn_bf16

    # GPU I_gpu Q4 contribution (run via OpenCL DLL in chunks of 16!)
    def ocl_ffn_gpu_batch(U_all_in):
        n_tok = U_all_in.shape[0]
        pad = (16 - (n_tok % 16)) % 16
        Up = np.pad(U_all_in, ((0, pad), (0, 0))).astype(np.float32)
        nt = Up.shape[0]
        wgb = gpu.ocl_alloc_buf(wg_gpu_ocl.nbytes, 1); sgb = gpu.ocl_alloc_buf(sg_gpu_ocl.nbytes, 1)
        wub = gpu.ocl_alloc_buf(wu_gpu_ocl.nbytes, 1); sub = gpu.ocl_alloc_buf(su_gpu_ocl.nbytes, 1)
        wdb = gpu.ocl_alloc_buf(wd_gpu_ocl.nbytes, 1); sdb = gpu.ocl_alloc_buf(sd_gpu_ocl.nbytes, 1)
        xb = gpu.ocl_alloc_buf(16 * H * 4, 1)
        gb = gpu.ocl_alloc_buf(16 * I_GPU * 4, 0)
        ub = gpu.ocl_alloc_buf(16 * I_GPU * 4, 0)
        yb = gpu.ocl_alloc_buf(16 * H * 4, 2)
        gpu.ocl_upload(wgb, wg_gpu_ocl.ctypes.data, wg_gpu_ocl.nbytes, 0); gpu.ocl_upload(sgb, sg_gpu_ocl.ctypes.data, sg_gpu_ocl.nbytes, 0)
        gpu.ocl_upload(wub, wu_gpu_ocl.ctypes.data, wu_gpu_ocl.nbytes, 0); gpu.ocl_upload(sub, su_gpu_ocl.ctypes.data, su_gpu_ocl.nbytes, 0)
        gpu.ocl_upload(wdb, wd_gpu_ocl.ctypes.data, wd_gpu_ocl.nbytes, 0); gpu.ocl_upload(sdb, sd_gpu_ocl.ctypes.data, sd_gpu_ocl.nbytes, 0)
        out = np.empty((nt, H), dtype=np.float32)
        tmp_g = np.empty((16, I_GPU), dtype=np.float32)
        tmp_u = np.empty((16, I_GPU), dtype=np.float32)
        for i in range(0, nt, 16):
            xs = np.ascontiguousarray(Up[i:i+16])
            gpu.ocl_upload(xb, xs.ctypes.data, xs.nbytes, 0)
            gpu.ocl_gemm_q4(wgb, sgb, xb, gb, I_GPU, H, 16, 4)
            gpu.ocl_gemm_q4(wub, sub, xb, ub, I_GPU, H, 16, 4)
            gpu.ocl_download(gb, tmp_g.ctypes.data, tmp_g.nbytes, 0)
            gpu.ocl_download(ub, tmp_u.ctypes.data, tmp_u.nbytes, 0)
            z = np.ascontiguousarray(F.silu(torch.from_numpy(tmp_g)).numpy() * tmp_u, dtype=np.float32)
            gpu.ocl_upload(gb, z.ctypes.data, z.nbytes, 0)
            gpu.ocl_gemm_q4(wdb, sdb, gb, yb, H, I_GPU, 16, 4)
            gpu.ocl_download(yb, out[i:i+16].ctypes.data, 16 * H * 4, 0)
        for b in (wgb, sgb, wub, sub, wdb, sdb, xb, gb, ub, yb):
            gpu.ocl_free_buf(b)
        return out[:n_tok]

    Y_gpu_q4 = ocl_ffn_gpu_batch(U_ans_all)

    def eval_tier(name, Y_cpu):
        Y_tot = Y_gpu_q4 + Y_cpu
        Yn = crms_np(Y_tot, w_post)
        Res = X_ans_all + Yn
        m_pre = row_metrics(Y_tot, Y_bf16)
        m_post = row_metrics(Yn, Yn_bf16)
        m_res = row_metrics(Res, Res_bf16)
        print(f"  {name:34s} | post_ffn cos={m_post['cosine_mean']:.5f} (min {m_post['cosine_min']:.5f}, rel {m_post['rel_l2_mean']:.4f}) | resid cos={m_res['cosine_mean']:.5f} (SNR {m_res['snr_db_mean']:.1f} dB)")
        return {"pre_norm": m_pre, "post_ffn_norm": m_post, "full_residual": m_res}

    suite_b = {}
    # Tier 1/2: OpenCL Q4 GPU + AVX2 Q4xQ8 CPU (100% channels)
    Y_cpu_q4 = np.empty((N_ANS, H), dtype=np.float32)
    cpu.cpu_bench_ffn_q4(
        wg_cpu_q4.ctypes.data, sg_cpu_q4.ctypes.data,
        wu_cpu_q4.ctypes.data, su_cpu_q4.ctypes.data,
        wd_cpu_q4.ctypes.data, sd_cpu_q4.ctypes.data,
        U_ans_all.ctypes.data, Y_cpu_q4.ctypes.data, H, I_CPU, N_ANS, 0, 1,
    )
    suite_b["tier1_2_q4_dense"] = eval_tier("Tier 1/2 (Q4 GPU + Q4xQ8 CPU)", Y_cpu_q4)

    # Tier 3: OpenCL Q4 GPU + AVX2 Q2_Hadamard256 T-MAC CPU (100% channels)
    Y_cpu_q2 = np.empty((N_ANS, H), dtype=np.float32)
    cpu.cpu_bench_ffn_q2_tmac(
        wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data,
        wu_cpu_tmac.ctypes.data, su_cpu_tmac.ctypes.data,
        wd_cpu_tmac.ctypes.data, sd_cpu_tmac.ctypes.data,
        U_ans_all.ctypes.data, Y_cpu_q2.ctypes.data, H, I_CPU, N_ANS, 0, 1,
    )
    suite_b["tier3_q2_had256_tmac_dense"] = eval_tier("Tier 3 (Q4 GPU + Q2 H256 T-MAC)", Y_cpu_q2)

    # Tier 4a/4b: HONEST non-oracle runtime W_gate-screened capsules (blocks of 16 tokens, just like runtime decode!)
    # Check capsule kernel parity on first 16 tokens first!
    for frac, tag in [(0.30, "tier4a_q2_screened_30pct"), (0.50, "tier4b_q2_screened_50pct")]:
        k_act = int(round(I_CPU * frac))
        Y_cpu_scr = np.zeros((N_ANS, H), dtype=np.float32)
        for i in range(0, N_ANS, 16):
            xb = np.ascontiguousarray(U_ans_all[i:i+16])
            mb = xb.shape[0]
            xh = np.ascontiguousarray(xb.copy())
            cpu.fwht256_batch(xh.ctypes.data, mb, H)
            gq = np.empty((mb, I_CPU), dtype=np.float32)
            cpu.cpu_gemm_q2_tmac(wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data, xh.ctypes.data, gq.ctypes.data, I_CPU, H, mb)
            # Runtime screening metric (NO oracle up/down access!): max over tokens in block of |SiLU(g_q2)| * ||(1+w_post)*W_down[:,j]||_2
            silu_gq = F.silu(torch.from_numpy(gq)).numpy()
            score = np.max(np.abs(silu_gq), axis=0) * wd_post_norm_cpu
            act_idx = np.ascontiguousarray(np.argsort(-score)[:k_act], dtype=np.int32)
            yb = np.empty((mb, H), dtype=np.float32)
            cpu.cpu_bench_ffn_q2_screened(
                wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data,
                caps_q2.ctypes.data, act_idx.ctypes.data,
                xb.ctypes.data, yb.ctypes.data, H, I_CPU, mb, k_act, 0, 1,
            )
            Y_cpu_scr[i:i+mb] = yb
            # Verify Suite A capsule parity on first block (30% only)
            if frac == 0.30 and i == 0:
                xh_np = fwht256_np(xb)
                z_ref = (silu_gq[:, act_idx]) * (xh_np @ (wu_cpu_q2_rot[act_idx]).T)
                y_ref = fwht256_np(z_ref @ wd_rot_T[act_idx])
                cm = row_metrics(yb, y_ref)
                suite_a["cpu_q2_capsule_ffn_m16"] = cm
                print(f"  [Suite A check] CPU Q2 Screened Capsule FFN (M=16, 30%): cos={cm['cosine_mean']:.6f} rel_l2={cm['rel_l2_mean']:.6f}")
                assert cm["cosine_mean"] >= 0.990, f"FAIL capsule parity cos={cm['cosine_mean']}"
        suite_b[tag] = eval_tier(f"Tier 4 (Q4 GPU + Q2 Scr {int(frac*100)}%)", Y_cpu_scr)

    # Also compute exact dense Q2 Hadamard FP32 ref vs Q2 T-MAC to quantify T-MAC LUT overhead error
    Y_gpu_ref = (F.silu(torch.from_numpy(U_ans_all) @ torch.from_numpy(wg_gpu_deq).T) * (torch.from_numpy(U_ans_all) @ torch.from_numpy(wu_gpu_deq).T)).numpy() @ wd_gpu_deq.T
    xh_all = fwht256_np(U_ans_all)
    z_q2_fp = F.silu(torch.from_numpy(xh_all @ wg_cpu_q2_rot.T)).numpy() * (xh_all @ wu_cpu_q2_rot.T)
    Y_cpu_q2_fp = fwht256_np(z_q2_fp @ wd_rot_T)
    suite_b["tier3_q2_had256_fp32ref_dense"] = eval_tier("Ref: Q4 GPU + Q2 H256 FP32-ref", Y_cpu_q2_fp)

    # =========================================================================
    # SUITE C: Single-Layer Performance Shootout (M=1 and M=16)
    # =========================================================================
    print("\n=== Suite C: 1-Layer Performance Shootout [MEASURED] ===")
    suite_c = {"gpu_ocl": {}, "pcie": {}, "cpu_avx2": {}, "overlap": {}}

    v_m1 = [("m1", 0), ("m1_ks", 1), ("mt4", 2)]
    v_m16 = [("mt4", 2), ("mt4_ks", 3), ("mt8", 4), ("mt8_nr2", 5)]

    ocl_shapes = [
        ("attn_qkvg", 8704, 6656),
        ("attn_o", 6656, 4096),
        ("igpu_gu", 8192, 6656),
        ("igpu_down", 6656, 4096),
        ("dflash_qkvg", 6144, 6656),
        ("dflash_gu", 19968 * 2, 6656),
        ("dflash_down", 6656, 19968),
        ("lm_head_202k", 202048, 6656),
    ]
    for name, N, K in ocl_shapes:
        r1 = bench_ocl_shape(gpu, N, K, 1, v_m1, warmup=3, iters=15 if N < 100000 else 6)
        r16 = bench_ocl_shape(gpu, N, K, 16, v_m16, warmup=3, iters=15 if N < 100000 else 6)
        suite_c["gpu_ocl"][name] = {"M1": r1, "M16": r16}
        print(
            f"  GPU {name:12s} [{N:6d}x{K:4d}] ({r1['weight_bytes']/1e6:6.1f} MB) | "
            f"M1={r1['best_gpu_ms']:6.3f}ms ({r1['best_eff_gbps']:5.1f} GB/s {r1['best_variant']}) | "
            f"M16={r16['best_gpu_ms']:6.3f}ms ({r16['best_eff_gbps']:5.1f} GB/s {r16['best_variant']})"
        )

    # PCIe H2D/D2H for M=16 activation [16, 6656] FP32 (416 KiB) & FP16 (208 KiB)
    for tag, nbytes in [("m16_fp32_416kib", 16 * H * 4), ("m16_fp16_208kib", 16 * H * 2), ("m16_q8_104kib", 16 * H)]:
        hbuf = np.zeros(nbytes, dtype=np.uint8)
        dbuf = gpu.ocl_alloc_buf(nbytes, 0)
        h2d, d2h = C.c_double(0.0), C.c_double(0.0)
        gpu.ocl_bench_pcie(dbuf, hbuf.ctypes.data, nbytes, 100, C.byref(h2d), C.byref(d2h))
        gpu.ocl_free_buf(dbuf)
        suite_c["pcie"][tag] = {"bytes": nbytes, "h2d_ms": h2d.value, "d2h_ms": d2h.value, "rt_ms": h2d.value + d2h.value}
        print(f"  PCIe {tag}: H2D={h2d.value:.4f}ms D2H={d2h.value:.4f}ms RT={h2d.value+d2h.value:.4f}ms")

    # CPU AVX2 shootout: 4T (CCX-spread) vs 8T (physical cores)
    q4_ffn_bytes = wg_cpu_q4.nbytes + sg_cpu_q4.nbytes + wu_cpu_q4.nbytes + su_cpu_q4.nbytes + wd_cpu_q4.nbytes + sd_cpu_q4.nbytes
    q2_ffn_bytes = wg_cpu_tmac.nbytes + sg_cpu_tmac.nbytes + wu_cpu_tmac.nbytes + su_cpu_tmac.nbytes + wd_cpu_tmac.nbytes + sd_cpu_tmac.nbytes
    k30 = int(round(I_CPU * 0.30))
    k50 = int(round(I_CPU * 0.50))
    scr30_bytes = wg_cpu_tmac.nbytes + sg_cpu_tmac.nbytes + k30 * (caps_q2.shape[1])
    scr50_bytes = wg_cpu_tmac.nbytes + sg_cpu_tmac.nbytes + k50 * (caps_q2.shape[1])
    act30_idx = np.ascontiguousarray(np.arange(k30, dtype=np.int32))
    act50_idx = np.ascontiguousarray(np.arange(k50, dtype=np.int32))

    best_cpu_nt = 4
    best_cpu_tmac = 1e9
    for nt in [4, 6, 7, 8]:
        cpu.pool_shutdown()
        cpu.pool_init(nt, 0)
        res_t = {}
        for M_cur, X_cur in [(1, U1), (16, U16)]:
            y_tmp = np.empty((M_cur, H), dtype=np.float32)
            pq4, gq4, sq4 = C.c_double(0.0), C.c_double(0.0), C.c_double(0.0)
            t_q4 = cpu.cpu_profile_ffn_q4(
                wg_cpu_q4.ctypes.data, sg_cpu_q4.ctypes.data,
                wu_cpu_q4.ctypes.data, su_cpu_q4.ctypes.data,
                wd_cpu_q4.ctypes.data, sd_cpu_q4.ctypes.data,
                X_cur.ctypes.data, y_tmp.ctypes.data, H, I_CPU, M_cur, 1, 5,
                C.byref(pq4), C.byref(gq4), C.byref(sq4),
            )
            pq2, gq2, sq2 = C.c_double(0.0), C.c_double(0.0), C.c_double(0.0)
            t_q2 = cpu.cpu_profile_ffn_q2_tmac(
                wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data,
                wu_cpu_tmac.ctypes.data, su_cpu_tmac.ctypes.data,
                wd_cpu_tmac.ctypes.data, sd_cpu_tmac.ctypes.data,
                X_cur.ctypes.data, y_tmp.ctypes.data, H, I_CPU, M_cur, 1, 5,
                C.byref(pq2), C.byref(gq2), C.byref(sq2),
            )
            t_s30 = cpu.cpu_bench_ffn_q2_screened(
                wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data,
                caps_q2.ctypes.data, act30_idx.ctypes.data,
                X_cur.ctypes.data, y_tmp.ctypes.data, H, I_CPU, M_cur, k30, 1, 5,
            )
            t_s50 = cpu.cpu_bench_ffn_q2_screened(
                wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data,
                caps_q2.ctypes.data, act50_idx.ctypes.data,
                X_cur.ctypes.data, y_tmp.ctypes.data, H, I_CPU, M_cur, k50, 1, 5,
            )
            res_t[f"M{M_cur}"] = {
                "ffn_q4_ms": t_q4, "ffn_q4_gbps": (q4_ffn_bytes / 1e9) / (t_q4 / 1e3), "ffn_q4_bytes": q4_ffn_bytes,
                "ffn_q4_profile_ms": {"prep": pq4.value, "gemm": gq4.value, "silu": sq4.value},
                "ffn_q2_tmac_ms": t_q2, "ffn_q2_tmac_gbps": (q2_ffn_bytes / 1e9) / (t_q2 / 1e3), "ffn_q2_tmac_bytes": q2_ffn_bytes,
                "ffn_q2_profile_ms": {"prep": pq2.value, "gemm": gq2.value, "silu": sq2.value},
                "ffn_q2_scr30_ms": t_s30, "ffn_q2_scr30_gbps": (scr30_bytes / 1e9) / (t_s30 / 1e3), "ffn_q2_scr30_bytes": scr30_bytes,
                "ffn_q2_scr50_ms": t_s50, "ffn_q2_scr50_gbps": (scr50_bytes / 1e9) / (t_s50 / 1e3), "ffn_q2_scr50_bytes": scr50_bytes,
            }
            if M_cur == 16 and t_q2 < best_cpu_tmac:
                best_cpu_tmac = t_q2
                best_cpu_nt = nt
            print(
                f"  CPU {nt}T M={M_cur:2d} | Q4={t_q4:6.2f}ms ({res_t[f'M{M_cur}']['ffn_q4_gbps']:4.1f} GB/s; p={pq4.value:.1f}/g={gq4.value:.1f}/s={sq4.value:.1f}) | "
                f"Q2-TMAC={t_q2:6.2f}ms ({res_t[f'M{M_cur}']['ffn_q2_tmac_gbps']:4.1f} GB/s; p={pq2.value:.1f}/g={gq2.value:.1f}/s={sq2.value:.1f}) | "
                f"Scr30={t_s30:5.1f}ms | Scr50={t_s50:5.1f}ms"
            )
        suite_c["cpu_avx2"][f"{nt}T"] = res_t

    # Switch to fastest CPU thread count for overlap test
    cpu.pool_shutdown()
    cpu.pool_init(best_cpu_nt, 0)

    # Concurrent overlap test: GPU I_gpu FFN || CPU I_cpu Q2-TMAC FFN at M=16 (8T)
    wg_b = gpu.ocl_alloc_buf(wg_gpu_ocl.nbytes, 1); sg_b = gpu.ocl_alloc_buf(sg_gpu_ocl.nbytes, 1)
    wu_b = gpu.ocl_alloc_buf(wu_gpu_ocl.nbytes, 1); su_b = gpu.ocl_alloc_buf(su_gpu_ocl.nbytes, 1)
    wd_b = gpu.ocl_alloc_buf(wd_gpu_ocl.nbytes, 1); sd_b = gpu.ocl_alloc_buf(sd_gpu_ocl.nbytes, 1)
    x_b = gpu.ocl_alloc_buf(U16.nbytes, 1); g_b = gpu.ocl_alloc_buf(16 * I_GPU * 4, 0)
    u_b = gpu.ocl_alloc_buf(16 * I_GPU * 4, 0); y_b = gpu.ocl_alloc_buf(16 * H * 4, 2)
    gpu.ocl_upload(wg_b, wg_gpu_ocl.ctypes.data, wg_gpu_ocl.nbytes, 0); gpu.ocl_upload(sg_b, sg_gpu_ocl.ctypes.data, sg_gpu_ocl.nbytes, 0)
    gpu.ocl_upload(wu_b, wu_gpu_ocl.ctypes.data, wu_gpu_ocl.nbytes, 0); gpu.ocl_upload(su_b, su_gpu_ocl.ctypes.data, su_gpu_ocl.nbytes, 0)
    gpu.ocl_upload(wd_b, wd_gpu_ocl.ctypes.data, wd_gpu_ocl.nbytes, 0); gpu.ocl_upload(sd_b, sd_gpu_ocl.ctypes.data, sd_gpu_ocl.nbytes, 0)
    gpu.ocl_upload(x_b, U16.ctypes.data, U16.nbytes, 0)
    y_cpu_ov = np.empty((16, H), dtype=np.float32)

    v_map = {"mt4": 2, "mt4_ks": 3, "mt8": 4, "mt8_nr2": 5}
    best_gpu_ffn_vid = v_map.get(suite_c["gpu_ocl"]["igpu_gu"]["M16"]["best_variant"], 4)

    def run_gpu_ffn():
        gpu.ocl_gemm_q4(wg_b, sg_b, x_b, g_b, I_GPU, H, 16, best_gpu_ffn_vid)
        gpu.ocl_gemm_q4(wu_b, su_b, x_b, u_b, I_GPU, H, 16, best_gpu_ffn_vid)
        gpu.ocl_gemm_q4(wd_b, sd_b, g_b, y_b, H, I_GPU, 16, best_gpu_ffn_vid)

    def run_cpu_ffn():
        cpu.cpu_bench_ffn_q2_tmac(
            wg_cpu_tmac.ctypes.data, sg_cpu_tmac.ctypes.data,
            wu_cpu_tmac.ctypes.data, su_cpu_tmac.ctypes.data,
            wd_cpu_tmac.ctypes.data, sd_cpu_tmac.ctypes.data,
            U16.ctypes.data, y_cpu_ov.ctypes.data, H, I_CPU, 16, 0, 1,
        )

    run_gpu_ffn(); run_cpu_ffn()  # warmup
    t0 = time.perf_counter(); run_gpu_ffn(); tg_solo = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter(); run_cpu_ffn(); tc_solo = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    th = threading.Thread(target=run_gpu_ffn)
    th.start(); run_cpu_ffn(); th.join()
    t_par = (time.perf_counter() - t0) * 1e3
    suite_c["overlap"] = {"gpu_solo_ms": tg_solo, "cpu_solo_ms": tc_solo, "parallel_ms": t_par, "overlap_efficiency": (tg_solo + tc_solo) / max(t_par, 1e-6)}
    print(f"  Overlap M=16 ({best_cpu_nt}T): GPU_solo={tg_solo:.2f}ms + CPU_solo={tc_solo:.2f}ms = {tg_solo+tc_solo:.2f}ms | Parallel={t_par:.2f}ms ({suite_c['overlap']['overlap_efficiency']:.2f}x)")

    # =========================================================================
    # SUITE D: Honest WDDM VRAM Residency & Zero Shared-GPU Spill Audit
    # =========================================================================
    print("\n=== Suite D: WDDM VRAM Zero-Spill Audit (Adapter-Aware) [MEASURED] ===")
    pid = os.getpid()
    mem_before = query_wddm_gpu_mem_mib(pid)
    adapter_before_gib = mem_before["adapter_dedicated_mib"] / 1024.0
    free_headroom_gib = max(0.0, 7.50 - adapter_before_gib)
    # Test the largest safe allocation fitting in currently free VRAM (up to 6.20 GiB)
    test_gib = round(max(1.0, min(6.20, free_headroom_gib - 0.10)), 2)
    full_gib = int(test_gib)
    rem_bytes = int(round((test_gib - full_gib) * (1 << 30)))
    sizes = [1 << 30] * full_gib + ([rem_bytes] if rem_bytes >= (16 << 20) else [])

    stress_bufs = []
    chunk_pat = np.full(16 << 20, 0x5A, dtype=np.uint8)
    total_alloc = 0
    for sz in sizes:
        b = gpu.ocl_alloc_buf(sz, 1)
        assert b, f"ocl_alloc_buf({sz}) failed: {gpu.ocl_last_error().decode()}"
        gpu.ocl_upload(b, chunk_pat.ctypes.data, chunk_pat.nbytes, 0)
        stress_bufs.append(b)
        total_alloc += sz
    run_gpu_ffn()
    mem_during = query_wddm_gpu_mem_mib(pid)
    for b in stress_bufs:
        gpu.ocl_free_buf(b)
    for b in (wg_b, sg_b, wu_b, su_b, wd_b, sd_b, x_b, g_b, u_b, y_b):
        gpu.ocl_free_buf(b)
    spill_mib = mem_during["shared_mib"] - mem_before["shared_mib"]
    suite_d = {
        "adapter_dedicated_before_gib": adapter_before_gib,
        "other_apps_holding_vram_gib": max(0.0, adapter_before_gib - mem_before["dedicated_mib"] / 1024.0),
        "requested_gib": total_alloc / (1024**3),
        "full_620_requires_closing_other_gpu_apps": bool(adapter_before_gib > 1.30),
        "before": mem_before,
        "during": mem_during,
        "shared_spill_delta_mib": spill_mib,
        "pass_zero_spill": bool(spill_mib < 50.0),
    }
    print(
        f"  Adapter Ded BEFORE={adapter_before_gib:.2f} GiB (other apps≈{suite_d['other_apps_holding_vram_gib']:.2f} GiB) | "
        f"Allocated={suite_d['requested_gib']:.2f} GiB | "
        f"Proc Ded={mem_during['dedicated_mib']/1024:.2f} GiB, Proc Shared delta={spill_mib:+.1f} MiB | "
        f"PASS={suite_d['pass_zero_spill']}"
    )

    gpu.ocl_shutdown()
    cpu.pool_shutdown()

    results = {
        "provenance": provenance,
        "suite_a_kernel_parity": suite_a,
        "suite_b_bf16_drift": suite_b,
        "suite_c_perf_shootout": suite_c,
        "suite_d_vram_residency": suite_d,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete audit artifact: {OUT_JSON}")


if __name__ == "__main__":
    main()
