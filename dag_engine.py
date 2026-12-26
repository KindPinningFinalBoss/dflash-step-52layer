#!/usr/bin/env python3
"""End-to-End 52-Layer DFlash-STeP Engine (Tier 1/2 Q4xQ8 & Tier 3 Q2_H256 T-MAC).

Supports:
  --tier {q4, q2_tmac}
  --draft-mode {chain, tree}
  --vram-mode {full, fit}   (fit overflows excess Q4 layers cleanly to CPU Q4xQ8, ZERO WDDM spill)
  --k 15                     (<= 15 draft tokens, matching DFlash-2 block_size=16)
  --threads 7                (Zen 2 physical cores for persistent AVX2 pool)
  --max-new-tokens 128
  --reasoning {low, medium, high, xhigh}
"""
from __future__ import annotations

import argparse
import ctypes as C
import importlib.util
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKED = HERE / "packed"
LAYERS_DIR = PACKED / "layers"
GPU_DLL = HERE / "gpu_opencl_q4.dll"
CPU_DLL = HERE / "cpu_avx2_morsel.dll"

# Import read-only reference helpers from 03b_fast_stream.py and 04_dflash2_speculative.py
_S3 = importlib.util.spec_from_file_location("glimmer_03b_eng", ROOT / "03b_fast_stream.py")
sv = importlib.util.module_from_spec(_S3)
sys.modules["glimmer_03b_eng"] = sv
_S3.loader.exec_module(sv)

_S4 = importlib.util.spec_from_file_location("glimmer_04_eng", ROOT / "04_dflash2_speculative.py")
df4 = importlib.util.module_from_spec(_S4)
sys.modules["glimmer_04_eng"] = df4
_S4.loader.exec_module(df4)

GIB = 1024**3


def query_adapter_dedicated_gib() -> float:
    ps = (
        "$aded = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Measure-Object CookedValue -Maximum | Select-Object -ExpandProperty Maximum; "
        "Write-Output ([double]$aded)"
    )
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=8).strip()
        return float(out) / GIB if out else 0.0
    except Exception:
        return 0.0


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
    return lib


def load_cpu_dll():
    lib = C.CDLL(str(CPU_DLL))
    lib.pool_init.argtypes = [C.c_int, C.c_int]
    lib.pool_init.restype = C.c_int
    lib.pool_shutdown.argtypes = []
    lib.cpu_gemm_q4.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int]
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
    return lib


def ocl_q4_to_cpu_q4(w_bytes: bytes, s_bytes: bytes, N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact layout converter from OpenCL Q4-g128 to CPU AVX2 Q4xQ8 (zero precision loss)."""
    ng = K // 128
    w_u32 = np.frombuffer(w_bytes, dtype=np.uint32).reshape(N // 64, ng, 16, 64)
    s_f16 = np.frombuffer(s_bytes, dtype=np.float16).reshape(N // 64, ng, 64)
    u = np.empty((N // 64, ng, 16, 64, 8), dtype=np.uint8)
    for j in range(8):
        u[..., j] = ((w_u32 >> (j * 4)) & 15).astype(np.uint8)
    u = u.transpose(0, 3, 1, 2, 4).reshape(N, ng, 128)
    b0 = u[:, :, 0:32] | (u[:, :, 32:64] << 4)
    b1 = u[:, :, 64:96] | (u[:, :, 96:128] << 4)
    w_cpu = np.ascontiguousarray(np.concatenate([b0, b1], axis=-1))
    s_cpu = np.ascontiguousarray(s_f16.astype(np.float32).transpose(0, 2, 1).reshape(N, ng))
    return w_cpu, s_cpu


class LinearQ4:
    """INT4-g128 linear resident on either RX 570 OpenCL or CPU AVX2 Q4xQ8."""

    def __init__(self, gpu, cpu, w_bytes: bytes, s_bytes: bytes, N: int, K: int, on_gpu: bool, gpu_lock: threading.Lock, gpu_variant_m16: int = 4):
        self.gpu = gpu
        self.cpu = cpu
        self.N = N
        self.K = K
        self.on_gpu = on_gpu
        self.lock = gpu_lock
        self.v_m16 = gpu_variant_m16
        if on_gpu:
            self.wb = gpu.ocl_alloc_buf(len(w_bytes), 1)
            self.sb = gpu.ocl_alloc_buf(len(s_bytes), 1)
            assert self.wb and self.sb, f"VRAM alloc failed for [{N},{K}]: {gpu.ocl_last_error().decode()}"
            w_arr = np.frombuffer(w_bytes, dtype=np.uint8)
            s_arr = np.frombuffer(s_bytes, dtype=np.uint8)
            assert gpu.ocl_upload(self.wb, w_arr.ctypes.data, w_arr.nbytes, 0) == 0
            assert gpu.ocl_upload(self.sb, s_arr.ctypes.data, s_arr.nbytes, 0) == 0
            self.w_cpu = self.s_cpu = None
        else:
            self.w_cpu, self.s_cpu = ocl_q4_to_cpu_q4(w_bytes, s_bytes, N, K)
            self.wb = self.sb = None

    def free(self):
        if self.on_gpu:
            if self.wb:
                self.gpu.ocl_free_buf(self.wb); self.wb = None
            if self.sb:
                self.gpu.ocl_free_buf(self.sb); self.sb = None

    def __call__(self, x: np.ndarray, xb=None, yb=None) -> np.ndarray:
        """x: [M, K] float32 contiguous -> returns [M, N] float32."""
        if x.ndim == 1:
            x = x[None, :]
        M = x.shape[0]
        if not x.flags.c_contiguous or x.dtype != np.float32:
            x = np.ascontiguousarray(x, dtype=np.float32)
        if not self.on_gpu:
            out = np.empty((M, self.N), dtype=np.float32)
            self.cpu.cpu_gemm_q4(self.w_cpu.ctypes.data, self.s_cpu.ctypes.data, x.ctypes.data, out.ctypes.data, self.N, self.K, M)
            return out

        out = np.empty((M, self.N), dtype=np.float32)
        with self.lock:
            for i in range(0, M, 16):
                mc = min(16, M - i)
                xs = np.ascontiguousarray(x[i : i + mc])
                vid = 1 if (mc == 1 and self.N <= 16384) else (0 if mc == 1 else self.v_m16)
                own_x = xb is None
                own_y = yb is None
                lx = self.gpu.ocl_alloc_buf(16 * self.K * 4, 1) if own_x else xb
                ly = self.gpu.ocl_alloc_buf(16 * self.N * 4, 2) if own_y else yb
                self.gpu.ocl_upload(lx, xs.ctypes.data, xs.nbytes, 0)
                rc = self.gpu.ocl_gemm_q4(self.wb, self.sb, lx, ly, self.N, self.K, mc, vid)
                assert rc == 0, f"ocl_gemm_q4 failed [{self.N},{self.K}] M={mc}: {self.gpu.ocl_last_error().decode()}"
                self.gpu.ocl_download(ly, out[i : i + mc].ctypes.data, mc * self.N * 4, 0)
                if own_x:
                    self.gpu.ocl_free_buf(lx)
                if own_y:
                    self.gpu.ocl_free_buf(ly)
        return out


def pack_q4_ocl_bytes(W: torch.Tensor) -> tuple[bytes, bytes]:
    """Pack W [N, K] into OpenCL INT4-g128 wavefront-64 layout (matches pack_52layers.py)."""
    N, K = W.shape
    assert N % 64 == 0 and K % 128 == 0, f"Bad OCL Q4 shape {(N, K)}"
    ng = K // 128
    Wg = W.to(torch.float32).reshape(N, ng, 128)
    amax = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale_f16 = (amax / 7.0).to(torch.float16)
    scale_f32 = scale_f16.to(torch.float32)
    q = torch.clamp(torch.round(Wg / scale_f32), -8, 7).to(torch.int32)
    u = (q + 8).reshape(N // 64, 64, ng, 16, 8)
    pk = torch.zeros((N // 64, 64, ng, 16), dtype=torch.int32)
    for j in range(8):
        pk |= u[..., j] << (j * 4)
    w_pk = pk.permute(0, 2, 3, 1).contiguous().numpy().view(np.uint32)
    s_pk = scale_f16.reshape(N // 64, 64, ng).permute(0, 2, 1).contiguous().numpy().view(np.uint16)
    return w_pk.tobytes(), s_pk.tobytes()


class FastDFlashGroupedConv:
    """FP32 + INT4-g128 LinearQ4 replacement for slow BF16 CPU DFlashGroupedConv."""

    def __init__(self, weights: dict[str, torch.Tensor], prefix: str, cfg, gpu, cpu, try_place, gpu_lock: threading.Lock, xb_gpu, yb_gpu) -> None:
        self.base = weights[f"{prefix}.base_kernel"].float().contiguous()
        proj_w = weights[f"{prefix}.kernel_projection.weight"]
        wb, sb = pack_q4_ocl_bytes(proj_w)
        on_gpu = try_place(len(wb) + len(sb))
        self.proj = LinearQ4(gpu, cpu, wb, sb, proj_w.shape[0], proj_w.shape[1], on_gpu, gpu_lock, gpu_variant_m16=2)
        self.xb_gpu = xb_gpu
        self.yb_gpu = yb_gpu
        self.taps = cfg.conv_kernel_size
        self.groups = cfg.hidden_size // cfg.conv_group_size
        self.group_size = cfg.conv_group_size
        self.hidden_size = cfg.hidden_size
        self.base_views = [self.base[s].view(self.taps, self.groups, self.group_size) for s in (0, 1)]

    def free(self):
        self.proj.free()

    def _conv(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        t = x.shape[0]
        xg = x.view(t, self.groups, self.group_size)
        base = self.base_views[side]
        out = (base[0].unsqueeze(0) + delta[:, 0].unsqueeze(-1)) * xg
        if self.taps > 1:
            shifted = torch.zeros_like(xg)
            shifted[1:] = xg[:-1]
            out = out + (base[1].unsqueeze(0) + delta[:, 1].unsqueeze(-1)) * shifted
        return out.reshape(t, self.hidden_size)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = x.shape[0]
        x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32)
        coeff = torch.from_numpy(self.proj(x_np, self.xb_gpu, self.yb_gpu)).view(t, 2, self.taps, self.groups)
        return self._conv(x, coeff[:, 0], side=0), coeff[:, 1]

    def finish(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self._conv(x, state, side=1)


def split_glimmer_channels(decoded_raw: str) -> dict:
    """Split Glimmer assistant output into to=self, to=commentary, and to=user channels."""
    parts = {"self": "", "user": "", "commentary": "", "raw": decoded_raw}
    # Normalize optional leading whitespace before first recipient marker
    text = decoded_raw
    # Match segments of the form [start]assistant to=<recipient><|message|>...
    pat = re.compile(r"(?:<\|start\|>assistant)?\s*to=(self|user|commentary)<\|message\|>")
    matches = list(pat.finditer(text))
    if not matches:
        parts["user"] = text.strip()
        return parts
    end_tokens = ("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|eos|>")
    for i, m in enumerate(matches):
        role = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        seg = text[start:end]
        for et in end_tokens:
            if et in seg:
                seg = seg.split(et, 1)[0]
        if parts[role]:
            parts[role] += "\n" + seg.strip()
        else:
            parts[role] = seg.strip()
    return parts


class DFlashStepEngine:
    def __init__(
        self,
        tier: str = "q4",
        vram_mode: str = "fit",
        threads: int = 7,
        max_ctx: int = 2048,
    ) -> None:
        self.tier = tier
        self.vram_mode = vram_mode
        self.threads = threads
        self.max_ctx = max_ctx

        self.spec = sv.load_spec(sv.DEFAULT_MODEL_DIR)
        self.tok = sv.load_tokenizer(sv.DEFAULT_MODEL_DIR)
        self.df_cfg = df4.load_dflash_config(df4.DEFAULT_DFLASH_DIR)
        self.spine = sv.DEFAULT_LAYERS_DIR / sv.SPINE_NAME
        self.inv_freq = 1.0 / (500000.0 ** (torch.arange(0, self.spec.head_dim, 2, dtype=torch.float32) / float(self.spec.head_dim)))
        self.df_inv_freq = 1.0 / (
            self.df_cfg.rope_theta ** (torch.arange(0, self.df_cfg.head_dim, 2, dtype=torch.float32) / float(self.df_cfg.head_dim))
        )

        self.meta = torch.load(str(PACKED / "meta.pt"), map_location="cpu", weights_only=False)
        self.manifest = json.loads((PACKED / "pack_manifest.json").read_text(encoding="utf-8"))
        self.H = int(self.meta["H"])
        self.I_GPU = int(self.meta["I_GPU"])
        self.I_CPU = int(self.meta["I_CPU"])
        self.final_norm = self.meta["final_norm"].float()

        self.gpu = load_gpu_dll()
        assert self.gpu.ocl_init(1) == 0, self.gpu.ocl_last_error().decode()
        self.gpu_lock = threading.Lock()
        self._gpu_exec = ThreadPoolExecutor(max_workers=1)
        self.cpu = load_cpu_dll()
        self.cpu.pool_init(threads, 0)
        # Prevent PyTorch OpenMP pool from spinning on the same 8 Zen 2 cores as g_pool
        torch.set_num_threads(1)

        # Determine safe VRAM budget (ZERO WDDM spill!)
        ad_before = query_adapter_dedicated_gib()
        free_gib = max(0.0, 7.35 - ad_before)
        if vram_mode == "full":
            if free_gib < 6.12:
                raise RuntimeError(f"--vram-mode full needs >=6.12 GiB free VRAM, got {free_gib:.2f} GiB (adapter used {ad_before:.2f} GiB). Close GPU apps or pass --vram-mode fit.")
            budget_bytes = int(6.25 * GIB)
        else:
            budget_bytes = int(max(0.0, free_gib - 0.35) * GIB)
        self.vram_used = 0
        self.vram_budget = budget_bytes
        self.gpu_placed_count = 0
        self.cpu_overflow_count = 0
        print(f"[engine] GPU: {self.gpu.ocl_get_device_info().decode()}")
        print(f"[engine] tier={tier} vram_mode={vram_mode} threads={threads} torch_threads={torch.get_num_threads()} | adapter_used={ad_before:.2f} GiB | budget={budget_bytes/GIB:.2f} GiB", flush=True)

        # Shared GPU scratch buffers (reused across all calls!)
        self.xb_gpu = self.gpu.ocl_alloc_buf(16 * 33280 * 4, 1)
        self.yb_gpu = self.gpu.ocl_alloc_buf(16 * 202048 * 4, 2)
        self.vram_used += (16 * 33280 * 4) + (16 * 202048 * 4)

        def try_place(nbytes: int) -> bool:
            if self.vram_used + nbytes <= self.vram_budget:
                self.vram_used += nbytes
                self.gpu_placed_count += 1
                return True
            self.cpu_overflow_count += 1
            return False

        # Priority 1: Full 202,048-vocab INT4-g128 lm_head (0.646 GiB)
        lm_raw = (PACKED / "lm_head_q4.bin").read_bytes()
        lm_toc = self.manifest["lm_toc"]
        lw = lm_raw[lm_toc["lm_w"][0] : lm_toc["lm_w"][0] + lm_toc["lm_w"][1]]
        ls = lm_raw[lm_toc["lm_s"][0] : lm_toc["lm_s"][0] + lm_toc["lm_s"][1]]
        self.lm_head = LinearQ4(self.gpu, self.cpu, lw, ls, self.spec.vocab_size, self.H, try_place(len(lw) + len(ls)), self.gpu_lock, gpu_variant_m16=5)
        del lm_raw, lw, ls

        # Priority 2: Untrimmed 5L DFlash-2 (1.227 GiB) -- keeps draft ~45-65 ms instead of ~250 ms!
        t_df = time.perf_counter()
        df_misc = torch.load(str(PACKED / "dflash_misc.pt"), map_location="cpu", weights_only=False)
        self.df_w = df_misc["misc"]
        dtoc = df_misc["toc"]
        db = (PACKED / "dflash_q4.bin").read_bytes()

        def dpart(name):
            a, sz = dtoc[name]
            return db[a : a + sz]

        fcw, fcs = dpart("fc_w"), dpart("fc_s")
        self.df_fc = LinearQ4(self.gpu, self.cpu, fcw, fcs, self.H, 5 * self.H, try_place(len(fcw) + len(fcs)), self.gpu_lock, gpu_variant_m16=4)
        self.df_layers = []
        self.df_attn_conv = [
            FastDFlashGroupedConv(self.df_w, f"layers.{l}.attention_conv", self.df_cfg, self.gpu, self.cpu, try_place, self.gpu_lock, self.xb_gpu, self.yb_gpu)
            for l in range(5)
        ]
        self.df_mlp_conv = [
            FastDFlashGroupedConv(self.df_w, f"layers.{l}.mlp_conv", self.df_cfg, self.gpu, self.cpu, try_place, self.gpu_lock, self.xb_gpu, self.yb_gpu)
            for l in range(5)
        ]
        for l in range(5):
            qw, qs = dpart(f"L{l}_qkv_w"), dpart(f"L{l}_qkv_s")
            ow, os_ = dpart(f"L{l}_o_w"), dpart(f"L{l}_o_s")
            gw, gs = dpart(f"L{l}_gu_w"), dpart(f"L{l}_gu_s")
            dw, ds = dpart(f"L{l}_dn_w"), dpart(f"L{l}_dn_s")
            self.df_layers.append({
                "qkv": LinearQ4(self.gpu, self.cpu, qw, qs, 6144, self.H, try_place(len(qw) + len(qs)), self.gpu_lock, gpu_variant_m16=2),
                "o": LinearQ4(self.gpu, self.cpu, ow, os_, self.H, 4096, try_place(len(ow) + len(os_)), self.gpu_lock, gpu_variant_m16=4),
                "gu": LinearQ4(self.gpu, self.cpu, gw, gs, 2 * 19968, self.H, try_place(len(gw) + len(gs)), self.gpu_lock, gpu_variant_m16=5),
                "dn": LinearQ4(self.gpu, self.cpu, dw, ds, self.H, 19968, try_place(len(dw) + len(ds)), self.gpu_lock, gpu_variant_m16=2),
            })
        del db
        df_gpu_cnt = int(self.df_fc.on_gpu) + sum(int(dl[k].on_gpu) for dl in self.df_layers for k in ("qkv", "o", "gu", "dn"))
        conv_gpu_cnt = sum(int(c.proj.on_gpu) for c in self.df_attn_conv + self.df_mlp_conv)
        print(f"[engine] DFlash-2 loaded in {time.perf_counter()-t_df:.2f}s | dflash_gpu={df_gpu_cnt}/21 conv_gpu={conv_gpu_cnt}/10 | vram_used={self.vram_used/GIB:.2f} GiB", flush=True)

        # Priority 3: All 52 target Attention layers (qkvg + o, 2.127 GiB)
        # Priority 4: Target I_gpu FFN splits (igu + idn, 2.042 GiB)
        self.layers = []
        pending_igpu = []
        t0 = time.perf_counter()
        for L in range(self.spec.num_layers):
            lm = self.meta["layers"][L]
            gtoc = lm["gpu_toc"]
            gb = (LAYERS_DIR / f"L{L:02d}_gpu_q4.bin").read_bytes()

            def gpart(name):
                a, sz = gtoc[name]
                return gb[a : a + sz]

            qkvg_w, qkvg_s = gpart("qkvg_w"), gpart("qkvg_s")
            o_w, o_s = gpart("o_w"), gpart("o_s")
            igu_w, igu_s = gpart("igpu_gu_w"), gpart("igpu_gu_s")
            idn_w, idn_s = gpart("igpu_dn_w"), gpart("igpu_dn_s")

            qkvg = LinearQ4(self.gpu, self.cpu, qkvg_w, qkvg_s, 8704, self.H, try_place(len(qkvg_w) + len(qkvg_s)), self.gpu_lock, gpu_variant_m16=2)
            o_proj = LinearQ4(self.gpu, self.cpu, o_w, o_s, self.H, 4096, try_place(len(o_w) + len(o_s)), self.gpu_lock, gpu_variant_m16=4)
            pending_igpu.append((igu_w, igu_s, idn_w, idn_s))
            del gb, qkvg_w, qkvg_s, o_w, o_s

            # CPU stationary I_cpu tail (Q4xQ8 or Q2_Hadamard256 T-MAC)
            if tier == "q4":
                cb = (LAYERS_DIR / f"L{L:02d}_cpu_q4.bin").read_bytes()
                ctoc = lm["cpu_q4_toc"]
                c_dt_w, c_dt_s = np.uint8, np.float32
            else:
                cb = (LAYERS_DIR / f"L{L:02d}_cpu_q2.bin").read_bytes()
                ctoc = lm["cpu_q2_toc"]
                c_dt_w, c_dt_s = np.uint8, np.float32

            def cpart(name, dt):
                a, sz = ctoc[name]
                return np.frombuffer(cb[a : a + sz], dtype=dt).copy()

            cg_w, cg_s = cpart("g_w", c_dt_w), cpart("g_s", c_dt_s)
            cu_w, cu_s = cpart("u_w", c_dt_w), cpart("u_s", c_dt_s)
            cd_w, cd_s = cpart("d_w", c_dt_w), cpart("d_s", c_dt_s)
            del cb

            self.layers.append({
                "in_norm": lm["input_layernorm"].float(),
                "post_attn_norm": lm["post_attention_layernorm"].float(),
                "pre_ffn_norm": lm["pre_feedforward_layernorm"].float(),
                "post_ffn_norm": lm["post_feedforward_layernorm"].float(),
                "qkvg": qkvg, "o": o_proj, "igu": None, "idn": None,
                "cg_w": cg_w, "cg_s": cg_s, "cu_w": cu_w, "cu_s": cu_s, "cd_w": cd_w, "cd_s": cd_s,
            })

        # Place Target I_gpu FFN splits while VRAM budget remains (always paired so GPU/CPU overlap stays clean)
        for L in range(self.spec.num_layers):
            igu_w, igu_s, idn_w, idn_s = pending_igpu[L]
            pending_igpu[L] = None
            pair_bytes = len(igu_w) + len(igu_s) + len(idn_w) + len(idn_s)
            put_gpu = (self.vram_used + pair_bytes <= self.vram_budget)
            if put_gpu:
                self.vram_used += pair_bytes
                self.gpu_placed_count += 2
            else:
                self.cpu_overflow_count += 2
            self.layers[L]["igu"] = LinearQ4(self.gpu, self.cpu, igu_w, igu_s, 2 * self.I_GPU, self.H, put_gpu, self.gpu_lock, gpu_variant_m16=4)
            self.layers[L]["idn"] = LinearQ4(self.gpu, self.cpu, idn_w, idn_s, self.H, self.I_GPU, put_gpu, self.gpu_lock, gpu_variant_m16=4)
        del pending_igpu

        attn_gpu_cnt = sum(int(ld[k].on_gpu) for ld in self.layers for k in ("qkvg", "o"))
        igpu_gpu_cnt = sum(int(ld[k].on_gpu) for ld in self.layers for k in ("igu", "idn"))
        print(
            f"[engine] Loaded 52 target layers in {time.perf_counter()-t0:.2f}s | "
            f"lm_head={int(self.lm_head.on_gpu)}/1 dflash={df_gpu_cnt}/21 attn={attn_gpu_cnt}/104 igpu={igpu_gpu_cnt}/104 | "
            f"gpu={self.gpu_placed_count} ovf={self.cpu_overflow_count} | vram_used={self.vram_used/GIB:.2f} GiB",
            flush=True,
        )

        # Target & DFlash KV caches
        self.reset_state()

    def close(self):
        if getattr(self, "_gpu_exec", None) is not None:
            self._gpu_exec.shutdown(wait=True)
            self._gpu_exec = None
        self.lm_head.free()
        for L in self.layers:
            L["qkvg"].free(); L["o"].free(); L["igu"].free(); L["idn"].free()
        self.df_fc.free()
        for c in self.df_attn_conv + self.df_mlp_conv:
            c.free()
        for dl in self.df_layers:
            dl["qkv"].free(); dl["o"].free(); dl["gu"].free(); dl["dn"].free()
        if self.xb_gpu: self.gpu.ocl_free_buf(self.xb_gpu); self.xb_gpu = None
        if self.yb_gpu: self.gpu.ocl_free_buf(self.yb_gpu); self.yb_gpu = None
        self.gpu.ocl_shutdown()
        self.cpu.pool_shutdown()

    def _ensure_kv_cap(self, need: int):
        if need <= self._kv_cap:
            return
        new_cap = max(need, self._kv_cap * 2)
        for L in range(self.spec.num_layers):
            nk = torch.empty((new_cap, self.spec.num_kv_heads, self.spec.head_dim), dtype=torch.float32)
            nv = torch.empty((new_cap, self.spec.num_kv_heads, self.spec.head_dim), dtype=torch.float32)
            if self.processed > 0:
                nk[: self.processed] = self.cache_k[L][: self.processed]
                nv[: self.processed] = self.cache_v[L][: self.processed]
            self.cache_k[L] = nk
            self.cache_v[L] = nv
        self._kv_cap = new_cap

    def _ensure_df_kv_cap(self, need: int):
        if need <= self._df_kv_cap:
            return
        new_cap = max(need, self._df_kv_cap * 2)
        for l in range(5):
            nk = torch.empty((new_cap, self.df_cfg.num_kv_heads, self.df_cfg.head_dim), dtype=torch.float32)
            nv = torch.empty((new_cap, self.df_cfg.num_kv_heads, self.df_cfg.head_dim), dtype=torch.float32)
            if self.df_ctx_len > 0:
                nk[: self.df_ctx_len] = self.df_ctx_k[l][: self.df_ctx_len]
                nv[: self.df_ctx_len] = self.df_ctx_v[l][: self.df_ctx_len]
            self.df_ctx_k[l] = nk
            self.df_ctx_v[l] = nv
        self._df_kv_cap = new_cap

    def reset_state(self):
        cap = max(256, int(self.max_ctx))
        if not hasattr(self, "cache_k") or self.cache_k[0] is None or self._kv_cap != cap:
            self.cache_k = [torch.empty((cap, self.spec.num_kv_heads, self.spec.head_dim), dtype=torch.float32) for _ in range(self.spec.num_layers)]
            self.cache_v = [torch.empty((cap, self.spec.num_kv_heads, self.spec.head_dim), dtype=torch.float32) for _ in range(self.spec.num_layers)]
            self._kv_cap = cap
        if not hasattr(self, "df_ctx_k") or self.df_ctx_k[0] is None or self._df_kv_cap != cap:
            self.df_ctx_k = [torch.empty((cap, self.df_cfg.num_kv_heads, self.df_cfg.head_dim), dtype=torch.float32) for _ in range(5)]
            self.df_ctx_v = [torch.empty((cap, self.df_cfg.num_kv_heads, self.df_cfg.head_dim), dtype=torch.float32) for _ in range(5)]
            self._df_kv_cap = cap
        self.processed = 0
        self.df_ctx_len = 0

    def _run_cpu_ffn(self, layer_d: dict, u_np: np.ndarray, y_out: np.ndarray):
        M = u_np.shape[0]
        if self.tier == "q4":
            self.cpu.cpu_bench_ffn_q4(
                layer_d["cg_w"].ctypes.data, layer_d["cg_s"].ctypes.data,
                layer_d["cu_w"].ctypes.data, layer_d["cu_s"].ctypes.data,
                layer_d["cd_w"].ctypes.data, layer_d["cd_s"].ctypes.data,
                u_np.ctypes.data, y_out.ctypes.data, self.H, self.I_CPU, M, 0, 1,
            )
        else:
            self.cpu.cpu_bench_ffn_q2_tmac(
                layer_d["cg_w"].ctypes.data, layer_d["cg_s"].ctypes.data,
                layer_d["cu_w"].ctypes.data, layer_d["cu_s"].ctypes.data,
                layer_d["cd_w"].ctypes.data, layer_d["cd_s"].ctypes.data,
                u_np.ctypes.data, y_out.ctypes.data, self.H, self.I_CPU, M, 0, 1,
            )

    @torch.no_grad()
    def forward_target(
        self,
        token_ids: list[int],
        past_len: int,
        positions: torch.Tensor | None = None,
        tree_mask: torch.Tensor | None = None,
        capture_taps: bool = True,
        return_all_logits: bool = True,
        softcap_out: bool = True,
    ):
        spec = self.spec
        T = len(token_ids)
        if positions is None:
            positions = torch.arange(past_len, past_len + T, dtype=torch.long)

        dummy_stats = sv.Stats()
        x = sv.load_embedding_rows(self.spine, token_ids, spec, dummy_stats, norm=True).float()
        self._ensure_kv_cap(past_len + T)
        tap_set = {1, 13, 25, 37, 49}
        taps = {}
        Ktot = past_len + T

        for L in range(spec.num_layers):
            ld = self.layers[L]
            normed = sv.centered_rms_norm(x, ld["in_norm"], spec.rms_norm_eps)
            qkvg = torch.from_numpy(ld["qkvg"](normed.numpy(), self.xb_gpu, self.yb_gpu))
            q = qkvg[:, :4096].view(T, spec.num_heads, spec.head_dim)
            k = qkvg[:, 4096:4352].view(T, spec.num_kv_heads, spec.head_dim)
            v = qkvg[:, 4352:4608].view(T, spec.num_kv_heads, spec.head_dim)
            gate = qkvg[:, 4608:8704]

            q = sv.weightless_rms_norm(q, spec.rms_norm_eps) * spec.qk_scale_factor
            k = sv.weightless_rms_norm(k, spec.rms_norm_eps)
            if spec.layer_rope_theta[L] != 0.0:
                q, k = sv.apply_rope(q, k, positions, self.inv_freq)

            self.cache_k[L][past_len:Ktot] = k
            self.cache_v[L][past_len:Ktot] = v
            k_all = self.cache_k[L][:Ktot]
            v_all = self.cache_v[L][:Ktot]

            qb = q.transpose(0, 1).unsqueeze(0)
            kb = k_all.transpose(0, 1).unsqueeze(0)
            vb = v_all.transpose(0, 1).unsqueeze(0)
            window = spec.sliding_window if spec.layer_types[L] == "sliding_attention" else None

            if tree_mask is None:
                mask = sv.make_attention_mask(T, Ktot, past_len, window, torch.float32)
            else:
                allowed = torch.zeros((T, Ktot), dtype=torch.bool)
                if past_len > 0:
                    kp = torch.arange(past_len, dtype=torch.long)[None, :]
                    if window is None:
                        allowed[:, :past_len] = True
                    else:
                        allowed[:, :past_len] = kp > (positions[:, None] - window)
                if window is None:
                    allowed[:, past_len:] = tree_mask
                else:
                    allowed[:, past_len:] = tree_mask & (positions[None, :] > (positions[:, None] - window))
                mask = torch.zeros((1, 1, T, Ktot), dtype=torch.float32)
                mask.masked_fill_(~allowed[None, None, :, :], torch.finfo(torch.float32).min)

            out = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask, enable_gqa=True)
            out = out.transpose(1, 2).reshape(T, spec.num_heads * spec.head_dim)
            out = out * torch.sigmoid(gate)
            attn_out = torch.from_numpy(ld["o"](out.numpy(), self.xb_gpu, self.yb_gpu))
            h_mid = x + sv.centered_rms_norm(attn_out, ld["post_attn_norm"], spec.post_norm_eps)

            u = sv.centered_rms_norm(h_mid, ld["pre_ffn_norm"], spec.rms_norm_eps)
            u_np = np.ascontiguousarray(u.numpy(), dtype=np.float32)
            y_cpu_np = np.empty((T, self.H), dtype=np.float32)
            y_gpu_box = [None]

            def run_gpu_branch():
                gu = ld["igu"](u_np, self.xb_gpu, self.yb_gpu)
                g_t = torch.from_numpy(gu[:, : self.I_GPU])
                u_t = torch.from_numpy(gu[:, self.I_GPU :])
                z_np = np.ascontiguousarray((F.silu(g_t) * u_t).numpy(), dtype=np.float32)
                y_gpu_box[0] = ld["idn"](z_np, self.xb_gpu, self.yb_gpu)

            if ld["igu"].on_gpu and ld["idn"].on_gpu:
                fut = self._gpu_exec.submit(run_gpu_branch)
                self._run_cpu_ffn(ld, u_np, y_cpu_np)
                fut.result()
            else:
                run_gpu_branch()
                self._run_cpu_ffn(ld, u_np, y_cpu_np)

            y_tot = torch.from_numpy(y_gpu_box[0] + y_cpu_np)
            x = h_mid + sv.centered_rms_norm(y_tot, ld["post_ffn_norm"], spec.post_norm_eps)
            if capture_taps and L in tap_set:
                taps[L] = x.clone()

        h_out = sv.rms_norm(x, self.final_norm, spec.rms_norm_eps)
        if not return_all_logits:
            h_out = h_out[-1:]
        logits = torch.from_numpy(self.lm_head(h_out.numpy(), self.xb_gpu, self.yb_gpu))
        if softcap_out:
            logits = sv.softcap(logits, spec)
        tap_list = [taps[i] for i in [1, 13, 25, 37, 49]] if capture_taps else None
        return logits, tap_list

    # ---- DFlash-2 Helpers (Untrimmed 5L INT4) ----
    def _df_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        freqs = positions.to(torch.float32)[:, None] * self.df_inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[:, None, :]
        sin = emb.sin()[:, None, :]
        return (x * cos) + (sv.rotate_half(x) * sin)

    @torch.no_grad()
    def df_extend_context(self, taps_cat: torch.Tensor) -> None:
        cfg = self.df_cfg
        n = taps_cat.shape[0]
        self._ensure_df_kv_cap(self.df_ctx_len + n)
        c = torch.from_numpy(self.df_fc(taps_cat.float().numpy(), self.xb_gpu, self.yb_gpu))
        c = df4.qwen_rms_norm(c, self.df_w["hidden_norm.weight"].float(), cfg.rms_norm_eps)
        positions = torch.arange(self.df_ctx_len, self.df_ctx_len + n, dtype=torch.long)
        end = self.df_ctx_len + n
        for l in range(5):
            qkv = torch.from_numpy(self.df_layers[l]["qkv"](c.numpy(), self.xb_gpu, self.yb_gpu))
            k = qkv[:, 4096:5120].view(n, cfg.num_kv_heads, cfg.head_dim)
            k = df4.qwen_rms_norm(k, self.df_w[f"layers.{l}.self_attn.k_norm.weight"].float(), cfg.rms_norm_eps)
            k = self._df_rope(k, positions)
            v = qkv[:, 5120:6144].view(n, cfg.num_kv_heads, cfg.head_dim)
            self.df_ctx_k[l][self.df_ctx_len : end] = k
            self.df_ctx_v[l][self.df_ctx_len : end] = v
        self.df_ctx_len = end

    @torch.no_grad()
    def df_draft_hidden(self, noise_embeds: torch.Tensor) -> torch.Tensor:
        cfg = self.df_cfg
        x = noise_embeds.float()
        t = x.shape[0]
        noise_pos = torch.arange(self.df_ctx_len, self.df_ctx_len + t, dtype=torch.long)
        for l in range(5):
            dl = self.df_layers[l]
            res = x
            n = df4.qwen_rms_norm(x, self.df_w[f"layers.{l}.input_layernorm.weight"].float(), cfg.rms_norm_eps)
            n, ast = self.df_attn_conv[l].prepare(n)
            qkv = torch.from_numpy(dl["qkv"](n.numpy(), self.xb_gpu, self.yb_gpu))
            q = qkv[:, :4096].view(t, cfg.num_heads, cfg.head_dim)
            q = df4.qwen_rms_norm(q, self.df_w[f"layers.{l}.self_attn.q_norm.weight"].float(), cfg.rms_norm_eps)
            q = self._df_rope(q, noise_pos)
            kn = qkv[:, 4096:5120].view(t, cfg.num_kv_heads, cfg.head_dim)
            kn = df4.qwen_rms_norm(kn, self.df_w[f"layers.{l}.self_attn.k_norm.weight"].float(), cfg.rms_norm_eps)
            kn = self._df_rope(kn, noise_pos)
            vn = qkv[:, 5120:6144].view(t, cfg.num_kv_heads, cfg.head_dim)

            k_all = torch.cat((self.df_ctx_k[l][: self.df_ctx_len], kn), dim=0)
            v_all = torch.cat((self.df_ctx_v[l][: self.df_ctx_len], vn), dim=0)
            qb = q.transpose(0, 1).unsqueeze(0)
            kb = k_all.transpose(0, 1).unsqueeze(0)
            vb = v_all.transpose(0, 1).unsqueeze(0)
            mask = None
            if cfg.layer_types[l] == "sliding_attention":
                kp = torch.arange(k_all.shape[0], dtype=torch.long)
                allowed = kp[None, :] > (noise_pos[:, None] - cfg.sliding_window)
                mask = torch.zeros((1, 1, t, k_all.shape[0]), dtype=torch.float32)
                mask.masked_fill_(~allowed[None, None, :, :], torch.finfo(torch.float32).min)
            a = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask, enable_gqa=True)
            a = a.transpose(1, 2).reshape(t, cfg.num_heads * cfg.head_dim)
            a = torch.from_numpy(dl["o"](a.numpy(), self.xb_gpu, self.yb_gpu))
            a = self.df_attn_conv[l].finish(a, ast)
            x = res + a

            res = x
            m = df4.qwen_rms_norm(x, self.df_w[f"layers.{l}.post_attention_layernorm.weight"].float(), cfg.rms_norm_eps)
            m, mst = self.df_mlp_conv[l].prepare(m)
            gu = torch.from_numpy(dl["gu"](m.numpy(), self.xb_gpu, self.yb_gpu))
            z = F.silu(gu[:, :19968]) * gu[:, 19968:]
            z = torch.from_numpy(dl["dn"](z.numpy(), self.xb_gpu, self.yb_gpu))
            z = self.df_mlp_conv[l].finish(z, mst)
            x = res + z
        return df4.qwen_rms_norm(x, self.df_w["norm.weight"].float(), cfg.rms_norm_eps)

    @torch.no_grad()
    def select_chain(self, mask_hidden: torch.Tensor, unary_top: torch.Tensor, cand_ids: torch.Tensor, anchor: int) -> list[int]:
        g = F.linear(mask_hidden, self.df_w["candidate_selector.hidden_projection.weight"].float())
        pred_c = self.df_w["candidate_selector.predecessor_codebook"]
        succ_c = self.df_w["candidate_selector.successor_codebook"]
        sel = []
        pt = int(anchor)
        for i in range(mask_hidden.shape[0]):
            p = pred_c[pt].float()
            edge = succ_c[cand_ids[i]].float() @ (p * g[i])
            j = int(torch.argmax(unary_top[i].float() + edge))
            tok = int(cand_ids[i, j])
            sel.append(tok)
            pt = tok
        return sel

    @torch.no_grad()
    def select_tree(self, mask_hidden: torch.Tensor, unary_top: torch.Tensor, cand_ids: torch.Tensor, anchor: int, max_nodes: int = 16, max_branches: int = 3, tau: float = 2.0):
        """Build a T<=16 rooted speculative token tree from DFlash-2's bilinear lattice.

        Returns (token_ids, parent_idx, depths, tree_mask [T, T] bool).
        Guarantees the full greedy chain is always included up to depth (max_nodes - 1 - branches).
        """
        K = mask_hidden.shape[0]
        g = F.linear(mask_hidden, self.df_w["candidate_selector.hidden_projection.weight"].float())
        pred_c = self.df_w["candidate_selector.predecessor_codebook"]
        succ_c = self.df_w["candidate_selector.successor_codebook"]

        def top2_children(slot: int, pred_tok: int):
            p = pred_c[pred_tok].float()
            edge = succ_c[cand_ids[slot]].float() @ (p * g[slot])
            sc = unary_top[slot].float() + edge
            vals, idxs = torch.topk(sc, k=2)
            best_v = float(vals[0])
            return [
                (int(cand_ids[slot, int(idxs[0])]), 0.0),
                (int(cand_ids[slot, int(idxs[1])]), float(vals[1]) - best_v),
            ]

        toks = [int(anchor)]
        parents = [-1]
        depths = [0]
        # Build main greedy chain first (depth 1..K), recording narrow-margin runner-up branches
        alt_cands = []  # (rel_score, slot, parent_node, tok_id)
        cur_p = 0
        for s in range(K):
            ch = top2_children(s, toks[cur_p])
            if s < 6 and ch[1][1] > -tau:
                alt_cands.append((ch[1][1], s, cur_p, ch[1][0]))
            toks.append(ch[0][0])
            parents.append(cur_p)
            depths.append(s + 1)
            cur_p = len(toks) - 1

        # Swap up to max_branches tail nodes of main chain for high-probability early forks!
        max_branches = min(max_branches, max(0, (max_nodes - 1) // 2))
        alt_cands.sort(key=lambda x: -x[0])
        chosen_alts = alt_cands[: max_branches]
        if chosen_alts:
            keep_main = max_nodes - len(chosen_alts)
            toks = toks[:keep_main]
            parents = parents[:keep_main]
            depths = depths[:keep_main]
            for _, s, p_node, t_id in chosen_alts:
                if p_node < keep_main and len(toks) < max_nodes:
                    toks.append(t_id)
                    parents.append(p_node)
                    depths.append(s + 1)

        T = len(toks)
        tmask = torch.zeros((T, T), dtype=torch.bool)
        for i in range(T):
            cur = i
            while cur >= 0:
                tmask[i, cur] = True
                cur = parents[cur]
        return toks, parents, depths, tmask

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        draft_mode: str = "tree",
        k_draft: int = 15,
        reasoning: str = "low",
        date_override: str | None = None,
    ):
        self.reset_state()
        text = sv.render_chat(sv.DEFAULT_MODEL_DIR, prompt, reasoning)
        if date_override is not None:
            text = re.sub(r"Current date: \d{4}-\d{2}-\d{2}\.", f"Current date: {date_override}.", text)
        prompt_ids = sv.encode_text(self.tok, text)
        t_start = time.perf_counter()

        # Exact 52-layer prefill (softcap is strictly monotonic, so argmax is identical!)
        logits, taps = self.forward_target(prompt_ids, past_len=0, capture_taps=True, return_all_logits=False, softcap_out=False)
        anchor = int(torch.argmax(logits[0]))
        self.processed = len(prompt_ids)
        self.df_extend_context(torch.cat(taps, dim=-1))
        prefill_s = time.perf_counter() - t_start

        generated = [anchor]
        prev_raw = sv.decode_text(self.tok, generated, skip_special_tokens=False)
        yield {
            "event": "prefill",
            "prompt_tokens": len(prompt_ids),
            "prefill_s": prefill_s,
            "anchor_id": anchor,
            "token_ids": [anchor],
            "text": prev_raw,
        }

        sweeps = 0
        total_acc = 0
        total_draft_s = 0.0
        total_verify_s = 0.0
        dummy_stats = sv.Stats()

        while len(generated) < max_new_tokens and generated[-1] not in self.spec.eos_token_ids:
            ctx_len = self.processed
            k_cur = max(1, min(k_draft, self.df_cfg.block_size - 1))
            td = time.perf_counter()
            noise_ids = [int(generated[-1])] + [self.df_cfg.mask_token_id] * k_cur
            noise_emb = sv.load_embedding_rows(self.spine, noise_ids, self.spec, dummy_stats, norm=False)
            df_h = self.df_draft_hidden(noise_emb)
            mask_h = df_h[1:]
            unary = torch.from_numpy(self.lm_head(mask_h.numpy(), self.xb_gpu, self.yb_gpu))
            unary_top, cand_ids = torch.topk(unary, k=self.df_cfg.selector_top_k, dim=-1)

            if draft_mode == "tree":
                t_ids, parents, depths, tmask = self.select_tree(mask_h, unary_top, cand_ids, int(generated[-1]), max_nodes=k_cur + 1)
                pos = torch.tensor([ctx_len + d for d in depths], dtype=torch.long)
            else:
                drafts = self.select_chain(mask_h, unary_top, cand_ids, int(generated[-1]))
                t_ids = [int(generated[-1])] + drafts
                parents = [-1] + list(range(len(drafts)))
                pos = None
                tmask = None
            draft_s = time.perf_counter() - td
            total_draft_s += draft_s

            tv = time.perf_counter()
            t_logits, t_taps = self.forward_target(t_ids, past_len=ctx_len, positions=pos, tree_mask=tmask, capture_taps=True, return_all_logits=True, softcap_out=False)
            preds = torch.argmax(t_logits, dim=-1).tolist()
            verify_s = time.perf_counter() - tv
            total_verify_s += verify_s
            sweeps += 1

            # Walk winning exact-greedy path through chain or tree!
            children_of: dict[int, list[int]] = {}
            for ni in range(1, len(t_ids)):
                children_of.setdefault(parents[ni], []).append(ni)

            win_nodes = [0]
            outputs = []
            cur = 0
            while True:
                p_tok = preds[cur]
                matched = None
                for ch in children_of.get(cur, []):
                    if t_ids[ch] == p_tok:
                        matched = ch
                        break
                outputs.append(p_tok)
                if matched is None:
                    break
                win_nodes.append(matched)
                cur = matched

            accepted = len(win_nodes) - 1
            total_acc += accepted

            # Compact KV cache & taps along winning ancestor indices (O(1) in-place rewind!)
            idx_t = torch.tensor(win_nodes, dtype=torch.long)
            nw = len(win_nodes)
            nt = len(t_ids)
            end = ctx_len + nw
            for L in range(self.spec.num_layers):
                wk = self.cache_k[L][ctx_len : ctx_len + nt][idx_t].clone()
                wv = self.cache_v[L][ctx_len : ctx_len + nt][idx_t].clone()
                self.cache_k[L][ctx_len:end] = wk
                self.cache_v[L][ctx_len:end] = wv
            self.processed = end
            self.df_extend_context(torch.cat([tp[idx_t] for tp in t_taps], dim=-1))

            rem = max_new_tokens - len(generated)
            to_pub = outputs[:rem]
            generated.extend(to_pub)
            stop_at = next((j for j, tid in enumerate(to_pub) if tid in self.spec.eos_token_ids), None)
            if stop_at is not None:
                published_slice = to_pub[: stop_at + 1]
                generated = generated[: len(generated) - len(to_pub) + stop_at + 1]
            else:
                published_slice = to_pub

            new_raw = sv.decode_text(self.tok, generated, skip_special_tokens=False)
            delta_str = new_raw[len(prev_raw):] if new_raw.startswith(prev_raw) else sv.decode_text(self.tok, published_slice, skip_special_tokens=False)
            prev_raw = new_raw
            decode_s = total_draft_s + total_verify_s
            n_dec = max(0, len(generated) - 1)
            yield {
                "event": "sweep",
                "sweep": sweeps,
                "accepted": accepted,
                "published": len(published_slice),
                "draft_ms": draft_s * 1000.0,
                "verify_ms": verify_s * 1000.0,
                "total_tokens": len(generated),
                "decode_tok_s": (n_dec / decode_s) if decode_s > 0 else 0.0,
                "mean_accepted": (total_acc / sweeps) if sweeps else 0.0,
                "token_ids": published_slice,
                "text_delta": delta_str,
                "decoded_raw": new_raw,
            }

        decode_s = total_draft_s + total_verify_s
        n_dec = max(0, len(generated) - 1)
        result = {
            "prompt": prompt,
            "tier": self.tier,
            "draft_mode": draft_mode,
            "reasoning": reasoning,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(generated),
            "generated_ids": generated,
            "decoded_raw": prev_raw,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "draft_s": total_draft_s,
            "verify_s": total_verify_s,
            "sweeps": sweeps,
            "mean_accepted_per_sweep": (total_acc / sweeps) if sweeps else 0.0,
            "mean_published_per_sweep": (n_dec / sweeps) if sweeps else 0.0,
            "decode_tok_s": (n_dec / decode_s) if decode_s > 0 else 0.0,
        }
        yield {"event": "done", "result": result}

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        draft_mode: str = "chain",
        k_draft: int = 15,
        reasoning: str = "low",
        date_override: str | None = None,
    ) -> dict:
        final_res = None
        for ev in self.generate_stream(prompt, max_new_tokens=max_new_tokens, draft_mode=draft_mode, k_draft=k_draft, reasoning=reasoning, date_override=date_override):
            if ev["event"] == "done":
                final_res = ev["result"]
        assert final_res is not None
        return final_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["q4", "q2_tmac"], default="q4")
    ap.add_argument("--draft-mode", choices=["chain", "tree"], default="tree")
    ap.add_argument("--vram-mode", choices=["full", "fit"], default="fit")
    ap.add_argument("--threads", type=int, default=7)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--reasoning", default="low")
    ap.add_argument("--prompt", default="What is 2+2? Answer briefly.")
    args = ap.parse_args()

    eng = DFlashStepEngine(tier=args.tier, vram_mode=args.vram_mode, threads=args.threads)
    try:
        r = eng.generate(args.prompt, max_new_tokens=args.max_new_tokens, draft_mode=args.draft_mode, k_draft=args.k, reasoning=args.reasoning)
        print(json.dumps(r, indent=2))
    finally:
        eng.close()


if __name__ == "__main__":
    main()
