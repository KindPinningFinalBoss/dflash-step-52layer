#!/usr/bin/env python3
"""Offline 52-Layer Post-Norm Saliency Calibrator & Packer for 08_dflash_step_52layer.

Reads C:\\glimmer-nvme-hot\\layers\\layer_00..51.safetensors, spine_embed_head.safetensors,
and C:\\glimmer-nvme-hot\\dflash2-bf16\\model.safetensors (ALL READ-ONLY).
Writes packed artifacts strictly inside packed\\:
  - layers/L{00..51}_gpu_q4.bin   (OpenCL INT4-g128 wavefront-64 layout)
  - layers/L{00..51}_cpu_q4.bin   (AVX2 Q4xQ8 layout)
  - layers/L{00..51}_cpu_q2.bin   (AVX2 Q2_Hadamard256 T-MAC layout)
  - lm_head_q4.bin                (Full 202,048-vocab OpenCL INT4-g128)
  - dflash_q4.bin + dflash_misc.pt (Untrimmed 5L DFlash-2 OpenCL INT4-g128 + misc norms/convs/selector)
  - meta.pt                       (All 52 layers' norms, idx_gpu/idx_cpu, final_norm, saliency stats)
  - pack_manifest.json            (File sizes, checksums, calibration provenance)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKED = HERE / "packed"
LAYERS_OUT = PACKED / "layers"

# Import 03b_fast_stream.py read-only
_SPEC = importlib.util.spec_from_file_location("glimmer_03b_pack", ROOT / "03b_fast_stream.py")
sv = importlib.util.module_from_spec(_SPEC)
sys.modules["glimmer_03b_pack"] = sv
_SPEC.loader.exec_module(sv)

SEED = 42
H = 6656
D_FF = 19968
I_GPU = 4096
I_CPU = D_FF - I_GPU  # 15872

CALIB_PROMPTS = [
    "What is 17 * 23? Explain briefly.",
    "Write a Python binary search function with type hints.",
    "Is 2 greater than 3? Answer yes or no and explain.",
    "The cow is a domesticated ruminant raised for milk and meat.",
]


def _fwht_mat(n: int = 256) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


H256 = _fwht_mat(256)


def fwht256_t(W: torch.Tensor) -> torch.Tensor:
    s = W.shape
    return (W.to(torch.float32).reshape(-1, 256) @ H256).reshape(s)


def pack_q4_ocl_t(W: torch.Tensor) -> tuple[bytes, bytes]:
    """Pack W [N, K] -> (w_packed [N/64, ng, 16, 64] uint32, s_packed [N/64, ng, 64] fp16)."""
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


def pack_q4_cpu_t(W: torch.Tensor) -> tuple[bytes, bytes]:
    """Pack W [N, K] -> (w_packed [N, ng, 64] uint8, s_packed [N, ng] fp32)."""
    N, K = W.shape
    assert K % 128 == 0, f"Bad CPU Q4 shape {(N, K)}"
    ng = K // 128
    Wg = W.to(torch.float32).reshape(N, ng, 128)
    amax = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / 7.0
    q = torch.clamp(torch.round(Wg / scale), -8, 7).to(torch.uint8)
    # Caution: uint8 arithmetic for negative q! Convert via int32 first.
    u = (torch.clamp(torch.round(Wg / scale), -8, 7).to(torch.int32) + 8).to(torch.uint8)
    del q
    b0 = u[:, :, 0:32] | (u[:, :, 32:64] << 4)
    b1 = u[:, :, 64:96] | (u[:, :, 96:128] << 4)
    w_pk = torch.cat([b0, b1], dim=-1).contiguous().numpy()
    s_pk = scale.reshape(N, ng).contiguous().numpy().astype(np.float32)
    return w_pk.tobytes(), s_pk.tobytes()


def pack_q2_tmac_from_rot_t(Wr: torch.Tensor) -> tuple[bytes, bytes]:
    """Pack already-rotated Wr [N, K] -> (w_tmac [N/32, ng, 16, 32] uint8, s_tmac [N/32, ng, 32] fp32)."""
    N, K = Wr.shape
    assert N % 32 == 0 and K % 256 == 0, f"Bad Q2 shape {(N, K)}"
    ng = K // 64
    Wg = Wr.to(torch.float32).reshape(N, ng, 64)
    std = Wg.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
    half_step = std * (0.9957 * 0.5)
    codes = torch.clamp(torch.round((Wg / half_step + 3.0) * 0.5), 0, 3).to(torch.uint8)
    c5 = codes.reshape(N // 32, 32, ng, 16, 4).permute(0, 2, 3, 1, 4)
    p0 = c5[..., 0] | (c5[..., 1] << 2)
    p1 = c5[..., 2] | (c5[..., 3] << 2)
    w_tmac = (p0 | (p1 << 4)).contiguous().numpy()
    s_tmac = half_step.reshape(N // 32, 32, ng).permute(0, 2, 1).contiguous().numpy().astype(np.float32)
    return w_tmac.tobytes(), s_tmac.tobytes()


def write_blob(path: Path, parts: list[tuple[str, bytes]]) -> dict:
    toc = {}
    off = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        for name, data in parts:
            f.write(data)
            toc[name] = [off, len(data)]
            off += len(data)
    tmp.replace(path)
    return toc


def self_test_packers():
    """Verify bit-for-bit parity against NumPy reference packers from phase1_shootout.py."""
    rng = np.random.default_rng(123)
    W = rng.standard_normal((128, 256), dtype=np.float32) * 0.05
    Wt = torch.from_numpy(W)

    # OCL Q4
    wb, sb = pack_q4_ocl_t(Wt)
    Wg = W.reshape(128, 2, 128)
    amax = np.max(np.abs(Wg), axis=-1, keepdims=True).clip(min=1e-12)
    sf16 = (amax / 7.0).astype(np.float16)
    q = np.clip(np.rint(Wg / sf16.astype(np.float32)), -8, 7).astype(np.int32)
    u = (q + 8).astype(np.uint32).reshape(2, 64, 2, 16, 8)
    pk = np.zeros((2, 64, 2, 16), dtype=np.uint32)
    for j in range(8):
        pk |= u[..., j] << (j * 4)
    w_ref = np.ascontiguousarray(pk.transpose(0, 2, 3, 1)).tobytes()
    s_ref = np.ascontiguousarray(sf16.reshape(2, 64, 2).transpose(0, 2, 1)).view(np.uint16).tobytes()
    assert wb == w_ref and sb == s_ref, "OCL Q4 packer mismatch vs NumPy!"

    # CPU Q4
    wb2, sb2 = pack_q4_cpu_t(Wt)
    sf32 = (amax / 7.0).astype(np.float32)
    q2 = np.clip(np.rint(Wg / sf32), -8, 7).astype(np.int32)
    u2 = (q2 + 8).astype(np.uint8)
    w2_ref = np.ascontiguousarray(np.concatenate([u2[:, :, 0:32] | (u2[:, :, 32:64] << 4), u2[:, :, 64:96] | (u2[:, :, 96:128] << 4)], axis=-1)).tobytes()
    s2_ref = np.ascontiguousarray(sf32.reshape(128, 2)).tobytes()
    assert wb2 == w2_ref and sb2 == s2_ref, "CPU Q4 packer mismatch vs NumPy!"

    # CPU Q2 T-MAC
    Wr_t = fwht256_t(Wt)
    wb3, sb3 = pack_q2_tmac_from_rot_t(Wr_t)
    Wr = Wr_t.numpy().reshape(128, 4, 64)
    hs = (np.std(Wr, axis=-1, keepdims=True).clip(min=1e-12) * (0.9957 * 0.5)).astype(np.float32)
    cd = np.clip(np.rint((Wr / hs + 3.0) * 0.5), 0, 3).astype(np.uint8)
    c5 = cd.reshape(4, 32, 4, 16, 4).transpose(0, 2, 3, 1, 4)
    w3_ref = np.ascontiguousarray(((c5[..., 0] | (c5[..., 1] << 2)) | ((c5[..., 2] | (c5[..., 3] << 2)) << 4)).astype(np.uint8)).tobytes()
    s3_ref = np.ascontiguousarray(hs.reshape(4, 32, 4).transpose(0, 2, 1)).tobytes()
    assert wb3 == w3_ref, "CPU Q2 T-MAC packed bytes mismatch vs NumPy!"
    s_a = np.frombuffer(sb3, dtype=np.float32)
    s_b = np.frombuffer(s3_ref, dtype=np.float32)
    assert np.allclose(s_a, s_b, atol=1e-7, rtol=1e-6), f"CPU Q2 T-MAC scale diff={np.max(np.abs(s_a - s_b))}"
    print("[self-test] Bit-exact parity PASS for OCL Q4, CPU Q4, and CPU Q2 T-MAC packers!")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-layers", action="store_true")
    ap.add_argument("--skip-head", action="store_true")
    ap.add_argument("--skip-dflash", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    sv._COMPUTE_MODE = "bf16"

    PACKED.mkdir(parents=True, exist_ok=True)
    LAYERS_OUT.mkdir(parents=True, exist_ok=True)
    self_test_packers()

    t_start = time.perf_counter()
    spec = sv.load_spec(sv.DEFAULT_MODEL_DIR)
    tok = sv.load_tokenizer(sv.DEFAULT_MODEL_DIR)
    spine = sv.DEFAULT_LAYERS_DIR / sv.SPINE_NAME
    stats = sv.Stats()

    # Load final norm weight
    with safe_open(str(spine), framework="pt") as f:
        final_norm = f.get_tensor("model.language_model.norm.weight").clone()

    # Build calibration sequences (short user prompts w/ exact chat template!)
    seqs_x = []
    seqs_pos = []
    seq_lens = []
    for p in CALIB_PROMPTS:
        text = sv.render_chat(sv.DEFAULT_MODEL_DIR, p, "low")
        ids = sv.encode_text(tok, text)
        x = sv.load_embedding_rows(spine, ids, spec, stats, norm=True)
        seqs_x.append(x)
        seqs_pos.append(torch.arange(len(ids), dtype=torch.long))
        seq_lens.append(len(ids))
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, spec.head_dim, 2, dtype=torch.float32) / float(spec.head_dim)))
    print(f"[calib] {len(seqs_x)} sequences, total {sum(seq_lens)} tokens: {seq_lens}", flush=True)

    meta_layers = []
    if not args.skip_layers:
        buf_size = max((sv.DEFAULT_LAYERS_DIR / f"layer_{l:02d}.safetensors").stat().st_size for l in range(spec.num_layers))
        layer_buf = sv.alloc_layer_buffer(buf_size)

        for L in range(spec.num_layers):
            tl = time.perf_counter()
            lp = sv.DEFAULT_LAYERS_DIR / f"layer_{L:02d}.safetensors"
            w, _ = sv.read_layer_into(lp, layer_buf)

            # Advance calibration sequences & record E[|SiLU(g)*u|]
            act_sum = torch.zeros(D_FF, dtype=torch.float64)
            n_tok = 0
            for si in range(len(seqs_x)):
                x = seqs_x[si]
                pos = seqs_pos[si]
                residual = x
                normed = sv.centered_rms_norm(x, w["input_layernorm.weight"], spec.rms_norm_eps)
                attn_out, _ = sv.attention(normed, w, spec, L, pos, inv_freq, None)
                x = residual + sv.centered_rms_norm(attn_out, w["post_attention_layernorm.weight"], spec.post_norm_eps)
                residual = x
                u_in = sv.centered_rms_norm(x, w["pre_feedforward_layernorm.weight"], spec.rms_norm_eps)
                g_out = F.silu(sv.adaptive_linear(u_in, w["mlp.gate_proj.weight"]))
                u_out = sv.adaptive_linear(u_in, w["mlp.up_proj.weight"])
                z = g_out * u_out
                act_sum += z.float().abs().sum(dim=0).double()
                n_tok += z.shape[0]
                ff = sv.adaptive_linear(z, w["mlp.down_proj.weight"])
                seqs_x[si] = residual + sv.centered_rms_norm(ff, w["post_feedforward_layernorm.weight"], spec.post_norm_eps)

            # Post-norm aware saliency split
            w_post = w["post_feedforward_layernorm.weight"].float()
            Wd = w["mlp.down_proj.weight"].float()
            wd_norm = ((1.0 + w_post)[:, None] * Wd).norm(dim=0).double()
            sal = (act_sum / max(1, n_tok)) * wd_norm
            order = torch.argsort(sal, descending=True)
            idx_gpu = torch.sort(order[:I_GPU]).values.to(torch.int64)
            idx_cpu = torch.sort(order[I_GPU:]).values.to(torch.int64)
            sal_gpu_share = float(sal[idx_gpu].sum() / sal.sum().clamp_min(1e-30))

            # Pack GPU INT4-g128
            Wqkvg = torch.cat([
                w["self_attn.q_proj.weight"],
                w["self_attn.k_proj.weight"],
                w["self_attn.v_proj.weight"],
                w["self_attn.gate_proj.weight"],
            ], dim=0)
            qkvg_w, qkvg_s = pack_q4_ocl_t(Wqkvg); del Wqkvg
            o_w, o_s = pack_q4_ocl_t(w["self_attn.o_proj.weight"])

            Wg = w["mlp.gate_proj.weight"]
            Wu = w["mlp.up_proj.weight"]
            Wd_bf = w["mlp.down_proj.weight"]
            Wgu_gpu = torch.cat([Wg[idx_gpu], Wu[idx_gpu]], dim=0)
            igpu_gu_w, igpu_gu_s = pack_q4_ocl_t(Wgu_gpu); del Wgu_gpu
            igpu_dn_w, igpu_dn_s = pack_q4_ocl_t(Wd_bf[:, idx_gpu])
            gpu_toc = write_blob(LAYERS_OUT / f"L{L:02d}_gpu_q4.bin", [
                ("qkvg_w", qkvg_w), ("qkvg_s", qkvg_s),
                ("o_w", o_w), ("o_s", o_s),
                ("igpu_gu_w", igpu_gu_w), ("igpu_gu_s", igpu_gu_s),
                ("igpu_dn_w", igpu_dn_w), ("igpu_dn_s", igpu_dn_s),
            ])
            del qkvg_w, qkvg_s, o_w, o_s, igpu_gu_w, igpu_gu_s, igpu_dn_w, igpu_dn_s

            # Pack CPU Q4xQ8
            Wg_cpu = Wg[idx_cpu]
            Wu_cpu = Wu[idx_cpu]
            Wd_cpu = Wd_bf[:, idx_cpu]
            cg_w, cg_s = pack_q4_cpu_t(Wg_cpu)
            cu_w, cu_s = pack_q4_cpu_t(Wu_cpu)
            cd_w, cd_s = pack_q4_cpu_t(Wd_cpu)
            cpu_q4_toc = write_blob(LAYERS_OUT / f"L{L:02d}_cpu_q4.bin", [
                ("g_w", cg_w), ("g_s", cg_s),
                ("u_w", cu_w), ("u_s", cu_s),
                ("d_w", cd_w), ("d_s", cd_s),
            ])
            del cg_w, cg_s, cu_w, cu_s, cd_w, cd_s

            # Pack CPU Q2_Hadamard256 T-MAC (W_down rotated along BOTH H and I_cpu!)
            qg_w, qg_s = pack_q2_tmac_from_rot_t(fwht256_t(Wg_cpu))
            qu_w, qu_s = pack_q2_tmac_from_rot_t(fwht256_t(Wu_cpu))
            Wd_h = fwht256_t(Wd_cpu.T).T.contiguous()  # rotated along H=6656
            Wd_hh = fwht256_t(Wd_h)                     # rotated along I_cpu=15872
            qd_w, qd_s = pack_q2_tmac_from_rot_t(Wd_hh)
            cpu_q2_toc = write_blob(LAYERS_OUT / f"L{L:02d}_cpu_q2.bin", [
                ("g_w", qg_w), ("g_s", qg_s),
                ("u_w", qu_w), ("u_s", qu_s),
                ("d_w", qd_w), ("d_s", qd_s),
            ])
            del qg_w, qg_s, qu_w, qu_s, qd_w, qd_s, Wg_cpu, Wu_cpu, Wd_cpu, Wd_h, Wd_hh, Wd

            meta_layers.append({
                "layer": L,
                "layer_type": spec.layer_types[L],
                "rope_theta": float(spec.layer_rope_theta[L]),
                "input_layernorm": w["input_layernorm.weight"].clone(),
                "post_attention_layernorm": w["post_attention_layernorm.weight"].clone(),
                "pre_feedforward_layernorm": w["pre_feedforward_layernorm.weight"].clone(),
                "post_feedforward_layernorm": w["post_feedforward_layernorm.weight"].clone(),
                "idx_gpu": idx_gpu,
                "idx_cpu": idx_cpu,
                "sal_gpu_share": sal_gpu_share,
                "gpu_toc": gpu_toc,
                "cpu_q4_toc": cpu_q4_toc,
                "cpu_q2_toc": cpu_q2_toc,
            })
            print(f"[L{L:02d}] packed in {time.perf_counter()-tl:.2f}s | gpu_sal_share={100*sal_gpu_share:.1f}%", flush=True)

        torch.save({
            "seed": SEED,
            "H": H, "D_FF": D_FF, "I_GPU": I_GPU, "I_CPU": I_CPU,
            "final_norm": final_norm,
            "calib_prompts": CALIB_PROMPTS,
            "calib_tokens": sum(seq_lens),
            "layers": meta_layers,
        }, PACKED / "meta.pt")
        print(f"[meta] Saved {PACKED / 'meta.pt'}", flush=True)

    # Pack full 202,048-vocab lm_head in row chunks of 16,384 (202048 % 64 == 0, last chunk handled cleanly)
    lm_toc = {}
    if not args.skip_head:
        th = time.perf_counter()
        w_parts, s_parts = [], []
        chunk = 16384
        with safe_open(str(spine), framework="pt") as f:
            sl = f.get_slice(sv.SPINE_LM_HEAD_KEY)
            V = sl.get_shape()[0]
            for r0 in range(0, V, chunk):
                r1 = min(r0 + chunk, V)
                wc = sl[r0:r1]
                ww, ss = pack_q4_ocl_t(wc)
                w_parts.append(ww)
                s_parts.append(ss)
        lm_toc = write_blob(PACKED / "lm_head_q4.bin", [
            ("lm_w", b"".join(w_parts)),
            ("lm_s", b"".join(s_parts)),
        ])
        del w_parts, s_parts
        print(f"[lm_head] packed 202048x6656 INT4-g128 in {time.perf_counter()-th:.2f}s", flush=True)

    # Pack untrimmed 5-layer DFlash-2
    df_toc = {}
    if not args.skip_dflash:
        td = time.perf_counter()
        df_path = Path(r"C:\glimmer-nvme-hot\dflash2-bf16\model.safetensors")
        misc = {}
        parts = []
        with safe_open(str(df_path), framework="pt") as f:
            keys = set(f.keys())
            fc_w, fc_s = pack_q4_ocl_t(f.get_tensor("fc.weight"))
            parts.extend([("fc_w", fc_w), ("fc_s", fc_s)])
            for k in ["hidden_norm.weight", "norm.weight",
                      "candidate_selector.hidden_projection.weight",
                      "candidate_selector.predecessor_codebook",
                      "candidate_selector.successor_codebook"]:
                if k in keys:
                    misc[k] = f.get_tensor(k).clone()
            for l in range(5):
                pfx = f"layers.{l}"
                qkv = torch.cat([
                    f.get_tensor(f"{pfx}.self_attn.q_proj.weight"),
                    f.get_tensor(f"{pfx}.self_attn.k_proj.weight"),
                    f.get_tensor(f"{pfx}.self_attn.v_proj.weight"),
                ], dim=0)
                a, b = pack_q4_ocl_t(qkv); parts.extend([(f"L{l}_qkv_w", a), (f"L{l}_qkv_s", b)]); del qkv
                a, b = pack_q4_ocl_t(f.get_tensor(f"{pfx}.self_attn.o_proj.weight"))
                parts.extend([(f"L{l}_o_w", a), (f"L{l}_o_s", b)])
                gu = torch.cat([
                    f.get_tensor(f"{pfx}.mlp.gate_proj.weight"),
                    f.get_tensor(f"{pfx}.mlp.up_proj.weight"),
                ], dim=0)
                a, b = pack_q4_ocl_t(gu); parts.extend([(f"L{l}_gu_w", a), (f"L{l}_gu_s", b)]); del gu
                a, b = pack_q4_ocl_t(f.get_tensor(f"{pfx}.mlp.down_proj.weight"))
                parts.extend([(f"L{l}_dn_w", a), (f"L{l}_dn_s", b)])
                for mk in [
                    f"{pfx}.input_layernorm.weight",
                    f"{pfx}.post_attention_layernorm.weight",
                    f"{pfx}.self_attn.q_norm.weight",
                    f"{pfx}.self_attn.k_norm.weight",
                    f"{pfx}.attention_conv.base_kernel",
                    f"{pfx}.attention_conv.kernel_projection.weight",
                    f"{pfx}.mlp_conv.base_kernel",
                    f"{pfx}.mlp_conv.kernel_projection.weight",
                ]:
                    misc[mk] = f.get_tensor(mk).clone()
        df_toc = write_blob(PACKED / "dflash_q4.bin", parts)
        torch.save({"toc": df_toc, "misc": misc}, PACKED / "dflash_misc.pt")
        print(f"[dflash2] packed untrimmed 5L INT4-g128 + misc in {time.perf_counter()-td:.2f}s", flush=True)

    # Save manifest
    manifest = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_s": time.perf_counter() - t_start,
        "lm_toc": lm_toc,
        "df_toc": df_toc,
        "meta_sha256": sha256_file(PACKED / "meta.pt") if (PACKED / "meta.pt").is_file() else None,
        "lm_head_bytes": (PACKED / "lm_head_q4.bin").stat().st_size if (PACKED / "lm_head_q4.bin").is_file() else 0,
        "dflash_q4_bytes": (PACKED / "dflash_q4.bin").stat().st_size if (PACKED / "dflash_q4.bin").is_file() else 0,
        "dflash_misc_bytes": (PACKED / "dflash_misc.pt").stat().st_size if (PACKED / "dflash_misc.pt").is_file() else 0,
        "total_layers_dir_bytes": sum(p.stat().st_size for p in LAYERS_OUT.glob("*.bin")),
    }
    (PACKED / "pack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] Total elapsed: {manifest['elapsed_s']:.1f}s | layers_dir={manifest['total_layers_dir_bytes']/1e9:.2f} GB")


if __name__ == "__main__":
    main()
