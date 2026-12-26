#!/usr/bin/env python3
"""Capture reproducible JSON provenance for post-ScratchBuf CPU scaling & Section 5b high-VRAM fit runs.

Writes: 08_dflash_step_52layer/phase2b_opt_results.json
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKED = HERE / "packed"
LAYERS_DIR = PACKED / "layers"

sys.path.insert(0, str(HERE))
import dag_engine as de  # noqa: E402


def bench_cpu_batch_scaling() -> dict:
    """Part A: Post-ScratchBuf AVX2 batch scaling (8T) on real L00 packed weights."""
    meta = torch.load(str(PACKED / "meta.pt"), map_location="cpu", weights_only=False)
    H = int(meta["H"])
    I_CPU = int(meta["I_CPU"])
    lm = meta["layers"][0]

    def load_cpu_blob(path: Path, toc: dict):
        cb = path.read_bytes()
        def part(name, dt_np):
            a, sz = toc[name]
            return np.frombuffer(cb[a : a + sz], dtype=dt_np).copy()
        return (
            part("g_w", np.uint8), part("g_s", np.float32),
            part("u_w", np.uint8), part("u_s", np.float32),
            part("d_w", np.uint8), part("d_s", np.float32),
        )

    q4_parts = load_cpu_blob(LAYERS_DIR / "L00_cpu_q4.bin", lm["cpu_q4_toc"])
    q2_parts = load_cpu_blob(LAYERS_DIR / "L00_cpu_q2.bin", lm["cpu_q2_toc"])

    cpu = de.load_cpu_dll()
    rc = cpu.pool_init(8, 0)
    assert rc >= 0, f"pool_init(8, 0) failed with {rc}"
    torch.set_num_threads(1)

    rng = np.random.default_rng(42)
    results = {"threads": 8, "H": H, "I_CPU": I_CPU, "q4": {}, "q2_tmac": {}}
    try:
        for M in (1, 16, 32, 48):
            iters = 10 if M <= 16 else 5
            warmup = 3
            x = np.ascontiguousarray(rng.standard_normal((M, H), dtype=np.float32) * 0.05)
            y = np.empty((M, H), dtype=np.float32)

            for name, fn, parts in (
                ("q4", cpu.cpu_bench_ffn_q4, q4_parts),
                ("q2_tmac", cpu.cpu_bench_ffn_q2_tmac, q2_parts),
            ):
                gw, gs, uw, us, dw, ds = parts
                for _ in range(warmup):
                    fn(
                        gw.ctypes.data, gs.ctypes.data,
                        uw.ctypes.data, us.ctypes.data,
                        dw.ctypes.data, ds.ctypes.data,
                        x.ctypes.data, y.ctypes.data, H, I_CPU, M, 0, 1,
                    )
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn(
                        gw.ctypes.data, gs.ctypes.data,
                        uw.ctypes.data, us.ctypes.data,
                        dw.ctypes.data, ds.ctypes.data,
                        x.ctypes.data, y.ctypes.data, H, I_CPU, M, 0, 1,
                    )
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                ms_52l = 52.0 * ms
                raw_tok_s = M / (ms_52l / 1000.0)
                results[name][f"M{M}"] = {
                    "M": M,
                    "iters": iters,
                    "per_layer_ms": ms,
                    "total_52l_ms": ms_52l,
                    "raw_52l_tok_s": raw_tok_s,
                }
                print(f"[cpu 8T] {name:7s} M={M:2d} | {ms:6.2f} ms/L | 52L={ms_52l:7.1f} ms | {raw_tok_s:5.1f} raw tok/s", flush=True)
    finally:
        cpu.pool_shutdown()
    return results


def measure_a03_parity(eng: de.DFlashStepEngine) -> dict:
    """Measure single-prompt logit parity vs results/parity/A_03_math.pt (UTC 2026-12-24)."""
    ref_path = ROOT / "results" / "parity" / "A_03_math.pt"
    ref = torch.load(str(ref_path), map_location="cpu", weights_only=False)
    ref_logits = ref["logits"] if isinstance(ref, dict) else ref
    ref_logits = ref_logits.float().reshape(-1)
    math_meta_path = ROOT / "results" / "raw" / "table1_A_naive_bf16_math.json"
    math_meta = json.loads(math_meta_path.read_text(encoding="utf-8"))
    prompt = math_meta["prompt"]
    reasoning = math_meta["result"]["reasoning"]

    text = de.sv.render_chat(de.sv.DEFAULT_MODEL_DIR, prompt, reasoning)
    import re
    text = re.sub(r"Current date: \d{4}-\d{2}-\d{2}\.", "Current date: 2026-12-24.", text)
    ids = de.sv.encode_text(eng.tok, text)

    eng.reset_state()
    t0 = time.perf_counter()
    logits, _ = eng.forward_target(ids, past_len=0, capture_taps=False, return_all_logits=False, softcap_out=True)
    prefill_s = time.perf_counter() - t0
    cur = logits[0].float().reshape(-1)

    p_ref = F.log_softmax(ref_logits, dim=-1)
    p_cur = F.log_softmax(cur, dim=-1)
    kl = float(F.kl_div(p_cur, p_ref, log_target=True, reduction="sum").item())
    cos = float(F.cosine_similarity(cur[None], ref_logits[None]).item())
    max_abs = float((cur - ref_logits).abs().max().item())
    top1_ref = int(torch.argmax(ref_logits).item())
    top1_cur = int(torch.argmax(cur).item())
    t5_ref = set(torch.topk(ref_logits, 5).indices.tolist())
    t5_cur = set(torch.topk(cur, 5).indices.tolist())
    return {
        "prompt": prompt,
        "date_override": "2026-12-24",
        "kl": kl,
        "cos": cos,
        "max_abs": max_abs,
        "top1_ref": top1_ref,
        "top1_cur": top1_cur,
        "top1_match": top1_ref == top1_cur,
        "top5_overlap": len(t5_ref & t5_cur),
        "prefill_s": prefill_s,
    }


def bench_e2e_fit() -> dict:
    """Part B: High-VRAM fit end-to-end optimized engine for q2_tmac (8T) and q4 (7T)."""
    prompts = [
        ("P0_math", "What is 2+2? Answer briefly.", 64),
        ("P4_code", "Write a Python binary search function with type hints and docstrings.", 128),
    ]
    out = {}
    for tier, threads in (("q2_tmac", 8), ("q4", 7)):
        print(f"\n[e2e] Starting tier={tier} vram_mode=fit threads={threads}", flush=True)
        eng = de.DFlashStepEngine(tier=tier, vram_mode="fit", threads=threads)
        try:
            parity = measure_a03_parity(eng)
            print(f"[e2e {tier}] A_03_math: KL={parity['kl']:.3e} cos={parity['cos']:.6f} top1={parity['top1_match']} top5={parity['top5_overlap']}/5", flush=True)
            tier_res = {
                "tier": tier,
                "threads": threads,
                "vram_mode": "fit",
                "vram_used_gib": eng.vram_used / de.GIB,
                "vram_budget_gib": eng.vram_budget / de.GIB,
                "gpu_placed_count": eng.gpu_placed_count,
                "cpu_overflow_count": eng.cpu_overflow_count,
                "a03_math_parity": parity,
                "prompts": {},
            }
            for tag, prompt, max_new in prompts:
                r = eng.generate(
                    prompt,
                    max_new_tokens=max_new,
                    draft_mode="tree",
                    k_draft=15,
                    reasoning="low",
                    date_override="2026-12-24",
                )
                sw = max(1, int(r["sweeps"]))
                draft_ms = 1000.0 * r["draft_s"] / sw
                verify_ms = 1000.0 * r["verify_s"] / sw
                ch = de.split_glimmer_channels(r["decoded_raw"])
                tier_res["prompts"][tag] = {
                    "prompt": prompt,
                    "max_new_tokens": max_new,
                    "prefill_s": r["prefill_s"],
                    "draft_ms": draft_ms,
                    "verify_ms": verify_ms,
                    "sum_ms": draft_ms + verify_ms,
                    "sweeps": r["sweeps"],
                    "generated_tokens": r["generated_tokens"],
                    "mean_accepted_per_sweep": r["mean_accepted_per_sweep"],
                    "mean_published_per_sweep": r["mean_published_per_sweep"],
                    "decode_tok_s": r["decode_tok_s"],
                    "user_output": ch["user"],
                }
                print(
                    f"[e2e {tier}] {tag}: draft={draft_ms:.1f}ms verify={verify_ms:.1f}ms sum={draft_ms+verify_ms:.1f}ms "
                    f"| tok/s={r['decode_tok_s']:.2f} | acc={r['mean_accepted_per_sweep']:.2f} | user={ch['user'][:60]!r}",
                    flush=True,
                )
            out[tier] = tier_res
        finally:
            eng.close()
    return out


def main():
    ad_gib = de.query_adapter_dedicated_gib()
    print(f"[start] Adapter dedicated usage before bench: {ad_gib:.2f} GiB (free~{max(0.0, 7.35 - ad_gib):.2f} GiB)", flush=True)
    cpu_scaling = bench_cpu_batch_scaling()
    e2e = bench_e2e_fit()
    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "adapter_used_before_gib": ad_gib,
        "cpu_avx2_8t_scaling": cpu_scaling,
        "e2e_high_vram_fit": e2e,
    }
    out_path = HERE / "phase2b_opt_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
