#!/usr/bin/env python3
"""Full 25-Prompt `table3` BF16 Quantization Drift Audit for 08_dflash_step_52layer.

Apples-to-apples comparison against published results/table3_summary.csv:
  - Uses 03b_quant_drift.py PROMPTS (25 prompts), chat_ids(), and metrics() verbatim.
  - Streams unmodified 52-layer BF16 ONCE to cache exact reference logits in
    08_dflash_step_52layer/packed/bf16_table3_ref_logits.pt.
  - Includes a sentinel check matching results/parity/A_03_math.pt (asserts max|d| < 1e-4).
  - Evaluates BOTH Tier 1/2 (q4) and Tier 3 (q2_tmac) against the exact BF16 logits.
  - Writes table3_08_audit.json and table3_08_summary.csv.
"""
from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKED = HERE / "packed"
CACHE_PATH = PACKED / "bf16_table3_ref_logits.pt"
OUT_JSON = HERE / "table3_08_audit.json"
OUT_CSV = HERE / "table3_08_summary.csv"

# Import 03b_fast_stream.py and 03b_quant_drift.py read-only
_S3 = importlib.util.spec_from_file_location("glimmer_03b_t3", ROOT / "03b_fast_stream.py")
sv = importlib.util.module_from_spec(_S3)
sys.modules["glimmer_03b_t3"] = sv
_S3.loader.exec_module(sv)

_SQ = importlib.util.spec_from_file_location("glimmer_qd_t3", ROOT / "03b_quant_drift.py")
qd = importlib.util.module_from_spec(_SQ)
sys.modules["glimmer_qd_t3"] = qd
_SQ.loader.exec_module(qd)

sys.path.insert(0, str(HERE))
import dag_engine as de  # noqa: E402


@torch.no_grad()
def build_or_load_bf16_cache() -> dict:
    if CACHE_PATH.exists():
        print(f"[cache] Loaded existing BF16 reference logits: {CACHE_PATH}", flush=True)
        return torch.load(str(CACHE_PATH), map_location="cpu", weights_only=False)

    print("[cache] Computing exact unmodified 52L BF16 reference logits (25 prompts + sentinel in 1 pass)...", flush=True)
    t0 = time.perf_counter()
    sv._COMPUTE_MODE = "bf16"
    torch.set_num_threads(sv.DEFAULT_THREADS)

    spec = sv.load_spec(sv.DEFAULT_MODEL_DIR)
    tok = sv.load_tokenizer(sv.DEFAULT_MODEL_DIR)
    spine = sv.DEFAULT_LAYERS_DIR / sv.SPINE_NAME
    stats = sv.Stats()
    inv_freq = qd.pipe_inv_freq(spec)

    # Sentinel matches results/parity/A_03_math.pt (from table1_A_naive_bf16_math.json)
    t1_math = json.loads((ROOT / "results" / "raw" / "table1_A_naive_bf16_math.json").read_text(encoding="utf-8"))
    sent_prompt = t1_math["prompt"]
    sent_reasoning = t1_math["result"]["reasoning"]
    sent_date = dt.datetime.fromtimestamp(t1_math["completed_unix"], tz=dt.timezone.utc).strftime("%Y-%m-%d")
    today_date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    sent_rendered = re.sub(
        r"Current date: \d{4}-\d{2}-\d{2}\.",
        f"Current date: {sent_date}.",
        sv.render_chat(sv.DEFAULT_MODEL_DIR, sent_prompt, sent_reasoning),
    )
    print(f"[sentinel] date pinned to UTC {sent_date} (matching table1_A completed_unix; today UTC={today_date})", flush=True)
    sent_ids = sv.encode_text(tok, sent_rendered)
    sent_ref = torch.load(str(ROOT / "results" / "parity" / "A_03_math.pt"), map_location="cpu", weights_only=False).float()

    # Load initial embeddings for all 25 prompts + 1 sentinel (index 25)
    all_ids = [qd.chat_ids(tok, p) for _, p in qd.PROMPTS] + [sent_ids]
    hiddens = [sv.load_embedding_rows(spine, ids, spec, stats, norm=True) for ids in all_ids]
    positions = [torch.arange(len(ids), dtype=torch.long) for ids in all_ids]

    buf_size = max((sv.DEFAULT_LAYERS_DIR / f"layer_{L:02d}.safetensors").stat().st_size for L in range(spec.num_layers))
    layer_buf = sv.alloc_layer_buffer(buf_size)

    for L in range(spec.num_layers):
        lp = sv.DEFAULT_LAYERS_DIR / f"layer_{L:02d}.safetensors"
        w, _ = sv.read_layer_into(lp, layer_buf)
        for i in range(len(hiddens)):
            hiddens[i], _ = sv.decoder_layer(hiddens[i], w, spec, L, positions[i], inv_freq, None)
        del w
        if (L + 1) % 13 == 0:
            print(f"  [bf16 pass] layer {L+1:02d}/{spec.num_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del layer_buf
    final_norm = sv.load_final_norm(spine, spec, stats)
    head = sv.load_lm_head(spine, spec, stats)

    all_logits = []
    for i in range(len(hiddens)):
        last = sv.rms_norm(hiddens[i][-1:].contiguous(), final_norm, spec.rms_norm_eps)
        logits = sv.softcap(F.linear(last[0], head), spec).float().cpu()
        all_logits.append(logits)
    del head, hiddens

    sent_logits = all_logits[25]
    sent_err = float((sent_logits - sent_ref).abs().max().item())
    sent_top1_match = bool(int(torch.argmax(sent_logits)) == int(torch.argmax(sent_ref)))
    print(f"[sentinel] vs A_03_math.pt (reasoning={sent_reasoning}, tokens={len(sent_ids)}): max|d|={sent_err:.6e}, top1_match={sent_top1_match}", flush=True)
    assert sent_err < 1e-4, f"Sentinel BF16 mismatch vs A_03_math.pt: max|d|={sent_err}"

    payload = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prompts": qd.PROMPTS,
        "prompt_tokens": [len(ids) for ids in all_ids[:25]],
        "prompt_logits": all_logits[:25],
        "sentinel_prompt": sent_prompt,
        "sentinel_reasoning": sent_reasoning,
        "sentinel_tokens": len(sent_ids),
        "sentinel_max_abs_err": sent_err,
        "sentinel_top1_match": sent_top1_match,
    }
    PACKED.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(CACHE_PATH))
    print(f"[cache] Saved {CACHE_PATH} in {time.perf_counter()-t0:.1f}s", flush=True)
    return payload


def eval_tier(tier: str, threads: int, ref_logits: list[torch.Tensor]) -> dict:
    print(f"\n[eval] Running 25-prompt table3 audit for tier={tier} (vram_mode=fit, threads={threads})...", flush=True)
    eng = de.DFlashStepEngine(tier=tier, vram_mode="fit", threads=threads)
    per_prompt = []
    t0 = time.perf_counter()
    try:
        for pid, (cat, prompt) in enumerate(qd.PROMPTS):
            ids = qd.chat_ids(eng.tok, prompt)
            eng.reset_state()
            logits, _ = eng.forward_target(ids, past_len=0, capture_taps=False, return_all_logits=False, softcap_out=True)
            m = qd.metrics(ref_logits[pid], logits[0])
            top1_ref = int(torch.argmax(ref_logits[pid]))
            top1_tst = int(torch.argmax(logits[0]))
            per_prompt.append({
                "prompt_id": pid,
                "category": cat,
                "prompt": prompt,
                "prompt_tokens": len(ids),
                "kl": m["kl"],
                "max_abs": m["max_abs"],
                "top1_flip": m["top1_flip"],
                "top1_ref": top1_ref,
                "top1_test": top1_tst,
            })
            if (pid + 1) % 5 == 0 or m["top1_flip"]:
                print(f"  [{pid:02d}/{len(qd.PROMPTS)} {cat:9s}] KL={m['kl']:.3e} max|d|={m['max_abs']:.3f} flip={m['top1_flip']}", flush=True)

        mean_kl = sum(r["kl"] for r in per_prompt) / len(per_prompt)
        max_abs = max(r["max_abs"] for r in per_prompt)
        flips = sum(1 for r in per_prompt if r["top1_flip"])
        flip_pct = 100.0 * flips / len(per_prompt)

        by_cat = {}
        for cat in sorted({r["category"] for r in per_prompt}):
            sub = [r for r in per_prompt if r["category"] == cat]
            by_cat[cat] = {
                "prompts": len(sub),
                "mean_kl_divergence": sum(r["kl"] for r in sub) / len(sub),
                "max_abs_logit_error": max(r["max_abs"] for r in sub),
                "top1_flips": sum(1 for r in sub if r["top1_flip"]),
                "top1_greedy_flip_rate_percent": 100.0 * sum(1 for r in sub if r["top1_flip"]) / len(sub),
            }

        summary = {
            "tier": tier,
            "vram_mode": eng.vram_mode,
            "vram_used_gib": eng.vram_used / (1024**3),
            "gpu_tensors": eng.gpu_placed_count,
            "cpu_overflow_tensors": eng.cpu_overflow_count,
            "prompts": len(per_prompt),
            "mean_kl_divergence": mean_kl,
            "max_abs_logit_error": max_abs,
            "top1_flips": flips,
            "top1_greedy_flip_rate_percent": flip_pct,
            "elapsed_s": time.perf_counter() - t0,
            "by_category": by_cat,
            "per_prompt": per_prompt,
        }
        print(f"[summary {tier}] mean_KL={mean_kl:.3e} | max|d|={max_abs:.4f} | flips={flips}/25 ({flip_pct:.1f}%) | elapsed={summary['elapsed_s']:.1f}s", flush=True)
        return summary
    finally:
        eng.close()


def main():
    cache = build_or_load_bf16_cache()
    ref_logits = cache["prompt_logits"]

    # Load published 03b reference summary
    ref_csv_rows = []
    ref_csv = ROOT / "results" / "table3_summary.csv"
    if ref_csv.exists():
        with open(ref_csv, "r", encoding="utf-8") as f:
            ref_csv_rows = list(csv.DictReader(f))

    results = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sentinel_max_abs_err": float(cache["sentinel_max_abs_err"]),
        "sentinel_top1_match": bool(cache["sentinel_top1_match"]),
        "published_03b_table3": ref_csv_rows,
        "tiers": {},
    }
    for tier, th in [("q4", 7), ("q2_tmac", 8)]:
        results["tiers"][tier] = eval_tier(tier, th, ref_logits)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write combined summary CSV
    fieldnames = [
        "mode",
        "quant_recipe",
        "prompts",
        "mean_kl_divergence",
        "max_abs_logit_error",
        "top1_greedy_flip_rate_percent",
    ]
    rows = []
    for r in ref_csv_rows:
        rows.append({
            "mode": f"03b_{r['mode']}",
            "quant_recipe": f"BF16 head + {r['mode'].upper()} g={r['group_size']} trunk",
            "prompts": int(r["prompts"]),
            "mean_kl_divergence": float(r["mean_kl_divergence"]),
            "max_abs_logit_error": float(r["max_abs_logit_error"]),
            "top1_greedy_flip_rate_percent": float(r["top1_greedy_flip_rate_percent"]),
        })
    recipes = {
        "q4": "INT4-g128 head + Attn/I_gpu INT4-g128 + I_cpu Q4xQ8-g128",
        "q2_tmac": "INT4-g128 head + Attn/I_gpu INT4-g128 + I_cpu Q2_H256-g64",
    }
    for tier in ("q4", "q2_tmac"):
        s = results["tiers"][tier]
        rows.append({
            "mode": f"08_{tier}",
            "quant_recipe": recipes[tier],
            "prompts": s["prompts"],
            "mean_kl_divergence": s["mean_kl_divergence"],
            "max_abs_logit_error": s["max_abs_logit_error"],
            "top1_greedy_flip_rate_percent": s["top1_greedy_flip_rate_percent"],
        })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print("\n================ TABLE 3 SIDE-BY-SIDE (25 PROMPTS vs BF16) ================")
    print(f"{'Mode':14s} | {'Mean KL':11s} | {'Max |d|':9s} | {'Top1 Flip %':11s} | Recipe")
    print("-" * 100)
    for row in rows:
        print(f"{row['mode']:14s} | {row['mean_kl_divergence']:11.3e} | {row['max_abs_logit_error']:9.4f} | {row['top1_greedy_flip_rate_percent']:10.1f}% | {row['quant_recipe']}")
    print(f"\nSaved: {OUT_JSON}")
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
