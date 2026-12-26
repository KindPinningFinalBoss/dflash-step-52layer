#!/usr/bin/env python3
"""Phase 2 Full 52-Layer Intelligence & Speed Audit against Published BF16 Baselines.

Runs:
  Audit 1: Exact logit drift vs unmodified BF16 (results/parity/A_03_math.pt)
  Audit 2: 24-token generation parity vs table1_A_naive_bf16_{math,factual,coding}.json
  Audit 3: 5-prompt generation suite + chain vs tree exact parity & lift
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import dag_engine as de  # noqa: E402

OUT_JSON = HERE / "phase2_audit_results.json"

FIVE_PROMPTS = [
    "What is 2+2? Answer briefly.",
    "What is 3+3? Answer briefly.",
    "Is 2 > 3? Answer yes or no and explain in one sentence.",
    "Write a coherent two-paragraph essay about cows.",
    "Write a Python binary search function with type hints and docstrings.",
]


def kl_and_drift(logits_test: torch.Tensor, logits_ref: torch.Tensor) -> dict:
    t = logits_test.float().ravel()
    r = logits_ref.float().ravel()
    p_ref = F.softmax(r, dim=-1)
    log_p_ref = F.log_softmax(r, dim=-1)
    log_p_tst = F.log_softmax(t, dim=-1)
    kl = float(torch.sum(p_ref * (log_p_ref - log_p_tst)).item())
    cos = float(F.cosine_similarity(t[None], r[None]).item())
    top1_r = int(torch.argmax(r))
    top1_t = int(torch.argmax(t))
    top5_r = set(torch.topk(r, 5).indices.tolist())
    top5_t = set(torch.topk(t, 5).indices.tolist())
    return {
        "kl_divergence": kl,
        "max_abs_logit_err": float((t - r).abs().max().item()),
        "logit_cosine": cos,
        "top1_ref": top1_r,
        "top1_test": top1_t,
        "top1_match": top1_r == top1_t,
        "top5_overlap": len(top5_r & top5_t),
    }


def prefix_and_agree(a: list[int], b: list[int]) -> dict:
    n = min(len(a), len(b))
    pref = 0
    for i in range(n):
        if a[i] == b[i]:
            pref += 1
        else:
            break
    agree = sum(1 for i in range(n) if a[i] == b[i])
    return {"exact_prefix": pref, "token_agree": agree, "compared": n}


def run_tier_audit(tier: str, vram_mode: str, threads: int, bf16_logits: torch.Tensor, bf16_t1: dict) -> dict:
    print(f"\n==================== AUDIT TIER: {tier} (vram_mode={vram_mode}, threads={threads}) ====================", flush=True)
    eng = de.DFlashStepEngine(tier=tier, vram_mode=vram_mode, threads=threads)
    res = {
        "tier": tier,
        "vram_mode": vram_mode,
        "vram_used_gib": eng.vram_used / (1024**3),
        "gpu_tensors": eng.gpu_placed_count,
        "cpu_overflow_tensors": eng.cpu_overflow_count,
        "audit1_logit_drift": {},
        "audit2_table1_parity": {},
        "audit3_five_prompts": [],
        "chain_vs_tree_parity": {},
    }
    try:
        # Audit 1: Exact logit drift vs results/parity/A_03_math.pt (date-pinned to reference UTC date)
        math_ref = bf16_t1["math"]
        math_date = dt.datetime.fromtimestamp(math_ref["completed_unix"], tz=dt.timezone.utc).strftime("%Y-%m-%d")
        math_prompt = math_ref["prompt"]
        math_rendered = re.sub(
            r"Current date: \d{4}-\d{2}-\d{2}\.",
            f"Current date: {math_date}.",
            de.sv.render_chat(de.sv.DEFAULT_MODEL_DIR, math_prompt, math_ref["reasoning"]),
        )
        math_ids = de.sv.encode_text(eng.tok, math_rendered)
        t0 = time.perf_counter()
        logits_t, _ = eng.forward_target(math_ids, past_len=0, capture_taps=False, return_all_logits=False, softcap_out=True)
        pf_s = time.perf_counter() - t0
        a1 = kl_and_drift(logits_t[0], bf16_logits)
        a1["prefill_s"] = pf_s
        a1["top1_ref_tok"] = de.sv.decode_text(eng.tok, [a1["top1_ref"]], skip_special_tokens=False)
        a1["top1_test_tok"] = de.sv.decode_text(eng.tok, [a1["top1_test"]], skip_special_tokens=False)
        res["audit1_logit_drift"] = a1
        print(f"[Audit 1] KL={a1['kl_divergence']:.3e} | cos={a1['logit_cosine']:.6f} | max|d|={a1['max_abs_logit_err']:.3f} | top1_match={a1['top1_match']} ({a1['top1_ref']}->{a1['top1_test']}) | top5={a1['top5_overlap']}/5 | prefill={pf_s:.2f}s", flush=True)

        # Audit 2: 24-token parity vs table1_A_naive_bf16_{math,factual,coding}.json (date-pinned to reference UTC date)
        for name in ["math", "factual", "coding"]:
            ref = bf16_t1[name]
            ref_date = dt.datetime.fromtimestamp(ref["completed_unix"], tz=dt.timezone.utc).strftime("%Y-%m-%d")
            r = eng.generate(ref["prompt"], max_new_tokens=24, draft_mode="tree", k_draft=15, reasoning=ref["reasoning"], date_override=ref_date)
            pa = prefix_and_agree(r["generated_ids"], ref["generated_ids"])
            r["parity_vs_bf16"] = pa
            r["bf16_total_s"] = ref["total_seconds"]
            r["bf16_decoded_raw"] = ref["decoded_raw"]
            res["audit2_table1_parity"][name] = r
            print(f"[Audit 2/{name}] prefix={pa['exact_prefix']}/24 agree={pa['token_agree']}/24 | {r['decode_tok_s']:.2f} tok/s (acc={r['mean_accepted_per_sweep']:.2f}/sw) | text={r['decoded_raw']!r}", flush=True)

        # Audit 3: Chain vs Tree exact greedy parity check on prompt 0 & prompt 4
        for idx in [0, 4]:
            p = FIVE_PROMPTS[idx]
            rc = eng.generate(p, max_new_tokens=48 if idx == 0 else 80, draft_mode="chain", k_draft=15, reasoning="low")
            rt = eng.generate(p, max_new_tokens=48 if idx == 0 else 80, draft_mode="tree", k_draft=15, reasoning="low")
            exact = rc["generated_ids"] == rt["generated_ids"]
            res["chain_vs_tree_parity"][f"prompt_{idx}"] = {
                "exact_match": exact,
                "chain_tok_s": rc["decode_tok_s"],
                "tree_tok_s": rt["decode_tok_s"],
                "chain_acc": rc["mean_accepted_per_sweep"],
                "tree_acc": rt["mean_accepted_per_sweep"],
                "chain_sweeps": rc["sweeps"],
                "tree_sweeps": rt["sweeps"],
                "speedup": (rt["decode_tok_s"] / rc["decode_tok_s"]) if rc["decode_tok_s"] > 0 else 0.0,
            }
            print(f"[Chain vs Tree P{idx}] EXACT={exact} | chain={rc['decode_tok_s']:.2f} tok/s (acc={rc['mean_accepted_per_sweep']:.2f}) | tree={rt['decode_tok_s']:.2f} tok/s (acc={rt['mean_accepted_per_sweep']:.2f})", flush=True)

        # Audit 3b: Full 5-prompt verification gate (tree mode)
        for idx, p in enumerate(FIVE_PROMPTS):
            r = eng.generate(p, max_new_tokens=256, draft_mode="tree", k_draft=15, reasoning="low")
            r["channels"] = de.split_glimmer_channels(r["decoded_raw"])
            res["audit3_five_prompts"].append(r)
            print(f"[5-Prompt #{idx}] {p!r}\n  -> {r['decode_tok_s']:.2f} tok/s (prefill={r['prefill_s']:.2f}s, acc={r['mean_accepted_per_sweep']:.2f}/sw, tok={r['generated_tokens']})\n  -> user={r['channels']['user']!r}", flush=True)
    finally:
        eng.close()
    return res


def main():
    bf16_logits = torch.load(str(ROOT / "results" / "parity" / "A_03_math.pt"), map_location="cpu", weights_only=False)
    bf16_t1 = {}
    for name in ["math", "factual", "coding"]:
        j = json.loads((ROOT / "results" / "raw" / f"table1_A_naive_bf16_{name}.json").read_text(encoding="utf-8"))
        r = j["result"]
        bf16_t1[name] = {
            "prompt": j["prompt"],
            "reasoning": r["reasoning"],
            "generated_ids": r["generated_ids"],
            "decoded_raw": r["decoded_raw"],
            "total_seconds": r["total_seconds"],
            "completed_unix": j["completed_unix"],
        }

    out = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tiers": {},
    }
    for tier, th in [("q4", 7), ("q2_tmac", 8)]:
        out["tiers"][tier] = run_tier_audit(tier, vram_mode="fit", threads=th, bf16_logits=bf16_logits, bf16_t1=bf16_t1)

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 audit artifact: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
