#!/usr/bin/env python3
"""Zero-Leakage Feasibility Probe: STeP-Cascade & Wide Best-First Token Trees.

Tests 3 novel zero-intelligence-loss ideas against current exact DFlash-STeP (tree T=16):
  1. VRAM-Only 52L STeP-Spine (zero DDR4 reads!):
     - L1_raw     (alpha = 1.0, I_gpu only)
     - L1_alpha   (layer-wise scalar alpha_L * I_gpu, 0 MB extra VRAM)
     - L1_ridge32 (alpha_L * I_gpu + u @ V_L @ W_L, ~42 MB FP16 / ~21 MB INT8)
  2. Wide Best-First Probability Tree (1 single DFlash-2 pass, T=16/32/48 -> 1 exact L2 sweep)
  3. STeP-Cascade 2-Block (M<=32) & 3-Block (M<=48) GPU-Spine chaining -> 1 exact L2 sweep
"""
from __future__ import annotations

import heapq
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dag_engine as de  # noqa: E402

CALIB_PROMPTS = [
    "What is 17 * 23? Explain briefly.",
    "Explain why the sky appears blue in two sentences.",
]

TEST_PROMPTS = [
    ("P0_math", "What is 2+2? Answer briefly.", 40),
    ("P1_essay", "Write a coherent two-paragraph essay about cows.", 64),
    ("P2_code", "Write a Python binary search function with type hints and docstrings.", 64),
]

OUT_JSON = HERE / "step_cascade_probe.json"


@torch.no_grad()
def fit_offline_l1_adapters(eng: de.DFlashStepEngine, rank: int = 32):
    """Fit alpha_L and rank-32 dual-ridge surrogate per layer on held-out calibration prompts."""
    spec = eng.spec
    ds = de.sv.Stats()
    xs = []
    pos_list = []
    for p in CALIB_PROMPTS:
        txt = de.sv.render_chat(de.sv.DEFAULT_MODEL_DIR, p, "low")
        ids = de.sv.encode_text(eng.tok, txt)
        xs.append(de.sv.load_embedding_rows(eng.spine, ids, spec, ds, norm=True).float())
        pos_list.append(torch.arange(len(ids), dtype=torch.long))
    print(f"[calib] sequences={[x.shape[0] for x in xs]} (total={sum(x.shape[0] for x in xs)} tok)", flush=True)

    alphas = []
    vs, ws = [], []
    cos_raw, cos_alpha, cos_ridge = [], [], []
    t0 = time.perf_counter()

    for L in range(spec.num_layers):
        ld = eng.layers[L]
        u_all, yg_all, yc_all = [], [], []
        for si in range(len(xs)):
            x = xs[si]
            pos = pos_list[si]
            T = x.shape[0]
            normed = de.sv.centered_rms_norm(x, ld["in_norm"], spec.rms_norm_eps)
            qkvg = torch.from_numpy(ld["qkvg"](normed.numpy(), eng.xb_gpu, eng.yb_gpu))
            q = qkvg[:, :4096].view(T, spec.num_heads, spec.head_dim)
            k = qkvg[:, 4096:4352].view(T, spec.num_kv_heads, spec.head_dim)
            v = qkvg[:, 4352:4608].view(T, spec.num_kv_heads, spec.head_dim)
            gate = qkvg[:, 4608:8704]
            q = de.sv.weightless_rms_norm(q, spec.rms_norm_eps) * spec.qk_scale_factor
            k = de.sv.weightless_rms_norm(k, spec.rms_norm_eps)
            if spec.layer_rope_theta[L] != 0.0:
                q, k = de.sv.apply_rope(q, k, pos, eng.inv_freq)
            window = spec.sliding_window if spec.layer_types[L] == "sliding_attention" else None
            mask = de.sv.make_attention_mask(T, T, 0, window, torch.float32)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                attn_mask=mask,
                enable_gqa=True,
            ).transpose(1, 2).reshape(T, spec.num_heads * spec.head_dim) * torch.sigmoid(gate)
            ao = torch.from_numpy(ld["o"](out.numpy(), eng.xb_gpu, eng.yb_gpu))
            h_mid = x + de.sv.centered_rms_norm(ao, ld["post_attn_norm"], spec.post_norm_eps)
            u = de.sv.centered_rms_norm(h_mid, ld["pre_ffn_norm"], spec.rms_norm_eps)
            u_np = np.ascontiguousarray(u.numpy(), dtype=np.float32)
            gu = ld["igu"](u_np, eng.xb_gpu, eng.yb_gpu)
            z_np = np.ascontiguousarray((F.silu(torch.from_numpy(gu[:, : eng.I_GPU])) * torch.from_numpy(gu[:, eng.I_GPU :])).numpy(), dtype=np.float32)
            yg = torch.from_numpy(ld["idn"](z_np, eng.xb_gpu, eng.yb_gpu))
            yc_np = np.empty((T, eng.H), dtype=np.float32)
            eng._run_cpu_ffn(ld, u_np, yc_np)
            yc = torch.from_numpy(yc_np)
            u_all.append(u)
            yg_all.append(yg)
            yc_all.append(yc)
            xs[si] = h_mid + de.sv.centered_rms_norm(yg + yc, ld["post_ffn_norm"], spec.post_norm_eps)

        U = torch.cat(u_all, dim=0)     # [N, H]
        YG = torch.cat(yg_all, dim=0)   # [N, H]
        YC = torch.cat(yc_all, dim=0)   # [N, H]
        YT = YG + YC

        alpha = float(torch.clamp((YG * YT).sum() / (YG.pow(2).sum() + 1e-8), 0.5, 4.0).item())
        R = YT - alpha * YG

        # Exact dual ridge -> reduced rank-r factors V [H, r], W [r, H]
        N = U.shape[0]
        G = U @ U.T
        lam = 10.0 * float(torch.diagonal(G).mean().item())
        Z = torch.linalg.solve(G + lam * torch.eye(N), R)  # [N, H], W_ridge = U.T @ Z
        # Low-rank SVD of U.T @ Z using QR on U.T ([H, N] -> [H, N], [N, N])
        Q_u, R_u = torch.linalg.qr(U.T, mode="reduced")
        # SVD of [N, H]: R_u @ Z
        r_eff = min(rank, min(N, eng.H))
        uu, ss, vht = torch.linalg.svd(R_u @ Z, full_matrices=False)
        V = (Q_u @ uu[:, :r_eff]).contiguous()             # [H, r]
        W = (ss[:r_eff, None] * vht[:r_eff, :]).contiguous()  # [r, H]
        R_hat = (U @ V) @ W

        cos_raw.append(float(F.cosine_similarity(YT.ravel()[None], YG.ravel()[None]).item()))
        cos_alpha.append(float(F.cosine_similarity(YT.ravel()[None], (alpha * YG).ravel()[None]).item()))
        cos_ridge.append(float(F.cosine_similarity(YT.ravel()[None], (alpha * YG + R_hat).ravel()[None]).item()))
        alphas.append(alpha)
        vs.append(V)
        ws.append(W)

    print(
        f"[calib] Fit 52L adapters in {time.perf_counter()-t0:.1f}s | mean alpha={np.mean(alphas):.3f} | "
        f"FFN cos raw={np.mean(cos_raw):.4f} alpha={np.mean(cos_alpha):.4f} ridge32={np.mean(cos_ridge):.4f}",
        flush=True,
    )
    return {
        "alphas": alphas,
        "vs": vs,
        "ws": ws,
        "mean_alpha": float(np.mean(alphas)),
        "mean_cos_raw": float(np.mean(cos_raw)),
        "mean_cos_alpha": float(np.mean(cos_alpha)),
        "mean_cos_ridge32": float(np.mean(cos_ridge)),
    }


@torch.no_grad()
def forward_l1_vram_only(
    eng: de.DFlashStepEngine,
    token_ids: list[int],
    past_len: int,
    l1_k: list[torch.Tensor],
    l1_v: list[torch.Tensor],
    mode: str,
    adapters: dict,
    positions: torch.Tensor | None = None,
    tree_mask: torch.Tensor | None = None,
    capture_taps: bool = True,
    return_all_logits: bool = True,
):
    """52-layer VRAM-only forward (ZERO DDR4 reads!)."""
    spec = eng.spec
    T = len(token_ids)
    Ktot = past_len + T
    if positions is None:
        positions = torch.arange(past_len, past_len + T, dtype=torch.long)
    ds = de.sv.Stats()
    x = de.sv.load_embedding_rows(eng.spine, token_ids, spec, ds, norm=True).float()
    tap_set = {1, 13, 25, 37, 49}
    taps = {}

    for L in range(spec.num_layers):
        ld = eng.layers[L]
        normed = de.sv.centered_rms_norm(x, ld["in_norm"], spec.rms_norm_eps)
        qkvg = torch.from_numpy(ld["qkvg"](normed.numpy(), eng.xb_gpu, eng.yb_gpu))
        q = qkvg[:, :4096].view(T, spec.num_heads, spec.head_dim)
        k = qkvg[:, 4096:4352].view(T, spec.num_kv_heads, spec.head_dim)
        v = qkvg[:, 4352:4608].view(T, spec.num_kv_heads, spec.head_dim)
        gate = qkvg[:, 4608:8704]
        q = de.sv.weightless_rms_norm(q, spec.rms_norm_eps) * spec.qk_scale_factor
        k = de.sv.weightless_rms_norm(k, spec.rms_norm_eps)
        if spec.layer_rope_theta[L] != 0.0:
            q, k = de.sv.apply_rope(q, k, positions, eng.inv_freq)

        l1_k[L][past_len:Ktot] = k
        l1_v[L][past_len:Ktot] = v
        k_all = l1_k[L][:Ktot]
        v_all = l1_v[L][:Ktot]
        window = spec.sliding_window if spec.layer_types[L] == "sliding_attention" else None
        if tree_mask is None:
            mask = de.sv.make_attention_mask(T, Ktot, past_len, window, torch.float32)
        else:
            allowed = torch.zeros((T, Ktot), dtype=torch.bool)
            if past_len > 0:
                kp = torch.arange(past_len, dtype=torch.long)[None, :]
                allowed[:, :past_len] = True if window is None else (kp > (positions[:, None] - window))
            allowed[:, past_len:] = tree_mask if window is None else (tree_mask & (positions[None, :] > (positions[:, None] - window)))
            mask = torch.zeros((1, 1, T, Ktot), dtype=torch.float32)
            mask.masked_fill_(~allowed[None, None, :, :], torch.finfo(torch.float32).min)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_all.transpose(0, 1).unsqueeze(0),
            v_all.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            enable_gqa=True,
        ).transpose(1, 2).reshape(T, spec.num_heads * spec.head_dim) * torch.sigmoid(gate)
        ao = torch.from_numpy(ld["o"](out.numpy(), eng.xb_gpu, eng.yb_gpu))
        h_mid = x + de.sv.centered_rms_norm(ao, ld["post_attn_norm"], spec.post_norm_eps)

        u = de.sv.centered_rms_norm(h_mid, ld["pre_ffn_norm"], spec.rms_norm_eps)
        u_np = np.ascontiguousarray(u.numpy(), dtype=np.float32)
        gu = ld["igu"](u_np, eng.xb_gpu, eng.yb_gpu)
        z_np = np.ascontiguousarray((F.silu(torch.from_numpy(gu[:, : eng.I_GPU])) * torch.from_numpy(gu[:, eng.I_GPU :])).numpy(), dtype=np.float32)
        yg = torch.from_numpy(ld["idn"](z_np, eng.xb_gpu, eng.yb_gpu))

        if mode == "raw":
            yt = yg
        elif mode == "alpha":
            yt = adapters["alphas"][L] * yg
        else:
            yt = adapters["alphas"][L] * yg + (u @ adapters["vs"][L]) @ adapters["ws"][L]

        x = h_mid + de.sv.centered_rms_norm(yt, ld["post_ffn_norm"], spec.post_norm_eps)
        if capture_taps and L in tap_set:
            taps[L] = x.clone()

    h_out = de.sv.rms_norm(x, eng.final_norm, spec.rms_norm_eps)
    if not return_all_logits:
        h_out = h_out[-1:]
    logits = torch.from_numpy(eng.lm_head(h_out.numpy(), eng.xb_gpu, eng.yb_gpu))
    tap_list = [taps[i] for i in [1, 13, 25, 37, 49]] if capture_taps else None
    return logits, tap_list


@torch.no_grad()
def select_best_first_tree(eng: de.DFlashStepEngine, mask_hidden: torch.Tensor, unary_top: torch.Tensor, cand_ids: torch.Tensor, anchor: int, max_nodes: int = 32, top_branch: int = 3):
    """Best-first cumulative log-prob speculative token tree from DFlash-2 bilinear lattice."""
    K = mask_hidden.shape[0]
    g = F.linear(mask_hidden, eng.df_w["candidate_selector.hidden_projection.weight"].float())
    pred_c = eng.df_w["candidate_selector.predecessor_codebook"]
    succ_c = eng.df_w["candidate_selector.successor_codebook"]

    toks = [int(anchor)]
    parents = [-1]
    depths = [0]
    pq = []  # min-heap of (-cum_logp, slot, parent_node, tok_id)

    def push_children(parent_node: int, slot: int, parent_logp: float):
        if slot >= K:
            return
        p = pred_c[toks[parent_node]].float()
        edge = succ_c[cand_ids[slot]].float() @ (p * g[slot])
        lp = F.log_softmax(unary_top[slot].float() + edge, dim=-1)
        kk = min(top_branch, lp.shape[0])
        vals, idxs = torch.topk(lp, k=kk)
        for j in range(kk):
            heapq.heappush(pq, (-(parent_logp + float(vals[j])), slot, parent_node, int(cand_ids[slot, int(idxs[j])])))

    push_children(0, 0, 0.0)
    while pq and len(toks) < max_nodes:
        neg_lp, slot, p_node, tid = heapq.heappop(pq)
        node_idx = len(toks)
        toks.append(tid)
        parents.append(p_node)
        depths.append(slot + 1)
        push_children(node_idx, slot + 1, -neg_lp)

    T = len(toks)
    tmask = torch.zeros((T, T), dtype=torch.bool)
    for i in range(T):
        cur = i
        while cur >= 0:
            tmask[i, cur] = True
            cur = parents[cur]
    return toks, parents, depths, tmask


@torch.no_grad()
def run_best_first(eng: de.DFlashStepEngine, prompt: str, max_new: int, mode: str, max_nodes: int) -> dict:
    eng.reset_state()
    txt = de.sv.render_chat(de.sv.DEFAULT_MODEL_DIR, prompt, "low")
    prompt_ids = de.sv.encode_text(eng.tok, txt)
    t0 = time.perf_counter()
    logits, taps = eng.forward_target(prompt_ids, past_len=0, capture_taps=True, return_all_logits=False, softcap_out=False)
    anchor = int(torch.argmax(logits[0]))
    eng.processed = len(prompt_ids)
    eng.df_extend_context(torch.cat(taps, dim=-1))
    pf_s = time.perf_counter() - t0

    gen = [anchor]
    sweeps = total_acc = 0
    td_tot = tv_tot = 0.0
    ds = de.sv.Stats()

    while len(gen) < max_new and gen[-1] not in eng.spec.eos_token_ids:
        ctx_len = eng.processed
        td = time.perf_counter()
        noise_ids = [int(gen[-1])] + [eng.df_cfg.mask_token_id] * 15
        noise_emb = de.sv.load_embedding_rows(eng.spine, noise_ids, eng.spec, ds, norm=False)
        df_h = eng.df_draft_hidden(noise_emb)
        mask_h = df_h[1:]
        unary = torch.from_numpy(eng.lm_head(mask_h.numpy(), eng.xb_gpu, eng.yb_gpu))
        unary_top, cand_ids = torch.topk(unary, k=eng.df_cfg.selector_top_k, dim=-1)
        if mode == "current":
            t_ids, parents, depths, tmask = eng.select_tree(mask_h, unary_top, cand_ids, int(gen[-1]), max_nodes=max_nodes)
        else:
            t_ids, parents, depths, tmask = select_best_first_tree(eng, mask_h, unary_top, cand_ids, int(gen[-1]), max_nodes=max_nodes)
        pos = torch.tensor([ctx_len + d for d in depths], dtype=torch.long)
        td_tot += time.perf_counter() - td

        tv = time.perf_counter()
        t_logits, t_taps = eng.forward_target(t_ids, past_len=ctx_len, positions=pos, tree_mask=tmask, capture_taps=True, return_all_logits=True, softcap_out=False)
        preds = torch.argmax(t_logits, dim=-1).tolist()
        tv_tot += time.perf_counter() - tv
        sweeps += 1

        children_of = {}
        for ni in range(1, len(t_ids)):
            children_of.setdefault(parents[ni], []).append(ni)
        win_nodes, outputs, cur = [0], [], 0
        while True:
            p_tok = preds[cur]
            m = next((ch for ch in children_of.get(cur, []) if t_ids[ch] == p_tok), None)
            outputs.append(p_tok)
            if m is None:
                break
            win_nodes.append(m)
            cur = m
        total_acc += len(win_nodes) - 1

        idx_t = torch.tensor(win_nodes, dtype=torch.long)
        nw, nt, end = len(win_nodes), len(t_ids), ctx_len + len(win_nodes)
        for L in range(eng.spec.num_layers):
            wk = eng.cache_k[L][ctx_len : ctx_len + nt][idx_t].clone()
            wv = eng.cache_v[L][ctx_len : ctx_len + nt][idx_t].clone()
            eng.cache_k[L][ctx_len:end] = wk
            eng.cache_v[L][ctx_len:end] = wv
        eng.processed = end
        eng.df_extend_context(torch.cat([tp[idx_t] for tp in t_taps], dim=-1))

        rem = max_new - len(gen)
        to_pub = outputs[:rem]
        gen.extend(to_pub)
        stop_at = next((j for j, tid in enumerate(to_pub) if tid in eng.spec.eos_token_ids), None)
        if stop_at is not None:
            gen = gen[: len(gen) - len(to_pub) + stop_at + 1]

    dec_s = td_tot + tv_tot
    n_dec = max(0, len(gen) - 1)
    return {
        "prompt_ids": prompt_ids,
        "gen_ids": gen,
        "prefill_s": pf_s,
        "draft_ms": 1000.0 * td_tot / max(1, sweeps),
        "verify_ms": 1000.0 * tv_tot / max(1, sweeps),
        "sweeps": sweeps,
        "acc": total_acc / max(1, sweeps),
        "a_eff": n_dec / max(1, sweeps),
        "tok_s": n_dec / max(1e-9, dec_s),
    }


@torch.no_grad()
def run_cascade_2block(eng: de.DFlashStepEngine, prompt: str, max_new: int, l1_mode: str, adapters: dict) -> dict:
    """STeP-Cascade: L0 DFlash-2 -> L1 VRAM-only 52L spine -> L0 DFlash-2 blk2 -> 1 exact L2 sweep!"""
    eng.reset_state()
    cap = 512
    l1_k = [torch.empty((cap, eng.spec.num_kv_heads, eng.spec.head_dim), dtype=torch.float32) for _ in range(eng.spec.num_layers)]
    l1_v = [torch.empty((cap, eng.spec.num_kv_heads, eng.spec.head_dim), dtype=torch.float32) for _ in range(eng.spec.num_layers)]
    txt = de.sv.render_chat(de.sv.DEFAULT_MODEL_DIR, prompt, "low")
    prompt_ids = de.sv.encode_text(eng.tok, txt)
    t0 = time.perf_counter()
    logits, taps = eng.forward_target(prompt_ids, past_len=0, capture_taps=True, return_all_logits=False, softcap_out=False)
    # Seed L1 KV from L2 prefill KV
    plen = len(prompt_ids)
    for L in range(eng.spec.num_layers):
        l1_k[L][:plen] = eng.cache_k[L][:plen]
        l1_v[L][:plen] = eng.cache_v[L][:plen]
    anchor = int(torch.argmax(logits[0]))
    eng.processed = plen
    eng.df_extend_context(torch.cat(taps, dim=-1))
    pf_s = time.perf_counter() - t0

    gen = [anchor]
    sweeps = total_acc = 0
    td_tot = tv_tot = 0.0
    ds = de.sv.Stats()

    while len(gen) < max_new and gen[-1] not in eng.spec.eos_token_ids:
        ctx_len = eng.processed
        # Sync L1 KV prefix with exact L2 KV
        for L in range(eng.spec.num_layers):
            l1_k[L][:ctx_len] = eng.cache_k[L][:ctx_len]
            l1_v[L][:ctx_len] = eng.cache_v[L][:ctx_len]
        saved_df_len = eng.df_ctx_len

        td = time.perf_counter()
        # --- Block 1: L0 DFlash-2 -> L1 VRAM-only 52L spine verifies/corrects chain ---
        def draft_chain(a_tok: int) -> list[int]:
            nids = [int(a_tok)] + [eng.df_cfg.mask_token_id] * 15
            nemb = de.sv.load_embedding_rows(eng.spine, nids, eng.spec, ds, norm=False)
            dfh = eng.df_draft_hidden(nemb)
            mh = dfh[1:]
            un = torch.from_numpy(eng.lm_head(mh.numpy(), eng.xb_gpu, eng.yb_gpu))
            ut, ci = torch.topk(un, k=eng.df_cfg.selector_top_k, dim=-1)
            return eng.select_chain(mh, ut, ci, int(a_tok))

        d1 = draft_chain(gen[-1])
        blk1 = [int(gen[-1])] + d1
        l1_logits, l1_taps = forward_l1_vram_only(eng, blk1, ctx_len, l1_k, l1_v, l1_mode, adapters, capture_taps=True, return_all_logits=True)
        l1_preds = torch.argmax(l1_logits, dim=-1).tolist()

        # Walk L1-accepted prefix (keep up to 16 tokens in chain_toks)
        chain_toks = [int(gen[-1])]
        for i, p_tok in enumerate(l1_preds):
            chain_toks.append(p_tok)
            if i >= len(d1) or p_tok != d1[i]:
                break

        # Feed L1 accepted taps into DFlash-2 tentatively for Block 2
        n_l1 = len(chain_toks) - 1  # rows [0..n_l1-1] are [anchor..prev], last token is new anchor!
        if n_l1 > 0:
            eng.df_extend_context(torch.cat([tp[:n_l1] for tp in l1_taps], dim=-1))
            d2 = draft_chain(chain_toks[-1])
            room = max(0, 32 - len(chain_toks))
            chain_toks.extend(d2[:room])
        # Roll back tentative DFlash ctx before exact L2 verification!
        eng.df_ctx_len = saved_df_len
        td_tot += time.perf_counter() - td

        # --- ONE exact L2 52L DDR4 sweep verifies the entire chained sequence (up to M=32)! ---
        tv = time.perf_counter()
        t_logits, t_taps = eng.forward_target(chain_toks, past_len=ctx_len, capture_taps=True, return_all_logits=True, softcap_out=False)
        preds = torch.argmax(t_logits, dim=-1).tolist()
        tv_tot += time.perf_counter() - tv
        sweeps += 1

        accepted = 0
        for i in range(len(chain_toks) - 1):
            if chain_toks[i + 1] == preds[i]:
                accepted += 1
            else:
                break
        outputs = chain_toks[1 : accepted + 1] + [preds[accepted]]
        total_acc += accepted

        n_commit = accepted + 1
        eng.processed = ctx_len + n_commit
        eng.df_extend_context(torch.cat([tp[:n_commit] for tp in t_taps], dim=-1))

        rem = max_new - len(gen)
        to_pub = outputs[:rem]
        gen.extend(to_pub)
        stop_at = next((j for j, tid in enumerate(to_pub) if tid in eng.spec.eos_token_ids), None)
        if stop_at is not None:
            gen = gen[: len(gen) - len(to_pub) + stop_at + 1]

    dec_s = td_tot + tv_tot
    n_dec = max(0, len(gen) - 1)
    return {
        "prefill_s": pf_s,
        "draft_ms": 1000.0 * td_tot / max(1, sweeps),
        "verify_ms": 1000.0 * tv_tot / max(1, sweeps),
        "sweeps": sweeps,
        "acc": total_acc / max(1, sweeps),
        "a_eff": n_dec / max(1, sweeps),
        "tok_s": n_dec / max(1e-9, dec_s),
    }


def main():
    eng = de.DFlashStepEngine(tier="q2_tmac", vram_mode="fit", threads=8)
    results = {"tier": "q2_tmac", "vram_used_gib": eng.vram_used / (1024**3), "exp1_l1_agreement": {}, "exp2_best_first": {}, "exp3_cascade": {}}
    try:
        adapters = fit_offline_l1_adapters(eng, rank=32)
        results["calib"] = {k: v for k, v in adapters.items() if k not in ("vs", "ws", "alphas")}

        # Baseline: current tree T=16 (also collects exact target tokens for Exp 1!)
        exact_traces = {}
        print("\n=== BASELINE & EXP 2: CURRENT vs BEST-FIRST TREES (T=16/32/48) ===", flush=True)
        for pname, prompt, max_new in TEST_PROMPTS:
            results["exp2_best_first"][pname] = {}
            for label, mode, tnodes in [
                ("cur_T16", "current", 16),
                ("bf_T16", "bf", 16),
                ("bf_T32", "bf", 32),
                ("bf_T48", "bf", 48),
            ]:
                r = run_best_first(eng, prompt, max_new, mode, tnodes)
                if label == "cur_T16":
                    exact_traces[pname] = (r["prompt_ids"], r["gen_ids"])
                r_save = {k: v for k, v in r.items() if k not in ("prompt_ids", "gen_ids")}
                results["exp2_best_first"][pname][label] = r_save
                print(f"  [{pname:8s} {label:7s}] {r['tok_s']:5.2f} tok/s | A_eff={r['a_eff']:5.2f} (acc={r['acc']:4.2f}) | draft={r['draft_ms']:5.1f} ms verify={r['verify_ms']:6.1f} ms", flush=True)

        # Experiment 1: Teacher-forced VRAM-only 52L L1 agreement vs exact 52L on held-out generated tokens
        print("\n=== EXP 1: HELD-OUT VRAM-ONLY 52L L1 NEXT-TOKEN AGREEMENT (ZERO DDR4) ===", flush=True)
        cap = 512
        l1_k = [torch.empty((cap, eng.spec.num_kv_heads, eng.spec.head_dim), dtype=torch.float32) for _ in range(eng.spec.num_layers)]
        l1_v = [torch.empty((cap, eng.spec.num_kv_heads, eng.spec.head_dim), dtype=torch.float32) for _ in range(eng.spec.num_layers)]
        best_l1_mode = "alpha"
        best_l1_agree = -1.0

        for l1_mode in ("raw", "alpha", "ridge32"):
            tot_tok = tot_top1 = tot_top5 = 0
            t_l1_sum = 0.0
            n_eval = 0
            for pname, _, _ in TEST_PROMPTS:
                p_ids, g_ids = exact_traces[pname]
                full = p_ids + g_ids[:-1]
                t0 = time.perf_counter()
                logits, _ = forward_l1_vram_only(eng, full, 0, l1_k, l1_v, l1_mode, adapters, capture_taps=False, return_all_logits=True)
                t_l1_sum += (time.perf_counter() - t0) * 1000.0
                n_eval += 1
                ans_logits = logits[len(p_ids) - 1 :]  # predicts g_ids[0..len(g_ids)-1]
                target_t = torch.tensor(g_ids, dtype=torch.long)
                n_cmp = min(ans_logits.shape[0], len(g_ids))
                top5 = torch.topk(ans_logits[:n_cmp], k=5, dim=-1).indices
                top1_hits = int((top5[:, 0] == target_t[:n_cmp]).sum().item())
                top5_hits = int((top5 == target_t[:n_cmp, None]).any(dim=-1).sum().item())
                tot_tok += n_cmp
                tot_top1 += top1_hits
                tot_top5 += top5_hits
            a1 = 100.0 * tot_top1 / max(1, tot_tok)
            a5 = 100.0 * tot_top5 / max(1, tot_tok)
            results["exp1_l1_agreement"][l1_mode] = {"top1_pct": a1, "top5_pct": a5, "tokens": tot_tok, "mean_prefill_ms": t_l1_sum / max(1, n_eval)}
            print(f"  [L1_{l1_mode:7s}] top1={a1:5.1f}% ({tot_top1}/{tot_tok}) | top5={a5:5.1f}% | mean_full_L1={t_l1_sum/n_eval:6.1f} ms", flush=True)
            if a1 > best_l1_agree:
                best_l1_agree = a1
                best_l1_mode = l1_mode

        # Experiment 3: STeP-Cascade 2-block GPU-spine chaining
        print(f"\n=== EXP 3: STeP-CASCADE 2-BLOCK (best L1={best_l1_mode}, top1={best_l1_agree:.1f}%) ===", flush=True)
        for pname, prompt, max_new in TEST_PROMPTS:
            r = run_cascade_2block(eng, prompt, max_new, best_l1_mode, adapters)
            results["exp3_cascade"][pname] = r
            print(f"  [{pname:8s} casc2  ] {r['tok_s']:5.2f} tok/s | A_eff={r['a_eff']:5.2f} (acc={r['acc']:4.2f}) | L0+L1={r['draft_ms']:5.1f} ms L2={r['verify_ms']:6.1f} ms", flush=True)

        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved: {OUT_JSON}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
