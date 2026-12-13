# -*- coding: utf-8 -*-
"""
PCCM Inference & Multi-Turn Session Engines:
  1. `prefill_pccm_single_turn`: Exact single-turn prefill (with `C==0` pure native bypass
     guaranteeing `short_diff == 0.0`, `override_sel`, and `position_reference_sel` for paired Oracle/Irrel).
  2. `PCCML1Session`: Flagship Prefix-Consistent Concept Memory with Append-Only L1 Working Set:
       - Tier 1 Cold Archive: single-layer CPU BF16 `h_low` (~4 KiB/tok, depth-independent).
       - Tier 2 Warm Directory: GPU append-only 4:1 `c_bank` (`lower..read_at`) stored directly as
         slots `[P : P+C)` of `trunk_mid` (ZERO duplicate `pc_base` VRAM!).
       - Tier 3 Hot Append-Only L1 Working Set (`l1_cap=3200`):
           * First `C > 0` turn: exact joint `[Pinned | c_bank | Sel_0 | Working_0]` (100% bit-exact parity
             with single-turn prefill!).
           * Warm turns `t >= 1`: O(delta) lower sliding-window -> append `Reply_{t-1}` -> Fused Delta-Only
             Routing on `User_t` -> Set-Difference Delta Readback (`Delta_Sel = Sel_t \\ active_sel_set`):
               - Zero-Delta Fused Fast Path: commit routing K/V directly, skip mid-layer recompute!
               - Delta-Append Joint Readback: append `[Delta_Sel, User_t]` at monotonic bounded-real RoPE!
               - Rare Chronological-Only Hysteresis Compaction: seals ONLY chronological `h6_turns_tail`
                 (never retrieved `Sel_0`!) when L1 exceeds `l1_cap`.
  3. `PCCMRecomputeSession`: Clean non-L1 incremental session (for single-variable `no-L1` ablation).
  4. `decode_batch_pccm_exact`: Exact batched decode matching training's block-local lower window
     and supporting arbitrary `(lower_layers, read_at, num_layers)`.
"""
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .config import PCCMConfig
from .layers import (
    build_pccm_raw_positions,
    build_span_positions_bounded,
    causal_layer_range,
    compute_pccm_split,
    get_head_dim,
    lower_decode_layout,
    repeat_kv,
    rotate_half,
    streaming_sliding_window_sink4,
    streaming_sliding_window_sink4_incremental,
)
from .router import ProfileGatedRouter, chunked_fp32_softmax_archive, score_segment_cached, _select_active_2hop_indices
from .selector import (
    build_hierarchical_chunks,
    compute_dynamic_budget,
    decode_token_pieces_fast,
    filter_delta_spans,
    select_pccm_tokens,
    split_contiguous_spans,
)


# ==================== 1. EXACT BATCHED DECODE ENGINE ====================
@torch.inference_mode()
def decode_batch_pccm_exact(
    core,
    base,
    dec_layers,
    batch_states: Sequence[Dict],
    eos_ids,
    cfg: PCCMConfig,
    max_new_tokens: int = 512,
    forced_tokens: Optional[List[List[int]]] = None,
    return_logits: bool = False,
    min_new_tokens: int = 0,
    deadline_perf: Optional[float] = None,
):
    """Exact `cfg`-aware batched decode supporting both `decoupled` and `full_dir` on any backbone depth."""
    B = len(batch_states)
    if B == 0:
        raise ValueError("decode requires at least one state")
    if forced_tokens is not None and (
        len(forced_tokens) != B
        or not forced_tokens[0]
        or any(len(row) != len(forced_tokens[0]) for row in forced_tokens)
    ):
        raise ValueError("forced_tokens must have shape [batch, steps] with steps > 0")
    if return_logits and forced_tokens is None:
        raise ValueError("decode audit requires a fixed continuation")
    n_steps = len(forced_tokens[0]) if forced_tokens is not None else int(max_new_tokens)
    if n_steps <= 0:
        return [[] for _ in batch_states]

    lower = cfg.lower_layers
    read_at = cfg.read_at
    n_layers = len(core.layers)
    has_up = (read_at < n_layers)
    window = cfg.sliding_window
    sink_k = cfg.sink_k
    low_block = cfg.low_block

    nq = int(core.config.num_attention_heads)
    nkv = int(core.config.num_key_value_heads)
    n_rep = nq // nkv
    hd = get_head_dim(core, core.layers[0])
    device = batch_states[0]["first_logits"].device
    cache_dtype = batch_states[0]["low_cache"].layers[0].keys.dtype

    prompt_lens = [int(st["low_prompt_len"]) for st in batch_states]
    native_rows = [bool(st["low_native"]) for st in batch_states]
    all_native = all(native_rows)
    low_lens, source, key_pos, query_pos, visible = lower_decode_layout(
        prompt_lens, native_rows, n_steps, window=window, sink_k=sink_k, block=low_block,
    )
    assert low_lens == [st["low_cache"].layers[0].keys.shape[2] for st in batch_states]
    mid_lens = [st["c_cache"].layers[lower].keys.shape[2] for st in batch_states]
    max_low, max_mid = max(low_lens), max(mid_lens)
    if has_up:
        up_lens = [st["uc"].layers[read_at].keys.shape[2] for st in batch_states]
        max_up = max(up_lens)
    else:
        up_lens, max_up = [0] * B, 0

    audit = None
    if return_logits:
        slot_ids = np.full((B, max_low + n_steps), -1, dtype=np.int64)
        for b, (length, ll, dense) in enumerate(zip(prompt_lens, low_lens, native_rows)):
            retained = (
                list(range(sink_k)) + list(range(length - window + 1, length))
                if (not dense and length > window)
                else list(range(length))
            )
            slot_ids[b, max_low - ll : max_low] = retained
            slot_ids[b, max_low:] = np.arange(length, length + n_steps)
        audit = dict(
            keys=np.take_along_axis(slot_ids[:, None, :], source, axis=2),
            key_pos=key_pos,
            query_pos=query_pos,
            visible=visible,
        )

    source_t = torch.as_tensor(source, device=device)
    key_pos_t = torch.as_tensor(key_pos, device=device)
    query_pos_t = torch.as_tensor(query_pos, device=device)
    visible_t = torch.as_tensor(visible, device=device)
    mixed = any(native_rows) and not all_native
    native_mask = torch.tensor(native_rows, dtype=torch.bool, device=device)[:, None, None, None] if mixed else None

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        low_k = [torch.zeros(B, nkv, max_low + n_steps, hd, device=device, dtype=cache_dtype) for _ in range(lower)]
        low_v = [torch.zeros_like(k) for k in low_k]
        for b, st in enumerate(batch_states):
            off = max_low - low_lens[b]
            for ly in range(lower):
                low_k[ly][b, :, off:max_low].copy_(st["low_cache"].layers[ly].keys[0])
                low_v[ly][b, :, off:max_low].copy_(st["low_cache"].layers[ly].values[0])

        mid_k: List[Optional[torch.Tensor]] = [None] * read_at
        mid_v: List[Optional[torch.Tensor]] = [None] * read_at
        for ly in range(lower, read_at):
            mk = torch.zeros(B, nkv, max_mid + n_steps, hd, device=device, dtype=cache_dtype)
            mv = torch.zeros(B, nkv, max_mid + n_steps, hd, device=device, dtype=cache_dtype)
            for b, st in enumerate(batch_states):
                ml = mid_lens[b]
                moff = max_mid - ml
                mk[b, :, moff:max_mid].copy_(st["c_cache"].layers[ly].keys[0])
                mv[b, :, moff:max_mid].copy_(st["c_cache"].layers[ly].values[0])
                st["c_cache"].layers[ly].keys = None
                st["c_cache"].layers[ly].values = None
            mid_k[ly], mid_v[ly] = mk, mv

        up_k: List[Optional[torch.Tensor]] = [None] * n_layers
        up_v: List[Optional[torch.Tensor]] = [None] * n_layers
        if has_up:
            for ly in range(read_at, n_layers):
                uk = torch.zeros(B, nkv, max_up + n_steps, hd, device=device, dtype=cache_dtype)
                uv = torch.zeros(B, nkv, max_up + n_steps, hd, device=device, dtype=cache_dtype)
                for b, st in enumerate(batch_states):
                    ul = up_lens[b]
                    uoff = max_up - ul
                    uk[b, :, uoff:max_up].copy_(st["uc"].layers[ly].keys[0])
                    uv[b, :, uoff:max_up].copy_(st["uc"].layers[ly].values[0])
                    st["uc"].layers[ly].keys = None
                    st["uc"].layers[ly].values = None
                up_k[ly], up_v[ly] = uk, uv

        mid_mask = torch.zeros(B, 1, 1, max_mid + n_steps, device=device, dtype=torch.bool) if B > 1 else None
        up_mask = torch.zeros(B, 1, 1, max_up + n_steps, device=device, dtype=torch.bool) if (B > 1 and has_up) else None
        if B > 1:
            for b in range(B):
                mid_mask[b, 0, 0, max_mid - mid_lens[b] : max_mid] = True
                if has_up:
                    up_mask[b, 0, 0, max_up - up_lens[b] : max_up] = True

        logits = torch.stack([st["first_logits"][0, 0] for st in batch_states], dim=0)
        comp_p0_t = torch.tensor([st["comp_p0"] for st in batch_states], dtype=torch.long, device=device)[:, None]
        for st in batch_states:
            st["low_cache"] = None
            st["c_cache"] = None
            st["uc"] = None

        steps_ar = torch.arange(max(1, n_steps), dtype=torch.long, device=device)[None, :]
        dummy = logits.new_empty(B, nq, max(1, n_steps), hd)
        cos_low_all, sin_low_all = core.rotary_emb(dummy, query_pos_t)
        cos_comp_all, sin_comp_all = core.rotary_emb(dummy, comp_p0_t + steps_ar)
        if not all_native:
            rope_pos = torch.arange(sink_k + window + low_block - 1, device=device)[None]
            cos_keys, sin_keys = core.rotary_emb(dummy, rope_pos)
            cos_keys, sin_keys = cos_keys[0], sin_keys[0]
        del dummy, steps_ar, comp_p0_t

        eos_set = set(int(e) for e in eos_ids)
        eos_idx_t = torch.tensor(sorted(eos_set), dtype=torch.long, device=device) if (min_new_tokens > 0 and eos_set) else None
        toks_per_item = [[] for _ in range(B)]
        finished = [False] * B
        tok_buf = torch.empty((B, 1), dtype=torch.long, device=device)
        cur_low, cur_mid, cur_up = max_low, max_mid, max_up
        collected_logits = [logits.float().cpu()] if return_logits else None

        for si in range(n_steps):
            if deadline_perf is not None and time.perf_counter() > deadline_perf:
                raise TimeoutError("Item decode wall-clock timeout exceeded")
            if forced_tokens is not None:
                next_toks = [forced_tokens[b][si] for b in range(B)]
                for b, tk in enumerate(next_toks):
                    toks_per_item[b].append(tk)
            else:
                if min_new_tokens > 0 and eos_idx_t is not None and any((not finished[b]) and len(toks_per_item[b]) < min_new_tokens for b in range(B)):
                    step_logits = logits.clone()
                    for b in range(B):
                        if (not finished[b]) and len(toks_per_item[b]) < min_new_tokens:
                            step_logits[b, eos_idx_t] = -float("inf")
                    next_toks = step_logits.argmax(dim=-1).tolist()
                else:
                    next_toks = logits.argmax(dim=-1).tolist()
                all_done = True
                for b, tk in enumerate(next_toks):
                    if not finished[b]:
                        if tk in eos_set and len(toks_per_item[b]) >= min_new_tokens:
                            finished[b] = True
                        else:
                            toks_per_item[b].append(tk)
                            if len(toks_per_item[b]) >= max_new_tokens:
                                finished[b] = True
                            else:
                                all_done = False
                if all_done:
                    break

            tok_buf[:, 0] = torch.tensor(next_toks, dtype=torch.long, device=device)
            dh = core.embed_tokens(tok_buf)

            cl, sl = cos_low_all[:, si : si + 1], sin_low_all[:, si : si + 1]
            nxt_low = cur_low + 1
            slot_idx = source_t[:, si, None, :, None].expand(-1, nkv, -1, hd)
            lm_step = visible_t[:, si, None, None, :]
            if not all_native:
                step_key_pos = key_pos_t[:, si]
                if mixed:
                    step_key_pos = step_key_pos.masked_fill(native_mask[:, 0, 0], 0)
                ck, sk = cos_keys[step_key_pos][:, None], sin_keys[step_key_pos][:, None]

            for ly in range(lower):
                in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = dec_layers[ly]
                res = dh
                nt = in_ln(dh)
                q = qp(nt).view(B, 1, nq, hd).transpose(1, 2)
                k = kp(nt).view(B, 1, nkv, hd).transpose(1, 2)
                v = vp(nt).view(B, 1, nkv, hd).transpose(1, 2)
                q = q * cl[:, None] + rotate_half(q) * sl[:, None]
                if all_native:
                    k = k * cl[:, None] + rotate_half(k) * sl[:, None]
                elif mixed:
                    k = torch.where(native_mask, k * cl[:, None] + rotate_half(k) * sl[:, None], k)
                low_k[ly][:, :, cur_low:nxt_low].copy_(k)
                low_v[ly][:, :, cur_low:nxt_low].copy_(v)
                if B == 1 and all_native:
                    ao = F.scaled_dot_product_attention(
                        q, repeat_kv(low_k[ly][:, :, :nxt_low], n_rep), repeat_kv(low_v[ly][:, :, :nxt_low], n_rep),
                        is_causal=False,
                    )
                else:
                    visible_k = low_k[ly].gather(2, slot_idx)
                    visible_v = low_v[ly].gather(2, slot_idx)
                    if not all_native:
                        rotated = visible_k * ck + rotate_half(visible_k) * sk
                        visible_k = torch.where(native_mask, visible_k, rotated) if mixed else rotated
                    ao = F.scaled_dot_product_attention(
                        q, repeat_kv(visible_k, n_rep), repeat_kv(visible_v, n_rep),
                        attn_mask=lm_step, is_causal=False,
                    )
                hm = res + op(ao.transpose(1, 2).contiguous().view(B, 1, -1))
                mr = post_ln(hm)
                dh = hm + dp(act(gp(mr)) * up_(mr))
            cur_low = nxt_low

            cc, sc = cos_comp_all[:, si : si + 1], sin_comp_all[:, si : si + 1]
            nxt_mid = cur_mid + 1
            if B > 1:
                mid_mask[:, 0, 0, cur_mid] = True
                mm_sl = mid_mask[:, :, :, :nxt_mid]
            for ly in range(lower, read_at):
                in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = dec_layers[ly]
                res = dh
                nt = in_ln(dh)
                q = qp(nt).view(B, 1, nq, hd).transpose(1, 2)
                k = kp(nt).view(B, 1, nkv, hd).transpose(1, 2)
                v = vp(nt).view(B, 1, nkv, hd).transpose(1, 2)
                q = q * cc[:, None] + rotate_half(q) * sc[:, None]
                k = k * cc[:, None] + rotate_half(k) * sc[:, None]
                mid_k[ly][:, :, cur_mid:nxt_mid].copy_(k)
                mid_v[ly][:, :, cur_mid:nxt_mid].copy_(v)
                ao = F.scaled_dot_product_attention(
                    q, repeat_kv(mid_k[ly][:, :, :nxt_mid], n_rep), repeat_kv(mid_v[ly][:, :, :nxt_mid], n_rep),
                    attn_mask=(mm_sl if B > 1 else None), is_causal=False,
                )
                hm = res + op(ao.transpose(1, 2).contiguous().view(B, 1, -1))
                mr = post_ln(hm)
                dh = hm + dp(act(gp(mr)) * up_(mr))
            cur_mid = nxt_mid

            if has_up:
                nxt_up = cur_up + 1
                if B > 1:
                    up_mask[:, 0, 0, cur_up] = True
                    um_sl = up_mask[:, :, :, :nxt_up]
                for ly in range(read_at, n_layers):
                    in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = dec_layers[ly]
                    res = dh
                    nt = in_ln(dh)
                    q = qp(nt).view(B, 1, nq, hd).transpose(1, 2)
                    k = kp(nt).view(B, 1, nkv, hd).transpose(1, 2)
                    v = vp(nt).view(B, 1, nkv, hd).transpose(1, 2)
                    q = q * cc[:, None] + rotate_half(q) * sc[:, None]
                    k = k * cc[:, None] + rotate_half(k) * sc[:, None]
                    up_k[ly][:, :, cur_up:nxt_up].copy_(k)
                    up_v[ly][:, :, cur_up:nxt_up].copy_(v)
                    ao = F.scaled_dot_product_attention(
                        q, repeat_kv(up_k[ly][:, :, :nxt_up], n_rep), repeat_kv(up_v[ly][:, :, :nxt_up], n_rep),
                        attn_mask=(um_sl if B > 1 else None), is_causal=False,
                    )
                    hm = res + op(ao.transpose(1, 2).contiguous().view(B, 1, -1))
                    mr = post_ln(hm)
                    dh = hm + dp(act(gp(mr)) * up_(mr))
                cur_up = nxt_up

            logits = base.lm_head(core.norm(dh)[:, 0])
            if return_logits:
                collected_logits.append(logits.float().cpu())

        del low_k, low_v, mid_k, mid_v, up_k, up_v
    if return_logits:
        return toks_per_item, collected_logits, audit
    return toks_per_item


# ==================== 2. EXACT SINGLE-TURN PREFILL ====================
@torch.inference_mode()
def prefill_pccm_single_turn(
    lm,
    pool,
    router: ProfileGatedRouter,
    p_ids: Sequence[int],
    pref_tok: int,
    cfg: PCCMConfig,
    tokenizer=None,
    selector: str = "hier_merge_z",
    gate_off: bool = False,
    fixed_budget: Optional[int] = None,
    override_sel: Optional[Sequence[int]] = None,
    position_reference_sel: Optional[Sequence[int]] = None,
) -> Dict:
    """Exact single-turn cached PCCM prefill (`C==0` bypasses 100% cleanly to native model)."""
    base = lm.get_base_model()
    core = base.model
    n_layers = len(core.layers)
    lower = cfg.lower_layers
    read_at = cfg.read_at
    S = len(p_ids)
    P, C, H_full = compute_pccm_split(S, pref_tok, cfg.tail_len, cfg.ratio)
    work_len = S - H_full

    if position_reference_sel is not None:
        if override_sel is None or len(position_reference_sel) != len(override_sel):
            raise ValueError("position_reference_sel requires an equal-length override_sel")
    for selection in (override_sel, position_reference_sel):
        if selection is not None and (
            len(set(selection)) != len(selection) or any(t < P or t >= H_full for t in selection)
        ):
            raise ValueError("readback overrides must contain unique archive token indices in [P, H_full)")

    dev = next(core.parameters()).device
    ids = torch.tensor([list(p_ids)], dtype=torch.long, device=dev)

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        if C == 0:
            pos_all = torch.arange(S, dtype=torch.long, device=dev)[None]
            full_cache = DynamicCache(config=core.config)
            with lm.disable_adapter():
                out = core(input_ids=ids, position_ids=pos_all, past_key_values=full_cache, use_cache=True).last_hidden_state
                first_logits = base.lm_head(out[:, -1:])
            low_cache = DynamicCache(config=core.config)
            pc_mid = DynamicCache(config=core.config)
            p_up = DynamicCache(config=core.config)
            for ly in range(0, lower):
                low_cache.update(full_cache.layers[ly].keys, full_cache.layers[ly].values, ly)
            for ly in range(lower, read_at):
                pc_mid.update(full_cache.layers[ly].keys, full_cache.layers[ly].values, ly)
            for ly in range(read_at, n_layers):
                p_up.update(full_cache.layers[ly].keys, full_cache.layers[ly].values, ly)
            del full_cache, out, ids
            return dict(
                sel=[],
                diag=dict(short_native=True, P=P, C=0, work_len=S - P, readback_cap=0, p_read=0.0, skipped_p2=True),
                low_cache=low_cache,
                c_cache=pc_mid,
                uc=p_up,
                first_logits=first_logits,
                low_prompt_len=S,
                low_native=True,
                comp_p0=S,
            )

        low_cache = DynamicCache(config=core.config)
        with lm.disable_adapter():
            h_low = core.embed_tokens(ids)
            for ly in range(lower):
                h_low = streaming_sliding_window_sink4(
                    core, core.layers[ly], h_low, window=cfg.sliding_window, sink_k=cfg.sink_k,
                    kv_cache=low_cache, layer_idx=ly, block=cfg.low_block,
                )
        raw_pref = h_low[:, :P].contiguous()
        raw_arc = h_low[:, P:H_full].contiguous()
        raw_work = h_low[:, H_full:].contiguous()
        del h_low, ids

        concepts, _, _ = pool(
            raw_arc,
            torch.ones((1, H_full - P), dtype=torch.bool, device=dev),
            torch.arange(H_full - P, dtype=torch.long, device=dev)[None],
            cfg.ratio,
        )
        pos_p = torch.arange(P, dtype=torch.long, device=dev)[None]
        pos_c = torch.arange(P, P + C, dtype=torch.long, device=dev)[None]

        pc_mid = DynamicCache(config=core.config)
        p_up = DynamicCache(config=core.config)
        with lm.disable_adapter():
            hp_mid = causal_layer_range(core, raw_pref, pos_p, lower, read_at, cache=pc_mid, chunk=cfg.sdpa_q_chunk)
            if read_at < n_layers:
                _ = causal_layer_range(core, hp_mid, pos_p, read_at, n_layers, cache=p_up, chunk=cfg.sdpa_q_chunk)
        _ = causal_layer_range(core, concepts, pos_c, lower, read_at, cache=pc_mid, chunk=cfg.sdpa_q_chunk)
        del concepts, raw_pref, hp_mid

        if override_sel is not None:
            sel = sorted(int(t) for t in override_sel)
            diag = dict(override=True, P=P, C=C, work_len=work_len, p_read=1.0, skipped_p2=True)
        else:
            pos_w, _ = build_pccm_raw_positions([], P, C, H_full, work_len, gap_cap=cfg.gap_cap, device=str(dev))
            cp1_np, _, p_read1, r1_diag = score_segment_cached(
                core, lm, router, pc_mid, raw_work, pos_w, P, C, cfg=cfg,
            )
            eff_cap = compute_dynamic_budget(p_read1, H_full - P, cfg=cfg, gate_off=gate_off, fixed_budget=fixed_budget)
            if eff_cap == 0:
                sel = []
                diag = dict(
                    P=P, C=C, work_len=work_len, readback_cap=0,
                    p_read=round(p_read1, 4), M_arc=round(r1_diag["M_arc"], 4), skipped_p2=True,
                )
            else:
                parents, children = None, None
                if selector == "hier_merge_z":
                    assert tokenizer is not None, "hier_merge_z requires tokenizer"
                    tok_pieces = decode_token_pieces_fast(tokenizer, p_ids)
                    parents, children = build_hierarchical_chunks(tok_pieces, P, H_full)
                seed_b = min(768, max(256, eff_cap // 2))
                seed_p1 = select_pccm_tokens(cp1_np, P, H_full, seed_b, cfg, selector=selector, parents=parents, children=children)
                if seed_p1:
                    d1 = raw_arc[0, torch.tensor([x - P for x in seed_p1], dtype=torch.long, device=dev)][None]
                    s2_pos, _ = build_pccm_raw_positions(seed_p1, P, C, H_full, work_len, gap_cap=cfg.gap_cap, device=str(dev))
                    cp2_np, _, p_read2, _ = score_segment_cached(
                        core, lm, router, pc_mid, torch.cat([d1, raw_work], dim=1), s2_pos, P, C, cfg=cfg,
                    )
                    del d1
                    cp_u = np.maximum(cp1_np, cp2_np)
                    cp_u = cp_u / max(float(cp_u.sum()), 1e-8)
                    sel = select_pccm_tokens(cp_u, P, H_full, eff_cap, cfg, selector=selector, parents=parents, children=children)
                    diag = dict(
                        P=P, C=C, work_len=work_len, readback_cap=eff_cap,
                        p_read=round(p_read1, 4), p_read2=round(p_read2, 4),
                        M_arc=round(r1_diag["M_arc"], 4), skipped_p2=False,
                    )
                else:
                    sel = []
                    diag = dict(
                        P=P, C=C, work_len=work_len, readback_cap=eff_cap,
                        p_read=round(p_read1, 4), M_arc=round(r1_diag["M_arc"], 4), skipped_p2=True,
                    )

        layout_sel = sel if position_reference_sel is None else sorted(int(t) for t in position_reference_sel)
        dt_pos, comp_p0 = build_pccm_raw_positions(layout_sel, P, C, H_full, work_len, gap_cap=cfg.gap_cap, device=str(dev))
        with lm.disable_adapter():
            if sel:
                details = raw_arc[0, torch.tensor([x - P for x in sel], dtype=torch.long, device=dev)][None]
                raw_seg = torch.cat([details, raw_work], dim=1)
                del details
            else:
                raw_seg = raw_work
            h_mid = causal_layer_range(core, raw_seg, dt_pos, lower, read_at, cache=pc_mid, chunk=cfg.sdpa_q_chunk)
            if read_at < n_layers:
                out = causal_layer_range(core, h_mid, dt_pos, read_at, n_layers, cache=p_up, chunk=cfg.sdpa_q_chunk)
            else:
                out = h_mid
            first_logits = base.lm_head(core.norm(out[:, -1:]))
            del h_mid, out, raw_seg, raw_arc, raw_work, dt_pos

    return dict(
        sel=sel,
        diag=diag,
        low_cache=low_cache,
        c_cache=pc_mid,
        uc=p_up,
        first_logits=first_logits,
        low_prompt_len=S,
        low_native=False,
        comp_p0=comp_p0,
    )


# ==================== 3. FLAGSHIP APPEND-ONLY L1 WORKING-SET SESSION (`PCCML1Session`) ====================
class PCCML1Session:
    """Flagship Prefix-Consistent Concept Memory Session (`PCCM-L1`):
      - ZERO duplicate `pc_base` VRAM: `trunk_mid[:, :, :P+C]` IS `Pinned | c_bank`!
      - Strict append-only history guard + fail-closed invalidation on interrupted prefills.
      - Handles `C==0 -> C==0` (pure native zero-regression) AND `C==0 -> C>0` seamlessly.
      - Works identically for `arch_mode == "decoupled"` (`read_at < N`) and `arch_mode == "full_dir"` (`read_at == N`).
    """
    def __init__(
        self,
        lm,
        pool,
        router: ProfileGatedRouter,
        tokenizer,
        pref_tok: int,
        cfg: PCCMConfig,
        selector: str = "hier_merge_z",
        gate_off: bool = False,
        fixed_budget: Optional[int] = None,
        l1_cap: Optional[int] = None,
        turn0_budget_cap: Optional[int] = None,
        warm_delta_cap: Optional[int] = None,
        min_new_span: Optional[int] = None,
    ):
        self.lm = lm
        self.pool = pool
        self.router = router
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.core = lm.get_base_model().model
        self.base = lm.get_base_model()
        self.dev = next(self.core.parameters()).device
        self.n_layers = len(self.core.layers)
        self.lower = cfg.lower_layers
        self.read_at = cfg.read_at
        self.P = int(pref_tok)
        self.selector = selector
        self.gate_off = bool(gate_off)
        self.fixed_budget = fixed_budget

        self.work_min = int(cfg.tail_len)
        self.l1_cap = int(cfg.l1_cap if l1_cap is None else l1_cap)
        self.turn0_budget_cap = int(cfg.turn0_budget_cap if turn0_budget_cap is None else turn0_budget_cap)
        self.warm_delta_cap = int(cfg.warm_delta_cap if warm_delta_cap is None else warm_delta_cap)
        self.min_new_span = int(cfg.min_new_span if min_new_span is None else min_new_span)

        self.S = 0
        self.C = 0
        self.H_full = self.P
        self._l1_initialized = False
        self._last_prompt: Tuple[int, ...] = ()
        self._valid = True

        self.low_cache = DynamicCache(config=self.core.config)
        # Single persistent trunk caches (ZERO duplicate pc_base/p_up_base VRAM!):
        #   trunk_mid[ly]: [Pinned (0..P) | c_bank (P..P+C) | L1_raw (P+C..)]
        #   trunk_up[ly] : [Pinned (0..P) | L1_raw (P..)]  (only if read_at < n_layers)
        self.trunk_mid = DynamicCache(config=self.core.config)
        self.trunk_up = DynamicCache(config=self.core.config)

        self.h6_arc_cpu: Optional[torch.Tensor] = None
        self.h6_turns_tail: Optional[torch.Tensor] = None  # Strictly chronological raw h_low[H_full : S] (or [0:S] while C==0)
        self._tok_pieces: List[str] = []

        self.active_sel_set = set()
        self.l1_raw_len = 0
        self.comp_p0 = 0

        # Telemetry:
        # 1) Non-compacting warm-turn routing partition:
        #    `warm_true_hit_toks + warm_dropped_small_toks + warm_dropped_cap_toks + warm_delta_toks_fetched == warm_desired_toks`
        #    (ONLY incremented on actual Step D1 zero-delta or Step D2 delta-append turns; never conflated with compaction!)
        # 2) Separate compaction counters & exact actual CPU<->GPU payload byte counters across ALL paths!
        self.compactions = 0
        self.warm_turns = 0
        self.warm_zero_delta_hits = 0
        self.warm_delta_toks_fetched = 0
        self.warm_desired_toks = 0
        self.warm_true_hit_toks = 0
        self.warm_dropped_small_toks = 0
        self.warm_dropped_cap_toks = 0
        self.warm_compaction_triggers = 0
        self.warm_compaction_desired_toks = 0
        self.compaction_rebuild_sel_toks = 0
        self.h2d_bytes_cold = 0
        self.h2d_bytes_delta = 0
        self.h2d_bytes_compaction = 0
        self.d2h_bytes_sidecar = 0
        self.trunk_reused_toks = 0
        self.trunk_computed_toks = 0
        self.reused_low_tokens = 0
        self.computed_low_tokens = 0

    def telemetry_summary(self) -> Dict:
        assert (
            self.warm_true_hit_toks
            + self.warm_dropped_small_toks
            + self.warm_dropped_cap_toks
            + self.warm_delta_toks_fetched
            == self.warm_desired_toks
        ), "L1 non-compacting warm routing counter partition violated!"
        hit_pct = (
            round(100.0 * self.warm_true_hit_toks / float(self.warm_desired_toks), 2)
            if self.warm_desired_toks > 0
            else None
        )
        return dict(
            compactions=self.compactions,
            warm_turns=self.warm_turns,
            warm_zero_delta_hits=self.warm_zero_delta_hits,
            warm_desired_toks=self.warm_desired_toks,
            warm_true_hit_toks=self.warm_true_hit_toks,
            warm_dropped_small_toks=self.warm_dropped_small_toks,
            warm_dropped_cap_toks=self.warm_dropped_cap_toks,
            warm_delta_toks_fetched=self.warm_delta_toks_fetched,
            true_l1_hit_pct=hit_pct,
            warm_compaction_triggers=self.warm_compaction_triggers,
            warm_compaction_desired_toks=self.warm_compaction_desired_toks,
            compaction_rebuild_sel_toks=self.compaction_rebuild_sel_toks,
            h2d_bytes_cold=self.h2d_bytes_cold,
            h2d_bytes_delta=self.h2d_bytes_delta,
            h2d_bytes_compaction=self.h2d_bytes_compaction,
            h2d_bytes_total=self.h2d_bytes_cold + self.h2d_bytes_delta + self.h2d_bytes_compaction,
            d2h_bytes_sidecar=self.d2h_bytes_sidecar,
            trunk_reused_toks=self.trunk_reused_toks,
            trunk_computed_toks=self.trunk_computed_toks,
            reused_low_tokens=self.reused_low_tokens,
            computed_low_tokens=self.computed_low_tokens,
        )

    def memory_breakdown_mib(self) -> Dict[str, float]:
        def _cache_bytes(cache, start_ly, end_ly):
            tot = 0
            for ly in range(start_ly, end_ly):
                if ly < len(cache.layers) and cache.layers[ly].keys is not None:
                    tot += cache.layers[ly].keys.numel() * cache.layers[ly].keys.element_size()
                    tot += cache.layers[ly].values.numel() * cache.layers[ly].values.element_size()
            return tot

        gpu_low = _cache_bytes(self.low_cache, 0, self.lower)
        gpu_mid = _cache_bytes(self.trunk_mid, self.lower, self.read_at)
        gpu_up = _cache_bytes(self.trunk_up, self.read_at, self.n_layers)
        cpu_h6 = 0 if self.h6_arc_cpu is None else self.h6_arc_cpu.numel() * self.h6_arc_cpu.element_size()
        gpu_tail = 0 if self.h6_turns_tail is None else self.h6_turns_tail.numel() * self.h6_turns_tail.element_size()
        return dict(
            gpu_persistent_kv_mib=round((gpu_low + gpu_mid + gpu_up) / 1048576.0, 2),
            gpu_low_mib=round(gpu_low / 1048576.0, 2),
            gpu_trunk_mid_mib=round(gpu_mid / 1048576.0, 2),
            gpu_trunk_up_mib=round(gpu_up / 1048576.0, 2),
            gpu_tail_h6_mib=round(gpu_tail / 1048576.0, 2),
            cpu_h6_sidecar_mib=round(cpu_h6 / 1048576.0, 2),
        )

    def _clone_view_for_decode(self):
        """Lightweight view wrapper for `decode_batch_pccm_exact` (does NOT copy or mutate `trunk_*`)."""
        low_d = DynamicCache(config=self.core.config)
        mid_d = DynamicCache(config=self.core.config)
        up_d = DynamicCache(config=self.core.config)
        for ly in range(self.lower):
            low_d.update(self.low_cache.layers[ly].keys, self.low_cache.layers[ly].values, ly)
        for ly in range(self.lower, self.read_at):
            mid_d.update(self.trunk_mid.layers[ly].keys, self.trunk_mid.layers[ly].values, ly)
        for ly in range(self.read_at, self.n_layers):
            up_d.update(self.trunk_up.layers[ly].keys, self.trunk_up.layers[ly].values, ly)
        return low_d, mid_d, up_d

    def _extract_clean_base_caches(self):
        """Extract immutable `[Pinned | c_bank]` & `[Pinned]` slices from `trunk_mid`/`trunk_up`,
        then drop old L1 tensors to avoid peak VRAM spikes during compaction.
        """
        pc_base = DynamicCache(config=self.core.config)
        p_up_base = DynamicCache(config=self.core.config)
        pc_len = self.P + self.C
        for ly in range(self.lower, self.read_at):
            k_s = self.trunk_mid.layers[ly].keys[:, :, :pc_len].contiguous()
            v_s = self.trunk_mid.layers[ly].values[:, :, :pc_len].contiguous()
            pc_base.update(k_s, v_s, ly)
            self.trunk_mid.layers[ly].keys = None
            self.trunk_mid.layers[ly].values = None
        for ly in range(self.read_at, self.n_layers):
            k_s = self.trunk_up.layers[ly].keys[:, :, : self.P].contiguous()
            v_s = self.trunk_up.layers[ly].values[:, :, : self.P].contiguous()
            p_up_base.update(k_s, v_s, ly)
            self.trunk_up.layers[ly].keys = None
            self.trunk_up.layers[ly].values = None
        self.trunk_mid = DynamicCache(config=self.core.config)
        self.trunk_up = DynamicCache(config=self.core.config)
        return pc_base, p_up_base

    def _seal_prefix_into_base(self, pc_base, seal_tok: int):
        """Seal strictly chronological oldest `seal_tok` (multiple of `ratio`) from `h6_turns_tail`
        into `pc_base` (`c_bank`) and CPU `h6_arc_cpu`. NEVER touches retrieved `Sel` tokens!
        """
        ratio = self.cfg.ratio
        assert seal_tok > 0 and seal_tok % ratio == 0
        seal_h6 = self.h6_turns_tail[:, :seal_tok].contiguous()
        self.h6_turns_tail = self.h6_turns_tail[:, seal_tok:].contiguous()
        nc, _, _ = self.pool(
            seal_h6,
            torch.ones((1, seal_tok), dtype=torch.bool, device=self.dev),
            torch.arange(seal_tok, dtype=torch.long, device=self.dev)[None],
            ratio,
        )
        n_c = nc.shape[1]
        pos_nc = torch.arange(self.P + self.C, self.P + self.C + n_c, dtype=torch.long, device=self.dev)[None]
        _ = causal_layer_range(self.core, nc, pos_nc, self.lower, self.read_at, cache=pc_base, chunk=self.cfg.sdpa_q_chunk)
        cpu_seg = seal_h6.detach().cpu()
        self.d2h_bytes_sidecar += int(cpu_seg.numel() * cpu_seg.element_size())
        self.h6_arc_cpu = cpu_seg if self.h6_arc_cpu is None else torch.cat([self.h6_arc_cpu, cpu_seg], dim=1)
        self.C += n_c
        self.H_full += seal_tok
        del seal_h6, nc

    @torch.inference_mode()
    def _score_delta_fused(self, raw_delta: torch.Tensor, pos_delta: torch.Tensor):
        """Fused Delta-Only routing on `trunk_mid` (`[Pinned | c_bank | Active_L1]`).
        Computes routing probs + `p_read` + `h_route` + `[lower..route_end)` KV of `raw_delta` in ONE pass!
        """
        L = raw_delta.shape[1]
        P, C = self.P, self.C
        base_len = self.trunk_mid.layers[self.lower].keys.shape[2]
        nq = int(self.core.config.num_attention_heads)
        nkv = int(self.core.config.num_key_value_heads)
        n_rep = nq // nkv
        route_layers = self.cfg.route_layers
        rset = set(route_layers)
        route_end = max(route_layers) + 1
        seg_active_len = max(1, L - 5)
        seg_w_acc = torch.zeros(seg_active_len, device=raw_delta.device, dtype=torch.float32)
        layer_q, layer_k_raw, head_1hop = [], [], []
        chunk_k = self.cfg.chunk_k_route
        q_chunk = self.cfg.sdpa_q_chunk
        k_saved: List[Optional[torch.Tensor]] = [None] * route_end
        v_saved: List[Optional[torch.Tensor]] = [None] * route_end

        with self.lm.disable_adapter():
            h = raw_delta
            for ly in range(self.lower, route_end):
                layer = self.core.layers[ly]
                attn = layer.self_attn
                hd = get_head_dim(self.core, layer)
                res = h
                nt = layer.input_layernorm(h)
                q = attn.q_proj(nt).view(1, L, nq, hd).transpose(1, 2)
                k = attn.k_proj(nt).view(1, L, nkv, hd).transpose(1, 2)
                v = attn.v_proj(nt).view(1, L, nkv, hd).transpose(1, 2)
                del nt
                cos, sin = self.core.rotary_emb(q, pos_delta.long())
                q = q * cos[:, None] + rotate_half(q) * sin[:, None]
                k = k * cos[:, None] + rotate_half(k) * sin[:, None]
                del cos, sin
                k_saved[ly] = k
                v_saved[ly] = v
                k_tr = self.trunk_mid.layers[ly].keys
                v_tr = self.trunk_mid.layers[ly].values
                k_raw_cat = torch.cat([k_tr, k], dim=2)

                if ly in rset:
                    arc_1h, seg_1h = chunked_fp32_softmax_archive(
                        q[0, :, -1:], k_raw_cat[0], None, P, C, hd,
                        chunk_k=chunk_k, seg_start=base_len, seg_len=seg_active_len, w_sub=None,
                    )
                    head_1hop.append(arc_1h)
                    seg_w_acc = seg_w_acc + seg_1h.mean(dim=0)
                    layer_q.append(q[0])
                    layer_k_raw.append(k_raw_cat[0])
                    del seg_1h

                k_all = repeat_kv(k_raw_cat, n_rep)
                v_all = repeat_kv(torch.cat([v_tr, v], dim=2), n_rep)
                ao_chunks = []
                for q0 in range(0, L, q_chunk):
                    q1 = min(L, q0 + q_chunk)
                    k1 = base_len + q1
                    qi = torch.arange(base_len + q0, base_len + q1, device=h.device)[:, None]
                    ki = torch.arange(k1, device=h.device)[None, :]
                    ao_chunks.append(F.scaled_dot_product_attention(
                        q[:, :, q0:q1], k_all[:, :, :k1], v_all[:, :, :k1],
                        attn_mask=(ki <= qi)[None, None], is_causal=False,
                    ))
                ao = torch.cat(ao_chunks, dim=2)
                del k_all, v_all, ao_chunks
                hm = res + attn.o_proj(ao.transpose(1, 2).contiguous().view(1, L, -1))
                del ao
                h = hm + layer.mlp(layer.post_attention_layernorm(hm))
                del hm, q, k, v, k_raw_cat

        active_idx, w_act = _select_active_2hop_indices(seg_w_acc, len(route_layers), seg_active_len)
        head_2hop = []
        for ly_i, ly in enumerate(route_layers):
            hd = get_head_dim(self.core, self.core.layers[ly])
            q_seg = layer_q[ly_i]
            k_nkv = layer_k_raw[ly_i]
            acc_2hop = torch.zeros((nq, C), device=w_act.device, dtype=torch.float32)
            for s0 in range(0, active_idx.numel(), 32):
                sub_idx = active_idx[s0 : s0 + 32]
                q_sub = q_seg[:, sub_idx, :]
                q_abs = base_len + sub_idx
                arc_2h, _ = chunked_fp32_softmax_archive(
                    q_sub, k_nkv, q_abs, P, C, hd, chunk_k=chunk_k, w_sub=w_act[s0 : s0 + 32],
                )
                acc_2hop = acc_2hop + arc_2h
            head_2hop.append(acc_2hop)
        del layer_q, layer_k_raw
        all_heads = torch.cat(head_1hop + head_2hop, dim=0)
        cp, _, _, p_read, r_diag = self.router(None, all_heads)
        return cp.float().cpu().numpy(), float(p_read.item()), r_diag, (h, k_saved, v_saved)

    def _build_fresh_l1_joint(self, pc_base, p_up_base, force_sel=None, is_compaction: bool = False):
        """Cold first `C > 0` turn or Compaction: build exact joint `[Pinned | c_bank | Sel | Working]` L1!"""
        raw_work = self.h6_turns_tail
        work_len = raw_work.shape[1]
        h2d_bytes_here = 0
        if force_sel is not None:
            sel = sorted(int(t) for t in force_sel)
            p_read_val = 1.0 if sel else 0.0
        else:
            pos_w, _ = build_pccm_raw_positions([], self.P, self.C, self.H_full, work_len, gap_cap=self.cfg.gap_cap, device=str(self.dev))
            cp1_np, _, p_read_val, _ = score_segment_cached(
                self.core, self.lm, self.router, pc_base, raw_work, pos_w, self.P, self.C, cfg=self.cfg,
            )
            eff_cap = compute_dynamic_budget(
                p_read_val, self.H_full - self.P, cfg=self.cfg, gate_off=self.gate_off, fixed_budget=self.fixed_budget,
            )
            eff_cap = min(self.turn0_budget_cap, eff_cap) if self.fixed_budget is None else eff_cap
            # Guard against compaction loops when `fixed_budget + work_len > l1_cap`
            eff_cap = min(eff_cap, max(0, self.l1_cap - work_len))
            if eff_cap == 0:
                sel = []
            else:
                parents, children = None, None
                if self.selector == "hier_merge_z":
                    parents, children = build_hierarchical_chunks(self._tok_pieces, self.P, self.H_full)
                seed_b = min(768, max(256, eff_cap // 2))
                seed_p1 = select_pccm_tokens(cp1_np, self.P, self.H_full, seed_b, self.cfg,
                                             selector=self.selector, parents=parents, children=children)
                if seed_p1:
                    d1_cpu = self.h6_arc_cpu[0, [x - self.P for x in seed_p1]].unsqueeze(0)
                    h2d_bytes_here += int(d1_cpu.numel() * d1_cpu.element_size())
                    d1 = d1_cpu.to(self.dev, non_blocking=True)
                    del d1_cpu
                    s2_pos, _ = build_pccm_raw_positions(seed_p1, self.P, self.C, self.H_full, work_len,
                                                         gap_cap=self.cfg.gap_cap, device=str(self.dev))
                    cp2_np, _, _, _ = score_segment_cached(
                        self.core, self.lm, self.router, pc_base, torch.cat([d1, raw_work], dim=1), s2_pos,
                        self.P, self.C, cfg=self.cfg,
                    )
                    del d1
                    cp_u = np.maximum(cp1_np, cp2_np)
                    cp_u = cp_u / max(float(cp_u.sum()), 1e-8)
                    sel = select_pccm_tokens(cp_u, self.P, self.H_full, eff_cap, self.cfg,
                                             selector=self.selector, parents=parents, children=children)
                else:
                    sel = []

        # Move `pc_base` & `p_up_base` directly into persistent `trunk_mid` & `trunk_up` (ZERO duplicate VRAM!)
        self.trunk_mid = pc_base
        self.trunk_up = p_up_base

        dt_pos, comp_p0 = build_pccm_raw_positions(sel, self.P, self.C, self.H_full, work_len,
                                                   gap_cap=self.cfg.gap_cap, device=str(self.dev))
        with self.lm.disable_adapter():
            if sel:
                det_cpu = self.h6_arc_cpu[0, [x - self.P for x in sel]].unsqueeze(0)
                h2d_bytes_here += int(det_cpu.numel() * det_cpu.element_size())
                details = det_cpu.to(self.dev, non_blocking=True)
                del det_cpu
                raw_seg = torch.cat([details, raw_work], dim=1)
                del details
            else:
                raw_seg = raw_work
            hm = causal_layer_range(self.core, raw_seg, dt_pos, self.lower, self.read_at,
                                    cache=self.trunk_mid, chunk=self.cfg.sdpa_q_chunk)
            if self.read_at < self.n_layers:
                out = causal_layer_range(self.core, hm, dt_pos, self.read_at, self.n_layers,
                                         cache=self.trunk_up, chunk=self.cfg.sdpa_q_chunk)
            else:
                out = hm
            first_logits = self.base.lm_head(self.core.norm(out[:, -1:]))
            del hm, out, raw_seg

        if is_compaction:
            self.h2d_bytes_compaction += h2d_bytes_here
            self.compaction_rebuild_sel_toks += len(sel)
        else:
            self.h2d_bytes_cold += h2d_bytes_here

        self.active_sel_set = set(sel)
        self.l1_raw_len = len(sel) + work_len
        self.comp_p0 = int(comp_p0)
        self.trunk_computed_toks += self.l1_raw_len
        self._l1_initialized = True
        return first_logits, sel, p_read_val

    @torch.inference_mode()
    def prepare_turn(
        self,
        full_ids: Sequence[int],
        prev_reply_len: int = 0,
        force_sel: Optional[Sequence[int]] = None,
        force_delta_sel: Optional[Sequence[int]] = None,
        skip_readback: bool = False,
    ) -> Dict:
        if not self._valid:
            raise RuntimeError("PCCML1Session invalidated after interrupted prefill; create a new session")
        prompt = tuple(int(t) for t in full_ids)
        if prompt[: len(self._last_prompt)] != self._last_prompt:
            raise ValueError("PCCML1Session requires append-only prompts; create a new session for edited history")
        if len(prompt) <= self.S:
            raise ValueError("PCCML1Session requires strictly growing prompts on each turn")
        P, target_C, target_H = compute_pccm_split(len(prompt), self.P, self.work_min, self.cfg.ratio)
        if P != self.P:
            raise ValueError("Prompt shorter than fixed pinned prefix P")
        if skip_readback:
            # Enforce skip_readback across ALL paths: cold Turn 0, warm turns, AND compaction!
            force_sel = []
            force_delta_sel = []
        if force_sel is not None and (len(set(force_sel)) != len(force_sel) or any(t < P or t >= target_H for t in force_sel)):
            raise ValueError("force_sel must contain unique archive indices in [P, H_full)")
        self._valid = False
        state = self._prepare_turn_impl(prompt, target_C, target_H, prev_reply_len, force_sel, force_delta_sel, skip_readback)
        self._last_prompt = prompt
        self._valid = True
        return state

    def _prepare_turn_impl(self, prompt, target_C, target_H, prev_reply_len, force_sel, force_delta_sel, skip_readback):
        old_S = self.S
        new_S = len(prompt)
        delta_total = new_S - old_S
        if self.selector == "hier_merge_z" and len(self._tok_pieces) < new_S:
            self._tok_pieces.extend(decode_token_pieces_fast(self.tokenizer, prompt[len(self._tok_pieces) : new_S]))

        self.reused_low_tokens += old_S
        self.computed_low_tokens += delta_total

        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            # Case A: Not yet crossed `C > 0` (`target_C == 0`): pure native zero-regression bypass!
            if target_C == 0:
                cur_pos = old_S
                parts = []
                while cur_pos < new_S:
                    nxt = min(new_S, cur_pos + 4096)
                    c_ids = torch.tensor([prompt[cur_pos:nxt]], dtype=torch.long, device=self.dev)
                    with self.lm.disable_adapter():
                        hc = self.core.embed_tokens(c_ids)
                        for ly in range(self.lower):
                            hc = streaming_sliding_window_sink4_incremental(
                                self.core, self.core.layers[ly], hc, cur_pos, self.low_cache, ly,
                                window=self.cfg.sliding_window, sink_k=self.cfg.sink_k, block=self.cfg.low_block,
                            )
                    del c_ids
                    parts.append(hc)
                    cur_pos = nxt
                h_d = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                self.h6_turns_tail = h_d if self.h6_turns_tail is None else torch.cat([self.h6_turns_tail, h_d], dim=1)
                del parts, h_d
                self.S = new_S
                return prefill_pccm_single_turn(
                    self.lm, self.pool, self.router, prompt, self.P, cfg=self.cfg,
                    tokenizer=self.tokenizer, selector=self.selector, gate_off=self.gate_off,
                    fixed_budget=self.fixed_budget, override_sel=force_sel,
                )

            # Case B: First turn with `target_C > 0` (either cold Turn 0 OR transitioning from short `C==0 -> C>0`!)
            if not self._l1_initialized:
                pc_base = DynamicCache(config=self.core.config)
                p_up_base = DynamicCache(config=self.core.config)
                pinned_done = False
                pending = self.h6_turns_tail  # None on cold Turn 0, or [0..old_S) if transitioning from C==0
                self.h6_turns_tail = None
                arc_parts = []
                cur_pos = old_S
                while cur_pos < new_S:
                    nxt = min(new_S, cur_pos + 4096)
                    c_ids = torch.tensor([prompt[cur_pos:nxt]], dtype=torch.long, device=self.dev)
                    with self.lm.disable_adapter():
                        hc = self.core.embed_tokens(c_ids)
                        for ly in range(self.lower):
                            hc = streaming_sliding_window_sink4_incremental(
                                self.core, self.core.layers[ly], hc, cur_pos, self.low_cache, ly,
                                window=self.cfg.sliding_window, sink_k=self.cfg.sink_k, block=self.cfg.low_block,
                            )
                    del c_ids
                    pending = hc if pending is None else torch.cat([pending, hc], dim=1)
                    del hc
                    cur_pos = nxt
                    if not pinned_done and pending.shape[1] >= self.P:
                        raw_pref = pending[:, : self.P].contiguous()
                        pending = pending[:, self.P :].contiguous()
                        pos_p = torch.arange(self.P, dtype=torch.long, device=self.dev)[None]
                        with self.lm.disable_adapter():
                            hp_mid = causal_layer_range(self.core, raw_pref, pos_p, self.lower, self.read_at,
                                                        cache=pc_base, chunk=self.cfg.sdpa_q_chunk)
                            if self.read_at < self.n_layers:
                                _ = causal_layer_range(self.core, hp_mid, pos_p, self.read_at, self.n_layers,
                                                       cache=p_up_base, chunk=self.cfg.sdpa_q_chunk)
                        pinned_done = True
                        del raw_pref, hp_mid
                    if pinned_done:
                        av = min(cur_pos, target_H) - self.H_full
                        if av >= self.cfg.ratio:
                            n_c = av // self.cfg.ratio
                            s_tok = n_c * self.cfg.ratio
                            seg = pending[:, :s_tok].contiguous()
                            pending = pending[:, s_tok:].contiguous()
                            nc, _, _ = self.pool(
                                seg,
                                torch.ones((1, s_tok), dtype=torch.bool, device=self.dev),
                                torch.arange(s_tok, dtype=torch.long, device=self.dev)[None],
                                self.cfg.ratio,
                            )
                            pos_nc = torch.arange(self.P + self.C, self.P + self.C + n_c, dtype=torch.long, device=self.dev)[None]
                            _ = causal_layer_range(self.core, nc, pos_nc, self.lower, self.read_at,
                                                   cache=pc_base, chunk=self.cfg.sdpa_q_chunk)
                            cpu_seg = seg.detach().cpu()
                            self.d2h_bytes_sidecar += int(cpu_seg.numel() * cpu_seg.element_size())
                            arc_parts.append(cpu_seg)
                            self.C += n_c
                            self.H_full += s_tok
                            del seg, nc
                assert self.C == target_C and self.H_full == target_H
                self.h6_arc_cpu = arc_parts[0] if len(arc_parts) == 1 else torch.cat(arc_parts, dim=1)
                del arc_parts
                self.h6_turns_tail = pending.contiguous()
                del pending
                self.S = new_S
                first_logits, sel, p_read_val = self._build_fresh_l1_joint(pc_base, p_up_base, force_sel=force_sel)
                low_d, mid_d, up_d = self._clone_view_for_decode()
                return dict(
                    sel=sel,
                    diag=dict(cold=True, P=self.P, C=self.C, p_read=round(p_read_val, 4),
                              l1_len=self.l1_raw_len, delta_sel=len(sel)),
                    low_cache=low_d, c_cache=mid_d, uc=up_d,
                    first_logits=first_logits, low_prompt_len=self.S, low_native=False, comp_p0=self.comp_p0,
                )

            # Case C: Warm Turn (`t >= 1` after L1 initialized)!
            self.warm_turns += 1
            cur_pos = old_S
            parts = []
            while cur_pos < new_S:
                nxt = min(new_S, cur_pos + 4096)
                c_ids = torch.tensor([prompt[cur_pos:nxt]], dtype=torch.long, device=self.dev)
                with self.lm.disable_adapter():
                    hc = self.core.embed_tokens(c_ids)
                    for ly in range(self.lower):
                        hc = streaming_sliding_window_sink4_incremental(
                            self.core, self.core.layers[ly], hc, cur_pos, self.low_cache, ly,
                            window=self.cfg.sliding_window, sink_k=self.cfg.sink_k, block=self.cfg.low_block,
                        )
                del c_ids
                parts.append(hc)
                cur_pos = nxt
            h_delta = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            del parts

            self.S = new_S
            self.h6_turns_tail = torch.cat([self.h6_turns_tail, h_delta], dim=1)
            assert self.H_full + self.h6_turns_tail.shape[1] == self.S
            pr_len = max(0, min(int(prev_reply_len), max(0, delta_total - 1)))
            raw_prev = h_delta[:, :pr_len].contiguous() if pr_len > 0 else None
            raw_q = h_delta[:, pr_len:].contiguous()
            q_len = raw_q.shape[1]
            del h_delta

            # Check if even without new delta pages, L1 would exceed `l1_cap` -> Hysteresis Compaction!
            if self.l1_raw_len + pr_len + q_len > self.l1_cap:
                del raw_prev, raw_q
                pc_base, p_up_base = self._extract_clean_base_caches()
                seal_tok = ((self.h6_turns_tail.shape[1] - self.work_min) // self.cfg.ratio) * self.cfg.ratio
                if seal_tok >= self.cfg.ratio:
                    self._seal_prefix_into_base(pc_base, seal_tok)
                self.compactions += 1
                self.warm_compaction_triggers += 1
                first_logits, sel, p_read_val = self._build_fresh_l1_joint(
                    pc_base, p_up_base, force_sel=force_sel, is_compaction=True,
                )
                low_d, mid_d, up_d = self._clone_view_for_decode()
                return dict(
                    sel=sel,
                    diag=dict(compacted=True, P=self.P, C=self.C, p_read=round(p_read_val, 4),
                              l1_len=self.l1_raw_len, delta_sel=len(sel)),
                    low_cache=low_d, c_cache=mid_d, uc=up_d,
                    first_logits=first_logits, low_prompt_len=self.S, low_native=False, comp_p0=self.comp_p0,
                )

            # 100% PREFIX CACHE HIT on existing `trunk_mid` / `trunk_up`!
            self.trunk_reused_toks += (self.P + self.C + self.l1_raw_len)

            # Step A: Append `raw_prev` (previous assistant reply) cleanly onto L1 trunk
            if raw_prev is not None:
                pos_pr = torch.arange(self.comp_p0, self.comp_p0 + pr_len, dtype=torch.long, device=self.dev)[None]
                with self.lm.disable_adapter():
                    hm = causal_layer_range(self.core, raw_prev, pos_pr, self.lower, self.read_at,
                                            cache=self.trunk_mid, chunk=self.cfg.sdpa_q_chunk)
                    if self.read_at < self.n_layers:
                        _ = causal_layer_range(self.core, hm, pos_pr, self.read_at, self.n_layers,
                                               cache=self.trunk_up, chunk=self.cfg.sdpa_q_chunk)
                del hm, raw_prev
                self.comp_p0 += pr_len
                self.l1_raw_len += pr_len
                self.trunk_computed_toks += pr_len

            # Step B: ALWAYS run real Fused Delta-Only Routing on `raw_q` (`q_len` tokens only!)
            pos_q = torch.arange(self.comp_p0, self.comp_p0 + q_len, dtype=torch.long, device=self.dev)[None]
            cp_np, p_read_val, r_diag, (h_route_q, k_q_route, v_q_route) = self._score_delta_fused(raw_q, pos_q)

            # Step C: Determine Set-Difference Delta Readback `Delta_Sel = Sel_t \ active_sel_set`
            true_hit_n = 0
            dropped_small_n = 0
            dropped_cap_n = 0
            if skip_readback:
                delta_sel = []
                desired_n = 0
            elif force_delta_sel is not None:
                if any(t < self.P or t >= self.H_full for t in force_delta_sel):
                    raise ValueError("force_delta_sel indices must lie in current archive [P, H_full)")
                req_set = {int(t) for t in force_delta_sel}
                true_hit_n = len(req_set & self.active_sel_set)
                delta_sel = sorted(req_set - self.active_sel_set)
                desired_n = len(req_set)
            else:
                eff_cap = compute_dynamic_budget(
                    p_read_val, self.H_full - self.P, cfg=self.cfg, gate_off=self.gate_off, fixed_budget=self.fixed_budget,
                )
                if eff_cap == 0:
                    delta_sel, desired_n = [], 0
                else:
                    parents, children = None, None
                    if self.selector == "hier_merge_z":
                        parents, children = build_hierarchical_chunks(self._tok_pieces, self.P, self.H_full)
                    sel_t = select_pccm_tokens(cp_np, self.P, self.H_full, eff_cap, self.cfg,
                                               selector=self.selector, parents=parents, children=children)
                    sel_set = {int(t) for t in sel_t}
                    desired_n = len(sel_set)
                    true_hit_n = len(sel_set & self.active_sel_set)
                    raw_new = sorted(sel_set - self.active_sel_set)
                    dropped_small_n = sum(
                        (b - a) for a, b in split_contiguous_spans(raw_new) if (b - a) < self.min_new_span
                    )
                    delta_sel = filter_delta_spans(
                        sel_t, self.active_sel_set, min_new_span=self.min_new_span, delta_cap=self.warm_delta_cap,
                        cp_arc=cp_np, P=self.P, ratio=self.cfg.ratio,
                    )
                    dropped_cap_n = len(raw_new) - dropped_small_n - len(delta_sel)
                    assert true_hit_n + dropped_small_n + dropped_cap_n + len(delta_sel) == desired_n

            # Step D1: Zero-Delta Fused Fast Path (ZERO recompute of [lower..route_end)!)
            if not delta_sel:
                self.warm_desired_toks += desired_n
                self.warm_true_hit_toks += true_hit_n
                self.warm_dropped_small_toks += dropped_small_n
                self.warm_dropped_cap_toks += dropped_cap_n
                self.warm_zero_delta_hits += 1
                route_end = max(self.cfg.route_layers) + 1
                for ly in range(self.lower, route_end):
                    self.trunk_mid.update(k_q_route[ly], v_q_route[ly], ly)
                with self.lm.disable_adapter():
                    h_mid_q = h_route_q
                    if route_end < self.read_at:
                        h_mid_q = causal_layer_range(self.core, h_mid_q, pos_q, route_end, self.read_at,
                                                     cache=self.trunk_mid, chunk=self.cfg.sdpa_q_chunk)
                    if self.read_at < self.n_layers:
                        out = causal_layer_range(self.core, h_mid_q, pos_q, self.read_at, self.n_layers,
                                                 cache=self.trunk_up, chunk=self.cfg.sdpa_q_chunk)
                    else:
                        out = h_mid_q
                    first_logits = self.base.lm_head(self.core.norm(out[:, -1:]))
                del out, h_mid_q, h_route_q, k_q_route, v_q_route, raw_q
                self.comp_p0 += q_len
                self.l1_raw_len += q_len
                self.trunk_computed_toks += q_len
                low_d, mid_d, up_d = self._clone_view_for_decode()
                return dict(
                    sel=sorted(self.active_sel_set),
                    diag=dict(
                        zero_delta_hit=True, P=self.P, C=self.C, p_read=round(p_read_val, 4),
                        M_arc=round(r_diag["M_arc"], 4), l1_len=self.l1_raw_len,
                        delta_sel=0, desired_sel=desired_n,
                    ),
                    low_cache=low_d, c_cache=mid_d, uc=up_d,
                    first_logits=first_logits, low_prompt_len=self.S, low_native=False, comp_p0=self.comp_p0,
                )

            del h_route_q, k_q_route, v_q_route

            # Step D2: Append-Only Joint Delta Readback (ZERO invalidation of old L1 trunk!)
            if self.l1_raw_len + len(delta_sel) + q_len <= self.l1_cap:
                self.warm_desired_toks += desired_n
                self.warm_true_hit_toks += true_hit_n
                self.warm_dropped_small_toks += dropped_small_n
                self.warm_dropped_cap_toks += dropped_cap_n
                self.warm_delta_toks_fetched += len(delta_sel)
                gap_cap = self.cfg.gap_cap
                d_spans = split_contiguous_spans(delta_sel)
                # Unified gap convention matching `build_pccm_raw_positions`: +gap_cap after prior token!
                d_pos, d_end = build_span_positions_bounded(d_spans, self.comp_p0 + gap_cap, gap_cap=gap_cap, device=str(self.dev))
                q_p0 = d_end + gap_cap
                pos_q_after = torch.arange(q_p0, q_p0 + q_len, dtype=torch.long, device=self.dev)
                d_h6_cpu = self.h6_arc_cpu[0, [x - self.P for x in delta_sel]].unsqueeze(0)
                self.h2d_bytes_delta += int(d_h6_cpu.numel() * d_h6_cpu.element_size())
                d_h6 = d_h6_cpu.to(self.dev, non_blocking=True)
                del d_h6_cpu
                raw_append = torch.cat([d_h6, raw_q], dim=1)
                pos_append = torch.cat([d_pos, pos_q_after], dim=0)[None]
                del d_h6, raw_q
                with self.lm.disable_adapter():
                    hm = causal_layer_range(self.core, raw_append, pos_append, self.lower, self.read_at,
                                            cache=self.trunk_mid, chunk=self.cfg.sdpa_q_chunk)
                    if self.read_at < self.n_layers:
                        out = causal_layer_range(self.core, hm, pos_append, self.read_at, self.n_layers,
                                                 cache=self.trunk_up, chunk=self.cfg.sdpa_q_chunk)
                    else:
                        out = hm
                    first_logits = self.base.lm_head(self.core.norm(out[:, -1:]))
                del hm, out, raw_append
                self.active_sel_set.update(delta_sel)
                self.comp_p0 = int(q_p0 + q_len)
                self.l1_raw_len += (len(delta_sel) + q_len)
                self.trunk_computed_toks += (len(delta_sel) + q_len)
                low_d, mid_d, up_d = self._clone_view_for_decode()
                return dict(
                    sel=sorted(self.active_sel_set),
                    diag=dict(
                        delta_append=True, P=self.P, C=self.C, p_read=round(p_read_val, 4),
                        M_arc=round(r_diag["M_arc"], 4), l1_len=self.l1_raw_len,
                        delta_sel=len(delta_sel), desired_sel=desired_n,
                        pos_append_start=int(pos_append[0, 0].item()),
                        pos_append_end=int(pos_append[0, -1].item()),
                    ),
                    low_cache=low_d, c_cache=mid_d, uc=up_d,
                    first_logits=first_logits, low_prompt_len=self.S, low_native=False, comp_p0=self.comp_p0,
                )

            # Step D3: Rare Hysteresis Compaction when `delta_sel` would overflow `l1_cap`
            # (NEVER count `delta_sel` as `warm_delta_toks_fetched` since Step D2 did not run!)
            del raw_q
            self.warm_compaction_triggers += 1
            self.warm_compaction_desired_toks += desired_n
            pc_base, p_up_base = self._extract_clean_base_caches()
            seal_tok = ((self.h6_turns_tail.shape[1] - self.work_min) // self.cfg.ratio) * self.cfg.ratio
            if seal_tok >= self.cfg.ratio:
                self._seal_prefix_into_base(pc_base, seal_tok)
            self.compactions += 1
            first_logits, sel, p_read_val = self._build_fresh_l1_joint(
                pc_base, p_up_base, force_sel=force_sel, is_compaction=True,
            )
            low_d, mid_d, up_d = self._clone_view_for_decode()
            return dict(
                sel=sel,
                diag=dict(
                    compacted=True, P=self.P, C=self.C, p_read=round(p_read_val, 4),
                    l1_len=self.l1_raw_len, delta_sel=len(sel),
                ),
                low_cache=low_d, c_cache=mid_d, uc=up_d,
                first_logits=first_logits, low_prompt_len=self.S, low_native=False, comp_p0=self.comp_p0,
            )


# ==================== 4. NON-L1 RECOMPUTE SESSION (`PCCMRecomputeSession` for `no-L1` Ablation) ====================
class PCCMRecomputeSession:
    """Incremental `0..lower-1` + append-only `c_bank` session WITHOUT Append-Only L1 Working Set.
    Replays `[Sel_t, Working]` fresh each turn — used for Gate 3 & single-variable `no-L1` ablation!
    """
    def __init__(
        self,
        lm,
        pool,
        router: ProfileGatedRouter,
        tokenizer,
        pref_tok: int,
        cfg: PCCMConfig,
        selector: str = "hier_merge_z",
        gate_off: bool = False,
        fixed_budget: Optional[int] = None,
    ):
        self.lm, self.pool, self.router, self.tokenizer = lm, pool, router, tokenizer
        self.cfg = cfg
        self.core = lm.get_base_model().model
        self.base = lm.get_base_model()
        self.dev = next(self.core.parameters()).device
        self.n_layers = len(self.core.layers)
        self.lower = cfg.lower_layers
        self.read_at = cfg.read_at
        self.P = int(pref_tok)
        self.selector = selector
        self.gate_off = bool(gate_off)
        self.fixed_budget = fixed_budget

        self.S = 0
        self.C = 0
        self.H_full = self.P
        self.pinned_built = False
        self.low_cache = DynamicCache(config=self.core.config)
        self.pc_base = DynamicCache(config=self.core.config)
        self.p_up_base = DynamicCache(config=self.core.config)
        self.h6_arc_cpu: Optional[torch.Tensor] = None
        self.h6_uncommitted: Optional[torch.Tensor] = None
        self._tok_pieces: List[str] = []
        self._last_prompt: Tuple[int, ...] = ()
        self._valid = True
        self.reused_concepts = 0
        self.added_concepts = 0
        self.reused_low_tokens = 0
        self.computed_low_tokens = 0

    def memory_breakdown_mib(self) -> Dict[str, float]:
        def _cb(cache, s_ly, e_ly):
            tot = 0
            for ly in range(s_ly, e_ly):
                if ly < len(cache.layers) and cache.layers[ly].keys is not None:
                    tot += cache.layers[ly].keys.numel() * cache.layers[ly].keys.element_size()
                    tot += cache.layers[ly].values.numel() * cache.layers[ly].values.element_size()
            return tot

        gpu_low = _cb(self.low_cache, 0, self.lower)
        gpu_mid = _cb(self.pc_base, self.lower, self.read_at)
        gpu_up = _cb(self.p_up_base, self.read_at, self.n_layers)
        cpu_h6 = 0 if self.h6_arc_cpu is None else self.h6_arc_cpu.numel() * self.h6_arc_cpu.element_size()
        gpu_work = 0 if self.h6_uncommitted is None else self.h6_uncommitted.numel() * self.h6_uncommitted.element_size()
        return dict(
            gpu_persistent_kv_mib=round((gpu_low + gpu_mid + gpu_up) / 1048576.0, 2),
            gpu_low_mib=round(gpu_low / 1048576.0, 2),
            gpu_mid_cbank_mib=round(gpu_mid / 1048576.0, 2),
            gpu_up_pinned_mib=round(gpu_up / 1048576.0, 2),
            gpu_work_h6_mib=round(gpu_work / 1048576.0, 2),
            cpu_h6_sidecar_mib=round(cpu_h6 / 1048576.0, 2),
        )

    @torch.inference_mode()
    def prepare_turn(self, full_ids: Sequence[int], override_sel: Optional[Sequence[int]] = None) -> Dict:
        if not self._valid:
            raise RuntimeError("PCCMRecomputeSession invalid after interrupted prefill; create a new session")
        prompt = tuple(int(t) for t in full_ids)
        if prompt[: len(self._last_prompt)] != self._last_prompt:
            raise ValueError("PCCMRecomputeSession requires append-only prompts")
        if len(prompt) <= self.S:
            raise ValueError("PCCMRecomputeSession requires strictly growing prompts")
        P, new_C, new_H_full = compute_pccm_split(len(prompt), self.P, self.cfg.tail_len, self.cfg.ratio)
        if P != self.P:
            raise ValueError("prompt does not contain fixed pinned prefix")
        if override_sel is not None and (
            len(set(override_sel)) != len(override_sel) or any(t < P or t >= new_H_full for t in override_sel)
        ):
            raise ValueError("override_sel must contain unique archive indices in [P, H_full)")
        self._valid = False
        state = self._prepare_turn_impl(prompt, P, new_C, new_H_full, override_sel)
        self._last_prompt = prompt
        self._valid = True
        return state

    def _prepare_turn_impl(self, prompt, P, new_C, new_H_full, override_sel):
        old_S = self.S
        new_S = len(prompt)
        delta = new_S - old_S
        work_len = new_S - new_H_full

        if self.selector == "hier_merge_z" and len(self._tok_pieces) < new_S:
            self._tok_pieces.extend(decode_token_pieces_fast(self.tokenizer, prompt[len(self._tok_pieces) : new_S]))

        self.reused_low_tokens += old_S
        self.computed_low_tokens += delta
        old_C = self.C
        self.reused_concepts += old_C

        new_arc_cpu_parts = []
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            cur_pos = old_S
            while cur_pos < new_S:
                nxt_pos = min(new_S, cur_pos + 4096)
                c_ids = torch.tensor([prompt[cur_pos:nxt_pos]], dtype=torch.long, device=self.dev)
                with self.lm.disable_adapter():
                    h_chunk = self.core.embed_tokens(c_ids)
                    for ly in range(self.lower):
                        h_chunk = streaming_sliding_window_sink4_incremental(
                            self.core, self.core.layers[ly], h_chunk, cur_pos, self.low_cache, ly,
                            window=self.cfg.sliding_window, sink_k=self.cfg.sink_k, block=self.cfg.low_block,
                        )
                del c_ids
                if not self.pinned_built:
                    h_all = h_chunk if self.h6_uncommitted is None else torch.cat([self.h6_uncommitted, h_chunk], dim=1)
                    if new_C > 0 and h_all.shape[1] >= P:
                        raw_pref = h_all[:, :P].contiguous()
                        pos_p = torch.arange(P, dtype=torch.long, device=self.dev)[None]
                        with self.lm.disable_adapter():
                            hp_mid = causal_layer_range(self.core, raw_pref, pos_p, self.lower, self.read_at,
                                                        cache=self.pc_base, chunk=self.cfg.sdpa_q_chunk)
                            if self.read_at < self.n_layers:
                                _ = causal_layer_range(self.core, hp_mid, pos_p, self.read_at, self.n_layers,
                                                       cache=self.p_up_base, chunk=self.cfg.sdpa_q_chunk)
                        self.pinned_built = True
                        self.h6_uncommitted = h_all[:, P:].contiguous()
                        del raw_pref, hp_mid, h_all
                    else:
                        self.h6_uncommitted = h_all.contiguous()
                        del h_all
                else:
                    self.h6_uncommitted = h_chunk if self.h6_uncommitted is None else torch.cat([self.h6_uncommitted, h_chunk], dim=1)
                del h_chunk
                cur_pos = nxt_pos

                if self.pinned_built:
                    avail_end = min(cur_pos, new_H_full)
                    n_seal_tok = avail_end - self.H_full
                    if n_seal_tok >= self.cfg.ratio:
                        n_seal_c = n_seal_tok // self.cfg.ratio
                        seal_tok = n_seal_c * self.cfg.ratio
                        seal_h6 = self.h6_uncommitted[:, :seal_tok].contiguous()
                        self.h6_uncommitted = self.h6_uncommitted[:, seal_tok:].contiguous()
                        new_conc, _, _ = self.pool(
                            seal_h6,
                            torch.ones((1, seal_tok), dtype=torch.bool, device=self.dev),
                            torch.arange(seal_tok, dtype=torch.long, device=self.dev)[None],
                            self.cfg.ratio,
                        )
                        pos_nc = torch.arange(P + self.C, P + self.C + n_seal_c, dtype=torch.long, device=self.dev)[None]
                        _ = causal_layer_range(self.core, new_conc, pos_nc, self.lower, self.read_at,
                                               cache=self.pc_base, chunk=self.cfg.sdpa_q_chunk)
                        new_arc_cpu_parts.append(seal_h6.detach().cpu())
                        self.C += n_seal_c
                        self.H_full += seal_tok
                        self.added_concepts += n_seal_c
                        del seal_h6, new_conc

            if new_C == 0:
                self.S = new_S
                return prefill_pccm_single_turn(
                    self.lm, self.pool, self.router, prompt, self.P, cfg=self.cfg,
                    tokenizer=self.tokenizer, selector=self.selector, gate_off=self.gate_off,
                    fixed_budget=self.fixed_budget, override_sel=override_sel,
                )

            assert self.C == new_C and self.H_full == new_H_full
            if new_arc_cpu_parts:
                cat_new = new_arc_cpu_parts[0] if len(new_arc_cpu_parts) == 1 else torch.cat(new_arc_cpu_parts, dim=1)
                self.h6_arc_cpu = cat_new if self.h6_arc_cpu is None else torch.cat([self.h6_arc_cpu, cat_new], dim=1)
                del new_arc_cpu_parts, cat_new

            raw_work = self.h6_uncommitted
            assert raw_work.shape[1] == work_len
            self.S = new_S

            if override_sel is not None:
                sel = sorted(int(t) for t in override_sel)
                diag = dict(override=True, P=P, C=self.C, reused_c=old_C, added_c=self.C - old_C, p_read=1.0, skipped_p2=True)
            else:
                pos_w, _ = build_pccm_raw_positions([], P, self.C, self.H_full, work_len, gap_cap=self.cfg.gap_cap, device=str(self.dev))
                cp1_np, _, p_read1, r1_diag = score_segment_cached(
                    self.core, self.lm, self.router, self.pc_base, raw_work, pos_w, P, self.C, cfg=self.cfg,
                )
                eff_cap = compute_dynamic_budget(p_read1, self.H_full - P, cfg=self.cfg, gate_off=self.gate_off, fixed_budget=self.fixed_budget)
                if eff_cap == 0:
                    sel = []
                    diag = dict(P=P, C=self.C, reused_c=old_C, added_c=self.C - old_C,
                                readback_cap=0, p_read=round(p_read1, 4), M_arc=round(r1_diag["M_arc"], 4), skipped_p2=True)
                else:
                    parents, children = None, None
                    if self.selector == "hier_merge_z":
                        parents, children = build_hierarchical_chunks(self._tok_pieces, P, self.H_full)
                    seed_b = min(768, max(256, eff_cap // 2))
                    seed_p1 = select_pccm_tokens(cp1_np, P, self.H_full, seed_b, self.cfg,
                                                 selector=self.selector, parents=parents, children=children)
                    if seed_p1:
                        idx1 = torch.tensor([x - P for x in seed_p1], dtype=torch.long)
                        d1 = self.h6_arc_cpu[:, idx1].to(device=self.dev, non_blocking=True)
                        s2_pos, _ = build_pccm_raw_positions(seed_p1, P, self.C, self.H_full, work_len,
                                                             gap_cap=self.cfg.gap_cap, device=str(self.dev))
                        cp2_np, _, p_read2, _ = score_segment_cached(
                            self.core, self.lm, self.router, self.pc_base, torch.cat([d1, raw_work], dim=1), s2_pos,
                            P, self.C, cfg=self.cfg,
                        )
                        del d1
                        cp_u = np.maximum(cp1_np, cp2_np)
                        cp_u = cp_u / max(float(cp_u.sum()), 1e-8)
                        sel = select_pccm_tokens(cp_u, P, self.H_full, eff_cap, self.cfg,
                                                 selector=self.selector, parents=parents, children=children)
                        diag = dict(P=P, C=self.C, reused_c=old_C, added_c=self.C - old_C,
                                    readback_cap=eff_cap, p_read=round(p_read1, 4), p_read2=round(p_read2, 4),
                                    M_arc=round(r1_diag["M_arc"], 4), skipped_p2=False)
                    else:
                        sel = []
                        diag = dict(P=P, C=self.C, reused_c=old_C, added_c=self.C - old_C,
                                    readback_cap=eff_cap, p_read=round(p_read1, 4), M_arc=round(r1_diag["M_arc"], 4), skipped_p2=True)

            work_low = DynamicCache(config=self.core.config)
            for ly in range(self.lower):
                work_low.update(self.low_cache.layers[ly].keys.clone(), self.low_cache.layers[ly].values.clone(), ly)
            work_mid = DynamicCache(config=self.core.config)
            for ly in range(self.lower, self.read_at):
                work_mid.update(self.pc_base.layers[ly].keys.clone(), self.pc_base.layers[ly].values.clone(), ly)
            work_up = DynamicCache(config=self.core.config)
            for ly in range(self.read_at, self.n_layers):
                work_up.update(self.p_up_base.layers[ly].keys.clone(), self.p_up_base.layers[ly].values.clone(), ly)

            dt_pos, comp_p0 = build_pccm_raw_positions(sel, P, self.C, self.H_full, work_len,
                                                       gap_cap=self.cfg.gap_cap, device=str(self.dev))
            with self.lm.disable_adapter():
                if sel:
                    idx_s = torch.tensor([x - P for x in sel], dtype=torch.long)
                    det = self.h6_arc_cpu[:, idx_s].to(device=self.dev, non_blocking=True)
                    raw_seg = torch.cat([det, raw_work], dim=1)
                    del det
                else:
                    raw_seg = raw_work
                h_mid = causal_layer_range(self.core, raw_seg, dt_pos, self.lower, self.read_at, cache=work_mid, chunk=self.cfg.sdpa_q_chunk)
                if self.read_at < self.n_layers:
                    out = causal_layer_range(self.core, h_mid, dt_pos, self.read_at, self.n_layers, cache=work_up, chunk=self.cfg.sdpa_q_chunk)
                else:
                    out = h_mid
                first_logits = self.base.lm_head(self.core.norm(out[:, -1:]))
                del h_mid, out, raw_seg, dt_pos

        return dict(
            sel=sel, diag=diag, low_cache=work_low, c_cache=work_mid, uc=work_up,
            first_logits=first_logits, low_prompt_len=new_S, low_native=False, comp_p0=comp_p0,
        )
