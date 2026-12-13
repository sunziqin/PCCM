# -*- coding: utf-8 -*-
"""
Core architecture-agnostic Transformer primitives for PCCM:
  - Self-contained `rotate_half`, `repeat_kv`, `native_linear`, `extract_dec_layers`
    (works seamlessly across Qwen2.5, Llama-3, and `transformers 4.x / 5.x`).
  - `LearnedGroupPool`: 4:1 attention-pooled concept compressor (`h_low -> c_bank`).
  - Exact block-local sliding-window lower layers (`streaming_sliding_window_sink4` +
    `streaming_sliding_window_sink4_incremental` + `lower_decode_layout`).
  - Floor-aligned 3-segment split (`compute_pccm_split`) & monotonic bounded-real RoPE
    (`build_pccm_raw_positions`, `build_span_positions_bounded`).
  - Memory-safe chunked causal layers (`causal_layer_step`, `causal_layer_range`),
    stateless training forward (`mid_layer_step`, `top_layer_step`, `pccm_full_forward_train`),
    and exact FP32 KL distillation (`self_distill_kl`).
"""
from typing import List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


# ==================== 1. ARCHITECTURE-AGNOSTIC TRANSFORMER HELPERS ====================
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    B, nkv, slen, hd = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(B, nkv, n_rep, slen, hd).reshape(B, nkv * n_rep, slen, hd)


def native_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Bypass PEFT LoRA wrapper when running raw tokens (Pinned / Readback / Working)."""
    base = getattr(module, "base_layer", None)
    return base(x) if base is not None else module(x)


def get_head_dim(core, layer) -> int:
    hd = getattr(layer.self_attn, "head_dim", None)
    if hd is not None:
        return int(hd)
    return int(core.config.hidden_size) // int(core.config.num_attention_heads)


def extract_dec_layers(core):
    """Unpack per-layer modules once for zero-overhead batched decode loops."""
    out = []
    for layer in core.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        out.append((
            layer.input_layernorm,
            layer.post_attention_layernorm,
            getattr(attn.q_proj, "base_layer", attn.q_proj),
            getattr(attn.k_proj, "base_layer", attn.k_proj),
            getattr(attn.v_proj, "base_layer", attn.v_proj),
            getattr(attn.o_proj, "base_layer", attn.o_proj),
            getattr(mlp.gate_proj, "base_layer", mlp.gate_proj),
            getattr(mlp.up_proj, "base_layer", mlp.up_proj),
            getattr(mlp.down_proj, "base_layer", mlp.down_proj),
            mlp.act_fn,
        ))
    return out


# ==================== 2. LEARNED 4:1 CONCEPT POOLING ====================
class LearnedGroupPool(nn.Module):
    """Attention-weighted 4:1 token-to-concept pooling (`[B, N, D] -> [B, N//r, D]`).
    Zero-initialized linear scorer starts at exact uniform mean pooling.
    """
    def __init__(self, width: int):
        super().__init__()
        self.score = nn.Linear(int(width), 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, h: torch.Tensor, valid: torch.Tensor, positions: torch.Tensor, ratio: int):
        if not isinstance(ratio, int) or isinstance(ratio, bool) or ratio < 1:
            raise ValueError("ratio must be a positive integer")
        if int(ratio) == 1:
            return h, valid, positions

        B, N, D = h.shape
        r = int(ratio)
        valid = valid.bool()
        pad = (-N) % r
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
            valid = F.pad(valid, (0, pad), value=False)
        positions_p = F.pad(positions, (0, pad), value=-1)
        M = h.shape[1]
        G = M // r

        hg = h.reshape(B, G, r, D)
        vg = valid.reshape(B, G, r)
        pg = positions_p.reshape(B, G, r)

        with torch.autocast(device_type=h.device.type, enabled=False):
            hs = hg.to(torch.float32)
            scores = self.score(hs).squeeze(-1)
            scores = scores.masked_fill(~vg, float("-inf"))
            empty = ~vg.any(dim=-1, keepdim=True)
            scores = torch.where(empty, torch.zeros_like(scores), scores)
            w = torch.softmax(scores, dim=-1)
            w = torch.where(vg, w, torch.zeros_like(w))
        w = w.to(hg.dtype)

        pooled = (w.unsqueeze(-1) * hg).sum(dim=2)
        gvalid = vg.any(dim=-1)
        last = pg.masked_fill(~vg, -1).max(dim=-1).values
        last = torch.where(gvalid, last, torch.zeros_like(last))
        pooled = torch.where(gvalid.unsqueeze(-1), pooled, torch.zeros_like(pooled)).contiguous()
        return pooled, gvalid, last


# ==================== 3. EXACT SLIDING-WINDOW LOWER LAYERS (COLD + INCREMENTAL + DECODE LAYOUT) ====================
def lower_block_origin(query, window: int = 1024, block: int = 512):
    """Left edge of training's block-local sliding-window K span."""
    return np.maximum(0, (query // block) * block - window + 1)


def lower_decode_layout(
    prompt_lens: Sequence[int],
    native_rows: Sequence[bool],
    n_steps: int,
    window: int = 1024,
    sink_k: int = 4,
    block: int = 512,
):
    """Exact per-row cache source indices, RoPE positions, and visibility masks for batched decode.
    Matches `streaming_sliding_window_sink4` at EVERY boundary (including S=1024, S=2051, cross-512).
    """
    lens = np.asarray(prompt_lens, dtype=np.int64)[:, None, None]
    native = np.asarray(native_rows, dtype=bool)[:, None, None]
    compact = ~native & (lens > window)
    cache_lens = np.where(compact, sink_k + window - 1, lens)
    max_cache = int(cache_lens.max())
    native_width = max((length + n_steps for length, dense in zip(prompt_lens, native_rows) if dense), default=0)
    width = max(native_width, window + sink_k if not all(native_rows) else 0)
    slots = np.arange(width, dtype=np.int64)[None, None, :]
    query = lens + np.arange(n_steps, dtype=np.int64)[None, :, None]
    origin = lower_block_origin(query, window, block)
    has_sink = ~native & (origin > 0)
    pos_base = np.where(has_sink, sink_k, 0)
    recent_start = np.maximum(0, query - window + 1)
    sink_slot = slots < sink_k
    absolute = np.where(native | sink_slot, slots, recent_start + slots - sink_k)
    valid = (absolute <= query) & (native | ~sink_slot | has_sink)
    key_pos = np.where(native | sink_slot, absolute, pos_base + absolute - origin)

    retained_index = np.where(compact, cache_lens + absolute - lens, absolute)
    retained_index = np.where(compact & sink_slot, slots, retained_index)
    source = np.where(
        absolute >= lens,
        max_cache + absolute - lens,
        max_cache - cache_lens + retained_index,
    )
    query_pos = query - np.where(native, 0, origin) + pos_base
    return (
        cache_lens[:, 0, 0].tolist(),
        np.where(valid, source, 0),
        np.where(valid, key_pos, 0),
        query_pos[:, :, 0],
        valid,
    )


def streaming_sliding_window_sink4(
    core,
    layer,
    h: torch.Tensor,
    window: int = 1024,
    sink_k: int = 4,
    kv_cache=None,
    layer_idx: int = 0,
    block: int = 512,
) -> torch.Tensor:
    """Cold block-local sliding-window lower layer with 4 attention sinks; caches unrotated K for exact decode."""
    B, S, D = h.shape
    attn = layer.self_attn
    num_heads = int(core.config.num_attention_heads)
    num_kv = int(core.config.num_key_value_heads)
    n_rep = num_heads // num_kv
    head_dim = get_head_dim(core, layer)
    eff_sink = min(sink_k, S)

    h_sink_norm = layer.input_layernorm(h[:, :eff_sink])
    k_sink_raw = attn.k_proj(h_sink_norm).view(B, eff_sink, num_kv, head_dim).transpose(1, 2)
    v_sink = attn.v_proj(h_sink_norm).view(B, eff_sink, num_kv, head_dim).transpose(1, 2)
    p_sink = torch.arange(eff_sink, dtype=torch.long, device=h.device)[None]
    cs, ss = core.rotary_emb(k_sink_raw, p_sink)
    k_sink = k_sink_raw * cs[:, None] + rotate_half(k_sink_raw) * ss[:, None]
    del h_sink_norm, p_sink, cs, ss

    out_h = torch.empty_like(h)
    for b0 in range(0, S, block):
        b1 = min(S, b0 + block)
        k0 = int(lower_block_origin(b0, window, block))
        k1 = b1
        span_len = k1 - k0
        q_off = b0 - k0
        use_prepend_sink = (k0 > 0 and eff_sink > 0)

        h_span = h[:, k0:k1]
        normed = layer.input_layernorm(h_span)
        pos_base = eff_sink if use_prepend_sink else 0
        local_pos = torch.arange(pos_base, pos_base + span_len, dtype=torch.long, device=h.device)[None]

        q = attn.q_proj(normed[:, q_off:]).view(B, b1 - b0, num_heads, head_dim).transpose(1, 2)
        k_raw = attn.k_proj(normed).view(B, span_len, num_kv, head_dim).transpose(1, 2)
        v_raw = attn.v_proj(normed).view(B, span_len, num_kv, head_dim).transpose(1, 2)
        del normed

        cos_q, sin_q = core.rotary_emb(q, local_pos[:, q_off:])
        cos_k, sin_k = core.rotary_emb(k_raw, local_pos)
        q = q * cos_q[:, None] + rotate_half(q) * sin_q[:, None]
        k_rot = k_raw * cos_k[:, None] + rotate_half(k_raw) * sin_k[:, None]
        del k_raw, cos_q, sin_q, cos_k, sin_k

        if kv_cache is not None and b1 == S:
            keep = S if S <= window else window - 1
            h_cache = layer.input_layernorm(h[:, S - keep :])
            kr = attn.k_proj(h_cache).view(B, keep, num_kv, head_dim).transpose(1, 2)
            vr = attn.v_proj(h_cache).view(B, keep, num_kv, head_dim).transpose(1, 2)
            if S > window:
                kr = torch.cat([k_sink_raw, kr], dim=2)
                vr = torch.cat([v_sink, vr], dim=2)
            kv_cache.update(kr.contiguous(), vr.contiguous(), layer_idx)
            del h_cache, kr, vr

        k_rep = repeat_kv(k_rot, n_rep)
        v_rep = repeat_kv(v_raw, n_rep)
        qi = torch.arange(b0, b1, device=h.device)[:, None]
        ki = torch.arange(k0, k1, device=h.device)[None, :]
        allow_recent = (ki <= qi) & (ki >= qi - window + 1)
        if use_prepend_sink:
            k_full = torch.cat([repeat_kv(k_sink, n_rep), k_rep], dim=2)
            v_full = torch.cat([repeat_kv(v_sink, n_rep), v_rep], dim=2)
            allow_sink = torch.ones((b1 - b0, eff_sink), dtype=torch.bool, device=h.device)
            am = torch.cat([allow_sink, allow_recent], dim=1)[None, None]
        else:
            k_full, v_full = k_rep, v_rep
            am = allow_recent[None, None]
        ao = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=am, is_causal=False)
        hm = h[:, b0:b1] + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, b1 - b0, D))
        out_h[:, b0:b1] = hm + layer.mlp(layer.post_attention_layernorm(hm))
        del k_rot, v_raw, k_rep, v_rep, k_full, v_full, am, ao, hm
    return out_h


@torch.inference_mode()
def streaming_sliding_window_sink4_incremental(
    core,
    layer,
    h_new: torch.Tensor,
    old_S: int,
    low_cache,
    layer_idx: int,
    window: int = 1024,
    sink_k: int = 4,
    block: int = 512,
) -> torch.Tensor:
    """Exact O(delta) incremental continuation of `streaming_sliding_window_sink4`."""
    B, delta, D = h_new.shape
    new_S = old_S + delta
    if old_S == 0:
        return streaming_sliding_window_sink4(
            core, layer, h_new, window=window, sink_k=sink_k,
            kv_cache=low_cache, layer_idx=layer_idx, block=block,
        )

    attn = layer.self_attn
    num_heads = int(core.config.num_attention_heads)
    num_kv = int(core.config.num_key_value_heads)
    n_rep = num_heads // num_kv
    head_dim = get_head_dim(core, layer)
    eff_sink = min(sink_k, new_S)

    prev_k = low_cache.layers[layer_idx].keys
    prev_v = low_cache.layers[layer_idx].values
    if old_S <= window:
        rec_start = 0
        old_rec_k, old_rec_v = prev_k, prev_v
        k_sink_raw = prev_k[:, :, : min(sink_k, old_S)]
        v_sink = prev_v[:, :, : min(sink_k, old_S)]
    else:
        rec_start = old_S - (window - 1)
        k_sink_raw = prev_k[:, :, :sink_k]
        v_sink = prev_v[:, :, :sink_k]
        old_rec_k = prev_k[:, :, sink_k:]
        old_rec_v = prev_v[:, :, sink_k:]

    normed_new = layer.input_layernorm(h_new)
    q_new_all = attn.q_proj(normed_new).view(B, delta, num_heads, head_dim).transpose(1, 2)
    k_new_raw = attn.k_proj(normed_new).view(B, delta, num_kv, head_dim).transpose(1, 2)
    v_new = attn.v_proj(normed_new).view(B, delta, num_kv, head_dim).transpose(1, 2)
    del normed_new

    rec_k = torch.cat([old_rec_k, k_new_raw], dim=2)
    rec_v = torch.cat([old_rec_v, v_new], dim=2)
    if old_S < sink_k:
        k_sink_raw = rec_k[:, :, :eff_sink].contiguous()
        v_sink = rec_v[:, :, :eff_sink].contiguous()

    p_sink = torch.arange(eff_sink, dtype=torch.long, device=h_new.device)[None]
    cs, ss = core.rotary_emb(k_sink_raw, p_sink)
    k_sink_rot = k_sink_raw * cs[:, None] + rotate_half(k_sink_raw) * ss[:, None]
    del p_sink, cs, ss

    out_h = torch.empty_like(h_new)
    q0 = old_S
    while q0 < new_S:
        b0 = (q0 // block) * block
        q1 = min(new_S, b0 + block)
        k0 = int(lower_block_origin(b0, window, block))
        use_prepend_sink = (k0 > 0 and eff_sink > 0)
        pos_base = eff_sink if use_prepend_sink else 0

        vis_start = max(k0, q0 - window + 1)
        assert vis_start >= rec_start, f"Incremental cache underflow: vis_start={vis_start} < rec_start={rec_start}"

        k_sub_raw = rec_k[:, :, vis_start - rec_start : q1 - rec_start]
        v_sub = rec_v[:, :, vis_start - rec_start : q1 - rec_start]
        q_sub = q_new_all[:, :, q0 - old_S : q1 - old_S]

        pos_k = torch.arange(pos_base + (vis_start - k0), pos_base + (q1 - k0), dtype=torch.long, device=h_new.device)[None]
        pos_q = torch.arange(pos_base + (q0 - k0), pos_base + (q1 - k0), dtype=torch.long, device=h_new.device)[None]
        ck, sk = core.rotary_emb(k_sub_raw, pos_k)
        cq, sq = core.rotary_emb(q_sub, pos_q)
        k_sub_rot = k_sub_raw * ck[:, None] + rotate_half(k_sub_raw) * sk[:, None]
        q_sub_rot = q_sub * cq[:, None] + rotate_half(q_sub) * sq[:, None]
        del ck, sk, cq, sq, pos_k, pos_q

        k_rep = repeat_kv(k_sub_rot, n_rep)
        v_rep = repeat_kv(v_sub, n_rep)
        qi = torch.arange(q0, q1, device=h_new.device)[:, None]
        ki = torch.arange(vis_start, q1, device=h_new.device)[None, :]
        allow_recent = (ki <= qi) & (ki >= qi - window + 1)
        if use_prepend_sink:
            k_full = torch.cat([repeat_kv(k_sink_rot, n_rep), k_rep], dim=2)
            v_full = torch.cat([repeat_kv(v_sink, n_rep), v_rep], dim=2)
            allow_sink = torch.ones((q1 - q0, eff_sink), dtype=torch.bool, device=h_new.device)
            am = torch.cat([allow_sink, allow_recent], dim=1)[None, None]
        else:
            k_full, v_full = k_rep, v_rep
            am = allow_recent[None, None]

        ao = F.scaled_dot_product_attention(q_sub_rot, k_full, v_full, attn_mask=am, is_causal=False)
        hm = h_new[:, q0 - old_S : q1 - old_S] + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, q1 - q0, D))
        out_h[:, q0 - old_S : q1 - old_S] = hm + layer.mlp(layer.post_attention_layernorm(hm))
        del k_sub_rot, q_sub_rot, k_rep, v_rep, k_full, v_full, am, ao, hm
        q0 = q1

    if new_S <= window:
        low_cache.layers[layer_idx].keys = rec_k.contiguous()
        low_cache.layers[layer_idx].values = rec_v.contiguous()
    else:
        low_cache.layers[layer_idx].keys = torch.cat([k_sink_raw, rec_k[:, :, -(window - 1) :]], dim=2).contiguous()
        low_cache.layers[layer_idx].values = torch.cat([v_sink, rec_v[:, :, -(window - 1) :]], dim=2).contiguous()
    del q_new_all, k_new_raw, v_new, rec_k, rec_v, k_sink_rot
    return out_h


# ==================== 4. THREE-SEGMENT SPLIT & MONOTONIC BOUNDED-REAL ROPE ====================
def compute_pccm_split(S: int, pref_tok: int, tail_len: int = 512, ratio: int = 4) -> Tuple[int, int, int]:
    """Strict floor full-block split:
      - Pinned : `[0 .. P)`
      - Archive: `[P .. H_full)` where `(H_full - P) == C * ratio`
      - Working: `[H_full .. S)` (length in `[tail_len, tail_len + ratio - 1]` when `C > 0`)
    Explicitly guarantees `S <= P + tail_len => C == 0, H_full == P` (never negative C!).
    """
    S_i = int(S)
    P = min(int(pref_tok), S_i)
    if S_i <= P + int(tail_len):
        return P, 0, P
    H_raw = S_i - int(tail_len)
    C = (H_raw - P) // int(ratio)
    if C <= 0:
        return P, 0, P
    H_full = P + C * int(ratio)
    return P, C, H_full


def build_pccm_raw_positions(
    sel: Sequence[int],
    P: int,
    C: int,
    H_full: int,
    work_len: int,
    gap_cap: int = 64,
    device: str = "cuda",
) -> Tuple[torch.Tensor, int]:
    """Unified monotonic bounded-real RoPE positions for `[sel, Working]` across Stage 2 and Stage 3."""
    if C == 0:
        pos_list = list(range(P, P + work_len))
        return torch.tensor([pos_list], dtype=torch.long, device=device), P + work_len

    pos_list: List[int] = []
    if sel:
        cur_p = P + C + gap_cap
        prev = int(sel[0])
        pos_list.append(cur_p)
        cur_p += 1
        for x in sel[1:]:
            xi = int(x)
            real_gap = xi - prev - 1
            if real_gap > 0:
                cur_p += min(real_gap, gap_cap)
            pos_list.append(cur_p)
            cur_p += 1
            prev = xi
        tail_gap = H_full - prev - 1
        if tail_gap > 0:
            cur_p += min(tail_gap, gap_cap)
    else:
        cur_p = P + C
    pos_list.extend(range(cur_p, cur_p + work_len))
    return torch.tensor([pos_list], dtype=torch.long, device=device), cur_p + work_len


def build_span_positions_bounded(
    spans: Sequence[Tuple[int, int]],
    base_pos: int,
    gap_cap: int = 64,
    device: str = "cuda",
) -> Tuple[torch.Tensor, int]:
    """Monotonic bounded-real RoPE positions for contiguous half-open `(a, b)` spans appended after `base_pos`.
    Unified with `build_pccm_raw_positions`: missing token count `real_gap = max(0, a - prev_end)` adds
    `min(gap_cap, real_gap)` extra position offset so gaps are strictly consistent and monotonic.
    """
    pos_list = []
    cur = int(base_pos)
    prev_end = None
    for a, b in spans:
        if prev_end is not None:
            real_gap = max(0, int(a) - int(prev_end))
            cur = cur + min(int(gap_cap), real_gap)
        L = int(b) - int(a)
        pos_list.append(torch.arange(cur, cur + L, dtype=torch.long, device=device))
        cur = cur + L
        prev_end = int(b)
    if not pos_list:
        return torch.empty(0, dtype=torch.long, device=device), cur
    return torch.cat(pos_list, dim=0), cur


# ==================== 5. CHUNKED CAUSAL LAYERS & STATELESS TRAINING FORWARD ====================
def causal_layer_step(
    core,
    layer,
    h: torch.Tensor,
    pos: torch.Tensor,
    cache=None,
    layer_idx: int = 0,
    chunk: int = 256,
) -> torch.Tensor:
    """Exact causal attention layer with `chunk`-sized query tiling (keeps 128K VRAM < 9 GiB)."""
    B, L, D = h.shape
    attn = layer.self_attn
    nq = int(core.config.num_attention_heads)
    nkv = int(core.config.num_key_value_heads)
    n_rep = nq // nkv
    hd = get_head_dim(core, layer)

    res = h
    nt = layer.input_layernorm(h)
    q = attn.q_proj(nt).view(B, L, nq, hd).transpose(1, 2)
    k = attn.k_proj(nt).view(B, L, nkv, hd).transpose(1, 2)
    v = attn.v_proj(nt).view(B, L, nkv, hd).transpose(1, 2)
    del nt

    cos, sin = core.rotary_emb(q, pos.long())
    q = q * cos[:, None] + rotate_half(q) * sin[:, None]
    k = k * cos[:, None] + rotate_half(k) * sin[:, None]
    del cos, sin

    if cache is not None:
        k_cat, v_cat = cache.update(k, v, layer_idx)
        past_len = k_cat.shape[2] - L
    else:
        k_cat, v_cat = k, v
        past_len = 0

    k_rep = repeat_kv(k_cat, n_rep)
    v_rep = repeat_kv(v_cat, n_rep)
    if past_len == 0 and L <= chunk:
        ao = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
    else:
        ao_chunks = []
        for q0 in range(0, L, chunk):
            q1 = min(L, q0 + chunk)
            k1 = past_len + q1
            qi = torch.arange(past_len + q0, past_len + q1, device=h.device)[:, None]
            ki = torch.arange(k1, device=h.device)[None, :]
            ao_chunks.append(F.scaled_dot_product_attention(
                q[:, :, q0:q1], k_rep[:, :, :k1], v_rep[:, :, :k1],
                attn_mask=(ki <= qi)[None, None], is_causal=False,
            ))
        ao = torch.cat(ao_chunks, dim=2)
        del ao_chunks
    del q, k, v, k_rep, v_rep
    hm = res + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, L, D))
    del ao
    return hm + layer.mlp(layer.post_attention_layernorm(hm))


def causal_layer_range(core, h: torch.Tensor, pos: torch.Tensor, start_ly: int, end_ly: int, cache=None, chunk: int = 256) -> torch.Tensor:
    for ly in range(start_ly, end_ly):
        h = causal_layer_step(core, core.layers[ly], h, pos, cache=cache, layer_idx=ly, chunk=chunk)
    return h


def mid_layer_step(
    core,
    layer,
    h_p: torch.Tensor,
    h_c: torch.Tensor,
    h_r: torch.Tensor,
    pos_p: torch.Tensor,
    pos_c: torch.Tensor,
    pos_r: torch.Tensor,
    chunk: int = 512,
):
    """Stateless Stage-2 training layer: Pinned (native) + Concept Directory (LoRA) + Raw (native)."""
    attn = layer.self_attn
    mlp = layer.mlp
    nq = int(core.config.num_attention_heads)
    nkv = int(core.config.num_key_value_heads)
    n_rep = nq // nkv
    hd = get_head_dim(core, layer)
    P, C, L = h_p.shape[1], h_c.shape[1], h_r.shape[1]

    # Pinned (strictly frozen native weights)
    np_ = layer.input_layernorm(h_p)
    qp = native_linear(attn.q_proj, np_).view(1, P, nq, hd).transpose(1, 2)
    kp = native_linear(attn.k_proj, np_).view(1, P, nkv, hd).transpose(1, 2)
    vp = native_linear(attn.v_proj, np_).view(1, P, nkv, hd).transpose(1, 2)
    cp_, sp_ = core.rotary_emb(qp, pos_p)
    qp = qp * cp_[:, None] + rotate_half(qp) * sp_[:, None]
    kp = kp * cp_[:, None] + rotate_half(kp) * sp_[:, None]
    ao_p = F.scaled_dot_product_attention(qp, repeat_kv(kp, n_rep), repeat_kv(vp, n_rep), is_causal=True)
    hm_p = h_p + native_linear(attn.o_proj, ao_p.transpose(1, 2).contiguous().view(1, P, -1))
    mp = layer.post_attention_layernorm(hm_p)
    h_p_out = hm_p + native_linear(mlp.down_proj, mlp.act_fn(native_linear(mlp.gate_proj, mp)) * native_linear(mlp.up_proj, mp))

    # Concept directory `c_bank` (ONLY segment carrying Concept-LoRA!)
    nc = layer.input_layernorm(h_c)
    qc = attn.q_proj(nc).view(1, C, nq, hd).transpose(1, 2)
    kc = attn.k_proj(nc).view(1, C, nkv, hd).transpose(1, 2)
    vc = attn.v_proj(nc).view(1, C, nkv, hd).transpose(1, 2)
    cc, sc = core.rotary_emb(qc, pos_c)
    qc = qc * cc[:, None] + rotate_half(qc) * sc[:, None]
    kc = kc * cc[:, None] + rotate_half(kc) * sc[:, None]
    k_pc = repeat_kv(torch.cat([kp, kc], dim=2), n_rep)
    v_pc = repeat_kv(torch.cat([vp, vc], dim=2), n_rep)
    q_ci = torch.arange(P, P + C, device=h_c.device)[:, None]
    k_ci = torch.arange(P + C, device=h_c.device)[None, :]
    ao_c = F.scaled_dot_product_attention(qc, k_pc, v_pc, attn_mask=(k_ci <= q_ci)[None, None], is_causal=False)
    hm_c = h_c + attn.o_proj(ao_c.transpose(1, 2).contiguous().view(1, C, -1))
    h_c_out = hm_c + mlp(layer.post_attention_layernorm(hm_c))

    # Raw readback + Working (strictly frozen native weights)
    nr = layer.input_layernorm(h_r)
    qr = native_linear(attn.q_proj, nr).view(1, L, nq, hd).transpose(1, 2)
    kr = native_linear(attn.k_proj, nr).view(1, L, nkv, hd).transpose(1, 2)
    vr = native_linear(attn.v_proj, nr).view(1, L, nkv, hd).transpose(1, 2)
    cr, sr = core.rotary_emb(qr, pos_r)
    qr = qr * cr[:, None] + rotate_half(qr) * sr[:, None]
    kr = kr * cr[:, None] + rotate_half(kr) * sr[:, None]
    k_all = repeat_kv(torch.cat([kp, kc, kr], dim=2), n_rep)
    v_all = repeat_kv(torch.cat([vp, vc, vr], dim=2), n_rep)

    PC = P + C
    chunks = []
    for q0 in range(0, L, chunk):
        q1 = min(L, q0 + chunk)
        k1 = PC + q1
        qi = torch.arange(PC + q0, PC + q1, device=h_r.device)[:, None]
        ki = torch.arange(k1, device=h_r.device)[None, :]
        chunks.append(F.scaled_dot_product_attention(
            qr[:, :, q0:q1], k_all[:, :, :k1], v_all[:, :, :k1],
            attn_mask=(ki <= qi)[None, None], is_causal=False,
        ))
    ao_r = torch.cat(chunks, dim=2)
    hm_r = h_r + native_linear(attn.o_proj, ao_r.transpose(1, 2).contiguous().view(1, L, -1))
    mr = layer.post_attention_layernorm(hm_r)
    h_r_out = hm_r + native_linear(mlp.down_proj, mlp.act_fn(native_linear(mlp.gate_proj, mr)) * native_linear(mlp.up_proj, mr))
    return h_p_out, h_c_out, h_r_out


def top_layer_step(core, layer, h_pr: torch.Tensor, pos_pr: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Stateless Stage-3 top layer (100% frozen native, ZERO Concept-LoRA, ZERO directory KV)."""
    attn = layer.self_attn
    mlp = layer.mlp
    nq = int(core.config.num_attention_heads)
    nkv = int(core.config.num_key_value_heads)
    n_rep = nq // nkv
    hd = get_head_dim(core, layer)
    N = h_pr.shape[1]

    nt = layer.input_layernorm(h_pr)
    q = native_linear(attn.q_proj, nt).view(1, N, nq, hd).transpose(1, 2)
    k = native_linear(attn.k_proj, nt).view(1, N, nkv, hd).transpose(1, 2)
    v = native_linear(attn.v_proj, nt).view(1, N, nkv, hd).transpose(1, 2)
    c_, s_ = core.rotary_emb(q, pos_pr)
    q = q * c_[:, None] + rotate_half(q) * s_[:, None]
    k = k * c_[:, None] + rotate_half(k) * s_[:, None]
    k_all = repeat_kv(k, n_rep)
    v_all = repeat_kv(v, n_rep)
    if N <= chunk:
        ao = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
    else:
        chunks = []
        for q0 in range(0, N, chunk):
            q1 = min(N, q0 + chunk)
            qi = torch.arange(q0, q1, device=h_pr.device)[:, None]
            ki = torch.arange(q1, device=h_pr.device)[None, :]
            chunks.append(F.scaled_dot_product_attention(
                q[:, :, q0:q1], k_all[:, :, :q1], v_all[:, :, :q1],
                attn_mask=(ki <= qi)[None, None], is_causal=False,
            ))
        ao = torch.cat(chunks, dim=2)
    hm = h_pr + native_linear(attn.o_proj, ao.transpose(1, 2).contiguous().view(1, N, -1))
    mr = layer.post_attention_layernorm(hm)
    return hm + native_linear(mlp.down_proj, mlp.act_fn(native_linear(mlp.gate_proj, mr)) * native_linear(mlp.up_proj, mr))


def pccm_full_forward_train(
    core,
    h_p: torch.Tensor,
    h_c: torch.Tensor,
    h_r: torch.Tensor,
    pos_p: torch.Tensor,
    pos_c: torch.Tensor,
    pos_r: torch.Tensor,
    lower_layers: int,
    read_at: int,
    checkpoint: bool = True,
) -> torch.Tensor:
    """Supports BOTH `decoupled` (`read_at < N`) and `full_dir` (`read_at == N`) identically."""
    n_layers = len(core.layers)
    for ly in range(lower_layers, read_at):
        layer = core.layers[ly]
        if checkpoint and torch.is_grad_enabled():
            h_p, h_c, h_r = grad_ckpt(
                lambda hp_, hc_, hr_, l_=layer: mid_layer_step(core, l_, hp_, hc_, hr_, pos_p, pos_c, pos_r),
                h_p, h_c, h_r, use_reentrant=False,
            )
        else:
            h_p, h_c, h_r = mid_layer_step(core, layer, h_p, h_c, h_r, pos_p, pos_c, pos_r)

    if read_at >= n_layers:
        del h_c
        return h_r

    P = h_p.shape[1]
    h_pr = torch.cat([h_p, h_r], dim=1)
    pos_pr = torch.cat([pos_p, pos_r], dim=1)
    del h_c
    for ly in range(read_at, n_layers):
        layer = core.layers[ly]
        if checkpoint and torch.is_grad_enabled():
            h_pr = grad_ckpt(
                lambda x_, l_=layer: top_layer_step(core, l_, x_, pos_pr),
                h_pr, use_reentrant=False,
            )
        else:
            h_pr = top_layer_step(core, layer, h_pr, pos_pr)
    return h_pr[:, P:]


def self_distill_kl(student_p: torch.Tensor, teacher_p: torch.Tensor, gamma: float = 0.7) -> torch.Tensor:
    """Exact FP32 KL(T^gamma_norm || S_norm) between two closed probability distributions over `[0 .. C)`."""
    with torch.autocast(device_type=student_p.device.type, enabled=False):
        s = student_p.float().clamp_min(1e-8)
        s = s / s.sum().clamp_min(1e-8)
        t = teacher_p.float().clamp_min(1e-8)
        t = t.pow(float(gamma))
        t = t / t.sum().clamp_min(1e-8)
        return (t * (t.log() - s.log())).sum()
