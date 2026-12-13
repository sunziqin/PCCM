# -*- coding: utf-8 -*-
"""
Clean, Architecture-Agnostic PCCM Trainer (`pccm/train.py`):
Supports Qwen2.5-3B (36L -> 6/24/36), Qwen2.5-7B (28L -> 5/19/28), Llama-3.1-8B (32L -> 5/21/32),
multi-seed runs (`--seed`), single-variable ablations (`--arch-mode {decoupled, full_dir}`),
pre-training gate verification (`--gates-only`), and 2-step smoke runs (`--smoke`).

All 8 automated GPU invariance gates (`verify_all_8_pccm_gates`) MUST pass before training starts.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
import traceback
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from .config import PCCMConfig, resolve_pccm_paths
from .data import (
    DEFAULT_SEED,
    build_dev_prose_pool,
    build_mk_niah_suite,
    build_open_general_chatml_corpus,
    build_raw_unlabeled_corpus,
    build_short_open_instructions,
    format_chat_ids,
    format_chat_sample,
    sample_doc_slice,
    sample_local_chat_negative,
    sample_local_raw_negative,
    sample_sparse_span_positive,
)
from .gates import verify_all_8_pccm_gates
from .layers import (
    LearnedGroupPool,
    build_pccm_raw_positions,
    compute_pccm_split,
    get_head_dim,
    pccm_full_forward_train,
    repeat_kv,
    rotate_half,
    self_distill_kl,
    streaming_sliding_window_sink4,
    streaming_sliding_window_sink4_incremental,
)
from .router import ProfileGatedRouter, causal_kl_to_y_read, extract_dual_route_probs_train, teacher_peak_to_y_read
from .selector import pick_coalesced_pages


def atomic_json(path: Path, obj: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, rec: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def log_event(root: Path, rec: Dict):
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    append_jsonl(root / "train.log.jsonl", rec)


def load_base_model_bf16(model_path: Path):
    """Load base CausalLM directly into BF16 on CUDA (cleanly compatible with transformers 4.x / 5.x)."""
    kwargs = dict(dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True)
    try:
        lm = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
    except TypeError:
        kwargs.pop("dtype")
        kwargs["torch_dtype"] = torch.bfloat16
        lm = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    lm.config.use_cache = False
    return lm


def attach_pccm_modules(base_lm, cfg: PCCMConfig, seed: int):
    """Attach Concept-LoRA (strictly on `[lower .. read_at)`), `LearnedGroupPool`, and `ProfileGatedRouter`."""
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(cfg.lower_layers, cfg.read_at)),
    )
    lm = get_peft_model(base_lm, lora_cfg)
    lm.eval()  # Keeps LoRA dropout disabled deterministically (matches audited v1/v2.2 recipe!)
    core = lm.get_base_model().model
    dev = next(core.parameters()).device
    width = int(core.config.hidden_size)
    n_heads_1ch = len(cfg.route_layers) * int(core.config.num_attention_heads)

    # Identical pool/router init RNG across `decoupled` vs `full_dir` ablations for the same seed
    torch.manual_seed(seed + 100)
    torch.cuda.manual_seed_all(seed + 100)
    pool = LearnedGroupPool(width).to(dev).float()
    router = ProfileGatedRouter(n_heads=n_heads_1ch * 2, gate_dim=cfg.gate_dim).to(dev).float()
    return lm, pool, router


def load_pccm_checkpoint(ckpt_path: Path, model_path: Optional[Path] = None):
    """Load any saved PCCM checkpoint cleanly into `(lm, pool, router, cfg, meta)`."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = PCCMConfig.from_dict(ck["cfg"])
    m_path = Path(model_path) if model_path is not None else Path(ck["model_path"])
    base_lm = load_base_model_bf16(m_path)
    lm, pool, router = attach_pccm_modules(base_lm, cfg, seed=int(ck.get("seed", DEFAULT_SEED)))
    # Load trainable Concept-LoRA weights
    named_p = dict(lm.named_parameters())
    for k, v in ck["concept_lora"].items():
        assert k in named_p, f"Missing LoRA param in model: {k}"
        named_p[k].data.copy_(v.to(named_p[k].device, dtype=named_p[k].dtype))
    pool.load_state_dict(ck["pool"])
    router.load_state_dict(ck["router"])
    lm.eval(); pool.eval(); router.eval()
    return lm, pool, router, cfg, ck


# ==================== 1. ONLINE NATIVE TEACHER (EXACT FP32 CAUSAL ARCHIVE MASS) ====================
@torch.no_grad()
def online_native_teacher_pccm(lm, p_ids, a_ids, pref_tok: int, cfg: PCCMConfig):
    """Exact frozen native teacher over `p_ids + a_ids[:-1]`:
      - Computes full-vocab FP32 softmax -> BF16 `teacher_probs` for answer tokens.
      - Computes exact FP32 causal softmax over ALL causal keys, averages across `cfg.teacher_layers`
        and attention heads, slices `[P : H_full)` and sums in `[A, C, ratio]` blocks.
      - Aggregates `teacher_c` via audited v1/v2.2 `max-union` (`>= 0.08`) or top-8 fallback (`>= 0.05`).
      - Returns `max_hmass_32` and `max_peak_32` for two-regime `y_read` calibration.
    """
    base = lm.get_base_model()
    core = base.model
    dev = next(core.parameters()).device
    n_layers = len(core.layers)
    nq = int(core.config.num_attention_heads)
    nkv = int(core.config.num_key_value_heads)
    n_rep = nq // nkv
    hd = get_head_dim(core, core.layers[0])
    t_layers = set(cfg.teacher_layers)

    S, A = len(p_ids), len(a_ids)
    P, C, H_full = compute_pccm_split(S, pref_tok, cfg.tail_len, cfg.ratio)
    arc_len = H_full - P

    full_in = list(p_ids) + list(a_ids[:-1])
    ids = torch.tensor([full_in], dtype=torch.long, device=dev)
    cache = DynamicCache(config=core.config)

    with lm.disable_adapter(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        pre_end = S - 1
        for pos0 in range(0, pre_end, 1024):
            pos1 = min(pre_end, pos0 + 1024)
            c_pos = torch.arange(pos0, pos1, dtype=torch.long, device=dev)[None]
            out = core(input_ids=ids[:, pos0:pos1], position_ids=c_pos, past_key_values=cache, use_cache=True)
            del out

        dh = core.embed_tokens(ids[:, pre_end:])
        q_pos = torch.arange(pre_end, pre_end + A, dtype=torch.long, device=dev)[None]
        attn_arc_acc = torch.zeros((A, arc_len), device=dev, dtype=torch.float32) if arc_len > 0 else None

        for ly in range(n_layers):
            layer = core.layers[ly]
            attn = layer.self_attn
            res = dh
            nt = layer.input_layernorm(dh)
            q = attn.q_proj(nt).view(1, A, nq, hd).transpose(1, 2)
            k = attn.k_proj(nt).view(1, A, nkv, hd).transpose(1, 2)
            v = attn.v_proj(nt).view(1, A, nkv, hd).transpose(1, 2)
            cq, sq = core.rotary_emb(q, q_pos)
            q = q * cq[:, None] + rotate_half(q) * sq[:, None]
            k = k * cq[:, None] + rotate_half(k) * sq[:, None]
            k_full, v_full = cache.update(k, v, ly)
            k_rep = repeat_kv(k_full, n_rep)
            v_rep = repeat_kv(v_full, n_rep)
            tot_k = k_rep.shape[2]
            q_i = torch.arange(pre_end, pre_end + A, device=dev)[:, None]
            k_i = torch.arange(tot_k, device=dev)[None, :]

            if ly in t_layers and arc_len > 0:
                with torch.autocast(dev.type, enabled=False):
                    sc = torch.matmul(q[0].float(), k_rep[0].float().transpose(-2, -1)) / math.sqrt(float(hd))
                    sc = sc.masked_fill((k_i > q_i)[None, :, :], -1e9)
                    pr = torch.softmax(sc, dim=-1).mean(dim=0)[:, P:H_full]
                    attn_arc_acc += pr
                    del sc, pr

            ao = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=(k_i <= q_i)[None, None], is_causal=False)
            hm = res + attn.o_proj(ao.transpose(1, 2).contiguous().view(1, A, -1))
            dh = hm + layer.mlp(layer.post_attention_layernorm(hm))

        teacher_probs = torch.softmax(base.lm_head(core.norm(dh))[0].float(), dim=-1).to(torch.bfloat16)
        del cache, dh, ids

    if arc_len > 0:
        attn_arc_acc /= float(len(t_layers))
        attn_c = attn_arc_acc.view(A, C, cfg.ratio).sum(dim=2)
        hmass = attn_c.sum(dim=1)
        max_hm = float(hmass.max())
        max_hm_32 = float(hmass[: min(32, A)].max())
        mean_hm = float(hmass.mean())
        # Peak concept concentration in first 32 answer tokens (captures sharp sparse hits too!)
        max_c_32 = float(attn_c[: min(32, A)].max())
        long_mask = hmass >= 0.08
        n_long = int(long_mask.sum())
        if n_long >= 2:
            tc = (attn_c[long_mask] * hmass[long_mask, None]).max(dim=0).values
            s_tc = float(tc.sum())
            teacher_c = (tc / s_tc) if s_tc > 1e-8 else None
        elif max_hm >= 0.05 or max_c_32 >= float(cfg.gate_peak_lo) * 1.5:
            # Also extract `teacher_c` on sharp sparse single-span hits (`max_c_32 >= 0.012`)
            top_k = min(8, A)
            ti = torch.topk(hmass, top_k).indices
            tc = (attn_c[ti] * hmass[ti, None]).max(dim=0).values
            s_tc = float(tc.sum())
            teacher_c = (tc / s_tc) if s_tc > 1e-8 else None
        else:
            teacher_c = None
        del attn_arc_acc, attn_c
        diag = dict(
            max_hmass=round(max_hm, 4),
            max_hmass_32=round(max_hm_32, 4),
            mean_hmass=round(mean_hm, 4),
            max_c_32=round(max_c_32, 5),
            n_long=n_long,
        )
    else:
        teacher_c = None
        diag = dict(max_hmass=0.0, max_hmass_32=0.0, mean_hmass=0.0, max_c_32=0.0, n_long=0)
    return teacher_probs, teacher_c, diag


@torch.no_grad()
def compute_causal_archive_drop_kl(
    lm, p_ids, a_ids, pref_tok: int, t_probs_full: torch.Tensor, cfg: PCCMConfig
) -> Dict[str, float]:
    """Sink-immune Causal Counterfactual Archive-Drop KL (~15ms on ~550 local tokens):
    Measures `D_KL(P_native(full) || P_native(Pinned + Working))` over the first `<= 32` answer tokens.
    Interior attention sinks absorb 6-11% attention mass with ~0.03 causal KL, whereas genuine diffuse
    or sparse retrieval causes `0.5 - 14.0` nats causal KL drop!
    """
    a_use = list(a_ids[:32])
    S, A = len(p_ids), len(a_use)
    if A == 0:
        return dict(mean_kl=0.0, top4_kl=0.0, max_kl=0.0)
    P, _, H_full = compute_pccm_split(S, pref_tok, cfg.tail_len, cfg.ratio)
    local_p = list(p_ids[:P]) + list(p_ids[H_full:])
    local_in = local_p + a_use[:-1]
    dev = next(lm.parameters()).device
    ids_loc = torch.tensor([local_in], dtype=torch.long, device=dev)
    with lm.disable_adapter(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        out_loc = lm(input_ids=ids_loc, use_cache=False)
        logits_loc = out_loc.logits[0, len(local_p) - 1 : len(local_p) - 1 + A].float()
    log_p_loc = F.log_softmax(logits_loc, dim=-1)
    p_full = t_probs_full[:A].float().clamp_min(1e-8)
    kl_tok = (p_full * (p_full.log() - log_p_loc)).sum(dim=-1).clamp_min(0.0)
    k4 = min(4, A)
    return dict(
        mean_kl=round(float(kl_tok.mean().item()), 4),
        top4_kl=round(float(kl_tok.topk(k4).values.mean().item()), 4),
        max_kl=round(float(kl_tok.max().item()), 4),
    )


# ==================== 2. SHARED TWO-PASS TRAINING ROUTE HELPER (USED BY BOTH TRAIN & GATE 2) ====================
def route_two_pass_pccm_train(
    core,
    pool,
    router: ProfileGatedRouter,
    raw_pref: torch.Tensor,
    raw_arc: torch.Tensor,
    raw_work: torch.Tensor,
    P: int,
    C: int,
    H_full: int,
    cfg: PCCMConfig,
    budget_target: int = 1024,
    do_pass2: bool = True,
    t_c: Optional[torch.Tensor] = None,
    y_read: Optional[float] = None,
    gate_weight: float = 1.0,
    use_teacher_win: bool = False,
    accum: int = 2,
    do_backward: bool = False,
    checkpoint: bool = True,
):
    """Single source of truth for Stage 1 + Stage 2 routing & calibrated NO_READ gate loss."""
    dev = raw_work.device
    work_len = raw_work.shape[1]
    arc_valid = torch.ones((1, H_full - P), dtype=torch.bool, device=dev)
    arc_dummy_pos = torch.arange(H_full - P, dtype=torch.long, device=dev)[None]
    pos_p = torch.arange(P, dtype=torch.long, device=dev)[None]
    pos_c = torch.arange(P, P + C, dtype=torch.long, device=dev)[None]
    has_kl = (t_c is not None) and do_backward
    has_gate = (y_read is not None) and do_backward
    t_c_np = t_c.float().cpu().numpy() if (t_c is not None) else None

    kl1_val, gate_val, w1_2h = 0.0, 0.0, 0.0
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        concepts, _, _ = pool(raw_arc, arc_valid, arc_dummy_pos, cfg.ratio)
        pos_w, _ = build_pccm_raw_positions([], P, C, H_full, work_len, gap_cap=cfg.gap_cap, device=str(dev))
        cp1, hw1, p_read_logit1, p_read1, _ = extract_dual_route_probs_train(
            core, router, raw_pref, concepts, raw_work, pos_p, pos_c, pos_w, cfg, checkpoint=checkpoint,
        )
        loss1 = None
        if has_kl:
            kl1 = self_distill_kl(cp1, t_c, cfg.teacher_gamma)
            kl1_val = float(kl1.detach())
            loss1 = (0.5 * kl1) / float(accum)
        if has_gate:
            y_t = torch.tensor(float(y_read), device=p_read_logit1.device, dtype=torch.float32)
            l_gate = F.binary_cross_entropy_with_logits(p_read_logit1.float(), y_t)
            gate_val = float(l_gate.detach())
            g_term = (float(gate_weight) * l_gate) / float(accum)
            loss1 = g_term if loss1 is None else (loss1 + g_term)
        if loss1 is not None:
            assert torch.isfinite(loss1)
            loss1.backward()
            del loss1
        w1_2h = float(hw1[router.half :].detach().sum())
        p_read1_val = float(p_read1.detach().item())
        cp1_np = cp1.detach().float().cpu().numpy()
        cp1_np = cp1_np / max(float(cp1_np.sum()), 1e-8)
    del concepts, cp1, hw1, p_read_logit1, p_read1

    kl2_val = 0.0
    cp2_np = None
    sel_all = []
    eff_btgt = 0 if (do_backward and t_c is None) else int(budget_target)
    if eff_btgt > 0:
        src_p1 = t_c_np if (use_teacher_win and t_c_np is not None) else cp1_np
        seed_b = max(256, eff_btgt // 2) if do_pass2 else eff_btgt
        seed_p1, _, _ = pick_coalesced_pages(
            src_p1, P, H_full, page_size=cfg.page_size, max_budget=seed_b,
            snr_mult=cfg.snr_mult, coalesce_pages=cfg.coalesce_pages, ratio=cfg.ratio,
        )
        if do_pass2 and seed_p1:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                concepts, _, _ = pool(raw_arc, arc_valid, arc_dummy_pos, cfg.ratio)
                details1 = raw_arc[0, torch.tensor([x - P for x in seed_p1], dtype=torch.long, device=dev)][None]
                seg2 = torch.cat([details1, raw_work], dim=1)
                s2_pos, _ = build_pccm_raw_positions(seed_p1, P, C, H_full, work_len, gap_cap=cfg.gap_cap, device=str(dev))
                cp2, _, _, _, _ = extract_dual_route_probs_train(
                    core, router, raw_pref, concepts, seg2, pos_p, pos_c, s2_pos, cfg, checkpoint=checkpoint,
                )
                if has_kl:
                    covered_c = {(t - P) // cfg.ratio for t in seed_p1}
                    rem_mask = torch.ones(C, device=dev, dtype=torch.float32)
                    for ci in covered_c:
                        if 0 <= ci < C:
                            rem_mask[ci] = 0.0
                    t_rem = t_c * rem_mask
                    rem_mass = float(t_rem.sum())
                    if rem_mass > 0.12:
                        t_rem_n = t_rem / rem_mass
                        cp2_rem = (cp2 * rem_mask).clamp_min(1e-8)
                        cp2_rem = cp2_rem / cp2_rem.sum().clamp_min(1e-8)
                        kl2 = self_distill_kl(cp2_rem, t_rem_n, cfg.teacher_gamma)
                    else:
                        kl2 = self_distill_kl(cp2, t_c, cfg.teacher_gamma)
                    loss2 = (0.4 * kl2) / float(accum)
                    assert torch.isfinite(loss2)
                    loss2.backward()
                    kl2_val = float(kl2.detach())
                    del kl2, loss2
                cp2_np = cp2.detach().float().cpu().numpy()
                cp2_np = cp2_np / max(float(cp2_np.sum()), 1e-8)
            cp_union = np.maximum(src_p1, cp2_np)
            cp_union = cp_union / max(float(cp_union.sum()), 1e-8)
            sel_all, _, _ = pick_coalesced_pages(
                cp_union, P, H_full, page_size=cfg.page_size, max_budget=eff_btgt,
                snr_mult=cfg.snr_mult, coalesce_pages=cfg.coalesce_pages, ratio=cfg.ratio,
            )
            del concepts, details1, seg2, s2_pos, cp2
        else:
            sel_all = seed_p1
    return sel_all, cp1_np, cp2_np, kl1_val, kl2_val, gate_val, p_read1_val, w1_2h


def train_step_pccm(
    lm, pool, router: ProfileGatedRouter, rec: Dict, accum: int, cfg: PCCMConfig,
    use_teacher_win: bool = False, budget_target: int = 1024, do_pass2: bool = True,
):
    base = lm.get_base_model()
    core = base.model
    dev = next(core.parameters()).device
    p_ids = rec["prompt_ids"]
    a_ids = rec["answer_ids"]
    pref_tok = int(rec["pref_tok"])
    S, A = len(p_ids), len(a_ids)
    P, C, H_full = compute_pccm_split(S, pref_tok, cfg.tail_len, cfg.ratio)
    work_len = S - H_full
    assert C >= 16, f"Training sample too short: S={S}, P={P}, C={C}"

    teacher_probs, t_c, t_diag = online_native_teacher_pccm(lm, p_ids, a_ids, pref_tok=pref_tok, cfg=cfg)
    ckl = compute_causal_archive_drop_kl(lm, p_ids, a_ids, pref_tok, teacher_probs, cfg)
    t_diag.update(ckl)
    y_read = causal_kl_to_y_read(ckl["top4_kl"], ckl["mean_kl"], cfg=cfg)
    # Sink protection for Branch A: if dropping Archive has ZERO causal output effect, do NOT
    # train ranking KL toward interior attention sinks!
    if y_read <= 0.0:
        t_c = None
    # Class-balanced weight on strictly detached Branch B (`L_gate` ONLY — zero effect on LoRA/Branch A):
    if y_read < 0.25:
        gate_w = 3.5
    elif rec.get("regime") == "sparse_pos" and y_read > 0.5:
        gate_w = 1.5
    else:
        gate_w = 1.0

    # Strictly compute lower `0..lower-1` on `p_ids` ALONE first (zero shape/token coupling with `a_ids`),
    # then continue `a_ids[:-1]` incrementally via exact `streaming_sliding_window_sink4_incremental`!
    p_tensor = torch.tensor([list(p_ids)], dtype=torch.long, device=dev)
    with torch.no_grad(), lm.disable_adapter(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        low_cache = DynamicCache(config=core.config)
        h_p_low = core.embed_tokens(p_tensor)
        for ly in range(cfg.lower_layers):
            h_p_low = streaming_sliding_window_sink4(
                core, core.layers[ly], h_p_low, window=cfg.sliding_window, sink_k=cfg.sink_k,
                kv_cache=low_cache, layer_idx=ly, block=cfg.low_block,
            )
        raw_pref = h_p_low[:, :P].contiguous()
        raw_arc = h_p_low[:, P:H_full].contiguous()
        raw_work = h_p_low[:, H_full:S].contiguous()
        if A > 1:
            a_tensor = torch.tensor([list(a_ids[:-1])], dtype=torch.long, device=dev)
            h_a_low = core.embed_tokens(a_tensor)
            for ly in range(cfg.lower_layers):
                h_a_low = streaming_sliding_window_sink4_incremental(
                    core, core.layers[ly], h_a_low, S, low_cache, ly,
                    window=cfg.sliding_window, sink_k=cfg.sink_k, block=cfg.low_block,
                )
            raw_work_ans = torch.cat([raw_work, h_a_low], dim=1).contiguous()
            del a_tensor, h_a_low
        else:
            raw_work_ans = raw_work
        del h_p_low, p_tensor, low_cache

    sel_all, _, _, kl1_val, kl2_val, gate_val, p_read_val, w1_2h = route_two_pass_pccm_train(
        core, pool, router, raw_pref, raw_arc, raw_work, P, C, H_full, cfg,
        budget_target=budget_target, do_pass2=do_pass2, t_c=t_c, y_read=y_read, gate_weight=gate_w,
        use_teacher_win=use_teacher_win, accum=accum, do_backward=True, checkpoint=True,
    )

    arc_valid = torch.ones((1, H_full - P), dtype=torch.bool, device=dev)
    arc_dummy_pos = torch.arange(H_full - P, dtype=torch.long, device=dev)[None]
    pos_p = torch.arange(P, dtype=torch.long, device=dev)[None]
    pos_c = torch.arange(P, P + C, dtype=torch.long, device=dev)[None]

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        concepts, _, _ = pool(raw_arc, arc_valid, arc_dummy_pos, cfg.ratio)
        B_len = len(sel_all)
        L_wa = raw_work_ans.shape[1]
        r_pos, _ = build_pccm_raw_positions(sel_all, P, C, H_full, L_wa, gap_cap=cfg.gap_cap, device=str(dev))
        if B_len > 0:
            details = raw_arc[0, torch.tensor([x - P for x in sel_all], dtype=torch.long, device=dev)][None]
            raw_seg = torch.cat([details, raw_work_ans], dim=1)
            ans_start = B_len + work_len - 1
        else:
            raw_seg = raw_work_ans
            ans_start = work_len - 1

        out_r = pccm_full_forward_train(core, raw_pref, concepts, raw_seg, pos_p, pos_c, r_pos,
                                        cfg.lower_layers, cfg.read_at, checkpoint=True)
        h_pred = core.norm(out_r[:, ans_start : ans_start + A])[0]

        target = torch.tensor(a_ids, dtype=torch.long, device=dev)
        kl_tot = torch.tensor(0.0, device=dev, dtype=torch.float32)
        ce_tot = torch.tensor(0.0, device=dev, dtype=torch.float32)
        for c0 in range(0, A, 32):
            c1 = min(A, c0 + 32)
            s_log = base.lm_head(h_pred[c0:c1]).float()
            log_p_s = F.log_softmax(s_log, dim=-1)
            p_t = teacher_probs[c0:c1].float().clamp_min(1e-8)
            kl_tot = kl_tot + (p_t * (p_t.log() - log_p_s)).sum(dim=-1).sum()
            ce_tot = ce_tot + F.cross_entropy(s_log, target[c0:c1], reduction="sum")
        kl_lm = kl_tot / float(A)
        ce_lm = ce_tot / float(A)
        loss3 = (2.0 * kl_lm + 0.1 * ce_lm) / float(accum)
    assert torch.isfinite(loss3)
    loss3.backward()
    kl_lm_val = float(kl_lm.detach())
    ce_lm_val = float(ce_lm.detach())
    del concepts, raw_seg, out_r, h_pred, teacher_probs, t_c, raw_pref, raw_arc, raw_work, raw_work_ans
    return kl_lm_val, ce_lm_val, kl1_val, kl2_val, gate_val, p_read_val, y_read, w1_2h, len(sel_all), t_diag


# ==================== 3. CLI MAIN ====================
def main():
    ap = argparse.ArgumentParser(description="PCCM Architecture-Agnostic Trainer")
    ap.add_argument("--model", type=str, default="Qwen2.5-3B-Instruct")
    ap.add_argument("--arch-mode", choices=("decoupled", "full_dir"), default="decoupled")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--gate-dim", type=int, choices=(8, 14, 20), default=8)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--gates-only", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-128k-gate", action="store_true")
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    paths = resolve_pccm_paths(model_name_or_path=args.model)
    model_path = paths["model_path"]
    assert model_path.exists(), f"Model path does not exist: {model_path}"
    model_tag = model_path.name.lower().replace(".", "_")
    if args.out_dir is None:
        args.out_dir = str(paths["runs_root"] / f"pccm_{model_tag}_{args.arch_mode}_s{args.seed}")
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    base_lm = load_base_model_bf16(model_path)
    cfg = PCCMConfig.from_model_config(base_lm.config, arch_mode=args.arch_mode, gate_dim=args.gate_dim)
    log_event(root, dict(stage="config_ready", model=str(model_path), seed=args.seed, cfg=cfg.to_dict()))

    # Compute pure native reference logits on short prompt for Gate 1
    short_ids = format_chat_ids(tokenizer, "What is 17 * 23? Answer briefly.", max_tokens=256)
    dev = next(base_lm.parameters()).device
    _tid = torch.tensor([short_ids], dtype=torch.long, device=dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        _h = base_lm.model(input_ids=_tid, position_ids=torch.arange(_tid.shape[1], device=dev)[None], use_cache=False).last_hidden_state
        native_short_logits = base_lm.lm_head(_h[:, -1:]).cpu()
    del _tid, _h

    bg_ids = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=60000)
    real_prompt_ids = build_mk_niah_suite(tokenizer, bg_ids, target_len=7800, n_items=1)[0]["prompt_ids"]
    del bg_ids

    lm, pool, router = attach_pccm_modules(base_lm, cfg, seed=args.seed)

    # Mandatory Pre-Training 8-Gate Verification!
    gates_pre = verify_all_8_pccm_gates(
        lm, pool, router, tokenizer, real_prompt_ids, native_short_logits=native_short_logits,
        cfg=cfg, route_two_pass_fn=route_two_pass_pccm_train,
        run_128k_gate=(not args.skip_128k_gate), check_init_uniform=True,
    )
    log_event(root, dict(stage="gates_pre_passed", **gates_pre))
    if args.gates_only:
        atomic_json(root / "gates_only_result.json", dict(
            status="passed", model=str(model_path), cfg=cfg.to_dict(),
            gates_pre=gates_pre, elapsed_s=round(time.monotonic() - started, 1),
        ))
        return

    # Load training corpora (strictly LongBench-deduped)
    steps = 2 if args.smoke else int(args.steps)
    n_docs = 24 if args.smoke else 900
    raw_docs = build_raw_unlabeled_corpus(paths, n_total=n_docs, seed=args.seed)
    chat_docs = build_open_general_chatml_corpus(paths, n_total=n_docs, seed=args.seed + 55)
    short_insts = build_short_open_instructions(paths, max_items=64 if args.smoke else 1200, seed=args.seed + 2026)
    log_event(root, dict(stage="corpora_ready", n_raw=len(raw_docs), n_chat=len(chat_docs), n_short_neg=len(short_insts)))

    c_mid_lora = [p for _, p in lm.named_parameters() if p.requires_grad]
    pool_params = list(pool.parameters())
    router_static = [router.static_logits]
    router_ba_mlps = [p for p in router.branch_a_params() if p is not router.static_logits]
    router_bb = router.branch_b_params()
    log_event(root, dict(
        stage="param_count",
        mid_lora_params=sum(p.numel() for p in c_mid_lora),
        pool_params=sum(p.numel() for p in pool_params),
        router_params=sum(p.numel() for p in router.parameters()),
        gate_params=sum(p.numel() for p in router_bb),
    ))

    opt = torch.optim.AdamW([
        {"params": c_mid_lora, "lr": 1.5e-4, "weight_decay": 0.01},
        {"params": pool_params, "lr": 2.0e-4, "weight_decay": 0.01},
        {"params": router_static, "lr": 1.0e-2, "weight_decay": 0.0},
        {"params": router_ba_mlps, "lr": 3.0e-3, "weight_decay": 1e-4},
        {"params": router_bb, "lr": (2.5e-2 if cfg.gate_dim == 8 else 3.0e-3), "weight_decay": 1e-2},
    ])
    warmup = 2 if args.smoke else 24
    curriculum_end = 0 if args.smoke else 64

    def lr_lambda(s):
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    budgets_cycle = [0, 512, 768, 1024, 1280, 1536, 1792, 2048, 1024]
    accum = 2
    rng = random.Random(args.seed + 19)
    torch.cuda.reset_peak_memory_stats()

    raw_ptr, chat_ptr = 0, 0
    neg_seen, sparse_seen = 0, 0
    win_neg_y, win_neg_p, win_pos_y, win_pos_p = [], [], [], []
    mrec = {}

    for step in range(1, steps + 1):
        lm.eval()
        opt.zero_grad(set_to_none=True)
        s_klm, s_ce, s_k1, s_k2, s_g, s_pr, s_yr, s_2hw, s_sel, s_len, s_t4 = [], [], [], [], [], [], [], [], [], [], []
        use_t_win = (step <= curriculum_end)

        for micro in range(accum):
            g_idx = accum * (step - 1) + micro
            is_local_neg = (g_idx % 6 == 5) or (args.smoke and step == 2 and micro == 1)
            is_sparse_pos = (g_idx % 6 == 4) and (not is_local_neg)
            rec = None
            used_neg = False

            if is_local_neg:
                # 75% ChatML short-instruction negatives (cleanest causal negatives) + 25% raw local negatives
                use_raw_neg = (not args.smoke) and ((neg_seen % 4) == 3)
                rec = (
                    sample_local_raw_negative(tokenizer, raw_docs, rng, cont_len=cfg.cont_len)
                    if use_raw_neg
                    else sample_local_chat_negative(tokenizer, raw_docs, short_insts, rng, max_a=cfg.cont_len)
                )
                if rec is not None:
                    _, c_chk, _ = compute_pccm_split(len(rec["prompt_ids"]), rec["pref_tok"], cfg.tail_len, cfg.ratio)
                    if c_chk < 16:
                        rec = None
                    else:
                        neg_seen += 1
                        used_neg = True
            elif is_sparse_pos:
                rec = sample_sparse_span_positive(tokenizer, raw_docs, rng, cont_len=min(64, cfg.cont_len))
                if rec is not None:
                    _, c_chk, _ = compute_pccm_split(len(rec["prompt_ids"]), rec["pref_tok"], cfg.tail_len, cfg.ratio)
                    if c_chk < 16:
                        rec = None
                    else:
                        sparse_seen += 1

            if rec is None:
                if micro == 0:
                    while rec is None:
                        if raw_ptr >= len(raw_docs):
                            rng.shuffle(raw_docs); raw_ptr = 0
                        sn, rt = raw_docs[raw_ptr]; raw_ptr += 1
                        cand = sample_doc_slice(tokenizer, sn, rt, rng, min_s=2800, max_s=10400, cont_len=cfg.cont_len)
                        if cand is not None:
                            _, c_chk, _ = compute_pccm_split(len(cand["prompt_ids"]), cand["pref_tok"], cfg.tail_len, cfg.ratio)
                            if c_chk >= 16:
                                rec = cand
                else:
                    while rec is None:
                        if chat_ptr >= len(chat_docs):
                            rng.shuffle(chat_docs); chat_ptr = 0
                        sn, pl = chat_docs[chat_ptr]; chat_ptr += 1
                        cand = format_chat_sample(tokenizer, sn, pl, rng, min_s=2800, max_s=10400, max_a=cfg.cont_len)
                        if cand is not None:
                            _, c_chk, _ = compute_pccm_split(len(cand["prompt_ids"]), cand["pref_tok"], cfg.tail_len, cfg.ratio)
                            if c_chk >= 16:
                                rec = cand

            btgt = 1024 if args.smoke else budgets_cycle[g_idx % len(budgets_cycle)]
            do_p2 = (btgt >= 512) and (g_idx % 3 != 2)

            klm, ce, k1, k2, gl, pr, yr, w2h, nsel, td = train_step_pccm(
                lm, pool, router, rec, accum, cfg,
                use_teacher_win=use_t_win, budget_target=btgt, do_pass2=do_p2,
            )
            s_klm.append(klm); s_ce.append(ce); s_k1.append(k1); s_k2.append(k2)
            s_g.append(gl); s_pr.append(pr); s_yr.append(yr); s_2hw.append(w2h)
            s_sel.append(nsel); s_len.append(len(rec["prompt_ids"])); s_t4.append(td["top4_kl"])
            if used_neg or yr < 0.25:
                win_neg_y.append(yr); win_neg_p.append(pr)
            else:
                win_pos_y.append(yr); win_pos_p.append(pr)
            torch.cuda.empty_cache()

        if args.smoke and step in (1, 2):
            ra_gn = float(sum(p.grad.norm().item() ** 2 for p in router.branch_a_params() if p.grad is not None) ** 0.5)
            rb_gn = float(sum(p.grad.norm().item() ** 2 for p in router.branch_b_params() if p.grad is not None) ** 0.5)
            p_gn = float(sum(p.grad.norm().item() ** 2 for p in pool_params if p.grad is not None) ** 0.5)
            l_gn = float(sum(p.grad.norm().item() ** 2 for p in c_mid_lora if p.grad is not None) ** 0.5)
            log_event(root, dict(stage=f"smoke_grad_step{step}", ra_gn=round(ra_gn, 6), rb_gn=round(rb_gn, 6),
                                 pool_gn=round(p_gn, 6), lora_gn=round(l_gn, 6)))
            assert ra_gn > 0.0 and rb_gn > 0.0 and p_gn > 0.0 and l_gn > 0.0

        n_mid = float(torch.nn.utils.clip_grad_norm_(c_mid_lora, 1.0, error_if_nonfinite=True))
        torch.nn.utils.clip_grad_norm_(pool_params, 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(router.branch_a_params(), 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(router.branch_b_params(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()

        pk_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
        mrec = dict(
            step=step, kl_lm=round(mean(s_klm), 4), ce_lm=round(mean(s_ce), 4),
            kl1=round(mean(s_k1), 4), kl2=round(mean(s_k2), 4),
            l_gate=round(mean(s_g), 4), p_read=round(mean(s_pr), 3), y_read=round(mean(s_yr), 3),
            pos_y=round(mean(win_pos_y[-20:]), 3) if win_pos_y else None,
            pos_p=round(mean(win_pos_p[-20:]), 3) if win_pos_p else None,
            neg_y=round(mean(win_neg_y[-10:]), 3) if win_neg_y else None,
            neg_p=round(mean(win_neg_p[-10:]), 3) if win_neg_p else None,
            w_2hop=round(mean(s_2hw), 3), mean_sel=round(mean(s_sel), 1),
            max_len=max(s_len), max_top4_kl=round(max(s_t4), 3),
            neg_seen=neg_seen, sparse_seen=sparse_seen,
            g_mid=round(n_mid, 2), peak_mib=pk_mb, elapsed=round(time.monotonic() - started, 1),
        )
        append_jsonl(root / "train_metrics.jsonl", mrec)
        if step in (1, 2) or step % 25 == 0 or step == steps:
            log_event(root, mrec)
        if (not args.smoke) and (step in (200,) or step == steps):
            ckp = root / f"pccm_step{step:04d}.pt"
            tmp = ckp.with_suffix(".tmp")
            torch.save(dict(
                step=step,
                model_path=str(model_path),
                seed=args.seed,
                cfg=cfg.to_dict(),
                concept_lora={n: p.detach().cpu().clone() for n, p in lm.named_parameters() if p.requires_grad},
                pool={k: v.detach().cpu().clone() for k, v in pool.state_dict().items()},
                router={k: v.detach().cpu().clone() for k, v in router.state_dict().items()},
            ), tmp)
            tmp.replace(ckp)

    lm.eval(); pool.eval(); router.eval()
    gates_post = verify_all_8_pccm_gates(
        lm, pool, router, tokenizer, real_prompt_ids, native_short_logits=native_short_logits,
        cfg=cfg, route_two_pass_fn=route_two_pass_pccm_train,
        run_128k_gate=False, check_init_uniform=False,
    )
    log_event(root, dict(stage="gates_post_passed", **gates_post))
    atomic_json(
        root / ("smoke_result.json" if args.smoke else "train_result.json"),
        dict(status="completed", model=str(model_path), seed=args.seed, cfg=cfg.to_dict(),
             gates_pre=gates_pre, gates_post=gates_post, last_step=mrec,
             elapsed_seconds=round(time.monotonic() - started, 1)),
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as err:
        print(f"FATAL ERROR: {err}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        raise
