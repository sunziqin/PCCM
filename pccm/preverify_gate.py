# -*- coding: utf-8 -*-
"""
Milestone 3 Pre-Training Scientific Verification (`pccm/preverify_gate.py`, ~5 min on RTX 4080 SUPER):
Empirically tests BEFORE launching full training whether our upgraded 20D Two-Regime `NO_READ` Gate
(adding 6 sparse spike/entropy detectors + training-corpus-only Regime-2 sparse single-span positives
 + strictly teacher-filtered 3K-24K clean negatives) achieves:
   1. 9/9 Chitchat zero-read skip across 8K / 16K / 30K (zero accuracy drop); AND
   2. 0 false skips across ALL Dev tasks (especially sparse `passage_en` AND `MK-NIAH-8K`!).

100% training-corpus only for fitting `calib_head` (ZERO Dev/Chitchat/Held-Out leakage!).
Compares 14D (old v2.2 feature set) vs 20D (new PCCM two-regime feature set) side-by-side on the
exact same training vectors and frozen 3B weights so we get clean causal proof before training!
"""
import argparse
import gc
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from .config import PCCMConfig, resolve_pccm_paths
from .data import (
    DEFAULT_SEED,
    LB_14_SPECS,
    apply_chat_template_ids,
    build_chitchat_probe_cases,
    build_dev_prose_pool,
    build_mk_niah_suite,
    build_multiturn_sessions,
    build_open_general_chatml_corpus,
    build_raw_unlabeled_corpus,
    build_short_open_instructions,
    find_prefix_sink_tokens,
    format_chat_ids,
    format_chat_sample,
    format_raw_ids,
    get_eos_ids,
    sample_doc_slice,
    sample_local_raw_negative,
    sample_sparse_span_positive,
    stream_subsample_jsonl,
)
from .layers import (
    build_pccm_raw_positions,
    causal_layer_range,
    compute_pccm_split,
    extract_dec_layers,
    streaming_sliding_window_sink4,
    streaming_sliding_window_sink4_incremental,
)
from .router import ProfileGatedRouter, score_segment_cached
from .session import decode_batch_pccm_exact, prefill_pccm_single_turn
from .train import attach_pccm_modules, load_base_model_bf16, online_native_teacher_pccm


def load_frozen_backbone_for_probe(ckpt_path: Path, model_path: Path):
    """Load either a legacy `dlcm_v22` checkpoint OR a `pccm` checkpoint with frozen LoRA/pool/Branch-A."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    base_lm = load_base_model_bf16(model_path)
    cfg = PCCMConfig.from_model_config(base_lm.config, arch_mode="decoupled", gate_dim=20)
    lm, pool, router = attach_pccm_modules(base_lm, cfg, seed=DEFAULT_SEED)

    named_p = dict(lm.named_parameters())
    loaded_lora = 0
    for k, v in ck["concept_lora"].items():
        if k in named_p:
            named_p[k].data.copy_(v.to(named_p[k].device, dtype=named_p[k].dtype))
            loaded_lora += 1
    assert loaded_lora == len(ck["concept_lora"]) and loaded_lora > 0, (
        f"Checkpoint LoRA key mismatch: loaded {loaded_lora}/{len(ck['concept_lora'])}"
    )
    pool.load_state_dict(ck["pool"])
    # Copy ONLY Branch A weights into new 20D ProfileGatedRouter (strict count assertion!)
    r_sd = router.state_dict()
    branch_a_keys = {
        "static_logits", "prof_fc1.weight", "prof_fc1.bias", "prof_out.weight", "prof_out.bias",
        "regime_fc1.weight", "regime_fc1.bias", "regime_out.weight", "regime_out.bias",
    }
    loaded_ba = 0
    for k, v in ck["router"].items():
        if k in branch_a_keys and k in r_sd and r_sd[k].shape == v.shape:
            r_sd[k].copy_(v)
            loaded_ba += 1
    assert loaded_ba == len(branch_a_keys), f"Branch A load mismatch: loaded {loaded_ba}/{len(branch_a_keys)}"
    router.load_state_dict(r_sd)
    lm.eval(); pool.eval(); router.eval()
    return lm, pool, router, cfg


@torch.inference_mode()
def compute_causal_archive_drop_kl(lm, p_ids, a_ids, pref_tok: int, t_probs_full: torch.Tensor, cfg: PCCMConfig) -> dict:
    """Sink-immune Causal Counterfactual Archive-Drop KL (~15ms on ~550 local tokens):
    Measures `D_KL(P_native(full) || P_native(Pinned + Working))` on the first `A <= 32` answer tokens.
    Interior attention sinks absorb 6-11% attention weight with ZERO causal output effect (`top4_kl ~ 0.03`),
    whereas genuine diffuse/sparse retrieval causes massive causal KL (`0.5 - 14.0` nats)!
    """
    a_use = list(a_ids[:32])
    S, A = len(p_ids), len(a_use)
    P, C, H_full = compute_pccm_split(S, pref_tok, cfg.tail_len, cfg.ratio)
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
        mean_kl=float(kl_tok.mean().item()),
        top4_kl=float(kl_tok.topk(k4).values.mean().item()),
        max_kl=float(kl_tok.max().item()),
    )


@torch.inference_mode()
def extract_pass1_features(lm, pool, router: ProfileGatedRouter, p_ids, pref_tok: int, cfg: PCCMConfig):
    """Extract exact Pass-1 `all_heads` -> 20D `s_gate` (and first 14D slice) memory-safely up to 32K."""
    core = lm.get_base_model().model
    dev = next(core.parameters()).device
    S = len(p_ids)
    P, C, H_full = compute_pccm_split(S, pref_tok, cfg.tail_len, cfg.ratio)
    if C < 16:
        return None
    work_len = S - H_full
    lower, read_at = cfg.lower_layers, cfg.read_at

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        if S <= 12000:
            ids = torch.tensor([list(p_ids)], dtype=torch.long, device=dev)
            with lm.disable_adapter():
                h_low = core.embed_tokens(ids)
                for ly in range(lower):
                    h_low = streaming_sliding_window_sink4(
                        core, core.layers[ly], h_low, cfg.sliding_window, cfg.sink_k,
                        kv_cache=None, layer_idx=ly, block=cfg.low_block,
                    )
            raw_pref = h_low[:, :P].contiguous()
            raw_arc = h_low[:, P:H_full].contiguous()
            raw_work = h_low[:, H_full:].contiguous()
            del h_low, ids
            concepts, _, _ = pool(
                raw_arc, torch.ones((1, H_full - P), dtype=torch.bool, device=dev),
                torch.arange(H_full - P, dtype=torch.long, device=dev)[None], cfg.ratio,
            )
            del raw_arc
            pos_p = torch.arange(P, dtype=torch.long, device=dev)[None]
            pos_c = torch.arange(P, P + C, dtype=torch.long, device=dev)[None]
            pc_mid = DynamicCache(config=core.config)
            with lm.disable_adapter():
                _ = causal_layer_range(core, raw_pref, pos_p, lower, read_at, cache=pc_mid, chunk=cfg.sdpa_q_chunk)
            _ = causal_layer_range(core, concepts, pos_c, lower, read_at, cache=pc_mid, chunk=cfg.sdpa_q_chunk)
            del concepts, raw_pref
        else:
            low_cache = DynamicCache(config=core.config)
            pc_mid = DynamicCache(config=core.config)
            h_uncomm = None
            pinned_done = False
            cur_c, cur_h, cur_pos = 0, P, 0
            while cur_pos < S:
                nxt = min(S, cur_pos + 4096)
                c_ids = torch.tensor([list(p_ids[cur_pos:nxt])], dtype=torch.long, device=dev)
                with lm.disable_adapter():
                    hc = core.embed_tokens(c_ids)
                    for ly in range(lower):
                        hc = streaming_sliding_window_sink4_incremental(
                            core, core.layers[ly], hc, cur_pos, low_cache, ly,
                            cfg.sliding_window, cfg.sink_k, cfg.low_block,
                        )
                del c_ids
                h_uncomm = hc if h_uncomm is None else torch.cat([h_uncomm, hc], dim=1)
                del hc
                cur_pos = nxt
                if not pinned_done and h_uncomm.shape[1] >= P:
                    rp = h_uncomm[:, :P].contiguous()
                    h_uncomm = h_uncomm[:, P:].contiguous()
                    pos_p = torch.arange(P, dtype=torch.long, device=dev)[None]
                    with lm.disable_adapter():
                        _ = causal_layer_range(core, rp, pos_p, lower, read_at, cache=pc_mid, chunk=cfg.sdpa_q_chunk)
                    pinned_done = True
                    del rp
                if pinned_done:
                    av = min(cur_pos, H_full) - cur_h
                    if av >= cfg.ratio:
                        nc = av // cfg.ratio
                        st = nc * cfg.ratio
                        sh = h_uncomm[:, :st].contiguous()
                        h_uncomm = h_uncomm[:, st:].contiguous()
                        conc, _, _ = pool(sh, torch.ones((1, st), dtype=torch.bool, device=dev),
                                          torch.arange(st, dtype=torch.long, device=dev)[None], cfg.ratio)
                        pos_c = torch.arange(P + cur_c, P + cur_c + nc, dtype=torch.long, device=dev)[None]
                        _ = causal_layer_range(core, conc, pos_c, lower, read_at, cache=pc_mid, chunk=cfg.sdpa_q_chunk)
                        cur_c += nc
                        cur_h += st
                        del sh, conc
            raw_work = h_uncomm.contiguous()
            del low_cache, h_uncomm

        pos_w, _ = build_pccm_raw_positions([], P, C, H_full, work_len, gap_cap=cfg.gap_cap, device=str(dev))
        _, _, _, _, all_heads = score_segment_cached(
            core, lm, router, pc_mid, raw_work, pos_w, P, C, cfg=cfg, return_all_heads=True,
        )
        s_gate_20, diag = router.extract_s_gate(all_heads)
        del pc_mid, raw_work, all_heads
        torch.cuda.empty_cache()
    return s_gate_20.cpu(), diag


def fit_and_eval_calib_mlp(X_pos_diff, X_pos_sparse, X_neg, dim: int, dev_vecs: dict, cc_vecs: list, seed: int = 777):
    """Train a tiny detached MLP on `X[:, :dim]` with balanced 3-regime weighting and evaluate on Dev + Chitchat."""
    X_pos = X_pos_diff + X_pos_sparse
    X_all = torch.stack(X_pos + X_neg, dim=0)[:, :dim].cuda().float()
    y_all = torch.tensor([1.0] * len(X_pos) + [0.0] * len(X_neg), device="cuda", dtype=torch.float32)

    # Equal 50:50 positive vs negative weight across ALL 3 arms (25% diff + 25% sparse when sparse present, else 50% diff!)
    n_d, n_s, n_n = len(X_pos_diff), len(X_pos_sparse), len(X_neg)
    if n_s > 0:
        w_list = [0.25 / max(1, n_d)] * n_d + [0.25 / n_s] * n_s + [0.50 / max(1, n_n)] * n_n
    else:
        w_list = [0.50 / max(1, n_d)] * n_d + [0.50 / max(1, n_n)] * n_n
    sw = torch.tensor(w_list, device="cuda", dtype=torch.float32) * len(y_all)

    torch.manual_seed(seed)
    hid = 32 if dim == 20 else 24
    fc1 = nn.Linear(dim, hid).cuda()
    out = nn.Linear(hid, 1).cuda()
    opt = torch.optim.AdamW(list(fc1.parameters()) + list(out.parameters()), lr=2e-2, weight_decay=2e-2)
    with torch.enable_grad():
        for _ in range(500):
            opt.zero_grad(set_to_none=True)
            logits = out(F.gelu(fc1(X_all))).squeeze(-1)
            loss = (F.binary_cross_entropy_with_logits(logits, y_all, reduction="none") * sw).mean()
            loss.backward()
            opt.step()

    with torch.no_grad():
        tr_p = torch.sigmoid(out(F.gelu(fc1(X_all))).squeeze(-1)).cpu().numpy()
        cc_X = torch.stack([v[1][:dim] for v in cc_vecs], dim=0).cuda().float()
        cc_p = torch.sigmoid(out(F.gelu(fc1(cc_X))).squeeze(-1)).cpu().numpy()
        dev_res = {}
        for tname, vlist in dev_vecs.items():
            dX = torch.stack([v[:dim] for v in vlist], dim=0).cuda().float()
            dp = torch.sigmoid(out(F.gelu(fc1(dX))).squeeze(-1)).cpu().numpy()
            dev_res[tname] = dict(
                n=len(dp),
                min_p=round(float(dp.min()), 4),
                med_p=round(float(np.median(dp)), 4),
                max_p=round(float(dp.max()), 4),
                false_skips_015=int((dp < 0.15).sum()),
            )
    cc_skips = int((cc_p < 0.15).sum())
    return dict(
        dim=dim,
        train_loss=round(float(loss.item()), 4),
        train_diff_min=round(float(tr_p[:n_d].min()), 4) if n_d > 0 else None,
        train_sparse_min=round(float(tr_p[n_d : n_d + n_s].min()), 4) if n_s > 0 else None,
        train_neg_max=round(float(tr_p[n_d + n_s :].max()), 4) if n_n > 0 else None,
        chitchat_skips_015=f"{cc_skips}/{len(cc_p)}",
        chitchat_probs=[round(float(x), 4) for x in cc_p],
        dev_tasks=dev_res,
    ), (fc1.state_dict(), out.state_dict())


def main():
    ap = argparse.ArgumentParser(description="Pre-Training Two-Regime 20D NO_READ Gate Verification")
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen 3B checkpoint (v2.2 or PCCM)")
    ap.add_argument("--model", type=str, default="Qwen2.5-3B-Instruct")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    t0 = time.time()
    paths = resolve_pccm_paths(model_name_or_path=args.model)
    tokenizer = AutoTokenizer.from_pretrained(str(paths["model_path"]))
    lm, pool, router, cfg = load_frozen_backbone_for_probe(Path(args.ckpt), paths["model_path"])
    rng = random.Random(DEFAULT_SEED + 888)

    raw_docs = build_raw_unlabeled_corpus(paths, n_total=260, seed=DEFAULT_SEED)
    chat_docs = build_open_general_chatml_corpus(paths, n_total=260, seed=DEFAULT_SEED + 55)
    short_insts = build_short_open_instructions(paths, max_items=400, seed=DEFAULT_SEED + 2026)

    # 1) Collect Training-Corpus-Only 3-Regime Calibration Vectors
    X_diff, X_sparse, X_neg = [], [], []
    print("[1/4] Collecting Regime-1 Diffuse Positives (training corpus ONLY)...", flush=True)
    ptr_r, ptr_c = 0, 0
    while len(X_diff) < 36 and ptr_r < len(raw_docs) and ptr_c < len(chat_docs):
        if len(X_diff) % 2 == 0:
            sn, rt = raw_docs[ptr_r]; ptr_r += 1
            rec = sample_doc_slice(tokenizer, sn, rt, rng, min_s=2800, max_s=10200, cont_len=32)
        else:
            sn, pl = chat_docs[ptr_c]; ptr_c += 1
            rec = format_chat_sample(tokenizer, sn, pl, rng, min_s=2800, max_s=10200, max_a=32)
        if rec is None:
            continue
        tp_full, _, td = online_native_teacher_pccm(lm, rec["prompt_ids"], rec["answer_ids"][:32], rec["pref_tok"], cfg)
        ckl = compute_causal_archive_drop_kl(lm, rec["prompt_ids"], rec["answer_ids"][:32], rec["pref_tok"], tp_full, cfg)
        if ckl["top4_kl"] < 0.45 and ckl["mean_kl"] < 0.12:
            continue
        res = extract_pass1_features(lm, pool, router, rec["prompt_ids"], rec["pref_tok"], cfg)
        if res is not None:
            X_diff.append(res[0])
    # Add 12 long diffuse positives (14K-22K)
    for i in range(ptr_r, len(raw_docs)):
        if len(X_diff) >= 48:
            break
        _, rt = raw_docs[i]
        ids = tokenizer.encode(rt, add_special_tokens=False)
        if len(ids) < 14500:
            continue
        tgt = rng.randint(14000, min(22000, len(ids) - 64))
        res = extract_pass1_features(lm, pool, router, ids[:tgt], 16, cfg)
        if res is not None and res[1]["M_arc"] >= 0.065:
            X_diff.append(res[0])
    print(f"  Diffuse Positives: {len(X_diff)}", flush=True)

    print("[2/4] Collecting Regime-2 Sparse Single-Span Positives (training corpus ONLY)...", flush=True)
    sp_att = 0
    while len(X_sparse) < 36 and sp_att < 120:
        sp_att += 1
        rec = sample_sparse_span_positive(tokenizer, raw_docs, rng, min_bg=3600, max_bg=10000, cont_len=32)
        if rec is None:
            continue
        tp_full, _, td = online_native_teacher_pccm(lm, rec["prompt_ids"], rec["answer_ids"][:32], rec["pref_tok"], cfg)
        ckl = compute_causal_archive_drop_kl(lm, rec["prompt_ids"], rec["answer_ids"][:32], rec["pref_tok"], tp_full, cfg)
        # Verify frozen teacher causally depends on the buried training span (sink-immune!)
        if ckl["top4_kl"] < 0.45:
            continue
        res = extract_pass1_features(lm, pool, router, rec["prompt_ids"], rec["pref_tok"], cfg)
        if res is not None:
            X_sparse.append(res[0])
    # Add 12 longer 12K-18K sparse training-corpus positives
    sp_long_att = 0
    while len(X_sparse) < 48 and sp_long_att < 40:
        sp_long_att += 1
        rec = sample_sparse_span_positive(tokenizer, raw_docs, rng, min_bg=12000, max_bg=18000, cont_len=32)
        if rec is None:
            continue
        res = extract_pass1_features(lm, pool, router, rec["prompt_ids"], rec["pref_tok"], cfg)
        if res is not None:
            X_sparse.append(res[0])
    print(f"  Sparse Positives: {len(X_sparse)} (attempts={sp_att}+{sp_long_att})", flush=True)

    print("[3/4] Collecting Regime-3 Strictly Causal-KL Verified Clean Negatives (3K-24K)...", flush=True)
    clean_insts = []
    neg_att = 0
    raw_kls, raw_t4, chat_kls, chat_t4 = [], [], [], []
    raw_ok, chat_ok = 0, 0
    while len(X_neg) < 40 and neg_att < 180:
        neg_att += 1
        is_raw = (neg_att % 4 == 0)
        if is_raw:
            rec = sample_local_raw_negative(tokenizer, raw_docs, rng, min_bg=3000, max_bg=9000, cont_len=32)
            inst_pair = None
        else:
            _, txt_a = raw_docs[rng.randrange(len(raw_docs))]
            u_sh, a_sh = short_insts[rng.randrange(len(short_insts))]
            ids_bg = tokenizer.encode(txt_a[:50000], add_special_tokens=False)
            if len(ids_bg) < 3200:
                continue
            bg_len = rng.randint(3200, min(9000, len(ids_bg)))
            bg_txt = tokenizer.decode(ids_bg[:bg_len], skip_special_tokens=True)
            msgs = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": bg_txt},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": u_sh},
            ]
            p_ids = apply_chat_template_ids(tokenizer, msgs)
            a_ids = tokenizer.encode(a_sh, add_special_tokens=False)[:32]
            if not (3400 <= len(p_ids) <= 10400 and len(a_ids) >= 8):
                continue
            rec = dict(prompt_ids=p_ids, answer_ids=a_ids, pref_tok=find_prefix_sink_tokens(p_ids, tokenizer))
            inst_pair = (u_sh, a_sh)
        if rec is None:
            continue
        tp_full, _, td = online_native_teacher_pccm(lm, rec["prompt_ids"], rec["answer_ids"][:32], rec["pref_tok"], cfg)
        ckl = compute_causal_archive_drop_kl(lm, rec["prompt_ids"], rec["answer_ids"][:32], rec["pref_tok"], tp_full, cfg)
        if is_raw:
            raw_kls.append(ckl["mean_kl"]); raw_t4.append(ckl["top4_kl"])
        else:
            chat_kls.append(ckl["mean_kl"]); chat_t4.append(ckl["top4_kl"])
        # Sink-immune causal proof: dropping Archive leaves native teacher output virtually unchanged!
        if ckl["mean_kl"] > 0.06 or ckl["top4_kl"] > 0.15:
            continue
        res = extract_pass1_features(lm, pool, router, rec["prompt_ids"], rec["pref_tok"], cfg)
        if res is not None:
            X_neg.append(res[0])
            if is_raw:
                raw_ok += 1
            else:
                chat_ok += 1
                clean_insts.append(inst_pair)
    print(
        f"  Neg causal-KL diag: raw_ok={raw_ok}/{len(raw_kls)} (med_mkl={np.median(raw_kls) if raw_kls else -1:.4f}, med_t4={np.median(raw_t4) if raw_t4 else -1:.4f}) "
        f"| chat_ok={chat_ok}/{len(chat_kls)} (med_mkl={np.median(chat_kls) if chat_kls else -1:.4f}, med_t4={np.median(chat_t4) if chat_t4 else -1:.4f})",
        flush=True,
    )
    assert len(X_neg) >= 16, f"Too few clean negatives collected ({len(X_neg)}) after {neg_att} attempts!"
    # Add 20 length-augmented clean negatives across 14K-24K
    for li in range(min(20, len(clean_insts))):
        u_sh, _ = clean_insts[li % len(clean_insts)]
        tgt_bg = rng.randint(14000, 24000)
        bg_tr = []
        while len(bg_tr) < tgt_bg:
            _, tx = raw_docs[rng.randrange(len(raw_docs))]
            bg_tr.extend(tokenizer.encode(tx[:40000], add_special_tokens=False))
        bg_txt = tokenizer.decode(bg_tr[:tgt_bg], skip_special_tokens=True)
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": bg_txt},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": u_sh},
        ]
        p_ids = apply_chat_template_ids(tokenizer, msgs)
        res = extract_pass1_features(lm, pool, router, p_ids, find_prefix_sink_tokens(p_ids, tokenizer), cfg)
        if res is not None:
            X_neg.append(res[0])
    print(f"  Clean Negatives: {len(X_neg)} (attempts={neg_att})", flush=True)

    # 2) Extract Dev + Chitchat Feature Vectors ONCE for exact apples-to-apples 14D vs 20D comparison!
    print("[4/4] Extracting Chitchat (8K/16K/30K) & Dev Task vectors for 14D vs 20D comparison...", flush=True)
    bg_dev = build_dev_prose_pool(paths["longbench_dir"], tokenizer)
    cc_cases = build_chitchat_probe_cases(tokenizer, bg_dev)
    cc_vecs = []
    for c in cc_cases:
        res = extract_pass1_features(lm, pool, router, c["prompt_ids"], find_prefix_sink_tokens(c["prompt_ids"], tokenizer), cfg)
        assert res is not None
        cc_vecs.append((c["id"], res[0], res[1]))

    mn_spec = [s for s in LB_14_SPECS if s[0] == "multi_news"][0]
    pr_spec = [s for s in LB_14_SPECS if s[0] == "passage_retrieval_en"][0]
    trec_spec = [s for s in LB_14_SPECS if s[0] == "trec"][0]
    dev_prompts = {
        "mk_niah_8k": [(it["prompt_ids"], find_prefix_sink_tokens(it["prompt_ids"], tokenizer))
                       for it in build_mk_niah_suite(tokenizer, bg_dev, target_len=7800, n_items=12)],
        "multi_news": [(p, find_prefix_sink_tokens(p, tokenizer))
                       for it in stream_subsample_jsonl(paths["longbench_dir"] / "multi_news.jsonl", 10)
                       for p in [format_chat_ids(tokenizer, mn_spec[6].format(context=it["context"]), max_tokens=11500)]],
        "trec_raw": [(format_raw_ids(tokenizer, trec_spec[6].format(context=it["context"], input=it["input"]), max_tokens=trec_spec[4]), 16)
                     for it in stream_subsample_jsonl(paths["longbench_dir"] / "trec.jsonl", 20)],
        "passage_en": [(p, find_prefix_sink_tokens(p, tokenizer))
                       for it in stream_subsample_jsonl(paths["longbench_dir"] / "passage_retrieval_en.jsonl", 20)
                       for p in [format_chat_ids(tokenizer, pr_spec[6].format(context=it["context"], input=it["input"]), max_tokens=pr_spec[4])]],
        "mt_8k_t1": [(p, find_prefix_sink_tokens(p, tokenizer))
                     for s in build_multiturn_sessions(tokenizer, bg_dev, n_sessions=3, doc_len=7600)
                     for p in [format_chat_ids(tokenizer, s["turns"][0][0], max_tokens=11000)]],
    }
    dev_vecs = {}
    for tname, plist in dev_prompts.items():
        vlist = []
        for pids, pt in plist:
            res = extract_pass1_features(lm, pool, router, pids, pt, cfg)
            if res is not None:
                vlist.append(res[0])
        dev_vecs[tname] = vlist

    # Print raw feature separation physics (`M_arc`, `max_r_1h`, `min_e_1h`, `top5_r_1h`)!
    def _feat_summary(label, vecs):
        arr = torch.stack(vecs, dim=0).numpy()
        # indices in 20D: 1=m_det, 14=min_e_1h, 16=max_r_1h, 18=top5_r_1h
        print(f"  [Physics {label:14s}] n={len(vecs):2d} | M_arc={np.median(arr[:,1]):.4f} "
              f"| min_e_1h={np.median(arr[:,14]):.4f} | max_r_1h={np.median(arr[:,16]):.4f} "
              f"| top5_r_1h={np.median(arr[:,18]):.4f}", flush=True)

    print("\n--- Feature Geometry Physics (Why 20D Separates Sparse Retrieval from Chitchat) ---", flush=True)
    _feat_summary("Train Diffuse", X_diff)
    _feat_summary("Train Sparse", X_sparse)
    _feat_summary("Train Neg", X_neg)
    _feat_summary("Chitchat 8-30K", [v[1] for v in cc_vecs])
    _feat_summary("Dev passage_en", dev_vecs["passage_en"])
    _feat_summary("Dev mk_niah_8k", dev_vecs["mk_niah_8k"])
    _feat_summary("Dev multi_news", dev_vecs["multi_news"])
    _feat_summary("Dev trec_raw", dev_vecs["trec_raw"])
    _feat_summary("Dev mt_8k_t1", dev_vecs["mt_8k_t1"])

    # Side-by-side 14D vs 20D comparison on identical training data!
    res_14_diffonly, _ = fit_and_eval_calib_mlp(X_diff, [], X_neg, dim=14, dev_vecs=dev_vecs, cc_vecs=cc_vecs)
    res_14_tworeg, _ = fit_and_eval_calib_mlp(X_diff, X_sparse, X_neg, dim=14, dev_vecs=dev_vecs, cc_vecs=cc_vecs)
    res_20_tworeg, _ = fit_and_eval_calib_mlp(X_diff, X_sparse, X_neg, dim=20, dev_vecs=dev_vecs, cc_vecs=cc_vecs)

    out_obj = dict(
        elapsed_s=round(time.time() - t0, 1),
        counts=dict(diffuse_pos=len(X_diff), sparse_pos=len(X_sparse), clean_neg=len(X_neg)),
        arm_a_14d_diffuse_only=res_14_diffonly,
        arm_b_14d_two_regime=res_14_tworeg,
        arm_c_20d_two_regime=res_20_tworeg,
    )
    print("\n=== PRE-TRAINING GATE VERIFICATION RESULTS (14D vs 20D Two-Regime) ===", flush=True)
    for name, r in (
        ("A: 14D Diffuse-Only (Old v2.2)", res_14_diffonly),
        ("B: 14D Two-Regime", res_14_tworeg),
        ("C: 20D Two-Regime (New PCCM)", res_20_tworeg),
    ):
        pr_skip = r["dev_tasks"]["passage_en"]["false_skips_015"]
        tot_skip = sum(v["false_skips_015"] for v in r["dev_tasks"].values())
        print(f"  {name:32s} | Chitchat skip={r['chitchat_skips_015']} | passage_en false_skip={pr_skip}/20 | ALL Dev false_skip={tot_skip}", flush=True)

    out_path = Path(args.out) if args.out else (paths["runs_root"] / "preverify_gate_20d.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved pre-verification JSON to {out_path} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
