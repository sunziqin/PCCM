# -*- coding: utf-8 -*-
"""
Beyond-32K Native-Context Extrapolation Probe (`pccm/probe_extrapolation.py`):
Directly tests Qwen2.5-7B-Instruct (native `max_position_embeddings = 32,768`, NO YaRN!)
across `4K -> 16K -> 32K -> 48K -> 64K -> 96K -> 128K` on Dev-only prose (ZERO Held-Out touched!):
  - `--part ppl`  : Exact teacher-forced continuation PPL (128 tokens, 3 docs/length) +
                    Directory Attention & Position Curves (`M_arc`, `H_norm`, `top-1/5/16/64`,
                    `p_read`, `sel_len`, `max_mid_pos`, `max_up_pos`) for `Native-GPU` vs `PCCM-L1`.
  - `--part niah` : Beyond-32K strict-number NIAH (`32K / 48K / 64K / 96K / 128K`, 6 items/length)
                    for `Native-GPU` vs `PCCM-Actual` vs `PCCM-Oracle` vs `PCCM-NoRead`,
                    including gold-concept rank in the 4x directory!
"""
import argparse
import gc
import json
import math
from pathlib import Path
import re
import time
from typing import Dict, List, Sequence
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .baselines import NativeGPUPrefixSession
from .config import PCCMConfig, resolve_pccm_paths
from .data import (
    build_dev_prose_pool,
    build_mk_niah_suite,
    find_prefix_sink_tokens,
    get_eos_ids,
)
from .eval_suite import (
    collect_provenance,
    locate_substring_span,
    mean_safe,
    select_oracle_pages_for_spans,
    timed_call,
)
from .layers import (
    causal_layer_range,
    compute_pccm_split,
    extract_dec_layers,
    streaming_sliding_window_sink4_incremental,
)
from .router import score_segment_cached
from .session import PCCML1Session, decode_batch_pccm_exact
from .train import atomic_json, load_pccm_checkpoint


def _strict_7digit_ok(pred: str, gold: str) -> bool:
    nums = re.findall(r"(?<!\d)\d+(?!\d)", pred)
    return len(nums) == 1 and nums[0] == gold


@torch.inference_mode()
def eval_native_continuation_nll(base_lm, prefix_ids: Sequence[int], cont_ids: Sequence[int]) -> float:
    ns = NativeGPUPrefixSession(base_lm, chunk=1024)
    lg0 = ns.prefill_delta(prefix_ids)  # (1, 1, V) predicting cont_ids[0]
    dev = lg0.device
    c_in = torch.tensor([list(cont_ids[:-1])], dtype=torch.long, device=dev)
    c_pos = torch.arange(ns.S, ns.S + c_in.shape[1], dtype=torch.long, device=dev)[None]
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        out = ns.core(input_ids=c_in, position_ids=c_pos, past_key_values=ns.cache, use_cache=True)
        lg_rest = base_lm.lm_head(out.last_hidden_state)  # (1, K-1, V)
    logits = torch.cat([lg0, lg_rest], dim=1).float()  # (1, K, V)
    tgt = torch.tensor([list(cont_ids)], dtype=torch.long, device=dev)
    nll = float(F.cross_entropy(logits[0], tgt[0], reduction="mean").item())
    del ns, lg0, out, lg_rest, logits, tgt, c_in, c_pos
    torch.cuda.empty_cache()
    return nll


@torch.inference_mode()
def eval_pccm_continuation_nll_and_curve(
    lm, pool, router, cfg: PCCMConfig, tokenizer, prefix_ids: Sequence[int], cont_ids: Sequence[int]
) -> Dict:
    base = lm.get_base_model()
    core = base.model
    dev = next(core.parameters()).device
    P0 = 16
    sess = PCCML1Session(
        lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
        selector="hier_merge_z", gate_off=False, fixed_budget=None,
        turn0_budget_cap=cfg.budget_max, l1_cap=max(cfg.l1_cap, cfg.budget_max + 600),
    )
    st, t_pref = timed_call(sess.prepare_turn, prefix_ids)
    sel_len = len(st["sel"])
    C_val = int(sess.C)
    comp_p0 = int(st["comp_p0"])

    # Measure exact router attention distribution profile on the cold base directory!
    # Re-score cleanly from sess's clean base slice [:P+C] so we get exact M_arc, H_norm, top-k!
    pc_base, _ = sess._extract_clean_base_caches()
    raw_work = sess.h6_turns_tail
    work_len = raw_work.shape[1]
    from .layers import build_pccm_raw_positions
    pos_w, _ = build_pccm_raw_positions([], sess.P, sess.C, sess.H_full, work_len, gap_cap=cfg.gap_cap, device=str(dev))
    cp_np, _, p_read_val, r_diag = score_segment_cached(
        core, lm, router, pc_base, raw_work, pos_w, sess.P, sess.C, cfg=cfg,
    )
    del pc_base, pos_w
    cp_arr = np.asarray(cp_np, dtype=np.float64)
    cp_arr = cp_arr / max(float(cp_arr.sum()), 1e-12)
    ent = float(-np.sum(cp_arr * np.log(np.clip(cp_arr, 1e-12, 1.0))))
    h_norm = ent / max(math.log(max(2, len(cp_arr))), 1e-9)
    cp_sorted = np.sort(cp_arr)[::-1]

    # Exact teacher-forced continuation NLL on cont_ids[0..K-1]
    lg0 = st["first_logits"]  # (1, 1, V) predicting cont_ids[0]
    low_c, mid_c, up_c = st["low_cache"], st["c_cache"], st["uc"]
    c_in = torch.tensor([list(cont_ids[:-1])], dtype=torch.long, device=dev)
    K_in = c_in.shape[1]
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        with lm.disable_adapter():
            hc = core.embed_tokens(c_in)
            for ly in range(cfg.lower_layers):
                hc = streaming_sliding_window_sink4_incremental(
                    core, core.layers[ly], hc, len(prefix_ids), low_c, ly,
                    window=cfg.sliding_window, sink_k=cfg.sink_k, block=cfg.low_block,
                )
            pos_c = torch.arange(comp_p0, comp_p0 + K_in, dtype=torch.long, device=dev)[None]
            hm = causal_layer_range(core, hc, pos_c, cfg.lower_layers, cfg.read_at, cache=mid_c, chunk=cfg.sdpa_q_chunk)
            if cfg.read_at < len(core.layers):
                hu = causal_layer_range(core, hm, pos_c, cfg.read_at, len(core.layers), cache=up_c, chunk=cfg.sdpa_q_chunk)
            else:
                hu = hm
            lg_rest = base.lm_head(core.norm(hu))
    logits = torch.cat([lg0, lg_rest], dim=1).float()
    tgt = torch.tensor([list(cont_ids)], dtype=torch.long, device=dev)
    nll = float(F.cross_entropy(logits[0], tgt[0], reduction="mean").item())

    res = dict(
        nll=nll,
        ppl=math.exp(min(nll, 20.0)),
        prefill_s=round(t_pref, 3),
        C=C_val,
        max_mid_pos=P0 + C_val,
        max_up_pos=comp_p0,
        sel_len=sel_len,
        p_read=round(float(p_read_val), 4),
        M_arc=round(float(r_diag["M_arc"]), 4),
        H_norm=round(h_norm, 4),
        top1_mass=round(float(cp_sorted[:1].sum()), 4),
        top5_mass=round(float(cp_sorted[:5].sum()), 4),
        top16_mass=round(float(cp_sorted[:16].sum()), 4),
        top64_mass=round(float(cp_sorted[:64].sum()), 4),
    )
    del st, sess, lg0, low_c, mid_c, up_c, hc, hm, hu, lg_rest, logits, tgt, c_in
    gc.collect(); torch.cuda.empty_cache()
    return res


def run_ppl_and_curves(lm, pool, router, cfg, tokenizer, paths, lengths, n_docs=3):
    base = lm.get_base_model()
    # Use distinct long documents from dev `narrativeqa` prose pool (NEVER gov_report held-out!)
    fp = paths["longbench_dir"] / "narrativeqa.jsonl"
    docs: List[List[int]] = []
    with fp.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            ctx = str(r.get("context", "")).strip()
            if len(ctx) > 40000:
                ids = tokenizer.encode(ctx, add_special_tokens=False)
                if len(ids) >= 16000:
                    docs.append(ids)
            if len(docs) >= n_docs:
                break
    # Build contiguous non-repeating 135K streams by concatenating distinct narrativeqa stories if needed
    full_pool = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=260000)
    print(f"Loaded {len(docs)} long dev stories + {len(full_pool)} dev pool tokens (ZERO held-out touched).", flush=True)

    out = dict(lengths=list(lengths), n_docs=n_docs, cont_len=128, by_length={})
    for L in lengths:
        lbl = f"{L // 1024}K"
        print(f"\n=== Beyond-32K PPL & Attention Curve @ {lbl} (L={L}, cont=128, n={n_docs}) ===", flush=True)
        nat_nlls, nat_oom = [], False
        pccm_rows = []
        for di in range(n_docs):
            off = (di * 61517) % max(1, len(full_pool) - L - 256)
            if off + L + 128 <= len(full_pool):
                seq = full_pool[off : off + L + 128]
            else:
                seq = (full_pool * ((L + 256) // len(full_pool) + 2))[di * 17000 : di * 17000 + L + 128]
            pref, cont = seq[:L], seq[L : L + 128]

            if not nat_oom:
                try:
                    with lm.disable_adapter():
                        nll_n = eval_native_continuation_nll(base, pref, cont)
                    nat_nlls.append(nll_n)
                except torch.cuda.OutOfMemoryError:
                    nat_oom = True
                    gc.collect(); torch.cuda.empty_cache()

            p_row = eval_pccm_continuation_nll_and_curve(lm, pool, router, cfg, tokenizer, pref, cont)
            pccm_rows.append(p_row)

        nat_nll_m = mean_safe(nat_nlls) if (nat_nlls and not nat_oom) else None
        pccm_nll_m = mean_safe([r["nll"] for r in pccm_rows])
        rec = dict(
            L=L,
            native_oom=nat_oom,
            native_nll=round(nat_nll_m, 4) if nat_nll_m is not None else None,
            native_ppl=round(math.exp(min(nat_nll_m, 20.0)), 3) if nat_nll_m is not None else None,
            pccm_nll=round(pccm_nll_m, 4),
            pccm_ppl=round(math.exp(min(pccm_nll_m, 20.0)), 3),
            pccm_C=pccm_rows[0]["C"],
            pccm_max_mid_pos=pccm_rows[0]["max_mid_pos"],
            pccm_max_up_pos_mean=round(mean_safe([r["max_up_pos"] for r in pccm_rows]), 1),
            pccm_sel_mean=round(mean_safe([r["sel_len"] for r in pccm_rows]), 1),
            pccm_p_read_mean=round(mean_safe([r["p_read"] for r in pccm_rows]), 4),
            pccm_M_arc_mean=round(mean_safe([r["M_arc"] for r in pccm_rows]), 4),
            pccm_H_norm_mean=round(mean_safe([r["H_norm"] for r in pccm_rows]), 4),
            pccm_top1_mean=round(mean_safe([r["top1_mass"] for r in pccm_rows]), 4),
            pccm_top5_mean=round(mean_safe([r["top5_mass"] for r in pccm_rows]), 4),
            pccm_top16_mean=round(mean_safe([r["top16_mass"] for r in pccm_rows]), 4),
            pccm_top64_mean=round(mean_safe([r["top64_mass"] for r in pccm_rows]), 4),
            pccm_prefill_s_mean=round(mean_safe([r["prefill_s"] for r in pccm_rows]), 3),
        )
        out["by_length"][lbl] = rec
        nat_str = "GPU OOM" if nat_oom else f"PPL={rec['native_ppl']:.2f} (NLL={rec['native_nll']:.3f})"
        print(f"  [{lbl:4s}] Native: {nat_str:24s} | PCCM: PPL={rec['pccm_ppl']:6.2f} (NLL={rec['pccm_nll']:.3f}) "
              f"| mid_pos={rec['pccm_max_mid_pos']} up_pos={rec['pccm_max_up_pos_mean']:.0f} "
              f"| M_arc={rec['pccm_M_arc_mean']:.3f} H_norm={rec['pccm_H_norm_mean']:.3f} "
              f"top5={rec['pccm_top5_mean']:.3f} p_read={rec['pccm_p_read_mean']:.3f} sel={rec['pccm_sel_mean']:.0f}", flush=True)
    return out


def run_extrapolation_niah(lm, pool, router, cfg, tokenizer, paths, lengths, n_items=6):
    base = lm.get_base_model()
    core = base.model
    dec_layers = extract_dec_layers(core)
    eos_ids = get_eos_ids(tokenizer)
    bg_dev = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=220000)

    out = dict(lengths=list(lengths), n_items=n_items, by_length={})
    for L in lengths:
        lbl = f"{L // 1024}K"
        tgt = L - 500
        suite = build_mk_niah_suite(tokenizer, bg_dev, target_len=tgt, n_items=n_items, seed=2026900 + L, key_prefix=f"EX{L//1024}K")
        print(f"\n=== Beyond-32K NIAH @ {lbl} (n={n_items}, Dev prose ONLY, strict 7-digit match) ===", flush=True)
        nat_hits, nat_strict, nat_oom = 0, 0, False
        act_hits, act_strict, act_cov, ora_hits, ora_strict, nr_hits = 0, 0, 0, 0, 0, 0
        sels, ranks = [], []

        for it in suite:
            p_ids, gold = it["prompt_ids"], str(it["answer"])
            pt = find_prefix_sink_tokens(p_ids, tokenizer)
            P, C_v, H_full = compute_pccm_split(len(p_ids), pt, cfg.tail_len, cfg.ratio)
            gsp = locate_substring_span(tokenizer, p_ids, gold)
            g_arc = set(range(max(P, gsp[0]), min(H_full, gsp[1]))) if gsp else set()
            ora_sel = select_oracle_pages_for_spans(P, H_full, [gsp], page_size=cfg.page_size) if gsp else []

            # 1) Native-GPU (no YaRN!)
            if not nat_oom:
                try:
                    with lm.disable_adapter():
                        ns = NativeGPUPrefixSession(base, chunk=1024)
                        lg = ns.prefill_delta(p_ids)
                        tk = ns.decode(lg, eos_ids, max_new_tokens=32, update_cache=False)
                        pred_n = tokenizer.decode(tk, skip_special_tokens=True).strip()
                        del ns, lg; torch.cuda.empty_cache()
                    nat_hits += int(gold in pred_n)
                    nat_strict += int(_strict_7digit_ok(pred_n, gold))
                except torch.cuda.OutOfMemoryError:
                    nat_oom = True
                    gc.collect(); torch.cuda.empty_cache()

            # 2) PCCM-Actual (via PCCML1Session with unified budget_max)
            def _run_pccm_long(force_sel=None):
                s_tmp = PCCML1Session(
                    lm, pool, router, tokenizer, pref_tok=pt, cfg=cfg,
                    selector="hier_merge_z", gate_off=False, fixed_budget=None,
                    turn0_budget_cap=cfg.budget_max, l1_cap=max(cfg.l1_cap, cfg.budget_max + 600),
                )
                st = s_tmp.prepare_turn(p_ids, force_sel=force_sel)
                sel_out = list(st["sel"])
                tk = decode_batch_pccm_exact(core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=32)[0]
                # If Actual, also get gold concept rank in directory!
                g_rank = None
                if force_sel is None and gsp is not None and s_tmp.C > 0:
                    pc_b, _ = s_tmp._extract_clean_base_caches()
                    rw = s_tmp.h6_turns_tail
                    from .layers import build_pccm_raw_positions
                    pw, _ = build_pccm_raw_positions([], s_tmp.P, s_tmp.C, s_tmp.H_full, rw.shape[1], gap_cap=cfg.gap_cap, device=str(s_tmp.dev))
                    cp_np, _, _, _ = score_segment_cached(core, lm, router, pc_b, rw, pw, s_tmp.P, s_tmp.C, cfg=cfg)
                    del pc_b, pw
                    c_lo = max(0, (gsp[0] - s_tmp.P) // cfg.ratio)
                    c_hi = min(s_tmp.C, max(c_lo + 1, (gsp[1] - s_tmp.P + cfg.ratio - 1) // cfg.ratio))
                    best_g_score = float(np.max(cp_np[c_lo:c_hi])) if c_hi > c_lo else 0.0
                    g_rank = int(np.sum(cp_np > best_g_score)) + 1
                del st, s_tmp; gc.collect(); torch.cuda.empty_cache()
                return tokenizer.decode(tk, skip_special_tokens=True).strip(), sel_out, g_rank

            pred_a, sel_a, gr = _run_pccm_long(force_sel=None)
            act_hits += int(gold in pred_a)
            act_strict += int(_strict_7digit_ok(pred_a, gold))
            act_cov += int(bool(g_arc) and g_arc.issubset(set(sel_a)))
            sels.append(len(sel_a))
            if gr is not None:
                ranks.append(gr)

            pred_o, _, _ = _run_pccm_long(force_sel=ora_sel) if ora_sel else ("", [], None)
            ora_hits += int(gold in pred_o)
            ora_strict += int(_strict_7digit_ok(pred_o, gold))

            pred_nr, _, _ = _run_pccm_long(force_sel=[])
            nr_hits += int(gold in pred_nr)

        rec = dict(
            L=L, n=n_items,
            native_oom=nat_oom,
            native_hits=None if nat_oom else nat_hits,
            native_strict=None if nat_oom else nat_strict,
            pccm_actual_hits=act_hits,
            pccm_actual_strict=act_strict,
            pccm_cov_full=act_cov,
            pccm_oracle_hits=ora_hits,
            pccm_oracle_strict=ora_strict,
            pccm_noread_hits=nr_hits,
            mean_sel=round(mean_safe(sels), 1),
            gold_concept_median_rank=float(np.median(ranks)) if ranks else None,
            gold_concept_ranks=ranks,
        )
        out["by_length"][lbl] = rec
        nat_s = "OOM" if nat_oom else f"{nat_strict}/{n_items} (sub={nat_hits})"
        print(f"  [{lbl:4s}] Native={nat_s:14s} | PCCM-Act={act_strict}/{n_items} (sub={act_hits}, cov={act_cov}/{n_items}, sel={rec['mean_sel']:.0f}, med_rank={rec['gold_concept_median_rank']}) "
              f"| Ora={ora_strict}/{n_items} | NR={nr_hits}/{n_items}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--part", choices=("ppl", "niah"), required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    ckpt_p = Path(args.ckpt)
    lm, pool, router, cfg, ck = load_pccm_checkpoint(ckpt_p)
    paths = resolve_pccm_paths(model_name_or_path=ck["model_path"])
    tokenizer = AutoTokenizer.from_pretrained(str(paths["model_path"]))
    prov = collect_provenance(ckpt_p, paths["model_path"], lm.get_base_model())
    t0 = time.time()

    if args.part == "ppl":
        res = run_ppl_and_curves(lm, pool, router, cfg, tokenizer, paths,
                                 lengths=(4096, 16384, 32768, 49152, 65536, 98304, 131072), n_docs=3)
    else:
        res = run_extrapolation_niah(lm, pool, router, cfg, tokenizer, paths,
                                     lengths=(32768, 49152, 65536, 98304, 131072), n_items=6)

    res["elapsed_s"] = round(time.time() - t0, 1)
    res["ckpt"] = str(ckpt_p)
    res["provenance"] = prov
    atomic_json(Path(args.out), res)
    print(f"Saved {args.out} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
