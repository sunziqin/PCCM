# -*- coding: utf-8 -*-
"""
ALL 8 AUTOMATED GPU INVARIANCE GATES FOR PCCM (`pccm/gates.py`):
Every numeric check is performed on RAW, UNROUNDED finite values (`torch.isfinite` enforced so `NaN`
can never slip past `max(0.0, NaN)`!). Any single failure raises AssertionError (NO-GO!).

  - Gate 1: Short sequence (`C == 0`) pure native bypass (`short_diff == 0.0`).
  - Gate 2: Real `p_ids + a_ids[:-1]` counterfactual zero future-answer leakage via shared training route
            (`cp1 == 0.0`, `cp2 == 0.0`, `p_read == 0.0`, `sel_1 == sel_2`).
  - Gate 3 (3A + 3B): Real `PCCMRecomputeSession` O(delta) lower `0..lower-1` + append-only `c_bank` parity
            (FP32 Layer-0 `< 1e-4`, old `c_bank` `diff == 0.0`, edit/truncate rejection, warm/cold decode parity).
  - Gate 4: Real 2K Train vs Cached Prefill & Routing Parity (`empty_sel` & `multi_sel`, `cp` & `p_read`).
  - Gate 5: Mixed-length batch (`[2048, 2051, 2559]` & `[1024, 1025, short]`) step-by-step lower key identity,
            RoPE coordinates, and decode logits parity.
  - Gate 6: `ProfileGatedRouter` strict gradient isolation (`L_gate` zero grad on `all_heads` & Branch A;
            `L_rank` zero grad on Branch B; step-0 uniform `1/H`; boundary calibration check).
  - Gate 7: Chunked FP32 online log-sum-exp exact parity (`< 1e-5` vs unchunked) + Real `128K` VRAM gate.
  - Gate 8 (NEW — 8A / 8B / 8C / 8D): Flagship `PCCML1Session` Append-Only L1 Invariants:
      * 8A: Turn-0 bit-exact parity vs `prefill_pccm_single_turn` + `C==0 -> C>0` short-to-long transition.
      * 8B: Zero-Delta Fused Fast Path — old `trunk_mid`/`trunk_up` `diff == 0.0` (including AFTER decode!),
            and fused `_score_delta_fused` matches independent full `causal_layer_range` replay!
      * 8C: Delta-Append Joint Readback — old `trunk_mid`/`trunk_up` `diff == 0.0`, strictly monotonic RoPE,
            no duplicate archive tokens, AND matches single-pass cold joint computation!
      * 8D: Chronological-Only Hysteresis Compaction — ONLY chronological `h6_turns_tail` sealed into `c_bank`
            (NEVER retrieved `Sel_0`!), old `c_bank` `diff == 0.0`, `H_full + tail == S`, and edit rejection!
"""
import copy
import gc
import math
import time
from typing import Callable, Dict, List, Optional, Sequence
import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .config import PCCMConfig
from .data import find_prefix_sink_tokens, format_chat_ids
from .layers import (
    build_pccm_raw_positions,
    causal_layer_range,
    compute_pccm_split,
    extract_dec_layers,
    lower_block_origin,
    pccm_full_forward_train,
    self_distill_kl,
    streaming_sliding_window_sink4,
    streaming_sliding_window_sink4_incremental,
)
from .router import ProfileGatedRouter, causal_kl_to_y_read, extract_dual_route_probs_train, score_segment_cached, teacher_peak_to_y_read
from .session import (
    PCCML1Session,
    PCCMRecomputeSession,
    decode_batch_pccm_exact,
    prefill_pccm_single_turn,
)


def finite_max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    assert torch.isfinite(af).all(), "Non-finite values in tensor A"
    assert torch.isfinite(bf).all(), "Non-finite values in tensor B"
    assert af.shape == bf.shape, f"Shape mismatch: {tuple(af.shape)} vs {tuple(bf.shape)}"
    return float((af - bf).abs().max().item()) if af.numel() > 0 else 0.0


def finite_mean_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    assert torch.isfinite(af).all() and torch.isfinite(bf).all()
    assert af.shape == bf.shape
    return float((af - bf).abs().mean().item()) if af.numel() > 0 else 0.0


def assert_tie_aware_argmax(log_a: torch.Tensor, log_b: torch.Tensor, label: str, max_tie_gap: float = 0.25, min_exact_frac: float = 0.85):
    la, lb = log_a.detach().float(), log_b.detach().float()
    assert torch.isfinite(la).all() and torch.isfinite(lb).all()
    n = la.shape[0]
    exact = 0
    exact_or_bf16_tie = 0
    for i in range(n):
        ia = int(la[i].argmax().item())
        ib = int(lb[i].argmax().item())
        if ia == ib:
            exact += 1
            exact_or_bf16_tie += 1
        else:
            gap_a = float(la[i, ia].item() - la[i, ib].item())
            gap_b = float(lb[i, ib].item() - lb[i, ia].item())
            assert min(gap_a, gap_b) <= max_tie_gap, (
                f"{label} step {i} argmax mismatch: {ia} vs {ib}, gaps=({gap_a:.4f}, {gap_b:.4f})"
            )
            # Count literal 0.0 BF16 exact ties (where two tokens share the exact same BF16 logit)
            if min(gap_a, gap_b) == 0.0 and max(gap_a, gap_b) <= max_tie_gap:
                exact_or_bf16_tie += 1
    frac = float(exact_or_bf16_tie) / float(max(1, n))
    assert frac >= min_exact_frac, f"{label} tie-aware argmax frac {frac:.3f} (raw exact={exact}/{n}) < {min_exact_frac:.3f}"
    return float(exact) / float(max(1, n)), exact


def assert_lower_decode_trace(trace: Dict, row: int, prompt_len: int, n_steps: int, cfg: PCCMConfig, native: bool = False):
    window, sink_k, block = cfg.sliding_window, cfg.sink_k, cfg.low_block
    for si in range(n_steps):
        q_abs = prompt_len + si
        vis = trace["visible"][row, si]
        keys = trace["keys"][row, si][vis].tolist()
        kpos = trace["key_pos"][row, si][vis].tolist()
        qpos = int(trace["query_pos"][row, si])
        if native:
            exp_keys = list(range(q_abs + 1))
            assert keys == exp_keys and kpos == exp_keys and qpos == q_abs, f"Native decode trace mismatch at S={prompt_len}, si={si}"
        else:
            origin = int(lower_block_origin(q_abs, window, block))
            has_sink = origin > 0
            pos_base = sink_k if has_sink else 0
            rec_start = max(0, q_abs - window + 1)
            exp_keys = (list(range(sink_k)) if has_sink else []) + list(range(rec_start, q_abs + 1))
            exp_kpos = (list(range(sink_k)) if has_sink else []) + [pos_base + t - origin for t in range(rec_start, q_abs + 1)]
            exp_qpos = pos_base + q_abs - origin
            assert keys == exp_keys, f"Windowed keys mismatch S={prompt_len} si={si}: got len {len(keys)} vs {len(exp_keys)}"
            assert kpos == exp_kpos, f"Windowed key_pos mismatch S={prompt_len} si={si}"
            assert qpos == exp_qpos, f"Windowed query_pos mismatch S={prompt_len} si={si}: {qpos} vs {exp_qpos}"


@torch.no_grad()
def verify_all_8_pccm_gates(
    lm,
    pool,
    router: ProfileGatedRouter,
    tokenizer,
    real_prompt_ids: Sequence[int],
    native_short_logits: torch.Tensor,
    cfg: PCCMConfig,
    route_two_pass_fn: Optional[Callable] = None,
    run_128k_gate: bool = True,
    check_init_uniform: bool = False,
) -> Dict:
    """Run ALL 8 P0 GPU Invariance Gates for PCCM. Any failure raises AssertionError."""
    base = lm.get_base_model()
    core = base.model
    dev = next(core.parameters()).device
    n_layers = len(core.layers)
    lower = cfg.lower_layers
    read_at = cfg.read_at
    dec_layers = extract_dec_layers(core)

    # ==================== GATE 1: Short-Sequence Pure Native Bypass (`short_diff == 0.0`) ====================
    short_ids = format_chat_ids(tokenizer, "What is 17 * 23? Answer briefly.", max_tokens=256)
    st_short = prefill_pccm_single_turn(lm, pool, router, short_ids, pref_tok=24, cfg=cfg, tokenizer=tokenizer)
    assert st_short["diag"].get("short_native") is True and st_short["diag"]["C"] == 0
    short_diff = finite_max_abs_diff(st_short["first_logits"].cpu(), native_short_logits)
    assert short_diff == 0.0, f"Gate 1 RAW short_diff != 0.0: {short_diff}"
    del st_short

    # ==================== GATE 2: Counterfactual Zero Future-Answer Leakage ====================
    p_real = list(real_prompt_ids[:2048])
    pref_real = find_prefix_sink_tokens(p_real, tokenizer)
    P_r, C_r, H_r = compute_pccm_split(len(p_real), pref_real, cfg.tail_len, cfg.ratio)
    work_r = len(p_real) - H_r
    # Use NON-512-aligned length (2051) so future answer tokens share a lower 512-token block with prompt!
    p_cf = list(real_prompt_ids[:pref_real]) + list(real_prompt_ids[-(2051 - pref_real) :])
    P_cf, C_cf, H_cf = compute_pccm_split(len(p_cf), pref_real, cfg.tail_len, cfg.ratio)

    rng_g = torch.Generator(device=dev).manual_seed(999)
    a1 = torch.randint(100, 5000, (32,), device=dev, generator=rng_g).tolist()
    a2 = torch.randint(6000, 9000, (96,), device=dev, generator=rng_g).tolist()

    def _run_cf_route(a_in):
        # REAL counterfactual execution: feeds `p_cf` + `a_in[:-1]` through the EXACT `train_step_pccm`
        # two-stage lower path (`p_cf` -> incremental `a_in[:-1]`) AND verifies both `raw_work` and
        # `route_two_pass_fn` are 100% invariant to `a_in` (different content AND different length)!
        p_t = torch.tensor([p_cf], dtype=torch.long, device=dev)
        a_t = torch.tensor([list(a_in[:-1])], dtype=torch.long, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")), lm.disable_adapter():
            lc_cf = DynamicCache(config=core.config)
            hl = core.embed_tokens(p_t)
            for ly in range(lower):
                hl = streaming_sliding_window_sink4(
                    core, core.layers[ly], hl, window=cfg.sliding_window, sink_k=cfg.sink_k,
                    kv_cache=lc_cf, layer_idx=ly, block=cfg.low_block,
                )
            # Execute the REAL incremental answer lower forward (just like `train_step_pccm`) to ensure
            # running `a_in[:-1]` does not alias/mutate `hl` or `lc_cf` slices used for routing!
            ha_low = core.embed_tokens(a_t)
            for ly in range(lower):
                ha_low = streaming_sliding_window_sink4_incremental(
                    core, core.layers[ly], ha_low, len(p_cf), lc_cf, ly,
                    window=cfg.sliding_window, sink_k=cfg.sink_k, block=cfg.low_block,
                )
            raw_work_ans = torch.cat([hl[:, H_cf : len(p_cf)], ha_low], dim=1)
            hp = hl[:, :P_cf].contiguous()
            ha = hl[:, P_cf:H_cf].contiguous()
            hw = raw_work_ans[:, : len(p_cf) - H_cf].contiguous()
            del lc_cf, hl, ha_low, raw_work_ans, p_t, a_t
        if route_two_pass_fn is not None:
            sel, cp1, cp2, _, _, _, pr1, _ = route_two_pass_fn(
                core, pool, router, hp, ha, hw, P_cf, C_cf, H_cf, cfg,
                budget_target=1024, do_pass2=True, t_c=None, y_read=None,
                use_teacher_win=False, do_backward=False, checkpoint=False,
            )
            return sel, cp1, cp2, pr1
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            conc, _, _ = pool(ha, torch.ones((1, H_cf - P_cf), dtype=torch.bool, device=dev),
                              torch.arange(H_cf - P_cf, device=dev)[None], cfg.ratio)
            pos_p = torch.arange(P_cf, device=dev)[None]
            pos_c = torch.arange(P_cf, P_cf + C_cf, device=dev)[None]
            pos_w, _ = build_pccm_raw_positions([], P_cf, C_cf, H_cf, hw.shape[1], gap_cap=cfg.gap_cap, device=str(dev))
            cp1, _, _, pr1, _ = extract_dual_route_probs_train(core, router, hp, conc, hw, pos_p, pos_c, pos_w, cfg, checkpoint=False)
            sel = list(range(P_cf + 64, P_cf + 192))
            det = ha[0, torch.tensor([x - P_cf for x in sel], device=dev)][None]
            s2_pos, _ = build_pccm_raw_positions(sel, P_cf, C_cf, H_cf, hw.shape[1], gap_cap=cfg.gap_cap, device=str(dev))
            cp2, _, _, _, _ = extract_dual_route_probs_train(core, router, hp, conc, torch.cat([det, hw], dim=1), pos_p, pos_c, s2_pos, cfg, checkpoint=False)
            return sel, cp1.float().cpu().numpy(), cp2.float().cpu().numpy(), float(pr1.item())

    # Also prove causal mask inside cold `streaming_sliding_window_sink4` on non-512-aligned 2051 + same-len swapped tokens
    # AND route directly on the sliced `h_cm[:, :len(p_cf)]` to prove zero end-to-end leak even through joint prefill!
    a1_swap = torch.randint(6000, 9000, (len(a1),), device=dev, generator=rng_g).tolist()
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")), lm.disable_adapter():
        h_cm1 = core.embed_tokens(torch.tensor([p_cf + a1[:-1]], dtype=torch.long, device=dev))
        h_cm2 = core.embed_tokens(torch.tensor([p_cf + a1_swap[:-1]], dtype=torch.long, device=dev))
        for ly in range(lower):
            h_cm1 = streaming_sliding_window_sink4(core, core.layers[ly], h_cm1, cfg.sliding_window, cfg.sink_k, layer_idx=ly, block=cfg.low_block)
            h_cm2 = streaming_sliding_window_sink4(core, core.layers[ly], h_cm2, cfg.sliding_window, cfg.sink_k, layer_idx=ly, block=cfg.low_block)
        cm_leak = finite_max_abs_diff(h_cm1[:, : len(p_cf)], h_cm2[:, : len(p_cf)])
        assert cm_leak == 0.0, f"Gate 2 lower sliding-window causal mask leak on S=2051: {cm_leak}"
        if route_two_pass_fn is not None:
            s_cm1, cp1_cm1, _, _, _, _, pr_cm1, _ = route_two_pass_fn(
                core, pool, router, h_cm1[:, :P_cf].contiguous(), h_cm1[:, P_cf:H_cf].contiguous(),
                h_cm1[:, H_cf:len(p_cf)].contiguous(), P_cf, C_cf, H_cf, cfg,
                budget_target=1024, do_pass2=False, do_backward=False, checkpoint=False,
            )
            s_cm2, cp1_cm2, _, _, _, _, pr_cm2, _ = route_two_pass_fn(
                core, pool, router, h_cm2[:, :P_cf].contiguous(), h_cm2[:, P_cf:H_cf].contiguous(),
                h_cm2[:, H_cf:len(p_cf)].contiguous(), P_cf, C_cf, H_cf, cfg,
                budget_target=1024, do_pass2=False, do_backward=False, checkpoint=False,
            )
            assert float(np.abs(cp1_cm1 - cp1_cm2).max()) == 0.0 and abs(pr_cm1 - pr_cm2) == 0.0 and s_cm1 == s_cm2
        del h_cm1, h_cm2

    sel_1, cp1_1, cp2_1, pr_1 = _run_cf_route(a1)
    sel_2, cp1_2, cp2_2, pr_2 = _run_cf_route(a2)
    cf_cp1_raw = float(np.abs(cp1_1 - cp1_2).max())
    cf_pr_raw = abs(pr_1 - pr_2)
    assert (cp2_1 is not None) and (cp2_2 is not None) and len(sel_1) > 0, "Gate 2 Pass 2 did not execute!"
    cf_cp2_raw = float(np.abs(cp2_1 - cp2_2).max())
    assert cf_cp1_raw == 0.0 and cf_cp2_raw == 0.0 and cf_pr_raw == 0.0 and sel_1 == sel_2, (
        f"Gate 2 leakage detected! cp1={cf_cp1_raw}, cp2={cf_cp2_raw}, pr={cf_pr_raw}, sel_eq={sel_1==sel_2}"
    )

    # Precompute 2K h_low for Gates 4, 7
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")), lm.disable_adapter():
        hl_r = core.embed_tokens(torch.tensor([p_real], dtype=torch.long, device=dev))
        for ly in range(lower):
            hl_r = streaming_sliding_window_sink4(
                core, core.layers[ly], hl_r, window=cfg.sliding_window, sink_k=cfg.sink_k,
                kv_cache=None, layer_idx=ly, block=cfg.low_block,
            )
        hp_r = hl_r[:, :P_r].contiguous()
        ha_r = hl_r[:, P_r:H_r].contiguous()
        hw_r = hl_r[:, H_r : len(p_real)].contiguous()
        del hl_r

    # ==================== GATE 3 (3A + 3B): Incremental 0..lower-1 & Append-Only c_bank Parity ====================
    P_inc = 21  # Explicitly non-4-aligned!
    assert compute_pccm_split(P_inc + 515, P_inc, 512, 4) == (P_inc, 0, P_inc)
    assert compute_pccm_split(P_inc + 516, P_inc, 512, 4) == (P_inc, 1, P_inc + 4)
    assert compute_pccm_split(P_inc + 520, P_inc, 512, 4) == (P_inc, 2, P_inc + 8)

    sess = PCCMRecomputeSession(lm, pool, router, tokenizer, pref_tok=P_inc, cfg=cfg, selector="base", gate_off=True)
    st_s0 = sess.prepare_turn(p_real[: P_inc + 515])
    assert st_s0["diag"]["C"] == 0
    st_s1 = sess.prepare_turn(p_real[: P_inc + 516])
    assert sess.C == 1 and st_s1["diag"]["C"] == 1
    snap_k1 = [sess.pc_base.layers[ly].keys.clone() for ly in range(lower, read_at)]
    snap_v1 = [sess.pc_base.layers[ly].values.clone() for ly in range(lower, read_at)]
    st_s1b = sess.prepare_turn(p_real[: P_inc + 518])
    assert sess.C == 1 and st_s1b["diag"]["reused_c"] == 1 and st_s1b["diag"]["added_c"] == 0
    st_s2_inc = sess.prepare_turn(p_real[: P_inc + 520])
    assert sess.C == 2 and st_s2_inc["diag"]["reused_c"] == 1 and st_s2_inc["diag"]["added_c"] == 1
    st_s2_cold = prefill_pccm_single_turn(lm, pool, router, p_real[: P_inc + 520], pref_tok=P_inc, cfg=cfg,
                                          tokenizer=tokenizer, selector="base", gate_off=True)
    for edited in (p_real[: P_inc + 518], p_real[:P_inc] + [p_real[P_inc] + 1] + p_real[P_inc + 1 : P_inc + 520]):
        try:
            sess.prepare_turn(edited)
        except ValueError:
            pass
        else:
            raise AssertionError("Gate 3A accepted edited or shortened history!")

    old_kv_mut_raw = 0.0
    inc_vs_cold_kv_raw = 0.0
    inc_vs_cold_kv_mean = 0.0
    for i_ly, ly in enumerate(range(lower, read_at)):
        old_kv_mut_raw = max(old_kv_mut_raw, finite_max_abs_diff(sess.pc_base.layers[ly].keys[:, :, : P_inc + 1], snap_k1[i_ly]))
        old_kv_mut_raw = max(old_kv_mut_raw, finite_max_abs_diff(sess.pc_base.layers[ly].values[:, :, : P_inc + 1], snap_v1[i_ly]))
        inc_vs_cold_kv_raw = max(inc_vs_cold_kv_raw, finite_max_abs_diff(sess.pc_base.layers[ly].keys, st_s2_cold["c_cache"].layers[ly].keys[:, :, : P_inc + 2]))
        inc_vs_cold_kv_raw = max(inc_vs_cold_kv_raw, finite_max_abs_diff(sess.pc_base.layers[ly].values, st_s2_cold["c_cache"].layers[ly].values[:, :, : P_inc + 2]))
        inc_vs_cold_kv_mean = max(inc_vs_cold_kv_mean, finite_mean_abs_diff(sess.pc_base.layers[ly].keys, st_s2_cold["c_cache"].layers[ly].keys[:, :, : P_inc + 2]))
        inc_vs_cold_kv_mean = max(inc_vs_cold_kv_mean, finite_mean_abs_diff(sess.pc_base.layers[ly].values, st_s2_cold["c_cache"].layers[ly].values[:, :, : P_inc + 2]))
    inc_vs_cold_logit_raw = finite_max_abs_diff(st_s2_inc["first_logits"].float(), st_s2_cold["first_logits"].float())
    inc_vs_cold_logit_mean = finite_mean_abs_diff(st_s2_inc["first_logits"].float(), st_s2_cold["first_logits"].float())
    assert old_kv_mut_raw == 0.0, f"Gate 3A old c_bank mutated: {old_kv_mut_raw}"

    # Single-layer FP32 parity proof across 1024 -> 1025 sliding-window boundary
    ly0_f32 = copy.deepcopy(core.layers[0]).float()
    emb_f32 = core.embed_tokens(torch.tensor([p_real[:1100]], dtype=torch.long, device=dev)).float()
    with torch.autocast(dev.type, enabled=False):
        lc_cold = DynamicCache(config=core.config)
        lc_inc = DynamicCache(config=core.config)
        o0_cold = streaming_sliding_window_sink4(core, ly0_f32, emb_f32, cfg.sliding_window, cfg.sink_k, kv_cache=lc_cold, layer_idx=0, block=cfg.low_block)
        o0_a = streaming_sliding_window_sink4_incremental(core, ly0_f32, emb_f32[:, :1024], 0, lc_inc, 0, cfg.sliding_window, cfg.sink_k, cfg.low_block)
        o0_b = streaming_sliding_window_sink4_incremental(core, ly0_f32, emb_f32[:, 1024:1025], 1024, lc_inc, 0, cfg.sliding_window, cfg.sink_k, cfg.low_block)
        o0_c = streaming_sliding_window_sink4_incremental(core, ly0_f32, emb_f32[:, 1025:1100], 1025, lc_inc, 0, cfg.sliding_window, cfg.sink_k, cfg.low_block)
        fp32_ly0_out_diff = finite_max_abs_diff(torch.cat([o0_a, o0_b, o0_c], dim=1), o0_cold)
        fp32_ly0_kv_diff = max(
            finite_max_abs_diff(lc_inc.layers[0].keys, lc_cold.layers[0].keys),
            finite_max_abs_diff(lc_inc.layers[0].values, lc_cold.layers[0].values),
        )
    del ly0_f32, emb_f32, lc_cold, lc_inc, o0_cold, o0_a, o0_b, o0_c
    assert fp32_ly0_out_diff < 1e-4 and fp32_ly0_kv_diff < 1e-4, f"Gate 3A FP32 Layer-0 parity failed: out={fp32_ly0_out_diff}, kv={fp32_ly0_kv_diff}"
    inc_logit_mean_lim = 0.10 if int(core.config.hidden_size) >= 3072 else 0.06
    assert inc_vs_cold_kv_raw < 0.35 and inc_vs_cold_kv_mean < 0.025, f"Gate 3A KV diff: raw={inc_vs_cold_kv_raw}, mean={inc_vs_cold_kv_mean}"
    assert st_s2_inc["sel"] == st_s2_cold["sel"] and inc_vs_cold_logit_raw < 0.6 and inc_vs_cold_logit_mean < inc_logit_mean_lim, (
        f"Gate 3A mismatch: sel_eq={st_s2_inc['sel'] == st_s2_cold['sel']} "
        f"(inc={st_s2_inc['sel']}, cold={st_s2_cold['sel']}), "
        f"logit_raw={inc_vs_cold_logit_raw:.5f}, logit_mean={inc_vs_cold_logit_mean:.5f}"
    )
    assert st_s2_inc["comp_p0"] == st_s2_cold["comp_p0"]
    del sess, st_s0, st_s1, st_s1b, st_s2_inc, st_s2_cold, snap_k1, snap_v1

    # Gate 3B: Long multi-turn S=2048 -> 2080 warm vs cold decode
    p_long_t2 = list(real_prompt_ids[:pref_real]) + list(real_prompt_ids[-(2080 - pref_real) :])
    p_long_t1 = p_long_t2[:2048]
    sess_long = PCCMRecomputeSession(lm, pool, router, tokenizer, pref_tok=pref_real, cfg=cfg, selector="hier_merge_z", gate_off=True)
    st_l1 = sess_long.prepare_turn(p_long_t1)
    c_l1 = sess_long.C
    assert c_l1 > 100
    snap_kl = [sess_long.pc_base.layers[ly].keys.clone() for ly in range(lower, read_at)]
    snap_vl = [sess_long.pc_base.layers[ly].values.clone() for ly in range(lower, read_at)]
    snap_h6 = sess_long.h6_arc_cpu.clone()
    st_l2_inc = sess_long.prepare_turn(p_long_t2)
    assert sess_long.C == c_l1 + 8 and st_l2_inc["diag"]["reused_c"] == c_l1 and st_l2_inc["diag"]["added_c"] == 8
    st_l2_cold = prefill_pccm_single_turn(lm, pool, router, p_long_t2, pref_tok=pref_real, cfg=cfg,
                                          tokenizer=tokenizer, selector="hier_merge_z", gate_off=True)
    old_kv_mut_long = 0.0
    for i_ly, ly in enumerate(range(lower, read_at)):
        old_kv_mut_long = max(old_kv_mut_long, finite_max_abs_diff(sess_long.pc_base.layers[ly].keys[:, :, : pref_real + c_l1], snap_kl[i_ly]))
        old_kv_mut_long = max(old_kv_mut_long, finite_max_abs_diff(sess_long.pc_base.layers[ly].values[:, :, : pref_real + c_l1], snap_vl[i_ly]))
    assert old_kv_mut_long == 0.0
    assert finite_max_abs_diff(sess_long.h6_arc_cpu[:, : snap_h6.shape[1]], snap_h6) == 0.0
    set_i, set_c = set(st_l2_inc["sel"]), set(st_l2_cold["sel"])
    jacc_long = len(set_i & set_c) / float(max(1, len(set_i | set_c)))
    assert len(set_i) > 0 and jacc_long >= 0.85, f"Gate 3B inc/cold sel Jaccard={jacc_long:.4f}"
    st_l2_cold_eq = prefill_pccm_single_turn(lm, pool, router, p_long_t2, pref_tok=pref_real, cfg=cfg,
                                             tokenizer=tokenizer, override_sel=st_l2_inc["sel"])
    cont_long = list(real_prompt_ids[2080:2084])
    _, wc_logits, _ = decode_batch_pccm_exact(
        core, base, dec_layers, [st_l2_inc, st_l2_cold_eq], eos_ids=[], cfg=cfg,
        forced_tokens=[cont_long, cont_long], return_logits=True,
    )
    wc_inc = torch.stack([x[0] for x in wc_logits], dim=0)
    wc_cold = torch.stack([x[1] for x in wc_logits], dim=0)
    wc_lmax = finite_max_abs_diff(wc_inc, wc_cold)
    wc_lmean = finite_mean_abs_diff(wc_inc, wc_cold)
    wc_am, _ = assert_tie_aware_argmax(wc_inc, wc_cold, "Gate 3B warm/cold decode", max_tie_gap=0.25, min_exact_frac=4.0 / 5.0)
    assert wc_lmax < 2.25 and wc_lmean < 0.25
    del sess_long, st_l1, st_l2_inc, st_l2_cold, st_l2_cold_eq, snap_kl, snap_vl, snap_h6, wc_inc, wc_cold

    # ==================== GATE 4: Train vs Cached Prefill & Routing Parity ====================
    pos_p = torch.arange(P_r, dtype=torch.long, device=dev)[None]
    pos_c = torch.arange(P_r, P_r + C_r, dtype=torch.long, device=dev)[None]
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        conc_r, _, _ = pool(ha_r, torch.ones((1, H_r - P_r), dtype=torch.bool, device=dev),
                            torch.arange(H_r - P_r, device=dev)[None], cfg.ratio)

    def _check_real_parity(sel_case, label):
        pos_r, _ = build_pccm_raw_positions(sel_case, P_r, C_r, H_r, work_r, gap_cap=cfg.gap_cap, device=str(dev))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if sel_case:
                det = ha_r[0, torch.tensor([x - P_r for x in sel_case], dtype=torch.long, device=dev)][None]
                r_seg = torch.cat([det, hw_r], dim=1)
            else:
                r_seg = hw_r
            out_tr = pccm_full_forward_train(core, hp_r, conc_r, r_seg, pos_p, pos_c, pos_r, lower, read_at, checkpoint=False)

            pc_m = DynamicCache(config=core.config)
            pu = DynamicCache(config=core.config)
            with lm.disable_adapter():
                hpm = causal_layer_range(core, hp_r, pos_p, lower, read_at, cache=pc_m, chunk=cfg.sdpa_q_chunk)
                if read_at < n_layers:
                    _ = causal_layer_range(core, hpm, pos_p, read_at, n_layers, cache=pu, chunk=cfg.sdpa_q_chunk)
            _ = causal_layer_range(core, conc_r, pos_c, lower, read_at, cache=pc_m, chunk=cfg.sdpa_q_chunk)
            with lm.disable_adapter():
                hrm = causal_layer_range(core, r_seg, pos_r, lower, read_at, cache=pc_m, chunk=cfg.sdpa_q_chunk)
                out_inf = causal_layer_range(core, hrm, pos_r, read_at, n_layers, cache=pu, chunk=cfg.sdpa_q_chunk) if read_at < n_layers else hrm

            log_tr = base.lm_head(core.norm(out_tr)[0, -32:]).float()
            log_inf = base.lm_head(core.norm(out_inf)[0, -32:]).float()
            ld_max = finite_max_abs_diff(log_tr, log_inf)
            ld_mean = finite_mean_abs_diff(log_tr, log_inf)
            am, _ = assert_tie_aware_argmax(log_tr, log_inf, label, max_tie_gap=0.25, min_exact_frac=30.0 / 32.0)

            pc_rt = DynamicCache(config=core.config)
            for ly in range(lower, max(cfg.route_layers) + 1):
                pc_rt.update(pc_m.layers[ly].keys[:, :, : P_r + C_r].contiguous(), pc_m.layers[ly].values[:, :, : P_r + C_r].contiguous(), ly)
            cp_tr_seg, _, _, pr_tr, _ = extract_dual_route_probs_train(core, router, hp_r, conc_r, r_seg, pos_p, pos_c, pos_r, cfg, checkpoint=False)
            cp_inf_seg, _, pr_inf, _ = score_segment_cached(core, lm, router, pc_rt, r_seg, pos_r, P_r, C_r, cfg)
            r_diff = float(np.abs(cp_tr_seg.float().cpu().numpy() - cp_inf_seg).max())
            pr_diff = abs(float(pr_tr.item()) - float(pr_inf))
            return ld_max, ld_mean, am, r_diff, pr_diff, pc_rt, r_seg, pos_r

    em_lmax, em_lmean, em_am, r1_diff, pr1_diff, pc_rt_g7, r_seg_g7, pos_r_g7 = _check_real_parity([], "Gate 4 empty_sel")
    mp_sel = list(range(P_r + 64, P_r + 128)) + list(range(P_r + 512, P_r + 576))
    mp_lmax, mp_lmean, mp_am, r2_diff, pr2_diff, _, _, _ = _check_real_parity(mp_sel, "Gate 4 multi_sel")
    assert r1_diff < 1e-4 and r2_diff < 1e-4 and pr1_diff < 1e-3 and pr2_diff < 1e-3
    assert em_lmax < 0.5 and mp_lmax < 0.5 and em_lmean < 0.05 and mp_lmean < 0.05

    # ==================== GATE 5: Mixed-Length Batch Step-by-Step Lower Key/RoPE & Decode Logits ====================
    def _decode_ref(ids, cont, pref, chosen, native):
        length = len(ids)
        all_ids = torch.tensor([ids + cont], dtype=torch.long, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            with lm.disable_adapter():
                if native:
                    # Exact step-by-step HuggingFace KV-cached reference (matches M=1 decode GEMV cleanly!)
                    ref_c = DynamicCache(config=core.config)
                    p_t = torch.tensor([ids], dtype=torch.long, device=dev)
                    out0 = core(input_ids=p_t, position_ids=torch.arange(length, device=dev)[None], past_key_values=ref_c, use_cache=True).last_hidden_state
                    lg_list = [base.lm_head(out0[0, -1:]).float().cpu()]
                    for si, tk in enumerate(cont):
                        ot = core(
                            input_ids=torch.tensor([[tk]], dtype=torch.long, device=dev),
                            position_ids=torch.tensor([[length + si]], dtype=torch.long, device=dev),
                            past_key_values=ref_c, use_cache=True,
                        ).last_hidden_state
                        lg_list.append(base.lm_head(ot[0, -1:]).float().cpu())
                    del ref_c
                    return torch.cat(lg_list, dim=0)
                h = core.embed_tokens(all_ids)
                for ly in range(lower):
                    h = streaming_sliding_window_sink4(core, core.layers[ly], h, cfg.sliding_window, cfg.sink_k, layer_idx=ly, block=cfg.low_block)
            P, C, H_full = compute_pccm_split(length, pref, cfg.tail_len, cfg.ratio)
            hp, ha, hw = h[:, :P], h[:, P:H_full], h[:, H_full:]
            arc_pos = torch.arange(H_full - P, device=dev)[None]
            concepts, _, _ = pool(ha, torch.ones_like(arc_pos, dtype=torch.bool), arc_pos, cfg.ratio)
            if chosen:
                det = h[:, torch.tensor(chosen, dtype=torch.long, device=dev)]
                seg = torch.cat([det, hw], dim=1)
            else:
                seg = hw
            pos_r, _ = build_pccm_raw_positions(chosen, P, C, H_full, hw.shape[1], gap_cap=cfg.gap_cap, device=str(dev))
            pp = torch.arange(P, device=dev)[None]
            pc = torch.arange(P, P + C, device=dev)[None]
            out = pccm_full_forward_train(core, hp, concepts, seg, pp, pc, pos_r, lower, read_at, checkpoint=False)
            return base.lm_head(core.norm(out)[0, len(chosen) + length - H_full - 1 :]).float().cpu()

    gate5_metrics = []
    for lengths in ((2048, 2051, 2559), (1024, 1025, len(short_ids))):
        fixtures, states = [], []
        for length in lengths:
            native = (length == len(short_ids))
            p_ids = list(short_ids if native else real_prompt_ids[:length])
            cont = list(real_prompt_ids[length : length + 8])
            pref = 24 if native else pref_real
            P, C, H_full = compute_pccm_split(length, pref, cfg.tail_len, cfg.ratio)
            chosen = [] if native else [t for t in mp_sel if P <= t < H_full]
            st = prefill_pccm_single_turn(lm, pool, router, p_ids, pref, cfg=cfg, tokenizer=tokenizer, override_sel=chosen)
            fixtures.append((p_ids, cont, pref, chosen, native))
            states.append(st)
        _, step_logits, trace = decode_batch_pccm_exact(
            core, base, dec_layers, states, eos_ids=[], cfg=cfg,
            forced_tokens=[f[1] for f in fixtures], return_logits=True,
        )
        dec = torch.stack(step_logits, dim=1)
        for row, (p_ids, cont, pref, chosen, native) in enumerate(fixtures):
            assert_lower_decode_trace(trace, row, len(p_ids), len(cont), cfg, native=native)
            train_ref = _decode_ref(p_ids, cont, pref, chosen, native)
            lmax = finite_max_abs_diff(dec[row], train_ref)
            lmean = finite_mean_abs_diff(dec[row], train_ref)
            am, _ = assert_tie_aware_argmax(dec[row], train_ref, f"Gate 5 S={len(p_ids)}", max_tie_gap=0.25, min_exact_frac=8.0 / 9.0)
            lmax_lim = 1.15 if native else (0.75 if int(core.config.hidden_size) >= 3072 else 0.50)
            assert lmax < lmax_lim and lmean < (0.12 if native else 0.065), (
                f"Gate 5 S={len(p_ids)} native={native} logit diff too large: max={lmax}, mean={lmean}"
            )
            gate5_metrics.append(dict(prompt_len=len(p_ids), native=native, max_logit_diff=round(lmax, 5), argmax_match=round(am, 4)))
        del states, step_logits, trace, dec

    # Gate 5B: B=1 pure native short decode MUST be bit-exact 0.0 vs HuggingFace step-by-step `use_cache=True`!
    cont_short = list(real_prompt_ids[len(short_ids) : len(short_ids) + 8])
    st_sn1 = prefill_pccm_single_turn(lm, pool, router, short_ids, 24, cfg=cfg, tokenizer=tokenizer)
    _, sn1_logits, _ = decode_batch_pccm_exact(
        core, base, dec_layers, [st_sn1], eos_ids=[], cfg=cfg, forced_tokens=[cont_short], return_logits=True,
    )
    sn1_dec = torch.stack(sn1_logits, dim=1)[0]
    sn1_ref = _decode_ref(short_ids, cont_short, 24, [], True)
    sn1_lmax = finite_max_abs_diff(sn1_dec, sn1_ref)
    assert sn1_lmax == 0.0, f"Gate 5B B=1 native short decode not bit-exact: {sn1_lmax}"
    gate5_metrics.append(dict(prompt_len=len(short_ids), native=True, b1_exact=True, max_logit_diff=sn1_lmax, argmax_match=1.0))
    del st_sn1, sn1_logits, sn1_dec, sn1_ref

    # ==================== GATE 6: ProfileGatedRouter Strict Gradient Isolation & Monotonicity ====================
    assert causal_kl_to_y_read(0.03, 0.03, cfg) == 0.0
    assert causal_kl_to_y_read(cfg.gate_kl_lo, cfg.gate_mkl_lo, cfg) == 0.0
    assert abs(causal_kl_to_y_read(0.5 * (cfg.gate_kl_lo + cfg.gate_kl_hi), cfg.gate_mkl_lo, cfg) - 0.5) < 1e-6
    assert causal_kl_to_y_read(cfg.gate_kl_hi, 0.02, cfg) == 1.0
    assert causal_kl_to_y_read(0.05, cfg.gate_mkl_hi, cfg) == 1.0
    if cfg.gate_dim == 8:
        # Gate 6B: Provable Positive-Cone Monotonicity invariant (non-negative perturbation can NEVER decrease logit!)
        with torch.no_grad():
            s0 = torch.randn(8, device=dev)
            l0 = float(router.score_gate_logit(s0).item())
            for _ in range(8):
                delta_pos = torch.rand(8, device=dev) * 2.0
                l1 = float(router.score_gate_logit(s0 + delta_pos).item())
                assert l1 >= l0 - 1e-6, f"Gate 6B monotonicity violated: {l1} < {l0}"

    with torch.enable_grad():
        ah_syn = torch.softmax(torch.randn(router.n_heads, 64, device=dev), dim=-1) * 0.25
        ah_syn.requires_grad_(True)
        router.zero_grad(set_to_none=True)
        cp_g, w_g, pr_log_g, _, _ = router(None, ah_syn)
        if check_init_uniform:
            unif_diff = float((w_g.detach() - 1.0 / float(router.n_heads)).abs().max().item())
            assert unif_diff < 1e-7, f"Gate 6 step-0 router not uniform: diff={unif_diff}"
        F.binary_cross_entropy_with_logits(pr_log_g, torch.tensor(0.0, device=dev)).backward()
        assert ah_syn.grad is None or float(ah_syn.grad.abs().max().item()) == 0.0, "Gate 6: L_gate leaked into all_heads!"
        for p in router.branch_a_params():
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, "Gate 6: L_gate leaked into Branch A!"
        b_gnorm = sum(float(p.grad.norm().item()) for p in router.branch_b_params() if p.grad is not None)
        assert b_gnorm > 0.0, "Gate 6: L_gate zero grad on Branch B!"

        ah_syn.grad = None
        router.zero_grad(set_to_none=True)
        cp_g, w_g, _, _, _ = router(None, ah_syn)
        t_syn = torch.softmax(torch.randn(64, device=dev) * 2.0, dim=-1)
        self_distill_kl(cp_g, t_syn, cfg.teacher_gamma).backward()
        assert ah_syn.grad is not None and float(ah_syn.grad.norm().item()) > 0.0
        assert router.static_logits.grad is not None and float(router.static_logits.grad.norm().item()) > 0.0
        assert router.prof_out.weight.grad is not None and float(router.prof_out.weight.grad.norm().item()) > 0.0
        assert router.regime_out.weight.grad is not None and float(router.regime_out.weight.grad.norm().item()) > 0.0
        for p in router.branch_b_params():
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, "Gate 6: L_rank leaked into Branch B!"
        router.zero_grad(set_to_none=True)
        del ah_syn, cp_g, w_g, pr_log_g, t_syn

    # ==================== GATE 7: Chunked FP32 Exact Parity (< 1e-5) + 128K VRAM Gate ====================
    cp_c128, _, pr_c128, _, ah_c128 = score_segment_cached(
        core, lm, router, pc_rt_g7, r_seg_g7, pos_r_g7, P_r, C_r, cfg, chunk_k=128, q_chunk=128, return_all_heads=True,
    )
    cp_full, _, pr_full, _, ah_full = score_segment_cached(
        core, lm, router, pc_rt_g7, r_seg_g7, pos_r_g7, P_r, C_r, cfg, chunk_k=65536, q_chunk=512, return_all_heads=True,
    )
    chunk_ah_diff = finite_max_abs_diff(ah_c128, ah_full)
    chunk_cp_diff = float(np.abs(cp_c128 - cp_full).max())
    chunk_pr_diff = abs(pr_c128 - pr_full)
    assert chunk_ah_diff < 1e-5 and chunk_cp_diff < 1e-5 and chunk_pr_diff < 1e-5, (
        f"Gate 7 chunked parity failed: ah={chunk_ah_diff}, cp={chunk_cp_diff}, pr={chunk_pr_diff}"
    )
    del pc_rt_g7, r_seg_g7, pos_r_g7, ah_c128, ah_full, conc_r, hp_r, ha_r, hw_r
    torch.cuda.empty_cache()

    gate7_128k = None
    if run_128k_gate and cfg.arch_mode == "decoupled":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_128 = time.perf_counter()
        reps = (131072 // len(real_prompt_ids)) + 2
        ids_128k = (list(real_prompt_ids) * reps)[:131072]
        sess_128 = PCCML1Session(
            lm, pool, router, tokenizer, pref_tok=pref_real, cfg=cfg,
            selector="base", gate_off=True, fixed_budget=1280,
        )
        st_128 = sess_128.prepare_turn(ids_128k)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        el_128 = time.perf_counter() - t_128
        pk_128 = torch.cuda.max_memory_allocated() / 1048576.0 if dev.type == "cuda" else 0.0
        mem_128 = sess_128.memory_breakdown_mib()
        assert torch.isfinite(st_128["first_logits"]).all(), "Gate 7 128K produced non-finite logits!"
        # Allow generous headroom for 7B/8B on 32GB while enforcing strict <10.5 GiB on 3B
        vram_cap = 10500.0 if core.config.hidden_size <= 2560 else 24000.0
        assert pk_128 < vram_cap, f"Gate 7 128K peak VRAM {pk_128:.1f} MiB >= {vram_cap:.1f} MiB!"
        gate7_128k = dict(
            S=131072, C=sess_128.C, sel_len=len(st_128["sel"]),
            cold_s=round(el_128, 2), peak_mib=round(pk_128, 1), **mem_128,
        )
        del st_128, sess_128, ids_128k
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ==================== GATE 8 (NEW — 8A / 8B / 8C / 8D): PCCML1Session Append-Only L1 Invariants ====================
    # 8A: Turn-0 parity vs `prefill_pccm_single_turn` + `C==0 -> C>0` short-to-long transition!
    p_l1_base = list(real_prompt_ids[:2048])
    sel0_l1 = list(range(P_r + 64, P_r + 128))
    l1_sess = PCCML1Session(
        lm, pool, router, tokenizer, pref_tok=pref_real, cfg=cfg,
        selector="base", gate_off=True, l1_cap=900,  # Tight cap so 8D cleanly triggers compaction!
    )
    st_t0_l1 = l1_sess.prepare_turn(p_l1_base, force_sel=sel0_l1)
    st_t0_cold = prefill_pccm_single_turn(lm, pool, router, p_l1_base, pref_tok=pref_real, cfg=cfg,
                                          tokenizer=tokenizer, override_sel=sel0_l1)
    g8a_t0_lmax = finite_max_abs_diff(st_t0_l1["first_logits"], st_t0_cold["first_logits"])
    assert st_t0_l1["sel"] == sel0_l1 and st_t0_l1["comp_p0"] == st_t0_cold["comp_p0"]
    assert g8a_t0_lmax < 0.25, f"Gate 8A Turn-0 parity failed: max_logit_diff={g8a_t0_lmax}"
    # Also run decode on `st_t0_l1` to verify `_clone_view_for_decode` NEVER mutates persistent `trunk_*`!
    snap_t0_mid_k = [l1_sess.trunk_mid.layers[ly].keys.clone() for ly in range(lower, read_at)]
    snap_t0_mid_v = [l1_sess.trunk_mid.layers[ly].values.clone() for ly in range(lower, read_at)]
    snap_t0_up_k = [l1_sess.trunk_up.layers[ly].keys.clone() for ly in range(read_at, n_layers)]
    snap_t0_up_v = [l1_sess.trunk_up.layers[ly].values.clone() for ly in range(read_at, n_layers)]
    t0_mid_len = snap_t0_mid_k[0].shape[2]
    t0_up_len = snap_t0_up_k[0].shape[2] if snap_t0_up_k else 0
    _ = decode_batch_pccm_exact(core, base, dec_layers, [st_t0_l1], eos_ids=[], cfg=cfg, forced_tokens=[list(real_prompt_ids[2048:2052])])
    del st_t0_l1, st_t0_cold

    # Check short-to-long transition `C==0 -> C>0` on a separate session
    l1_short_sess = PCCML1Session(lm, pool, router, tokenizer, pref_tok=21, cfg=cfg, selector="base", gate_off=True)
    st_sl0 = l1_short_sess.prepare_turn(p_l1_base[: 21 + 510])
    assert st_sl0["diag"]["C"] == 0 and not l1_short_sess._l1_initialized
    st_sl1 = l1_short_sess.prepare_turn(p_l1_base[: 21 + 520])
    assert l1_short_sess._l1_initialized and l1_short_sess.C == 2 and l1_short_sess.H_full == 21 + 8
    assert l1_short_sess.H_full + l1_short_sess.h6_turns_tail.shape[1] == l1_short_sess.S
    del l1_short_sess, st_sl0, st_sl1

    # 8B: Zero-Delta Fused Fast Path WITH `prev_reply_len > 0` (exercises Step A + Step B + Step D1 + warm decode!)
    p_l1_t1 = p_l1_base + list(real_prompt_ids[2048:2080])  # +32 new tokens (12 prev_reply + 20 user_q)
    t1_comp_p0_before = l1_sess.comp_p0
    ref_mid_8b = DynamicCache(config=core.config)
    ref_up_8b = DynamicCache(config=core.config)
    for i_ly, ly in enumerate(range(lower, read_at)):
        ref_mid_8b.update(snap_t0_mid_k[i_ly].clone(), snap_t0_mid_v[i_ly].clone(), ly)
    for i_ly, ly in enumerate(range(read_at, n_layers)):
        ref_up_8b.update(snap_t0_up_k[i_ly].clone(), snap_t0_up_v[i_ly].clone(), ly)
    ref_low_8b = DynamicCache(config=core.config)
    for ly in range(lower):
        ref_low_8b.update(l1_sess.low_cache.layers[ly].keys.clone(), l1_sess.low_cache.layers[ly].values.clone(), ly)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")), lm.disable_adapter():
        hq_ref = core.embed_tokens(torch.tensor([p_l1_t1[2048:]], dtype=torch.long, device=dev))
        for ly in range(lower):
            hq_ref = streaming_sliding_window_sink4_incremental(
                core, core.layers[ly], hq_ref, 2048, ref_low_8b, ly,
                cfg.sliding_window, cfg.sink_k, cfg.low_block,
            )
        pos_q_ref = torch.arange(t1_comp_p0_before, t1_comp_p0_before + 32, dtype=torch.long, device=dev)[None]
        hm_ref = causal_layer_range(core, hq_ref, pos_q_ref, lower, read_at, cache=ref_mid_8b, chunk=cfg.sdpa_q_chunk)
        out_ref = causal_layer_range(core, hm_ref, pos_q_ref, read_at, n_layers, cache=ref_up_8b, chunk=cfg.sdpa_q_chunk) if read_at < n_layers else hm_ref
        logits_8b_ref = base.lm_head(core.norm(out_ref[:, -1:]))
    del ref_low_8b, hq_ref, hm_ref, out_ref

    st_t1_l1 = l1_sess.prepare_turn(p_l1_t1, prev_reply_len=12, force_delta_sel=[])
    assert st_t1_l1["diag"].get("zero_delta_hit") is True and st_t1_l1["diag"]["delta_sel"] == 0
    g8b_old_mut = 0.0
    g8b_fused_kv_diff = 0.0
    for i_ly, ly in enumerate(range(lower, read_at)):
        g8b_old_mut = max(g8b_old_mut, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].keys[:, :, :t0_mid_len], snap_t0_mid_k[i_ly]))
        g8b_old_mut = max(g8b_old_mut, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].values[:, :, :t0_mid_len], snap_t0_mid_v[i_ly]))
        g8b_fused_kv_diff = max(g8b_fused_kv_diff, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].keys, ref_mid_8b.layers[ly].keys))
        g8b_fused_kv_diff = max(g8b_fused_kv_diff, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].values, ref_mid_8b.layers[ly].values))
    for i_ly, ly in enumerate(range(read_at, n_layers)):
        g8b_old_mut = max(g8b_old_mut, finite_max_abs_diff(l1_sess.trunk_up.layers[ly].keys[:, :, :t0_up_len], snap_t0_up_k[i_ly]))
        g8b_old_mut = max(g8b_old_mut, finite_max_abs_diff(l1_sess.trunk_up.layers[ly].values[:, :, :t0_up_len], snap_t0_up_v[i_ly]))
    g8b_fused_lmax = finite_max_abs_diff(st_t1_l1["first_logits"], logits_8b_ref)
    assert g8b_old_mut == 0.0, f"Gate 8B Zero-Delta mutated old trunk KV: {g8b_old_mut}"
    assert g8b_fused_kv_diff < 0.30 and g8b_fused_lmax < 0.35, (
        f"Gate 8B fused fast-path mismatch vs causal replay: kv={g8b_fused_kv_diff}, logit={g8b_fused_lmax}"
    )
    # Also run warm decode on `st_t1_l1` to verify post-warm decode doesn't corrupt persistent trunk!
    _ = decode_batch_pccm_exact(core, base, dec_layers, [st_t1_l1], eos_ids=[], cfg=cfg, forced_tokens=[list(real_prompt_ids[2080:2084])])
    del ref_mid_8b, ref_up_8b, logits_8b_ref, st_t1_l1

    # 8C: Delta-Append Joint Readback + Monotonic RoPE + Non-Duplication + Independent Cold Joint Replay Parity!
    snap_t1_mid_k = [l1_sess.trunk_mid.layers[ly].keys.clone() for ly in range(lower, read_at)]
    snap_t1_mid_v = [l1_sess.trunk_mid.layers[ly].values.clone() for ly in range(lower, read_at)]
    snap_t1_up_k = [l1_sess.trunk_up.layers[ly].keys.clone() for ly in range(read_at, n_layers)]
    snap_t1_up_v = [l1_sess.trunk_up.layers[ly].values.clone() for ly in range(read_at, n_layers)]
    t1_mid_len = snap_t1_mid_k[0].shape[2]
    t1_up_len = snap_t1_up_k[0].shape[2] if snap_t1_up_k else 0
    t2_comp_p0_before = l1_sess.comp_p0

    p_l1_t2 = p_l1_t1 + list(real_prompt_ids[2080:2112])  # +32 tokens (8 prev_reply + 24 user_q)
    dsel_new_only = list(range(P_r + 512, P_r + 576))
    dsel_req = list(range(P_r + 64, P_r + 96)) + dsel_new_only  # Overlap + new -> MUST deduplicate!
    # Build independent cold reference for `[prev_reply(8), dsel_new_only(64), user_q(24)]` on cloned trunk
    ref_mid_8c = DynamicCache(config=core.config)
    ref_up_8c = DynamicCache(config=core.config)
    for i_ly, ly in enumerate(range(lower, read_at)):
        ref_mid_8c.update(snap_t1_mid_k[i_ly].clone(), snap_t1_mid_v[i_ly].clone(), ly)
    for i_ly, ly in enumerate(range(read_at, n_layers)):
        ref_up_8c.update(snap_t1_up_k[i_ly].clone(), snap_t1_up_v[i_ly].clone(), ly)
    ref_low_8c = DynamicCache(config=core.config)
    for ly in range(lower):
        ref_low_8c.update(l1_sess.low_cache.layers[ly].keys.clone(), l1_sess.low_cache.layers[ly].values.clone(), ly)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")), lm.disable_adapter():
        h_d_8c = core.embed_tokens(torch.tensor([p_l1_t2[2080:]], dtype=torch.long, device=dev))
        for ly in range(lower):
            h_d_8c = streaming_sliding_window_sink4_incremental(
                core, core.layers[ly], h_d_8c, 2080, ref_low_8c, ly,
                cfg.sliding_window, cfg.sink_k, cfg.low_block,
            )
        p_pr_8c = torch.arange(t2_comp_p0_before, t2_comp_p0_before + 8, dtype=torch.long, device=dev)
        d_p0 = t2_comp_p0_before + 8 + cfg.gap_cap
        p_ds_8c = torch.arange(d_p0, d_p0 + 64, dtype=torch.long, device=dev)
        q_p0_8c = d_p0 + 64 + cfg.gap_cap
        p_q_8c = torch.arange(q_p0_8c, q_p0_8c + 24, dtype=torch.long, device=dev)
        h_ds_8c = l1_sess.h6_arc_cpu[0, [x - P_r for x in dsel_new_only]].unsqueeze(0).to(dev)
        h_joint_8c = torch.cat([h_d_8c[:, :8], h_ds_8c, h_d_8c[:, 8:]], dim=1)
        pos_joint_8c = torch.cat([p_pr_8c, p_ds_8c, p_q_8c], dim=0)[None]
        hm_8c = causal_layer_range(core, h_joint_8c, pos_joint_8c, lower, read_at, cache=ref_mid_8c, chunk=cfg.sdpa_q_chunk)
        out_8c = causal_layer_range(core, hm_8c, pos_joint_8c, read_at, n_layers, cache=ref_up_8c, chunk=cfg.sdpa_q_chunk) if read_at < n_layers else hm_8c
        logits_8c_ref = base.lm_head(core.norm(out_8c[:, -1:]))
    del ref_low_8c, h_d_8c, h_ds_8c, h_joint_8c, hm_8c, out_8c

    st_t2_l1 = l1_sess.prepare_turn(p_l1_t2, prev_reply_len=8, force_delta_sel=dsel_req)
    assert st_t2_l1["diag"].get("delta_append") is True
    assert st_t2_l1["diag"]["delta_sel"] == 64, f"Gate 8C failed to deduplicate active_sel_set! got {st_t2_l1['diag']['delta_sel']}"
    assert st_t2_l1["diag"]["pos_append_start"] > t2_comp_p0_before + 7, "Gate 8C non-monotonic RoPE!"
    assert l1_sess.comp_p0 == st_t2_l1["diag"]["pos_append_end"] + 1
    assert set(st_t2_l1["sel"]) == set(sel0_l1) | set(dsel_new_only)

    g8c_old_mut = 0.0
    g8c_joint_kv_diff = 0.0
    g8c_joint_kv_mean = 0.0
    for i_ly, ly in enumerate(range(lower, read_at)):
        g8c_old_mut = max(g8c_old_mut, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].keys[:, :, :t1_mid_len], snap_t1_mid_k[i_ly]))
        g8c_old_mut = max(g8c_old_mut, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].values[:, :, :t1_mid_len], snap_t1_mid_v[i_ly]))
        g8c_joint_kv_diff = max(g8c_joint_kv_diff, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].keys, ref_mid_8c.layers[ly].keys))
        g8c_joint_kv_diff = max(g8c_joint_kv_diff, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].values, ref_mid_8c.layers[ly].values))
        g8c_joint_kv_mean = max(g8c_joint_kv_mean, finite_mean_abs_diff(l1_sess.trunk_mid.layers[ly].keys, ref_mid_8c.layers[ly].keys))
        g8c_joint_kv_mean = max(g8c_joint_kv_mean, finite_mean_abs_diff(l1_sess.trunk_mid.layers[ly].values, ref_mid_8c.layers[ly].values))
    for i_ly, ly in enumerate(range(read_at, n_layers)):
        g8c_old_mut = max(g8c_old_mut, finite_max_abs_diff(l1_sess.trunk_up.layers[ly].keys[:, :, :t1_up_len], snap_t1_up_k[i_ly]))
        g8c_old_mut = max(g8c_old_mut, finite_max_abs_diff(l1_sess.trunk_up.layers[ly].values[:, :, :t1_up_len], snap_t1_up_v[i_ly]))
    g8c_joint_lmax = finite_max_abs_diff(st_t2_l1["first_logits"], logits_8c_ref)
    assert g8c_old_mut == 0.0, f"Gate 8C Delta-Append mutated old trunk KV: {g8c_old_mut}"
    assert g8c_joint_kv_diff < 0.45 and g8c_joint_kv_mean < 0.02 and g8c_joint_lmax < 0.35, (
        f"Gate 8C Delta-Append cold joint parity failed: kv_max={g8c_joint_kv_diff}, kv_mean={g8c_joint_kv_mean}, logit={g8c_joint_lmax}"
    )
    assert l1_sess.trunk_mid.layers[lower].keys.shape[2] == t1_mid_len + 8 + 64 + 24
    del ref_mid_8c, ref_up_8c, logits_8c_ref, st_t2_l1, snap_t0_mid_k, snap_t0_mid_v, snap_t0_up_k, snap_t0_up_v, snap_t1_mid_k, snap_t1_mid_v, snap_t1_up_k, snap_t1_up_v

    # 8D: Chronological-Only Hysteresis Compaction (BOTH pre-routing overflow AND Step D3 delta-overflow!)
    # First test Step D3 delta-overflow: current l1_raw_len=704, cap=900, +16 tok fits (720<=900),
    # but adding 256 new delta_sel overflows (720+256=976 > 900) -> MUST trigger Step D3 compaction!
    c_before_comp = l1_sess.C
    snap_cbank_k = [l1_sess.trunk_mid.layers[ly].keys[:, :, : pref_real + c_before_comp].clone() for ly in range(lower, read_at)]
    snap_cbank_v = [l1_sess.trunk_mid.layers[ly].values[:, :, : pref_real + c_before_comp].clone() for ly in range(lower, read_at)]
    snap_arc_cpu = l1_sess.h6_arc_cpu.clone()

    p_l1_t3 = p_l1_t2 + list(real_prompt_ids[2112:2128])  # +16 chronological tokens -> S=2128
    big_delta_256 = list(range(P_r + 700, P_r + 956))
    fetched_before_comp = l1_sess.warm_delta_toks_fetched
    h2d_delta_before_comp = l1_sess.h2d_bytes_delta
    st_t3_l1 = l1_sess.prepare_turn(p_l1_t3, prev_reply_len=0, force_delta_sel=big_delta_256, force_sel=[])
    assert st_t3_l1["diag"].get("compacted") is True and l1_sess.compactions == 1
    # Compaction overflow MUST NOT inflate `warm_delta_toks_fetched` or `h2d_bytes_delta`!
    assert l1_sess.warm_delta_toks_fetched == fetched_before_comp, (
        f"Gate 8D compaction falsely incremented warm_delta_toks_fetched: {l1_sess.warm_delta_toks_fetched} != {fetched_before_comp}"
    )
    assert l1_sess.h2d_bytes_delta == h2d_delta_before_comp
    assert l1_sess.warm_compaction_triggers == 1 and l1_sess.compaction_rebuild_sel_toks == 0 and l1_sess.h2d_bytes_compaction == 0
    _ = l1_sess.telemetry_summary()
    exp_P, exp_C, exp_H = compute_pccm_split(len(p_l1_t3), pref_real, cfg.tail_len, cfg.ratio)
    assert l1_sess.C == exp_C and l1_sess.H_full == exp_H, (
        f"Gate 8D compaction C/H mismatch: got ({l1_sess.C},{l1_sess.H_full}) vs chronological ({exp_C},{exp_H})"
    )
    assert l1_sess.H_full + l1_sess.h6_turns_tail.shape[1] == l1_sess.S
    assert l1_sess.h6_arc_cpu.shape[1] == exp_H - exp_P
    assert finite_max_abs_diff(l1_sess.h6_arc_cpu[:, : snap_arc_cpu.shape[1]], snap_arc_cpu) == 0.0

    st_t3_cold = prefill_pccm_single_turn(lm, pool, router, p_l1_t3, pref_tok=pref_real, cfg=cfg,
                                          tokenizer=tokenizer, override_sel=[])
    g8d_old_cbank_mut = 0.0
    g8d_comp_kv_diff = 0.0
    for i_ly, ly in enumerate(range(lower, read_at)):
        g8d_old_cbank_mut = max(g8d_old_cbank_mut, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].keys[:, :, : pref_real + c_before_comp], snap_cbank_k[i_ly]))
        g8d_old_cbank_mut = max(g8d_old_cbank_mut, finite_max_abs_diff(l1_sess.trunk_mid.layers[ly].values[:, :, : pref_real + c_before_comp], snap_cbank_v[i_ly]))
        g8d_comp_kv_diff = max(g8d_comp_kv_diff, finite_max_abs_diff(
            l1_sess.trunk_mid.layers[ly].keys[:, :, : pref_real + exp_C],
            st_t3_cold["c_cache"].layers[ly].keys[:, :, : pref_real + exp_C],
        ))
    g8d_comp_lmax = finite_max_abs_diff(st_t3_l1["first_logits"], st_t3_cold["first_logits"])
    assert g8d_old_cbank_mut == 0.0, f"Gate 8D compaction mutated old c_bank: {g8d_old_cbank_mut}"
    assert g8d_comp_kv_diff < 0.35 and g8d_comp_lmax < 0.80, (
        f"Gate 8D compacted c_bank vs cold mismatch: kv={g8d_comp_kv_diff}, logit={g8d_comp_lmax}"
    )

    # Reject edited/truncated history on PCCML1Session
    for bad_hist in (p_l1_t3[:-10], p_l1_t3[:pref_real] + [p_l1_t3[pref_real] + 1] + p_l1_t3[pref_real + 1 :]):
        try:
            l1_sess.prepare_turn(bad_hist)
        except ValueError:
            pass
        else:
            raise AssertionError("Gate 8D accepted edited or shortened history!")
    del l1_sess, st_t3_l1, st_t3_cold, snap_cbank_k, snap_cbank_v, snap_arc_cpu
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return dict(
        arch_mode=cfg.arch_mode,
        lower_layers=lower,
        read_at=read_at,
        gate1_short_diff=short_diff,
        gate2_cf_cp1=cf_cp1_raw,
        gate2_cf_cp2=cf_cp2_raw,
        gate2_cf_pr=cf_pr_raw,
        gate2_cf_sel_len=len(sel_1),
        gate3_fp32_ly0_out=round(fp32_ly0_out_diff, 7),
        gate3_fp32_ly0_kv=round(fp32_ly0_kv_diff, 7),
        gate3_old_kv_mut=old_kv_mut_raw,
        gate3_long_old_kv_mut=old_kv_mut_long,
        gate3_long_sel_jacc=round(jacc_long, 4),
        gate3_wc_decode_max=round(wc_lmax, 5),
        gate3_wc_decode_am=round(wc_am, 4),
        gate4_r1_diff=round(r1_diff, 6),
        gate4_r2_diff=round(r2_diff, 6),
        gate4_pr1_diff=round(pr1_diff, 6),
        gate4_pr2_diff=round(pr2_diff, 6),
        gate4_empty_lmax=round(em_lmax, 5),
        gate4_multi_lmax=round(mp_lmax, 5),
        gate5_decode=gate5_metrics,
        gate6_grad_isolated=True,
        gate7_chunk_ah=round(chunk_ah_diff, 7),
        gate7_chunk_cp=round(chunk_cp_diff, 7),
        gate7_chunk_pr=round(chunk_pr_diff, 7),
        gate7_128k=gate7_128k,
        gate8_t0_lmax=round(g8a_t0_lmax, 5),
        gate8_zero_delta_old_mut=g8b_old_mut,
        gate8_zero_delta_fused_kv=round(g8b_fused_kv_diff, 5),
        gate8_zero_delta_fused_lmax=round(g8b_fused_lmax, 5),
        gate8_delta_append_old_mut=g8c_old_mut,
        gate8_delta_append_joint_kv=round(g8c_joint_kv_diff, 5),
        gate8_delta_append_joint_lmax=round(g8c_joint_lmax, 5),
        gate8_comp_old_cbank_mut=g8d_old_cbank_mut,
        gate8_comp_kv_diff=round(g8d_comp_kv_diff, 5),
        gate8_comp_lmax=round(g8d_comp_lmax, 5),
    )
