# -*- coding: utf-8 -*-
"""Fast CPU unit tests for PCCM core math, depth splits, selector, delta filter,
pinned upstream THUDM/LongBench parity, full-length multilingual leak guard,
strict MK matcher, crash-safe locked `--resume`, and paired doc-clustered bootstrap.
"""
import importlib.util
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pccm.audit_lineage import ExactZeroBlindSpotIndex
from pccm.baselines import NativeGPUPrefixSession, QuestSession, SnapKVSession
from pccm.config import PCCMConfig
from pccm.data import (
    LB_16_SPECS,
    LB_RAW_PROMPT_TASKS,
    UPSTREAM_DATASET2PROMPT,
    _extract_word_shingles,
    _sha256_file_data,
    _text_passes_leak_guard,
    collect_lb_leak_guard,
    format_lb_prompt_upstream,
    score_lb_metric,
    select_strictly_unseen_longbench,
)
from pccm.eval_suite import (
    ItemLogger,
    prompt_sha256_hex,
    score_mk_niah_strict,
    score_vt_metrics,
    validate_cli_args_pre_io,
)
from pccm.score_heldout_paired import (
    holm_bonferroni,
    load_items_jsonl_strict,
    paired_doc_clustered_bootstrap,
    verify_runmeta_pair,
)
from pccm.layers import (
    LearnedGroupPool,
    build_pccm_raw_positions,
    build_span_positions_bounded,
    compute_pccm_split,
    lower_decode_layout,
    self_distill_kl,
)
from pccm.router import (
    ProfileGatedRouter,
    _select_active_2hop_indices,
    causal_kl_to_y_read,
    compute_profile_features_fp32,
    teacher_peak_to_y_read,
)
from pccm.selector import (
    build_backwards_pages,
    build_hierarchical_chunks,
    compute_dynamic_budget,
    filter_delta_spans,
    pick_coalesced_pages,
    select_hier_merge_z,
    split_contiguous_spans,
)


def test_config_depth_splits():
    # Qwen2.5-3B (36L) -> 6 / 24 / (20,21,22,23)
    c3 = PCCMConfig.from_model_config(SimpleNamespace(num_hidden_layers=36), arch_mode="decoupled")
    assert (c3.lower_layers, c3.read_at, c3.route_layers) == (6, 24, (20, 21, 22, 23))
    c3f = PCCMConfig.from_model_config(SimpleNamespace(num_hidden_layers=36), arch_mode="full_dir")
    assert (c3f.lower_layers, c3f.read_at, c3f.route_layers) == (6, 36, (20, 21, 22, 23))

    # Qwen2.5-7B (28L) -> 5 / 19 / (15,16,17,18)
    c7 = PCCMConfig.from_model_config(SimpleNamespace(num_hidden_layers=28), arch_mode="decoupled")
    assert (c7.lower_layers, c7.read_at, c7.route_layers) == (5, 19, (15, 16, 17, 18))
    assert len(c7.teacher_layers) == 8

    # Llama-3.1-8B (32L) -> 5 / 21 / (17,18,19,20)
    c8 = PCCMConfig.from_model_config(SimpleNamespace(num_hidden_layers=32), arch_mode="decoupled")
    assert (c8.lower_layers, c8.read_at, c8.route_layers) == (5, 21, (17, 18, 19, 20))
    assert len(c8.teacher_layers) == 8


def test_split_and_positions():
    # Exhaustive check across non-aligned P and remainder 0/1/2/3
    for P in (16, 17, 18, 19, 21, 37):
        for S in range(1, P + 540):
            p, c, hf = compute_pccm_split(S, P, tail_len=512, ratio=4)
            assert c >= 0
            if S <= P + 515:
                assert c == 0 and hf == p
            else:
                assert c >= 1 and hf == p + 4 * c
                assert 512 <= (S - hf) <= 515
    # Empty sel & non-contiguous sel RoPE monotonicity
    for sel in ([], [21, 22, 23, 24], list(range(80, 144)) + list(range(400, 464))):
        pos, end_p = build_pccm_raw_positions(sel, P=21, C=200, H_full=821, work_len=513, gap_cap=64, device="cpu")
        p_np = pos[0].numpy()
        assert np.all(np.diff(p_np) >= 1), "Non-monotonic RoPE!"
        assert end_p == int(p_np[-1]) + 1


def test_router_monotonic_and_isolation():
    cfg = PCCMConfig()
    assert causal_kl_to_y_read(0.03, 0.03, cfg) == 0.0
    assert abs(causal_kl_to_y_read(0.35, 0.06, cfg) - 0.5) < 1e-6
    assert causal_kl_to_y_read(0.55, 0.02, cfg) == 1.0
    for gate_dim in (8, 14, 20):
        r = ProfileGatedRouter(n_heads=128, gate_dim=gate_dim)
        ah = torch.softmax(torch.randn(128, 80), dim=-1) * 0.25
        ah.requires_grad_(True)
        cp, w, pr_log, pr, diag = r(None, ah)
        assert float((w.detach() - 1.0 / 128.0).abs().max()) < 1e-7
        assert abs(float(cp.detach().sum()) - 1.0) < 1e-5
        if gate_dim == 8:
            with torch.no_grad():
                s0 = torch.randn(8)
                assert float(r.score_gate_logit(s0 + torch.rand(8)).item()) >= float(r.score_gate_logit(s0).item()) - 1e-6
        # L_gate isolation
        torch.nn.functional.binary_cross_entropy_with_logits(pr_log, torch.tensor(0.0)).backward()
        assert ah.grad is None or float(ah.grad.abs().max()) == 0.0
        for p in r.branch_a_params():
            assert p.grad is None or float(p.grad.abs().max()) == 0.0
        assert sum(float(p.grad.norm()) for p in r.branch_b_params() if p.grad is not None) > 0.0
        # L_rank isolation
        ah.grad = None
        r.zero_grad(set_to_none=True)
        cp, w, _, _, _ = r(None, ah)
        t = torch.softmax(torch.randn(80), dim=-1)
        self_distill_kl(cp, t, 0.7).backward()
        assert ah.grad is not None and float(ah.grad.norm()) > 0.0
        for p in r.branch_b_params():
            assert p.grad is None or float(p.grad.abs().max()) == 0.0

    # Codex counterexample: flat 500-token distribution MUST NOT bypass 160-token 2-hop cap!
    flat_att = torch.full((500,), 1.0 / 500.0)
    act_idx, w_act = _select_active_2hop_indices(flat_att, 4, 500)
    assert act_idx.numel() <= 160 and abs(float(w_act.sum()) - 1.0) < 1e-5, f"Flat 2-hop cap bypassed: {act_idx.numel()} > 160"


def test_selectors_and_delta_filter():
    # Flat distribution -> base returns empty [] (zero forced fallback)
    cp_flat = np.ones(100, dtype=np.float64) / 100.0
    sel_flat, _, _ = pick_coalesced_pages(cp_flat, P=20, H_full=420, max_budget=256)
    assert sel_flat == []

    # Hierarchical M6 chunking + Z-score selection
    pcs = ["word "] * 400
    pcs[100] = "end.\n\n"
    pcs[220] = "line\n"
    pcs[300] = "done.\n\n"
    parents, children = build_hierarchical_chunks(pcs, P=20, H_full=400)
    cp_peak = np.ones(95, dtype=np.float64) * 1e-4
    cp_peak[30:40] = 0.05
    sel_m6 = select_hier_merge_z(cp_peak, P=20, H_full=400, parents=parents, children=children, budget=128)
    assert 0 < len(sel_m6) <= 128

    # Set-difference delta filter drops micro-fragments and deduplicates active set
    active = set(range(100, 200))
    sel_t = list(range(100, 210)) + list(range(300, 364))  # 10-tok jitter + 64-tok real span
    delta = filter_delta_spans(sel_t, active, min_new_span=32, delta_cap=512)
    assert delta == list(range(300, 364))

    # Codex counterexample: empty active set requesting 20 contiguous tokens -> true_hit MUST be 0 (NOT 100%!)
    empty_active = set()
    req20 = list(range(200, 220))
    sel_set = set(req20)
    true_hit = len(sel_set & empty_active)
    raw_new = sorted(sel_set - empty_active)
    dropped_small = sum((b - a) for a, b in split_contiguous_spans(raw_new) if (b - a) < 32)
    delta20 = filter_delta_spans(req20, empty_active, min_new_span=32, delta_cap=512)
    dropped_cap = len(raw_new) - dropped_small - len(delta20)
    assert true_hit == 0 and dropped_small == 20 and len(delta20) == 0 and dropped_cap == 0
    assert true_hit + dropped_small + dropped_cap + len(delta20) == len(sel_set)


def _load_upstream_metrics_module():
    ref_p = Path(__file__).resolve().parent / "upstream_longbench_ref" / "metrics.py"
    spec = importlib.util.spec_from_file_location("upstream_lb_metrics", str(ref_p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_upstream_longbench_parity_and_codex_counterexamples():
    up = _load_upstream_metrics_module()

    # 0) Verify all 16 prompt templates match pinned dataset2prompt.json verbatim
    ref_prompts = json.loads((Path(__file__).resolve().parent / "upstream_longbench_ref" / "dataset2prompt.json").read_text(encoding="utf-8"))
    for task, _, _, _, _, _, tmpl in LB_16_SPECS:
        assert tmpl == ref_prompts[task] == UPSTREAM_DATASET2PROMPT[task], f"Template mismatch on {task}!"
    assert LB_RAW_PROMPT_TASKS == {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}

    # 1) Direct parity vs upstream metrics.py across ALL 7 metrics & adversarial Codex counterexamples!
    # 1a) classification (case-sensitive + Codex exact upstream ["A","B","AB"] -> 0.5 counterexample!)
    trec_classes = ["City", "State", "Country", "Other location", "location"]
    for pred, gt in (
        ("city", "City"),
        ("City", "City"),
        ("City or State", "City"),
        ("City\nState", "City"),
        ("Other location", "Other location"),
    ):
        p_first = pred.lstrip("\n").split("\n")[0]
        exp = up.classification_score(p_first, gt, all_classes=trec_classes)
        got = score_lb_metric("classification", pred, [gt], all_classes=trec_classes, task="trec")
        assert abs(got - exp) < 1e-9, f"classification mismatch on {pred!r}/{gt!r}: got={got} exp={exp}"
    assert score_lb_metric("classification", "city", ["City"], all_classes=trec_classes, task="trec") == 0.0
    # Codex Round-4 counterexample: ["A", "B", "AB"] with pred="AB", gt="AB" MUST match upstream 0.5!
    exp_ab = up.classification_score("AB", "AB", all_classes=["A", "B", "AB"])
    got_ab = score_lb_metric("classification", "AB", ["AB"], all_classes=["A", "B", "AB"], task="trec")
    assert abs(got_ab - exp_ab) < 1e-9 and abs(got_ab - 0.5) < 1e-9, f"TREC AB counterexample: got={got_ab} exp={exp_ab}"

    # 1b) code_sim (Codex counterexample: "x = 1 # note\nreturn y" MUST skip line 1 and score 1.0!)
    for pred, gt in (
        ("x = 1 # note\nreturn y", "return y"),
        ("```python\n# comment\n    return y", "    return y"),
        ("// js comment\nconst a = 1;", "const a = 1;"),
        ("# only comment\n```", "return y"),
    ):
        exp = up.code_sim_score(pred, gt)
        got = score_lb_metric("code_sim", pred, [gt], task="lcc")
        assert abs(got - exp) < 1e-9, f"code_sim mismatch on {pred!r}: got={got} exp={exp}"
    assert abs(score_lb_metric("code_sim", "x = 1 # note\nreturn y", ["return y"], task="lcc") - 1.0) < 1e-9

    # 1c) zh_f1 (exact jieba-first -> normalize_zh_answer order!)
    for pred, gt in (
        ("北京市朝阳区，2026年！", "北京市朝阳区2026年"),
        ("「人工智能」与深度学习。", "人工智能深度学习"),
        ("完全不相关的答案", "正确结果"),
    ):
        exp = up.qa_f1_zh_score(pred, gt)
        got = score_lb_metric("zh_f1", pred, [gt], task="multifieldqa_zh")
        assert abs(got - exp) < 1e-9, f"zh_f1 mismatch on {pred!r}: got={got} exp={exp}"

    # 1d) rouge_l (exact rouge.Rouge + samsum first-line + empty -> 0.0!)
    for pred, gt, tname in (
        ("Alice met Bob at the station.\nDialogue: extra", "Alice met Bob at the station.", "samsum"),
        ("", "Alice met Bob.", "multi_news"),
        ("The quick brown fox jumps over the lazy dog.", "A quick brown fox jumped over a lazy dog.", "multi_news"),
    ):
        p_in = pred.lstrip("\n").split("\n")[0] if tname == "samsum" else pred
        exp = up.rouge_score(p_in, gt)
        got = score_lb_metric("rouge_l", pred, [gt], task=tname)
        assert abs(got - exp) < 1e-9, f"rouge_l mismatch on {tname}/{pred!r}: got={got} exp={exp}"

    # 1e) qa_f1, retrieval_en, count
    for pred, gt in (("Paragraph 7 or 8", "Paragraph 7"), ("Paragraph 7", "Paragraph 7"), ("Paragraph 9, Paragraph 7", "Paragraph 7")):
        assert abs(score_lb_metric("retrieval_en", pred, [gt], task="passage_retrieval_en") - up.retrieval_score(pred, gt)) < 1e-9
    for pred, gt in (("12", "12"), ("12 or 15", "12"), ("none", "12")):
        assert abs(score_lb_metric("count", pred, [gt], task="passage_count") - up.count_score(pred, gt)) < 1e-9
    assert abs(score_lb_metric("qa_f1", "The capital is Paris.", ["Paris"], task="hotpotqa") - up.qa_f1_score("The capital is Paris.", "Paris")) < 1e-9

    # 2) Strict MK-NIAH matcher (Codex counterexamples: -1234567, Unicode −1234567, 12345678 MUST fail!)
    assert score_mk_niah_strict("-1234567", "1234567")["unique_num_exact"] == 0.0
    assert score_mk_niah_strict("\u22121234567", "1234567")["unique_num_exact"] == 0.0
    assert score_mk_niah_strict("12345678", "1234567")["unique_num_exact"] == 0.0
    assert score_mk_niah_strict("1234567 or 7654321", "1234567")["unique_num_exact"] == 0.0
    m_prose = score_mk_niah_strict("The number is 1234567.", "1234567")
    assert m_prose["unique_num_exact"] == 1.0 and m_prose["strict_format"] == 0.0
    m_exact = score_mk_niah_strict("1234567", "1234567")
    assert m_exact["unique_num_exact"] == 1.0 and m_exact["strict_format"] == 1.0

    # 3) VT extra hallucinated variable penalized by exact_set & F1
    vm = score_vt_metrics("MAB, NCD, PEF, QGH, ZZZ", ["MAB", "NCD", "PEF", "QGH"])
    assert abs(vm["recall"] - 1.0) < 1e-6 and vm["exact_set"] == 0.0 and vm["f1"] < 0.95
    vm_ok = score_vt_metrics("MAB, NCD, PEF, QGH", ["MAB", "NCD", "PEF", "QGH"])
    assert vm_ok["exact_set"] == 1.0 and abs(vm_ok["f1"] - 1.0) < 1e-6

    # 4) Codex Round-4 ZERO-BLIND-SPOT counterexamples: EXACT 10-word, 16-CJK, 64-compact-char shifted by 1!
    exact_10w = "alpha1 beta2 gamma3 delta4 epsilon5 zeta6 eta7 theta8 iota9 kappa10"
    exact_16cjk = "一二三四五六七八九十百千万亿兆京"
    exact_64asc = "".join(f"{chr(97 + (i % 26))}{i % 10}" for i in range(32))
    assert len(exact_16cjk) == 16 and len(exact_64asc) == 64

    # 4a) Test ExactZeroBlindSpotIndex (`audit_lineage.py`) across arbitrary offsets (0, 1, 2, 7, 19, 31, 33)!
    zidx = ExactZeroBlindSpotIndex()
    zidx.add_document("leadword0 " + exact_10w + " tailword9", is_code=False)
    zidx.add_document("甲" + exact_16cjk + "乙", is_code=False)
    zidx.add_document("ZZZZZ" + exact_64asc + "YYYYY", is_code=True)
    # Exact 10-word shifted by 1 word, short field (<40 chars for CJK!)
    assert zidx.query_text("otherA " + exact_10w + " otherB")["word10"] is True
    assert zidx.query_text(exact_16cjk)["cjk16"] is True  # len == 16 (<40!) MUST NOT BE SKIPPED!
    for shift in (0, 1, 2, 7, 19, 31, 32, 33, 63):
        pref = "x" * shift
        res_a = zidx.query_text(pref + exact_64asc + "q" * 11)
        assert res_a["ascii64"] is True and res_a["src_code_superset"] is True, f"Missed 64-char at shift={shift}!"
    # Negative checks: 9 words, 15 CJK, 63 compact chars MUST NOT trigger false positives!
    assert zidx.query_text(" ".join(exact_10w.split()[:9]))["any_hit"] is False
    assert zidx.query_text(exact_16cjk[:15])["any_hit"] is False
    assert zidx.query_text("!" * 10 + exact_64asc[:63] + "?" * 10)["ascii64"] is False

    # 4b) Test `data.py` online leak guard (`collect_lb_leak_guard` + `_text_passes_leak_guard`) on EXACT 10w/16cjk/64asc shifted by 1!
    with tempfile.TemporaryDirectory() as td_lg:
        td_lp = Path(td_lg)
        (td_lp / "mini.jsonl").write_text(
            json.dumps({"context": "p0 " + exact_10w + " t0", "input": "甲" + exact_16cjk + "乙", "answers": ["Z" + exact_64asc + "Y"]}) + "\n",
            encoding="utf-8",
        )
        lb_qs, lb_sh = collect_lb_leak_guard(td_lp)
        assert not _text_passes_leak_guard("shift1 " + exact_10w + " end", lb_qs, lb_sh), "data.py missed exact 10w shifted by 1!"
        assert not _text_passes_leak_guard("丙" + exact_16cjk + "丁", lb_qs, lb_sh), "data.py missed exact 16cjk shifted by 1!"
        assert not _text_passes_leak_guard("q" + exact_64asc + "w", lb_qs, lb_sh), "data.py missed exact 64asc shifted by 1!"
        assert _text_passes_leak_guard("completely unrelated clean training text with different words everywhere", lb_qs, lb_sh)

    # 4c) Codex Round-5: CJK Extension A (U+3400..U+340F, 16 chars) MUST be caught by BOTH audit_lineage & data.py!
    ext_a_16 = "".join(chr(0x3400 + i) for i in range(16))
    zidx_ext = ExactZeroBlindSpotIndex()
    zidx_ext.add_document("前" + ext_a_16 + "后", is_code=False)
    assert zidx_ext.query_text("左" + ext_a_16 + "右")["cjk16"] is True, "audit_lineage missed CJK Ext-A!"
    with tempfile.TemporaryDirectory() as td_ext:
        td_ep = Path(td_ext)
        (td_ep / "exta.jsonl").write_text(
            json.dumps({"context": "前" + ext_a_16 + "后", "input": "q", "answers": ["a"]}) + "\n",
            encoding="utf-8",
        )
        lb_qs_e, lb_sh_e = collect_lb_leak_guard(td_ep)
        assert not _text_passes_leak_guard("左" + ext_a_16 + "右", lb_qs_e, lb_sh_e), "data.py missed CJK Ext-A!"

    # 4d) Codex Round-5: ALL-PAIR CODE-SEAM counterexamples (exact 10w / 16cjk / 64asc straddling two adjacent `.py` files)!
    file_a = "# === alpha_mod.py ===\ndef tail_fn():\n    return seamw1 seamw2 seamw3 seamw4 seamw5\n"
    file_b = "# === beta_mod.py ===\ndef head_fn():\n    return seamw6 seamw7 seamw8\n"
    zidx_seam = ExactZeroBlindSpotIndex()
    zidx_seam.add_document(file_a, is_code=True)
    zidx_seam.add_document(file_b, is_code=True)
    # Word10 straddling end of file_a + header of file_b ("seamw1..seamw5" + "beta_mod py def head_fn return")
    seam_w10 = "seamw1 seamw2 seamw3 seamw4 seamw5 beta_mod py def head_fn return"
    res_sw = zidx_seam.query_text("prefix_x " + seam_w10 + " suffix_y")
    assert res_sw["word10"] is True and res_sw["code_seam_hit"] is True, f"Missed code word10 seam: {res_sw}"
    # Ascii64 straddling exact compact concatenation of file_a + file_b!
    comp_a = re.sub(r"\s+", "", file_a.lower())
    comp_b = re.sub(r"\s+", "", file_b.lower())
    seam_a64 = comp_a[-30:] + comp_b[:34]
    assert len(seam_a64) == 64
    res_sa = zidx_seam.query_text("!!!" + seam_a64 + "???")
    assert res_sa["ascii64"] is True and res_sa["code_seam_hit"] is True, f"Missed code ascii64 seam: {res_sa}"
    # CJK16 straddling two code files with CJK comments (even if English-only files sit between them!)
    file_ca = "# === c1.py ===\n# 东一二三四五六七\n"
    file_cb = "# === c2.py ===\n# 八九十百千万亿兆\n"
    zidx_seam.add_document(file_ca, is_code=True)
    zidx_seam.add_document(file_cb, is_code=True)
    res_sc = zidx_seam.query_text("甲" + "东一二三四五六七八九十百千万亿兆" + "乙")
    assert res_sc["cjk16"] is True and res_sc["code_seam_hit"] is True, f"Missed code cjk16 seam: {res_sc}"

    # 4e) Codex Round-6 Counterexample 1: 5,992 synthetic code units + 5 short CJK units + 5-file-spanning 16-CJK query!
    zidx_big = ExactZeroBlindSpotIndex()
    # 5 short CJK files whose concatenation spans 16 CJK chars across 5 files (3+3+3+3+4 = 16)
    zidx_big.add_document("# === s1.py ===\n# 东一二\n", is_code=True)
    zidx_big.add_document("# === s2.py ===\n# 三四五\n", is_code=True)
    zidx_big.add_document("# === s3.py ===\n# 六七八\n", is_code=True)
    zidx_big.add_document("# === s4.py ===\n# 九十百\n", is_code=True)
    zidx_big.add_document("# === s5.py ===\n# 千万亿兆\n", is_code=True)
    # Plus 5,987 distinct long CJK files (>=16 CJK chars each) to match the exact 5,992-file scale that broke the 250k cap!
    for fi in range(5987):
        base_ch = 0x4E10 + (fi % 18000)
        body = "".join(chr(base_ch + ((k + fi) % 97)) for k in range(18))
        zidx_big.add_document(f"# === m{fi}.py ===\n# {body}\n", is_code=True)
    res_5file = zidx_big.query_text("甲东一二三四五六七八九十百千万亿兆乙")
    assert res_5file["cjk16"] is True and res_5file["code_seam_hit"] is True, f"Missed 5-file 5992-scale CJK seam: {res_5file}"

    # 4f) Codex Round-6 Counterexample 2: `[:55000]` truncation slicing trailing `foobar` -> `foo` (both intra-file AND cross-seam)!
    zidx_tr = ExactZeroBlindSpotIndex()
    zidx_tr.add_document("# === ta.py ===\n" + "w0 w1 w2 w3 w4 w5 w6 w7 w8 foobar\n", is_code=True)
    zidx_tr.add_document("# === tb.py ===\ndef gx(): return z1 z2 z3 z4 z5 z6 z7 z8\n", is_code=True)
    # Intra-file truncation: `w0..w8 foo` (truncated from `foobar`) MUST be caught!
    res_tri = zidx_tr.query_text("lead " + "w0 w1 w2 w3 w4 w5 w6 w7 w8 foo" + " tail")
    assert res_tri["word10"] is True and res_tri["trunc_word_hit"] is True, f"Missed intra-file trunc word: {res_tri}"
    # Cross-seam truncation: tail of `ta.py` + truncated `tb` -> `w2..w8 foobar t` (k=1) and `w4..w8 foobar tb py de` (k=3)!
    res_trs1 = zidx_tr.query_text("w1 w2 w3 w4 w5 w6 w7 w8 foobar t")
    assert res_trs1["word10"] is True and res_trs1["trunc_word_hit"] is True, f"Missed cross-seam k=1 trunc word: {res_trs1}"
    res_trs3 = zidx_tr.query_text("w3 w4 w5 w6 w7 w8 foobar tb py de")
    assert res_trs3["word10"] is True and res_trs3["trunc_word_hit"] is True, f"Missed cross-seam k=3 trunc word: {res_trs3}"

    # 5) Truncate-before-chat check with lightweight mock tokenizer
    class _MockTok:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]
        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(i) for i in ids)
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
            return [999] + [ord(c) for c in msgs[-1]["content"]] + [998]

    mtok = _MockTok()
    ids_raw, rl_r, tr_r = format_lb_prompt_upstream(mtok, "lcc", "{context}", {"context": "A" * 50 + "B" * 50}, max_ctx=20)
    assert tr_r and rl_r == 100 and len(ids_raw) == 20 and ids_raw[0] == ord("A") and ids_raw[-1] == ord("B")
    ids_chat, rl_c, tr_c = format_lb_prompt_upstream(mtok, "qasper", "{context}", {"context": "A" * 50 + "B" * 50}, max_ctx=20)
    assert tr_c and rl_c == 100 and ids_chat[0] == 999 and ids_chat[-1] == 998 and len(ids_chat) == 22


def test_crash_resume_lock_auth_and_paired_bootstrap():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1) Platform & Split-specific Auth-first check: Linux-only + primary/secondary + release_manifest + no overwrite!
        man_p = td_p / "manifest.json"
        man_p.write_text("{}", encoding="utf-8")
        rel_p = td_p / "release.json"
        rel_p.write_text("{}", encoding="utf-8")
        import pccm.eval_suite as _es_plat
        orig_plat = _es_plat.sys.platform
        try:
            # Non-Linux MUST refuse --mode heldout immediately!
            _es_plat.sys.platform = "win32"
            try:
                validate_cli_args_pre_io(SimpleNamespace(
                    mode="heldout", heldout_split="primary", unlock_heldout_primary=True, unlock_heldout_secondary=False,
                    lineage_manifest=str(man_p), release_manifest=str(rel_p), overwrite=False, ckpt="x.pt", model=None, system="pccm_l1",
                ))
                raise AssertionError("Allowed --mode heldout on win32!")
            except RuntimeError:
                pass
            # Under Linux: split-specific flags, release_manifest, and --overwrite checks MUST all fire!
            _es_plat.sys.platform = "linux"
            for bad_args in (
                SimpleNamespace(mode="heldout", heldout_split="primary", unlock_heldout_primary=False, unlock_heldout_secondary=False, lineage_manifest=str(man_p), release_manifest=str(rel_p), overwrite=False, ckpt="x.pt", model=None, system="pccm_l1"),
                SimpleNamespace(mode="heldout", heldout_split="secondary", unlock_heldout_primary=True, unlock_heldout_secondary=False, lineage_manifest=str(man_p), release_manifest=str(rel_p), overwrite=False, ckpt="x.pt", model=None, system="pccm_l1"),
                SimpleNamespace(mode="heldout", heldout_split="primary", unlock_heldout_primary=False, unlock_heldout_secondary=True, lineage_manifest=str(man_p), release_manifest=str(rel_p), overwrite=False, ckpt="x.pt", model=None, system="pccm_l1"),
            ):
                try:
                    validate_cli_args_pre_io(bad_args)
                    raise AssertionError(f"Authorized bad split args: {bad_args}")
                except RuntimeError:
                    pass
            # Missing release_manifest, malformed expected_release_manifest_sha256, & --overwrite forbidden on heldout!
            rel_sha_dummy = "a" * 64
            for bad_v in (
                SimpleNamespace(mode="heldout", heldout_split="primary", unlock_heldout_primary=True, unlock_heldout_secondary=False, lineage_manifest=str(man_p), release_manifest=None, expected_release_manifest_sha256=rel_sha_dummy, overwrite=False, ckpt="x.pt", model=None, system="pccm_l1", out=str(td_p / "o.json")),
                SimpleNamespace(mode="heldout", heldout_split="primary", unlock_heldout_primary=True, unlock_heldout_secondary=False, lineage_manifest=str(man_p), release_manifest=str(rel_p), expected_release_manifest_sha256="not-64-hex", overwrite=False, ckpt="x.pt", model=None, system="pccm_l1", out=str(td_p / "o.json")),
                SimpleNamespace(mode="heldout", heldout_split="primary", unlock_heldout_primary=True, unlock_heldout_secondary=False, lineage_manifest=str(man_p), release_manifest=str(rel_p), expected_release_manifest_sha256=rel_sha_dummy, overwrite=True, ckpt="x.pt", model=None, system="pccm_l1", out=str(td_p / "o.json")),
            ):
                try:
                    validate_cli_args_pre_io(bad_v)
                    raise AssertionError(f"Allowed invalid heldout CLI args: {bad_v}")
                except ValueError:
                    pass
            # Codex Round-7 & Round-8: Real live-code synthetic release manifest + FIXED external trusted lockfile!
            import pccm.frozen_registry as _fr_mod
            from pccm.frozen_registry import (
                FROZEN_BASE_MODELS_SHA256,
                FROZEN_BOOT_N,
                FROZEN_BOOT_SEED,
                FROZEN_CHECKPOINTS_SHA256,
                FROZEN_ITEM_TIMEOUT_S,
                FROZEN_LINEAGE_MANIFEST_SCHEMA,
                FROZEN_LINEAGE_MANIFEST_SHA256,
                FROZEN_MARGIN_PTS,
                FROZEN_METRIC_PACKAGE_VERSIONS,
                FROZEN_SINGLE_TURN_BUDGET_MAX,
                PREREGISTERED_STAGE12_MATRIX,
                UPSTREAM_REF_EXPECTED_SHA256,
                compute_pccm_code_identity,
                sha256_file_exact,
            )
            _live_csha, _live_cfiles = compute_pccm_code_identity()
            _valid_rel = dict(
                schema_version="pccm_stage12_release_manifest_v1",
                release_version="test_syn",
                official_platform="linux",
                approved_lineage_manifest_schema=FROZEN_LINEAGE_MANIFEST_SCHEMA,
                approved_lineage_manifest_sha256=FROZEN_LINEAGE_MANIFEST_SHA256,
                approved_code_sha256=_live_csha,
                approved_code_files_sha256=_live_cfiles,
                approved_upstream_ref_sha256=dict(UPSTREAM_REF_EXPECTED_SHA256),
                approved_base_models_sha256=dict(FROZEN_BASE_MODELS_SHA256),
                approved_checkpoints_sha256=dict(FROZEN_CHECKPOINTS_SHA256),
                approved_metric_package_versions=dict(FROZEN_METRIC_PACKAGE_VERSIONS),
                approved_stage12_matrix=list(PREREGISTERED_STAGE12_MATRIX),
                approved_item_timeout_s=FROZEN_ITEM_TIMEOUT_S,
                approved_single_turn_budget_max=FROZEN_SINGLE_TURN_BUDGET_MAX,
                approved_boot_n=FROZEN_BOOT_N,
                approved_boot_seed=FROZEN_BOOT_SEED,
                approved_margin_pts=FROZEN_MARGIN_PTS,
            )
            rel_valid_p = td_p / "valid_rel.json"
            rel_valid_p.write_text(json.dumps(_valid_rel), encoding="utf-8")
            rel_valid_sha = sha256_file_exact(rel_valid_p)
            rel_lock_p = td_p / "stage12_release_manifest.sha256"
            rel_lock_p.write_text(f"{rel_valid_sha}  stage12_release_manifest.json\n", encoding="utf-8")
            _orig_lock_p = _fr_mod.TRUSTED_RELEASE_LOCKFILE_PATH
            _fr_mod.TRUSTED_RELEASE_LOCKFILE_PATH = rel_lock_p
            try:
                # (a) Tampered platform/matrix -> MUST fail inside validate_cli_args_pre_io under BOTH old SHA and tampered SHA!
                rel_bad_p = td_p / "bad_rel.json"
                rel_bad_p.write_text(json.dumps(dict(_valid_rel, official_platform="windows", approved_stage12_matrix=[])), encoding="utf-8")
                rel_bad_sha = sha256_file_exact(rel_bad_p)
                # (a2) Codex Round-8: Whitespace-only tamper WITH self-computed CLI SHA -> MUST fail vs fixed lockfile!
                rel_ws_p = td_p / "ws_rel.json"
                rel_ws_p.write_text(rel_valid_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
                rel_ws_sha = sha256_file_exact(rel_ws_p)
                for _rp_t, _use_sha in (
                    (rel_bad_p, rel_valid_sha), (rel_bad_p, rel_bad_sha),
                    (rel_ws_p, rel_valid_sha), (rel_ws_p, rel_ws_sha), (rel_ws_p, None),
                ):
                    try:
                        validate_cli_args_pre_io(SimpleNamespace(
                            mode="heldout", heldout_split="primary", unlock_heldout_primary=True, unlock_heldout_secondary=False,
                            lineage_manifest=str(man_p), release_manifest=str(_rp_t), expected_release_manifest_sha256=_use_sha,
                            overwrite=False, ckpt="x.pt", model=None, system="pccm_l1", out=str(td_p / "unsupervised.json"),
                            heartbeat_file=None, supervisor_pid=None, supervisor_token=None,
                        ))
                        raise AssertionError(f"validate_cli_args_pre_io accepted tampered release manifest ({_rp_t.name}, {_use_sha})!")
                    except RuntimeError as _exc:
                        assert "PRE-REGISTRATION BLOCK" in str(_exc)
                # (a3) Codex Round-8: `approved_margin_pts = "NaN"` -> MUST fail semantic finite-number check even if locked!
                rel_nan_p = td_p / "nan_rel.json"
                rel_nan_p.write_text(json.dumps(dict(_valid_rel, approved_margin_pts="NaN")), encoding="utf-8")
                rel_nan_sha = sha256_file_exact(rel_nan_p)
                rel_lock_p.write_text(f"{rel_nan_sha}  stage12_release_manifest.json\n", encoding="utf-8")
                try:
                    validate_cli_args_pre_io(SimpleNamespace(
                        mode="heldout", heldout_split="primary", unlock_heldout_primary=True, unlock_heldout_secondary=False,
                        lineage_manifest=str(man_p), release_manifest=str(rel_nan_p), expected_release_manifest_sha256=rel_nan_sha,
                        overwrite=False, ckpt="x.pt", model=None, system="pccm_l1", out=str(td_p / "unsupervised.json"),
                        heartbeat_file=None, supervisor_pid=None, supervisor_token=None,
                    ))
                    raise AssertionError("validate_cli_args_pre_io accepted approved_margin_pts='NaN'!")
                except RuntimeError as _exc:
                    assert "approved_margin_pts" in str(_exc)
                rel_lock_p.write_text(f"{rel_valid_sha}  stage12_release_manifest.json\n", encoding="utf-8")

                # (b) Valid release manifest matching fixed lockfile (with OR without CLI SHA), but UNSUPERVISED -> MUST hit supervisor handshake!
                for _cli_sha in (rel_valid_sha, None):
                    try:
                        validate_cli_args_pre_io(SimpleNamespace(
                            mode="heldout", heldout_split="primary", unlock_heldout_primary=True, unlock_heldout_secondary=False,
                            lineage_manifest=str(man_p), release_manifest=str(rel_valid_p), expected_release_manifest_sha256=_cli_sha,
                            overwrite=False, ckpt="x.pt", model=None, system="pccm_l1", out=str(td_p / "unsupervised.json"),
                            heartbeat_file=None, supervisor_pid=None, supervisor_token=None,
                        ))
                        raise AssertionError("Allowed UNSUPERVISED Linux heldout launch!")
                    except RuntimeError as _exc:
                        assert "active supervisor" in str(_exc).lower()
            finally:
                _fr_mod.TRUSTED_RELEASE_LOCKFILE_PATH = _orig_lock_p
        finally:
            _es_plat.sys.platform = orig_plat

        # 2) Manifest-driven select_strictly_unseen_longbench enforcement
        jl = td_p / "trec.jsonl"
        rows = [{"_id": f"id_{i}", "context": f"doc_{i}", "input": f"q_{i}", "answers": ["City"]} for i in range(40)]
        jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        fsha = _sha256_file_data(jl)
        # Deliberately cluster 30 items into 2 clusters (cluster A = 15 items, cluster B = 15 items) for Codex tamper test!
        man = dict(
            schema_version="pccm_lineage_manifest_v2",
            eligible_tasks=["trec"],
            secondary_eligible_tasks=[],
            tasks=dict(
                trec=dict(
                    file_sha256=fsha,
                    n_avail=30,
                    eligible_30=True,
                    eligible_secondary_30=False,
                    excluded_indices=list(range(10)),
                    primary_indices=list(range(10, 40)),
                    primary_ids=[f"id_{i}" for i in range(10, 40)],
                    primary_doc_clusters=(["cl_A"] * 15 + ["cl_B"] * 15),
                    secondary_indices=[],
                    secondary_ids=[],
                    secondary_doc_clusters=[],
                    avail_indices=list(range(10, 40)),
                )
            ),
        )
        man_p.write_text(json.dumps(man), encoding="utf-8")
        its, ch = select_strictly_unseen_longbench(jl, per_task=30, unlock_heldout=True, manifest_path=man_p, split="primary")
        assert len(its) == 30 and ch == list(range(10, 40))

        # 3) Crash / orphan-runmeta / duplicate-key / missing-newline / prompt-hash-reverify / lock dry run!
        out_j = td_p / "eval_out.json"
        meta = dict(
            mode="heldout", system="pccm_l1", ckpt_sha256="aaa", model_identity_sha256={"config.json": "m1"},
            code_sha256="bbb", release_manifest_sha256="1" * 64,
            upstream_ref_sha256={"metrics.py": "u1"}, lineage_manifest_sha256="ccc",
            metric_package_versions={"rouge": "1.0.1"}, per_task=30, heldout_split="primary",
            single_turn_budget_max=2048, blind_mode=True,
        )
        lg1 = ItemLogger(out_j, run_id="run1", system="pccm_l1", expected_meta=meta, resume=False)
        try:
            _ = ItemLogger(out_j, run_id="run1", system="pccm_l1", expected_meta=meta, resume=True)
            raise AssertionError("Concurrent lock acquisition succeeded!")
        except RuntimeError:
            pass
        p10 = prompt_sha256_hex([1, 2, 3])
        lg1.log(dict(task="trec", example_id="id_10", turn=0, prompt_sha256=p10, raw_pred="City"))
        lg1.close()

        # Codex Round-8: Resuming an existing ledger with a DIFFERENT `release_manifest_sha256` MUST fail BEFORE reusing any item!
        try:
            _ = ItemLogger(
                out_j, run_id="run1", system="pccm_l1",
                expected_meta=dict(meta, release_manifest_sha256="2" * 64), resume=True,
            )
            raise AssertionError("ItemLogger resumed ledger from a different release_manifest_sha256!")
        except RuntimeError as _exc:
            assert "release_manifest_sha256" in str(_exc)

        # Codex Round-4: Deleting `.runmeta.json` MUST block `--resume`!
        meta_backup = out_j.with_suffix(".runmeta.json").read_bytes()
        out_j.with_suffix(".runmeta.json").unlink()
        try:
            _ = ItemLogger(out_j, run_id="run1", system="pccm_l1", expected_meta=meta, resume=True)
            raise AssertionError("Adopted orphan JSONL without .runmeta.json!")
        except RuntimeError:
            pass
        out_j.with_suffix(".runmeta.json").write_bytes(meta_backup)

        # Codex Round-4: Valid trailing line MISSING '\n' MUST be repaired before append!
        jp = out_j.with_suffix(".items.jsonl")
        jp.write_bytes(jp.read_bytes().rstrip(b"\r\n"))
        lg_nl = ItemLogger(out_j, run_id="run1", system="pccm_l1", expected_meta=meta, resume=True)
        assert lg_nl.repaired_missing_newline is True
        # Prompt SHA-256 verification on resumed item!
        assert lg_nl.get_completed_verified("trec", "id_10", p10, turn=0) is not None
        try:
            lg_nl.get_completed_verified("trec", "id_10", prompt_sha256_hex([9, 9, 9]), turn=0)
            raise AssertionError("Missed prompt_sha256 mismatch on resume!")
        except RuntimeError:
            pass
        lg_nl.log(dict(task="trec", example_id="id_11", turn=0, prompt_sha256=prompt_sha256_hex([4, 5, 6]), raw_pred="State"))
        lg_nl.close()
        parsed_nl = [json.loads(x) for x in jp.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(parsed_nl) == 2

        # Codex Round-4: Duplicate key in existing JSONL MUST fail in BOTH ItemLogger AND load_items_jsonl_strict!
        dup_bak = jp.read_bytes()
        with jp.open("ab") as af:
            af.write(jp.read_bytes().splitlines()[0] + b"\n")
        try:
            _ = ItemLogger(out_j, run_id="run1", system="pccm_l1", expected_meta=meta, resume=True)
            raise AssertionError("ItemLogger accepted duplicate key!")
        except RuntimeError:
            pass
        try:
            _ = load_items_jsonl_strict(jp)
            raise AssertionError("load_items_jsonl_strict accepted duplicate key!")
        except ValueError:
            pass
        jp.write_bytes(dup_bak)

        # Simulated partial trailing line crash -> truncated cleanly!
        with jp.open("ab") as af:
            af.write(b'{"task": "trec", "example_id": "id_12", "raw_pred": ')
        lg_cr = ItemLogger(out_j, run_id="run1", system="pccm_l1", expected_meta=meta, resume=True)
        assert lg_cr.recovered_partial_tail is True and len(lg_cr.completed) == 2
        lg_cr.close()

        # 4) ALL THREE CODEX ROUND-4 ADJUDICATOR VERDICT COUNTEREXAMPLES!
        # Counterexample A: Candidate overwrites `doc_cluster` in JSONL -> MUST be ignored (manifest cluster wins -> FAIL)!
        # Cluster A (+2 pts), Cluster B (-8 pts) -> with 2 manifest clusters, 25% of boots draw (B,B)=-8 -> LB=-8 < -3 -> FAIL!
        cand_a, ref_a = {}, {}
        for idx_i, i in enumerate(range(10, 40)):
            psha = prompt_sha256_hex([i, i + 100])
            sc_c = 0.82 if idx_i < 15 else 0.72
            sc_r = 0.80
            # Candidate tries to spoof doc_cluster to unique per-item IDs or all-same!
            cand_a[("trec", f"id_{i}")] = dict(score=sc_c, status="ok", raw_pred="City", prompt_sha256=psha, doc_cluster="SPOOF_ALL_SAME")
            ref_a[("trec", f"id_{i}")] = dict(score=sc_r, status="ok", raw_pred="City", prompt_sha256=psha, doc_cluster="SPOOF_ALL_SAME")
        res_a = paired_doc_clustered_bootstrap(cand_a, ref_a, man, ["trec"], n_boot=5000, seed=20261212)
        assert res_a["verdict"] == "FAIL" and res_a["g1_non_inferiority_pass"] is False and res_a["per_task"]["trec"]["n_doc_clusters"] == 2

        # Counterexample B: Both sides fail ALL items (0 valid pairs) -> Primary MUST be INVALID, Sensitivity MUST be N/A!
        cand_b, ref_b = {}, {}
        for i in range(10, 40):
            psha = prompt_sha256_hex([i, i + 200])
            cand_b[("trec", f"id_{i}")] = dict(score=0.0, status="oom", raw_pred="", prompt_sha256=psha)
            ref_b[("trec", f"id_{i}")] = dict(score=0.0, status="oom", raw_pred="", prompt_sha256=psha)
        res_b_pri = paired_doc_clustered_bootstrap(cand_b, ref_b, man, ["trec"], n_boot=1000, seed=20261212, both_ok_only=False)
        res_b_sen = paired_doc_clustered_bootstrap(cand_b, ref_b, man, ["trec"], n_boot=1000, seed=20261212, both_ok_only=True)
        assert res_b_pri["verdict"] == "INVALID" and res_b_pri["g1_non_inferiority_pass"] is False
        assert res_b_sen["verdict"] == "N/A" and res_b_sen["g1_non_inferiority_pass"] is None

        # Counterexample C: Exact mathematical -3.0 (`0.28` vs `0.31`, float diff -2.9999999999999973) -> MUST BE FAIL!
        cand_c, ref_c = {}, {}
        for i in range(10, 40):
            psha = prompt_sha256_hex([i, i + 300])
            cand_c[("trec", f"id_{i}")] = dict(score=0.28, status="ok", raw_pred="City", prompt_sha256=psha)
            ref_c[("trec", f"id_{i}")] = dict(score=0.31, status="ok", raw_pred="City", prompt_sha256=psha)
        res_c = paired_doc_clustered_bootstrap(cand_c, ref_c, man, ["trec"], n_boot=2000, seed=20261212)
        assert res_c["verdict"] == "FAIL" and res_c["g1_non_inferiority_pass"] is False, f"Exact -3.0 wrongly passed: {res_c}"

        # Codex Round-5: Strict schema / trailing-newline / missing-status / missing-raw_pred / NaN-timeout checks!
        for bad_rec in (
            dict(score=0.28, status="ok", raw_pred="City", prompt_sha256="short16"),
            dict(score=0.28, status="ok", raw_pred="City", prompt_sha256=prompt_sha256_hex([1]) + "\n"),  # trailing \n!
            dict(score=0.28, raw_pred="City", prompt_sha256=prompt_sha256_hex([10, 310])),  # missing status!
            dict(score=0.28, status="ok", prompt_sha256=prompt_sha256_hex([10, 310])),  # missing raw_pred!
            dict(score=0.28, status="ok", raw_pred="   ", prompt_sha256=prompt_sha256_hex([10, 310])),  # ok with empty pred!
            dict(score=0.0, status="empty_output", raw_pred="City", prompt_sha256=prompt_sha256_hex([10, 310])),  # empty_output with text!
        ):
            bad_c = dict(cand_c)
            bad_c[("trec", "id_10")] = bad_rec
            try:
                paired_doc_clustered_bootstrap(bad_c, ref_c, man, ["trec"], n_boot=100, seed=20261212)
                raise AssertionError(f"Accepted malformed record: {bad_rec}")
            except ValueError:
                pass
        try:
            verify_runmeta_pair(meta, meta, manifest_sha256="ccc")
            raise AssertionError("Accepted identical or incomplete cand/ref runmeta!")
        except ValueError:
            pass

        # Pre-registration launch checks: wrong manifest SHA, NaN/inf/<=0 timeout MUST be rejected!
        from pccm.frozen_registry import FROZEN_METRIC_PACKAGE_VERSIONS, verify_preregistered_heldout_launch
        from pccm.eval_suite import run_with_hard_timeout
        bad_man = Path(td) / "bad_manifest.json"
        bad_man.write_text("{}", encoding="utf-8")
        try:
            verify_preregistered_heldout_launch(
                manifest_path=bad_man, model_path=Path(td), ckpt_path=None,
                metric_versions=FROZEN_METRIC_PACKAGE_VERSIONS, system="native_gpu",
            )
            raise AssertionError("Accepted mismatched manifest SHA-256!")
        except RuntimeError:
            pass
        for bad_to in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
            try:
                verify_preregistered_heldout_launch(
                    manifest_path=bad_man, model_path=Path(td), ckpt_path=None,
                    metric_versions=FROZEN_METRIC_PACKAGE_VERSIONS, system="native_gpu",
                    item_timeout_s=bad_to,
                )
                raise AssertionError(f"Accepted invalid timeout={bad_to}!")
            except RuntimeError:
                pass
            try:
                run_with_hard_timeout(bad_to, lambda dl: 1)
                raise AssertionError(f"run_with_hard_timeout accepted invalid timeout={bad_to}!")
            except RuntimeError:
                pass

        # Codex Round-5: Hard wall-clock timeout — (1) last-step post-sync overrun (182s > 180s), (2) stuck call watchdog!
        import pccm.eval_suite as _es
        orig_pc = _es.time.perf_counter
        ticks = iter([1000.0, 1182.0, 1182.0])  # start=1000.0 -> deadline=1180.0; finishes at 1182.0!
        _es.time.perf_counter = lambda: next(ticks)
        try:
            try:
                run_with_hard_timeout(180.0, lambda dl: "late_ok")
                raise AssertionError("Last-step 182s overrun was NOT caught as TimeoutError!")
            except TimeoutError:
                pass
        finally:
            _es.time.perf_counter = orig_pc

        # Real watchdog test:
        #   - On Linux: SIGALRM synchronously interrupts BOTH sleep & busy loop on main thread (zero leaked thread!).
        #   - On Windows: busy loop exits cleanly -> TimeoutError; uninterruptible C sleep -> UnstoppedTimeoutWorkerError (halts dispatch!).
        from pccm.eval_suite import UnstoppedTimeoutWorkerError
        t_start = time.perf_counter()
        if sys.platform.startswith("linux"):
            try:
                run_with_hard_timeout(0.15, lambda dl: time.sleep(3.0))
                raise AssertionError("Hung sleep was NOT interrupted by SIGALRM on Linux!")
            except TimeoutError:
                assert (time.perf_counter() - t_start) < 1.5
        else:
            try:
                run_with_hard_timeout(0.10, lambda dl: time.sleep(1.2))
                raise AssertionError("Unstopped Windows sleep did NOT halt dispatch!")
            except (UnstoppedTimeoutWorkerError, TimeoutError):
                assert (time.perf_counter() - t_start) < 1.5
        t_start2 = time.perf_counter()
        def _busy_loop(dl):
            x = 0
            while True:
                x += 1
        try:
            run_with_hard_timeout(0.15, _busy_loop)
            raise AssertionError("Hung CPU loop was NOT interrupted by hard timeout watchdog!")
        except TimeoutError:
            assert (time.perf_counter() - t_start2) < 1.5

        # Codex Round-7: Supervisor forwarded-flag conflict rejection + A/B cross-heartbeat attribution refusal (works on ALL OSes!)
        from pccm.run_heldout_supervised import (
            _record_killed_item_timeout,
            validate_and_build_supervised_cmd,
        )
        out_a = td_p / "sys_a.json"
        hb_a = out_a.with_suffix(".heartbeat.json")
        # 1) Conflicting forwarded flags (including argparse prefix abbreviations!) MUST be rejected!
        for bad_fwd in (
            ["--mode", "heldout", "--out", str(td_p / "sys_b.json")],
            ["--mode", "heldout", f"--out={td_p / 'sys_b.json'}"],
            ["--mode", "heldout", "--ou", str(td_p / "sys_b.json")],
            ["--mode", "heldout", "--heartbeat-file", str(td_p / "other.hb")],
            ["--mode", "heldout", "--heartbeat-fil", str(td_p / "other.hb")],
            ["--mode", "heldout", "--item-timeout-s", "999"],
            ["--mode", "heldout", "--item-timeout", "999"],
            ["--mode", "heldout", "--supervisor-pid", "12345"],
            ["--mode", "heldout", "--supervisor-token", "fake"],
            ["--mode", "heldout", "--"],
        ):
            try:
                validate_and_build_supervised_cmd(out_a, hb_a, 180.0, bad_fwd, supervisor_pid=100, supervisor_token="t" * 48)
                raise AssertionError(f"Supervisor accepted conflicting forwarded flag: {bad_fwd}")
            except ValueError:
                pass

        # 2) Codex Round-7 A/B cross-heartbeat attribution test: B's `pccm_l1` heartbeat handed to A's `native_gpu` ledger!
        # MUST raise ValueError, write 0 records to A, and leave item pending when A resumes!
        meta_a = dict(
            run_id="run_A_native", mode="heldout", system="native_gpu",
            preregistered_system_key="7b_native_gpu", code_sha256="a" * 64,
            lineage_manifest_sha256="b" * 64, heldout_split="primary", blind_mode=True,
            per_task=30, item_timeout_s=180.0,
        )
        lg_a = ItemLogger(out_a, run_id=meta_a["run_id"], system=meta_a["system"], expected_meta=meta_a, resume=False)
        lg_a.close()
        hb_from_b = dict(
            active=True, pid=99999, supervisor_pid=100, supervisor_token="t" * 48,
            out_path=str(out_a.resolve()), run_id="run_B_pccm", system="pccm_l1",
            heldout_split="primary", task="trec", split="primary", example_id="ex_cross_1",
            line_idx=0, prompt_sha256=prompt_sha256_hex([42, 99]), started_epoch_s=time.time() - 500.0,
        )
        try:
            _record_killed_item_timeout(out_a, hb_from_b, 180.0, expected_supervisor_pid=100, expected_supervisor_token="t" * 48)
            raise AssertionError("Cross-heartbeat from B was erroneously attributed to A!")
        except ValueError:
            pass
        # Verify 0 records written to A, and A resume still sees `ex_cross_1` as NOT completed!
        assert out_a.with_suffix(".items.jsonl").read_text(encoding="utf-8").strip() == ""
        lg_a_res = ItemLogger(out_a, run_id=meta_a["run_id"], system=meta_a["system"], expected_meta=meta_a, resume=True)
        assert lg_a_res.get_completed("trec", "ex_cross_1", turn=0) is None
        lg_a_res.close()

        # Codex Round-6 & Round-7: Linux external process supervisor REAL native-blocking, duplicate-launch & SIGTERM teardown tests!
        if sys.platform.startswith("linux"):
            import os, signal, subprocess
            from pccm.eval_suite import _acquire_exclusive_lock, _release_exclusive_lock
            from pccm.run_heldout_supervised import supervise_heldout_subprocess

            # 3) Duplicate supervisor launch MUST fail BEFORE touching or unlinking active heartbeat!
            dup_out = td_p / "dup_sup.json"
            dup_hb = dup_out.with_suffix(".heartbeat.json")
            dup_hb_bytes = b'{"active": true, "sentinel": "LIVE_SUP_1"}'
            dup_hb.write_bytes(dup_hb_bytes)
            sup1_lock = _acquire_exclusive_lock(dup_out.with_suffix(".supervisor.lock"))
            try:
                try:
                    supervise_heldout_subprocess(
                        [sys.executable, "-c", "pass"], out_path=dup_out, heartbeat_path=dup_hb,
                        item_timeout_s=0.5, kill_grace_s=0.1, poll_interval_s=0.05,
                    )
                    raise AssertionError("Duplicate supervisor succeeded while first supervisor held lock!")
                except RuntimeError:
                    pass
                assert dup_hb.exists() and dup_hb.read_bytes() == dup_hb_bytes, "Duplicate supervisor deleted/modified active heartbeat!"
            finally:
                _release_exclusive_lock(sup1_lock, dup_out.with_suffix(".supervisor.lock"))

            # 4) Supervisor SIGTERM interrupt MUST kill active child process group before exiting!
            term_out = td_p / "term_sup.json"
            term_hb = term_out.with_suffix(".heartbeat.json")
            child_pid_file = td_p / "term_child.pid"
            hang_child = td_p / "hang_only_child.py"
            hang_child.write_text(
                "import os, sys, time; from pathlib import Path\n"
                f"Path({repr(str(child_pid_file))}).write_text(str(os.getpid()))\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            sup_runner_py = td_p / "run_sup_for_term.py"
            sup_runner_py.write_text(
                f"import sys; from pathlib import Path\n"
                f"sys.path.insert(0, {repr(str(Path(__file__).resolve().parent.parent))})\n"
                f"from pccm.run_heldout_supervised import supervise_heldout_subprocess\n"
                f"supervise_heldout_subprocess([sys.executable, '-u', {repr(str(hang_child))}], "
                f"Path({repr(str(term_out))}), Path({repr(str(term_hb))}), item_timeout_s=60.0, kill_grace_s=5.0, poll_interval_s=0.05)\n",
                encoding="utf-8",
            )
            sup_proc = subprocess.Popen([sys.executable, "-u", str(sup_runner_py)])
            try:
                t_wait = time.perf_counter()
                while (not child_pid_file.exists()) and (time.perf_counter() - t_wait < 30.0):
                    if sup_proc.poll() is not None:
                        raise AssertionError(f"Supervisor runner exited prematurely with rc={sup_proc.returncode}")
                    time.sleep(0.05)
                assert child_pid_file.exists(), "Term-test child never wrote PID within 30s!"
                cpid = int(child_pid_file.read_text().strip())
                sup_proc.send_signal(signal.SIGTERM)
                sup_proc.wait(timeout=10.0)
                # Confirm child PID is ALREADY DEAD right after supervisor exits!
                try:
                    os.kill(cpid, 0)
                    raise AssertionError(f"Child PID {cpid} survived parent supervisor SIGTERM!")
                except ProcessLookupError:
                    pass
            finally:
                if sup_proc.poll() is None:
                    sup_proc.kill()
                    sup_proc.wait(timeout=5.0)

            # 5) Real Linux native-blocking `libc.sleep(10)` supervisor SIGKILL + wait() + attributed timeout + resume item_1!
            sup_out = td_p / "sup_test.json"
            sup_hb = sup_out.with_suffix(".heartbeat.json")
            sup_meta_obj = dict(
                run_id="sup_run_1", mode="heldout", system="native_gpu",
                preregistered_system_key="7b_native_gpu", code_sha256="a" * 64,
                lineage_manifest_sha256="b" * 64, heldout_split="primary", blind_mode=True,
                per_task=30, item_timeout_s=0.3,
            )
            child_py = td_p / "mock_native_hang_child.py"
            child_py.write_text(
                "import ctypes, json, os, signal, sys, time\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {repr(str(Path(__file__).resolve().parent.parent))})\n"
                "from pccm.eval_suite import ItemLogger, _verify_live_supervisor_handshake, prompt_sha256_hex\n"
                "from pccm.train import atomic_json\n"
                f"meta = {repr(sup_meta_obj)}\n"
                "out_p = Path(sys.argv[1]); is_res = ('--resume' in sys.argv)\n"
                "hb_p = Path(sys.argv[sys.argv.index('--heartbeat-file') + 1])\n"
                "sup_pid = int(sys.argv[sys.argv.index('--supervisor-pid') + 1])\n"
                "sup_tok = sys.argv[sys.argv.index('--supervisor-token') + 1]\n"
                "_verify_live_supervisor_handshake(out_p, str(hb_p), sup_pid, sup_tok)\n"
                "lg = ItemLogger(out_p, run_id=meta['run_id'], system=meta['system'], expected_meta=meta, resume=is_res)\n"
                "try:\n"
                "    for idx in (0, 1):\n"
                "        eid = f'item_{idx}'; psha = prompt_sha256_hex([idx, 77])\n"
                "        if lg.get_completed('trec', eid, turn=0) is not None: continue\n"
                "        atomic_json(hb_p, dict(active=True, pid=os.getpid(), supervisor_pid=sup_pid, supervisor_token=sup_tok, out_path=str(out_p.resolve()), run_id=meta['run_id'], system=meta['system'], heldout_split=meta['heldout_split'], task='trec', split='primary', example_id=eid, line_idx=idx, prompt_sha256=psha, started_epoch_s=time.time()))\n"
                "        if idx == 0:\n"
                "            signal.signal(signal.SIGALRM, signal.SIG_IGN)\n"
                "            ctypes.CDLL('libc.so.6').sleep(10)\n"
                "        lg.log(dict(task='trec', split='primary', example_id=eid, line_idx=idx, prompt_sha256=psha, status='ok', raw_pred='OK_NEXT', raw_len=10, prompt_len=10, truncated=False, gen_toks=2, stop_reason='eos', error_msg=None, engine_path='mock', sel_len=10, prefill_s=0.01, decode_s=0.01))\n"
                "        atomic_json(hb_p, dict(active=False, pid=os.getpid()))\n"
                "finally:\n"
                "    lg.close()\n",
                encoding="utf-8",
            )
            sup_res = supervise_heldout_subprocess(
                [sys.executable, "-u", str(child_py), str(sup_out)],
                out_path=sup_out, heartbeat_path=sup_hb,
                item_timeout_s=0.25, kill_grace_s=0.10, poll_interval_s=0.05,
            )
            assert sup_res["status"] == "completed" and sup_res["restarts"] == 1 and len(sup_res["killed_events"]) == 1
            assert sup_res["killed_events"][0]["confirmed_dead_before_resume"] is True
            sup_recs = load_items_jsonl_strict(sup_out.with_suffix(".items.jsonl"))
            assert sup_recs[("trec", "item_0")]["status"] == "timeout" and sup_recs[("trec", "item_0")]["raw_pred"] == ""
            assert sup_recs[("trec", "item_1")]["status"] == "ok" and sup_recs[("trec", "item_1")]["raw_pred"] == "OK_NEXT"

            # 6) Codex Round-8: 3-process real Linux lock handoff -> stable inode (no unlink!) + ZERO overlapping holders!
            handoff_lock = td_p / "handoff_3proc.supervisor.lock"
            handoff_log = td_p / "handoff_events.jsonl"
            worker_py = td_p / "lock_worker_3p.py"
            worker_py.write_text(
                "import fcntl, json, os, sys, time\n"
                "from pathlib import Path\n"
                "lp = Path(sys.argv[1]); logp = Path(sys.argv[2]); wid = sys.argv[3]\n"
                "fp = lp.open('a+b')\n"
                "while True:\n"
                "    try:\n"
                "        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                "        break\n"
                "    except BlockingIOError:\n"
                "        time.sleep(0.01)\n"
                "t0 = time.monotonic_ns()\n"
                "ino = os.fstat(fp.fileno()).st_ino\n"
                "path_ino = os.stat(lp).st_ino\n"
                "time.sleep(0.12)\n"
                "t1 = time.monotonic_ns()\n"
                "with logp.open('a', encoding='utf-8') as lf:\n"
                "    lf.write(json.dumps(dict(wid=wid, t0=t0, t1=t1, fd_ino=ino, path_ino=path_ino)) + '\\n')\n"
                "fcntl.flock(fp.fileno(), fcntl.LOCK_UN)\n"
                "fp.close()\n",
                encoding="utf-8",
            )
            # First create & release via production `_acquire_exclusive_lock` / `_release_exclusive_lock` and verify inode persists!
            _lfp0 = _acquire_exclusive_lock(handoff_lock)
            _ino0 = os.stat(handoff_lock).st_ino
            _release_exclusive_lock(_lfp0, handoff_lock)
            assert handoff_lock.exists() and os.stat(handoff_lock).st_ino == _ino0, "Lock file unlinked on release!"
            # Launch 3 competing processes simultaneously!
            w_procs = [subprocess.Popen([sys.executable, str(worker_py), str(handoff_lock), str(handoff_log), f"P{i}"]) for i in range(3)]
            for wp in w_procs:
                assert wp.wait(timeout=15.0) == 0
            ev_rows = [json.loads(x) for x in handoff_log.read_text(encoding="utf-8").splitlines() if x.strip()]
            assert len(ev_rows) == 3
            assert all(r["fd_ino"] == _ino0 and r["path_ino"] == _ino0 for r in ev_rows), f"Inode drifted across handoff: {ev_rows}"
            ev_rows.sort(key=lambda r: r["t0"])
            assert ev_rows[0]["t1"] <= ev_rows[1]["t0"] and ev_rows[1]["t1"] <= ev_rows[2]["t0"], f"Overlapping lock holders: {ev_rows}"

            # 7) Codex Round-8: Fail-closed `prctl` injection (rc=-1 & OSError) + REAL Linux parent SIGKILL -> child dies via PR_SET_PDEATHSIG!
            import ctypes as _ct_mod
            from pccm.eval_suite import _verify_live_supervisor_handshake
            from pccm.train import atomic_json as _aj_t
            pdeath_out = td_p / "pdeath_test.json"
            pdeath_hb = pdeath_out.with_suffix(".heartbeat.json")
            pdeath_lock = pdeath_out.with_suffix(".supervisor.lock")
            pdeath_info = pdeath_out.with_suffix(".supervisor.json")
            pdeath_tok = "p" * 48
            # (7a) Synthetic `prctl` returns -1 & `CDLL` raises OSError -> BOTH MUST raise RuntimeError!
            _pl_fp = _acquire_exclusive_lock(pdeath_lock)
            try:
                _aj_t(pdeath_info, dict(
                    supervisor_pid=os.getppid(), supervisor_token=pdeath_tok,
                    out_path=str(pdeath_out.resolve()), heartbeat_path=str(pdeath_hb.resolve()),
                ))
                _orig_cdll = _ct_mod.CDLL
                try:
                    class _BadRcLib:
                        def prctl(self, *a): return -1
                    _ct_mod.CDLL = lambda name: _BadRcLib()
                    try:
                        _verify_live_supervisor_handshake(pdeath_out, str(pdeath_hb), os.getppid(), pdeath_tok)
                        raise AssertionError("prctl rc=-1 did NOT block startup!")
                    except RuntimeError:
                        pass
                    def _err_cdll(name): raise OSError("synthetic libc load fail")
                    _ct_mod.CDLL = _err_cdll
                    try:
                        _verify_live_supervisor_handshake(pdeath_out, str(pdeath_hb), os.getppid(), pdeath_tok)
                        raise AssertionError("libc OSError did NOT block startup!")
                    except RuntimeError:
                        pass
                finally:
                    _ct_mod.CDLL = _orig_cdll
            finally:
                _release_exclusive_lock(_pl_fp, pdeath_lock)
                pdeath_info.unlink(missing_ok=True)

            # (7b) REAL Linux parent SIGKILL (kill -9) -> child armed via `_verify_live_supervisor_handshake` dies automatically!
            kill9_out = td_p / "kill9_test.json"
            kill9_hb = kill9_out.with_suffix(".heartbeat.json")
            kill9_cpid_f = td_p / "kill9_child.pid"
            kill9_child_py = td_p / "kill9_child.py"
            kill9_child_py.write_text(
                "import os, sys, time; from pathlib import Path\n"
                f"sys.path.insert(0, {repr(str(Path(__file__).resolve().parent.parent))})\n"
                "from pccm.eval_suite import _verify_live_supervisor_handshake\n"
                "out_p = Path(sys.argv[1]); hb_p = Path(sys.argv[2])\n"
                "_verify_live_supervisor_handshake(out_p, str(hb_p), int(sys.argv[3]), sys.argv[4])\n"
                f"Path({repr(str(kill9_cpid_f))}).write_text(str(os.getpid()))\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            kill9_parent_py = td_p / "kill9_parent.py"
            kill9_parent_py.write_text(
                "import os, subprocess, sys, time; from pathlib import Path\n"
                f"sys.path.insert(0, {repr(str(Path(__file__).resolve().parent.parent))})\n"
                "from pccm.eval_suite import _acquire_exclusive_lock\n"
                "from pccm.train import atomic_json\n"
                f"out_p = Path({repr(str(kill9_out))}).resolve(); hb_p = Path({repr(str(kill9_hb))}).resolve()\n"
                "tok = 'k' * 48\n"
                "lfp = _acquire_exclusive_lock(out_p.with_suffix('.supervisor.lock'))\n"
                "atomic_json(out_p.with_suffix('.supervisor.json'), dict(supervisor_pid=os.getpid(), supervisor_token=tok, out_path=str(out_p), heartbeat_path=str(hb_p)))\n"
                f"c = subprocess.Popen([sys.executable, '-u', {repr(str(kill9_child_py))}, str(out_p), str(hb_p), str(os.getpid()), tok], start_new_session=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            p9 = subprocess.Popen([sys.executable, "-u", str(kill9_parent_py)])
            try:
                t_w9 = time.perf_counter()
                while (not kill9_cpid_f.exists()) and (time.perf_counter() - t_w9 < 30.0):
                    if p9.poll() is not None:
                        raise AssertionError(f"kill9 parent exited early rc={p9.returncode}")
                    time.sleep(0.05)
                assert kill9_cpid_f.exists(), "kill9 child never armed PR_SET_PDEATHSIG within 30s!"
                c9_pid = int(kill9_cpid_f.read_text().strip())
                os.kill(p9.pid, signal.SIGKILL)
                p9.wait(timeout=5.0)
                t_d9 = time.perf_counter()
                child_dead = False
                while time.perf_counter() - t_d9 < 3.0:
                    try:
                        os.kill(c9_pid, 0)
                        time.sleep(0.05)
                    except ProcessLookupError:
                        child_dead = True
                        break
                assert child_dead, f"Child PID {c9_pid} survived parent SIGKILL despite PR_SET_PDEATHSIG!"
            finally:
                if p9.poll() is None:
                    p9.kill()
                    p9.wait(timeout=5.0)

        hb = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
        assert hb["a"] == 0.03 and hb["c"] == 0.06 and hb["b"] == 0.06


def test_codex_round5_pre_gold_adjudicator_gate():
    """Verify ALL Codex Round-5 & Round-6 formal `score_heldout_paired.main()` attacks are REJECTED STRICTLY
    BEFORE `load_gold_lookup_from_longbench` is EVER called (`gold_calls == 0`)!
      - Omitted `--require-all-jsons`, 9 summaries, wrong primary pair (`3B Quest vs 3B SnapKV`),
        tampered summary `items_jsonl_sha256`, missing `status`/`raw_pred`;
      - Codex Round-6: `code_sha256 = "0"*64`, missing `code_sha256`, missing `run_id` + mixed-run item,
        and tampered companion `.runmeta.json`!
      - Full valid 10-system matrix bound to external release manifest -> calls gold ONCE and succeeds!
    """
    import pccm.score_heldout_paired as shp
    from pccm.frozen_registry import (
        FROZEN_BASE_MODELS_SHA256,
        FROZEN_BOOT_N,
        FROZEN_BOOT_SEED,
        FROZEN_CHECKPOINTS_SHA256,
        FROZEN_ITEM_TIMEOUT_S,
        FROZEN_LINEAGE_MANIFEST_SCHEMA,
        FROZEN_MARGIN_PTS,
        FROZEN_METRIC_PACKAGE_VERSIONS,
        FROZEN_SINGLE_TURN_BUDGET_MAX,
        PREREGISTERED_STAGE12_MATRIX,
        PREREGISTERED_STAGE12_PRIMARY_SPECS,
        UPSTREAM_REF_EXPECTED_SHA256,
        compute_pccm_code_identity,
        sha256_file_exact,
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        live_code_sha, live_code_files = compute_pccm_code_identity()
        tasks = ["trec", "hotpotqa"]
        man_tasks = {}
        gold_fake = {}
        for t in tasks:
            ids = [f"{t}_{i}" for i in range(30)]
            man_tasks[t] = dict(
                file_sha256="0" * 64,
                primary_indices=list(range(30)),
                primary_ids=ids,
                primary_doc_clusters=[f"{t}_cl_{i // 5}" for i in range(30)],
                secondary_indices=[], secondary_ids=[], secondary_doc_clusters=[],
            )
            for eid in ids:
                gold_fake[(t, eid)] = dict(answers=["City"], all_classes=["City", "State"])
        man = dict(
            schema_version="pccm_lineage_manifest_v4",
            eligible_tasks=tasks,
            secondary_eligible_tasks=[],
            tasks=man_tasks,
        )
        man_p = td_p / "syn_manifest.json"
        man_p.write_text(json.dumps(man), encoding="utf-8")
        man_sha = sha256_file_exact(man_p)

        rel_obj = dict(
            schema_version="pccm_stage12_release_manifest_v1",
            release_version="test_syn",
            official_platform="linux",
            approved_lineage_manifest_schema=FROZEN_LINEAGE_MANIFEST_SCHEMA,
            approved_lineage_manifest_sha256=man_sha,
            approved_code_sha256=live_code_sha,
            approved_code_files_sha256=live_code_files,
            approved_upstream_ref_sha256=dict(UPSTREAM_REF_EXPECTED_SHA256),
            approved_base_models_sha256=dict(FROZEN_BASE_MODELS_SHA256),
            approved_checkpoints_sha256=dict(FROZEN_CHECKPOINTS_SHA256),
            approved_metric_package_versions=dict(FROZEN_METRIC_PACKAGE_VERSIONS),
            approved_stage12_matrix=list(PREREGISTERED_STAGE12_MATRIX),
            approved_item_timeout_s=FROZEN_ITEM_TIMEOUT_S,
            approved_single_turn_budget_max=FROZEN_SINGLE_TURN_BUDGET_MAX,
            approved_boot_n=FROZEN_BOOT_N,
            approved_boot_seed=FROZEN_BOOT_SEED,
            approved_margin_pts=FROZEN_MARGIN_PTS,
        )
        rel_p = td_p / "syn_release_manifest.json"
        rel_p.write_text(json.dumps(rel_obj), encoding="utf-8")
        rel_sha = sha256_file_exact(rel_p)
        rel_lock_p = td_p / "stage12_release_manifest.sha256"
        rel_lock_p.write_text(f"{rel_sha}  stage12_release_manifest.json\n", encoding="utf-8")
        import pccm.frozen_registry as _fr_adj
        orig_adj_lock = _fr_adj.TRUSTED_RELEASE_LOCKFILE_PATH
        _fr_adj.TRUSTED_RELEASE_LOCKFILE_PATH = rel_lock_p

        def _write_sys_bundle(
            sys_key: str,
            bad_items: bool = False,
            tamper_summary_sha: bool = False,
            override_code_sha: object = "KEEP",
            drop_code_sha: bool = False,
            drop_run_id: bool = False,
            mix_one_item_run_id: bool = False,
            override_rel_sha: object = "KEEP",
        ) -> Path:
            sp = PREREGISTERED_STAGE12_PRIMARY_SPECS[sys_key]
            sum_p = td_p / f"{sys_key}.json"
            meta_p = sum_p.with_suffix(".runmeta.json")
            items_p = sum_p.with_suffix(".items.jsonl")
            rid = f"run_{sys_key}"
            c_sha_use = live_code_sha if override_code_sha == "KEEP" else override_code_sha
            r_sha_use = rel_sha if override_rel_sha == "KEEP" else override_rel_sha
            meta = dict(
                run_id=rid,
                mode="heldout",
                system=sp["system"],
                preregistered_system_key=sys_key,
                ckpt_sha256=sp["ckpt_sha256"],
                model_identity_sha256=dict(FROZEN_BASE_MODELS_SHA256[sp["model"]]),
                code_sha256=c_sha_use,
                release_manifest_sha256=r_sha_use,
                upstream_ref_sha256=dict(UPSTREAM_REF_EXPECTED_SHA256),
                lineage_manifest_sha256=man_sha,
                metric_package_versions=dict(FROZEN_METRIC_PACKAGE_VERSIONS),
                per_task=30,
                heldout_split="primary",
                single_turn_budget_max=(FROZEN_SINGLE_TURN_BUDGET_MAX if sp["system"] == "pccm_l1" else None),
                item_timeout_s=FROZEN_ITEM_TIMEOUT_S,
                blind_mode=True,
            )
            if drop_code_sha:
                meta.pop("code_sha256", None)
            if drop_run_id:
                meta.pop("run_id", None)
            meta_p.write_text(json.dumps(meta), encoding="utf-8")
            lines = []
            for t in tasks:
                for i in range(30):
                    eid = f"{t}_{i}"
                    psha = prompt_sha256_hex([hash(t) % 1000, i])
                    item_rid = "OTHER_RUN_999" if (mix_one_item_run_id and t == tasks[0] and i == 0) else rid
                    rec = dict(run_id=item_rid, system=sp["system"], task=t, example_id=eid, turn=0, prompt_sha256=psha)
                    if not bad_items:
                        rec["status"] = "ok"
                        rec["raw_pred"] = "City"
                    lines.append(json.dumps(rec))
            items_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            sum_obj = dict(
                system=sp["system"],
                preregistered_system_key=sys_key,
                heldout_split="primary",
                blind_mode=True,
                longbench_complete=True,
                provenance=dict(lineage_manifest_sha256=man_sha, code_sha256=c_sha_use),
                runmeta_sha256=sha256_file_exact(meta_p),
                items_jsonl_sha256=("f" * 64 if tamper_summary_sha else sha256_file_exact(items_p)),
            )
            sum_p.write_text(json.dumps(sum_obj), encoding="utf-8")
            return sum_p

        all_sums = {k: _write_sys_bundle(k) for k in PREREGISTERED_STAGE12_MATRIX}
        gold_calls = [0]
        orig_gold_fn = shp.load_gold_lookup_from_longbench
        orig_frozen_sha = shp.FROZEN_LINEAGE_MANIFEST_SHA256
        shp.FROZEN_LINEAGE_MANIFEST_SHA256 = man_sha
        def _spy_gold(lb_dir, m, ts, split="primary"):
            gold_calls[0] += 1
            return gold_fake
        shp.load_gold_lookup_from_longbench = _spy_gold
        try:
            out_p = td_p / "adj_out.json"
            base_argv = [
                "--manifest", str(man_p),
                "--release-manifest", str(rel_p),
                "--expected-release-manifest-sha256", rel_sha,
                "--longbench-dir", str(td_p),
                "--out", str(out_p),
            ]
            # Attack 1: Omitting --require-all-jsons -> MUST fail with gold_calls == 0!
            try:
                shp.main(base_argv + [
                    "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                    "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                ])
                raise AssertionError("Attack 1 (omitted --require-all-jsons) was NOT blocked!")
            except RuntimeError:
                assert gold_calls[0] == 0

            # Attack 2: Only 9 summaries -> MUST fail with gold_calls == 0!
            nine_csv = ",".join(str(all_sums[k]) for k in PREREGISTERED_STAGE12_MATRIX[:9])
            try:
                shp.main(base_argv + [
                    "--require-all-jsons", nine_csv,
                    "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                    "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                ])
                raise AssertionError("Attack 2 (9 summaries) was NOT blocked!")
            except RuntimeError:
                assert gold_calls[0] == 0

            # Attack 3: All 10 valid summaries, WRONG primary pair (3b_quest_40p vs 3b_snapkv_2560) -> MUST fail before gold!
            ten_csv = ",".join(str(all_sums[k]) for k in PREREGISTERED_STAGE12_MATRIX)
            try:
                shp.main(base_argv + [
                    "--require-all-jsons", ten_csv,
                    "--cand-jsonl", str(all_sums["3b_quest_40p"].with_suffix(".items.jsonl")),
                    "--ref-jsonl", str(all_sums["3b_snapkv_2560"].with_suffix(".items.jsonl")),
                ])
                raise AssertionError("Attack 3 (wrong primary pair 3B Quest vs 3B SnapKV) was NOT blocked!")
            except ValueError:
                assert gold_calls[0] == 0

            # Attack 4a: Unbound / tampered items_jsonl_sha256 in summary -> MUST fail before gold!
            _write_sys_bundle("3b_pccm_s3", tamper_summary_sha=True)
            try:
                shp.main(base_argv + [
                    "--require-all-jsons", ten_csv,
                    "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                    "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                ])
                raise AssertionError("Attack 4a (tampered items_jsonl_sha256) was NOT blocked!")
            except RuntimeError:
                assert gold_calls[0] == 0

            # Attack 4b: Missing `status` & `raw_pred` on one system's items -> MUST fail before gold!
            _write_sys_bundle("3b_pccm_s3", bad_items=True)
            try:
                shp.main(base_argv + [
                    "--require-all-jsons", ten_csv,
                    "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                    "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                ])
                raise AssertionError("Attack 4b (missing status/raw_pred) was NOT blocked!")
            except ValueError:
                assert gold_calls[0] == 0
            _write_sys_bundle("3b_pccm_s3")

            # Codex Round-6 Identity Attacks (5a: code_sha256=64 zeros; 5b: missing code_sha256; 5c: missing run_id + mixed-run item!)
            for atk_name, kw in (
                ("5a_zero_code_sha", dict(override_code_sha="0" * 64)),
                ("5b_missing_code_sha", dict(drop_code_sha=True)),
                ("5c_missing_run_id_mixed", dict(drop_run_id=True, mix_one_item_run_id=True)),
                ("5d_mixed_item_run_id", dict(mix_one_item_run_id=True)),
            ):
                _write_sys_bundle("7b_pccm_s1", **kw)
                try:
                    shp.main(base_argv + [
                        "--require-all-jsons", ten_csv,
                        "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                        "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                    ])
                    raise AssertionError(f"Codex Round-6 attack {atk_name} was NOT blocked!")
                except (ValueError, RuntimeError):
                    assert gold_calls[0] == 0, f"Attack {atk_name} reached gold!"
            _write_sys_bundle("7b_pccm_s1")

            # Codex Round-7 & Round-8 Release Manifest Tampering Attacks:
            # (a) Mutate `official_platform` & `approved_stage12_matrix`;
            # (b) Single-byte whitespace mutation + self-computed CLI SHA + ALL 10 runmetas updated to follow it -> MUST STILL FAIL vs fixed trusted lockfile!
            # (c) Runmeta `release_manifest_sha256` mismatch!
            bad_rel_obj = dict(rel_obj, official_platform="windows", approved_stage12_matrix=[])
            bad_rel_p = td_p / "tampered_release_manifest.json"
            bad_rel_p.write_text(json.dumps(bad_rel_obj), encoding="utf-8")
            bad_rel_sha = sha256_file_exact(bad_rel_p)
            ws_rel_p = td_p / "whitespace_tampered_release_manifest.json"
            ws_rel_p.write_text(rel_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            ws_rel_sha = sha256_file_exact(ws_rel_p)
            for _rp, _es in ((bad_rel_p, rel_sha), (bad_rel_p, bad_rel_sha), (ws_rel_p, rel_sha), (ws_rel_p, ws_rel_sha)):
                try:
                    shp.main([
                        "--manifest", str(man_p),
                        "--release-manifest", str(_rp),
                        "--expected-release-manifest-sha256", _es,
                        "--longbench-dir", str(td_p),
                        "--out", str(out_p),
                        "--require-all-jsons", ten_csv,
                        "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                        "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                    ])
                    raise AssertionError(f"Tampered release manifest was NOT blocked ({_rp.name}, {_es})!")
                except RuntimeError:
                    assert gold_calls[0] == 0
            # Round-8 exact counterexample: ALL 10 runmetas follow ws_rel_sha + CLI passes ws_rel_sha -> MUST STILL FAIL against fixed lockfile!
            for _k in PREREGISTERED_STAGE12_MATRIX:
                _write_sys_bundle(_k, override_rel_sha=ws_rel_sha)
            try:
                shp.main([
                    "--manifest", str(man_p),
                    "--release-manifest", str(ws_rel_p),
                    "--expected-release-manifest-sha256", ws_rel_sha,
                    "--longbench-dir", str(td_p),
                    "--out", str(out_p),
                    "--require-all-jsons", ten_csv,
                    "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                    "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                ])
                raise AssertionError("Whitespace-tampered manifest with self-consistent 10-system runmetas bypassed fixed lockfile!")
            except RuntimeError:
                assert gold_calls[0] == 0
            for _k in PREREGISTERED_STAGE12_MATRIX:
                _write_sys_bundle(_k)
            # Runmeta `release_manifest_sha256` mismatch -> MUST fail before gold!
            _write_sys_bundle("7b_pccm_s1", override_rel_sha="e" * 64)
            try:
                shp.main(base_argv + [
                    "--require-all-jsons", ten_csv,
                    "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                    "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
                ])
                raise AssertionError("Runmeta release_manifest_sha256 mismatch was NOT blocked!")
            except ValueError:
                assert gold_calls[0] == 0
            _write_sys_bundle("7b_pccm_s1")

            # Clean restore -> ALL 10 valid + primary pair `7b_pccm_s1` vs `7b_native_gpu` (also works omitting optional CLI SHA) -> calls gold ONCE & PASS!
            shp.main([
                "--manifest", str(man_p),
                "--release-manifest", str(rel_p),
                "--longbench-dir", str(td_p),
                "--out", str(out_p),
                "--require-all-jsons", ten_csv,
                "--cand-jsonl", str(all_sums["7b_pccm_s1"].with_suffix(".items.jsonl")),
                "--ref-jsonl", str(all_sums["7b_native_gpu"].with_suffix(".items.jsonl")),
            ])
            assert gold_calls[0] == 1
            res_j = json.loads(out_p.read_text(encoding="utf-8"))
            assert res_j["primary"]["verdict"] == "PASS" and res_j["is_primary_g1_endpoint"] is True
        finally:
            shp.load_gold_lookup_from_longbench = orig_gold_fn
            shp.FROZEN_LINEAGE_MANIFEST_SHA256 = orig_frozen_sha
            _fr_adj.TRUSTED_RELEASE_LOCKFILE_PATH = orig_adj_lock


def test_multiturn_forced_token_replay_snapkv_quest_native():
    """Verify SnapKV, Quest, and Native interrupted-after-Turn-0 resume via `decode(..., forced_tokens=...)`
    produces 100% IDENTICAL next-turn prefill logits to an uninterrupted 2-turn online session!
    """
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    cfg_m = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512,
    )
    lm = Qwen2ForCausalLM(cfg_m).eval()
    t0_prompt = list(range(10, 90))   # 80 tokens (> snapkv kv_budget=48 so eviction actually triggers!)
    t1_followup = list(range(90, 102))  # 12 tokens
    eos = {0}

    for name, ctor in (
        ("native", lambda: NativeGPUPrefixSession(lm, chunk=32)),
        ("snapkv", lambda: SnapKVSession(lm, kv_budget=48, obs_window=8, kernel_size=3, proj_chunk=32)),
        ("quest", lambda: QuestSession(lm, page_size=8, topk_pages=2, local_win=16)),
    ):
        # Uninterrupted 2-turn run
        s_live = ctor()
        lg0_live = s_live.prefill_delta(t0_prompt)
        toks0 = s_live.decode(lg0_live, eos, max_new_tokens=6, update_cache=True)
        lg1_live = s_live.prefill_delta(t1_followup)
        toks1_live = s_live.decode(lg1_live, eos, max_new_tokens=6, update_cache=True)

        # Interrupted after Turn 0 -> resumed via forced_tokens replay on exact decode path!
        s_res = ctor()
        lg0_res = s_res.prefill_delta(t0_prompt)
        _ = s_res.decode(lg0_res, eos, update_cache=True, forced_tokens=toks0)
        lg1_res = s_res.prefill_delta(t1_followup)
        toks1_res = s_res.decode(lg1_res, eos, max_new_tokens=6, update_cache=True)

        max_diff = float((lg1_live - lg1_res).abs().max().item())
        assert max_diff < 1e-5 and toks1_live == toks1_res, (
            f"MT forced-token replay mismatch on {name}: max_diff={max_diff}, toks={toks1_live} vs {toks1_res}"
        )


def test_pool_and_lower_layout():
    pool = LearnedGroupPool(32)
    h = torch.randn(1, 20, 32)
    v = torch.ones(1, 20, dtype=torch.bool)
    p = torch.arange(20)[None]
    c, gv, last = pool(h, v, p, 4)
    assert c.shape == (1, 5, 32) and bool(gv.all())
    # Zero-init score -> exact uniform mean
    ref = h.view(1, 5, 4, 32).mean(dim=2)
    assert float((c.detach() - ref).abs().max()) < 1e-6

    # Lower decode layout boundary check: S=2048 vs S=2051 vs S=1024
    ll, src, kpos, qpos, vis = lower_decode_layout([2048, 2051, 1024], [False, False, False], n_steps=8)
    assert ll == [1027, 1027, 1024]
    # For S=2051 step 0, query_pos must be 4 + (2051 - 1025) = 1030 (matching training!)
    assert int(qpos[1, 0]) == 1030


if __name__ == "__main__":
    test_config_depth_splits()
    test_split_and_positions()
    test_router_monotonic_and_isolation()
    test_selectors_and_delta_filter()
    test_upstream_longbench_parity_and_codex_counterexamples()
    test_crash_resume_lock_auth_and_paired_bootstrap()
    test_codex_round5_pre_gold_adjudicator_gate()
    test_multiturn_forced_token_replay_snapkv_quest_native()
    test_pool_and_lower_layout()
    print("ALL PCCM CPU UNIT TESTS PASSED!", flush=True)
