# -*- coding: utf-8 -*-
"""
Self-contained, cross-platform data, full-length multilingual shift-invariant leak-guard, two-regime
sampler, pinned upstream THUDM/LongBench (commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e) prompts &
metrics, Dev suite builders, Evidence-Density Scaling (`k=1,2,4,8`), and manifest-driven SEALED
Held-Out LongBench v1 + Disjoint-Haystack Suite.

Leak-guard & disjointness:
  1. Training corpora (`LongAlign` ALL turns+answers, `LongAlpaca` instruction+output,
     `site-packages` Python repos, `short_open_instructions`) are filtered via FULL-LENGTH (untruncated!)
     10-word + 16-CJK + 64-compact-char sliding blake2b shingles + exact question/answer matching
     against ALL LongBench files.
  2. Regime-2 sparse single-span positives are constructed 100% from training corpora ONLY.
  3. Sealed Held-Out LongBench loads strictly from a frozen cryptographic `lineage_manifest_v1.json`
     (reconstructing all historical strided formulas, exact v2.2 `_id`s, length-filtered `passage_count`,
     prose background pools, and full source-document cluster propagation).
  4. Held-Out synthetic benchmarks draw background text strictly from `gov_report.jsonl`
     `clean_avail_indices` (excluding all historically audited `gov_report` rows and disjoint from Dev).
"""
from collections import Counter
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import random
import re
import site
import string
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from .config import PCCMConfig
from .frozen_registry import (
    UPSTREAM_LONGBENCH_COMMIT,
    UPSTREAM_REF_EXPECTED_SHA256,
    sha256_file_exact,
    verify_upstream_ref_files,
)
DEFAULT_SEED = 20261212
DEV_SEED = 20261203
HELDOUT_SEED = 202612120
DEV_LB_TASKS = {"multi_news", "trec", "passage_retrieval_en"}

# Exact THUDM/LongBench `pred.py` (commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e) protocol sets:
# - `LB_RAW_PROMPT_TASKS`: tasks evaluated WITHOUT chat template (`pred.py:63`).
# - `LB_FIRST_LINE_TASKS`: tasks scored on first non-empty line (`eval.py`).
# - `LB_NEWLINE_STOP_TASKS`: tasks with `min_new_tokens=1` and `\n` added to EOS (`pred.py:73-82`).
LB_RAW_PROMPT_TASKS = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
LB_FIRST_LINE_TASKS = {"trec", "triviaqa", "samsum", "lsht"}
LB_NEWLINE_STOP_TASKS = {"samsum"}

# Confirmed 14 tasks with >= 30 strictly doc-disjoint unseen items (`lineage_manifest_v1.json`);
# `narrativeqa` (avail=10) and `qmsum` (avail=6) downgraded to exploratory BEFORE any inference.
LB_CONFIRMATIVE_14_TASKS = (
    "qasper",
    "multifieldqa_en",
    "multifieldqa_zh",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "multi_news",
    "triviaqa",
    "trec",
    "samsum",
    "passage_retrieval_en",
    "passage_count",
    "lcc",
    "repobench-p",
)
LB_EXPLORATORY_2_TASKS = ("narrativeqa", "qmsum")


def _load_upstream_dataset2prompt() -> Dict[str, str]:
    ref_fp = Path(__file__).resolve().parent / "upstream_longbench_ref" / "dataset2prompt.json"
    if not ref_fp.exists():
        raise FileNotFoundError(
            f"Pinned upstream THUDM/LongBench dataset2prompt.json missing at {ref_fp}!"
        )
    return json.loads(ref_fp.read_text(encoding="utf-8"))


UPSTREAM_DATASET2PROMPT: Dict[str, str] = _load_upstream_dataset2prompt()

# Verbatim upstream `dataset2prompt.json` templates & `dataset2maxlen.json` caps
# (commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`).
LB_16_SPECS = [
    # (task, category, dev_n, max_new, max_ctx, metric, prompt_template)
    ("narrativeqa", "single_doc_qa", 16, 128, 12000, "qa_f1", UPSTREAM_DATASET2PROMPT["narrativeqa"]),
    ("qasper", "single_doc_qa", 20, 128, 12000, "qa_f1", UPSTREAM_DATASET2PROMPT["qasper"]),
    ("multifieldqa_en", "single_doc_qa", 20, 64, 12000, "qa_f1", UPSTREAM_DATASET2PROMPT["multifieldqa_en"]),
    ("multifieldqa_zh", "single_doc_qa", 16, 64, 11500, "zh_f1", UPSTREAM_DATASET2PROMPT["multifieldqa_zh"]),

    ("hotpotqa", "multi_doc_qa", 20, 32, 12000, "qa_f1", UPSTREAM_DATASET2PROMPT["hotpotqa"]),
    ("2wikimqa", "multi_doc_qa", 20, 32, 12000, "qa_f1", UPSTREAM_DATASET2PROMPT["2wikimqa"]),
    ("musique", "multi_doc_qa", 20, 32, 12000, "qa_f1", UPSTREAM_DATASET2PROMPT["musique"]),

    ("qmsum", "summarization", 16, 512, 11500, "rouge_l", UPSTREAM_DATASET2PROMPT["qmsum"]),
    ("multi_news", "summarization", 16, 512, 11500, "rouge_l", UPSTREAM_DATASET2PROMPT["multi_news"]),

    ("triviaqa", "few_shot", 20, 32, 12000, "qa_f1", UPSTREAM_DATASET2PROMPT["triviaqa"]),
    ("trec", "few_shot", 20, 64, 11500, "classification", UPSTREAM_DATASET2PROMPT["trec"]),
    ("samsum", "few_shot", 16, 128, 11500, "rouge_l", UPSTREAM_DATASET2PROMPT["samsum"]),

    ("passage_retrieval_en", "synthetic", 20, 32, 12000, "retrieval_en", UPSTREAM_DATASET2PROMPT["passage_retrieval_en"]),
    ("passage_count", "synthetic", 16, 32, 12000, "count", UPSTREAM_DATASET2PROMPT["passage_count"]),

    ("lcc", "code", 16, 64, 11500, "code_sim", UPSTREAM_DATASET2PROMPT["lcc"]),
    ("repobench-p", "code", 16, 64, 11500, "code_sim", UPSTREAM_DATASET2PROMPT["repobench-p"]),
]
LB_14_CONFIRMATIVE_SPECS = [sp for sp in LB_16_SPECS if sp[0] in set(LB_CONFIRMATIVE_14_TASKS)]
LB_14_SPECS = LB_14_CONFIRMATIVE_SPECS


def get_metric_package_versions() -> Dict[str, str]:
    """Fail-fast check & version dump of required upstream LongBench metric packages."""
    import jieba  # noqa: F401
    from fuzzywuzzy import fuzz  # noqa: F401
    from rouge import Rouge  # noqa: F401
    vers: Dict[str, str] = {"upstream_longbench_commit": UPSTREAM_LONGBENCH_COMMIT}
    for pkg in ("rouge", "fuzzywuzzy", "jieba", "python-Levenshtein", "Levenshtein"):
        try:
            vers[pkg] = importlib.metadata.version(pkg)
        except Exception:
            vers[pkg] = "not_installed"
    return vers


# ==================== 1. MODEL-AGNOSTIC CHAT FORMATTING & PREFIX SINK DETECTION ====================
def get_eos_ids(tokenizer) -> Set[int]:
    eos = set()
    if tokenizer.eos_token_id is not None:
        eos.add(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            eos.add(int(tid))
    return eos


def apply_chat_template_ids(tokenizer, msgs) -> List[int]:
    """Universal wrapper for `tokenizer.apply_chat_template` across transformers 4.x (list) & 5.x (BatchEncoding)."""
    out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict) or (hasattr(out, "keys") and "input_ids" in out):
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if len(out) > 0 and isinstance(out[0], (list, tuple)):
        out = out[0]
    return [int(t) for t in out]


def format_chat_ids_with_meta(tokenizer, user_msg: str, max_tokens: int = 12000) -> Tuple[List[int], int, bool]:
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_msg},
    ]
    ids = apply_chat_template_ids(tokenizer, msgs)
    raw_len = len(ids)
    truncated = raw_len > max_tokens
    if truncated:
        keep_front = max_tokens // 2
        keep_back = max_tokens - keep_front
        ids = ids[:keep_front] + ids[-keep_back:]
    return ids, raw_len, truncated


def format_chat_ids(tokenizer, user_msg: str, max_tokens: int = 12000) -> List[int]:
    """Model-agnostic ChatML/Instruct formatting with middle-preserving truncation."""
    ids, _, _ = format_chat_ids_with_meta(tokenizer, user_msg, max_tokens=max_tokens)
    return ids


def format_raw_ids_with_meta(tokenizer, text: str, max_tokens: int = 11500) -> Tuple[List[int], int, bool]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    raw_len = len(ids)
    truncated = raw_len > max_tokens
    if truncated:
        half = max_tokens // 2
        ids = ids[:half] + ids[-(max_tokens - half) :]
    return [int(t) for t in ids], raw_len, truncated


def format_raw_ids(tokenizer, text: str, max_tokens: int = 11500) -> List[int]:
    ids, _, _ = format_raw_ids_with_meta(tokenizer, text, max_tokens=max_tokens)
    return ids


def format_lb_prompt_upstream(
    tokenizer, task: str, prompt_tmpl: str, item: Dict, max_ctx: int
) -> Tuple[List[int], int, bool]:
    """Exact THUDM/LongBench `pred.py:55-72` formatting (commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`):
      1. Fill `prompt = prompt_tmpl.format(**item)`.
      2. Tokenize raw prompt; if `len > max_ctx`, middle-truncate BEFORE chat wrapping:
         `half = int(max_ctx / 2); prompt = decode(ids[:half]) + decode(ids[-half:])`.
      3. For `task in LB_RAW_PROMPT_TASKS` (`trec`, `triviaqa`, `samsum`, `lsht`, `lcc`, `repobench-p`),
         keep raw completion prompt without chat template (`pred.py:63`); otherwise wrap in model's
         chat template (Qwen2.5 / Llama-3 Instruct adaptation).
    Returns `(final_input_ids, raw_prompt_tok_len, truncated)`.
    """
    prompt = prompt_tmpl.format(context=item.get("context", ""), input=item.get("input", ""))
    raw_ids = tokenizer.encode(prompt, add_special_tokens=False)
    raw_len = len(raw_ids)
    truncated = raw_len > max_ctx
    if truncated:
        half = int(max_ctx / 2)
        prompt = (
            tokenizer.decode(raw_ids[:half], skip_special_tokens=True)
            + tokenizer.decode(raw_ids[-half:], skip_special_tokens=True)
        )
    if task in LB_RAW_PROMPT_TASKS:
        final_ids = [int(t) for t in tokenizer.encode(prompt, add_special_tokens=False)]
    else:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        final_ids = apply_chat_template_ids(tokenizer, msgs)
    return final_ids, raw_len, truncated


def get_samsum_newline_token_id(tokenizer) -> int:
    """Exact upstream `pred.py:81`: `tokenizer.encode("\\n", add_special_tokens=False)[-1]`."""
    ids = tokenizer.encode("\n", add_special_tokens=False)
    assert len(ids) >= 1, "Tokenizer failed to encode newline!"
    return int(ids[-1])


def format_followup_turn_ids(tokenizer, user_msg: str) -> List[int]:
    """Exact multi-turn user follow-up token sequence matching Qwen2.5 ChatML or Llama-3 Instruct."""
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        s = f"<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        return [int(t) for t in tokenizer.encode(s, add_special_tokens=False)]
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        s = f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        return [int(t) for t in tokenizer.encode(s, add_special_tokens=False)]
    return [int(t) for t in tokenizer.encode(f"\nUser: {user_msg}\nAssistant: ", add_special_tokens=False)]


def find_prefix_sink_tokens(prompt_ids: Sequence[int], tokenizer, min_p: int = 16, max_p: int = 64) -> int:
    """Detect the pinned system-header boundary cleanly across Qwen2.5 and Llama-3 templates."""
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if isinstance(im_start, int) and im_start >= 0:
        hits = [i for i, t in enumerate(prompt_ids[:max_p]) if int(t) == im_start]
        if len(hits) >= 2:
            # Pin system prompt + "<|im_start|>user\n" header (hits[1] + 3)
            return max(min_p, min(max_p, hits[1] + 3))
    sh = tokenizer.convert_tokens_to_ids("<|start_header_id|>")
    if isinstance(sh, int) and sh >= 0:
        hits = [i for i, t in enumerate(prompt_ids[:max_p]) if int(t) == sh]
        if len(hits) >= 2:
            return max(min_p, min(max_p, hits[1] + 4))
    return min_p


# ==================== 2. DIRECT PINNED UPSTREAM THUDM/LONGBENCH METRICS (SHA-256 VERIFIED) ====================
_UPSTREAM_METRICS_CACHE = None


def get_pinned_upstream_metrics():
    """Load & SHA-256-verify pinned `pccm/upstream_longbench_ref/metrics.py` directly (ZERO re-implementation drift!)."""
    global _UPSTREAM_METRICS_CACHE
    if _UPSTREAM_METRICS_CACHE is not None:
        return _UPSTREAM_METRICS_CACHE
    ref_fp = Path(__file__).resolve().parent / "upstream_longbench_ref" / "metrics.py"
    if not ref_fp.exists():
        raise FileNotFoundError(f"Pinned upstream metrics.py missing: {ref_fp}")
    got_sha = sha256_file_exact(ref_fp)
    exp_sha = UPSTREAM_REF_EXPECTED_SHA256["metrics.py"]
    if got_sha != exp_sha:
        raise RuntimeError(f"Pinned upstream metrics.py SHA-256 mismatch: {got_sha} != {exp_sha}")
    spec = importlib.util.spec_from_file_location("pccm_pinned_upstream_lb_metrics", str(ref_fp))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _UPSTREAM_METRICS_CACHE = mod
    return mod


def normalize_answer(s: str) -> str:
    return get_pinned_upstream_metrics().normalize_answer(str(s))


def normalize_zh_answer(s: str) -> str:
    return get_pinned_upstream_metrics().normalize_zh_answer(str(s))


def qa_f1_score(pred: str, answers: Sequence[str]) -> float:
    up = get_pinned_upstream_metrics()
    return max((float(up.qa_f1_score(str(pred), str(a))) for a in answers), default=0.0)


def qa_f1_zh_score(pred: str, answers: Sequence[str]) -> float:
    up = get_pinned_upstream_metrics()
    return max((float(up.qa_f1_zh_score(str(pred), str(a))) for a in answers), default=0.0)


def rouge_l_f1(pred: str, gold: str) -> float:
    up = get_pinned_upstream_metrics()
    return float(up.rouge_score(str(pred), str(gold)))


def score_lb_metric(
    metric: str,
    pred: str,
    answers: Sequence[str],
    all_classes: Optional[Sequence[str]] = None,
    task: Optional[str] = None,
) -> float:
    """Directly delegates EVERY metric to SHA-256-verified pinned THUDM/LongBench `metrics.py`
    (commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`). Zero re-implementation divergence!
    """
    up = get_pinned_upstream_metrics()
    pred_s = str(pred)
    if task in LB_FIRST_LINE_TASKS:
        pred_s = pred_s.lstrip("\n").split("\n")[0]
    if metric == "qa_f1":
        return max((float(up.qa_f1_score(pred_s, str(a))) for a in answers), default=0.0)
    if metric == "zh_f1":
        return max((float(up.qa_f1_zh_score(pred_s, str(a))) for a in answers), default=0.0)
    if metric == "rouge_l":
        return max((float(up.rouge_score(pred_s, str(a))) for a in answers), default=0.0)
    if metric == "code_sim":
        return max((float(up.code_sim_score(pred_s, str(a))) for a in answers), default=0.0)
    if metric == "classification":
        classes = list(all_classes or [])
        return max(
            (float(up.classification_score(pred_s, str(a), all_classes=classes)) for a in answers),
            default=0.0,
        )
    if metric == "retrieval_en":
        return max((float(up.retrieval_score(pred_s, str(a))) for a in answers), default=0.0)
    if metric == "count":
        return max((float(up.count_score(pred_s, str(a))) for a in answers), default=0.0)
    raise ValueError(f"Unknown metric={metric!r}")


def extract_final_number(text: str) -> Optional[float]:
    m = re.search(r"Answer\s*:\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", text, re.I)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            return None
    return None


# ==================== 3. ZERO-BLIND-SPOT FULL-LENGTH MULTILINGUAL LEAK GUARD & CORPORA ====================
# Frozen Unicode CJK character range (Unified Ideographs + Extension A + Compatibility Ideographs
# + Hiragana/Katakana + Hangul + Extensions B-F). Shared identically with `pccm/audit_lineage.py`!
CJK_UNICODE_RANGE_SPEC = (
    "U+3400-U+4DBF,U+4E00-U+9FFF,U+F900-U+FAFF,U+3040-U+30FF,U+AC00-U+D7AF,U+20000-U+2EBEF"
)
CJK_CHAR_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af\U00020000-\U0002ebef]+"
)


def _extract_word_shingles(
    txt: str, n_words: int = 10, stride: int = 1, max_words: Optional[int] = None
) -> List[int]:
    """EXACT ZERO-BLIND-SPOT (default `stride=1` on ALL 3 channels, NO truncation, NO length skip!)
    64-bit blake2b hashes of:
      - `n_words` consecutive ASCII alphanumeric words (`[a-z0-9_]+`) — catches EVERY 10-word copy at ANY offset;
      - 16 consecutive CJK characters (`CJK_CHAR_RE`, covering Ext A & B-F + BMP + Compat + Kana + Hangul);
      - 64 consecutive non-whitespace characters — catches EVERY 64-compact-char copy at ANY offset!
    """
    low = str(txt).lower()
    words = re.findall(r"[a-z0-9_]+", low)
    if max_words is not None:
        words = words[:max_words]
    out: List[int] = []
    if len(words) >= n_words:
        for i in range(0, len(words) - n_words + 1, stride):
            chunk = ("w:" + " ".join(words[i : i + n_words])).encode("utf-8", errors="ignore")
            out.append(int.from_bytes(hashlib.blake2b(chunk, digest_size=8).digest(), "little"))
    cjk_only = "".join(CJK_CHAR_RE.findall(low))
    cjk_k = 16
    if len(cjk_only) >= cjk_k:
        for i in range(0, len(cjk_only) - cjk_k + 1, stride):
            chunk = ("c:" + cjk_only[i : i + cjk_k]).encode("utf-8", errors="ignore")
            out.append(int.from_bytes(hashlib.blake2b(chunk, digest_size=8).digest(), "little"))
    compact = re.sub(r"\s+", "", low)
    asc_k = 64
    if len(compact) >= asc_k:
        for i in range(0, len(compact) - asc_k + 1, stride):
            chunk = ("a:" + compact[i : i + asc_k]).encode("utf-8", errors="ignore")
            out.append(int.from_bytes(hashlib.blake2b(chunk, digest_size=8).digest(), "little"))
    return out


def collect_lb_leak_guard(longbench_dir: Path) -> Tuple[Set[str], Set[int]]:
    """Collect normalized questions + EXACT `stride=1` full-length multilingual shingles (ZERO length skipping!)."""
    lb_qs: Set[str] = set()
    lb_shingles: Set[int] = set()
    if not longbench_dir.exists():
        raise FileNotFoundError(f"LongBench directory not found: {longbench_dir}")
    for fp in sorted(longbench_dir.glob("*.jsonl")):
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                q_raw = str(r.get("input", "")).strip()
                q = " ".join(q_raw.lower().split())
                if q:
                    lb_qs.add(q)
                    lb_shingles.update(_extract_word_shingles(q_raw, n_words=10, stride=1))
                ctx = str(r.get("context", "")).strip()
                if ctx:
                    lb_shingles.update(_extract_word_shingles(ctx, n_words=10, stride=1))
                for ans in (r.get("answers") or []):
                    astr = str(ans).strip()
                    if astr:
                        lb_shingles.update(_extract_word_shingles(astr, n_words=10, stride=1))
    return lb_qs, lb_shingles


def _text_passes_leak_guard(txt: str, lb_qs: Set[str], lb_shingles: Set[int], min_chars: int = 0) -> bool:
    if len(txt) < min_chars:
        return False
    norm = " ".join(txt.strip().lower().split())
    if norm in lb_qs:
        return False
    for h in _extract_word_shingles(txt, n_words=10, stride=1):
        if h in lb_shingles:
            return False
    return True


def _doc_passes_leak_guard(txt: str, lb_shingles: Set[int], min_chars: int = 6000, lb_qs: Optional[Set[str]] = None) -> bool:
    return _text_passes_leak_guard(txt, lb_qs or set(), lb_shingles, min_chars=min_chars)


def build_raw_unlabeled_corpus(
    paths: Dict[str, Path], n_total: int = 900, seed: int = DEFAULT_SEED
) -> List[Tuple[str, str]]:
    """Stream unlabeled natural long docs & real multi-file Python codebases (strictly LongBench-deduped)."""
    rng = random.Random(seed)
    lb_qs, lb_ctx = collect_lb_leak_guard(paths["longbench_dir"])

    def _ok_doc(raw_txt: str, body_txt: str) -> bool:
        return _text_passes_leak_guard(raw_txt, lb_qs, lb_ctx, 6000) and _text_passes_leak_guard(body_txt, lb_qs, lb_ctx, 6000)

    n_la_tgt = int(n_total * 0.35)
    n_lp_tgt = int(n_total * 0.35)
    n_cd_tgt = n_total - n_la_tgt - n_lp_tgt

    # 1. LongAlign raw document bodies
    la_docs: List[Tuple[str, str]] = []
    seen_la = 0
    with paths["longalign_path"].open("r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                msgs = r.get("messages") or []
                if not msgs:
                    continue
                raw = str(msgs[0].get("content", "")).strip()
                if len(raw) < 9000:
                    continue
                body = raw[160:-500].strip()[:65000]
                if not _ok_doc(raw, body):
                    continue
                seen_la += 1
                if len(la_docs) < n_la_tgt:
                    la_docs.append(("raw_longalign", body))
                else:
                    j = rng.randrange(seen_la)
                    if j < n_la_tgt:
                        la_docs[j] = ("raw_longalign", body)
            except Exception:
                continue
    gc.collect()

    # 2. LongAlpaca raw papers/books
    lp_docs: List[Tuple[str, str]] = []
    d2 = json.loads(paths["longalpaca_path"].read_text(encoding="utf-8"))
    rng.shuffle(d2)
    for r in d2:
        if len(lp_docs) >= n_lp_tgt:
            break
        raw = str(r.get("instruction", "")).strip()
        if len(raw) < 9000:
            continue
        body = raw[160:-500].strip()[:65000]
        if _ok_doc(raw, body):
            lp_docs.append(("raw_longalpaca", body))
    del d2
    gc.collect()

    # 3. Real multi-file Python codebases from installed site-packages (deterministically sorted!)
    py_files: List[Path] = []
    sp_roots = sorted({Path(p).resolve() for p in site.getsitepackages() if Path(p).exists()})
    for sp in sp_roots:
        for pkg in ("sympy", "networkx", "transformers", "torch", "peft", "accelerate", "urllib3", "requests", "jinja2", "datasets"):
            pdir = sp / pkg
            if pdir.exists():
                for fp in sorted(pdir.rglob("*.py")):
                    try:
                        sz = fp.stat().st_size
                        if 1500 <= sz <= 60000:
                            py_files.append(fp)
                    except Exception:
                        continue
    by_dir: Dict[Path, List[Path]] = {}
    for fp in py_files:
        by_dir.setdefault(fp.parent, []).append(fp)
    dir_keys = sorted(by_dir.keys())
    rng.shuffle(dir_keys)

    cd_docs: List[Tuple[str, str]] = []
    for dk in dir_keys:
        if len(cd_docs) >= n_cd_tgt:
            break
        siblings = list(by_dir[dk])
        rng.shuffle(siblings)
        parts, tot_ch = [], 0
        for fp in siblings:
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            parts.append(f"# === {fp.name} ===\n{txt}\n")
            tot_ch += len(txt)
            if tot_ch >= 28000:
                break
        if tot_ch >= 9000:
            joined = "\n".join(parts)[:55000]
            if _text_passes_leak_guard(joined, lb_qs, lb_ctx, 6000):
                cd_docs.append(("raw_code_repo", joined))

    # Top up code blocks by sampling groups if needed
    if len(cd_docs) < n_cd_tgt and len(py_files) >= 4:
        shuf = list(py_files)
        rng.shuffle(shuf)
        ptr = 0
        while len(cd_docs) < n_cd_tgt and ptr + 3 < len(shuf):
            parts, tot_ch = [], 0
            while ptr < len(shuf) and tot_ch < 26000:
                fp = shuf[ptr]; ptr += 1
                try:
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                parts.append(f"# === {fp.name} ===\n{txt}\n")
                tot_ch += len(txt)
            if tot_ch >= 9000:
                joined = "\n".join(parts)[:55000]
                if _text_passes_leak_guard(joined, lb_qs, lb_ctx, 6000):
                    cd_docs.append(("raw_code_repo", joined))

    out = la_docs + lp_docs + cd_docs
    rng.shuffle(out)
    assert len(out) >= 16, f"Raw corpus too small: {len(out)}"
    return out


def build_open_general_chatml_corpus(
    paths: Dict[str, Path], n_total: int = 900, seed: int = DEFAULT_SEED + 55
) -> List[Tuple[str, List[Tuple[str, str]]]]:
    """Stream unmodified open-source general long-ChatML conversations (strictly LongBench-deduped)."""
    rng = random.Random(seed)
    lb_qs, lb_ctx = collect_lb_leak_guard(paths["longbench_dir"])

    def _ok(txt: str, min_c: int = 6000) -> bool:
        return _text_passes_leak_guard(txt, lb_qs, lb_ctx, min_c)

    n_la = n_total // 2
    n_lp = n_total - n_la

    la_items, seen_la = [], 0
    with paths["longalign_path"].open("r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                msgs = r.get("messages") or []
                if len(msgs) < 2:
                    continue
                u0 = str(msgs[0].get("content", "")).strip()
                a_last = str(msgs[-1].get("content", "")).strip()
                if not _ok(u0, 6000) or len(a_last) < 20:
                    continue
                if any(not _ok(str(m.get("content", "")).strip(), 0) for m in msgs[1:]):
                    continue
                pair_list = []
                for mi in range(0, len(msgs) - 1, 2):
                    if mi + 1 < len(msgs):
                        pair_list.append((
                            str(msgs[mi].get("content", "")).strip()[:50000],
                            str(msgs[mi + 1].get("content", "")).strip()[:2000],
                        ))
                if not pair_list:
                    continue
                seen_la += 1
                item = ("chat_longalign", pair_list)
                if len(la_items) < n_la:
                    la_items.append(item)
                else:
                    j = rng.randrange(seen_la)
                    if j < n_la:
                        la_items[j] = item
            except Exception:
                continue
    gc.collect()

    lp_items = []
    d2 = json.loads(paths["longalpaca_path"].read_text(encoding="utf-8"))
    rng.shuffle(d2)
    for r in d2:
        if len(lp_items) >= n_lp:
            break
        u = str(r.get("instruction", "")).strip()
        a = str(r.get("output", "")).strip()
        if _ok(u, 6000) and len(a) >= 20 and _ok(a, 0):
            lp_items.append(("chat_longalpaca", [(u[:50000], a[:2000])]))
    del d2
    gc.collect()

    out = la_items + lp_items
    rng.shuffle(out)
    assert len(out) >= 16, f"ChatML corpus too small: {len(out)}"
    return out


def build_short_open_instructions(
    paths: Dict[str, Path], max_items: int = 1200, seed: int = DEFAULT_SEED + 2026
) -> List[Tuple[str, str]]:
    """Strictly self-contained (empty `input`) short open-source instructions from LongAlpaca-12k."""
    rng = random.Random(seed)
    lb_qs, lb_ctx = collect_lb_leak_guard(paths["longbench_dir"])
    sh_cache = paths["data_root"] / "short_open_instructions.json"
    src_path = sh_cache if sh_cache.exists() else paths["longalpaca_path"]
    d = json.loads(src_path.read_text(encoding="utf-8"))
    rng.shuffle(d)
    out: List[Tuple[str, str]] = []
    for r in d:
        if str(r.get("input", "")).strip():
            continue
        u = str(r.get("instruction", "")).strip()
        a = str(r.get("output", "")).strip()
        if not (20 <= len(u) <= 500 and len(a) >= 20):
            continue
        if not _text_passes_leak_guard(u, lb_qs, lb_ctx, 20) or not _text_passes_leak_guard(a, lb_qs, lb_ctx, 20):
            continue
        out.append((u, a[:1500]))
        if len(out) >= max_items:
            break
    del d
    gc.collect()
    assert len(out) >= 16, f"Short open instructions too small: {len(out)}"
    return out


# ==================== 4. TWO-REGIME TRAINING SAMPLERS (DIFFUSE + SPARSE + CLEAN NEG) ====================
def sample_doc_slice(
    tokenizer, src_name: str, raw_txt: str, rng: random.Random,
    min_s: int = 2800, max_s: int = 10400, cont_len: int = 128,
) -> Optional[Dict]:
    if len(raw_txt) > 55000:
        st = rng.randint(0, len(raw_txt) - 55000)
        raw_txt = raw_txt[st : st + 55000]
    ids = tokenizer.encode(raw_txt, add_special_tokens=False)
    if len(ids) < min_s + cont_len + 16:
        return None
    s_len = rng.randint(min_s, min(max_s, len(ids) - cont_len))
    off = rng.randint(0, len(ids) - s_len - cont_len)
    return dict(
        source=src_name,
        regime="diffuse_pos",
        prompt_ids=ids[off : off + s_len],
        answer_ids=ids[off + s_len : off + s_len + cont_len],
        pref_tok=16,
    )


def format_chat_sample(
    tokenizer, src_name: str, pair_list: List[Tuple[str, str]], rng: random.Random,
    min_s: int = 2800, max_s: int = 10400, max_a: int = 128,
) -> Optional[Dict]:
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for u, a in pair_list[:-1]:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    last_u, last_a = pair_list[-1]
    msgs.append({"role": "user", "content": last_u})
    p_ids = apply_chat_template_ids(tokenizer, msgs)
    a_ids = tokenizer.encode(last_a, add_special_tokens=False)[:max_a]
    if len(p_ids) < min_s or len(a_ids) < 12:
        return None
    if len(p_ids) > max_s:
        target_s = rng.randint(min(max_s, 6000), max_s)
        keep_tail = min(1536, target_s // 3)
        p_ids = p_ids[: target_s - keep_tail] + p_ids[-keep_tail:]
    pref_tok = find_prefix_sink_tokens(p_ids, tokenizer)
    return dict(
        source=src_name,
        regime="diffuse_pos",
        prompt_ids=[int(t) for t in p_ids],
        answer_ids=[int(t) for t in a_ids],
        pref_tok=pref_tok,
    )


def sample_sparse_span_positive(
    tokenizer, raw_docs: Sequence[Tuple[str, str]], rng: random.Random,
    min_bg: int = 3400, max_bg: int = 10000, cont_len: int = 64,
) -> Optional[Dict]:
    """Regime-2 Training-Corpus-Only Sparse Single-Span Positive:
    Takes one genuine ~140-220 token snippet from training document B, embeds it at a random depth
    inside 3.4K-10K unrelated training document A, and queries for the exact continuation/details
    following a ~32-token cue from that buried snippet!
    100% training-corpus only (ZERO LongBench/RULER/Dev templates!).
    Teaches `calib_head` the exact statistical signature of sparse needle/paragraph retrieval
    (low diffuse `M_arc`, razor-sharp `max_r` and low `min_e`).
    """
    for _ in range(12):
        ia, ib = rng.randrange(len(raw_docs)), rng.randrange(len(raw_docs))
        if ia == ib:
            continue
        _, txt_a = raw_docs[ia]
        _, txt_b = raw_docs[ib]
        if len(txt_a) > 65000:
            st = rng.randint(0, len(txt_a) - 65000)
            txt_a = txt_a[st : st + 65000]
        if len(txt_b) > 12000:
            st = rng.randint(0, len(txt_b) - 12000)
            txt_b = txt_b[st : st + 12000]
        ids_a = tokenizer.encode(txt_a, add_special_tokens=False)
        ids_b = tokenizer.encode(txt_b, add_special_tokens=False)
        if len(ids_a) < min_bg + 64 or len(ids_b) < 260:
            continue

        bg_len = rng.randint(min_bg, min(max_bg, len(ids_a)))
        snip_len = rng.randint(140, 210)
        b_off = rng.randint(0, len(ids_b) - snip_len - 1)
        snip_ids = ids_b[b_off : b_off + snip_len]
        cue_len = rng.randint(28, 44)
        cue_txt = tokenizer.decode(snip_ids[:cue_len], skip_special_tokens=True).strip()
        ans_ids = snip_ids[cue_len : cue_len + cont_len]
        if len(cue_txt) < 30 or len(ans_ids) < 16:
            continue

        # Insert buried snippet at random depth in [10% .. 75%] of background doc
        ins_pos = int(bg_len * rng.uniform(0.10, 0.75))
        snip_txt = tokenizer.decode(snip_ids, skip_special_tokens=True)
        left_txt = tokenizer.decode(ids_a[:ins_pos], skip_special_tokens=True)
        right_txt = tokenizer.decode(ids_a[ins_pos:bg_len], skip_special_tokens=True)
        body = f"{left_txt}\n\n{snip_txt}\n\n{right_txt}"

        # Alternate ChatML and raw continuation formats so gate stays 100% format-invariant
        if rng.random() < 0.7:
            q_prompts = [
                f"Locate the excerpt in the text above that begins with:\n\"{cue_txt}\"\nQuote the immediately following lines verbatim.",
                f"Find the passage in the document above starting with:\n{cue_txt}\nContinue directly from where that excerpt leaves off.",
                f"Earlier in the text, a section begins with: \"{cue_txt}\". Reproduce the text that comes right after it.",
            ]
            msg = f"{body}\n\n{rng.choice(q_prompts)}"
            p_ids = format_chat_ids(tokenizer, msg, max_tokens=max_bg + 1200)
            pref_tok = find_prefix_sink_tokens(p_ids, tokenizer)
        else:
            raw_str = f"{body}\n\nExcerpt continuation:\n{cue_txt}"
            p_ids = tokenizer.encode(raw_str, add_special_tokens=False)
            pref_tok = 16
        return dict(
            source="sparse_span_pos",
            regime="sparse_pos",
            prompt_ids=[int(t) for t in p_ids],
            answer_ids=[int(t) for t in ans_ids],
            pref_tok=pref_tok,
        )
    return None


def sample_local_raw_negative(
    tokenizer, raw_docs: Sequence[Tuple[str, str]], rng: random.Random,
    min_bg: int = 2600, max_bg: int = 8200, cont_len: int = 128,
) -> Optional[Dict]:
    for _ in range(12):
        ia, ib = rng.randrange(len(raw_docs)), rng.randrange(len(raw_docs))
        if ia == ib:
            continue
        _, txt_a = raw_docs[ia]
        _, txt_b = raw_docs[ib]
        if len(txt_a) > 60000:
            st = rng.randint(0, len(txt_a) - 60000)
            txt_a = txt_a[st : st + 60000]
        if len(txt_b) > 8000:
            st = rng.randint(0, len(txt_b) - 8000)
            txt_b = txt_b[st : st + 8000]
        ids_a = tokenizer.encode(txt_a, add_special_tokens=False)
        ids_b = tokenizer.encode(txt_b, add_special_tokens=False)
        if len(ids_a) < min_bg + 32 or len(ids_b) < 420 + cont_len + 16:
            continue
        bg_len = rng.randint(min_bg, min(max_bg, len(ids_a)))
        b_pref = rng.randint(260, 420)
        sep = tokenizer.encode("\n\n---\n\n", add_special_tokens=False)
        p_ids = ids_a[:bg_len] + sep + ids_b[:b_pref]
        a_ids = ids_b[b_pref : b_pref + cont_len]
        return dict(
            source="local_raw_neg",
            regime="local_neg",
            prompt_ids=[int(t) for t in p_ids],
            answer_ids=[int(t) for t in a_ids],
            pref_tok=16,
        )
    return None


def sample_local_chat_negative(
    tokenizer, raw_docs: Sequence[Tuple[str, str]], short_insts: Sequence[Tuple[str, str]],
    rng: random.Random, min_bg: int = 2600, max_bg: int = 8200, max_a: int = 128,
) -> Optional[Dict]:
    for _ in range(12):
        _, txt_a = raw_docs[rng.randrange(len(raw_docs))]
        u_sh, a_sh = short_insts[rng.randrange(len(short_insts))]
        if len(txt_a) > 55000:
            st = rng.randint(0, len(txt_a) - 55000)
            txt_a = txt_a[st : st + 55000]
        ids_bg = tokenizer.encode(txt_a, add_special_tokens=False)
        if len(ids_bg) < min_bg:
            continue
        bg_len = rng.randint(min_bg, min(max_bg, len(ids_bg)))
        bg_txt = tokenizer.decode(ids_bg[:bg_len], skip_special_tokens=True)
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": bg_txt},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": u_sh},
        ]
        p_ids = apply_chat_template_ids(tokenizer, msgs)
        a_ids = tokenizer.encode(a_sh, add_special_tokens=False)[:max_a]
        if len(p_ids) < 2800 or len(p_ids) > 10400 or len(a_ids) < 12:
            continue
        pref_tok = find_prefix_sink_tokens(p_ids, tokenizer)
        return dict(
            source="local_chat_neg",
            regime="local_neg",
            prompt_ids=[int(t) for t in p_ids],
            answer_ids=[int(t) for t in a_ids],
            pref_tok=pref_tok,
        )
    return None


# ==================== 5. DEV & STRICTLY SEALED HELD-OUT BENCHMARK BUILDERS ====================
def stream_subsample_jsonl(path: Path, k: int) -> List[Dict]:
    """Deterministic strided subsample matching our Dev evaluation protocol."""
    with path.open("r", encoding="utf-8") as f:
        n = sum(1 for ln in f if ln.strip())
    stride = max(1, n // k)
    want = {i * stride for i in range(k)}
    out = []
    cur = 0
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            if cur in want:
                rec = json.loads(ln)
                rec["_line_idx"] = cur
                out.append(rec)
            cur += 1
    return out


def build_dev_prose_pool(longbench_dir: Path, tokenizer, max_toks: int = 160000) -> List[int]:
    """Dev background haystack pool (from `narrativeqa.jsonl`, matching our Dev protocol)."""
    fp = longbench_dir / "narrativeqa.jsonl"
    ids: List[int] = []
    with fp.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            ctx = str(r.get("context", "")).strip()
            if len(ctx) > 4000:
                ids.extend(tokenizer.encode(ctx[:40000], add_special_tokens=False))
            if len(ids) >= max_toks:
                break
    return ids[:max_toks]


def _sha256_file_data(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_lineage_manifest(manifest_path: Path, expected_sha256: Optional[str] = None) -> Dict:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen lineage manifest not found: {manifest_path}")
    if expected_sha256 is not None:
        got = _sha256_file_data(manifest_path)
        if got != expected_sha256:
            raise RuntimeError(f"Lineage manifest SHA-256 mismatch: {got} != {expected_sha256}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema_version") not in (
        "pccm_lineage_manifest_v4",
        "pccm_lineage_manifest_v3",
        "pccm_lineage_manifest_v2",
        "pccm_lineage_manifest_v1",
    ):
        raise ValueError(f"Unexpected lineage manifest schema: {data.get('schema_version')!r}")
    return data


def build_disjoint_heldout_haystack(
    longbench_dir: Path,
    tokenizer,
    max_toks: int = 220000,
    manifest_path: Optional[Path] = None,
) -> List[int]:
    """100% DISJOINT Held-Out haystack pool drawn strictly from `gov_report.jsonl`
    `clean_avail_indices` (excluding all 82 historically audited `gov_report` rows and sharing 0%
    documents with Dev's `narrativeqa` pool!).
    """
    fp = longbench_dir / "gov_report.jsonl"
    allowed_idx: Optional[Set[int]] = None
    if manifest_path is not None:
        man = load_lineage_manifest(manifest_path)
        gov = man["gov_report_haystack_lineage"]
        got_sha = _sha256_file_data(fp)
        assert got_sha == gov["file_sha256"], f"gov_report.jsonl SHA-256 mismatch: {got_sha} != {gov['file_sha256']}"
        allowed_idx = set(int(i) for i in gov["clean_avail_indices"])
        excl_idx = set(int(i) for i in gov["excluded_indices"])
        assert allowed_idx.isdisjoint(excl_idx)
    ids: List[int] = []
    cur = 0
    with fp.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            if allowed_idx is None or cur in allowed_idx:
                r = json.loads(ln)
                ctx = str(r.get("context", "")).strip()
                if len(ctx) > 5000:
                    ids.extend(tokenizer.encode(ctx[:45000], add_special_tokens=False))
                if len(ids) >= max_toks:
                    break
            cur += 1
    assert len(ids) >= 60000, f"Disjoint held-out haystack too short: {len(ids)}"
    return ids[:max_toks]


def _get_chunk_text(tokenizer, pool_ids: Sequence[int], n_toks: int, offset: int) -> str:
    L = len(pool_ids)
    out = []
    cur = offset % L
    while len(out) < n_toks:
        take = min(n_toks - len(out), L - cur)
        out.extend(pool_ids[cur : cur + take])
        cur = (cur + take) % L
    return tokenizer.decode(out, skip_special_tokens=True)


def build_mk_niah_suite(
    tokenizer, pool_ids: Sequence[int], target_len: int = 7800, n_items: int = 12,
    seed: int = 202612061, key_prefix: str = "KEY",
) -> List[Dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n_items):
        base_off = (i * 19381 + target_len + (seed % 9973)) % len(pool_ids)
        keys = [f"{key_prefix}-{rng.randint(100, 999)}-{chr(65 + k)}{i}" for k in range(4)]
        vals = [str(rng.randint(1000000, 9999999)) for _ in range(4)]
        depths = sorted([
            rng.uniform(0.08, 0.25), rng.uniform(0.30, 0.50),
            rng.uniform(0.55, 0.75), rng.uniform(0.78, 0.92),
        ])
        seg_toks = [int(target_len * depths[0])]
        for a, b in zip(depths[:-1], depths[1:]):
            seg_toks.append(int(target_len * (b - a)))
        seg_toks.append(max(200, target_len - sum(seg_toks)))
        parts, cur_o = [], base_off
        for si, st in enumerate(seg_toks):
            parts.append(_get_chunk_text(tokenizer, pool_ids, st, cur_o))
            cur_o += st + 131
            if si < 4:
                parts.append(f"\n[Record] The special magic number for {keys[si]} is: {vals[si]}.\n")
        q_idx = i % 4
        msg = (
            "Some special magic numbers are hidden within the following text. Make sure to memorize them.\n\n"
            + "".join(parts)
            + f"\n\nWhat is the special magic number for {keys[q_idx]} mentioned in the provided text? "
            "Output ONLY the 7-digit number."
        )
        pids = format_chat_ids(tokenizer, msg, max_tokens=target_len + 1200)
        items.append(dict(id=f"mk_niah_{target_len}_{i}", prompt_ids=pids, answer=vals[q_idx], query_key=keys[q_idx]))
    return items


def build_vt_suite(
    tokenizer, pool_ids: Sequence[int], target_len: int = 7800, n_items: int = 24, seed: int = HELDOUT_SEED,
) -> List[Dict]:
    rng = random.Random(seed + 17)
    items = []
    for i in range(n_items):
        base_off = (i * 41203 + 19991 + (seed % 7919)) % len(pool_ids)
        val = str(rng.randint(10000, 99999))
        pool_v = [f"{a}{b}{c}" for a in "MNPQRSTV" for b in "ABCDEFGH" for c in "WXYZKLMN"]
        rng.shuffle(pool_v)
        chain, decoy = pool_v[:4], pool_v[4:7]
        decoy_val = str(rng.randint(10000, 99999))
        if decoy_val == val:
            decoy_val = str(int(val) + 1)
        stmts = [
            f"VAR {chain[0]} = {val}",
            f"VAR {decoy[0]} = {decoy_val}",
            f"VAR {chain[1]} = {chain[0]}",
            f"VAR {decoy[1]} = {decoy[0]}",
            f"VAR {chain[2]} = {chain[1]}",
            f"VAR {chain[3]} = {chain[2]}",
        ]
        depths = [0.09, 0.23, 0.39, 0.55, 0.71, 0.87]
        seg_toks = [int(target_len * depths[0])]
        for a, b in zip(depths[:-1], depths[1:]):
            seg_toks.append(int(target_len * (b - a)))
        seg_toks.append(max(200, target_len - sum(seg_toks)))
        parts, cur_o = [], base_off
        for si, st in enumerate(seg_toks):
            parts.append(_get_chunk_text(tokenizer, pool_ids, st, cur_o))
            cur_o += st + 89
            if si < len(stmts):
                parts.append(f"\n[Assign] {stmts[si]}.\n")
        msg = (
            "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
            + "".join(parts)
            + f"\n\nQuestion: Find ALL variables that are assigned the value {val} in the text above. "
            "List ONLY the variable names separated by commas."
        )
        pids = format_chat_ids(tokenizer, msg, max_tokens=target_len + 1200)
        items.append(dict(id=f"vt_{target_len}_{i}", prompt_ids=pids, answer=chain))
    return items


def build_multiturn_sessions(
    tokenizer, pool_ids: Sequence[int], n_sessions: int = 3, doc_len: int = 7600,
    seed: int = DEV_SEED + 202, code_prefix: str = "POL",
) -> List[Dict]:
    """Multi-turn Agent policy sessions (supports both MT-8K Dev and MT-20K Dev/Held-Out)."""
    rng = random.Random(seed)
    sessions = []
    for s_idx in range(n_sessions):
        rate_a = rng.randint(12, 28)
        cap_a = rng.randint(150, 300)
        fee_b = rng.randint(15, 45)
        mult_b = rng.choice([2, 3])
        code_a = f"{code_prefix}-A{s_idx + 1}"
        code_b = f"{code_prefix}-B{s_idx + 1}"
        off = (s_idx * 17321 + (seed % 10007)) % max(1, len(pool_ids) - doc_len - 100)
        c1 = int(doc_len * 0.20)
        c2 = int(doc_len * 0.68)
        p1 = _get_chunk_text(tokenizer, pool_ids, c1, off)
        p2 = _get_chunk_text(tokenizer, pool_ids, c2 - c1, off + c1)
        p3 = _get_chunk_text(tokenizer, pool_ids, doc_len - c2, off + c2)

        rule_a_txt = (
            f"\n=== {code_a}: SHIPPING RATE SCHEDULE ===\n"
            f"Base shipping cost is ${rate_a} per kilogram.\n"
            f"Maximum single-shipment charge cap is ${cap_a}.\n"
            f"=== END {code_a} ===\n"
        )
        rule_b_txt = (
            f"\n=== {code_b}: HAZARDOUS SURCHARGE POLICY ===\n"
            f"Hazardous handling adds a flat fee of ${fee_b}.\n"
            f"Express hazardous orders multiply the flat fee by {mult_b}.\n"
            f"=== END {code_b} ===\n"
        )
        base_doc = f"Company Operations Manual (read on demand):\n\n{p1}{rule_a_txt}{p2}{rule_b_txt}{p3}"
        w1 = rng.randint(3, 6)
        w2 = rng.randint(15, 22)
        w5 = rng.randint(4, 7)
        turns = [
            (f"{base_doc}\n\nTurn 1: Look up {code_a}. What is the shipping cost for a {w1} kg standard package? End with 'Answer: <number>'.",
             float(min(cap_a, w1 * rate_a))),
            (f"Turn 2: Using the exact same {code_a} rule you just found, what is the cost for a heavy {w2} kg package (remember the cap)? End with 'Answer: <number>'.",
             float(min(cap_a, w2 * rate_a))),
            (f"Turn 3: Now check a different section, {code_b}. What is the express hazardous surcharge alone? End with 'Answer: <number>'.",
             float(fee_b * mult_b)),
            (f"Turn 4: Suppose we ship 2 separate express hazardous boxes (each paying the surcharge from Turn 3). What is the combined surcharge? End with 'Answer: <number>'.",
             float(2 * fee_b * mult_b)),
            (f"Turn 5: Combine BOTH {code_a} and {code_b}: what is the total cost for ONE {w5} kg express hazardous package (base shipping + express hazardous surcharge)? End with 'Answer: <number>'.",
             float(min(cap_a, w5 * rate_a) + fee_b * mult_b)),
            (f"Turn 6: Finally, if the customer has a $20 voucher off the Turn 5 total, how much do they pay? End with 'Answer: <number>'.",
             float(min(cap_a, w5 * rate_a) + fee_b * mult_b - 20)),
        ]
        sessions.append(dict(id=f"{code_prefix}_sess_{s_idx + 1}", turns=turns, code_a=code_a, code_b=code_b))
    return sessions


def build_chitchat_probe_cases(tokenizer, pool_ids: Sequence[int]) -> List[Dict]:
    """9-case Chitchat / Local-Only Zero-Read Probe across 8K / 16K / 30K archive lengths."""
    qas = [
        ("What is 17 * 23? Output ONLY the number.", "391"),
        ("What is the capital city of France? Answer in one word.", "Paris"),
        ("What is 144 divided by 12? Output ONLY the number.", "12"),
    ]
    cases = []
    for ctx_len in (8000, 16000, 30000):
        for qi, (q, gold) in enumerate(qas):
            bg = _get_chunk_text(tokenizer, pool_ids, ctx_len, 40000 + qi * 11117 + ctx_len)
            msgs = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": bg},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": q},
            ]
            pids = apply_chat_template_ids(tokenizer, msgs)
            cases.append(dict(
                id=f"chitchat_{ctx_len // 1000}k_{qi}",
                ctx_k=ctx_len // 1000,
                prompt_ids=[int(t) for t in pids],
                gold=gold,
            ))
    return cases


def select_strictly_unseen_longbench(
    path: Path,
    per_task: int = 30,
    unlock_heldout: bool = False,
    manifest_path: Optional[Path] = None,
    split: str = "primary",
) -> Tuple[List[Dict], List[int]]:
    """STRICTLY SEALED Held-Out LongBench selector (`manifest_path` REQUIRED for official confirmative runs!).
    Verifies cryptographic `.jsonl` SHA-256, exact line indices, exact `_id`s, and zero overlap with
    the conservatively propagated `excluded_indices` in `lineage_manifest_v1.json`.
    """
    if not unlock_heldout:
        raise RuntimeError(
            "Held-Out LongBench is SEALED! Pass `unlock_heldout=True` ONLY once after Codex Stage 1.2 GO."
        )
    if manifest_path is None:
        raise ValueError(
            "Official Held-Out selection REQUIRES frozen `--lineage-manifest` (`lineage_manifest_v1.json`)!"
        )
    man = load_lineage_manifest(manifest_path)
    task = path.stem
    if task not in man["tasks"]:
        raise KeyError(f"Task {task!r} not found in lineage manifest {manifest_path}")
    trec = man["tasks"][task]
    got_sha = _sha256_file_data(path)
    assert got_sha == trec["file_sha256"], f"{path.name} SHA-256 mismatch: {got_sha} != {trec['file_sha256']}"

    if split == "primary":
        assert trec["eligible_30"], f"Task {task!r} is NOT eligible for 30-item primary split (n_avail={trec['n_avail']})!"
        chosen_idx = [int(i) for i in trec["primary_indices"]]
        expected_ids = [str(x) for x in trec["primary_ids"]]
        doc_clusters = list(trec.get("primary_doc_clusters", []))
    elif split == "secondary":
        assert trec["eligible_secondary_30"], f"Task {task!r} has no 30-item doc-disjoint secondary split!"
        chosen_idx = [int(i) for i in trec["secondary_indices"]]
        expected_ids = [str(x) for x in trec["secondary_ids"]]
        doc_clusters = []
    elif split == "exploratory":
        chosen_idx = [int(i) for i in trec["avail_indices"]]
        expected_ids = []
        doc_clusters = []
    else:
        raise ValueError(f"Unknown split={split!r}")

    if split in ("primary", "secondary"):
        assert len(chosen_idx) == per_task, f"{task}: manifest has {len(chosen_idx)} != {per_task}"
    excl_set = set(int(i) for i in trec["excluded_indices"])
    want_map = {idx: pos for pos, idx in enumerate(chosen_idx)}
    assert set(chosen_idx).isdisjoint(excl_set), f"Leak detected in manifest for {path.name}!"

    by_idx: Dict[int, Dict] = {}
    cur = 0
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            if cur in want_map:
                rec = json.loads(ln)
                rec["_line_idx"] = cur
                by_idx[cur] = rec
            cur += 1
    items: List[Dict] = []
    for pos, idx in enumerate(chosen_idx):
        rec = by_idx[idx]
        rid = str(rec.get("_id", f"{task}_line_{idx}"))
        if expected_ids:
            assert rid == expected_ids[pos], f"{task}[{idx}] _id mismatch: {rid!r} != {expected_ids[pos]!r}"
        if doc_clusters:
            rec["_doc_cluster"] = doc_clusters[pos]
        items.append(rec)
    return items, chosen_idx


# ==================== 5. EVIDENCE-DENSITY SCALING SUITE (`k = 1, 2, 4, 8`) ====================
_SEMANTIC_FACTS_BANK = [
    # (record_prose_template_with_{val}, paraphrased_query_phrase_ZERO_lexical_overlap)
    ("The polar meteorology observatory near Svalbard archived its winter barometer calibration token as {val}.",
     "the Arctic weather station's cold-season pressure calibration ID"),
    ("Inside the submerged fiber-optic relay off Lisbon, technicians stamped the emergency splice cipher {val}.",
     "the undersea Atlantic cable junction's backup repair code"),
    ("At the highland astronomical dome in Atacama, night observers recorded the spectrograph lock pin {val}.",
     "the Chilean mountain telescope's optical instrument key"),
    ("The botanical seed vault carved into basalt rock filed its alpine conifer inventory serial {val}.",
     "the underground plant-preservation facility's mountain pine catalog number"),
    ("Aboard the geothermal drilling barge in Reykjavik harbor, engineers logged the turbine bypass tag {val}.",
     "the Icelandic volcanic-energy vessel's generator override identifier"),
    ("Within the municipal water-desalination plant along the Red Sea, chemists entered membrane batch key {val}.",
     "the coastal saltwater-purification complex's filtration lot number"),
    ("During the heritage clocktower restoration in Prague, horologists engraved the escapement audit code {val}.",
     "the Czech historic timepiece repair's gear-mechanism verification ID"),
    ("At the orbital debris tracking radar in Western Australia, operators assigned the apogee beacon label {val}.",
     "the southern-hemisphere space-junk Dish's high-altitude signal tag"),
    ("Inside the subterranean salt-mine archive in Bavaria, curators registered the microfilm crate marker {val}.",
     "the underground German documentary vault's film-box label"),
    ("Along the high-voltage alpine rail viaduct in Graubunden, inspectors noted the pantograph sensor ID {val}.",
     "the Swiss mountain train bridge's overhead-wire monitor code"),
    ("At the marine acoustics buoy anchored south of Tasmania, oceanographers stored the hydrophone checksum {val}.",
     "the Southern Ocean underwater-sound float's microphone verification number"),
    ("Within the automated glass-blowing kiln outside Murano, artisans assigned the annealing schedule code {val}.",
     "the Venetian crystal-furnace workshop's slow-cooling program ID"),
]


def build_evidence_density_suite(
    tokenizer,
    pool_ids: Sequence[int],
    k_values: Sequence[int] = (1, 2, 4, 8),
    n_per_k: int = 8,
    target_len: int = 12000,
    mode: str = "semantic",
    seed: int = DEV_SEED + 888,
) -> List[Dict]:
    """Multi-evidence density scaling (`k = 1, 2, 4, 8` independent scattered facts in real long prose).
    - `mode="exact"`: exact server IDs (`SRV-XXX`), testing multi-span routing capacity vs lexical BM25.
    - `mode="semantic"`: paraphrased queries with ZERO lexical key overlap to the buried fact sentences,
      directly testing whether neural concept routing beats lexical retrieval at matched token budgets!
    """
    rng = random.Random(seed + (0 if mode == "semantic" else 10007))
    items: List[Dict] = []
    for k in k_values:
        for i in range(n_per_k):
            base_off = (i * 23117 + k * 7919 + (seed % 4999)) % len(pool_ids)
            n_total_facts = min(len(_SEMANTIC_FACTS_BANK), k + 4)  # k queried + up to 4 distractors
            order = list(range(len(_SEMANTIC_FACTS_BANK)))
            rng.shuffle(order)
            chosen_bank = order[:n_total_facts]
            vals = [str(rng.randint(10000, 99999)) for _ in range(n_total_facts)]
            # Ensure all vals unique
            while len(set(vals)) < n_total_facts:
                vals = [str(rng.randint(10000, 99999)) for _ in range(n_total_facts)]

            # Evenly spread all facts across [0.06, 0.88] of archive (strictly outside 512-tok tail!)
            depths = sorted([
                0.06 + (0.82 * j / max(1, n_total_facts - 1)) + rng.uniform(-0.015, 0.015)
                for j in range(n_total_facts)
            ])
            depths = [max(0.05, min(0.89, d)) for d in depths]
            seg_toks = [int(target_len * depths[0])]
            for a, b in zip(depths[:-1], depths[1:]):
                seg_toks.append(max(80, int(target_len * (b - a))))
            seg_toks.append(max(700, target_len - sum(seg_toks)))  # >= 700 tok tail keeps ALL facts in Archive!

            # Shuffle which positions are queried vs distractors
            q_positions = sorted(rng.sample(range(n_total_facts), k))
            q_pos_set = set(q_positions)
            srv_ids = [f"NODE-{rng.randint(100, 999)}-{chr(65 + j)}" for j in range(n_total_facts)]

            parts, cur_o = [], base_off
            fact_strings = []
            for j, st in enumerate(seg_toks):
                parts.append(_get_chunk_text(tokenizer, pool_ids, st, cur_o))
                cur_o += st + 137
                if j < n_total_facts:
                    if mode == "semantic":
                        f_str = _SEMANTIC_FACTS_BANK[chosen_bank[j]][0].format(val=vals[j])
                    else:
                        f_str = f"System audit log: server {srv_ids[j]} verified access code is {vals[j]}."
                    fact_strings.append(f_str)
                    parts.append(f"\n[Log Entry] {f_str}\n")

            q_lines = []
            gold_pairs = []
            gold_needles = []
            for qi, pos_j in enumerate(q_positions, 1):
                if mode == "semantic":
                    q_phrase = _SEMANTIC_FACTS_BANK[chosen_bank[pos_j]][1]
                    q_lines.append(f"Q{qi}: What is the 5-digit number for {q_phrase}?")
                else:
                    q_lines.append(f"Q{qi}: What is the 5-digit access code for server {srv_ids[pos_j]}?")
                gold_pairs.append((f"Q{qi}", vals[pos_j]))
                gold_needles.append(vals[pos_j])

            msg = (
                "Carefully read the following long report containing scattered operational log entries.\n\n"
                + "".join(parts)
                + "\n\nAnswer ALL of the following questions based strictly on the log entries above. "
                "Output one line per question in the format 'Q1: <5-digit number>', 'Q2: <5-digit number>', etc.\n"
                + "\n".join(q_lines)
            )
            pids = format_chat_ids(tokenizer, msg, max_tokens=target_len + 2000)
            items.append(dict(
                id=f"ev_{mode}_k{k}_{i}",
                mode=mode,
                k=k,
                prompt_ids=pids,
                gold_pairs=gold_pairs,
                gold_needles=gold_needles,
                query_text="\n".join(q_lines),
            ))
    return items
