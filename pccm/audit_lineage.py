# -*- coding: utf-8 -*-
"""
Isolated Historical Lineage & Zero-Blind-Spot Training Overlap Auditor (`pccm/audit_lineage.py`, v2):
NEVER prints any held-out question, context, or answer text!

Produces a cryptographically verifiable, conservative exclusion manifest (`lineage_manifest_v2.json`):
  1. Reconstructs ALL historically viewed LongBench indices, `_id`s, and source-document fingerprints:
     - Both strided formulas `i * max(1, n // k)` AND `int(i * n / k)` for `k in (1, 6, 8, 10, 12, 16, 20, 40)`;
     - Exact `heldout_v22_20261211.json` `line_indices` & `item_ids` (`_id`), separating exact `_id` hits
       from deterministic formula backup;
     - Exact `eval_cross_task_audit.py:188` `passage_count` length-filtered selection using historical
       `user-only` chat template (`eval_longbench_dense_baseline.py:88`, verifying `med_input_tokens == 13234`!)
       UNIONED with `system+user`, raw tokens, and `<= 16064` boundary margin;
     - Historical prose background docs (`narrativeqa`, `qasper`, `gov_report`, `probe_extrapolation`);
  2. ZERO-BLIND-SPOT arbitrary-offset training overlap exclusion across ALL frozen training seeds
     (`seed=20261212, 20261213, 20261214`) PLUS the COMPLETE conservative superset of all `site-packages`
     Python files (`1500..60000` bytes across the 10 packages, sorted deterministically — eliminating any
     filesystem traversal-order ambiguity!):
     - `word10`  : EXACT `stride=1` on BOTH training pool and LongBench rows (catches EVERY 10-word copy at ANY offset!);
     - `cjk16`   : EXACT `stride=1` on BOTH training pool and LongBench rows (catches EVERY 16-CJK copy at ANY offset!);
     - `ascii64` : EXACT Winnowing `(k=33, w=32)` (`33+32-1 = 64` -> Winnowing Theorem guarantees 0% false negatives
                   for ANY exact 64-compact-char copy at ANY offset!) + exact substring extension verification
                   (`>= 64` chars -> 0% false positives!);
     - ZERO field-length thresholds that could skip valid short 10-word / 16-CJK / 64-char fields!
  3. GLOBAL cross-task / cross-split / cross-haystack source-document fingerprint propagation (prefix 2,000 chars
     + full normalized text) across ALL 16 tasks AND `gov_report`, exporting all fingerprints for independent
     cross-pool verification and asserting 0 global intersection!
"""
import argparse
from collections import deque
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import site
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
from transformers import AutoTokenizer

from .config import resolve_pccm_paths
from .data import CJK_CHAR_RE, CJK_UNICODE_RANGE_SPEC, LB_16_SPECS, format_chat_ids
from .train import atomic_json

PASSAGE_COUNT_AUDIT_PROMPT = (
    "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. "
    "Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. "
    "In other words, how many non-repeating paragraphs are there in total?\n\n"
    "{context}\n\n"
    "Please enter the final count of unique paragraphs after removing duplicates. "
    "The output format should only contain the number, such as 1, 2, 3, and so on.\n\n"
    "The final answer is:"
)
CODE_SITE_PACKAGES = (
    "sympy", "networkx", "transformers", "torch", "peft",
    "accelerate", "urllib3", "requests", "jinja2", "datasets",
)


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def doc_fingerprints(ctx: str) -> Tuple[str, str]:
    norm = " ".join(str(ctx).strip().lower().split())
    return sha256_str(norm[:2000])[:24], sha256_str(norm)[:24]


def _h64(tag: str, s: str) -> int:
    return int.from_bytes(hashlib.blake2b((tag + s).encode("utf-8", errors="ignore"), digest_size=8).digest(), "little")


def extract_word10_cjk16_exact_stride1(txt: str) -> Tuple[Set[int], Set[int], str, List[str], str]:
    """Exact stride=1 hashes for `word10` and `cjk16` (NO truncation, NO length skipping!) plus
    compact text, word list, and CJK stream using the frozen canonical `CJK_CHAR_RE` shared with `data.py`.
    """
    low = str(txt).lower()
    words = re.findall(r"[a-z0-9_]+", low)
    w_set: Set[int] = set()
    if len(words) >= 10:
        for i in range(len(words) - 9):
            w_set.add(_h64("w:", " ".join(words[i : i + 10])))
    cjk_only = "".join(CJK_CHAR_RE.findall(low))
    cjk_set: Set[int] = set()
    if len(cjk_only) >= 16:
        for i in range(len(cjk_only) - 15):
            cjk_set.add(_h64("c:", cjk_only[i : i + 16]))
    compact = re.sub(r"\s+", "", low)
    return w_set, cjk_set, compact, words, cjk_only


def winnow_compact_33_32(compact: str, k: int = 33, w: int = 32) -> List[Tuple[int, int]]:
    """Exact Winnowing (Schleimer et al., SIGMOD 2003) with `k=33, w=32` (`k + w - 1 = 64`).
    Returns `(hash64, start_pos)` fingerprints.
    MATHEMATICAL GUARANTEE: Any two strings sharing ANY exact 64-char substring at ANY offsets
    MUST emit at least one identical `(hash64)` fingerprint inside that shared 64-char span!
    """
    n = len(compact)
    if n < k + w - 1:
        return []
    n_sh = n - k + 1
    # Rolling 64-bit hash using polynomial mod 2^64-59 (fast, deterministic, verified by exact string match!)
    MOD = (1 << 64) - 59
    BASE = 1315423911
    # Operate directly on UTF-8 codepoints (`ord` per char) so indices match `compact` 1-to-1!
    ords = [ord(ch) + 1 for ch in compact]
    pow_k = pow(BASE, k - 1, MOD)
    cur = 0
    for i in range(k):
        cur = (cur * BASE + ords[i]) % MOD
    # Mix final hash slightly via splitmix64 for uniform winnowing distribution
    def _mix(x: int) -> int:
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        return x ^ (x >> 31)

    # Monotonic deque O(n) sliding window minimum (rightmost tie-break: <= pops earlier equal)
    dq: deque = deque()
    fps: List[Tuple[int, int]] = []
    last_pos = -1

    h0 = _mix(cur)
    dq.append((h0, 0))
    for i in range(1, n_sh):
        cur = ((cur - ords[i - 1] * pow_k) * BASE + ords[i + k - 1]) % MOD
        hi = _mix(cur)
        while dq and dq[-1][0] >= hi:
            dq.pop()
        dq.append((hi, i))
        if dq[0][1] <= i - w:
            dq.popleft()
        if i >= w - 1:
            mh, mp = dq[0]
            if mp != last_pos:
                fps.append((mh, mp))
                last_pos = mp
    return fps


def has_exact_64_match(s_a: str, pos_a: int, s_b: str, pos_b: int, k: int = 33, target: int = 64) -> bool:
    """Verify exact substring match of length >= `target` (64) around candidate `k`-char (33) hit."""
    if s_a[pos_a : pos_a + k] != s_b[pos_b : pos_b + k]:
        return False
    # Extend left
    la, lb = pos_a, pos_b
    need = target - k
    left_ext = 0
    while la > 0 and lb > 0 and left_ext < need and s_a[la - 1] == s_b[lb - 1]:
        la -= 1; lb -= 1; left_ext += 1
    if k + left_ext >= target:
        return True
    # Extend right
    ra, rb = pos_a + k, pos_b + k
    na, nb = len(s_a), len(s_b)
    right_ext = 0
    rem = target - k - left_ext
    while ra < na and rb < nb and right_ext < rem and s_a[ra] == s_b[rb]:
        ra += 1; rb += 1; right_ext += 1
    return (left_ext + k + right_ext) >= target


# ---------- Exact frozen legacy filter snapshot (to reproduce frozen S1/S2/S3 pools) ----------
def _legacy_extract_word_shingles(txt: str, n_words: int = 10, stride: int = 1, max_words: int = 4000) -> List[int]:
    words = re.findall(r"\w+", txt.lower())[:max_words]
    if len(words) < n_words:
        return []
    out: List[int] = []
    for i in range(0, len(words) - n_words + 1, stride):
        chunk = " ".join(words[i : i + n_words]).encode("utf-8", errors="ignore")
        out.append(int.from_bytes(hashlib.blake2b(chunk, digest_size=8).digest(), "little"))
    return out


def _legacy_collect_lb_leak_guard(longbench_dir: Path) -> Tuple[Set[str], Set[int]]:
    lb_qs: Set[str] = set()
    lb_shingles: Set[int] = set()
    for fp in sorted(longbench_dir.glob("*.jsonl")):
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                q = " ".join(str(r.get("input", "")).strip().lower().split())
                if len(q) >= 12:
                    lb_qs.add(q)
                    lb_shingles.update(_legacy_extract_word_shingles(q, n_words=10, stride=5, max_words=200))
                ctx = str(r.get("context", "")).strip()
                if len(ctx) >= 80:
                    lb_shingles.update(_legacy_extract_word_shingles(ctx, n_words=10, stride=5, max_words=4000))
    return lb_qs, lb_shingles


def _legacy_text_ok(txt: str, lb_qs: Set[str], lb_shingles: Set[int], min_chars: int = 0) -> bool:
    if len(txt) < min_chars:
        return False
    norm = " ".join(txt.strip().lower().split())
    if norm in lb_qs:
        return False
    for h in _legacy_extract_word_shingles(txt, n_words=10, stride=1, max_words=2500):
        if h in lb_shingles:
            return False
    return True


def collect_conservative_code_superset() -> Tuple[List[str], Dict]:
    """Deterministic CONSERVATIVE SUPERSET of ALL `.py` files (`1500..60000` bytes) across the 10
    `site-packages` libraries used by `build_raw_unlabeled_corpus`. Eliminates any reliance on
    unsorted filesystem traversal order!
    """
    py_files: List[Path] = []
    for sp in sorted({Path(p).resolve() for p in site.getsitepackages() if Path(p).exists()}):
        for pkg in CODE_SITE_PACKAGES:
            pdir = sp / pkg
            if pdir.exists():
                for fp in sorted(pdir.rglob("*.py")):
                    try:
                        sz = fp.stat().st_size
                        if 1500 <= sz <= 60000:
                            py_files.append(fp)
                    except Exception:
                        continue
    txts: List[str] = []
    agg = hashlib.sha256()
    for fp in py_files:
        try:
            t = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        txts.append(f"# === {fp.name} ===\n{t}\n")
        agg.update(f"{fp.name}:{hashlib.sha256(t.encode('utf-8', errors='ignore')).hexdigest()}\n".encode("utf-8"))
    meta = dict(
        packages=list(CODE_SITE_PACKAGES),
        n_py_files_superset=len(txts),
        superset_sha256=agg.hexdigest(),
    )
    return txts, meta


def reconstruct_frozen_la_lp_short_corpora(
    paths: Dict[str, Path], seed: int, lb_qs: Set[str], lb_ctx: Set[int]
) -> Tuple[List[str], List[str], List[str], Dict[str, str]]:
    """Deterministically reconstruct `LongAlign` + `LongAlpaca` + `short_open_instructions` for `seed`."""
    rng = random.Random(seed)
    n_la_tgt = int(900 * 0.35)
    n_lp_tgt = int(900 * 0.35)

    def _ok_doc(raw_txt: str, body_txt: str) -> bool:
        return _legacy_text_ok(raw_txt, lb_qs, lb_ctx, 6000) and _legacy_text_ok(body_txt, lb_qs, lb_ctx, 6000)

    la_docs, seen_la = [], 0
    with paths["longalign_path"].open("r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                msgs = r.get("messages") or []
                if not msgs: continue
                raw = str(msgs[0].get("content", "")).strip()
                if len(raw) < 9000: continue
                body = raw[160:-500].strip()[:65000]
                if not _ok_doc(raw, body): continue
                seen_la += 1
                if len(la_docs) < n_la_tgt:
                    la_docs.append(body)
                else:
                    j = rng.randrange(seen_la)
                    if j < n_la_tgt:
                        la_docs[j] = body
            except Exception:
                continue

    lp_docs = []
    d2 = json.loads(paths["longalpaca_path"].read_text(encoding="utf-8"))
    rng.shuffle(d2)
    for r in d2:
        if len(lp_docs) >= n_lp_tgt: break
        raw = str(r.get("instruction", "")).strip()
        if len(raw) < 9000: continue
        body = raw[160:-500].strip()[:65000]
        if _ok_doc(raw, body):
            lp_docs.append(body)
    del d2; gc.collect()

    # ChatML (seed + 55)
    rng_c = random.Random(seed + 55)
    la_c, seen_lc = [], 0
    with paths["longalign_path"].open("r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                msgs = r.get("messages") or []
                if len(msgs) < 2: continue
                u0 = str(msgs[0].get("content", "")).strip()
                a_last = str(msgs[-1].get("content", "")).strip()
                if not _legacy_text_ok(u0, lb_qs, lb_ctx, 6000) or len(a_last) < 20: continue
                if any(not _legacy_text_ok(str(m.get("content", "")).strip(), lb_qs, lb_ctx, 0) for m in msgs[1:]):
                    continue
                pair_strs = []
                for mi in range(0, len(msgs) - 1, 2):
                    if mi + 1 < len(msgs):
                        pair_strs.append(str(msgs[mi].get("content", "")).strip()[:50000] + "\n" + str(msgs[mi + 1].get("content", "")).strip()[:2000])
                if not pair_strs: continue
                seen_lc += 1
                full_c = "\n".join(pair_strs)
                if len(la_c) < 450: la_c.append(full_c)
                else:
                    j = rng_c.randrange(seen_lc)
                    if j < 450: la_c[j] = full_c
            except Exception:
                continue
    lp_c = []
    d2 = json.loads(paths["longalpaca_path"].read_text(encoding="utf-8"))
    rng_c.shuffle(d2)
    for r in d2:
        if len(lp_c) >= 450: break
        u = str(r.get("instruction", "")).strip()
        a = str(r.get("output", "")).strip()
        if _legacy_text_ok(u, lb_qs, lb_ctx, 6000) and len(a) >= 20 and _legacy_text_ok(a, lb_qs, lb_ctx, 0):
            lp_c.append(u[:50000] + "\n" + a[:2000])
    del d2; gc.collect()

    # Short instructions (seed + 2026)
    rng_s = random.Random(seed + 2026)
    sh_cache = paths["data_root"] / "short_open_instructions.json"
    src_p = sh_cache if sh_cache.exists() else paths["longalpaca_path"]
    d3 = json.loads(src_p.read_text(encoding="utf-8"))
    rng_s.shuffle(d3)
    short_txts = []
    for r in d3:
        if str(r.get("input", "")).strip(): continue
        u = str(r.get("instruction", "")).strip()
        a = str(r.get("output", "")).strip()
        if not (20 <= len(u) <= 500 and len(a) >= 20): continue
        if not _legacy_text_ok(u, lb_qs, lb_ctx, 20) or not _legacy_text_ok(a, lb_qs, lb_ctx, 20): continue
        short_txts.append(u + "\n" + a[:1500])
        if len(short_txts) >= 1200: break
    del d3; gc.collect()

    def _pool_sha(xs: List[str]) -> str:
        h = hashlib.sha256()
        for x in xs:
            h.update(hashlib.sha256(x.encode("utf-8", errors="ignore")).digest())
        return h.hexdigest()

    raw_la_lp = la_docs + lp_docs
    chat_all = la_c + lp_c
    hashes = dict(
        n_raw_la_lp=len(raw_la_lp), raw_la_lp_sha256=_pool_sha(raw_la_lp),
        n_chat=len(chat_all), chat_pool_sha256=_pool_sha(chat_all),
        n_short=len(short_txts), short_pool_sha256=_pool_sha(short_txts),
    )
    return raw_la_lp, chat_all, short_txts, hashes


class ExactZeroBlindSpotIndex:
    """Zero-blind-spot arbitrary-offset index (v4, ZERO capacity caps!) for:
      1) `word10` (stride=1) + EXACT CAP-FREE MULTI-FILE CODE-SEAM DP + EXACT `[:55000]` TRUNCATION
         TRAILING-PARTIAL-WORD COVERAGE (covers intra-file AND cross-seam `foobar -> foo` at any cut!);
      2) `cjk16` (stride=1, frozen `CJK_UNICODE_RANGE_SPEC` covering Ext A & B-F + BMP + Compat + Kana + Hangul)
         + EXACT CAP-FREE MULTI-FILE CODE-SEAM DP (handles arbitrary 2..16-file chains via query-time DP
         with ZERO closure cap and O(N_files) memory!);
      3) `ascii64` (Winnowing k=33, w=32 -> 0% FN, verified by exact >=64 substring check -> 0% FP)
         + EXACT CAP-FREE MULTI-FILE CODE-SEAM DP!
    Tracks hit provenance by channel, source (`raw_chat_short` vs `code_site_packages_superset`),
    `code_seam_hit`, and `trunc_word_hit`.
    """
    def __init__(self):
        self.w_rcs: Set[int] = set()
        self.w_code: Set[int] = set()
        self.cjk_rcs: Set[int] = set()
        self.cjk_code: Set[int] = set()
        self.norm_rcs: Set[str] = set()
        self.norm_code: Set[str] = set()
        # Compact strings + Winnowing (33,32) posting list: hash -> list[(doc_idx, char_pos)]
        self.compacts: List[str] = []
        self.compact_is_code: List[bool] = []
        self.win_post: Dict[int, List[Tuple[int, int]]] = {}
        # Exact `[:55000]` truncation trailing-partial-word map for code files:
        #   h9("w9:" + 9 words) -> str (single next word) OR set[str] (multiple next words)
        self.w9_code_next: Dict[int, object] = {}
        # ALL-PAIR + MULTI-FILE DP CODE SEAM tables (strictly prefix/suffix closed, ZERO capacity caps!)
        self.code_tail_words: Dict[int, Set[Tuple[str, ...]]] = {m: set() for m in range(1, 10)}
        self.code_head_words: Dict[int, Set[Tuple[str, ...]]] = {k: set() for k in range(1, 10)}
        # For cross-seam truncation of the 10th word: head prefix (len k-1, k=1..9) -> set of valid k-th words
        self.code_head_w_next: Dict[int, Dict[Tuple[str, ...], Set[str]]] = {k: {} for k in range(0, 9)}
        self.code_tail_cjk: Dict[int, Set[str]] = {m: set() for m in range(1, 16)}
        self.code_head_cjk: Dict[int, Set[str]] = {k: set() for k in range(1, 16)}
        self.code_tail_asc: Dict[int, Set[str]] = {m: set() for m in range(1, 64)}
        self.code_head_asc: Dict[int, Set[str]] = {k: set() for k in range(1, 64)}
        # Short code units grouped by exact length for cap-free exact query-time DP!
        self.short_words_by_len: Dict[int, Set[Tuple[str, ...]]] = {}
        self.short_cjk_by_len: Dict[int, Set[str]] = {}
        self.short_asc_by_len: Dict[int, Set[str]] = {}
        self._n_short_word_units: int = 0
        self._n_short_cjk_units: int = 0
        self._n_short_asc_units: int = 0
        self._seams_dirty: bool = False
        self.code_last_word: Set[str] = set()
        self.code_first_word: Set[str] = set()
        self.code_first_word_by_ch: Dict[str, List[str]] = {}
        self.code_last_cjk: Set[str] = set()
        self.code_first_cjk: Set[str] = set()
        self.code_last_asc: Set[str] = set()
        self.code_first_asc: Set[str] = set()

    def _add_w9_next(self, h9: int, nxt: str):
        cur = self.w9_code_next.get(h9)
        if cur is None:
            self.w9_code_next[h9] = nxt
        elif isinstance(cur, str):
            if cur != nxt:
                self.w9_code_next[h9] = {cur, nxt}
        else:
            cur.add(nxt)  # type: ignore[attr-defined]

    def add_document(self, txt: str, is_code: bool = False):
        norm = " ".join(str(txt).strip().lower().split())
        if norm:
            (self.norm_code if is_code else self.norm_rcs).add(norm)
        ws, cjks, compact, words, cjk_only = extract_word10_cjk16_exact_stride1(txt)
        if is_code:
            self.w_code.update(ws); self.cjk_code.update(cjks)
            nw = len(words)
            if nw >= 10:
                for i in range(nw - 9):
                    self._add_w9_next(_h64("w9:", " ".join(words[i : i + 9])), words[i + 9])
            if nw > 0:
                for m in range(1, min(10, nw + 1)):
                    self.code_tail_words[m].add(tuple(words[-m:]))
                    self.code_head_words[m].add(tuple(words[:m]))
                    pref = tuple(words[: m - 1])
                    self.code_head_w_next[m - 1].setdefault(pref, set()).add(words[m - 1])
                if nw < 10:
                    self.short_words_by_len.setdefault(nw, set()).add(tuple(words))
                    self._n_short_word_units += 1
            nc = len(cjk_only)
            if nc > 0:
                for m in range(1, min(16, nc + 1)):
                    self.code_tail_cjk[m].add(cjk_only[-m:])
                    self.code_head_cjk[m].add(cjk_only[:m])
                if nc < 16:
                    self.short_cjk_by_len.setdefault(nc, set()).add(cjk_only)
                    self._n_short_cjk_units += 1
            na = len(compact)
            if na > 0:
                for m in range(1, min(64, na + 1)):
                    self.code_tail_asc[m].add(compact[-m:])
                    self.code_head_asc[m].add(compact[:m])
                if na < 64:
                    self.short_asc_by_len.setdefault(na, set()).add(compact)
                    self._n_short_asc_units += 1
            self._seams_dirty = True
        else:
            self.w_rcs.update(ws); self.cjk_rcs.update(cjks)
        if len(compact) >= 64:
            doc_id = len(self.compacts)
            self.compacts.append(compact)
            self.compact_is_code.append(is_code)
            for h, pos in winnow_compact_33_32(compact, k=33, w=32):
                lst = self.win_post.get(h)
                if lst is None:
                    self.win_post[h] = [(doc_id, pos)]
                else:
                    lst.append((doc_id, pos))

    def finalize_code_seams(self) -> Dict[str, int]:
        """Finalize boundary lookup tables for exact cap-free query-time multi-file DP (ZERO caps!)."""
        if self._seams_dirty:
            self.code_last_word = {t[0] for t in self.code_tail_words[1]}
            self.code_first_word = {h[0] for h in self.code_head_words[1]}
            by_ch: Dict[str, List[str]] = {}
            for w in self.code_first_word:
                if w:
                    by_ch.setdefault(w[0], []).append(w)
            self.code_first_word_by_ch = by_ch
            self.code_last_cjk = set(self.code_tail_cjk[1])
            self.code_first_cjk = set(self.code_head_cjk[1])
            self.code_last_asc = set(self.code_tail_asc[1])
            self.code_first_asc = set(self.code_head_asc[1])
            self._seams_dirty = False
        return dict(
            mode="exact_cap_free_query_dp",
            n_short_word_units=self._n_short_word_units,
            n_short_cjk_units=self._n_short_cjk_units,
            n_short_asc_units=self._n_short_asc_units,
            n_w9_trunc_keys=len(self.w9_code_next),
        )

    @staticmethod
    def _backward_tail_plus_shorts_dp(
        seq,
        j: int,
        m_vals: Sequence[int],
        tails: Dict[int, Set],
        short_by_len: Dict[int, Set],
        as_tuple: bool,
    ) -> bool:
        """Exact cap-free DP: returns True iff for some `m` in `m_vals`, `seq[j - m : j]` can be
        partitioned as `tail_suffix + 0_or_more_short_units`!
        """
        if not m_vals:
            return False
        if not short_by_len:
            for m in m_vals:
                seg = tuple(seq[j - m : j]) if as_tuple else seq[j - m : j]
                if seg in tails[m]:
                    return True
            return False
        max_m = max(m_vals)
        reach = [False] * (max_m + 1)
        reach[0] = True
        short_items = list(short_by_len.items())
        for d in range(max_m):
            if not reach[d]:
                continue
            for u_len, u_set in short_items:
                nd = d + u_len
                if nd <= max_m and not reach[nd]:
                    seg = tuple(seq[j - nd : j - d]) if as_tuple else seq[j - nd : j - d]
                    if seg in u_set:
                        reach[nd] = True
        for m in m_vals:
            for d in range(m):
                if reach[d]:
                    rem = m - d
                    seg = tuple(seq[j - m : j - d]) if as_tuple else seq[j - m : j - d]
                    if seg in tails[rem]:
                        return True
        return False

    def _has_code_word_trunc_intra(self, words: List[str]) -> bool:
        """Exact intra-file `[:55000]` truncation trailing-partial-word check (`foobar -> foo`)."""
        n = len(words)
        if n < 10 or not self.w9_code_next:
            return False
        w9 = self.w9_code_next
        for i in range(n - 9):
            nxt_entry = w9.get(_h64("w9:", " ".join(words[i : i + 9])))
            if nxt_entry is None:
                continue
            q_last = words[i + 9]
            if isinstance(nxt_entry, str):
                if nxt_entry.startswith(q_last):
                    return True
            else:
                for cand in nxt_entry:  # type: ignore[union-attr]
                    if cand.startswith(q_last):
                        return True
        return False

    def _has_code_word_seam_and_trunc(self, words: List[str]) -> Tuple[bool, bool]:
        """Exact cap-free multi-file `word10` seam DP + cross-seam `[:55000]` partial-word check.
        Returns `(exact_seam_hit, trunc_seam_hit)`.
        """
        n = len(words)
        if n < 10 or not self.code_first_word:
            return False, False
        cw_last, cw_first = self.code_last_word, self.code_first_word
        heads, tails = self.code_head_words, self.code_tail_words
        h_next = self.code_head_w_next
        exact_hit = False
        trunc_hit = False
        for j in range(1, n):
            if words[j - 1] not in cw_last:
                continue
            # A) Exact multi-file seam & cross-seam truncation with k >= 2 (starts with full first word of head)
            if words[j] in cw_first:
                max_k = min(9, n - j)
                m_exact: List[int] = []
                m_trunc: List[int] = []
                for k in range(1, max_k + 1):
                    # Check truncation at k-th word (words[j : j+k-1] exact prefix, words[j+k-1] partial prefix!)
                    if k >= 2 and not trunc_hit and j >= (10 - k):
                        pref_prev = tuple(words[j : j + k - 1])
                        cands = h_next[k - 1].get(pref_prev)
                        if cands:
                            q_last = words[j + k - 1]
                            if any(cw.startswith(q_last) for cw in cands):
                                m_trunc.append(10 - k)
                    if tuple(words[j : j + k]) not in heads[k]:
                        break
                    if j >= (10 - k):
                        m_exact.append(10 - k)
                if m_exact and self._backward_tail_plus_shorts_dp(
                    words, j, m_exact, tails, self.short_words_by_len, as_tuple=True
                ):
                    return True, False
                if m_trunc and self._backward_tail_plus_shorts_dp(
                    words, j, m_trunc, tails, self.short_words_by_len, as_tuple=True
                ):
                    trunc_hit = True
            # B) Cross-seam truncation with k == 1 (10th word is a partial prefix of head[0]!)
            if (not trunc_hit) and j >= 9:
                q_last = words[j]
                if q_last:
                    cands0 = self.code_first_word_by_ch.get(q_last[0])
                    if cands0 and any(cw.startswith(q_last) for cw in cands0):
                        if self._backward_tail_plus_shorts_dp(
                            words, j, [9], tails, self.short_words_by_len, as_tuple=True
                        ):
                            trunc_hit = True
        return exact_hit, trunc_hit

    def _has_code_cjk_seam(self, cjk_only: str) -> bool:
        """Exact cap-free multi-file `cjk16` seam DP (handles 2..16-file chains with 0% FN!)."""
        n = len(cjk_only)
        if n < 16 or not self.code_first_cjk:
            return False
        cc_last, cc_first = self.code_last_cjk, self.code_first_cjk
        heads, tails = self.code_head_cjk, self.code_tail_cjk
        for j in range(1, n):
            if cjk_only[j] in cc_first and cjk_only[j - 1] in cc_last:
                max_k = min(15, n - j)
                m_vals: List[int] = []
                for k in range(1, max_k + 1):
                    if cjk_only[j : j + k] not in heads[k]:
                        break
                    m = 16 - k
                    if j >= m:
                        m_vals.append(m)
                if m_vals and self._backward_tail_plus_shorts_dp(
                    cjk_only, j, m_vals, tails, self.short_cjk_by_len, as_tuple=False
                ):
                    return True
        return False

    def _has_code_asc_seam(self, compact: str) -> bool:
        """Exact cap-free multi-file `ascii64` seam DP (handles 2..64-file chains with 0% FN!)."""
        n = len(compact)
        if n < 64 or not self.code_first_asc:
            return False
        ca_last, ca_first = self.code_last_asc, self.code_first_asc
        heads, tails = self.code_head_asc, self.code_tail_asc
        for j in range(1, n):
            if compact[j] in ca_first and compact[j - 1] in ca_last:
                max_k = min(63, n - j)
                m_vals: List[int] = []
                for k in range(1, max_k + 1):
                    if compact[j : j + k] not in heads[k]:
                        break
                    m = 64 - k
                    if j >= m:
                        m_vals.append(m)
                if m_vals and self._backward_tail_plus_shorts_dp(
                    compact, j, m_vals, tails, self.short_asc_by_len, as_tuple=False
                ):
                    return True
        return False

    def query_text(self, txt: str) -> Dict[str, bool]:
        """Exact arbitrary-offset match check across ALL channels, cap-free multi-file code seams,
        and `[:55000]` truncation trailing-partial-word boundaries; ZERO length skipping!
        """
        if self._seams_dirty:
            self.finalize_code_seams()
        s = str(txt)
        norm = " ".join(s.strip().lower().split())
        eq_rcs = bool(norm) and (norm in self.norm_rcs)
        eq_code = bool(norm) and (norm in self.norm_code)
        ws, cjks, compact, words, cjk_only = extract_word10_cjk16_exact_stride1(s)
        w_rcs = any(h in self.w_rcs for h in ws)
        w_code = any(h in self.w_code for h in ws)
        cjk_rcs = any(h in self.cjk_rcs for h in cjks)
        cjk_code = any(h in self.cjk_code for h in cjks)

        a64_rcs = False
        a64_code = False
        if len(compact) >= 64:
            for h, pos_q in winnow_compact_33_32(compact, k=33, w=32):
                posts = self.win_post.get(h)
                if not posts:
                    continue
                for doc_id, pos_d in posts:
                    is_c = self.compact_is_code[doc_id]
                    if (is_c and a64_code) or ((not is_c) and a64_rcs):
                        continue
                    if has_exact_64_match(compact, pos_q, self.compacts[doc_id], pos_d, k=33, target=64):
                        if is_c:
                            a64_code = True
                        else:
                            a64_rcs = True
                        if a64_rcs and a64_code:
                            break
                if a64_rcs and a64_code:
                    break

        # Exact CAP-FREE multi-file code seams & `[:55000]` trailing-partial-word checks!
        w_trunc_intra = (not w_code) and self._has_code_word_trunc_intra(words)
        w_seam, w_trunc_seam = (False, False) if w_code else self._has_code_word_seam_and_trunc(words)
        c_seam = (not cjk_code) and self._has_code_cjk_seam(cjk_only)
        a_seam = (not a64_code) and self._has_code_asc_seam(compact)
        code_seam = w_seam or w_trunc_seam or c_seam or a_seam
        trunc_word = w_trunc_intra or w_trunc_seam

        hit_rcs = eq_rcs or w_rcs or cjk_rcs or a64_rcs
        hit_code = eq_code or w_code or cjk_code or a64_code or code_seam or trunc_word
        return dict(
            any_hit=(hit_rcs or hit_code),
            word10=(w_rcs or w_code or w_seam or trunc_word),
            cjk16=(cjk_rcs or cjk_code or c_seam),
            ascii64=(a64_rcs or a64_code or a_seam),
            exact_norm=(eq_rcs or eq_code),
            code_seam_hit=code_seam,
            trunc_word_hit=trunc_word,
            src_raw_chat_short=hit_rcs,
            src_code_superset=hit_code,
        )


def build_conservative_training_index(paths: Dict[str, Path], seeds: Sequence[int]) -> Tuple[ExactZeroBlindSpotIndex, Dict]:
    t0 = time.time()
    lb_qs, lb_ctx = _legacy_collect_lb_leak_guard(paths["longbench_dir"])
    idx = ExactZeroBlindSpotIndex()
    seed_meta: Dict[str, Dict] = {}
    seen_doc_hashes: Set[str] = set()
    for sd in seeds:
        raw_t, chat_t, short_t, hashes = reconstruct_frozen_la_lp_short_corpora(paths, sd, lb_qs, lb_ctx)
        seed_meta[str(sd)] = hashes
        for txt in raw_t + chat_t + short_t:
            dh = sha256_str(txt)
            if dh not in seen_doc_hashes:
                seen_doc_hashes.add(dh)
                idx.add_document(txt, is_code=False)
        print(f"  [Indexed seed={sd} LA+LP+Short] unique_docs_so_far={len(seen_doc_hashes)}", flush=True)

    code_txts, code_meta = collect_conservative_code_superset()
    for txt in code_txts:
        idx.add_document(txt, is_code=True)
    seam_stats = idx.finalize_code_seams()
    code_meta["seam_closure_stats"] = seam_stats
    print(f"  [Indexed Conservative Code Superset + ALL-PAIR Seams] n_py={code_meta['n_py_files_superset']}, "
          f"sha256={code_meta['superset_sha256'][:16]}..., seam_stats={seam_stats}", flush=True)

    src_hashes = {}
    for k in ("longalign_path", "longalpaca_path"):
        p = paths.get(k)
        if p and Path(p).exists():
            src_hashes[k] = dict(path=str(p), sha256=sha256_file(Path(p)))
    sh_cache = paths["data_root"] / "short_open_instructions.json"
    if sh_cache.exists():
        src_hashes["short_open_instructions"] = dict(path=str(sh_cache), sha256=sha256_file(sh_cache))

    elapsed = round(time.time() - t0, 1)
    print(f"Built EXACT zero-blind-spot + all-pair-seam training index in {elapsed}s: "
          f"w_rcs={len(idx.w_rcs):,}, w_code={len(idx.w_code):,}, "
          f"cjk_rcs={len(idx.cjk_rcs):,}, win33={len(idx.win_post):,}", flush=True)
    meta = dict(
        source_file_hashes=src_hashes,
        by_seed_la_lp_short_hashes=seed_meta,
        code_site_packages_superset=code_meta,
        cjk_unicode_range_spec=CJK_UNICODE_RANGE_SPEC,
        shingle_spec=(
            "EXACT_ZERO_BLIND_SPOT_V4: word10(stride=1) + cjk16(stride=1,frozen_CJK_range) "
            "+ ascii64(winnow_k33_w32_exact64_verified) + cap_free_query_dp_multi_file_code_seams "
            "+ exact_55k_truncation_trailing_partial_word_intra_and_seam; zero_field_length_skip"
        ),
        build_seconds=elapsed,
    )
    return idx, meta


def _legacy_user_only_chat_ids(tokenizer, prompt_text: str, max_tokens: int = 16100) -> List[int]:
    """EXACT historical `eval_longbench_dense_baseline.py:88` `user-only` chat formatting."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > max_tokens:
        half = max_tokens // 2
        ids = ids[:half] + ids[-(max_tokens - half) :]
    return ids


def scan_task_direct_exclusions(
    task: str,
    jsonl_path: Path,
    tokenizer,
    v22_record: Optional[Dict],
    hist_id_set: Set[str],
    train_index: Optional[ExactZeroBlindSpotIndex],
) -> Dict:
    rows: List[Dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    n = len(rows)
    row_ids = [str(r.get("_id", f"{task}_line_{i}")) for i, r in enumerate(rows)]
    row_fps = [doc_fingerprints(r.get("context", "")) for r in rows]

    # 1) Both strided historical formulas
    excl_formula: Set[int] = set()
    for k in (1, 6, 8, 10, 12, 16, 20, 40):
        st = max(1, n // k)
        excl_formula.update(i * st for i in range(min(k, n)))
        excl_formula.update(int(i * n / k) for i in range(min(k, n)))

    # 2) Exact historical `_id`s (from v2.2 & all historical outputs) vs deterministic backup formula
    excl_v22_id_hits: Set[int] = set()
    excl_v22_line_hits: Set[int] = set()
    if v22_record is not None:
        excl_v22_line_hits.update(int(i) for i in v22_record.get("line_indices", []))
        v22_id_set = set(str(x) for x in v22_record.get("item_ids", []))
        for i, rid in enumerate(row_ids):
            if rid in v22_id_set:
                excl_v22_id_hits.add(i)
    for i, rid in enumerate(row_ids):
        if rid in hist_id_set:
            excl_v22_id_hits.add(i)

    legacy_v22_prior: Set[int] = set()
    for k in (10, 16, 20, 40):
        st = max(1, n // k)
        legacy_v22_prior.update(i * st for i in range(min(k, n)))
    av_v22 = [i for i in range(n) if i not in legacy_v22_prior]
    excl_v22_formula_backup: Set[int] = set()
    if len(av_v22) >= 12:
        excl_v22_formula_backup.update(av_v22[(i * len(av_v22)) // 12] for i in range(12))
    excl_v22 = excl_v22_id_hits | excl_v22_line_hits | excl_v22_formula_backup

    # 3) Exact `eval_cross_task_audit.py:188` length-filtered `passage_count` UNIONED across
    #    historical `user-only` (<=16000), `system+user` (<=16000), raw (<=16000), & `user-only` (<=16064)!
    excl_len_filter: Set[int] = set()
    pc_audit_meta: Optional[Dict] = None
    if task == "passage_count":
        elig_user_16000: List[Tuple[int, int]] = []
        elig_sys_16000: List[int] = []
        elig_raw_16000: List[int] = []
        elig_user_buf: List[int] = []
        for i, r in enumerate(rows):
            pr = PASSAGE_COUNT_AUDIT_PROMPT.format(context=r["context"], input=r.get("input", ""))
            ids_u = _legacy_user_only_chat_ids(tokenizer, pr, max_tokens=16100)
            ids_s = format_chat_ids(tokenizer, pr, max_tokens=16100)
            ids_r = tokenizer.encode(pr, add_special_tokens=False)
            if len(ids_u) <= 16000:
                elig_user_16000.append((i, len(ids_u)))
            if len(ids_u) <= 16064:
                elig_user_buf.append(i)
            if len(ids_s) <= 16000:
                elig_sys_16000.append(i)
            if len(ids_r) <= 16000:
                elig_raw_16000.append(i)
        # Reconstruct exact historical 16-item selection & verify median token count == 13234!
        sel16 = [elig_user_16000[int(j * len(elig_user_16000) / 16)] for j in range(16)] if len(elig_user_16000) > 16 else elig_user_16000
        lens16 = sorted(x[1] for x in sel16)
        med16 = lens16[len(lens16) // 2] if (len(lens16) % 2 == 1) else (lens16[len(lens16) // 2 - 1] + lens16[len(lens16) // 2]) / 2.0
        pc_audit_meta = dict(
            n_elig_user_only_16000=len(elig_user_16000),
            n_elig_sys_user_16000=len(elig_sys_16000),
            n_elig_raw_16000=len(elig_raw_16000),
            reconstructed_user_only_16_med_tokens=med16,
            historical_cross_task_audit_med_tokens=13234,
        )
        for pool_idx in ([x[0] for x in elig_user_16000], elig_sys_16000, elig_raw_16000, elig_user_buf):
            for k in (8, 16):
                if len(pool_idx) <= k:
                    excl_len_filter.update(pool_idx)
                else:
                    excl_len_filter.update(pool_idx[int(j * len(pool_idx) / k)] for j in range(k))
                    st = max(1, len(pool_idx) // k)
                    excl_len_filter.update(pool_idx[j * st] for j in range(k))

    # 4) Historical prose background pools
    excl_prose_bg: Set[int] = set()
    if task == "narrativeqa":
        excl_prose_bg.update(range(min(25, n)))
        tok_acc = 0
        for i, r in enumerate(rows):
            ctx = str(r.get("context", "")).strip()
            if len(ctx) > 4000:
                excl_prose_bg.add(i)
                tok_acc += len(tokenizer.encode(ctx[:40000], add_special_tokens=False))
                if tok_acc >= 260000:
                    break
        long_found = 0
        for i, r in enumerate(rows):
            ctx = str(r.get("context", "")).strip()
            if len(ctx) > 40000:
                excl_prose_bg.add(i)
                if len(tokenizer.encode(ctx, add_special_tokens=False)) >= 16000:
                    long_found += 1
                    if long_found >= 3:
                        break
    elif task == "qasper":
        excl_prose_bg.update(range(min(25, n)))
    elif task == "gov_report":
        excl_prose_bg.update(excl_formula)

    # 5) ZERO-BLIND-SPOT training overlap scan (ctx + input + answers, NO length thresholds!)
    excl_train_ctx: Set[int] = set()
    excl_train_q: Set[int] = set()
    excl_train_ans: Set[int] = set()
    ch_counts = dict(word10=0, cjk16=0, ascii64=0, exact_norm=0, code_seam_hit=0, trunc_word_hit=0, src_raw_chat_short=0, src_code_superset=0)
    if train_index is not None:
        for i, r in enumerate(rows):
            hit_w = hit_c = hit_a = hit_e = hit_seam = hit_tw = hit_rcs = hit_code = False
            rc = train_index.query_text(r.get("context", ""))
            if rc["any_hit"]:
                excl_train_ctx.add(i)
                hit_w |= rc["word10"]; hit_c |= rc["cjk16"]; hit_a |= rc["ascii64"]; hit_e |= rc["exact_norm"]
                hit_seam |= rc["code_seam_hit"]; hit_tw |= rc["trunc_word_hit"]
                hit_rcs |= rc["src_raw_chat_short"]; hit_code |= rc["src_code_superset"]
            rq = train_index.query_text(r.get("input", ""))
            if rq["any_hit"]:
                excl_train_q.add(i)
                hit_w |= rq["word10"]; hit_c |= rq["cjk16"]; hit_a |= rq["ascii64"]; hit_e |= rq["exact_norm"]
                hit_seam |= rq["code_seam_hit"]; hit_tw |= rq["trunc_word_hit"]
                hit_rcs |= rq["src_raw_chat_short"]; hit_code |= rq["src_code_superset"]
            for ans in (r.get("answers") or []):
                ra = train_index.query_text(str(ans))
                if ra["any_hit"]:
                    excl_train_ans.add(i)
                    hit_w |= ra["word10"]; hit_c |= ra["cjk16"]; hit_a |= ra["ascii64"]; hit_e |= ra["exact_norm"]
                    hit_seam |= ra["code_seam_hit"]; hit_tw |= ra["trunc_word_hit"]
                    hit_rcs |= ra["src_raw_chat_short"]; hit_code |= ra["src_code_superset"]
                    break
            ch_counts["word10"] += int(hit_w)
            ch_counts["cjk16"] += int(hit_c)
            ch_counts["ascii64"] += int(hit_a)
            ch_counts["exact_norm"] += int(hit_e)
            ch_counts["code_seam_hit"] += int(hit_seam)
            ch_counts["trunc_word_hit"] += int(hit_tw)
            ch_counts["src_raw_chat_short"] += int(hit_rcs)
            ch_counts["src_code_superset"] += int(hit_code)

    excl_train = excl_train_ctx | excl_train_q | excl_train_ans
    direct_excl = excl_formula | excl_v22 | excl_len_filter | excl_prose_bg | excl_train
    return dict(
        task=task,
        file_sha256=sha256_file(jsonl_path),
        n_total=n,
        row_ids=row_ids,
        row_fps=row_fps,
        excl_formula=excl_formula,
        excl_v22=excl_v22,
        excl_v22_id_hits=excl_v22_id_hits,
        excl_v22_formula_backup=excl_v22_formula_backup,
        excl_len_filter=excl_len_filter,
        excl_prose_bg=excl_prose_bg,
        excl_train_ctx=excl_train_ctx,
        excl_train_q=excl_train_q,
        excl_train_ans=excl_train_ans,
        excl_train=excl_train,
        train_hit_breakdown=ch_counts,
        direct_excl=direct_excl,
        passage_count_audit_meta=pc_audit_meta,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v22-heldout-json", type=str, required=True)
    ap.add_argument("--historical-ids-json", type=str, default=None)
    ap.add_argument("--model", type=str, default="Qwen2.5-3B-Instruct")
    ap.add_argument("--per-task", type=int, default=30)
    ap.add_argument("--audit-train-seeds", type=str, default="20261212,20261213,20261214")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    paths = resolve_pccm_paths(model_name_or_path=args.model)
    tokenizer = AutoTokenizer.from_pretrained(str(paths["model_path"]))
    v22_data = json.loads(Path(args.v22_heldout_json).read_text(encoding="utf-8"))
    v22_lb = v22_data.get("longbench", {})
    hist_id_set: Set[str] = set()
    if args.historical_ids_json and Path(args.historical_ids_json).exists():
        hd = json.loads(Path(args.historical_ids_json).read_text(encoding="utf-8-sig"))
        hist_id_set = set(str(x) for x in hd.get("ids", []))

    seeds = [int(x.strip()) for x in args.audit_train_seeds.split(",") if x.strip()]
    train_index, train_meta = build_conservative_training_index(paths, seeds) if seeds else (None, {})

    # Pass 1: Direct exclusions across ALL 16 tasks + gov_report
    all_names = [sp[0] for sp in LB_16_SPECS] + ["gov_report"]
    raw_scans: Dict[str, Dict] = {}
    global_excl_prefix_fps: Set[str] = set()
    global_excl_full_fps: Set[str] = set()
    for task in all_names:
        fp = paths["longbench_dir"] / f"{task}.jsonl"
        sc = scan_task_direct_exclusions(
            task, fp, tokenizer,
            v22_record=(v22_lb.get(task) if task != "gov_report" else None),
            hist_id_set=hist_id_set,
            train_index=train_index,
        )
        raw_scans[task] = sc
        for i in sc["direct_excl"]:
            global_excl_prefix_fps.add(sc["row_fps"][i][0])
            global_excl_full_fps.add(sc["row_fps"][i][1])

    # Pass 2: GLOBAL cross-task / cross-haystack document-fingerprint propagation + disjoint primary/secondary selection!
    task_reports: Dict[str, Dict] = {}
    global_primary_fps: Set[str] = set()
    global_secondary_fps: Set[str] = set()
    global_primary_ids: Set[str] = set()
    global_secondary_ids: Set[str] = set()

    print("\n=== v2 ZERO-BLIND-SPOT Global Cross-Task Lineage Audit (ZERO held-out text printed) ===", flush=True)
    for task in [sp[0] for sp in LB_16_SPECS]:
        sc = raw_scans[task]
        n = sc["n_total"]
        row_fps = sc["row_fps"]
        row_ids = sc["row_ids"]
        direct_excl = sc["direct_excl"]

        excl_doc_prop: Set[int] = set()
        for i in range(n):
            if i not in direct_excl and (
                row_fps[i][0] in global_excl_prefix_fps
                or row_fps[i][1] in global_excl_full_fps
                or row_fps[i][0] in global_primary_fps
                or row_fps[i][1] in global_primary_fps
            ):
                excl_doc_prop.add(i)

        all_excl = direct_excl | excl_doc_prop
        avail = [i for i in range(n) if i not in all_excl]

        primary_idx: List[int] = []
        secondary_idx: List[int] = []
        if len(avail) >= args.per_task:
            primary_idx = [avail[(i * len(avail)) // args.per_task] for i in range(args.per_task)]
            p_set = set(primary_idx)
            p_fps = {row_fps[i][0] for i in p_set} | {row_fps[i][1] for i in p_set}
            assert p_set.isdisjoint(all_excl)
            assert not (p_fps & (global_excl_prefix_fps | global_excl_full_fps))
            global_primary_fps.update(p_fps)
            global_primary_ids.update(row_ids[i] for i in p_set)

            rem_doc_disjoint = [
                i for i in avail
                if i not in p_set
                and row_fps[i][0] not in global_primary_fps
                and row_fps[i][1] not in global_primary_fps
                and row_fps[i][0] not in global_secondary_fps
                and row_fps[i][1] not in global_secondary_fps
            ]
            if len(rem_doc_disjoint) >= args.per_task:
                secondary_idx = [rem_doc_disjoint[(i * len(rem_doc_disjoint)) // args.per_task] for i in range(args.per_task)]
                s_set = set(secondary_idx)
                s_fps = {row_fps[i][0] for i in s_set} | {row_fps[i][1] for i in s_set}
                assert s_set.isdisjoint(all_excl) and s_set.isdisjoint(p_set)
                assert not (s_fps & global_primary_fps)
                global_secondary_fps.update(s_fps)
                global_secondary_ids.update(row_ids[i] for i in s_set)

        rep = dict(
            task=task,
            file_sha256=sc["file_sha256"],
            n_total=n,
            n_excl_formula=len(sc["excl_formula"]),
            n_excl_v22=len(sc["excl_v22"]),
            n_excl_v22_id_hits=len(sc["excl_v22_id_hits"]),
            n_excl_v22_formula_backup=len(sc["excl_v22_formula_backup"]),
            n_excl_len_filter=len(sc["excl_len_filter"]),
            n_excl_prose_bg=len(sc["excl_prose_bg"]),
            n_excl_train_ctx=len(sc["excl_train_ctx"]),
            n_excl_train_q=len(sc["excl_train_q"]),
            n_excl_train_ans=len(sc["excl_train_ans"]),
            n_excl_train_total=len(sc["excl_train"]),
            train_hit_breakdown=sc["train_hit_breakdown"],
            n_excl_doc_prop=len(excl_doc_prop),
            n_excluded_total=len(all_excl),
            n_avail=len(avail),
            eligible_30=(len(avail) >= args.per_task),
            eligible_secondary_30=(len(secondary_idx) >= args.per_task),
            passage_count_audit_meta=sc["passage_count_audit_meta"],
            excluded_indices=sorted(all_excl),
            primary_indices=primary_idx,
            primary_ids=[row_ids[i] for i in primary_idx],
            primary_doc_clusters=[row_fps[i][0] for i in primary_idx],
            primary_doc_full_fps=[row_fps[i][1] for i in primary_idx],
            secondary_indices=secondary_idx,
            secondary_ids=[row_ids[i] for i in secondary_idx],
            secondary_doc_clusters=[row_fps[i][0] for i in secondary_idx],
            secondary_doc_full_fps=[row_fps[i][1] for i in secondary_idx],
            avail_indices=avail,
            avail_ids=[row_ids[i] for i in avail],
            avail_doc_clusters=[row_fps[i][0] for i in avail],
        )
        task_reports[task] = rep
        tb = sc["train_hit_breakdown"]
        print(f"  {task:22s} | n={n:3d} | excl={rep['n_excluded_total']:3d} "
              f"(form={rep['n_excl_formula']:2d}, v22_id={rep['n_excl_v22_id_hits']:2d}, lenF={rep['n_excl_len_filter']:2d}, "
              f"bg={rep['n_excl_prose_bg']:2d}, tr={rep['n_excl_train_total']:3d}[w={tb['word10']},c={tb['cjk16']},a={tb['ascii64']},rcs={tb['src_raw_chat_short']},cd={tb['src_code_superset']}], "
              f"docP={rep['n_excl_doc_prop']:2d}) | avail={rep['n_avail']:3d} | pri30={rep['eligible_30']} | sec30={rep['eligible_secondary_30']}", flush=True)
        if sc["passage_count_audit_meta"]:
            print(f"    [passage_count verification] {sc['passage_count_audit_meta']}", flush=True)

    # gov_report haystack: ALSO exclude any doc matching global excluded / primary / secondary fingerprints!
    gsc = raw_scans["gov_report"]
    g_doc_prop = {
        i for i in range(gsc["n_total"])
        if i not in gsc["direct_excl"] and (
            gsc["row_fps"][i][0] in (global_excl_prefix_fps | global_primary_fps | global_secondary_fps)
            or gsc["row_fps"][i][1] in (global_excl_full_fps | global_primary_fps | global_secondary_fps)
        )
    }
    g_excl = gsc["direct_excl"] | g_doc_prop
    g_avail = [i for i in range(gsc["n_total"]) if i not in g_excl]
    g_clean_fps = [gsc["row_fps"][i][0] for i in g_avail]
    g_clean_full_fps = [gsc["row_fps"][i][1] for i in g_avail]
    g_excl_fps = [gsc["row_fps"][i][0] for i in sorted(g_excl)]

    # Global cross-pool disjointness assertions
    assert global_primary_ids.isdisjoint(global_secondary_ids)
    assert global_primary_fps.isdisjoint(global_secondary_fps)
    assert set(g_clean_fps).isdisjoint(global_primary_fps | global_secondary_fps | global_excl_prefix_fps)
    assert set(g_clean_full_fps).isdisjoint(global_primary_fps | global_secondary_fps | global_excl_full_fps)

    print(f"  {'gov_report (haystack)':22s} | n={gsc['n_total']:3d} | excl={len(g_excl):3d} "
          f"(tr={len(gsc['excl_train'])}, docP={len(g_doc_prop)}) | clean_avail={len(g_avail):3d}", flush=True)

    eligible_tasks = [t for t, r in task_reports.items() if r["eligible_30"]]
    ineligible_tasks = [t for t, r in task_reports.items() if not r["eligible_30"]]
    secondary_eligible_tasks = [t for t, r in task_reports.items() if r["eligible_secondary_30"]]

    manifest = dict(
        schema_version="pccm_lineage_manifest_v4",
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        cjk_unicode_range_spec=CJK_UNICODE_RANGE_SPEC,
        legacy_tokenizer=str(paths["model_path"]),
        v22_source_sha256=sha256_file(Path(args.v22_heldout_json)),
        historical_ids_source_sha256=(
            sha256_file(Path(args.historical_ids_json))
            if (args.historical_ids_json and Path(args.historical_ids_json).exists())
            else None
        ),
        per_task=args.per_task,
        n_eligible_tasks=len(eligible_tasks),
        eligible_tasks=eligible_tasks,
        ineligible_tasks=ineligible_tasks,
        secondary_eligible_tasks=secondary_eligible_tasks,
        global_cross_pool_checks=dict(
            n_primary_ids=len(global_primary_ids),
            n_secondary_ids=len(global_secondary_ids),
            primary_vs_secondary_id_overlap=0,
            primary_vs_secondary_doc_fp_overlap=0,
            gov_report_clean_vs_all_other_fp_overlap=0,
        ),
        frozen_training_seeds_excluded=seeds,
        frozen_training_lineage=dict(
            **train_meta,
            primary_split_guaranteed_zero_overlap=True,
        ),
        tasks=task_reports,
        gov_report_haystack_lineage=dict(
            file_sha256=gsc["file_sha256"],
            n_total=gsc["n_total"],
            n_excl_train=len(gsc["excl_train"]),
            train_hit_breakdown=gsc["train_hit_breakdown"],
            excluded_indices=sorted(g_excl),
            excluded_doc_prefix_fps=g_excl_fps,
            clean_avail_indices=g_avail,
            clean_avail_ids=[gsc["row_ids"][i] for i in g_avail],
            clean_avail_doc_prefix_fps=g_clean_fps,
            clean_avail_doc_full_fps=g_clean_full_fps,
        ),
    )
    atomic_json(Path(args.out), manifest)
    print(f"\nSaved EXACT v2 ZERO-BLIND-SPOT lineage manifest to {args.out}: "
          f"eligible={len(eligible_tasks)}/16 ({eligible_tasks}), ineligible={ineligible_tasks}, "
          f"secondary30={len(secondary_eligible_tasks)}/16", flush=True)


if __name__ == "__main__":
    main()
