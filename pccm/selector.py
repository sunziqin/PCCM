# -*- coding: utf-8 -*-
"""
Task-agnostic span selectors, hierarchical parent-child auto-merging (`M6_HierMerge_Z`),
coalesced 64-token selector (`base`), dynamic budget mapping, and set-difference delta filtering.
Zero dataset-specific regexes or task-coupled heuristics.
"""
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from .config import PCCMConfig


def decode_token_pieces_fast(tokenizer, token_ids: Sequence[int]) -> List[str]:
    """Decode each token ID individually into its surface text piece for universal typography boundary scanning."""
    if not token_ids:
        return []
    return [tokenizer.decode([int(t)], skip_special_tokens=False) for t in token_ids]


def scan_universal_boundaries(
    tok_pieces: Sequence[str], P: int, H_full: int
) -> Tuple[List[int], Set[int], Set[int]]:
    """Scan universal typographic boundaries inside Archive `[P, H_full)`:
      - `blank_cuts`: blank-line boundaries (`\\n\\n`)
      - `nl_cuts`   : single-newline boundaries (`\\n`)
      - `sent_cuts` : sentence-ending punctuation (`.`, `?`, `!`, `。`)
    """
    blank_cuts: List[int] = []
    nl_cuts: Set[int] = set()
    sent_cuts: Set[int] = set()
    for t in range(P, H_full - 1):
        s = tok_pieces[t]
        if "\n\n" in s or (s.endswith("\n") and tok_pieces[t + 1].startswith("\n")):
            blank_cuts.append(t + 1)
        if "\n" in s:
            nl_cuts.add(t + 1)
        st_s = s.rstrip()
        if st_s.endswith(".") or st_s.endswith("?") or st_s.endswith("!") or st_s.endswith("\u3002"):
            sent_cuts.add(t + 1)
    return blank_cuts, nl_cuts, sent_cuts


def _split_span_by_cuts(
    st: int,
    ed: int,
    min_len: int,
    max_len: int,
    target_len: int,
    primary_cuts: Set[int],
    secondary_cuts: Set[int],
) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    cur = st
    while ed - cur > max_len:
        lo = cur + min_len
        hi = min(ed - min_len, cur + max_len)
        cut = None
        if hi >= lo:
            rem = ed - cur
            tgt = cur + rem // 2 if rem <= int(1.8 * max_len) else cur + target_len
            tgt = max(lo, min(hi, tgt))
            p_cands = [c for c in primary_cuts if lo <= c <= hi]
            if p_cands:
                cut = min(p_cands, key=lambda c: abs(c - tgt))
            else:
                s_cands = [c for c in secondary_cuts if lo <= c <= hi]
                if s_cands:
                    cut = min(s_cands, key=lambda c: abs(c - tgt))
        if cut is None:
            cut = cur + max_len
        out.append((cur, cut))
        cur = cut
    if ed > cur:
        out.append((cur, ed))
    return out


def _merge_small_chunks(
    spans: List[Tuple[int, int]], min_len: int = 48, max_len: int = 96
) -> List[Tuple[int, int]]:
    if len(spans) <= 1:
        return list(spans)
    out = list(spans)
    i = 0
    while i < len(out) and len(out) > 1:
        st, ed = out[i]
        if ed - st < min_len:
            left_len = (out[i - 1][1] - out[i - 1][0]) if i > 0 else 10**9
            right_len = (out[i + 1][1] - out[i + 1][0]) if i + 1 < len(out) else 10**9
            if left_len <= right_len and i > 0 and (ed - out[i - 1][0]) <= int(max_len * 1.5):
                out[i - 1] = (out[i - 1][0], ed)
                out.pop(i)
                continue
            elif i + 1 < len(out) and (out[i + 1][1] - st) <= int(max_len * 1.5):
                out[i + 1] = (st, out[i + 1][1])
                out.pop(i)
                continue
        i += 1
    return out


def build_hierarchical_chunks(
    tok_pieces: Sequence[str],
    P: int,
    H_full: int,
    child_min: int = 48,
    child_max: int = 96,
    parent_max: int = 640,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int]]]:
    """Universal Hierarchical Parent-Child Structure (`M6_HierMerge_Z`):
      - Parents : genuine blank-line (`\\n\\n`) blocks with length <= `parent_max` (640).
      - Children: crisp `[child_min, child_max]` micro-chunks inside each span, preferring
        `\\n` -> sentence ends -> hard split.
    Returns `(parents, children)` where `children[i] = (start, end, parent_id)`.
    """
    if H_full <= P:
        return [], []
    blank_cuts, nl_cuts, sent_cuts = scan_universal_boundaries(tok_pieces, P, H_full)
    pts = [P] + blank_cuts + [H_full]
    raw_spans = [(a, b) for a, b in zip(pts[:-1], pts[1:]) if b > a]

    compact_spans: List[Tuple[int, int]] = []
    for st, ed in raw_spans:
        if compact_spans and (compact_spans[-1][1] - compact_spans[-1][0] < child_min) and (ed - compact_spans[-1][0] <= 192):
            compact_spans[-1] = (compact_spans[-1][0], ed)
        elif compact_spans and (ed - st < child_min) and (ed - compact_spans[-1][0] <= 192):
            compact_spans[-1] = (compact_spans[-1][0], ed)
        else:
            compact_spans.append((st, ed))
    if len(compact_spans) > 1 and (compact_spans[0][1] - compact_spans[0][0] < child_min) and (compact_spans[1][1] - compact_spans[0][0] <= parent_max):
        compact_spans[1] = (compact_spans[0][0], compact_spans[1][1])
        compact_spans.pop(0)

    parents: List[Tuple[int, int]] = []
    children: List[Tuple[int, int, int]] = []
    for st, ed in compact_spans:
        L = ed - st
        if L <= parent_max:
            pid = len(parents)
            parents.append((st, ed))
        else:
            pid = -1
        if L <= child_max:
            children.append((st, ed, pid))
        else:
            sub = _split_span_by_cuts(st, ed, child_min, child_max, int(0.8 * child_max), nl_cuts, sent_cuts)
            sub = _merge_small_chunks(sub, min_len=child_min, max_len=child_max)
            for a, b in sub:
                children.append((a, b, pid))

    assert children[0][0] == P and children[-1][1] == H_full
    assert all(c1[1] == c2[0] for c1, c2 in zip(children[:-1], children[1:]))
    for a, b, pid in children:
        if pid >= 0:
            ps, pe = parents[pid]
            assert ps <= a < b <= pe
    return parents, children


def _prep_raw_scores_and_bg(cp_arc: np.ndarray, P: int, H_full: int, ratio: int = 4):
    cp = np.asarray(cp_arc, dtype=np.float64)
    s_tot = float(cp.sum())
    if s_tot <= 1e-8 or H_full <= P:
        return None, 0.0
    cp = cp / s_tot
    raw_sc = np.repeat(cp, ratio)[:(H_full - P)] / float(ratio)
    p_bg = float(np.median(raw_sc))
    return raw_sc, p_bg


def select_hier_merge_z(
    cp_arc: np.ndarray,
    P: int,
    H_full: int,
    parents: Sequence[Tuple[int, int]],
    children: Sequence[Tuple[int, int, int]],
    budget: int,
    ratio: int = 4,
    compact_parent_max: int = 192,
) -> List[int]:
    """`M6_HierMerge_Z`: Scale-neutral robust excess Z-score with Parent-Child Auto-Merging."""
    if not children or budget <= 0 or len(cp_arc) == 0:
        return []
    raw_sc, p_bg = _prep_raw_scores_and_bg(cp_arc, P, H_full, ratio=ratio)
    if raw_sc is None:
        return []

    parent_z = []
    for ps, pe in parents:
        Lp = pe - ps
        mp = float(raw_sc[ps - P:pe - P].sum())
        parent_z.append((mp - Lp * p_bg) / math.sqrt(float(max(1, Lp))))

    scored_c = []
    for ci, (a, b, pid) in enumerate(children):
        Lc = b - a
        mc = float(raw_sc[a - P:b - P].sum())
        zc = (mc - Lc * p_bg) / math.sqrt(float(max(1, Lc)))
        scored_c.append((zc, ci, a, b, Lc, pid))
    scored_c.sort(key=lambda x: -x[0])

    selected_mask = np.zeros(H_full - P, dtype=np.bool_)
    acc = 0
    parent_hits: Dict[int, int] = {}
    best_child_z: Dict[int, float] = {}
    promoted_parents: Set[int] = set()

    for zc, ci, a, b, Lc, pid in scored_c:
        if acc >= budget:
            break
        if pid >= 0 and pid in promoted_parents:
            continue
        c_slice = selected_mask[a - P:b - P]
        c_new = int(Lc - c_slice.sum())
        if c_new == 0:
            continue

        want_promote = False
        if pid >= 0 and zc > 0.0:
            ps, pe = parents[pid]
            Lp = pe - ps
            prev_hits = parent_hits.get(pid, 0)
            p_slice = selected_mask[ps - P:pe - P]
            p_new = int(Lp - p_slice.sum())
            if p_new > 0 and (acc + p_new <= budget):
                corroborated = (prev_hits >= 1) and (zc >= 0.25 * best_child_z.get(pid, 0.0))
                whole_dom = (parent_z[pid] > zc)
                compact_ok = (Lp <= compact_parent_max and parent_z[pid] > 0.0)
                if corroborated or whole_dom or compact_ok:
                    want_promote = True

        if want_promote:
            ps, pe = parents[pid]
            p_slice = selected_mask[ps - P:pe - P]
            p_new = int((pe - ps) - p_slice.sum())
            selected_mask[ps - P:pe - P] = True
            acc += p_new
            promoted_parents.add(pid)
            parent_hits[pid] = parent_hits.get(pid, 0) + 1
            best_child_z.setdefault(pid, zc)
        elif acc + c_new <= budget:
            selected_mask[a - P:b - P] = True
            acc += c_new
            if pid >= 0 and zc > 0.0:
                parent_hits[pid] = parent_hits.get(pid, 0) + 1
                best_child_z.setdefault(pid, zc)
        elif acc == 0:
            peak_off = int(np.argmax(raw_sc[a - P:b - P]))
            x0 = max(a, a + peak_off - budget // 2)
            x1 = min(b, x0 + budget)
            x0 = max(a, x1 - budget)
            selected_mask[x0 - P:x1 - P] = True
            acc += (x1 - x0)
            break

    sel = (np.flatnonzero(selected_mask) + P).tolist()
    assert len(sel) <= budget and all(P <= t < H_full for t in sel)
    return sel


def build_backwards_pages(P: int, H_full: int, page_size: int = 64) -> List[Tuple[int, int]]:
    """Audited v1/v2.1 backwards paging grid anchored at `H_full` (dropping sub-16-tok head slivers)."""
    pages: List[Tuple[int, int]] = []
    cur_end = int(H_full)
    while cur_end > P:
        cur_start = max(P, cur_end - page_size)
        if cur_end - cur_start >= 16:
            pages.append((cur_start, cur_end))
        cur_end = cur_start
    pages.reverse()
    return pages


def pick_coalesced_pages(
    cp_arc: np.ndarray,
    P: int,
    H_full: int,
    page_size: int = 64,
    max_budget: int = 1280,
    snr_mult: float = 2.0,
    coalesce_pages: int = 2,
    ratio: int = 4,
) -> Tuple[List[int], float, bool]:
    """Audited backwards-paged SNR coalesced selector (`base`), used in training and selector ablation.
    Returns `(sel_tokens, above_frac, need_dense_fb)` — returns empty `[]` on flat distributions (no forced fallback).
    """
    if H_full <= P + page_size or max_budget <= 0 or len(cp_arc) == 0:
        return [], 0.0, False
    cp = np.asarray(cp_arc, dtype=np.float64)
    s_tot = float(cp.sum())
    if s_tot <= 1e-8:
        return [], 0.0, False
    cp = cp / s_tot
    raw_sc = np.repeat(cp, ratio)[:(H_full - P)] / float(ratio)

    grid = build_backwards_pages(P, H_full, page_size=page_size)
    pages = [(st, ed, float(raw_sc[st - P:ed - P].sum())) for st, ed in grid]
    n_pg = len(pages)
    if n_pg == 0:
        return [], 0.0, False

    thresh = float(snr_mult) / float(n_pg)
    above_ids = [i for i, (_, _, sc) in enumerate(pages) if sc >= thresh]
    above_frac = len(above_ids) / float(n_pg)
    need_dense_fb = above_frac > 0.65

    above_ids.sort(key=lambda i: (-pages[i][2], i))
    picked: Set[int] = set()
    acc = 0
    for i in above_ids:
        plen = pages[i][1] - pages[i][0]
        if acc + plen > max_budget and acc > 0:
            break
        if acc + plen <= max_budget:
            picked.add(i)
            acc += plen

    if not picked:
        return [], round(above_frac, 4), need_dense_fb

    sorted_p = sorted(picked)
    final_p = set(sorted_p)
    # Morphological closing between selected pages
    for a, b in zip(sorted_p[:-1], sorted_p[1:]):
        if 1 < (b - a) <= (coalesce_pages + 1):
            for mid in range(a + 1, b):
                plen = pages[mid][1] - pages[mid][0]
                if acc + plen <= max_budget:
                    final_p.add(mid)
                    acc += plen
    # Tail-seal immediately before Working
    if sorted_p[-1] >= n_pg - 1 - coalesce_pages and sorted_p[-1] < n_pg - 1:
        for mid in range(sorted_p[-1] + 1, n_pg):
            plen = pages[mid][1] - pages[mid][0]
            if acc + plen <= max_budget:
                final_p.add(mid)
                acc += plen

    sel = [t for i in sorted(final_p) for t in range(pages[i][0], pages[i][1])]
    assert len(sel) <= max_budget and all(P <= t < H_full for t in sel)
    return sel, round(above_frac, 4), need_dense_fb


def compute_dynamic_budget(
    p_read_val: float,
    arc_len: int,
    cfg: PCCMConfig,
    gate_off: bool = False,
    fixed_budget: Optional[int] = None,
) -> int:
    """Map calibrated `p_read` to active readback token budget `[0 .. budget_max]`."""
    if arc_len <= 0:
        return 0
    if fixed_budget is not None:
        if (not gate_off) and (float(p_read_val) < float(cfg.gate_skip_thresh)):
            return 0
        return min(int(fixed_budget), int(arc_len))
    if (not gate_off) and (float(p_read_val) < float(cfg.gate_skip_thresh)):
        return 0
    b_upper = min(int(cfg.budget_max), max(1280, int(float(cfg.budget_hist_frac) * int(arc_len))))
    b_upper = min(b_upper, int(arc_len))
    if gate_off:
        return b_upper
    scale = max(0.25, min(1.0, float(p_read_val)))
    b_dyn = int(round(b_upper * scale))
    return max(min(int(cfg.budget_min_active), int(arc_len)), min(b_upper, b_dyn))


def select_pccm_tokens(
    cp_np: np.ndarray,
    P: int,
    H_full: int,
    budget: int,
    cfg: PCCMConfig,
    selector: str = "hier_merge_z",
    parents: Optional[Sequence[Tuple[int, int]]] = None,
    children: Optional[Sequence[Tuple[int, int, int]]] = None,
) -> List[int]:
    if budget <= 0 or H_full <= P:
        return []
    if selector == "hier_merge_z":
        assert parents is not None and children is not None
        return select_hier_merge_z(cp_np, P, H_full, parents, children, budget, ratio=cfg.ratio)
    if selector == "base":
        sel, _, _ = pick_coalesced_pages(
            cp_np, P, H_full, page_size=cfg.page_size, max_budget=budget,
            snr_mult=cfg.snr_mult, coalesce_pages=cfg.coalesce_pages, ratio=cfg.ratio,
        )
        return sel
    raise ValueError(f"Unknown selector={selector!r}")


def split_contiguous_spans(indices: Sequence[int]) -> List[Tuple[int, int]]:
    """Convert sorted unique token indices into half-open contiguous spans `[(a, b), ...]`."""
    if not indices:
        return []
    s = sorted(indices)
    spans: List[Tuple[int, int]] = []
    a = b = s[0]
    for x in s[1:]:
        if x == b + 1:
            b = x
        else:
            spans.append((a, b + 1))
            a = b = x
    spans.append((a, b + 1))
    return spans


def filter_delta_spans(
    sel: Sequence[int],
    active_set: Set[int],
    min_new_span: int = 32,
    delta_cap: int = 512,
    cp_arc: Optional[np.ndarray] = None,
    P: int = 0,
    ratio: int = 4,
) -> List[int]:
    """Compute set-difference delta tokens `sel \\ active_set`, dropping micro-jitter `< min_new_span`.
    When `cp_arc` is provided, ranks candidate spans by excess routing density BEFORE capping at
    `delta_cap`, then sorts kept tokens chronologically (prevents early low-score spans from
    crowding out late high-score spans such as deep rules in MT-20K!).
    """
    if not sel:
        return []
    raw_delta = [t for t in sorted(sel) if t not in active_set]
    if not raw_delta:
        return []
    spans = [(a, b) for a, b in split_contiguous_spans(raw_delta) if (b - a) >= min_new_span]
    if not spans:
        return []

    if cp_arc is not None and len(cp_arc) > 0:
        cp = np.asarray(cp_arc, dtype=np.float64)
        s_tot = float(cp.sum())
        if s_tot > 1e-8:
            cp = cp / s_tot
            raw_sc = np.repeat(cp, ratio) / float(ratio)
            p_bg = float(np.median(raw_sc))
            scored = []
            for a, b in spans:
                lo = max(0, a - P)
                hi = min(len(raw_sc), b - P)
                L = max(1, hi - lo)
                z = (float(raw_sc[lo:hi].sum()) - L * p_bg) / math.sqrt(float(L))
                scored.append((z, a, b))
            scored.sort(key=lambda x: -x[0])
            spans = [(a, b) for _, a, b in scored]

    chosen_spans: List[Tuple[int, int]] = []
    used = 0
    for a, b in spans:
        if used >= delta_cap:
            break
        rem = delta_cap - used
        if (b - a) <= rem:
            chosen_spans.append((a, b))
            used += (b - a)
        elif rem >= min_new_span:
            chosen_spans.append((a, a + rem))
            used += rem
            break

    chosen_spans.sort()
    return [t for a, b in chosen_spans for t in range(a, b)]
