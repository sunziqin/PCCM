# -*- coding: utf-8 -*-
"""
Hardened Pre-Registered Paired Statistical Adjudicator (`pccm/score_heldout_paired.py`) for G1-14:
  - Performs ALL integrity, identity, 10-system completeness, hash-binding, and record-schema
    validations STRICTLY BEFORE calling `load_gold_lookup_from_longbench(...)`!
  - Enforces ALL pre-registered validity & identity invariants:
      1) Mandatory 10-system unblinding gate on `primary` split (`--require-all-jsons`):
         ALL 10 distinct `PREREGISTERED_STAGE12_MATRIX` systems MUST have completed
         (`longbench_complete=True`, `blind_mode=True`), with summary JSON cryptographically bound
         to companion `.runmeta.json` (`runmeta_sha256`) and `.items.jsonl` (`items_jsonl_sha256`),
         and EVERY SINGLE ONE of the 10 systems verified for exact `420` unique manifest keys and
         strict per-record schema & status/prediction consistency!
      2) Fixed primary comparison role (`--comparison-role primary_g1_14`, default):
         Candidate MUST be `7b_pccm_s1` (`pccm_l1`, frozen 7B S1 ckpt) and Reference MUST be
         `7b_native_gpu` (`native_gpu`, `ckpt_sha256=None`), both hash-verified against the 10-system set!
      3) Formal CLI ALWAYS requires `--longbench-dir` (scores directly via SHA-256-verified pinned
         upstream `pccm/upstream_longbench_ref/metrics.py`) and has ZERO unregistered-test bypass!
      4) Companion `.runmeta.json` identity binding: ALL mandatory identity fields (`mode`, `blind_mode`,
         `system`, `preregistered_system_key`, `model_identity_sha256` all 5 hashes, `upstream_ref_sha256`
         all 4 hashes, `metric_package_versions`, `lineage_manifest_sha256`, `heldout_split`, `per_task`,
         `item_timeout_s`) MUST be explicitly present and valid on BOTH sides!
      5) Strict per-record validation (`validate_item_record_strict`):
         EXPLICIT `status`, EXPLICIT `str` `raw_pred`, strict status/raw_pred consistency (`ok` -> non-empty,
         `empty_output` -> empty, `oom/timeout/error` -> empty), and `fullmatch` 64-lowercase-hex `prompt_sha256`
         (rejecting trailing newline!).
      6) Document cluster keys taken STRICTLY from frozen manifest ONLY (never from candidate logs!).
      7) Float-safe strict inequality: `one_sided_95_lower_bound > margin_pts + 1e-9` (so mathematically
         exact `-3.0`, e.g., `0.28` vs `0.31`, is GUARANTEED `FAIL`!).
      8) Pre-registered infrastructure-failure validity gate:
         - `oom/timeout/error` rate `> 5%` overall OR `> 20%` on ANY task OR `0` valid pairs -> `verdict = "INVALID"` (`pass = False`)!
         - Empty sensitivity (any task with 0 both-valid pairs) -> `verdict = "N/A"` (`pass = None`)!
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .data import (
    LB_16_SPECS,
    LB_FIRST_LINE_TASKS,
    get_pinned_upstream_metrics,
    load_lineage_manifest,
)
from .frozen_registry import (
    FROZEN_BOOT_N,
    FROZEN_BOOT_SEED,
    FROZEN_CHECKPOINTS_SHA256,
    FROZEN_INFRA_FAIL_OVERALL_MAX,
    FROZEN_INFRA_FAIL_TASK_MAX,
    FROZEN_LINEAGE_MANIFEST_SHA256,
    FROZEN_MARGIN_PTS,
    FROZEN_STRICT_EPS,
    PREREGISTERED_STAGE12_MATRIX,
    is_valid_sha256_hex,
    load_and_verify_release_manifest,
    sha256_file_exact,
    verify_system_runmeta_against_registry,
    verify_upstream_ref_files,
)
from .train import atomic_json

SINGLE_TASK_ALERT_PTS = -10.0
VALID_EXEC_STATUSES = {"ok", "empty_output"}
INFRA_FAIL_STATUSES = {"oom", "timeout", "error"}
ALL_ALLOWED_STATUSES = VALID_EXEC_STATUSES | INFRA_FAIL_STATUSES
PRIMARY_G1_CAND_KEY = "7b_pccm_s1"
PRIMARY_G1_REF_KEY = "7b_native_gpu"


def score_upstream_direct(
    metric: str,
    raw_pred: str,
    answers: Sequence[str],
    all_classes: Optional[Sequence[str]] = None,
    task: Optional[str] = None,
) -> float:
    """Directly invoke SHA-256-verified pinned upstream `metrics.py` functions."""
    up = get_pinned_upstream_metrics()
    pred_s = str(raw_pred)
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
        return max((float(up.classification_score(pred_s, str(a), all_classes=classes)) for a in answers), default=0.0)
    if metric == "retrieval_en":
        return max((float(up.retrieval_score(pred_s, str(a))) for a in answers), default=0.0)
    if metric == "count":
        return max((float(up.count_score(pred_s, str(a))) for a in answers), default=0.0)
    raise ValueError(f"Unknown metric={metric!r}")


def validate_item_record_strict(
    key: Tuple[str, str],
    rec: Dict,
    expected_system: Optional[str] = None,
    expected_run_id: Optional[str] = None,
) -> None:
    """Strictly validate a single turn-0 item record (ZERO silent defaults!)."""
    if not isinstance(rec, dict):
        raise ValueError(f"Record for {key} is not a JSON object!")
    if "status" not in rec or not isinstance(rec["status"], str):
        raise ValueError(f"Missing or non-string explicit `status` on {key}!")
    st = rec["status"]
    if st not in ALL_ALLOWED_STATUSES:
        raise ValueError(f"Unknown `status`={st!r} on {key}!")

    if "raw_pred" not in rec or not isinstance(rec["raw_pred"], str):
        raise ValueError(f"Missing or non-string explicit `raw_pred` on {key}!")
    rp = rec["raw_pred"]
    if st == "ok" and rp.strip() == "":
        raise ValueError(f"Status/prediction mismatch on {key}: status='ok' but raw_pred is empty/whitespace!")
    if st == "empty_output" and rp.strip() != "":
        raise ValueError(f"Status/prediction mismatch on {key}: status='empty_output' but raw_pred is non-empty!")
    if st in INFRA_FAIL_STATUSES and rp != "":
        raise ValueError(f"Status/prediction mismatch on {key}: status={st!r} must have empty raw_pred, got {rp[:40]!r}!")

    p_sha = rec.get("prompt_sha256")
    if not is_valid_sha256_hex(p_sha):
        raise ValueError(f"Missing or invalid fullmatch 64-hex `prompt_sha256` on {key}: {p_sha!r}")

    if expected_system is not None:
        if rec.get("system") != expected_system:
            raise ValueError(f"Record `system`={rec.get('system')!r} != expected {expected_system!r} on {key}")
    if expected_run_id is not None:
        if rec.get("run_id") != expected_run_id:
            raise ValueError(f"Record `run_id`={rec.get('run_id')!r} != expected {expected_run_id!r} on {key}")


def load_items_jsonl_strict(path: Path, allowed_tasks: Optional[Sequence[str]] = None) -> Dict[Tuple[str, str], Dict]:
    """Load turn-0 records strictly, REJECTING any duplicate `(task, example_id)` key!"""
    out: Dict[Tuple[str, str], Dict] = {}
    task_filter = set(allowed_tasks) if allowed_tasks is not None else None
    with path.open("r", encoding="utf-8") as f:
        for line_no, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if int(rec.get("turn", 0)) != 0:
                continue
            task = str(rec.get("task", ""))
            if task_filter is not None and task not in task_filter:
                continue
            ex_id = str(rec.get("example_id", rec.get("item_id", "")))
            if not task or not ex_id:
                raise ValueError(f"Missing task/example_id at {path}:{line_no}")
            k = (task, ex_id)
            if k in out:
                raise ValueError(f"Duplicate key {k} in {path} at line {line_no}!")
            out[k] = rec
    return out


def load_gold_lookup_from_longbench(
    longbench_dir: Path, manifest: Dict, tasks: Sequence[str], split: str = "primary"
) -> Dict[Tuple[str, str], Dict]:
    """Load gold answers & `all_classes` directly from SHA-256-verified LongBench `.jsonl` files."""
    gold_map: Dict[Tuple[str, str], Dict] = {}
    for task in tasks:
        trec = manifest["tasks"][task]
        fp = longbench_dir / f"{task}.jsonl"
        got_sha = sha256_file_exact(fp)
        if got_sha != trec["file_sha256"]:
            raise RuntimeError(f"{fp.name} SHA-256 mismatch: {got_sha} != {trec['file_sha256']}")
        idx_list = list(trec["primary_indices"] if split == "primary" else trec["secondary_indices"])
        id_list = list(trec["primary_ids"] if split == "primary" else trec["secondary_ids"])
        want = {int(idx): str(eid) for idx, eid in zip(idx_list, id_list)}
        cur = 0
        with fp.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                if cur in want:
                    row = json.loads(ln)
                    rid = str(row.get("_id", f"{task}_line_{cur}"))
                    assert rid == want[cur], f"{task}[{cur}] _id mismatch: {rid} != {want[cur]}"
                    gold_map[(task, rid)] = dict(
                        answers=row["answers"],
                        all_classes=row.get("all_classes"),
                    )
                cur += 1
        assert sum(1 for t, _ in gold_map if t == task) == len(idx_list)
    return gold_map


def score_records_upstream(
    records: Dict[Tuple[str, str], Dict],
    tasks: Sequence[str],
    gold_map: Dict[Tuple[str, str], Dict],
) -> Tuple[Dict[Tuple[str, str], float], Dict]:
    """Score every validated record strictly using pinned upstream `metrics.py` & verified `gold_map`."""
    if gold_map is None:
        raise ValueError("`gold_map` is REQUIRED for official upstream scoring!")
    spec_by_task = {sp[0]: sp for sp in LB_16_SPECS}
    scores: Dict[Tuple[str, str], float] = {}
    max_diff = 0.0
    n_checked = 0
    for (t, eid), rec in records.items():
        if t not in spec_by_task or t not in tasks:
            continue
        validate_item_record_strict((t, eid), rec)
        st = rec["status"]
        if st in INFRA_FAIL_STATUSES or st == "empty_output":
            sc = 0.0
        else:
            raw_pred = rec["raw_pred"]
            g = gold_map[(t, eid)]
            metric = spec_by_task[t][5]
            sc = score_upstream_direct(metric, raw_pred, g["answers"], g.get("all_classes"), task=t)
        scores[(t, eid)] = sc
        if "score" in rec and rec["score"] is not None:
            diff = abs(sc - float(rec["score"]))
            if diff > max_diff:
                max_diff = diff
        n_checked += 1
    return scores, dict(n_checked=n_checked, max_abs_diff_vs_logged=round(max_diff, 8))


def verify_runmeta_pair(
    cand_meta: Dict,
    ref_meta: Dict,
    manifest_sha256: str,
    expect_cand_system: Optional[str] = None,
    expect_ref_system: Optional[str] = None,
    expect_cand_ckpt_sha256: Optional[str] = None,
    expect_split: str = "primary",
    enforce_frozen_registry: bool = True,
    comparison_role: str = "primary_g1_14",
    expected_code_sha256: Optional[str] = None,
    expected_release_manifest_sha256: Optional[str] = None,
) -> Tuple[str, str]:
    """Strictly verify BOTH companion `.runmeta.json` identities with ZERO silent skipping of missing fields."""
    cand_key = verify_system_runmeta_against_registry(
        cand_meta, manifest_sha256, expect_split=expect_split,
        enforce_frozen_registry=enforce_frozen_registry, expected_code_sha256=expected_code_sha256,
        expected_release_manifest_sha256=expected_release_manifest_sha256,
    )
    ref_key = verify_system_runmeta_against_registry(
        ref_meta, manifest_sha256, expect_split=expect_split,
        enforce_frozen_registry=enforce_frozen_registry, expected_code_sha256=expected_code_sha256,
        expected_release_manifest_sha256=expected_release_manifest_sha256,
    )
    if cand_key == ref_key or (
        cand_meta.get("system") == ref_meta.get("system")
        and cand_meta.get("ckpt_sha256") == ref_meta.get("ckpt_sha256")
    ):
        raise ValueError(
            f"Candidate and reference have identical identity: cand={cand_key!r}, ref={ref_key!r}"
        )
    if comparison_role == "primary_g1_14" and expect_split == "primary":
        if cand_key != PRIMARY_G1_CAND_KEY or ref_key != PRIMARY_G1_REF_KEY:
            raise ValueError(
                f"PRIMARY G1-14 ROLE VIOLATION: expected cand={PRIMARY_G1_CAND_KEY!r} vs ref={PRIMARY_G1_REF_KEY!r}, "
                f"got cand={cand_key!r} vs ref={ref_key!r}!"
            )
        if cand_meta.get("ckpt_sha256") != FROZEN_CHECKPOINTS_SHA256["7b_s1"]:
            raise ValueError("PRIMARY G1-14 candidate ckpt_sha256 != frozen 7b_s1!")
        if ref_meta.get("ckpt_sha256") is not None:
            raise ValueError("PRIMARY G1-14 reference must be base Native-GPU (ckpt_sha256=None)!")
    if expect_cand_system is not None and cand_meta.get("system") != expect_cand_system:
        raise ValueError(f"Candidate system mismatch: got {cand_meta.get('system')!r} != expected {expect_cand_system!r}")
    if expect_ref_system is not None and ref_meta.get("system") != expect_ref_system:
        raise ValueError(f"Reference system mismatch: got {ref_meta.get('system')!r} != expected {expect_ref_system!r}")
    if expect_cand_ckpt_sha256 is not None and cand_meta.get("ckpt_sha256") != expect_cand_ckpt_sha256:
        raise ValueError(
            f"Candidate ckpt SHA-256 mismatch: got {cand_meta.get('ckpt_sha256')!r} != expected {expect_cand_ckpt_sha256!r}"
        )
    # Paired comparison MUST share exact code, base model weights/tokenizer, upstream ref, and metric package versions!
    for shared_k in ("code_sha256", "model_identity_sha256", "upstream_ref_sha256", "metric_package_versions"):
        if cand_meta[shared_k] != ref_meta[shared_k]:
            raise ValueError(
                f"Candidate/Reference {shared_k} mismatch: {cand_meta[shared_k]!r} != {ref_meta[shared_k]!r}"
            )
    return cand_key, ref_key


def _expected_manifest_keys(manifest: Dict, tasks: Sequence[str], split: str) -> set:
    keys = set()
    for task in tasks:
        trec = manifest["tasks"][task]
        ex_ids = list(trec["primary_ids"] if split == "primary" else trec["secondary_ids"])
        for eid in ex_ids:
            keys.add((task, str(eid)))
    return keys


def verify_all_10_systems_before_gold(
    req_paths: Sequence[Path],
    manifest: Dict,
    manifest_sha256: str,
    tasks: Sequence[str],
    split: str = "primary",
    enforce_frozen_registry: bool = True,
    expected_code_sha256: Optional[str] = None,
    expected_release_manifest_sha256: Optional[str] = None,
) -> Dict[str, Dict]:
    """HARD PRE-GOLD GATE: verifies ALL 10 distinct pre-registered systems BEFORE touching ANY gold answer!
      - Every summary JSON MUST exist, declare `longbench_complete=True` & `blind_mode=True`,
        bind cryptographically via `runmeta_sha256` and `items_jsonl_sha256` to its exact companion
        `.runmeta.json` & `.items.jsonl` files, pass `verify_system_runmeta_against_registry`, and
        contain ALL 420 exact unique manifest keys with strictly validated `status` / `raw_pred` / `prompt_sha256`!
    """
    if split == "primary" and len(req_paths) != len(PREREGISTERED_STAGE12_MATRIX):
        raise RuntimeError(
            f"UNBLIND BLOCKED: primary split requires ALL {len(PREREGISTERED_STAGE12_MATRIX)} distinct "
            f"pre-registered system summaries, got {len(req_paths)}!"
        )
    resolved_seen = set()
    for p in req_paths:
        if not p.exists():
            raise RuntimeError(f"UNBLIND BLOCKED: missing pre-registered summary JSON: {p}")
        rp = p.resolve()
        if rp in resolved_seen:
            raise RuntimeError(f"UNBLIND BLOCKED: duplicate summary path supplied: {p}")
        resolved_seen.add(rp)

    exp_keys = _expected_manifest_keys(manifest, tasks, split)
    verified: Dict[str, Dict] = {}
    ref_prompts_by_key: Optional[Dict[Tuple[str, str], str]] = None

    for p in req_paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("heldout_split") != split:
            raise RuntimeError(f"UNBLIND BLOCKED: {p} split {d.get('heldout_split')!r} != {split!r}")
        if d.get("blind_mode") is not True:
            raise RuntimeError(f"UNBLIND BLOCKED: {p} blind_mode={d.get('blind_mode')!r} != True")
        if d.get("longbench_complete") is not True:
            raise RuntimeError(f"UNBLIND BLOCKED: {p} did not complete LongBench (`longbench_complete != True`)!")
        prov = d.get("provenance") or {}
        if prov.get("lineage_manifest_sha256") != manifest_sha256:
            raise RuntimeError(f"UNBLIND BLOCKED: {p} provenance manifest SHA mismatch!")

        # Cryptographic binding from summary JSON -> companion `.runmeta.json` & `.items.jsonl`!
        sum_meta_sha = d.get("runmeta_sha256")
        sum_items_sha = d.get("items_jsonl_sha256")
        if not is_valid_sha256_hex(sum_meta_sha) or not is_valid_sha256_hex(sum_items_sha):
            raise RuntimeError(
                f"UNBLIND BLOCKED: {p} missing valid 64-hex `runmeta_sha256` / `items_jsonl_sha256` binding!"
            )
        meta_p = p.with_suffix(".runmeta.json")
        items_p = p.with_suffix(".items.jsonl")
        if not meta_p.exists() or not items_p.exists():
            raise RuntimeError(f"UNBLIND BLOCKED: {p} missing companion {meta_p.name} or {items_p.name}!")
        got_meta_sha = sha256_file_exact(meta_p)
        got_items_sha = sha256_file_exact(items_p)
        if got_meta_sha != sum_meta_sha:
            raise RuntimeError(f"UNBLIND BLOCKED: {meta_p} SHA-256 mismatch vs summary ({got_meta_sha} != {sum_meta_sha})!")
        if got_items_sha != sum_items_sha:
            raise RuntimeError(f"UNBLIND BLOCKED: {items_p} SHA-256 mismatch vs summary ({got_items_sha} != {sum_items_sha})!")

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        sys_key = verify_system_runmeta_against_registry(
            meta, manifest_sha256, expect_split=split,
            enforce_frozen_registry=enforce_frozen_registry, expected_code_sha256=expected_code_sha256,
            expected_release_manifest_sha256=expected_release_manifest_sha256,
        )
        if expected_code_sha256 is not None and prov.get("code_sha256") != expected_code_sha256:
            raise RuntimeError(
                f"UNBLIND BLOCKED: {p} summary provenance code_sha256={prov.get('code_sha256')!r} != approved {expected_code_sha256!r}"
            )
        if d.get("preregistered_system_key") != sys_key:
            raise RuntimeError(
                f"UNBLIND BLOCKED: {p} summary preregistered_system_key={d.get('preregistered_system_key')!r} "
                f"!= runmeta {sys_key!r}"
            )
        if sys_key in verified:
            raise RuntimeError(f"UNBLIND BLOCKED: duplicate registered system {sys_key!r}!")

        items = load_items_jsonl_strict(items_p, allowed_tasks=tasks)
        got_keys = set(items.keys())
        if got_keys != exp_keys:
            raise RuntimeError(
                f"UNBLIND BLOCKED: {sys_key} ({items_p}) key set != manifest ({len(exp_keys)}): "
                f"missing={len(exp_keys - got_keys)}, extra={len(got_keys - exp_keys)}"
            )
        exp_rid = meta["run_id"]  # Mandatory non-empty string verified above (NEVER None!)
        for k, rec in items.items():
            validate_item_record_strict(k, rec, expected_system=meta["system"], expected_run_id=exp_rid)
        # Ensure identical Qwen2.5 prompt token hashes across systems sharing the same tokenizer
        if ref_prompts_by_key is None:
            ref_prompts_by_key = {k: items[k]["prompt_sha256"] for k in exp_keys}
        else:
            for k in exp_keys:
                if items[k]["prompt_sha256"] != ref_prompts_by_key[k]:
                    raise RuntimeError(
                        f"UNBLIND BLOCKED: cross-system prompt_sha256 mismatch on {sys_key} item {k}!"
                    )
        verified[sys_key] = dict(
            summary_path=str(p),
            runmeta_path=str(meta_p),
            items_path=str(items_p),
            runmeta_sha256=got_meta_sha,
            items_jsonl_sha256=got_items_sha,
            meta=meta,
        )

    if split == "primary":
        missing_sys = sorted(set(PREREGISTERED_STAGE12_MATRIX) - set(verified.keys()))
        if missing_sys:
            raise RuntimeError(f"UNBLIND BLOCKED: missing pre-registered Stage 1.2 systems: {missing_sys}")
    return verified


def paired_doc_clustered_bootstrap(
    cand_items: Dict[Tuple[str, str], Dict],
    ref_items: Dict[Tuple[str, str], Dict],
    manifest: Dict,
    tasks: Sequence[str],
    split: str = "primary",
    n_boot: int = FROZEN_BOOT_N,
    seed: int = FROZEN_BOOT_SEED,
    margin_pts: float = FROZEN_MARGIN_PTS,
    strict_eps: float = FROZEN_STRICT_EPS,
    infra_overall_max: float = FROZEN_INFRA_FAIL_OVERALL_MAX,
    infra_task_max: float = FROZEN_INFRA_FAIL_TASK_MAX,
    both_ok_only: bool = False,
    cand_scores_override: Optional[Dict[Tuple[str, str], float]] = None,
    ref_scores_override: Optional[Dict[Tuple[str, str], float]] = None,
) -> Dict:
    """Hardened within-task document-clustered paired bootstrap:
      - Cluster keys come EXCLUSIVELY from `manifest` (ignoring any `doc_cluster` field in JSONL!).
      - Requires EXACT manifest key coverage, explicit `status`/`raw_pred` consistency, & `fullmatch`
        64-lowercase-hex `prompt_sha256` on EVERY item!
      - Float-safe strict inequality (`lb > margin_pts + strict_eps`): mathematically exact `-3.0` is ALWAYS FAIL!
      - Systemic infrastructure failure (`oom/timeout/error`) produces `verdict="INVALID"` (`pass=False`);
        empty sensitivity produces `verdict="N/A"` (`pass=None`)!
    """
    for pname, pval in (
        ("margin_pts", margin_pts),
        ("strict_eps", strict_eps),
        ("infra_overall_max", infra_overall_max),
        ("infra_task_max", infra_task_max),
    ):
        if not math.isfinite(float(pval)):
            raise ValueError(f"Non-finite statistical parameter {pname}={pval!r}!")
    if int(n_boot) <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot!r}")

    rng = np.random.default_rng(seed)
    per_task_clusters: Dict[str, List[np.ndarray]] = {}
    per_task_summary: Dict[str, Dict] = {}

    expected_keys = _expected_manifest_keys(manifest, tasks, split)
    cand_task_keys = {k for k in cand_items if k[0] in set(tasks)}
    ref_task_keys = {k for k in ref_items if k[0] in set(tasks)}
    if cand_task_keys != expected_keys:
        raise ValueError(
            f"Candidate key set != manifest ({len(expected_keys)}): "
            f"missing={len(expected_keys - cand_task_keys)}, extra={len(cand_task_keys - expected_keys)}"
        )
    if ref_task_keys != expected_keys:
        raise ValueError(
            f"Reference key set != manifest ({len(expected_keys)}): "
            f"missing={len(expected_keys - ref_task_keys)}, extra={len(ref_task_keys - expected_keys)}"
        )

    cand_infra_tot = ref_infra_tot = 0
    cand_empty_tot = ref_empty_tot = 0
    n_items_tot = 0
    n_both_valid_tot = 0
    alert_tasks: List[str] = []
    invalid_reasons: List[str] = []
    empty_sens_tasks: List[str] = []

    for task in tasks:
        trec = manifest["tasks"][task]
        ex_ids = list(trec["primary_ids"] if split == "primary" else trec["secondary_ids"])
        # Cluster keys STRICTLY from frozen manifest ONLY (never read from candidate/reference JSONL!)
        manifest_clusters = list(
            trec["primary_doc_clusters"] if split == "primary" else trec["secondary_doc_clusters"]
        )
        if len(manifest_clusters) != len(ex_ids):
            raise ValueError(f"Manifest missing doc_clusters for {task}/{split}!")

        by_cluster: Dict[str, List[float]] = {}
        c_scores, r_scores = [], []
        c_infra = r_infra = c_empty = r_empty = both_valid = 0

        for pos, ex_id in enumerate(ex_ids):
            k = (task, str(ex_id))
            rc, rr = cand_items[k], ref_items[k]
            validate_item_record_strict(k, rc)
            validate_item_record_strict(k, rr)

            c_sha, r_sha = rc["prompt_sha256"], rr["prompt_sha256"]
            if c_sha != r_sha:
                raise ValueError(f"Prompt SHA-256 mismatch on paired item {k}: {c_sha} != {r_sha}")

            st_c, st_r = rc["status"], rr["status"]
            c_is_infra = st_c in INFRA_FAIL_STATUSES
            r_is_infra = st_r in INFRA_FAIL_STATUSES
            c_infra += int(c_is_infra)
            r_infra += int(r_is_infra)
            c_empty += int(st_c == "empty_output")
            r_empty += int(st_r == "empty_output")
            n_items_tot += 1

            c_exec_valid = st_c in VALID_EXEC_STATUSES
            r_exec_valid = st_r in VALID_EXEC_STATUSES
            if c_exec_valid and r_exec_valid:
                both_valid += 1
                n_both_valid_tot += 1
            if both_ok_only and not (c_exec_valid and r_exec_valid):
                continue

            if cand_scores_override is not None:
                raw_sc_c = float(cand_scores_override[k])
            elif "score" in rc and rc["score"] is not None:
                raw_sc_c = float(rc["score"])
            else:
                raise ValueError(f"Missing score override and logged score on candidate item {k}!")
            if ref_scores_override is not None:
                raw_sc_r = float(ref_scores_override[k])
            elif "score" in rr and rr["score"] is not None:
                raw_sc_r = float(rr["score"])
            else:
                raise ValueError(f"Missing score override and logged score on reference item {k}!")

            sc_c = 100.0 * (raw_sc_c if st_c == "ok" else 0.0)
            sc_r = 100.0 * (raw_sc_r if st_r == "ok" else 0.0)
            c_scores.append(sc_c)
            r_scores.append(sc_r)
            ckey = str(manifest_clusters[pos])  # EXCLUSIVELY from frozen manifest!
            by_cluster.setdefault(ckey, []).append(sc_c - sc_r)

        cand_infra_tot += c_infra
        ref_infra_tot += r_infra
        cand_empty_tot += c_empty
        ref_empty_tot += r_empty
        n_task = len(ex_ids)
        if c_infra / float(n_task) > infra_task_max:
            invalid_reasons.append(f"cand_task_infra_fail_gt_{infra_task_max:.0%}:{task}({c_infra}/{n_task})")
        if r_infra / float(n_task) > infra_task_max:
            invalid_reasons.append(f"ref_task_infra_fail_gt_{infra_task_max:.0%}:{task}({r_infra}/{n_task})")
        if not c_scores:
            empty_sens_tasks.append(task)

        c_mean = float(np.mean(c_scores)) if c_scores else None
        r_mean = float(np.mean(r_scores)) if r_scores else None
        diff_pt = (c_mean - r_mean) if (c_mean is not None and r_mean is not None) else None
        if diff_pt is not None and diff_pt <= SINGLE_TASK_ALERT_PTS + strict_eps:
            alert_tasks.append(task)
        per_task_clusters[task] = [np.asarray(v, dtype=np.float64) for v in by_cluster.values()]
        per_task_summary[task] = dict(
            n_manifest=n_task,
            n_paired=len(c_scores),
            n_both_exec_valid=both_valid,
            n_doc_clusters=len(by_cluster),
            cand_mean=(round(c_mean, 6) if c_mean is not None else None),
            ref_mean=(round(r_mean, 6) if r_mean is not None else None),
            diff_pts=(round(diff_pt, 6) if diff_pt is not None else None),
            cand_infra_failed=c_infra,
            ref_infra_failed=r_infra,
            cand_empty=c_empty,
            ref_empty=r_empty,
            alert_le_minus10=(bool(diff_pt <= SINGLE_TASK_ALERT_PTS + strict_eps) if diff_pt is not None else False),
        )

    if cand_infra_tot / float(max(1, n_items_tot)) > infra_overall_max:
        invalid_reasons.append(f"cand_overall_infra_fail_gt_{infra_overall_max:.0%}({cand_infra_tot}/{n_items_tot})")
    if ref_infra_tot / float(max(1, n_items_tot)) > infra_overall_max:
        invalid_reasons.append(f"ref_overall_infra_fail_gt_{infra_overall_max:.0%}({ref_infra_tot}/{n_items_tot})")
    if n_both_valid_tot == 0:
        invalid_reasons.append("zero_both_valid_pairs_across_all_tasks")

    base_out = dict(
        mode=("both_completed_sensitivity" if both_ok_only else "primary_itt_oom_as_zero"),
        n_tasks=len(tasks),
        n_items_total=n_items_tot,
        n_both_exec_valid_total=n_both_valid_tot,
        cand_infra_failed_total=cand_infra_tot,
        ref_infra_failed_total=ref_infra_tot,
        cand_empty_total=cand_empty_tot,
        ref_empty_total=ref_empty_tot,
        n_boot=n_boot,
        rng_seed=seed,
        margin_pts=margin_pts,
        strict_eps=strict_eps,
        single_task_alert_le_minus10=alert_tasks,
        invalid_reasons=invalid_reasons,
        per_task=per_task_summary,
    )

    if both_ok_only and (empty_sens_tasks or n_both_valid_tot == 0):
        base_out.update(dict(
            verdict="N/A",
            cand_macro=None,
            ref_macro=None,
            diff_macro_pts=None,
            one_sided_95_lower_bound=None,
            two_sided_95_ci=None,
            g1_non_inferiority_pass=None,
            two_sided_p_vs_zero=None,
            empty_tasks=empty_sens_tasks,
        ))
        return base_out

    boot_macro = np.zeros(n_boot, dtype=np.float64)
    n_t = len(tasks)
    for task in tasks:
        cl_arrs = per_task_clusters[task]
        K = len(cl_arrs)
        cl_sums = np.asarray([float(a.sum()) for a in cl_arrs], dtype=np.float64)
        cl_lens = np.asarray([len(a) for a in cl_arrs], dtype=np.float64)
        idx = rng.integers(0, K, size=(n_boot, K))
        t_boot = cl_sums[idx].sum(axis=1) / np.maximum(1.0, cl_lens[idx].sum(axis=1))
        boot_macro += t_boot / float(n_t)

    cand_macro = float(np.mean([v["cand_mean"] for v in per_task_summary.values()]))
    ref_macro = float(np.mean([v["ref_mean"] for v in per_task_summary.values()]))
    diff_macro = cand_macro - ref_macro
    lb_95_1sided = float(np.percentile(boot_macro, 5.0))
    ci_95 = [float(np.percentile(boot_macro, 2.5)), float(np.percentile(boot_macro, 97.5))]
    p_ge0 = float(np.mean(boot_macro >= -strict_eps))
    p_le0 = float(np.mean(boot_macro <= strict_eps))
    p_2sided = min(1.0, 2.0 * min(p_ge0, p_le0))

    if invalid_reasons:
        verdict = "INVALID"
        passed = False
    else:
        passed = bool(lb_95_1sided > (float(margin_pts) + float(strict_eps)))
        verdict = "PASS" if passed else "FAIL"

    base_out.update(dict(
        verdict=verdict,
        cand_macro=round(cand_macro, 6),
        ref_macro=round(ref_macro, 6),
        diff_macro_pts=round(diff_macro, 6),
        one_sided_95_lower_bound=round(lb_95_1sided, 6),
        two_sided_95_ci=[round(ci_95[0], 6), round(ci_95[1], 6)],
        g1_non_inferiority_pass=passed,
        two_sided_p_vs_zero=round(p_2sided, 6),
    ))
    return base_out


def holm_bonferroni(p_vals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, max(running_max, p * float(m - i)))
        running_max = val
        adj[k] = round(val, 6)
    return adj


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(
        description="Hardened Pre-Registered Paired Doc-Clustered Adjudicator for G1-14",
        allow_abbrev=False,
    )
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--release-manifest", type=str, required=True, help="MANDATORY external approved Stage 1.2 release manifest binding approved code_sha256!")
    ap.add_argument("--expected-release-manifest-sha256", type=str, default=None, help="Optional CLI confirmation digest (ALWAYS verified against fixed trusted lockfile `stage12_release_manifest.sha256`!)")
    ap.add_argument("--cand-jsonl", type=str, required=True)
    ap.add_argument("--ref-jsonl", type=str, required=True)
    ap.add_argument("--longbench-dir", type=str, required=True, help="MANDATORY verified LongBench dir for upstream gold scoring!")
    ap.add_argument(
        "--require-all-jsons", type=str, default=None,
        help="MANDATORY on primary split: comma-separated paths to ALL 10 distinct pre-registered system summary JSONs!",
    )
    ap.add_argument("--comparison-role", choices=("primary_g1_14", "secondary_exploratory"), default="primary_g1_14")
    ap.add_argument("--expect-cand-system", type=str, default=None)
    ap.add_argument("--expect-ref-system", type=str, default=None)
    ap.add_argument("--expect-cand-ckpt-sha256", type=str, default=None)
    ap.add_argument("--split", choices=("primary", "secondary"), default="primary")
    ap.add_argument("--n-boot", type=int, default=FROZEN_BOOT_N)
    ap.add_argument("--seed", type=int, default=FROZEN_BOOT_SEED)
    ap.add_argument("--margin", type=float, default=FROZEN_MARGIN_PTS)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args(argv)

    # ===== STAGE A: ALL PRE-GOLD INTEGRITY & COMPLETENESS GATES (ZERO GOLD TOUCHED!) =====
    # 1) Verify pinned upstream metrics.py SHA-256, frozen manifest SHA-256, external release manifest & frozen stats!
    up_hashes = verify_upstream_ref_files()
    man_p = Path(args.manifest)
    man_sha = sha256_file_exact(man_p)
    if man_sha != FROZEN_LINEAGE_MANIFEST_SHA256:
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: manifest SHA-256 {man_sha} != frozen {FROZEN_LINEAGE_MANIFEST_SHA256}"
        )
    rel = load_and_verify_release_manifest(
        Path(args.release_manifest),
        expected_release_manifest_sha256=args.expected_release_manifest_sha256,
        expected_lineage_sha256=man_sha,
        verify_live_code=True,
    )
    approved_code_sha = rel["approved_code_sha256"]
    approved_rel_sha = rel["_verified_release_manifest_sha256"]
    if (
        (not math.isfinite(float(args.margin)))
        or args.n_boot != FROZEN_BOOT_N
        or args.seed != FROZEN_BOOT_SEED
        or abs(float(args.margin) - float(FROZEN_MARGIN_PTS)) > 1e-12
    ):
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: frozen stats parameters violated: "
            f"n_boot={args.n_boot}, seed={args.seed}, margin={args.margin}"
        )
    man = load_lineage_manifest(man_p)
    tasks = list(man["eligible_tasks"] if args.split == "primary" else man["secondary_eligible_tasks"])

    # 2) MANDATORY 10-system simultaneous unblinding & hash-binding gate BEFORE touching gold!
    if args.split == "primary" and not args.require_all_jsons:
        raise RuntimeError(
            "UNBLIND BLOCKED: `--require-all-jsons` with ALL 10 pre-registered system summaries is MANDATORY on primary split!"
        )
    verified_matrix: Optional[Dict[str, Dict]] = None
    if args.require_all_jsons:
        req_paths = [Path(x.strip()) for x in args.require_all_jsons.split(",") if x.strip()]
        verified_matrix = verify_all_10_systems_before_gold(
            req_paths, man, man_sha, tasks, split=args.split,
            enforce_frozen_registry=True, expected_code_sha256=approved_code_sha,
            expected_release_manifest_sha256=approved_rel_sha,
        )

    # 3) Verify candidate & reference companion `.runmeta.json`, comparison role, and exact hash match!
    cand_p, ref_p = Path(args.cand_jsonl), Path(args.ref_jsonl)
    if not cand_p.name.endswith(".items.jsonl") or not ref_p.name.endswith(".items.jsonl"):
        raise ValueError("Candidate and reference paths MUST end with `.items.jsonl`!")
    cand_meta_p = cand_p.with_name(cand_p.name[:-len(".items.jsonl")] + ".runmeta.json")
    ref_meta_p = ref_p.with_name(ref_p.name[:-len(".items.jsonl")] + ".runmeta.json")
    if not cand_meta_p.exists() or not ref_meta_p.exists():
        raise FileNotFoundError(f"Missing companion .runmeta.json for cand ({cand_meta_p}) or ref ({ref_meta_p})!")
    cand_meta = json.loads(cand_meta_p.read_text(encoding="utf-8"))
    ref_meta = json.loads(ref_meta_p.read_text(encoding="utf-8"))
    cand_key, ref_key = verify_runmeta_pair(
        cand_meta, ref_meta, manifest_sha256=man_sha,
        expect_cand_system=args.expect_cand_system,
        expect_ref_system=args.expect_ref_system,
        expect_cand_ckpt_sha256=args.expect_cand_ckpt_sha256,
        expect_split=args.split,
        enforce_frozen_registry=True,
        comparison_role=args.comparison_role,
        expected_code_sha256=approved_code_sha,
        expected_release_manifest_sha256=approved_rel_sha,
    )
    if verified_matrix is not None:
        if cand_key not in verified_matrix or ref_key not in verified_matrix:
            raise RuntimeError(f"UNBLIND BLOCKED: pair ({cand_key}, {ref_key}) not in verified 10-system matrix!")
        if sha256_file_exact(cand_p) != verified_matrix[cand_key]["items_jsonl_sha256"]:
            raise RuntimeError(f"UNBLIND BLOCKED: cand_jsonl SHA-256 != verified {cand_key} summary binding!")
        if sha256_file_exact(ref_p) != verified_matrix[ref_key]["items_jsonl_sha256"]:
            raise RuntimeError(f"UNBLIND BLOCKED: ref_jsonl SHA-256 != verified {ref_key} summary binding!")
        if sha256_file_exact(cand_meta_p) != verified_matrix[cand_key]["runmeta_sha256"]:
            raise RuntimeError(f"UNBLIND BLOCKED: cand_runmeta SHA-256 != verified {cand_key} summary binding!")
        if sha256_file_exact(ref_meta_p) != verified_matrix[ref_key]["runmeta_sha256"]:
            raise RuntimeError(f"UNBLIND BLOCKED: ref_runmeta SHA-256 != verified {ref_key} summary binding!")

    # 4) Load & strictly validate EVERY single record on BOTH cand & ref BEFORE touching gold!
    cand = load_items_jsonl_strict(cand_p, allowed_tasks=tasks)
    ref = load_items_jsonl_strict(ref_p, allowed_tasks=tasks)
    exp_keys = _expected_manifest_keys(man, tasks, args.split)
    if set(cand.keys()) != exp_keys or set(ref.keys()) != exp_keys:
        raise ValueError(f"Candidate/Reference keys do not match exact manifest key set ({len(exp_keys)})!")
    for k in exp_keys:
        validate_item_record_strict(k, cand[k], expected_system=cand_meta["system"], expected_run_id=cand_meta["run_id"])
        validate_item_record_strict(k, ref[k], expected_system=ref_meta["system"], expected_run_id=ref_meta["run_id"])
        if cand[k]["prompt_sha256"] != ref[k]["prompt_sha256"]:
            raise ValueError(f"Prompt SHA-256 mismatch on paired item {k}!")

    # ===== STAGE B: ALL PRE-GOLD CHECKS PASSED -> READ VERIFIED GOLD & SCORE ATOMICALLY =====
    gold_map = load_gold_lookup_from_longbench(Path(args.longbench_dir), man, tasks, split=args.split)
    cand_sc, rescore_cand = score_records_upstream(cand, tasks, gold_map=gold_map)
    ref_sc, rescore_ref = score_records_upstream(ref, tasks, gold_map=gold_map)

    primary = paired_doc_clustered_bootstrap(
        cand, ref, man, tasks, split=args.split, n_boot=args.n_boot, seed=args.seed,
        margin_pts=args.margin, both_ok_only=False,
        cand_scores_override=cand_sc, ref_scores_override=ref_sc,
    )
    sens = paired_doc_clustered_bootstrap(
        cand, ref, man, tasks, split=args.split, n_boot=args.n_boot, seed=args.seed,
        margin_pts=args.margin, both_ok_only=True,
        cand_scores_override=cand_sc, ref_scores_override=ref_sc,
    )
    out = dict(
        manifest=str(man_p),
        manifest_sha256=man_sha,
        release_manifest=str(args.release_manifest),
        release_manifest_sha256=sha256_file_exact(Path(args.release_manifest)),
        approved_code_sha256=approved_code_sha,
        upstream_ref_sha256=up_hashes,
        comparison_role=args.comparison_role,
        is_primary_g1_endpoint=(args.comparison_role == "primary_g1_14" and args.split == "primary"),
        cand_system_key=cand_key,
        ref_system_key=ref_key,
        cand_jsonl=str(cand_p),
        ref_jsonl=str(ref_p),
        cand_runmeta=cand_meta,
        ref_runmeta=ref_meta,
        verified_matrix_systems=(sorted(verified_matrix.keys()) if verified_matrix is not None else None),
        split=args.split,
        rescore_check=dict(cand=rescore_cand, ref=rescore_ref),
        primary=primary,
        sensitivity_both_ok=sens,
    )
    atomic_json(Path(args.out), out)
    print(f"G1 [{args.comparison_role}] ({len(tasks)} tasks): verdict={primary['verdict']} | "
          f"cand({cand_key})={primary['cand_macro']} vs ref({ref_key})={primary['ref_macro']} | "
          f"diff={primary['diff_macro_pts']} | 1-sided 95% LB={primary['one_sided_95_lower_bound']} "
          f"(strict > {args.margin}) | sens_verdict={sens['verdict']} | alerts={primary['single_task_alert_le_minus10']}", flush=True)


if __name__ == "__main__":
    main()
