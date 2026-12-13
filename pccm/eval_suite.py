# -*- coding: utf-8 -*-
"""
Unified PCCM Evaluation Suite (`pccm/eval_suite.py`):
Supports 7 strictly separated, provenance-tracked evaluation modes with CUDA-synchronized timing,
official THUDM/LongBench metrics, per-item JSONL persistence, and `B=1` parity:

  1. `--mode dev`          : 6-Task Dev Suite (`MK-NIAH-8K` + Triad, `multi_news`, `trec_raw`,
                             `passage_en`, `code_10`, `MT-8K`, `MT-20K-Dev`, `Chitchat 8K-30K`)
                             for both PCCM (`l1` / `recompute`) and baselines (`native_gpu`,
                             `snapkv_2560`, `quest_40p`), using official THUDM/LongBench scoring.
  2. `--mode diag_replay`  : Codex-audited paired diagnostic on identical Dev items:
                             - `passage_en` Actual vs Gold-Page Oracle vs No-Read (separates
                               routing miss vs readout failure vs output formatting);
                             - Fixed Native-History MT-8K & MT-20K replay comparing `PCCM-L1` vs
                               `PCCM-no-L1` on 100% identical turn prefixes (zero generation drift).
  3. `--mode scale`        : Unified 5-System Scaling Benchmark (`8K / 32K / 64K / 128K`) with:
                             - Mandatory 8K `Native-CPU-Offload` vs `Native-GPU` logits parity gate;
                             - Unified `max_new=64` across all systems;
                             - BOTH exact production config (`pccm_l1_prod`: `hier_merge_z + gate_on`
                               including real topic-jump + forced compaction stress) AND fixed-1024.
  4. `--mode serving`      : MLSys Active Concurrent Multi-Session Serving (`N = 1..48` live 32K
                             sessions): joint VRAM capacity × TTFT/TPOT p50/p95/p99 × Topic-Switch
                             & Compaction Accuracy across `Native-GPU`, `Quest-40p`, `SnapKV-2560`,
                             and production `PCCM-L1` (`hier_merge_z + learned gate`).
  5. `--mode ev_density`   : NeurIPS/ICML Multi-Evidence Density Scaling (`k = 1, 2, 4, 8`
                             scattered independent facts in 12K real prose, both `semantic`
                             paraphrased queries and `exact` IDs): `Native-GPU` vs `PCCM-Actual`
                             vs `PCCM-Oracle` vs equal-budget `PCCM-BM25` vs `PCCM-Random` vs `No-Read`.
  6. `--mode multisession` : Legacy passive VRAM curve helper (retained for compatibility).
  7. `--mode heldout --unlock-heldout-final` :
                             STRICTLY SEALED ONE-SHOT LongBench v1 Custom 16-Task Subset
                             (`16 x 30 = 480` strictly unseen items, official metrics + per-item
                             JSONL + `passage_count` truncation guard) + Disjoint-Haystack
                             `MK-NIAH-16K/32K/64K`, `VT-8K` (recall + exact-set + F1), `MT-20K`.
"""
import argparse
from collections import Counter
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer

from .baselines import (
    NativeCPUOffloadSession,
    NativeGPUPrefixSession,
    QuestSession,
    SnapKVSession,
)
from .config import PCCMConfig, resolve_pccm_paths
from .frozen_registry import (
    FROZEN_ITEM_TIMEOUT_S,
    FROZEN_MULTITURN_TURN0_CAP,
    FROZEN_SINGLE_TURN_BUDGET_MAX,
    compute_model_dir_identity,
    is_valid_sha256_hex,
    load_and_verify_release_manifest,
    require_finite_positive_float,
    sha256_file_exact,
    verify_preregistered_heldout_launch,
    verify_upstream_ref_files,
)
from .data import (
    DEV_LB_TASKS,
    DEV_SEED,
    HELDOUT_SEED,
    LB_14_CONFIRMATIVE_SPECS,
    LB_16_SPECS,
    LB_CONFIRMATIVE_14_TASKS,
    LB_EXPLORATORY_2_TASKS,
    LB_NEWLINE_STOP_TASKS,
    LB_RAW_PROMPT_TASKS,
    UPSTREAM_LONGBENCH_COMMIT,
    build_chitchat_probe_cases,
    build_dev_prose_pool,
    build_disjoint_heldout_haystack,
    build_evidence_density_suite,
    build_mk_niah_suite,
    build_multiturn_sessions,
    build_vt_suite,
    extract_final_number,
    find_prefix_sink_tokens,
    format_chat_ids,
    format_chat_ids_with_meta,
    format_followup_turn_ids,
    format_lb_prompt_upstream,
    format_raw_ids,
    format_raw_ids_with_meta,
    get_eos_ids,
    get_metric_package_versions,
    get_samsum_newline_token_id,
    load_lineage_manifest,
    score_lb_metric,
    select_strictly_unseen_longbench,
    stream_subsample_jsonl,
)
from .gates import verify_all_8_pccm_gates
from .layers import compute_pccm_split, extract_dec_layers
from .selector import build_backwards_pages, decode_token_pieces_fast
from .session import (
    PCCML1Session,
    PCCMRecomputeSession,
    decode_batch_pccm_exact,
    prefill_pccm_single_turn,
)
from .train import atomic_json, load_base_model_bf16, load_pccm_checkpoint, route_two_pass_pccm_train


# ==================== PROVENANCE, TIMING, MEMORY & PER-ITEM AUDIT LOGGING ====================
def timed_call(fn, *args, **kwargs):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return res, time.perf_counter() - t0


def mean_safe(vals) -> float:
    return float(sum(vals)) / float(len(vals)) if vals else 0.0


def pct_safe(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


def get_cpu_rss_mib() -> float:
    """Exact current process resident set size (MiB) on Linux (`/proc/self/status`)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return round(int(ln.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def collect_provenance(
    ckpt_path: Optional[Path],
    model_path: Optional[Path],
    base_lm,
    lineage_manifest_path: Optional[Path] = None,
    hash_weights: bool = False,
) -> Dict:
    pccm_dir = Path(__file__).resolve().parent
    code_files = {}
    agg = hashlib.sha256()
    for fp in sorted(pccm_dir.glob("*.py")):
        fh = sha256_file(fp)
        code_files[fp.name] = fh
        agg.update(f"{fp.name}:{fh}\n".encode("utf-8"))
    cfg_m = getattr(base_lm, "config", None)
    rope_cfg = None
    if cfg_m is not None:
        rope_cfg = dict(
            model_type=getattr(cfg_m, "model_type", None),
            num_hidden_layers=getattr(cfg_m, "num_hidden_layers", None),
            hidden_size=getattr(cfg_m, "hidden_size", None),
            num_attention_heads=getattr(cfg_m, "num_attention_heads", None),
            num_key_value_heads=getattr(cfg_m, "num_key_value_heads", None),
            max_position_embeddings=getattr(cfg_m, "max_position_embeddings", None),
            rope_theta=getattr(cfg_m, "rope_theta", None),
            rope_scaling=getattr(cfg_m, "rope_scaling", None),
        )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_tot = round(torch.cuda.get_device_properties(0).total_memory / 1048576.0, 1) if torch.cuda.is_available() else 0.0
    return dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        gpu_name=gpu_name,
        gpu_total_mib=gpu_tot,
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        upstream_longbench_commit=UPSTREAM_LONGBENCH_COMMIT,
        upstream_ref_sha256=verify_upstream_ref_files(),
        metric_package_versions=get_metric_package_versions(),
        model_path=str(model_path) if model_path is not None else None,
        model_identity_sha256=compute_model_dir_identity(model_path, hash_weights=hash_weights),
        rope_config=rope_cfg,
        ckpt_sha256=sha256_file(ckpt_path) if (ckpt_path is not None and ckpt_path.exists()) else None,
        lineage_manifest_path=str(lineage_manifest_path) if lineage_manifest_path is not None else None,
        lineage_manifest_sha256=(
            sha256_file(lineage_manifest_path)
            if (lineage_manifest_path is not None and lineage_manifest_path.exists())
            else None
        ),
        single_turn_budget_max=FROZEN_SINGLE_TURN_BUDGET_MAX,
        multiturn_turn0_cap=FROZEN_MULTITURN_TURN0_CAP,
        code_sha256=agg.hexdigest(),
        code_files_sha256=code_files,
        sdpa_backend="torch.nn.functional.scaled_dot_product_attention",
    )


def prompt_sha256_hex(p_ids: Sequence[int]) -> str:
    """Full 64-character SHA-256 hex digest of the exact input token IDs."""
    return hashlib.sha256(np.asarray(p_ids, dtype=np.int32).tobytes()).hexdigest()


def prompt_hash16(p_ids: Sequence[int]) -> str:
    return prompt_sha256_hex(p_ids)


def score_mk_niah_strict(raw_pred: str, gold: str) -> Dict[str, float]:
    """Strict MK-NIAH scorer rejecting ASCII & Unicode negative signs (`-1234567`, `−1234567`),
    adjacent digits (`12345678`), and multi-number hedging (`1234567 or 7654321`).
      - `unique_num_exact`: primary metric — exactly one signed/unsigned integer in output, equal to `gold`.
      - `strict_format`: stripped output is literally identical to `gold` (zero extraneous text).
      - `substring_hit`: legacy substring diagnostic ONLY.
    """
    gold_s = str(gold).strip()
    norm_pred = str(raw_pred)
    for dash in ("\u2212", "\u2013", "\u2014", "\uff0d"):
        norm_pred = norm_pred.replace(dash, "-")
    nums = re.findall(r"-?\d+", norm_pred)
    unique_num_exact = float(len(nums) == 1 and nums[0] == gold_s)
    strict_format = float(norm_pred.strip() == gold_s)
    substring_hit = float(gold_s in str(raw_pred))
    return dict(
        unique_num_exact=unique_num_exact,
        strict_format=strict_format,
        substring_hit=substring_hit,
    )


class UnstoppedTimeoutWorkerError(RuntimeError):
    """Raised when a non-POSIX worker thread cannot be confirmed exited after timeout;
    halts item dispatch so a stuck old execution unit can NEVER overlap the next item!
    """


def run_with_hard_timeout(timeout_s: float, fn, *args, **kwargs):
    """Cross-platform HARD wall-clock timeout wrapper (`fn(deadline, *args, **kwargs)`):
      - Strictly rejects non-finite or non-positive `timeout_s` (`NaN`, `inf`, `<= 0`).
      - On POSIX/Linux main thread (the official Stage 1.2 platform!): arms kernel `SIGALRM`
        (`signal.setitimer(ITIMER_REAL, t_lim)`) synchronously on the main thread, so a timed-out
        item unwinds completely BEFORE control returns (ZERO overlapping background thread!).
      - On non-POSIX fallback: runs `fn` in a supervised daemon thread, injects `TimeoutError`, and
        joins up to 0.5s to verify exit; if the old worker thread is STILL alive (e.g. blocked in a
        Windows C call), raises `UnstoppedTimeoutWorkerError` to HALT dispatch rather than letting
        an unstopped worker overlap the next item!
      - Performs an explicit post-CUDA-sync wall-clock check (`time.perf_counter() > deadline`) BEFORE
        returning, ensuring last-step overruns (e.g. 182s > 180s) ALWAYS raise `TimeoutError`!
    """
    t_lim = require_finite_positive_float(timeout_s, "item_timeout_s")
    deadline = time.perf_counter() + t_lim
    is_main = threading.current_thread() is threading.main_thread()
    use_sigalrm = is_main and hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")

    if use_sigalrm:
        def _sig_handler(signum, frame):
            raise TimeoutError(f"Hard wall-clock SIGALRM watchdog expired ({t_lim:.2f}s)")
        prev_handler = signal.signal(signal.SIGALRM, _sig_handler)
        signal.setitimer(signal.ITIMER_REAL, t_lim)
        try:
            out = fn(deadline, *args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if time.perf_counter() > deadline:
                raise TimeoutError(f"Item post-sync wall-clock deadline ({t_lim:.2f}s) exceeded")
            return out
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)

    # Non-POSIX fallback (unit-test only; Stage 1.2 official heldout is Linux-only!)
    box: Dict[str, object] = {}
    def _runner():
        try:
            res = fn(deadline, *args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            box["res"] = res
        except BaseException as exc:
            box["exc"] = exc

    w = threading.Thread(target=_runner, daemon=True)
    w.start()
    w.join(timeout=t_lim)
    if w.is_alive():
        if w.ident is not None:
            try:
                ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(w.ident), ctypes.py_object(TimeoutError)
                )
            except Exception:
                pass
        w.join(timeout=0.5)
        if w.is_alive():
            raise UnstoppedTimeoutWorkerError(
                f"Worker thread still alive after timeout ({t_lim:.2f}s) + 0.5s grace; "
                "halting dispatch to prevent overlapping execution!"
            )
        raise TimeoutError(f"Hard wall-clock watchdog expired ({t_lim:.2f}s)")
    if "exc" in box:
        raise box["exc"]  # type: ignore[misc]
    if time.perf_counter() > deadline:
        raise TimeoutError(f"Item post-sync wall-clock deadline ({t_lim:.2f}s) exceeded")
    return box.get("res")


def _acquire_exclusive_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception as exc:
        fp.close()
        raise RuntimeError(f"Could not acquire exclusive lock {lock_path} (concurrent writer active?): {exc}") from exc
    return fp


def _release_exclusive_lock(fp, lock_path: Optional[Path] = None):
    """Release exclusive OS lock and close fd WITHOUT unlinking `lock_path`!
    Preserving the stable inode eliminates the POSIX flock unlink-and-recreate handoff race
    (where waiter B locks old inode while waiter C creates and locks a new inode at the same path).
    """
    if fp is None:
        return
    try:
        if os.name == "nt":
            import msvcrt
            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        fp.close()
    except Exception:
        pass


class ItemLogger:
    """Crash-safe, exclusively locked, non-destructive per-item JSONL audit log with `--resume` recovery.
      - Acquires an exclusive `.lock` file before reading/writing.
      - Refuses to overwrite existing output or JSONL unless `resume=True` or `allow_overwrite=True`.
      - On `resume=True`: verifies run identity metadata (mode, system, ckpt/code/manifest SHA-256),
        safely truncates any partial trailing JSON line left by a mid-write crash, deduplicates by
        `(run_id, system, task, example_id, turn)`, and appends only new items!
    """
    def __init__(
        self,
        out_json_path: Optional[Path],
        run_id: str = "default",
        system: str = "unknown",
        expected_meta: Optional[Dict] = None,
        resume: bool = False,
        allow_overwrite: bool = False,
    ):
        self.path: Optional[Path] = None
        self.meta_path: Optional[Path] = None
        self.lock_path: Optional[Path] = None
        self._lock_fp = None
        self._fp = None
        self.run_id = str(run_id)
        self.system = str(system)
        self.recovered_partial_tail = False
        self.repaired_missing_newline = False
        self.completed: Dict[Tuple[str, str, str, str, int], Dict] = {}

        if out_json_path is None:
            return

        out_json_path = Path(out_json_path)
        self.path = out_json_path.with_suffix(".items.jsonl")
        self.meta_path = out_json_path.with_suffix(".runmeta.json")
        self.lock_path = out_json_path.with_suffix(".lock")

        # Non-destructive check BEFORE creating or opening any data file!
        if (not resume) and (not allow_overwrite):
            existing = [p for p in (out_json_path, self.path, self.meta_path) if p.exists()]
            if existing:
                raise FileExistsError(
                    f"Refusing to overwrite existing output file(s): {[str(p) for p in existing]}. "
                    "Pass `--resume` to safely resume an interrupted run, or choose a new `--out` path."
                )

        self._lock_fp = _acquire_exclusive_lock(self.lock_path)
        try:
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            if resume:
                # HARD REFUSE orphan `.items.jsonl` without `.runmeta.json`!
                if self.path.exists() and (not self.meta_path.exists()):
                    raise RuntimeError(
                        f"Cannot `--resume`: existing {self.path} has NO identity metadata {self.meta_path}! "
                        "Refusing to adopt unverified legacy records."
                    )
                if self.meta_path.exists() and expected_meta is not None:
                    prev_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                    identity_keys = (
                        "mode", "system", "preregistered_system_key", "ckpt_sha256",
                        "model_identity_sha256", "code_sha256", "release_manifest_sha256",
                        "upstream_ref_sha256", "lineage_manifest_sha256", "metric_package_versions",
                        "per_task", "heldout_split", "single_turn_budget_max", "item_timeout_s", "blind_mode",
                    )
                    for k in identity_keys:
                        if (k in expected_meta or k in prev_meta) and prev_meta.get(k) != expected_meta.get(k):
                            raise RuntimeError(
                                f"Cannot `--resume`: identity metadata mismatch on {k!r}: "
                                f"existing={prev_meta.get(k)!r} vs current={expected_meta.get(k)!r}"
                            )
                    if prev_meta.get("run_id"):
                        self.run_id = str(prev_meta["run_id"])
                elif (not self.path.exists()) and expected_meta is not None:
                    meta_to_write = dict(expected_meta, run_id=self.run_id)
                    atomic_json(self.meta_path, meta_to_write)

                if self.path.exists():
                    valid_end_offset = 0
                    last_ended_nl = True
                    with self.path.open("rb") as rf:
                        while True:
                            pos_before = rf.tell()
                            raw_line = rf.readline()
                            if not raw_line:
                                break
                            stripped = raw_line.strip()
                            if not stripped:
                                valid_end_offset = rf.tell()
                                last_ended_nl = raw_line.endswith(b"\n")
                                continue
                            try:
                                rec = json.loads(stripped.decode("utf-8"))
                            except Exception:
                                rest = rf.read()
                                if rest.strip():
                                    raise RuntimeError(
                                        f"Corrupted non-trailing JSONL line at byte {pos_before} in {self.path}!"
                                    )
                                self.recovered_partial_tail = True
                                break
                            valid_end_offset = rf.tell()
                            last_ended_nl = raw_line.endswith(b"\n")
                            key = self._make_key(
                                rec.get("task", ""),
                                rec.get("example_id", rec.get("item_id", "")),
                                int(rec.get("turn", 0)),
                                run_id=rec.get("run_id", self.run_id),
                                system=rec.get("system", self.system),
                            )
                            if key in self.completed:
                                raise RuntimeError(
                                    f"Duplicate key detected in {self.path} during --resume: {key}"
                                )
                            self.completed[key] = rec
                    if self.recovered_partial_tail:
                        with self.path.open("r+b") as tf:
                            tf.truncate(valid_end_offset)
                            tf.flush()
                            os.fsync(tf.fileno())
                        # Check whether the truncated valid tail ends with newline
                        if valid_end_offset > 0:
                            with self.path.open("rb") as ck:
                                ck.seek(valid_end_offset - 1)
                                last_ended_nl = (ck.read(1) == b"\n")
                    # Repair valid trailing line missing '\n' so next append NEVER glues two JSON objects!
                    if valid_end_offset > 0 and (not last_ended_nl):
                        with self.path.open("ab") as af:
                            af.write(b"\n")
                            af.flush()
                            os.fsync(af.fileno())
                        self.repaired_missing_newline = True
                self._fp = self.path.open("a", encoding="utf-8")
            else:
                if expected_meta is not None:
                    meta_to_write = dict(expected_meta, run_id=self.run_id)
                    atomic_json(self.meta_path, meta_to_write)
                mode = "w" if allow_overwrite else "x"
                self._fp = self.path.open(mode, encoding="utf-8")
        except Exception:
            _release_exclusive_lock(self._lock_fp, self.lock_path)
            self._lock_fp = None
            raise

    def _make_key(
        self, task: str, example_id: str, turn: int = 0,
        run_id: Optional[str] = None, system: Optional[str] = None,
    ) -> Tuple[str, str, str, str, int]:
        return (
            str(self.run_id if run_id is None else run_id),
            str(self.system if system is None else system),
            str(task),
            str(example_id),
            int(turn),
        )

    def get_completed(self, task: str, example_id: str, turn: int = 0) -> Optional[Dict]:
        return self.completed.get(self._make_key(task, example_id, turn))

    def get_completed_verified(
        self, task: str, example_id: str, prompt_sha256: str, turn: int = 0
    ) -> Optional[Dict]:
        """Return completed record ONLY after verifying its stored 64-hex `prompt_sha256` matches!"""
        rec = self.get_completed(task, example_id, turn=turn)
        if rec is None:
            return None
        got = rec.get("prompt_sha256")
        if got != prompt_sha256:
            raise RuntimeError(
                f"Resume prompt_sha256 mismatch on ({task}, {example_id}, turn={turn}): "
                f"stored={got!r} != current={prompt_sha256!r}"
            )
        return rec

    def log(self, rec: Dict):
        if self._fp is None:
            return
        row = dict(rec)
        row.setdefault("run_id", self.run_id)
        row.setdefault("system", self.system)
        if "example_id" not in row and "item_id" in row:
            row["example_id"] = row["item_id"]
        row.setdefault("turn", 0)
        row.setdefault("status", "ok")
        key = self._make_key(row.get("task", ""), row.get("example_id", ""), int(row["turn"]))
        if key in self.completed:
            raise RuntimeError(f"Refusing to write duplicate key into {self.path}: {key}")
        self.completed[key] = row
        self._fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._fp.flush()
        os.fsync(self._fp.fileno())

    def close(self):
        if self._fp is not None:
            try:
                self._fp.flush()
                os.fsync(self._fp.fileno())
            except Exception:
                pass
            self._fp.close()
            self._fp = None
        if self._lock_fp is not None:
            _release_exclusive_lock(self._lock_fp, self.lock_path)
            self._lock_fp = None


def score_vt_metrics(pred: str, gold_vars: Sequence[str]) -> Dict:
    """Both legacy recall AND strict exact-set / F1 (penalizing extra hallucinated variables)."""
    gold_set = set(str(v).strip() for v in gold_vars)
    recall = sum(1 for v in gold_set if v in pred) / float(max(1, len(gold_set)))
    # Extract 3-letter uppercase candidate variable identifiers (excluding literal 'VAR', 'ALL', 'THE', 'AND')
    cands = [w for w in re.findall(r"\b[A-Z]{3}\b", pred) if w not in ("VAR", "ALL", "THE", "AND", "ARE", "NOT")]
    pred_set = set(cands)
    inter = len(pred_set & gold_set)
    prec = inter / float(len(pred_set)) if pred_set else 0.0
    rec_strict = inter / float(len(gold_set)) if gold_set else 0.0
    f1 = (2.0 * prec * rec_strict / (prec + rec_strict)) if (prec + rec_strict) > 0 else 0.0
    return dict(
        recall=recall,
        exact_set=float(pred_set == gold_set),
        f1=f1,
        pred_vars=sorted(pred_set),
    )


def locate_substring_span(tokenizer, p_ids: Sequence[int], needle: str) -> Optional[Tuple[int, int]]:
    pcs = decode_token_pieces_fast(tokenizer, p_ids)
    buf = ""
    tok_ch = []
    for t in range(len(p_ids)):
        tok_ch.append(len(buf))
        buf += pcs[t]
    idx = buf.find(needle)
    if idx < 0:
        return None
    a = int(np.searchsorted(tok_ch, idx, side="right")) - 1
    b = int(np.searchsorted(tok_ch, idx + len(needle), side="left"))
    return (max(0, a), min(len(p_ids), b))


def plan_equal_page_triad(P: int, H_full: int, ev_spans: Sequence[Tuple[int, int]], page_size: int = 64, seed: int = 1000):
    """Build strictly equal-length, disjoint full-page `(oracle_sel, irrel_sel)` from the EXACT routing page grid."""
    grid = build_backwards_pages(P, H_full, page_size=page_size)
    if not grid or not ev_spans:
        return None
    ev_toks = set()
    for a, b in ev_spans:
        for t in range(max(P, a), min(H_full, b)):
            ev_toks.add(t)
    if not ev_toks:
        return None
    ora_pgs = [i for i, (a, b) in enumerate(grid) if any(t in ev_toks for t in range(a, b))]
    if not ora_pgs:
        return None
    ora_set = set(ora_pgs)
    ora_lens = [grid[i][1] - grid[i][0] for i in ora_pgs]
    cand_pgs = [i for i in range(len(grid)) if i not in ora_set and (grid[i][1] - grid[i][0]) == page_size]
    if any(L != page_size for L in ora_lens) or len(cand_pgs) < len(ora_pgs):
        return None
    rng = random.Random(seed)
    irr_pgs = sorted(rng.sample(cand_pgs, len(ora_pgs)))
    ora_sel = [t for i in sorted(ora_pgs) for t in range(grid[i][0], grid[i][1])]
    irr_sel = [t for i in irr_pgs for t in range(grid[i][0], grid[i][1])]
    assert len(ora_sel) == len(irr_sel) and set(ora_sel).isdisjoint(set(irr_sel))
    assert ev_toks.issubset(set(ora_sel)) and ev_toks.isdisjoint(set(irr_sel))
    return dict(oracle=ora_sel, irrel=irr_sel, ev_toks=ev_toks)


def select_oracle_pages_for_spans(P: int, H_full: int, ev_spans: Sequence[Tuple[int, int]], page_size: int = 64) -> List[int]:
    """Return the sorted archive token indices of all routing-grid pages overlapping `ev_spans`."""
    grid = build_backwards_pages(P, H_full, page_size=page_size)
    ev_toks: Set[int] = set()
    for a, b in ev_spans:
        for t in range(max(P, a), min(H_full, b)):
            ev_toks.add(t)
    if not grid or not ev_toks:
        return []
    ora_pgs = [i for i, (a, b) in enumerate(grid) if any(t in ev_toks for t in range(a, b))]
    return [t for i in sorted(ora_pgs) for t in range(grid[i][0], grid[i][1])]


def select_bm25_pages(
    tokenizer, p_ids: Sequence[int], query_text: str, P: int, H_full: int, budget_toks: int, page_size: int = 64
) -> List[int]:
    """Equal-budget lexical BM25 page retrieval over the EXACT same 64-token archive page grid."""
    if budget_toks <= 0 or H_full <= P:
        return []
    grid = build_backwards_pages(P, H_full, page_size=page_size)
    if not grid:
        return []
    stop = {"the", "a", "an", "of", "in", "to", "for", "is", "are", "was", "were", "and", "or", "what", "on", "at", "by", "from", "with", "that", "this"}
    q_terms = [w for w in re.findall(r"[a-z0-9]+", query_text.lower()) if len(w) >= 2 and w not in stop]
    if not q_terms:
        q_terms = re.findall(r"[a-z0-9]+", query_text.lower())
    pcs = decode_token_pieces_fast(tokenizer, p_ids)
    page_tfs: List[Counter] = []
    page_lens: List[int] = []
    df: Counter = Counter()
    for a, b in grid:
        txt = "".join(pcs[a:b]).lower()
        words = re.findall(r"[a-z0-9]+", txt)
        c = Counter(words)
        page_tfs.append(c)
        page_lens.append(max(1, len(words)))
        for w in set(c.keys()):
            df[w] += 1
    N = len(grid)
    avgdl = sum(page_lens) / float(max(1, N))
    k1, b_bm = 1.5, 0.75
    scored = []
    for i, (a, b) in enumerate(grid):
        tf = page_tfs[i]
        dl = page_lens[i]
        sc = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f > 0:
                idf = math.log(1.0 + (N - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b_bm + b_bm * dl / max(1.0, avgdl)))
        scored.append((sc, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_toks: List[int] = []
    for _, pi in scored:
        a, b = grid[pi]
        if len(chosen_toks) + (b - a) <= budget_toks or not chosen_toks:
            take = min(b - a, budget_toks - len(chosen_toks))
            chosen_toks.extend(range(a, a + take))
        if len(chosen_toks) >= budget_toks:
            break
    return sorted(chosen_toks)


def select_random_pages(P: int, H_full: int, budget_toks: int, page_size: int = 64, seed: int = 42) -> List[int]:
    if budget_toks <= 0 or H_full <= P:
        return []
    grid = build_backwards_pages(P, H_full, page_size=page_size)
    if not grid:
        return []
    rng = random.Random(seed)
    order = list(range(len(grid)))
    rng.shuffle(order)
    chosen: List[int] = []
    for pi in order:
        a, b = grid[pi]
        take = min(b - a, budget_toks - len(chosen))
        if take > 0:
            chosen.extend(range(a, a + take))
        if len(chosen) >= budget_toks:
            break
    return sorted(chosen)


def _try_load_code10_harness():
    """Optionally load the audited `code_10` (10 repos / 66 isolated unit tests) harness if present."""
    search_dirs = [
        Path(__file__).resolve().parent.parent,
        Path("/root/autodl-tmp/dlcm"),
        Path(r"E:\dlcm-research-20261116\runs"),
    ]
    for d in search_dirs:
        if (d / "eval_oracle_readback_gate_7b.py").exists() and (d / "eval_commercial_sim_7b.py").exists():
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
            try:
                import eval_oracle_readback_gate_7b as gate0
                import eval_commercial_sim_7b as sim
                return gate0, sim
            except Exception:
                continue
    return None, None


def _l1_session_metrics_dict(sess: PCCML1Session, warm_n: int) -> Dict:
    ts = sess.telemetry_summary()
    return dict(
        zero_delta_hits=f"{ts['warm_zero_delta_hits']}/{warm_n}",
        compactions=int(ts["compactions"]),
        warm_desired_toks=int(ts["warm_desired_toks"]),
        warm_true_hit_toks=int(ts["warm_true_hit_toks"]),
        warm_dropped_small_toks=int(ts["warm_dropped_small_toks"]),
        warm_dropped_cap_toks=int(ts["warm_dropped_cap_toks"]),
        warm_delta_toks_fetched=int(ts["warm_delta_toks_fetched"]),
        mean_warm_delta_toks=round(ts["warm_delta_toks_fetched"] / max(1, warm_n), 1),
        true_l1_hit_pct=ts["true_l1_hit_pct"],  # None (N/A) when warm_desired_toks == 0!
        warm_compaction_triggers=int(ts["warm_compaction_triggers"]),
        warm_compaction_desired_toks=int(ts["warm_compaction_desired_toks"]),
        compaction_rebuild_sel_toks=int(ts["compaction_rebuild_sel_toks"]),
        h2d_bytes_cold=int(ts["h2d_bytes_cold"]),
        h2d_bytes_delta=int(ts["h2d_bytes_delta"]),
        h2d_bytes_compaction=int(ts["h2d_bytes_compaction"]),
        h2d_bytes_total=int(ts["h2d_bytes_total"]),
        d2h_bytes_sidecar=int(ts["d2h_bytes_sidecar"]),
        trunk_prefix_hit_pct=round(
            100.0 * ts["trunk_reused_toks"] / max(1, ts["trunk_reused_toks"] + ts["trunk_computed_toks"]), 1
        ),
    )


def _format_lb_item(tokenizer, task: str, tmpl: str, max_ctx: int, it: Dict) -> Tuple[List[int], int, int, bool]:
    """Exact upstream THUDM/LongBench `pred.py` formatting: truncate BEFORE chat wrapping,
    raw completion for `trec`/`triviaqa`/`samsum`/`lsht`/`lcc`/`repobench-p`!
    """
    p_ids, raw_len, trunc = format_lb_prompt_upstream(tokenizer, task, tmpl, it, max_ctx=max_ctx)
    pt = 16 if (task in LB_RAW_PROMPT_TASKS) else find_prefix_sink_tokens(p_ids, tokenizer)
    return p_ids, pt, raw_len, trunc


# ==================== 1. MODE: DEV 6-TASK + TRIADS + CHITCHAT + MT L1 HIT ====================
def run_dev_eval(
    lm, pool, router, cfg: PCCMConfig, tokenizer, paths: Dict[str, Path],
    selector: str = "hier_merge_z", gate_off: bool = False, fixed_budget: Optional[int] = None,
    session_mode: str = "l1", run_triad: bool = True, item_log: Optional[ItemLogger] = None,
) -> Dict:
    base = lm.get_base_model()
    core = base.model
    dec_layers = extract_dec_layers(core)
    eos_ids = get_eos_ids(tokenizer)
    bg_dev = build_dev_prose_pool(paths["longbench_dir"], tokenizer)
    res: Dict = dict(
        selector=selector, gate_off=gate_off, fixed_budget=fixed_budget, session_mode=session_mode,
        metrics_protocol="official_thudm_longbench_aligned",
    )

    def _run_single(p_ids, pt, max_new, override_sel=None, pos_ref_sel=None):
        st, tp = timed_call(
            prefill_pccm_single_turn, lm, pool, router, p_ids, pt, cfg=cfg,
            tokenizer=tokenizer, selector=selector, gate_off=gate_off, fixed_budget=fixed_budget,
            override_sel=override_sel, position_reference_sel=pos_ref_sel,
        )
        sel = list(st["sel"])
        diag = dict(st["diag"])
        toks, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=max_new)
        del st
        torch.cuda.empty_cache()
        gen = toks[0]
        stop_reason = "eos" if (gen and gen[-1] in eos_ids) else ("max_new" if len(gen) >= max_new else "eos")
        return gen, sel, diag, tp, td, stop_reason

    # 1) MK-NIAH-8K (12) + Paired Triad
    niah_items = build_mk_niah_suite(tokenizer, bg_dev, target_len=7800, n_items=12)
    hits, cov_hits, sels, prs, skips, tp_tot, td_tot = 0, 0, [], [], 0, 0.0, 0.0
    ora_h, irr_h, nr_h, paired_n = 0, 0, 0, 0
    for idx, it in enumerate(niah_items):
        p_ids, gold = it["prompt_ids"], str(it["answer"])
        pt = find_prefix_sink_tokens(p_ids, tokenizer)
        P, _, H_full = compute_pccm_split(len(p_ids), pt, cfg.tail_len, cfg.ratio)
        toks, sel, diag, tp, td, sr = _run_single(p_ids, pt, 32)
        pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
        sc = float(gold in pred)
        hits += int(sc)
        sels.append(len(sel)); prs.append(float(diag.get("p_read", 1.0)))
        skips += int(bool(diag.get("skipped_p2", False)))
        tp_tot += tp; td_tot += td
        gsp = locate_substring_span(tokenizer, p_ids, gold)
        cov_ok = False
        triad_outputs = None
        if gsp is not None:
            g_set = set(range(max(P, gsp[0]), min(H_full, gsp[1])))
            cov_ok = bool(g_set) and g_set.issubset(set(sel))
            cov_hits += int(cov_ok)
            if run_triad:
                pair = plan_equal_page_triad(P, H_full, [gsp], page_size=cfg.page_size, seed=1000 + idx)
                if pair is not None:
                    paired_n += 1
                    t_o, _, _, _, _, _ = _run_single(p_ids, pt, 32, override_sel=pair["oracle"])
                    t_i, _, _, _, _, _ = _run_single(p_ids, pt, 32, override_sel=pair["irrel"], pos_ref_sel=pair["oracle"])
                    t_n, _, _, _, _, _ = _run_single(p_ids, pt, 32, override_sel=[])
                    p_o = tokenizer.decode(t_o, skip_special_tokens=True)
                    p_i = tokenizer.decode(t_i, skip_special_tokens=True)
                    p_n = tokenizer.decode(t_n, skip_special_tokens=True)
                    ora_h += int(gold in p_o)
                    irr_h += int(gold in p_i)
                    nr_h += int(gold in p_n)
                    triad_outputs = dict(
                        oracle_sel_len=len(pair["oracle"]),
                        irrel_sel_len=len(pair["irrel"]),
                        oracle_raw_pred=p_o,
                        irrel_raw_pred=p_i,
                        noread_raw_pred=p_n,
                        oracle_strict=score_mk_niah_strict(p_o, gold),
                        irrel_strict=score_mk_niah_strict(p_i, gold),
                        noread_strict=score_mk_niah_strict(p_n, gold),
                    )
        mk_st = score_mk_niah_strict(pred, gold)
        if item_log is not None:
            item_log.log(dict(
                task="mk_niah_8k", example_id=it["id"], item_id=it["id"],
                prompt_sha256=prompt_sha256_hex(p_ids),
                prompt_len=len(p_ids), gen_toks=len(toks), stop_reason=sr,
                raw_pred=tokenizer.decode(toks, skip_special_tokens=True),
                pred=pred, gold=gold, score=sc,
                unique_num_exact=mk_st["unique_num_exact"], strict_format=mk_st["strict_format"],
                cov_full=cov_ok,
                sel_len=len(sel), p_read=diag.get("p_read"), skipped_p2=bool(diag.get("skipped_p2", False)),
                triad_outputs=triad_outputs,
                prefill_s=round(tp, 4), decode_s=round(td, 4),
            ))
    res["mk_niah_8k"] = dict(
        hits=hits, total=12, cov_full=cov_hits, mean_sel=round(mean_safe(sels), 1),
        mean_p_read=round(mean_safe(prs), 3), skip_p2=skips,
        prefill_s=round(tp_tot, 2), decode_s=round(td_tot, 2),
        triad=dict(paired=paired_n, oracle=ora_h, irrel=irr_h, noread=nr_h) if run_triad else None,
    )
    print(f"  [Dev 1/6] MK-NIAH-8K : {hits}/12 (cov={cov_hits}/12, sel={mean_safe(sels):.1f}, p_read={mean_safe(prs):.3f})"
          + (f" | triad({paired_n}): ora={ora_h} irr={irr_h} nr={nr_h}" if run_triad else ""), flush=True)

    # 2) multi_news (10, official max_new=512, rouge.Rouge)
    mn_spec = [s for s in LB_16_SPECS if s[0] == "multi_news"][0]
    mn_items = stream_subsample_jsonl(paths["longbench_dir"] / "multi_news.jsonl", 10)
    scs, sels, prs, tp_tot, td_tot = [], [], [], 0.0, 0.0
    for ii, it in enumerate(mn_items):
        p_ids, pt, raw_l, trunc = _format_lb_item(tokenizer, "multi_news", mn_spec[6], mn_spec[4], it)
        toks, sel, diag, tp, td, sr = _run_single(p_ids, pt, mn_spec[3])
        pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
        sc = score_lb_metric(mn_spec[5], pred, it["answers"], task="multi_news")
        scs.append(sc); sels.append(len(sel)); prs.append(float(diag.get("p_read", 1.0))); tp_tot += tp; td_tot += td
        if item_log is not None:
            item_log.log(dict(
                task="multi_news", item_id=f"multi_news_{ii}", prompt_sha256=prompt_hash16(p_ids),
                raw_len=raw_l, prompt_len=len(p_ids), truncated=trunc, gen_toks=len(toks), stop_reason=sr,
                pred=pred, gold=it["answers"], score=round(sc, 6), sel_len=len(sel),
                p_read=diag.get("p_read"), prefill_s=round(tp, 4), decode_s=round(td, 4),
            ))
    res["multi_news"] = dict(
        score=round(100.0 * mean_safe(scs), 2), mean_sel=round(mean_safe(sels), 1),
        mean_p_read=round(mean_safe(prs), 3), prefill_s=round(tp_tot, 2), decode_s=round(td_tot, 2),
    )
    print(f"  [Dev 2/6] multi_news : {res['multi_news']['score']:.2f}% (sel={mean_safe(sels):.1f}, p_read={mean_safe(prs):.3f})", flush=True)

    # 3) trec (20, raw completion + official first-line scoring)
    trec_spec = [s for s in LB_16_SPECS if s[0] == "trec"][0]
    trec_items = stream_subsample_jsonl(paths["longbench_dir"] / "trec.jsonl", 20)
    scs, sels, prs, skips, tp_tot, td_tot = [], [], [], 0, 0.0, 0.0
    for ii, it in enumerate(trec_items):
        p_ids, pt, raw_l, trunc = _format_lb_item(tokenizer, "trec", trec_spec[6], trec_spec[4], it)
        toks, sel, diag, tp, td, sr = _run_single(p_ids, pt, trec_spec[3])
        pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
        sc = score_lb_metric(trec_spec[5], pred, it["answers"], it.get("all_classes"), task="trec")
        scs.append(sc); sels.append(len(sel)); prs.append(float(diag.get("p_read", 1.0)))
        skips += int(bool(diag.get("skipped_p2", False))); tp_tot += tp; td_tot += td
        if item_log is not None:
            item_log.log(dict(
                task="trec", item_id=f"trec_{ii}", prompt_sha256=prompt_hash16(p_ids),
                raw_len=raw_l, prompt_len=len(p_ids), truncated=trunc, gen_toks=len(toks), stop_reason=sr,
                pred=pred, gold=it["answers"], score=round(sc, 6), sel_len=len(sel),
                p_read=diag.get("p_read"), skipped_p2=bool(diag.get("skipped_p2", False)),
                prefill_s=round(tp, 4), decode_s=round(td, 4),
            ))
    res["trec_raw"] = dict(
        score=round(100.0 * mean_safe(scs), 2), mean_sel=round(mean_safe(sels), 1),
        mean_p_read=round(mean_safe(prs), 3), skip_p2=skips, prefill_s=round(tp_tot, 2), decode_s=round(td_tot, 2),
    )
    print(f"  [Dev 3/6] trec_raw   : {res['trec_raw']['score']:.2f}% (sel={mean_safe(sels):.1f}, p_read={mean_safe(prs):.3f}, skip={skips})", flush=True)

    # 4) passage_retrieval_en (20, official all-number hit-fraction scoring)
    pr_spec = [s for s in LB_16_SPECS if s[0] == "passage_retrieval_en"][0]
    pr_items = stream_subsample_jsonl(paths["longbench_dir"] / "passage_retrieval_en.jsonl", 20)
    scs, sels, prs, skips, tp_tot, td_tot = [], [], [], 0, 0.0, 0.0
    for ii, it in enumerate(pr_items):
        p_ids, pt, raw_l, trunc = _format_lb_item(tokenizer, "passage_retrieval_en", pr_spec[6], pr_spec[4], it)
        toks, sel, diag, tp, td, sr = _run_single(p_ids, pt, pr_spec[3])
        pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
        sc = score_lb_metric(pr_spec[5], pred, it["answers"], task="passage_retrieval_en")
        scs.append(sc); sels.append(len(sel)); prs.append(float(diag.get("p_read", 1.0)))
        skips += int(bool(diag.get("skipped_p2", False))); tp_tot += tp; td_tot += td
        if item_log is not None:
            item_log.log(dict(
                task="passage_retrieval_en", item_id=f"passage_en_{ii}", prompt_sha256=prompt_hash16(p_ids),
                raw_len=raw_l, prompt_len=len(p_ids), truncated=trunc, gen_toks=len(toks), stop_reason=sr,
                pred=pred, gold=it["answers"], score=round(sc, 6), sel_len=len(sel),
                p_read=diag.get("p_read"), skipped_p2=bool(diag.get("skipped_p2", False)),
                prefill_s=round(tp, 4), decode_s=round(td, 4),
            ))
    res["passage_en"] = dict(
        score=round(100.0 * mean_safe(scs), 2), mean_sel=round(mean_safe(sels), 1),
        mean_p_read=round(mean_safe(prs), 3), skip_p2=skips, prefill_s=round(tp_tot, 2), decode_s=round(td_tot, 2),
    )
    print(f"  [Dev 4/6] passage_en : {res['passage_en']['score']:.2f}% (sel={mean_safe(sels):.1f}, p_read={mean_safe(prs):.3f}, skip={skips})", flush=True)

    # 5) code_10 (10 repos / 66 isolated unit tests)
    gate0, sim = _try_load_code10_harness()
    if gate0 is not None and sim is not None:
        code_cases = gate0.build_all_10_gate_cases()
        filler_pool = sim.load_realistic_filler_modules(max_files=60)
        c_pass, u_pass, u_tot = 0, 0, 0
        sels, prs, skips, tp_tot, td_tot = [], [], 0, 0.0, 0.0
        per_case = []
        for ci, c in enumerate(code_cases):
            pids, _ = sim.assemble_repo_prompt(
                tokenizer, filler_pool, c["injected_files"], min(c["target_tokens"], 10500),
                c["prompt_header"], c["prompt_footer"], seed_offset=ci * 7, auth_files=c["oracle_files"],
            )
            pt = find_prefix_sink_tokens(pids, tokenizer)
            toks, sel, diag, tp, td, sr = _run_single(pids, pt, 512)
            txt = tokenizer.decode(toks, skip_special_tokens=True)
            code_str = sim.extract_python_code(txt, c["fn_name"])
            ut_ok, ut_n, _ = gate0.run_unit_tests_isolated(c, code_str, per_test_timeout=1.5, proc_timeout=12.0)
            c_ok = int(ut_ok == ut_n and ut_n > 0)
            c_pass += c_ok; u_pass += int(ut_ok); u_tot += int(ut_n)
            sels.append(len(sel)); prs.append(float(diag.get("p_read", 1.0)))
            skips += int(bool(diag.get("skipped_p2", False))); tp_tot += tp; td_tot += td
            per_case.append(dict(case=c["fn_name"], ok=int(ut_ok), total=int(ut_n), passed=bool(c_ok), sel=len(sel)))
            if item_log is not None:
                item_log.log(dict(
                    task="code_10", item_id=c["fn_name"], prompt_sha256=prompt_hash16(pids),
                    prompt_len=len(pids), gen_toks=len(toks), stop_reason=sr,
                    pred=code_str, score=round(ut_ok / float(max(1, ut_n)), 4),
                    tests_ok=int(ut_ok), tests_total=int(ut_n), case_passed=bool(c_ok),
                    sel_len=len(sel), p_read=diag.get("p_read"), prefill_s=round(tp, 4), decode_s=round(td, 4),
                ))
        res["code_10"] = dict(
            cases_passed=c_pass, cases_total=len(code_cases),
            tests_passed=u_pass, tests_total=u_tot,
            per_case=per_case,
            mean_sel=round(mean_safe(sels), 1), mean_p_read=round(mean_safe(prs), 3),
            skip_p2=skips, prefill_s=round(tp_tot, 2), decode_s=round(td_tot, 2),
        )
        print(f"  [Dev 5/6] code_10    : {c_pass}/10 ({u_pass}/{u_tot} tests, sel={mean_safe(sels):.1f}, p_read={mean_safe(prs):.3f})", flush=True)
    else:
        res["code_10"] = None
        print("  [Dev 5/6] code_10    : skipped (code harness not found)", flush=True)

    # 6) MT-8K (3x6) & MT-20K-Dev (3x6) via PCCML1Session (or PCCMRecomputeSession for no-L1)
    def _eval_mt(sessions, max_init_tok, tag, task_key):
        ok_tot, per_turn, sess_scores = 0, [0] * 6, []
        cold_s, warm_s, dec_s, warm_n = 0.0, 0.0, 0.0, 0
        zero_hits, comp_cnt = 0, 0
        des_t, thit_t, dsm_t, dcap_t, dfet_t, tr_r, tr_c = 0, 0, 0, 0, 0, 0, 0
        for si, sess_spec in enumerate(sessions):
            full_ids, sess, prev_rl, s_ok = [], None, 0, 0
            for ti, (u_msg, truth) in enumerate(sess_spec["turns"]):
                if ti == 0:
                    full_ids = format_chat_ids(tokenizer, u_msg, max_tokens=max_init_tok)
                    P0 = find_prefix_sink_tokens(full_ids, tokenizer)
                    if session_mode == "l1":
                        sess = PCCML1Session(
                            lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
                            selector=selector, gate_off=gate_off, fixed_budget=fixed_budget,
                        )
                    else:
                        sess = PCCMRecomputeSession(
                            lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
                            selector=selector, gate_off=gate_off, fixed_budget=fixed_budget,
                        )
                else:
                    full_ids.extend(format_followup_turn_ids(tokenizer, u_msg))
                if session_mode == "l1":
                    st, tp = timed_call(sess.prepare_turn, full_ids, prev_reply_len=prev_rl)
                else:
                    st, tp = timed_call(sess.prepare_turn, full_ids)
                toks_b, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=180)
                toks = toks_b[0]
                if ti == 0:
                    cold_s += tp
                else:
                    warm_s += tp; warm_n += 1
                dec_s += td
                raw_len_toks = len(toks)
                if toks and toks[-1] in eos_ids:
                    toks = toks[:-1]
                txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
                pred = extract_final_number(txt)
                ok = (pred is not None and abs(pred - truth) < 1e-2)
                ok_tot += int(ok); s_ok += int(ok); per_turn[ti] += int(ok)
                if item_log is not None:
                    item_log.log(dict(
                        task=task_key, item_id=f"{sess_spec['id']}_t{ti}", prompt_len=len(full_ids),
                        gen_toks=raw_len_toks, pred_num=pred, gold_num=truth, score=float(ok),
                        pred=txt, sel_len=len(st["sel"]), diag=st["diag"],
                        prefill_s=round(tp, 4), decode_s=round(td, 4),
                    ))
                full_ids.extend(toks)
                prev_rl = len(toks)
                del st; torch.cuda.empty_cache()
            sess_scores.append(s_ok)
            if session_mode == "l1":
                ts = sess.telemetry_summary()
                zero_hits += ts["warm_zero_delta_hits"]
                comp_cnt += ts["compactions"]
                des_t += ts["warm_desired_toks"]
                thit_t += ts["warm_true_hit_toks"]
                dsm_t += ts["warm_dropped_small_toks"]
                dcap_t += ts["warm_dropped_cap_toks"]
                dfet_t += ts["warm_delta_toks_fetched"]
                tr_r += ts["trunk_reused_toks"]
                tr_c += ts["trunk_computed_toks"]
            del sess; gc.collect(); torch.cuda.empty_cache()
        rec = dict(
            score=ok_tot, total=len(sessions) * 6, per_turn=per_turn, session_scores=sess_scores,
            cold_ttft_s=round(cold_s / max(1, len(sessions)), 3),
            warm_ttft_s=round(warm_s / max(1, warm_n), 3),
            total_pref_s=round(cold_s + warm_s, 2),
            total_dec_s=round(dec_s, 2),
        )
        if session_mode == "l1":
            assert thit_t + dsm_t + dcap_t + dfet_t == des_t
            rec.update(dict(
                zero_delta_hits=f"{zero_hits}/{warm_n}",
                compactions=comp_cnt,
                warm_desired_toks=des_t,
                warm_true_hit_toks=thit_t,
                warm_dropped_small_toks=dsm_t,
                warm_dropped_cap_toks=dcap_t,
                warm_delta_toks_fetched=dfet_t,
                mean_warm_delta_toks=round(dfet_t / max(1, warm_n), 1),
                true_l1_hit_pct=(round(100.0 * thit_t / float(des_t), 1) if des_t > 0 else None),
                trunk_prefix_hit_pct=round(100.0 * tr_r / max(1, tr_r + tr_c), 1),
            ))
        print(f"  [Dev {tag:10s}] {rec['score']}/{rec['total']} {per_turn} (sess={sess_scores}) | cold={rec['cold_ttft_s']:.3f}s "
              f"| warm={rec['warm_ttft_s']:.3f}s"
              + (f" | zeroDelta={rec['zero_delta_hits']} | true_L1_hit={rec['true_l1_hit_pct']}% (hit={thit_t}/des={des_t}, fet={dfet_t}, d_sm={dsm_t}, d_cap={dcap_t}) | comp={comp_cnt}" if session_mode == "l1" else ""),
              flush=True)
        return rec

    sess_8k = build_multiturn_sessions(tokenizer, bg_dev, n_sessions=3, doc_len=7600, seed=DEV_SEED + 202, code_prefix="POL")
    res["mt_8k"] = _eval_mt(sess_8k, 11000, "6/6 MT-8K", "mt_8k")
    sess_20k_dev = build_multiturn_sessions(tokenizer, bg_dev, n_sessions=3, doc_len=19200, seed=7777, code_prefix="DEV20")
    res["mt_20k_dev7777"] = _eval_mt(sess_20k_dev, 22000, "MT-20K-Dev", "mt_20k_dev7777")

    # 7) Chitchat 8K / 16K / 30K Zero-Read Gate Check
    cc_cases = build_chitchat_probe_cases(tokenizer, bg_dev)
    cc_ok, cc_skips, cc_rows = 0, 0, []
    for c in cc_cases:
        pt = find_prefix_sink_tokens(c["prompt_ids"], tokenizer)
        toks, sel, diag, tp, td, sr = _run_single(c["prompt_ids"], pt, 32)
        pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
        ok = c["gold"].lower() in pred.lower()
        sk = bool(diag.get("skipped_p2", False)) and len(sel) == 0
        cc_ok += int(ok); cc_skips += int(sk)
        cc_rows.append(dict(id=c["id"], ok=ok, skipped=sk, sel=len(sel), p_read=diag.get("p_read"), pref_s=round(tp, 3)))
        if item_log is not None:
            item_log.log(dict(
                task="chitchat_8k_30k", item_id=c["id"], prompt_len=len(c["prompt_ids"]),
                gen_toks=len(toks), stop_reason=sr, pred=pred, gold=c["gold"], score=float(ok),
                sel_len=len(sel), p_read=diag.get("p_read"), skipped_p2=sk,
                prefill_s=round(tp, 4), decode_s=round(td, 4),
            ))
    res["chitchat_8k_30k"] = dict(acc=f"{cc_ok}/{len(cc_cases)}", skips=f"{cc_skips}/{len(cc_cases)}", rows=cc_rows)
    print(f"  [Dev Chitchat] acc={cc_ok}/{len(cc_cases)} | zero_read_skips={cc_skips}/{len(cc_cases)}", flush=True)
    return res


def run_dev_baseline_eval(
    lm_or_base, tokenizer, paths: Dict[str, Path], system: str = "native_gpu",
    item_log: Optional[ItemLogger] = None,
) -> Dict:
    """Identical Dev suite (INCLUDING `code_10`!) for fair baselines with adapter safely disabled."""
    base_lm = lm_or_base.get_base_model() if hasattr(lm_or_base, "get_base_model") else lm_or_base
    eos_ids = get_eos_ids(tokenizer)
    bg_dev = build_dev_prose_pool(paths["longbench_dir"], tokenizer)
    res: Dict = dict(system=system, metrics_protocol="official_thudm_longbench_aligned")

    def _make_sess():
        if system == "native_gpu":
            return NativeGPUPrefixSession(base_lm)
        if system == "snapkv_2560":
            return SnapKVSession(base_lm, kv_budget=2560)
        if system == "quest_40p":
            return QuestSession(base_lm, page_size=32, topk_pages=40, local_win=512)
        raise ValueError(f"Unknown baseline system={system}")

    ctx_mgr = lm_or_base.disable_adapter() if hasattr(lm_or_base, "disable_adapter") else torch.no_grad()
    with ctx_mgr:
        def _run_single(p_ids, max_new):
            s = _make_sess()
            lg, tp = timed_call(s.prefill_delta, p_ids)
            toks, td = timed_call(s.decode, lg, eos_ids, max_new_tokens=max_new, update_cache=False)
            del s, lg; torch.cuda.empty_cache()
            sr = "max_new" if len(toks) >= max_new else "eos"
            return toks, tp, td, sr

        # 1) MK-NIAH-8K (12)
        niah_items = build_mk_niah_suite(tokenizer, bg_dev, target_len=7800, n_items=12)
        hits, tp_t, td_t = 0, 0.0, 0.0
        for it in niah_items:
            toks, tp, td, sr = _run_single(it["prompt_ids"], 32)
            pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
            sc = float(str(it["answer"]) in pred)
            hits += int(sc); tp_t += tp; td_t += td
            if item_log is not None:
                item_log.log(dict(task="mk_niah_8k", example_id=it["id"], item_id=it["id"],
                                  prompt_sha256=prompt_sha256_hex(it["prompt_ids"]),
                                  prompt_len=len(it["prompt_ids"]),
                                  gen_toks=len(toks), stop_reason=sr,
                                  raw_pred=tokenizer.decode(toks, skip_special_tokens=True),
                                  pred=pred, gold=it["answer"],
                                  score=sc, prefill_s=round(tp, 4), decode_s=round(td, 4)))
        res["mk_niah_8k"] = dict(hits=hits, total=12, prefill_s=round(tp_t, 2), decode_s=round(td_t, 2))
        print(f"  [Base {system:11s} 1/6] MK-NIAH-8K : {hits}/12 (pref={tp_t:.1f}s)", flush=True)

        # 2) multi_news (10, official max_new=512, rouge.Rouge)
        mn_spec = [s for s in LB_16_SPECS if s[0] == "multi_news"][0]
        scs, tp_t, td_t = [], 0.0, 0.0
        for ii, it in enumerate(stream_subsample_jsonl(paths["longbench_dir"] / "multi_news.jsonl", 10)):
            p_ids, _, raw_l, trunc = _format_lb_item(tokenizer, "multi_news", mn_spec[6], mn_spec[4], it)
            toks, tp, td, sr = _run_single(p_ids, mn_spec[3])
            raw_p = tokenizer.decode(toks, skip_special_tokens=True)
            sc = score_lb_metric(mn_spec[5], raw_p, it["answers"], task="multi_news")
            scs.append(sc); tp_t += tp; td_t += td
            if item_log is not None:
                item_log.log(dict(task="multi_news", example_id=str(it.get("_id", f"multi_news_{ii}")), item_id=f"multi_news_{ii}",
                                  prompt_sha256=prompt_sha256_hex(p_ids), raw_len=raw_l, prompt_len=len(p_ids),
                                  truncated=trunc, gen_toks=len(toks), stop_reason=sr, raw_pred=raw_p, pred=raw_p.strip(),
                                  gold=it["answers"], all_classes=it.get("all_classes"), score=round(sc, 6), prefill_s=round(tp, 4), decode_s=round(td, 4)))
        res["multi_news"] = dict(score=round(100.0 * mean_safe(scs), 2), prefill_s=round(tp_t, 2), decode_s=round(td_t, 2))
        print(f"  [Base {system:11s} 2/6] multi_news : {res['multi_news']['score']:.2f}%", flush=True)

        # 3) trec (20, raw completion + official first-line)
        trec_spec = [s for s in LB_16_SPECS if s[0] == "trec"][0]
        scs, tp_t, td_t = [], 0.0, 0.0
        for ii, it in enumerate(stream_subsample_jsonl(paths["longbench_dir"] / "trec.jsonl", 20)):
            p_ids, _, raw_l, trunc = _format_lb_item(tokenizer, "trec", trec_spec[6], trec_spec[4], it)
            toks, tp, td, sr = _run_single(p_ids, trec_spec[3])
            raw_p = tokenizer.decode(toks, skip_special_tokens=True)
            sc = score_lb_metric(trec_spec[5], raw_p, it["answers"], it.get("all_classes"), task="trec")
            scs.append(sc); tp_t += tp; td_t += td
            if item_log is not None:
                item_log.log(dict(task="trec", example_id=str(it.get("_id", f"trec_{ii}")), item_id=f"trec_{ii}",
                                  prompt_sha256=prompt_sha256_hex(p_ids), raw_len=raw_l, prompt_len=len(p_ids),
                                  truncated=trunc, gen_toks=len(toks), stop_reason=sr, raw_pred=raw_p, pred=raw_p.strip(),
                                  gold=it["answers"], all_classes=it.get("all_classes"), score=round(sc, 6), prefill_s=round(tp, 4), decode_s=round(td, 4)))
        res["trec_raw"] = dict(score=round(100.0 * mean_safe(scs), 2), prefill_s=round(tp_t, 2), decode_s=round(td_t, 2))
        print(f"  [Base {system:11s} 3/6] trec_raw   : {res['trec_raw']['score']:.2f}%", flush=True)

        # 4) passage_retrieval_en (20, official all-number hit fraction)
        pr_spec = [s for s in LB_16_SPECS if s[0] == "passage_retrieval_en"][0]
        scs, tp_t, td_t = [], 0.0, 0.0
        for ii, it in enumerate(stream_subsample_jsonl(paths["longbench_dir"] / "passage_retrieval_en.jsonl", 20)):
            p_ids, _, raw_l, trunc = _format_lb_item(tokenizer, "passage_retrieval_en", pr_spec[6], pr_spec[4], it)
            toks, tp, td, sr = _run_single(p_ids, pr_spec[3])
            raw_p = tokenizer.decode(toks, skip_special_tokens=True)
            sc = score_lb_metric(pr_spec[5], raw_p, it["answers"], task="passage_retrieval_en")
            scs.append(sc); tp_t += tp; td_t += td
            if item_log is not None:
                item_log.log(dict(task="passage_retrieval_en", example_id=str(it.get("_id", f"passage_en_{ii}")), item_id=f"passage_en_{ii}",
                                  prompt_sha256=prompt_sha256_hex(p_ids), raw_len=raw_l, prompt_len=len(p_ids),
                                  truncated=trunc, gen_toks=len(toks), stop_reason=sr, raw_pred=raw_p, pred=raw_p.strip(),
                                  gold=it["answers"], all_classes=it.get("all_classes"), score=round(sc, 6), prefill_s=round(tp, 4), decode_s=round(td, 4)))
        res["passage_en"] = dict(score=round(100.0 * mean_safe(scs), 2), prefill_s=round(tp_t, 2), decode_s=round(td_t, 2))
        print(f"  [Base {system:11s} 4/6] passage_en : {res['passage_en']['score']:.2f}%", flush=True)

        # 5) code_10 (10 repos / 66 isolated unit tests — now included in ALL baselines!)
        gate0, sim = _try_load_code10_harness()
        if gate0 is not None and sim is not None:
            code_cases = gate0.build_all_10_gate_cases()
            filler_pool = sim.load_realistic_filler_modules(max_files=60)
            c_pass, u_pass, u_tot, tp_t, td_t = 0, 0, 0, 0.0, 0.0
            per_case = []
            for ci, c in enumerate(code_cases):
                pids, _ = sim.assemble_repo_prompt(
                    tokenizer, filler_pool, c["injected_files"], min(c["target_tokens"], 10500),
                    c["prompt_header"], c["prompt_footer"], seed_offset=ci * 7, auth_files=c["oracle_files"],
                )
                toks, tp, td, sr = _run_single(pids, 512)
                txt = tokenizer.decode(toks, skip_special_tokens=True)
                code_str = sim.extract_python_code(txt, c["fn_name"])
                ut_ok, ut_n, _ = gate0.run_unit_tests_isolated(c, code_str, per_test_timeout=1.5, proc_timeout=12.0)
                c_ok = int(ut_ok == ut_n and ut_n > 0)
                c_pass += c_ok; u_pass += int(ut_ok); u_tot += int(ut_n); tp_t += tp; td_t += td
                per_case.append(dict(case=c["fn_name"], ok=int(ut_ok), total=int(ut_n), passed=bool(c_ok)))
                if item_log is not None:
                    item_log.log(dict(task="code_10", item_id=c["fn_name"], prompt_len=len(pids),
                                      gen_toks=len(toks), stop_reason=sr, pred=code_str,
                                      tests_ok=int(ut_ok), tests_total=int(ut_n), case_passed=bool(c_ok),
                                      prefill_s=round(tp, 4), decode_s=round(td, 4)))
            res["code_10"] = dict(
                cases_passed=c_pass, cases_total=len(code_cases),
                tests_passed=u_pass, tests_total=u_tot, per_case=per_case,
                prefill_s=round(tp_t, 2), decode_s=round(td_t, 2),
            )
            print(f"  [Base {system:11s} 5/6] code_10    : {c_pass}/10 ({u_pass}/{u_tot} tests)", flush=True)
        else:
            res["code_10"] = None

        # 6) MT-8K & MT-20K-Dev
        def _eval_mt(sessions, max_init_tok, tag, task_key):
            ok_tot, per_t, sess_scores = 0, [0] * 6, []
            cold_s, warm_s, dec_s, warm_n = 0.0, 0.0, 0.0, 0
            for sess_spec in sessions:
                s = _make_sess()
                s_ok = 0
                for ti, (u_msg, truth) in enumerate(sess_spec["turns"]):
                    d_ids = format_chat_ids(tokenizer, u_msg, max_tokens=max_init_tok) if ti == 0 else format_followup_turn_ids(tokenizer, u_msg)
                    lg, tp = timed_call(s.prefill_delta, d_ids)
                    toks, td = timed_call(s.decode, lg, eos_ids, max_new_tokens=180, update_cache=True)
                    if ti == 0: cold_s += tp
                    else: warm_s += tp; warm_n += 1
                    dec_s += td
                    txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
                    pred = extract_final_number(txt)
                    ok = (pred is not None and abs(pred - truth) < 1e-2)
                    ok_tot += int(ok); s_ok += int(ok); per_t[ti] += int(ok)
                    if item_log is not None:
                        item_log.log(dict(task=task_key, item_id=f"{sess_spec['id']}_t{ti}", gen_toks=len(toks),
                                          pred_num=pred, gold_num=truth, score=float(ok), pred=txt,
                                          prefill_s=round(tp, 4), decode_s=round(td, 4)))
                sess_scores.append(s_ok)
                del s; gc.collect(); torch.cuda.empty_cache()
            rec = dict(
                score=ok_tot, total=len(sessions) * 6, per_turn=per_t, session_scores=sess_scores,
                cold_ttft_s=round(cold_s / max(1, len(sessions)), 3),
                warm_ttft_s=round(warm_s / max(1, warm_n), 3),
                total_pref_s=round(cold_s + warm_s, 2), total_dec_s=round(dec_s, 2),
            )
            print(f"  [Base {system:11s} {tag:10s}] {ok_tot}/{rec['total']} {per_t} (sess={sess_scores}) | cold={rec['cold_ttft_s']}s | warm={rec['warm_ttft_s']}s", flush=True)
            return rec

        sess_8k = build_multiturn_sessions(tokenizer, bg_dev, n_sessions=3, doc_len=7600, seed=DEV_SEED + 202, code_prefix="POL")
        res["mt_8k"] = _eval_mt(sess_8k, 11000, "MT-8K", "mt_8k")
        sess_20k = build_multiturn_sessions(tokenizer, bg_dev, n_sessions=3, doc_len=19200, seed=7777, code_prefix="DEV20")
        res["mt_20k_dev7777"] = _eval_mt(sess_20k, 22000, "MT-20K-Dev", "mt_20k_dev7777")

        # 7) Chitchat 8K / 16K / 30K (now also logged to item_log for 100% parity with PCCM JSONL!)
        cc_cases = build_chitchat_probe_cases(tokenizer, bg_dev)
        cc_ok, cc_rows = 0, []
        for c in cc_cases:
            toks, tp, td, sr = _run_single(c["prompt_ids"], 32)
            raw_p = tokenizer.decode(toks, skip_special_tokens=True)
            pred = raw_p.strip()
            ok = c["gold"].lower() in pred.lower()
            cc_ok += int(ok)
            cc_rows.append(dict(id=c["id"], ok=ok, pref_s=round(tp, 3)))
            if item_log is not None:
                item_log.log(dict(
                    task="chitchat_8k_30k", example_id=c["id"], item_id=c["id"],
                    prompt_sha256=prompt_sha256_hex(c["prompt_ids"]),
                    prompt_len=len(c["prompt_ids"]), gen_toks=len(toks), stop_reason=sr,
                    raw_pred=raw_p, pred=pred, gold=c["gold"], score=float(ok),
                    prefill_s=round(tp, 4), decode_s=round(td, 4),
                ))
        res["chitchat_8k_30k"] = dict(acc=f"{cc_ok}/{len(cc_cases)}", rows=cc_rows)
        print(f"  [Base {system:11s} Chitchat  ] acc={cc_ok}/{len(cc_cases)}", flush=True)
    return res


# ==================== 1B. MODE: CODEX #1 DIAGNOSTIC REPLAY (`diag_replay`) ====================
def run_diag_replay(
    lm, pool, router, cfg: PCCMConfig, tokenizer, paths: Dict[str, Path],
    mt_history_path: Optional[Path] = None,
    selector: str = "hier_merge_z", gate_off: bool = False, fixed_budget: Optional[int] = None,
    item_log: Optional[ItemLogger] = None,
) -> Dict:
    """Codex's #1 Priority Diagnostic (ZERO Held-Out touched!):
      A) `passage_en` (20): Actual vs Gold-Paragraph Oracle vs No-Read, with per-item gold coverage,
         routing-miss vs readout-fail vs hedging/format failure decomposition!
      B) Fixed Native-History Replay on `MT-8K` & `MT-20K-Dev`: compares `PCCM-L1` vs `PCCM-no-L1`
         on 100% IDENTICAL Native-generated multi-turn histories (zero generation-drift confound!).
    """
    base = lm.get_base_model()
    core = base.model
    dec_layers = extract_dec_layers(core)
    eos_ids = get_eos_ids(tokenizer)
    bg_dev = build_dev_prose_pool(paths["longbench_dir"], tokenizer)
    res: Dict = dict(selector=selector, gate_off=gate_off, fixed_budget=fixed_budget)

    def _run_pccm(p_ids, pt, max_new, override_sel=None):
        st, tp = timed_call(
            prefill_pccm_single_turn, lm, pool, router, p_ids, pt, cfg=cfg,
            tokenizer=tokenizer, selector=selector, gate_off=gate_off, fixed_budget=fixed_budget,
            override_sel=override_sel,
        )
        sel = list(st["sel"])
        diag = dict(st["diag"])
        toks, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=max_new)
        del st; torch.cuda.empty_cache()
        return toks[0], sel, diag, tp, td

    # Part A: passage_retrieval_en Actual vs Gold-Page Oracle vs No-Read
    pr_spec = [s for s in LB_16_SPECS if s[0] == "passage_retrieval_en"][0]
    pr_items = stream_subsample_jsonl(paths["longbench_dir"] / "passage_retrieval_en.jsonl", 20)
    act_scs, ora_scs, nr_scs = [], [], []
    err_counts = dict(correct=0, routing_miss=0, readout_fail=0, hedging_or_format=0, tail_or_unlocated=0)
    rows_pr = []
    for ii, it in enumerate(pr_items):
        p_ids, pt, raw_l, trunc = _format_lb_item(tokenizer, "passage_retrieval_en", pr_spec[6], pr_spec[4], it)
        P, _, H_full = compute_pccm_split(len(p_ids), pt, cfg.tail_len, cfg.ratio)
        # Locate exact gold paragraph header + body in prompt
        gold_str = str(it["answers"][0])
        m_num = re.search(r"\d+", gold_str)
        g_num = m_num.group(0) if m_num else ""
        g_header = f"Paragraph {g_num}:" if g_num else gold_str
        sp_hdr = locate_substring_span(tokenizer, p_ids, g_header)
        sp_next = locate_substring_span(tokenizer, p_ids, f"Paragraph {int(g_num) + 1}:") if g_num.isdigit() else None
        if sp_hdr is not None:
            end_tok = min(H_full, sp_next[0] if (sp_next is not None and sp_next[0] > sp_hdr[0]) else (sp_hdr[0] + 320))
            ev_span = (sp_hdr[0], max(sp_hdr[1], min(end_tok, sp_hdr[0] + 384)))
            ora_sel = select_oracle_pages_for_spans(P, H_full, [ev_span], page_size=cfg.page_size)
            ev_arc = set(range(max(P, ev_span[0]), min(H_full, ev_span[1])))
        else:
            ev_span, ora_sel, ev_arc = None, [], set()

        t_act, sel_act, diag_a, tp_a, td_a = _run_pccm(p_ids, pt, pr_spec[3])
        pred_a = tokenizer.decode(t_act, skip_special_tokens=True).strip()
        sc_a = score_lb_metric(pr_spec[5], pred_a, it["answers"], task="passage_retrieval_en")
        act_scs.append(sc_a)

        t_ora, _, _, _, _ = _run_pccm(p_ids, pt, pr_spec[3], override_sel=ora_sel) if ora_sel else (t_act, [], {}, 0.0, 0.0)
        pred_o = tokenizer.decode(t_ora, skip_special_tokens=True).strip()
        sc_o = score_lb_metric(pr_spec[5], pred_o, it["answers"], task="passage_retrieval_en") if ora_sel else sc_a
        ora_scs.append(sc_o)

        t_nr, _, _, _, _ = _run_pccm(p_ids, pt, pr_spec[3], override_sel=[])
        pred_n = tokenizer.decode(t_nr, skip_special_tokens=True).strip()
        sc_n = score_lb_metric(pr_spec[5], pred_n, it["answers"], task="passage_retrieval_en")
        nr_scs.append(sc_n)

        cov_frac = (len(ev_arc & set(sel_act)) / float(len(ev_arc))) if ev_arc else -1.0
        if sc_a >= 0.999:
            cat = "correct"
        elif sc_a > 0.0:
            cat = "hedging_or_format"
        elif cov_frac < 0.0:
            cat = "tail_or_unlocated"
        elif cov_frac < 0.35:
            cat = "routing_miss"
        else:
            cat = "readout_fail"
        err_counts[cat] += 1
        row = dict(
            idx=ii, gold=gold_str, pred_act=pred_a, pred_ora=pred_o, pred_nr=pred_n,
            sc_act=round(sc_a, 4), sc_ora=round(sc_o, 4), sc_nr=round(sc_n, 4),
            cov_frac=round(cov_frac, 3), sel_act=len(sel_act), sel_ora=len(ora_sel),
            p_read=diag_a.get("p_read"), err_cat=cat,
        )
        rows_pr.append(row)
        if item_log is not None:
            item_log.log(dict(task="diag_passage_en", **row))
    res["passage_en_diag"] = dict(
        actual_pct=round(100.0 * mean_safe(act_scs), 2),
        oracle_pages_pct=round(100.0 * mean_safe(ora_scs), 2),
        noread_pct=round(100.0 * mean_safe(nr_scs), 2),
        error_decomposition=err_counts,
        mean_sel_actual=round(mean_safe([r["sel_act"] for r in rows_pr]), 1),
        mean_sel_oracle=round(mean_safe([r["sel_ora"] for r in rows_pr]), 1),
        rows=rows_pr,
    )
    print(f"  [Diag passage_en] actual={res['passage_en_diag']['actual_pct']}% | oracle_pgs={res['passage_en_diag']['oracle_pages_pct']}% "
          f"| noread={res['passage_en_diag']['noread_pct']}% | errors={err_counts}", flush=True)

    # Part B: Fixed Native-History MT-8K & MT-20K-Dev Replay (L1 vs no-L1 on 100% identical prefixes!)
    sess_8k = build_multiturn_sessions(tokenizer, bg_dev, n_sessions=3, doc_len=7600, seed=DEV_SEED + 202, code_prefix="POL")
    sess_20k = build_multiturn_sessions(tokenizer, bg_dev, n_sessions=3, doc_len=19200, seed=7777, code_prefix="DEV20")

    hist_cache: Dict = {}
    if mt_history_path is not None and mt_history_path.exists():
        hist_cache = json.loads(mt_history_path.read_text(encoding="utf-8"))
        print(f"  [Diag MT] Loaded canonical Native-GPU history from {mt_history_path}", flush=True)
    else:
        print("  [Diag MT] Generating canonical Native-GPU histories for MT-8K & MT-20K-Dev...", flush=True)
        with lm.disable_adapter():
            for suite_key, sessions, max_init in (("mt_8k", sess_8k, 11000), ("mt_20k_dev7777", sess_20k, 22000)):
                suite_rec = []
                for sess_spec in sessions:
                    ns = NativeGPUPrefixSession(base)
                    t_recs = []
                    for ti, (u_msg, truth) in enumerate(sess_spec["turns"]):
                        d_ids = format_chat_ids(tokenizer, u_msg, max_tokens=max_init) if ti == 0 else format_followup_turn_ids(tokenizer, u_msg)
                        lg, tp = timed_call(ns.prefill_delta, d_ids)
                        toks, td = timed_call(ns.decode, lg, eos_ids, max_new_tokens=180, update_cache=True)
                        txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
                        pred = extract_final_number(txt)
                        ok = (pred is not None and abs(pred - truth) < 1e-2)
                        t_recs.append(dict(reply_toks=[int(t) for t in toks], pred_text=txt, pred_num=pred, gold_num=truth, native_ok=ok))
                    suite_rec.append(dict(id=sess_spec["id"], turns=t_recs))
                    del ns; gc.collect(); torch.cuda.empty_cache()
                hist_cache[suite_key] = suite_rec
        if mt_history_path is not None:
            atomic_json(mt_history_path, hist_cache)
            print(f"  [Diag MT] Saved canonical Native-GPU history to {mt_history_path}", flush=True)

    res["fixed_history_mt"] = {}
    for suite_key, sessions, max_init in (("mt_8k", sess_8k, 11000), ("mt_20k_dev7777", sess_20k, 22000)):
        native_hist = hist_cache[suite_key]
        nat_ok = sum(int(t["native_ok"]) for s in native_hist for t in s["turns"])
        suite_out = dict(native_score=nat_ok, total=len(sessions) * 6)
        for mode_name in ("l1", "recompute"):
            ok_tot, per_turn, sess_scores = 0, [0] * 6, []
            cold_s, warm_s, dec_s, warm_n = 0.0, 0.0, 0.0, 0
            zero_hits, comp_cnt = 0, 0
            des_t, thit_t, dsm_t, dcap_t, dfet_t = 0, 0, 0, 0, 0
            for si, sess_spec in enumerate(sessions):
                full_ids, sess, prev_rl, s_ok = [], None, 0, 0
                for ti, (u_msg, truth) in enumerate(sess_spec["turns"]):
                    if ti == 0:
                        full_ids = format_chat_ids(tokenizer, u_msg, max_tokens=max_init)
                        P0 = find_prefix_sink_tokens(full_ids, tokenizer)
                        if mode_name == "l1":
                            sess = PCCML1Session(lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
                                                 selector=selector, gate_off=gate_off, fixed_budget=fixed_budget)
                        else:
                            sess = PCCMRecomputeSession(lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
                                                        selector=selector, gate_off=gate_off, fixed_budget=fixed_budget)
                    else:
                        full_ids.extend(format_followup_turn_ids(tokenizer, u_msg))
                    if mode_name == "l1":
                        st, tp = timed_call(sess.prepare_turn, full_ids, prev_reply_len=prev_rl)
                    else:
                        st, tp = timed_call(sess.prepare_turn, full_ids)
                    toks_b, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=180)
                    toks = toks_b[0]
                    if ti == 0: cold_s += tp
                    else: warm_s += tp; warm_n += 1
                    dec_s += td
                    if toks and toks[-1] in eos_ids:
                        toks = toks[:-1]
                    txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
                    pred = extract_final_number(txt)
                    ok = (pred is not None and abs(pred - truth) < 1e-2)
                    ok_tot += int(ok); s_ok += int(ok); per_turn[ti] += int(ok)
                    if item_log is not None:
                        item_log.log(dict(
                            task=f"fixed_hist_{suite_key}_{mode_name}", item_id=f"{sess_spec['id']}_t{ti}",
                            pred_num=pred, gold_num=truth, score=float(ok), sel_len=len(st["sel"]),
                            prefill_s=round(tp, 4), decode_s=round(td, 4),
                        ))
                    # CRITICAL: Advance using CANONICAL NATIVE reply tokens so L1 and no-L1 see 100% IDENTICAL prefixes!
                    canon_reply = list(native_hist[si]["turns"][ti]["reply_toks"])
                    full_ids.extend(canon_reply)
                    prev_rl = len(canon_reply)
                    del st; torch.cuda.empty_cache()
                sess_scores.append(s_ok)
                if mode_name == "l1":
                    zero_hits += sess.warm_zero_delta_hits
                    comp_cnt += sess.compactions
                    des_t += sess.warm_desired_toks
                    thit_t += sess.warm_true_hit_toks
                    dsm_t += sess.warm_dropped_small_toks
                    dcap_t += sess.warm_dropped_cap_toks
                    dfet_t += sess.warm_delta_toks_fetched
                del sess; gc.collect(); torch.cuda.empty_cache()
            mrec = dict(
                score=ok_tot, total=len(sessions) * 6, per_turn=per_turn, session_scores=sess_scores,
                cold_ttft_s=round(cold_s / max(1, len(sessions)), 3),
                warm_ttft_s=round(warm_s / max(1, warm_n), 3),
                total_dec_s=round(dec_s, 2),
            )
            if mode_name == "l1":
                assert thit_t + dsm_t + dcap_t + dfet_t == des_t
                mrec.update(dict(
                    zero_delta_hits=f"{zero_hits}/{warm_n}", compactions=comp_cnt,
                    warm_desired_toks=des_t, warm_true_hit_toks=thit_t,
                    warm_dropped_small_toks=dsm_t, warm_dropped_cap_toks=dcap_t,
                    warm_delta_toks_fetched=dfet_t,
                    true_l1_hit_pct=round(100.0 * thit_t / max(1, des_t), 1),
                ))
            suite_out[mode_name] = mrec
            print(f"  [FixedHist {suite_key:13s} {mode_name:9s}] {ok_tot}/{mrec['total']} {per_turn} (sess={sess_scores}) "
                  f"| cold={mrec['cold_ttft_s']:.3f}s | warm={mrec['warm_ttft_s']:.3f}s (Native={nat_ok}/{mrec['total']})", flush=True)
        res["fixed_history_mt"][suite_key] = suite_out
    return res


# ==================== 2. MODE: UNIFIED 5-SYSTEM SCALING BENCHMARK (8K - 128K) ====================
def run_scale_benchmark(
    lm, pool, router, cfg: PCCMConfig, tokenizer, paths: Dict[str, Path],
    lengths: Sequence[int] = (8192, 32768, 65536, 131072),
) -> Dict:
    base = lm.get_base_model()
    core = base.model
    dec_layers = extract_dec_layers(core)
    eos_ids = get_eos_ids(tokenizer)
    bg_ids = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=160000)
    out: Dict = {}

    # 0) Mandatory 8K Native-CPU-Offload vs Native-GPU Logits Parity Verification!
    print("\n=== Pre-Check: 8K Native-CPU-Offload vs Native-GPU Logits Parity ===", flush=True)
    p_par = bg_ids[:8192]
    d_par = bg_ids[8192:8292]
    with lm.disable_adapter():
        ns = NativeGPUPrefixSession(base, chunk=1024)
        lg_g0 = ns.prefill_delta(p_par).float().cpu()
        lg_g1 = ns.prefill_delta(d_par).float().cpu()
        del ns; torch.cuda.empty_cache()
        cs = NativeCPUOffloadSession(base, q_chunk=256, pin_memory=True)
        lg_c0 = cs.prefill_delta(p_par).float().cpu()
        lg_c1 = cs.prefill_delta(d_par).float().cpu()
        del cs; torch.cuda.empty_cache()
    diff0 = float((lg_g0 - lg_c0).abs().max())
    diff1 = float((lg_g1 - lg_c1).abs().max())
    am0 = int(lg_g0.argmax(-1).item() == lg_c0.argmax(-1).item())
    am1 = int(lg_g1.argmax(-1).item() == lg_c1.argmax(-1).item())
    out["native_cpu_offload_parity_8k"] = dict(
        cold_max_logit_diff=round(diff0, 5), warm_max_logit_diff=round(diff1, 5),
        cold_argmax_match=bool(am0), warm_argmax_match=bool(am1),
    )
    print(f"  [Parity 8K] cold_diff={diff0:.5f} (am={am0}) | warm_diff={diff1:.5f} (am={am1})", flush=True)
    assert am0 == 1 and am1 == 1 and diff0 < 0.40 and diff1 < 0.40, f"Offload parity failed: {out['native_cpu_offload_parity_8k']}"

    for L_ctx in lengths:
        lbl = f"{L_ctx // 1024}K"
        print(f"\n=== Unified 5-System Scaling @ {lbl} (delta_q=100, gen=64, PROD + FIXED1024) ===", flush=True)
        base_p = (bg_ids * ((L_ctx // len(bg_ids)) + 2))[:L_ctx]
        d100_a = bg_ids[100:200]
        d100_b = bg_ids[5000:5100]
        P0 = 16
        dsel_256 = list(range(P0 + 2048, P0 + 2048 + 256))
        out[lbl] = {}

        # 1A) PCCM-L1 PRODUCTION QUALITY CONFIG (`hier_merge_z + learned gate` + real topic-jump + forced compaction!)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        sess_p = PCCML1Session(lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
                               selector="hier_merge_z", gate_off=False, fixed_budget=None)
        cur = list(base_p)
        st_c, t_cold_p = timed_call(sess_p.prepare_turn, cur)
        sel0_p = len(st_c["sel"])
        del st_c; torch.cuda.empty_cache()
        cur = cur + d100_a
        st_w1, t_w1_p = timed_call(sess_p.prepare_turn, cur)
        diag_w1 = dict(st_w1["diag"])
        toks_dp, t_dec_p = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st_w1], eos_ids, cfg=cfg, max_new_tokens=64)
        dec_tps_p = round(len(toks_dp[0]) / max(t_dec_p, 1e-6), 2)
        del st_w1; torch.cuda.empty_cache()
        # Trigger real compaction stress: shrink l1_cap slightly below current l1_raw_len + 100 so next turn compacts!
        sess_p.l1_cap = max(600, sess_p.l1_raw_len + 10)
        cur = cur + d100_b
        st_cmp, t_cmp_p = timed_call(sess_p.prepare_turn, cur)
        comp_triggered = bool(st_cmp["diag"].get("compacted", False))
        del st_cmp; torch.cuda.empty_cache()
        mem_p = sess_p.memory_breakdown_mib()
        pk_p = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
        resv_p = round(torch.cuda.memory_reserved() / 1048576.0, 1)
        rss_p = get_cpu_rss_mib()
        out[lbl]["pccm_l1_prod"] = dict(
            selector="hier_merge_z", gate_off=False,
            cold_s=round(t_cold_p, 3), cold_sel_toks=sel0_p,
            warm_real_s=round(t_w1_p, 3), warm_delta_fetched=int(diag_w1.get("delta_sel", 0)),
            warm_zero_delta=bool(diag_w1.get("zero_delta_hit", False)),
            compaction_s=round(t_cmp_p, 3), compaction_triggered=comp_triggered,
            dec_tps=dec_tps_p, gen_toks=len(toks_dp[0]),
            peak_mib=pk_p, gpu_reserved_mib=resv_p, cpu_rss_mib=rss_p, **mem_p,
        )
        del sess_p; gc.collect(); torch.cuda.empty_cache()
        print(f"  [PCCM-L1 PROD    {lbl}] cold={t_cold_p:.2f}s (sel={sel0_p}) | warm={t_w1_p:.3f}s (d={diag_w1.get('delta_sel',0)}) "
              f"| compact={t_cmp_p:.3f}s ({comp_triggered}) | dec={dec_tps_p:.2f} t/s ({len(toks_dp[0])}t) | peak={pk_p:.0f}M | rss={rss_p:.0f}M", flush=True)

        # 1B) PCCM-L1 Fixed-1024 Controlled Reference (`base + gate_off + fixed_budget=1024`)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        sess = PCCML1Session(lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
                             selector="base", gate_off=True, fixed_budget=1024, l1_cap=3400)
        cur = list(base_p)
        st_c, t_cold = timed_call(sess.prepare_turn, cur)
        del st_c; torch.cuda.empty_cache()
        cur = cur + d100_a
        st_h0, t_hit0 = timed_call(sess.prepare_turn, cur, force_delta_sel=[])
        toks_d, t_dec = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st_h0], eos_ids, cfg=cfg, max_new_tokens=64)
        dec_tps = round(len(toks_d[0]) / max(t_dec, 1e-6), 2)
        del st_h0; torch.cuda.empty_cache()
        cur = cur + d100_b
        # Pick 256 strictly disjoint archive tokens NOT in active_sel_set so actual_delta_fetched == 256!
        disjoint_256 = [t for t in range(P0 + 256, sess.H_full) if t not in sess.active_sel_set][:256]
        st_d256, t_d256 = timed_call(sess.prepare_turn, cur, force_delta_sel=disjoint_256)
        act_d256 = int(st_d256["diag"].get("delta_sel", 0))
        del st_d256; torch.cuda.empty_cache()
        mem = sess.memory_breakdown_mib()
        pk = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
        resv = round(torch.cuda.memory_reserved() / 1048576.0, 1)
        rss = get_cpu_rss_mib()
        out[lbl]["pccm_l1_fixed1024"] = dict(
            cold_s=round(t_cold, 3), warm_hit0_s=round(t_hit0, 3),
            warm_d256_s=round(t_d256, 3), actual_delta_fetched=act_d256,
            dec_tps=dec_tps, gen_toks=len(toks_d[0]),
            peak_mib=pk, gpu_reserved_mib=resv, cpu_rss_mib=rss, **mem,
        )
        del sess; gc.collect(); torch.cuda.empty_cache()
        print(f"  [PCCM-L1 FIX1024 {lbl}] cold={t_cold:.2f}s | hit0={t_hit0:.3f}s | +256d={t_d256:.3f}s (act={act_d256}) | dec={dec_tps:.2f} t/s | peak={pk:.0f}M", flush=True)

        # 2) Native-GPU Prefix Cache
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            with lm.disable_adapter():
                ns = NativeGPUPrefixSession(base, chunk=1024)
                lg0, t_cold = timed_call(ns.prefill_delta, base_p)
                del lg0
                lg1, t_warm = timed_call(ns.prefill_delta, d100_a)
                toks_d, t_dec = timed_call(ns.decode, lg1, eos_ids, max_new_tokens=64, update_cache=False)
                dec_tps = round(len(toks_d) / max(t_dec, 1e-6), 2)
                mem = ns.memory_breakdown_mib()
                pk = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
                out[lbl]["native_gpu"] = dict(
                    cold_s=round(t_cold, 3), warm_s=round(t_warm, 3), dec_tps=dec_tps, gen_toks=len(toks_d),
                    peak_mib=pk, gpu_reserved_mib=round(torch.cuda.memory_reserved() / 1048576.0, 1),
                    cpu_rss_mib=get_cpu_rss_mib(), **mem,
                )
                print(f"  [Native-GPU      {lbl}] cold={t_cold:.2f}s | warm={t_warm:.3f}s | dec={dec_tps:.2f} t/s ({len(toks_d)}t) | peak={pk:.0f}M | gpu_kv={mem['gpu_kv_mib']}M", flush=True)
                del ns, lg1
        except torch.cuda.OutOfMemoryError:
            out[lbl]["native_gpu"] = dict(oom=True)
            print(f"  [Native-GPU      {lbl}] GPU OOM", flush=True)
        gc.collect(); torch.cuda.empty_cache()

        # 3) Native-CPU-Offload (UNIFIED max_new_tokens=64!)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            with lm.disable_adapter():
                cs = NativeCPUOffloadSession(base, q_chunk=256, pin_memory=True)
                lg0, t_cold = timed_call(cs.prefill_delta, base_p)
                del lg0
                lg1, t_warm = timed_call(cs.prefill_delta, d100_a)
                toks_d, t_dec = timed_call(cs.decode, lg1, eos_ids, max_new_tokens=64, update_cache=False)
                dec_tps = round(len(toks_d) / max(t_dec, 1e-6), 2)
                mem = cs.memory_breakdown_mib()
                pk = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
                out[lbl]["native_cpu_offload"] = dict(
                    cold_s=round(t_cold, 3), warm_s=round(t_warm, 3), dec_tps=dec_tps, gen_toks=len(toks_d),
                    peak_mib=pk, gpu_reserved_mib=round(torch.cuda.memory_reserved() / 1048576.0, 1),
                    cpu_rss_mib=get_cpu_rss_mib(), **mem,
                )
                print(f"  [Native-CPU-Offl {lbl}] cold={t_cold:.2f}s | warm={t_warm:.3f}s | dec={dec_tps:.2f} t/s ({len(toks_d)}t) | peak={pk:.0f}M | cpu_kv={mem['cpu_kv_mib']}M", flush=True)
                del cs, lg1
        except Exception as exc:
            out[lbl]["native_cpu_offload"] = dict(error=str(exc))
            print(f"  [Native-CPU-Offl {lbl}] ERROR: {exc}", flush=True)
        gc.collect(); torch.cuda.empty_cache()

        # 4) SnapKV-2560
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            with lm.disable_adapter():
                ss = SnapKVSession(base, kv_budget=2560)
                lg0, t_cold = timed_call(ss.prefill_delta, base_p)
                del lg0
                lg1, t_warm = timed_call(ss.prefill_delta, d100_a)
                toks_d, t_dec = timed_call(ss.decode, lg1, eos_ids, max_new_tokens=64, update_cache=False)
                dec_tps = round(len(toks_d) / max(t_dec, 1e-6), 2)
                mem = ss.memory_breakdown_mib()
                pk = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
                out[lbl]["snapkv_2560"] = dict(
                    cold_s=round(t_cold, 3), warm_s=round(t_warm, 3), dec_tps=dec_tps, gen_toks=len(toks_d),
                    peak_mib=pk, gpu_reserved_mib=round(torch.cuda.memory_reserved() / 1048576.0, 1),
                    cpu_rss_mib=get_cpu_rss_mib(), **mem,
                )
                print(f"  [SnapKV-2560     {lbl}] cold={t_cold:.2f}s | warm={t_warm:.3f}s | dec={dec_tps:.2f} t/s ({len(toks_d)}t) | peak={pk:.0f}M | gpu_kv={mem['gpu_kv_mib']}M", flush=True)
                del ss, lg1
        except torch.cuda.OutOfMemoryError:
            out[lbl]["snapkv_2560"] = dict(oom=True)
            print(f"  [SnapKV-2560     {lbl}] GPU OOM", flush=True)
        gc.collect(); torch.cuda.empty_cache()

        # 5) Quest-40p
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            with lm.disable_adapter():
                qs = QuestSession(base, page_size=32, topk_pages=40, local_win=512)
                lg0, t_cold = timed_call(qs.prefill_delta, base_p)
                del lg0
                lg1, t_warm = timed_call(qs.prefill_delta, d100_a)
                toks_d, t_dec = timed_call(qs.decode, lg1, eos_ids, max_new_tokens=64, update_cache=False)
                dec_tps = round(len(toks_d) / max(t_dec, 1e-6), 2)
                mem = qs.memory_breakdown_mib()
                pk = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
                out[lbl]["quest_40p"] = dict(
                    cold_s=round(t_cold, 3), warm_s=round(t_warm, 3), dec_tps=dec_tps, gen_toks=len(toks_d),
                    peak_mib=pk, gpu_reserved_mib=round(torch.cuda.memory_reserved() / 1048576.0, 1),
                    cpu_rss_mib=get_cpu_rss_mib(), **mem,
                )
                print(f"  [Quest-40p       {lbl}] cold={t_cold:.2f}s | warm={t_warm:.3f}s | dec={dec_tps:.2f} t/s ({len(toks_d)}t) | peak={pk:.0f}M | gpu_kv={mem['gpu_kv_mib']}M", flush=True)
                del qs, lg1
        except torch.cuda.OutOfMemoryError:
            out[lbl]["quest_40p"] = dict(oom=True)
            print(f"  [Quest-40p       {lbl}] GPU OOM", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    return out


# ==================== 2B. MODE: REAL ACTIVE CONCURRENT MULTI-SESSION SERVING (MLSys Pillar!) ====================
def _build_serving_session_spec(tokenizer, bg_ids: Sequence[int], s_idx: int, ctx_len: int = 31000) -> Dict:
    """Distinct 32K multi-topic session spec with 3 scorable active turns + 1 local chitchat turn:
      - Turn 0 (Cold)        : Query Section A (at ~18% depth)
      - Turn 1 (Same-Topic)  : Follow-up on Section A (tests L1 prefix hit!)
      - Turn 2 (Topic-Switch): Jump to Section B (at ~72% depth — SnapKV evicts B; PCCM fetches B from CPU H6!)
      - Turn 3 (Topic-Switch2): Jump to Section C (at ~45% depth — triggers real Hysteresis Compaction!)
      - Turn 4 (Chitchat)    : Local arithmetic (tests learned NO_READ gate skipping Pass-2!)
    """
    rng = random.Random(2026999 + s_idx * 97)
    code_a = f"SEC-A{s_idx:02d}"; val_a = str(rng.randint(10000, 99999))
    code_b = f"SEC-B{s_idx:02d}"; val_b = str(rng.randint(10000, 99999))
    code_c = f"SEC-C{s_idx:02d}"; val_c = str(rng.randint(10000, 99999))
    L = len(bg_ids)
    off = (s_idx * 13109) % L
    def _slice(n_t, o):
        out_t = []
        c = o % L
        while len(out_t) < n_t:
            tk = min(n_t - len(out_t), L - c)
            out_t.extend(bg_ids[c : c + tk])
            c = (c + tk) % L
        return tokenizer.decode(out_t, skip_special_tokens=True)
    n1 = int(ctx_len * 0.18)
    n2 = int(ctx_len * 0.27)
    n3 = int(ctx_len * 0.27)
    n4 = max(1000, ctx_len - n1 - n2 - n3)
    rec_a = f"\n=== {code_a} ===\nAuthorized vault access code for {code_a} is {val_a}.\n=== END {code_a} ===\n"
    rec_b = f"\n=== {code_b} ===\nAuthorized vault access code for {code_b} is {val_b}.\n=== END {code_b} ===\n"
    rec_c = f"\n=== {code_c} ===\nAuthorized vault access code for {code_c} is {val_c}.\n=== END {code_c} ===\n"
    doc = (
        f"Enterprise Archive Manual #{s_idx + 1}:\n\n"
        + _slice(n1, off) + rec_a
        + _slice(n2, off + n1) + rec_c
        + _slice(n3, off + n1 + n2) + rec_b
        + _slice(n4, off + n1 + n2 + n3)
    )
    turns = [
        (f"{doc}\n\nLook up {code_a}. Output ONLY its 5-digit vault access code.", val_a, "cold_secA"),
        (f"Confirm the 5-digit vault access code for {code_a} once more. Output ONLY the number.", val_a, "warm_sameA"),
        (f"Now switch to a completely different section, {code_b}. What is the 5-digit vault access code for {code_b}? Output ONLY the number.", val_b, "warm_jumpB"),
        (f"Now switch again to section {code_c}. What is the 5-digit vault access code for {code_c}? Output ONLY the number.", val_c, "warm_jumpC"),
        ("Ignoring the manual, what is 19 * 21? Output ONLY the number.", "399", "warm_chitchat"),
    ]
    return dict(id=f"srv_sess_{s_idx}", turns=turns)


def run_concurrent_serving_benchmark(
    lm, pool, router, cfg: PCCMConfig, tokenizer, paths: Dict[str, Path],
    ctx_len: int = 31000,
    concurrencies: Sequence[int] = (1, 4, 8, 12, 16, 20, 24, 32, 40),
    systems: Sequence[str] = ("native_gpu", "quest_40p", "snapkv_2560", "pccm_l1_prod"),
) -> Dict:
    """MLSys Active Concurrent Multi-Session Serving Benchmark:
    Holds `N` LIVE 32K sessions concurrently in memory and actively serves 4 multi-turn topic-switching
    requests across active sessions under the EXACT production PCCM config (`hier_merge_z + learned gate`).
    Measures joint:
      - Max Active Concurrent Sessions before OOM (`max_active_sessions`)
      - Cold & Warm TTFT (`p50 / p95 / p99`), Decode TPOT ms/tok (`p50 / p95 / p99`)
      - GPU Allocated / Reserved / Peak MiB + CPU RSS MiB + H2D Transfer MiB + Compactions
      - Topic-Switch Accuracy (`cold_secA`, `warm_sameA`, `warm_jumpB`, `warm_jumpC`, `warm_chitchat`)!
    """
    base = lm.get_base_model()
    core = base.model
    dec_layers = extract_dec_layers(core)
    eos_ids = get_eos_ids(tokenizer)
    bg_ids = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=120000)
    max_n = max(concurrencies)
    print(f"\n=== MLSys Active Concurrent Serving (ctx~{ctx_len//1000}K, N={list(concurrencies)}) ===", flush=True)
    specs = [_build_serving_session_spec(tokenizer, bg_ids, i, ctx_len=ctx_len) for i in range(max_n)]
    # Pre-tokenize turn-0 prompts once so tokenization time isn't confounded with GPU serving
    t0_ids_all = [format_chat_ids(tokenizer, sp["turns"][0][0], max_tokens=ctx_len + 1500) for sp in specs]
    fu_ids_all = [
        [format_followup_turn_ids(tokenizer, sp["turns"][ti][0]) for ti in range(1, len(sp["turns"]))]
        for sp in specs
    ]
    h6_bytes_per_tok = int(core.config.hidden_size) * 2  # BF16 H6 row size

    out: Dict = dict(
        ctx_len_actual_mean=round(mean_safe([len(x) for x in t0_ids_all]), 1),
        concurrencies=list(concurrencies),
        results={},
    )

    for sys_name in systems:
        print(f"\n  --- Serving Sweep: {sys_name} ---", flush=True)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        live_objs: List = []
        live_full_ids: List[List[int]] = []
        live_prev_rl: List[int] = []
        cold_ttfts_all: List[float] = []
        acc_by_stage: Dict[str, List[int]] = {k: [] for k in ("cold_secA", "warm_sameA", "warm_jumpB", "warm_jumpC", "warm_chitchat")}
        checkpoints: List[Dict] = []
        oom_at: Optional[int] = None
        max_fit = 0

        for target_n in concurrencies:
            # 1) Add new concurrent sessions up to `target_n` (Cold Turn 0 + real decode 24 tok)
            try:
                while len(live_objs) < target_n:
                    si = len(live_objs)
                    p0 = list(t0_ids_all[si])
                    gold0, stg0 = specs[si]["turns"][0][1], specs[si]["turns"][0][2]
                    if sys_name == "pccm_l1_prod":
                        P0 = find_prefix_sink_tokens(p0, tokenizer)
                        s = PCCML1Session(lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg,
                                          selector="hier_merge_z", gate_off=False, fixed_budget=None, l1_cap=3000)
                        st, tc = timed_call(s.prepare_turn, p0)
                        toks_b, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=24)
                        toks = toks_b[0]
                        if toks and toks[-1] in eos_ids:
                            toks = toks[:-1]
                        del st
                    else:
                        with lm.disable_adapter():
                            if sys_name == "native_gpu": s = NativeGPUPrefixSession(base)
                            elif sys_name == "quest_40p": s = QuestSession(base, page_size=32, topk_pages=40, local_win=512)
                            elif sys_name == "snapkv_2560": s = SnapKVSession(base, kv_budget=2560)
                            else: raise ValueError(sys_name)
                            lg, tc = timed_call(s.prefill_delta, p0)
                            toks, td = timed_call(s.decode, lg, eos_ids, max_new_tokens=24, update_cache=True)
                            del lg
                    cold_ttfts_all.append(tc)
                    pred0 = tokenizer.decode(toks, skip_special_tokens=True).strip()
                    acc_by_stage[stg0].append(int(gold0 in pred0))
                    live_objs.append(s)
                    live_full_ids.append(p0 + list(toks))
                    live_prev_rl.append(len(toks))
                    max_fit = len(live_objs)
            except torch.cuda.OutOfMemoryError:
                oom_at = len(live_objs) + 1
                print(f"    [{sys_name}] OOM while scaling to N={target_n} (max_fit={max_fit})", flush=True)
                checkpoints.append(dict(target_n=target_n, fit_ok=False, oom_at=oom_at, max_fit_so_far=max_fit))
                break

            # 2) Active Round-Robin Multi-Turn Serving over active slice (up to 6 newest sessions,
            #    while ALL `target_n` sessions remain 100% live & resident in GPU VRAM + CPU RAM!)
            active_indices = list(range(max(0, target_n - 6), target_n))
            # Only run the 4 warm turns once per session (on newly-added sessions in this cohort; for N=1 runs sess 0)
            warm_ttfts, tpot_ms_list = [], []
            tot_gen_toks, tot_dec_s = 0, 0.0
            stage_hits_this_n: Dict[str, List[int]] = {k: [] for k in ("warm_sameA", "warm_jumpB", "warm_jumpC", "warm_chitchat")}
            wall_t0 = time.perf_counter()
            oom_during_serve = False
            try:
                for ti_rel in range(4):  # Turns 1..4 (sameA, jumpB, jumpC, chitchat)
                    for si in active_indices:
                        # Skip if this session already completed this turn in an earlier checkpoint
                        if getattr(live_objs[si], "_srv_turns_done", 0) > ti_rel:
                            continue
                        gold_t, stg_t = specs[si]["turns"][ti_rel + 1][1], specs[si]["turns"][ti_rel + 1][2]
                        d_ids = fu_ids_all[si][ti_rel]
                        if sys_name == "pccm_l1_prod":
                            live_full_ids[si].extend(d_ids)
                            st, tw = timed_call(live_objs[si].prepare_turn, live_full_ids[si], prev_reply_len=live_prev_rl[si])
                            toks_b, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=24)
                            toks = toks_b[0]
                            n_gen = max(1, len(toks))
                            if toks and toks[-1] in eos_ids:
                                toks = toks[:-1]
                            live_full_ids[si].extend(toks)
                            live_prev_rl[si] = len(toks)
                            del st
                        else:
                            with lm.disable_adapter():
                                lg, tw = timed_call(live_objs[si].prefill_delta, d_ids)
                                toks, td = timed_call(live_objs[si].decode, lg, eos_ids, max_new_tokens=24, update_cache=True)
                                n_gen = max(1, len(toks))
                                del lg
                        live_objs[si]._srv_turns_done = ti_rel + 1
                        warm_ttfts.append(tw)
                        tpot_ms_list.append(1000.0 * td / float(n_gen))
                        tot_gen_toks += n_gen; tot_dec_s += td
                        pred_t = tokenizer.decode(toks, skip_special_tokens=True).strip()
                        ok = int(gold_t in pred_t)
                        stage_hits_this_n[stg_t].append(ok)
                        acc_by_stage[stg_t].append(ok)
            except torch.cuda.OutOfMemoryError:
                oom_during_serve = True
                oom_at = target_n
                print(f"    [{sys_name}] OOM during active serving at N={target_n}!", flush=True)

            wall_warm = time.perf_counter() - wall_t0
            torch.cuda.synchronize()
            alloc_m = round(torch.cuda.memory_allocated() / 1048576.0, 1)
            resv_m = round(torch.cuda.memory_reserved() / 1048576.0, 1)
            peak_m = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
            rss_m = get_cpu_rss_mib()
            cp = dict(
                target_n=target_n, fit_ok=(not oom_during_serve),
                gpu_alloc_mib=alloc_m, gpu_reserved_mib=resv_m, gpu_peak_mib=peak_m, cpu_rss_mib=rss_m,
                cold_ttft_p50_s=round(pct_safe(cold_ttfts_all, 50), 3),
                warm_ttft_p50_s=round(pct_safe(warm_ttfts, 50), 3),
                warm_ttft_p95_s=round(pct_safe(warm_ttfts, 95), 3),
                warm_ttft_p99_s=round(pct_safe(warm_ttfts, 99), 3),
                tpot_ms_p50=round(pct_safe(tpot_ms_list, 50), 2),
                tpot_ms_p95=round(pct_safe(tpot_ms_list, 95), 2),
                tpot_ms_p99=round(pct_safe(tpot_ms_list, 99), 2),
                decode_tok_s=round(tot_gen_toks / max(tot_dec_s, 1e-6), 2),
                warm_wall_s=round(wall_warm, 2),
                stage_acc_cum={k: round(100.0 * mean_safe(v), 1) for k, v in acc_by_stage.items() if v},
            )
            if sys_name == "pccm_l1_prod":
                comp_sum = sum(s.compactions for s in live_objs)
                z_sum = sum(s.warm_zero_delta_hits for s in live_objs)
                w_sum = sum(s.warm_turns for s in live_objs)
                des_sum = sum(s.warm_desired_toks for s in live_objs)
                hit_sum = sum(s.warm_true_hit_toks for s in live_objs)
                fet_sum = sum(s.warm_delta_toks_fetched for s in live_objs)
                cp.update(dict(
                    compactions_total=comp_sum,
                    zero_delta_hits=f"{z_sum}/{w_sum}",
                    true_l1_hit_pct=round(100.0 * hit_sum / max(1, des_sum), 1),
                    h2d_transfer_mib=round(fet_sum * h6_bytes_per_tok / 1048576.0, 2),
                ))
            checkpoints.append(cp)
            print(f"    [{sys_name:12s} N={target_n:2d}] fit={cp['fit_ok']} | VRAM={alloc_m:.0f}M (pk={peak_m:.0f}M) | RSS={rss_m:.0f}M "
                  f"| wTTFT p50/p95={cp['warm_ttft_p50_s']}/{cp['warm_ttft_p95_s']}s | TPOT p50/p95={cp['tpot_ms_p50']}/{cp['tpot_ms_p95']}ms "
                  f"| jumpB={cp['stage_acc_cum'].get('warm_jumpB', 0)}% jumpC={cp['stage_acc_cum'].get('warm_jumpC', 0)}%", flush=True)
            if oom_during_serve:
                break

        out["results"][sys_name] = dict(
            max_active_sessions=max_fit if oom_at is None else (max_fit if checkpoints[-1]["fit_ok"] else max(0, max_fit - 1)),
            oom_at=oom_at,
            overall_stage_acc={k: round(100.0 * mean_safe(v), 1) for k, v in acc_by_stage.items() if v},
            checkpoints=checkpoints,
        )
        del live_objs, live_full_ids; gc.collect(); torch.cuda.empty_cache()
    return out


# ==================== 2C. MODE: NEURIPS/ICML EVIDENCE-DENSITY SCALING (`k = 1, 2, 4, 8`) ====================
def run_evidence_density_eval(
    lm, pool, router, cfg: PCCMConfig, tokenizer, paths: Dict[str, Path],
    k_values: Sequence[int] = (1, 2, 4, 8), n_per_k: int = 8, target_len: int = 12000,
    modes: Sequence[str] = ("semantic", "exact"),
    item_log: Optional[ItemLogger] = None,
) -> Dict:
    """Evidence-Density Scaling (`k = 1, 2, 4, 8` scattered independent facts in 12K real documents):
    Compares 6 strictly controlled conditions on IDENTICAL prompts:
      1. `native_gpu`  : Dense full-attention upper bound
      2. `pccm_actual` : Production PCCM (`hier_merge_z + learned gate`, actual budget B_actual)
      3. `pccm_oracle` : Exact gold pages covering all `k` spans (isolates Routing vs Readout ceiling!)
      4. `pccm_bm25`   : Equal-Budget Lexical BM25 over identical 64-tok page grid (budget = len(actual_sel))
      5. `pccm_random` : Equal-Budget Random pages (budget = len(actual_sel))
      6. `pccm_noread` : Directory-only lower bound (`override_sel=[]`)
    """
    base = lm.get_base_model()
    core = base.model
    dec_layers = extract_dec_layers(core)
    eos_ids = get_eos_ids(tokenizer)
    bg_dev = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=120000)
    out: Dict = dict(k_values=list(k_values), n_per_k=n_per_k, target_len=target_len, modes={})

    def _score_ev(pred: str, gold_needles: Sequence[str]) -> Tuple[float, float]:
        hits = sum(1 for v in gold_needles if v in pred)
        return hits / float(len(gold_needles)), float(hits == len(gold_needles))

    def _run_pccm(p_ids, pt, max_new, override_sel=None):
        st, tp = timed_call(
            prefill_pccm_single_turn, lm, pool, router, p_ids, pt, cfg=cfg,
            tokenizer=tokenizer, selector="hier_merge_z", gate_off=False, override_sel=override_sel,
        )
        sel = list(st["sel"])
        toks, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], eos_ids, cfg=cfg, max_new_tokens=max_new)
        del st; torch.cuda.empty_cache()
        return tokenizer.decode(toks[0], skip_special_tokens=True).strip(), sel, tp, td

    for md in modes:
        print(f"\n=== Evidence-Density Scaling ({md.upper()}, L~{target_len//1000}K, k={list(k_values)}, n={n_per_k}/k) ===", flush=True)
        suite = build_evidence_density_suite(tokenizer, bg_dev, k_values=k_values, n_per_k=n_per_k, target_len=target_len, mode=md)
        by_k: Dict[str, Dict] = {}
        for k in k_values:
            k_items = [it for it in suite if it["k"] == k]
            max_new = 24 * k + 32
            cond_names = ("native_gpu", "pccm_actual", "pccm_oracle", "pccm_bm25", "pccm_random", "pccm_noread")
            recalls = {c: [] for c in cond_names}
            exacts = {c: [] for c in cond_names}
            covs = {c: [] for c in ("pccm_actual", "pccm_oracle", "pccm_bm25", "pccm_random")}
            sels_n = {c: [] for c in ("pccm_actual", "pccm_oracle", "pccm_bm25", "pccm_random")}
            route_miss_facts, cov_facts_tot, readout_fail_given_cov = 0, 0, 0

            for ii, it in enumerate(k_items):
                p_ids = it["prompt_ids"]
                pt = find_prefix_sink_tokens(p_ids, tokenizer)
                P, _, H_full = compute_pccm_split(len(p_ids), pt, cfg.tail_len, cfg.ratio)
                g_spans = []
                g_arc_sets = []
                for v in it["gold_needles"]:
                    sp = locate_substring_span(tokenizer, p_ids, v)
                    if sp is not None:
                        g_spans.append(sp)
                        g_arc_sets.append(set(range(max(P, sp[0]), min(H_full, sp[1]))))
                    else:
                        g_arc_sets.append(set())

                # 1) Native-GPU
                with lm.disable_adapter():
                    ns = NativeGPUPrefixSession(base)
                    lg = ns.prefill_delta(p_ids)
                    t_nat = ns.decode(lg, eos_ids, max_new_tokens=max_new, update_cache=False)
                    pred_nat = tokenizer.decode(t_nat, skip_special_tokens=True).strip()
                    del ns, lg; torch.cuda.empty_cache()
                r_nat, e_nat = _score_ev(pred_nat, it["gold_needles"])
                recalls["native_gpu"].append(r_nat); exacts["native_gpu"].append(e_nat)

                # 2) PCCM-Actual
                pred_act, sel_act, _, _ = _run_pccm(p_ids, pt, max_new)
                r_act, e_act = _score_ev(pred_act, it["gold_needles"])
                recalls["pccm_actual"].append(r_act); exacts["pccm_actual"].append(e_act)
                sel_act_set = set(sel_act)
                sels_n["pccm_actual"].append(len(sel_act))
                act_cov = mean_safe([float(bool(gs) and gs.issubset(sel_act_set)) for gs in g_arc_sets])
                covs["pccm_actual"].append(act_cov)
                # Fine-grained error decomposition per fact
                for v, gs in zip(it["gold_needles"], g_arc_sets):
                    covered = bool(gs) and gs.issubset(sel_act_set)
                    if not covered:
                        route_miss_facts += 1
                    else:
                        cov_facts_tot += 1
                        if v not in pred_act:
                            readout_fail_given_cov += 1

                # 3) PCCM-Oracle (exact gold pages covering all k spans)
                sel_ora = select_oracle_pages_for_spans(P, H_full, g_spans, page_size=cfg.page_size)
                pred_ora, _, _, _ = _run_pccm(p_ids, pt, max_new, override_sel=sel_ora)
                r_ora, e_ora = _score_ev(pred_ora, it["gold_needles"])
                recalls["pccm_oracle"].append(r_ora); exacts["pccm_oracle"].append(e_ora)
                sels_n["pccm_oracle"].append(len(sel_ora))
                covs["pccm_oracle"].append(mean_safe([float(bool(gs) and gs.issubset(set(sel_ora))) for gs in g_arc_sets]))

                # 4) Equal-Budget BM25 (exact same budget len(sel_act)!)
                b_match = max(64, len(sel_act))
                sel_bm = select_bm25_pages(tokenizer, p_ids, it["query_text"], P, H_full, b_match, page_size=cfg.page_size)
                pred_bm, _, _, _ = _run_pccm(p_ids, pt, max_new, override_sel=sel_bm)
                r_bm, e_bm = _score_ev(pred_bm, it["gold_needles"])
                recalls["pccm_bm25"].append(r_bm); exacts["pccm_bm25"].append(e_bm)
                sels_n["pccm_bm25"].append(len(sel_bm))
                covs["pccm_bm25"].append(mean_safe([float(bool(gs) and gs.issubset(set(sel_bm))) for gs in g_arc_sets]))

                # 5) Equal-Budget Random (exact same budget len(sel_act)!)
                sel_rnd = select_random_pages(P, H_full, b_match, page_size=cfg.page_size, seed=7000 + k * 100 + ii)
                pred_rnd, _, _, _ = _run_pccm(p_ids, pt, max_new, override_sel=sel_rnd)
                r_rnd, e_rnd = _score_ev(pred_rnd, it["gold_needles"])
                recalls["pccm_random"].append(r_rnd); exacts["pccm_random"].append(e_rnd)
                sels_n["pccm_random"].append(len(sel_rnd))
                covs["pccm_random"].append(mean_safe([float(bool(gs) and gs.issubset(set(sel_rnd))) for gs in g_arc_sets]))

                # 6) PCCM-NoRead
                pred_nr, _, _, _ = _run_pccm(p_ids, pt, max_new, override_sel=[])
                r_nr, e_nr = _score_ev(pred_nr, it["gold_needles"])
                recalls["pccm_noread"].append(r_nr); exacts["pccm_noread"].append(e_nr)

                if item_log is not None:
                    item_log.log(dict(
                        task=f"ev_density_{md}", item_id=it["id"], k=k, prompt_len=len(p_ids),
                        gold=it["gold_needles"], sel_actual=len(sel_act), sel_oracle=len(sel_ora), sel_bm25=len(sel_bm),
                        cov_actual=round(act_cov, 3),
                        recalls=dict(nat=r_nat, act=r_act, ora=r_ora, bm25=r_bm, rnd=r_rnd, nr=r_nr),
                    ))

            tot_f = k * len(k_items)
            k_rec = dict(
                k=k, n=len(k_items),
                recall_pct={c: round(100.0 * mean_safe(recalls[c]), 2) for c in cond_names},
                exact_all_k_pct={c: round(100.0 * mean_safe(exacts[c]), 2) for c in cond_names},
                coverage_pct={c: round(100.0 * mean_safe(covs[c]), 2) for c in covs},
                mean_sel_toks={c: round(mean_safe(sels_n[c]), 1) for c in sels_n},
                routing_miss_pct=round(100.0 * route_miss_facts / max(1, tot_f), 2),
                readout_fail_given_cov_pct=round(100.0 * readout_fail_given_cov / max(1, cov_facts_tot), 2),
            )
            by_k[f"k={k}"] = k_rec
            r = k_rec["recall_pct"]
            print(f"  [EvDensity {md:8s} k={k}] Recall: Nat={r['native_gpu']:5.1f}% | PCCM={r['pccm_actual']:5.1f}% (cov={k_rec['coverage_pct']['pccm_actual']:5.1f}%, sel={k_rec['mean_sel_toks']['pccm_actual']:.0f}) "
                  f"| Ora={r['pccm_oracle']:5.1f}% | BM25={r['pccm_bm25']:5.1f}% (cov={k_rec['coverage_pct']['pccm_bm25']:5.1f}%) | Rnd={r['pccm_random']:5.1f}% | NR={r['pccm_noread']:5.1f}%", flush=True)
        out["modes"][md] = by_k
    return out


# ==================== 2D. LEGACY PASSIVE MULTI-SESSION VRAM HELPER ====================
def run_multisession_benchmark(
    lm, pool, router, cfg: PCCMConfig, tokenizer, paths: Dict[str, Path],
    ctx_len: int = 32768, max_sessions: int = 16,
) -> Dict:
    base = lm.get_base_model()
    bg_ids = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=60000)
    prompt = (bg_ids * ((ctx_len // len(bg_ids)) + 2))[:ctx_len]
    out: Dict = dict(ctx_len=ctx_len, max_sessions=max_sessions, results={})
    for sys_name in ("native_gpu", "quest_40p", "pccm_l1_prod"):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        live, vram_curve, oom_at = [], [], None
        for idx in range(1, max_sessions + 1):
            try:
                if sys_name == "pccm_l1_prod":
                    s = PCCML1Session(lm, pool, router, tokenizer, pref_tok=16, cfg=cfg,
                                      selector="hier_merge_z", gate_off=False, fixed_budget=None)
                    st = s.prepare_turn(prompt)
                    del st
                else:
                    with lm.disable_adapter():
                        s = NativeGPUPrefixSession(base) if sys_name == "native_gpu" else QuestSession(base)
                        lg = s.prefill_delta(prompt)
                        del lg
                live.append(s)
                torch.cuda.synchronize()
                vram_curve.append(dict(
                    sessions=idx,
                    alloc_mib=round(torch.cuda.memory_allocated() / 1048576.0, 1),
                    reserved_mib=round(torch.cuda.memory_reserved() / 1048576.0, 1),
                    peak_mib=round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
                    cpu_rss_mib=get_cpu_rss_mib(),
                ))
            except torch.cuda.OutOfMemoryError:
                oom_at = idx
                break
        out["results"][sys_name] = dict(max_fit=len(live), oom_at=oom_at, vram_curve=vram_curve)
        print(f"  [MultiSession {sys_name:12s} @{ctx_len//1024}K] max_fit={len(live)}/{max_sessions} (oom_at={oom_at})", flush=True)
        del live; gc.collect(); torch.cuda.empty_cache()
    return out


# ==================== 3. MODE: STRICTLY SEALED ONE-SHOT HELD-OUT SUITE (BLIND ISOLATED + RESUME) ====================
def run_sealed_heldout_eval(
    lm, pool, router, cfg: Optional[PCCMConfig], tokenizer, paths: Dict[str, Path],
    system: str = "pccm_l1", per_task: int = 30, unlock_heldout: bool = False,
    lineage_manifest_path: Optional[Path] = None,
    heldout_split: str = "primary",
    include_exploratory: bool = False,
    longbench_only: bool = False,
    blind_mode: bool = True,
    item_timeout_s: float = FROZEN_ITEM_TIMEOUT_S,
    out_path: Optional[Path] = None, item_log: Optional[ItemLogger] = None,
    heartbeat_path: Optional[Path] = None,
    supervisor_pid: Optional[int] = None,
    supervisor_token: Optional[str] = None,
) -> Dict:
    """ONE-SHOT Strictly Unseen Held-Out Evaluation (Pre-Registered, Blind-Isolated, Crash-Safe Resume):
      - Loads confirmed tasks strictly from frozen `lineage_manifest_v2.json` (SHA-256 verified before launch!).
      - In `blind_mode=True` (DEFAULT for official held-out!):
          * NEVER prints any score/accuracy/F1/ROUGE during inference!
          * NEVER writes `gold`, `all_classes`, `score`, or `doc_cluster` into `.items.jsonl` or `.json`!
          * Only writes raw predictions, completion status (`ok|empty_output|oom|timeout|error`),
            64-hex `prompt_sha256`, and timing; ALL 10 systems are unblinded & scored together in one
            atomic pass by `pccm/score_heldout_paired.py` using locked upstream `metrics.py`!
      - Enforces per-item wall-clock timeout (`item_timeout_s`) and verifies `prompt_sha256` on every
        resumed item. MT replay uses exact `decode(..., forced_tokens=toks, update_cache=True)` on
        Native/SnapKV/Quest!
    """
    if not unlock_heldout:
        raise RuntimeError("Refusing to run Held-Out without explicit split-specific unlock flag!")
    if lineage_manifest_path is None:
        raise ValueError("Refusing to run Held-Out without frozen `--lineage-manifest`!")
    item_timeout_s = require_finite_positive_float(item_timeout_s, "item_timeout_s")
    man = load_lineage_manifest(lineage_manifest_path)
    base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
    core = base.model
    dec_layers = extract_dec_layers(core)
    base_eos_ids = get_eos_ids(tokenizer)
    samsum_nl_id = get_samsum_newline_token_id(tokenizer)
    ho_haystack = (
        None
        if longbench_only
        else build_disjoint_heldout_haystack(
            paths["longbench_dir"], tokenizer, manifest_path=lineage_manifest_path,
        )
    )

    spec_by_task = {sp[0]: sp for sp in LB_16_SPECS}
    if heldout_split == "primary":
        confirm_tasks = list(man["eligible_tasks"])
        suite_name = f"longbench_v1_confirmative_{len(confirm_tasks)}task_subset_g1_{len(confirm_tasks)}"
    elif heldout_split == "secondary":
        confirm_tasks = list(man["secondary_eligible_tasks"])
        suite_name = f"longbench_v1_secondary_stage4_{len(confirm_tasks)}task_subset"
    else:
        raise ValueError(f"Unknown heldout_split={heldout_split!r}")

    res: Dict = dict(
        system=system,
        per_task=per_task,
        heldout_split=heldout_split,
        heldout_seed=HELDOUT_SEED,
        blind_mode=bool(blind_mode),
        blind_status=("SEALED_AWAITING_ALL_SYSTEMS_UNBLIND" if blind_mode else "UNBLINDED_LOCAL"),
        single_turn_budget_max=(int(cfg.budget_max) if cfg is not None else None),
        multiturn_turn0_cap=(int(cfg.turn0_budget_cap) if cfg is not None else None),
        item_timeout_s=float(item_timeout_s),
        lineage_manifest_sha256=sha256_file(lineage_manifest_path),
        upstream_longbench_commit=UPSTREAM_LONGBENCH_COMMIT,
        suite_name=suite_name,
        confirmative_tasks=confirm_tasks,
        exploratory_tasks=list(man.get("ineligible_tasks", [])),
        metrics_protocol="pinned_upstream_thudm_longbench_2e00731_qwen_chat_adaptation",
        longbench={},
        longbench_exploratory={},
        synthetic={},
    )

    def _gen_single(p_ids, pt, max_new, task_name: str = ""):
        use_nl_stop = task_name in LB_NEWLINE_STOP_TASKS
        eos_cur = (base_eos_ids | {samsum_nl_id}) if use_nl_stop else base_eos_ids
        min_nt = 1 if use_nl_stop else 0

        def _exec_under_deadline(deadline: float):
            if system == "pccm_l1":
                if len(p_ids) > 20000:
                    engine_path = "pccm_l1_turn0_streaming"
                    sess_tmp = PCCML1Session(
                        lm, pool, router, tokenizer, pref_tok=pt, cfg=cfg,
                        turn0_budget_cap=cfg.budget_max, l1_cap=max(cfg.l1_cap, cfg.budget_max + 600),
                    )
                    st, tp = timed_call(sess_tmp.prepare_turn, p_ids)
                    del sess_tmp
                else:
                    engine_path = "pccm_single_turn"
                    st, tp = timed_call(prefill_pccm_single_turn, lm, pool, router, p_ids, pt, cfg=cfg, tokenizer=tokenizer)
                if time.perf_counter() > deadline:
                    del st; torch.cuda.empty_cache()
                    raise TimeoutError("Item prefill wall-clock timeout exceeded")
                sel_n = len(st["sel"])
                toks_b, td = timed_call(
                    decode_batch_pccm_exact, core, base, dec_layers, [st], eos_cur,
                    cfg=cfg, max_new_tokens=max_new, min_new_tokens=min_nt, deadline_perf=deadline,
                )
                del st; torch.cuda.empty_cache()
                if time.perf_counter() > deadline:
                    raise TimeoutError("Item decode post-sync wall-clock timeout exceeded")
                gen = toks_b[0]
                sr = "max_new" if len(gen) >= max_new else "eos"
                return gen, sel_n, tp, td, sr, engine_path, "ok", None
            engine_path = f"baseline_{system}"
            with lm.disable_adapter() if hasattr(lm, "disable_adapter") else torch.no_grad():
                if system == "native_gpu": s = NativeGPUPrefixSession(base)
                elif system == "snapkv_2560": s = SnapKVSession(base, kv_budget=2560)
                elif system == "quest_40p": s = QuestSession(base, page_size=32, topk_pages=40, local_win=512)
                else: raise ValueError(system)
                lg, tp = timed_call(s.prefill_delta, p_ids)
                if time.perf_counter() > deadline:
                    del s, lg; torch.cuda.empty_cache()
                    raise TimeoutError("Item prefill wall-clock timeout exceeded")
                toks, td = timed_call(
                    s.decode, lg, eos_cur, max_new_tokens=max_new, update_cache=False,
                    min_new_tokens=min_nt, deadline_perf=deadline,
                )
                del s, lg; torch.cuda.empty_cache()
                if time.perf_counter() > deadline:
                    raise TimeoutError("Item decode post-sync wall-clock timeout exceeded")
                sr = "max_new" if len(toks) >= max_new else "eos"
                return toks, (len(p_ids) if system == "native_gpu" else None), tp, td, sr, engine_path, "ok", None

        try:
            return run_with_hard_timeout(item_timeout_s, _exec_under_deadline)
        except UnstoppedTimeoutWorkerError:
            raise
        except TimeoutError as exc:
            gc.collect(); torch.cuda.empty_cache()
            return [], 0, 0.0, 0.0, "timeout", f"{system}_timeout", "timeout", str(exc)[:300]
        except torch.cuda.OutOfMemoryError as exc:
            gc.collect(); torch.cuda.empty_cache()
            return [], 0, 0.0, 0.0, "oom", f"{system}_oom", "oom", str(exc)[:300]
        except Exception as exc:
            gc.collect(); torch.cuda.empty_cache()
            return [], 0, 0.0, 0.0, "error", f"{system}_err", "error", str(exc)[:300]

    def _write_heartbeat(active: bool, meta: Optional[Dict] = None):
        if heartbeat_path is None:
            if blind_mode and sys.platform.startswith("linux"):
                raise RuntimeError("SUPERVISOR_REQUIRED: blind heldout execution requires active supervisor heartbeat!")
            return
        if supervisor_pid is not None and sys.platform.startswith("linux"):
            if os.getppid() != int(supervisor_pid):
                raise RuntimeError(
                    f"SUPERVISOR_LOST: parent supervisor PID {supervisor_pid} is gone (ppid={os.getppid()}); halting item dispatch!"
                )
        payload = dict(
            active=bool(active),
            pid=os.getpid(),
            supervisor_pid=(int(supervisor_pid) if supervisor_pid is not None else None),
            supervisor_token=supervisor_token,
            out_path=(str(out_path.resolve()) if out_path is not None else None),
            heldout_split=heldout_split,
            updated_epoch_s=time.time(),
        )
        if meta:
            payload.update(meta)
        atomic_json(heartbeat_path, payload)

    def _run_lb_task_list(task_names: Sequence[str], split_name: str, target_dict: Dict) -> Tuple[List[float], List[float]]:
        all_sc, nondev_sc = [], []
        for task in task_names:
            _, cat, _, max_new, max_ctx, metric, tmpl = spec_by_task[task]
            items, chosen_idx = select_strictly_unseen_longbench(
                paths["longbench_dir"] / f"{task}.jsonl",
                per_task=per_task, unlock_heldout=True,
                manifest_path=lineage_manifest_path, split=split_name,
            )
            scs, scs_untrunc, sels, tp_t, td_t = [], [], [], 0.0, 0.0
            n_trunc = n_ok = n_empty = n_oom = n_timeout = n_err = 0
            for it in items:
                ex_id = str(it.get("_id", f"{task}_line_{it.get('_line_idx')}"))
                p_ids, pt, raw_l, trunc = _format_lb_item(tokenizer, task, tmpl, max_ctx, it)
                p_sha = prompt_sha256_hex(p_ids)
                prev = item_log.get_completed_verified(task, ex_id, p_sha, turn=0) if item_log is not None else None
                if prev is not None:
                    st_str = str(prev.get("status", "ok"))
                    sel_n = prev.get("sel_len")
                    tp, td = float(prev.get("prefill_s", 0.0)), float(prev.get("decode_s", 0.0))
                    sc = float(prev.get("score", 0.0)) if (not blind_mode) else 0.0
                else:
                    _write_heartbeat(True, dict(
                        run_id=(item_log.run_id if item_log is not None else "unknown"),
                        system=system, task=task, split=split_name, example_id=ex_id,
                        line_idx=it.get("_line_idx"), prompt_sha256=p_sha,
                        raw_len=raw_l, prompt_len=len(p_ids), truncated=trunc,
                        started_epoch_s=time.time(),
                    ))
                    toks, sel_n, tp, td, sr, eng_p, st_str, err_m = _gen_single(p_ids, pt, max_new, task_name=task)
                    raw_pred = tokenizer.decode(toks, skip_special_tokens=True) if st_str == "ok" else ""
                    if st_str == "ok" and raw_pred.strip() == "":
                        st_str = "empty_output"
                    rec = dict(
                        task=task, split=split_name, example_id=ex_id, line_idx=it.get("_line_idx"),
                        prompt_sha256=p_sha,
                        raw_len=raw_l, prompt_len=len(p_ids), truncated=trunc,
                        gen_toks=len(toks), stop_reason=sr, status=st_str, error_msg=err_m,
                        engine_path=eng_p, raw_pred=raw_pred,
                        sel_len=sel_n, prefill_s=round(tp, 4), decode_s=round(td, 4),
                    )
                    if not blind_mode:
                        sc = (
                            score_lb_metric(metric, raw_pred, it["answers"], it.get("all_classes"), task=task)
                            if st_str == "ok" else 0.0
                        )
                        rec.update(dict(
                            doc_cluster=it.get("_doc_cluster"),
                            pred=raw_pred.strip(),
                            gold=it["answers"],
                            all_classes=it.get("all_classes"),
                            score=round(sc, 6),
                        ))
                    else:
                        sc = 0.0
                    if item_log is not None:
                        item_log.log(rec)
                    _write_heartbeat(False)
                n_trunc += int(trunc)
                if st_str == "ok": n_ok += 1
                elif st_str == "empty_output": n_empty += 1
                elif st_str == "oom": n_oom += 1
                elif st_str == "timeout": n_timeout += 1
                else: n_err += 1
                if not blind_mode:
                    scs.append(sc)
                    if not trunc:
                        scs_untrunc.append(sc)
                if sel_n is not None:
                    sels.append(sel_n)
                tp_t += tp; td_t += td

            n_infra_fail = n_oom + n_timeout + n_err
            t_rec = dict(
                category=cat, n=len(items), n_truncated=n_trunc,
                n_ok=n_ok, n_empty=n_empty, n_oom=n_oom, n_timeout=n_timeout, n_error=n_err,
                n_infra_failed=n_infra_fail,
                mean_sel=(round(mean_safe(sels), 1) if sels else None),
                prefill_s=round(tp_t, 2), decode_s=round(td_t, 2), line_indices=chosen_idx,
            )
            if not blind_mode:
                sc_pct = round(100.0 * mean_safe(scs), 2)
                all_sc.append(sc_pct)
                if task not in DEV_LB_TASKS:
                    nondev_sc.append(sc_pct)
                t_rec["score"] = sc_pct
                if task == "passage_count":
                    t_rec["score_untruncated_only"] = (round(100.0 * mean_safe(scs_untrunc), 2) if scs_untrunc else None)
                    t_rec["n_untruncated"] = len(scs_untrunc)
                print(f"  [HO LB {split_name:4s} {task:20s}] {sc_pct:6.2f}% (n={len(items)}, trunc={n_trunc}, fail={n_infra_fail}, sel={t_rec['mean_sel']})", flush=True)
            else:
                print(f"  [HO BLIND {split_name:4s} {task:20s}] done={len(items)}/{len(items)} | ok={n_ok} empty={n_empty} oom={n_oom} timeout={n_timeout} err={n_err} | trunc={n_trunc} | sel={t_rec['mean_sel']} | pref={tp_t:.1f}s dec={td_t:.1f}s", flush=True)
            target_dict[task] = t_rec
            if out_path is not None:
                atomic_json(out_path, res)
        return all_sc, nondev_sc

    # A) Confirmed LongBench v1 split (`G1-14`: 14 x 30 = 420 items for primary!)
    all_scores, nondev_scores = _run_lb_task_list(confirm_tasks, heldout_split, res["longbench"])
    res["longbench_confirmative_summary"] = dict(
        macro_score=(None if blind_mode else round(mean_safe(all_scores), 2)),
        non_dev_macro=(None if blind_mode else round(mean_safe(nondev_scores), 2)),
        n_tasks=len(confirm_tasks),
        total_items=sum(v["n"] for v in res["longbench"].values()),
        total_ok=sum(v["n_ok"] for v in res["longbench"].values()),
        total_empty=sum(v["n_empty"] for v in res["longbench"].values()),
        total_infra_failed=sum(v["n_infra_failed"] for v in res["longbench"].values()),
    )
    res["longbench_complete"] = True

    if include_exploratory and man.get("ineligible_tasks"):
        _run_lb_task_list(man["ineligible_tasks"], "exploratory", res["longbench_exploratory"])

    if longbench_only:
        return res

    # B) Disjoint-Haystack MK-NIAH-16K/32K/64K + VT-8K (also blind-isolated when blind_mode=True!)
    for niah_lbl, tgt_l, n_it, kp, sd_off in (
        ("mk_niah_16k", 15600, 24, "HOKEY", 0),
        ("mk_niah_32k", 29500, 16, "HO32K", 31),
        ("mk_niah_64k", 60000, 12, "HO64K", 67),
    ):
        niah_suite = build_mk_niah_suite(tokenizer, ho_haystack, target_len=tgt_l, n_items=n_it, seed=HELDOUT_SEED + sd_off, key_prefix=kp)
        nh_sub = nh_uniq = nh_fmt = n_ok = n_empty = n_infra = 0
        plens = []
        for it in niah_suite:
            ex_id = str(it["id"])
            p_ids, gold = it["prompt_ids"], str(it["answer"])
            p_sha = prompt_sha256_hex(p_ids)
            plens.append(len(p_ids))
            prev = item_log.get_completed_verified(niah_lbl, ex_id, p_sha, turn=0) if item_log is not None else None
            if prev is not None:
                st_str = str(prev.get("status", "ok"))
                ok_sub = int(float(prev.get("substring_hit", 0.0)) > 0.5) if (not blind_mode) else 0
                ok_uniq = int(float(prev.get("unique_num_exact", 0.0)) > 0.5) if (not blind_mode) else 0
                ok_fmt = int(float(prev.get("strict_format", 0.0)) > 0.5) if (not blind_mode) else 0
            else:
                pt = find_prefix_sink_tokens(p_ids, tokenizer)
                toks, sel_n, tp, td, sr, eng_p, st_str, err_m = _gen_single(p_ids, pt, 32, task_name=niah_lbl)
                raw_pred = tokenizer.decode(toks, skip_special_tokens=True) if st_str == "ok" else ""
                if st_str == "ok" and raw_pred.strip() == "":
                    st_str = "empty_output"
                rec = dict(
                    task=niah_lbl, example_id=ex_id, item_id=ex_id,
                    prompt_sha256=p_sha, prompt_len=len(p_ids),
                    gen_toks=len(toks), stop_reason=sr, status=st_str, error_msg=err_m,
                    engine_path=eng_p, raw_pred=raw_pred,
                    sel_len=sel_n, prefill_s=round(tp, 4), decode_s=round(td, 4),
                )
                if not blind_mode:
                    mk = score_mk_niah_strict(raw_pred, gold) if st_str == "ok" else dict(unique_num_exact=0.0, strict_format=0.0, substring_hit=0.0)
                    ok_sub, ok_uniq, ok_fmt = int(mk["substring_hit"]), int(mk["unique_num_exact"]), int(mk["strict_format"])
                    rec.update(dict(
                        pred=raw_pred.strip(), gold=gold, score=float(ok_uniq),
                        unique_num_exact=float(ok_uniq), strict_format=float(ok_fmt), substring_hit=float(ok_sub),
                    ))
                else:
                    ok_sub = ok_uniq = ok_fmt = 0
                if item_log is not None:
                    item_log.log(rec)
            if st_str == "ok": n_ok += 1
            elif st_str == "empty_output": n_empty += 1
            else: n_infra += 1
            nh_sub += ok_sub; nh_uniq += ok_uniq; nh_fmt += ok_fmt
        t_syn = dict(
            total=n_it, n_ok=n_ok, n_empty=n_empty, n_infra_failed=n_infra,
            prompt_len_mean=round(mean_safe(plens), 1), prompt_len_min=min(plens), prompt_len_max=max(plens),
        )
        if not blind_mode:
            t_syn.update(dict(
                unique_num_hits=nh_uniq, strict_format_hits=nh_fmt, substring_hits=nh_sub,
                unique_num_acc=round(100.0 * nh_uniq / float(n_it), 2),
                strict_format_acc=round(100.0 * nh_fmt / float(n_it), 2),
                substring_acc=round(100.0 * nh_sub / float(n_it), 2),
            ))
            print(f"  [HO {niah_lbl.upper():12s}] uniq={nh_uniq}/{n_it} ({t_syn['unique_num_acc']:.2f}%) | fmt={nh_fmt}/{n_it} | fail={n_infra}", flush=True)
        else:
            print(f"  [HO BLIND {niah_lbl.upper():10s}] done={n_it}/{n_it} | ok={n_ok} empty={n_empty} fail={n_infra}", flush=True)
        res["synthetic"][niah_lbl] = t_syn
        if out_path is not None:
            atomic_json(out_path, res)

    vt8 = build_vt_suite(tokenizer, ho_haystack, target_len=7800, n_items=24, seed=HELDOUT_SEED)
    vt_rec, vt_ex, vt_f1 = [], [], []
    vt_ok = vt_empty = vt_infra = 0
    for it in vt8:
        ex_id = str(it["id"])
        p_ids = it["prompt_ids"]
        p_sha = prompt_sha256_hex(p_ids)
        prev = item_log.get_completed_verified("vt_8k", ex_id, p_sha, turn=0) if item_log is not None else None
        if prev is not None:
            st_str = str(prev.get("status", "ok"))
            vm = dict(recall=float(prev.get("recall", 0.0)), exact_set=float(prev.get("exact_set", 0.0)), f1=float(prev.get("f1", 0.0)))
        else:
            pt = find_prefix_sink_tokens(p_ids, tokenizer)
            toks, sel_n, tp, td, sr, eng_p, st_str, err_m = _gen_single(p_ids, pt, 48, task_name="vt_8k")
            raw_pred = tokenizer.decode(toks, skip_special_tokens=True) if st_str == "ok" else ""
            if st_str == "ok" and raw_pred.strip() == "":
                st_str = "empty_output"
            rec = dict(
                task="vt_8k", example_id=ex_id, item_id=ex_id,
                prompt_sha256=p_sha, prompt_len=len(p_ids),
                gen_toks=len(toks), stop_reason=sr, status=st_str, error_msg=err_m,
                engine_path=eng_p, raw_pred=raw_pred, sel_len=sel_n,
                prefill_s=round(tp, 4), decode_s=round(td, 4),
            )
            if not blind_mode:
                vm = score_vt_metrics(raw_pred.strip(), it["answer"]) if st_str == "ok" else dict(recall=0.0, exact_set=0.0, f1=0.0, pred_vars=[])
                rec.update(dict(pred=raw_pred.strip(), gold=it["answer"], score=float(vm["exact_set"]), **vm))
            else:
                vm = dict(recall=0.0, exact_set=0.0, f1=0.0)
            if item_log is not None:
                item_log.log(rec)
        if st_str == "ok": vt_ok += 1
        elif st_str == "empty_output": vt_empty += 1
        else: vt_infra += 1
        if not blind_mode:
            vt_rec.append(vm["recall"]); vt_ex.append(vm["exact_set"]); vt_f1.append(vm["f1"])
    vt_syn = dict(total=24, n_ok=vt_ok, n_empty=vt_empty, n_infra_failed=vt_infra)
    if not blind_mode:
        vt_syn.update(dict(
            recall_pct=round(100.0 * mean_safe(vt_rec), 2),
            exact_set_pct=round(100.0 * mean_safe(vt_ex), 2),
            f1_pct=round(100.0 * mean_safe(vt_f1), 2),
        ))
        print(f"  [HO VT-8K       ] recall={vt_syn['recall_pct']:.2f}% | exact_set={vt_syn['exact_set_pct']:.2f}% | f1={vt_syn['f1_pct']:.2f}% | fail={vt_infra}", flush=True)
    else:
        print(f"  [HO BLIND VT-8K     ] done=24/24 | ok={vt_ok} empty={vt_empty} fail={vt_infra}", flush=True)
    res["synthetic"]["vt_8k"] = vt_syn
    if out_path is not None:
        atomic_json(out_path, res)

    # C) Disjoint-Haystack MT-20K (6 sessions x 6 turns = 36 turns, EXACT decode forced-token replay!)
    mt20 = build_multiturn_sessions(tokenizer, ho_haystack, n_sessions=6, doc_len=19200, seed=HELDOUT_SEED, code_prefix="HO20")
    ok_tot, per_t, sess_scores = 0, [0] * 6, []
    cold_s, warm_s, warm_n = 0.0, 0.0, 0
    mt_done_turns = 0
    for sess_spec in mt20:
        sid = str(sess_spec["id"])
        s_ok = 0
        all_prev = [
            item_log.get_completed("ho_mt_20k", sid, turn=ti) if item_log is not None else None
            for ti in range(len(sess_spec["turns"]))
        ]
        if all(p is not None for p in all_prev):
            for ti, prev in enumerate(all_prev):
                mt_done_turns += 1
                tp = float(prev.get("prefill_s", 0.0))
                if ti == 0: cold_s += tp
                else: warm_s += tp; warm_n += 1
                if not blind_mode:
                    ok = int(float(prev.get("score", 0.0)) > 0.5)
                    ok_tot += ok; s_ok += ok; per_t[ti] += ok
            sess_scores.append(s_ok)
            continue

        if system == "pccm_l1":
            full_ids, sess, prev_rl = [], None, 0
            for ti, (u_msg, truth) in enumerate(sess_spec["turns"]):
                if ti == 0:
                    full_ids = format_chat_ids(tokenizer, u_msg, max_tokens=22000)
                    P0 = find_prefix_sink_tokens(full_ids, tokenizer)
                    sess = PCCML1Session(lm, pool, router, tokenizer, pref_tok=P0, cfg=cfg)
                else:
                    full_ids.extend(format_followup_turn_ids(tokenizer, u_msg))
                p_sha = prompt_sha256_hex(full_ids)
                prev = item_log.get_completed_verified("ho_mt_20k", sid, p_sha, turn=ti) if item_log is not None else None
                st, tp_live = timed_call(sess.prepare_turn, full_ids, prev_reply_len=prev_rl)
                if prev is not None and prev.get("reply_toks") is not None:
                    toks = [int(t) for t in prev["reply_toks"]]
                    ok = int(float(prev.get("score", 0.0)) > 0.5) if (not blind_mode) else 0
                    tp = float(prev.get("prefill_s", tp_live))
                else:
                    toks_b, td = timed_call(decode_batch_pccm_exact, core, base, dec_layers, [st], base_eos_ids, cfg=cfg, max_new_tokens=180)
                    toks = toks_b[0]
                    tp = tp_live
                    if toks and toks[-1] in base_eos_ids:
                        toks = toks[:-1]
                    raw_p = tokenizer.decode(toks, skip_special_tokens=True)
                    st_str = "empty_output" if raw_p.strip() == "" else "ok"
                    rec = dict(
                        task="ho_mt_20k", example_id=sid, item_id=f"{sid}_t{ti}", turn=ti,
                        prompt_sha256=p_sha, prompt_len=len(full_ids),
                        gen_toks=len(toks), reply_toks=toks, status=st_str,
                        raw_pred=raw_p, sel_len=len(st["sel"]),
                        prefill_s=round(tp, 4), decode_s=round(td, 4),
                    )
                    if not blind_mode:
                        pred = extract_final_number(raw_p.strip())
                        ok = int(pred is not None and abs(pred - truth) < 1e-2)
                        rec.update(dict(pred_num=pred, gold_num=truth, score=float(ok)))
                    else:
                        ok = 0
                    if item_log is not None:
                        item_log.log(rec)
                mt_done_turns += 1
                if ti == 0: cold_s += tp
                else: warm_s += tp; warm_n += 1
                ok_tot += ok; s_ok += ok; per_t[ti] += ok
                full_ids.extend(toks); prev_rl = len(toks)
                del st; torch.cuda.empty_cache()
            del sess
        else:
            with lm.disable_adapter() if hasattr(lm, "disable_adapter") else torch.no_grad():
                if system == "native_gpu": s = NativeGPUPrefixSession(base)
                elif system == "snapkv_2560": s = SnapKVSession(base, kv_budget=2560)
                elif system == "quest_40p": s = QuestSession(base, page_size=32, topk_pages=40, local_win=512)
                else: raise ValueError(system)
                full_ids_track: List[int] = []
                for ti, (u_msg, truth) in enumerate(sess_spec["turns"]):
                    d_ids = format_chat_ids(tokenizer, u_msg, max_tokens=22000) if ti == 0 else format_followup_turn_ids(tokenizer, u_msg)
                    full_ids_track.extend(d_ids)
                    p_sha = prompt_sha256_hex(full_ids_track)
                    prev = item_log.get_completed_verified("ho_mt_20k", sid, p_sha, turn=ti) if item_log is not None else None
                    lg, tp_live = timed_call(s.prefill_delta, d_ids)
                    if prev is not None and prev.get("reply_toks") is not None:
                        toks = [int(t) for t in prev["reply_toks"]]
                        if toks:
                            # Exact decode-path forced-token replay (NO extra SnapKV eviction; exact Quest sparse decode!)
                            _ = s.decode(lg, base_eos_ids, update_cache=True, forced_tokens=toks)
                        ok = int(float(prev.get("score", 0.0)) > 0.5) if (not blind_mode) else 0
                        tp = float(prev.get("prefill_s", tp_live))
                    else:
                        toks, td = timed_call(s.decode, lg, base_eos_ids, max_new_tokens=180, update_cache=True)
                        tp = tp_live
                        raw_p = tokenizer.decode(toks, skip_special_tokens=True)
                        st_str = "empty_output" if raw_p.strip() == "" else "ok"
                        rec = dict(
                            task="ho_mt_20k", example_id=sid, item_id=f"{sid}_t{ti}", turn=ti,
                            prompt_sha256=p_sha, prompt_len=len(full_ids_track),
                            gen_toks=len(toks), reply_toks=toks, status=st_str,
                            raw_pred=raw_p, prefill_s=round(tp, 4), decode_s=round(td, 4),
                        )
                        if not blind_mode:
                            pred = extract_final_number(raw_p.strip())
                            ok = int(pred is not None and abs(pred - truth) < 1e-2)
                            rec.update(dict(pred_num=pred, gold_num=truth, score=float(ok)))
                        else:
                            ok = 0
                        if item_log is not None:
                            item_log.log(rec)
                    mt_done_turns += 1
                    if ti == 0: cold_s += tp
                    else: warm_s += tp; warm_n += 1
                    ok_tot += ok; s_ok += ok; per_t[ti] += ok
                    full_ids_track.extend(toks)
                del s
        sess_scores.append(s_ok)
        gc.collect(); torch.cuda.empty_cache()
    mt_syn = dict(
        total=36, completed_turns=mt_done_turns,
        cold_ttft_s=round(cold_s / 6.0, 3), warm_ttft_s=round(warm_s / max(1, warm_n), 3),
    )
    if not blind_mode:
        mt_syn.update(dict(score=ok_tot, per_turn=per_t, session_scores=sess_scores))
        print(f"  [HO MT-20K      ] {ok_tot}/36 {per_t} (sess={sess_scores}) | cold={mt_syn['cold_ttft_s']}s | warm={mt_syn['warm_ttft_s']}s", flush=True)
    else:
        print(f"  [HO BLIND MT-20K    ] completed_turns={mt_done_turns}/36 | cold={mt_syn['cold_ttft_s']}s | warm={mt_syn['warm_ttft_s']}s", flush=True)
    res["synthetic"]["mt_20k"] = mt_syn
    return res


ITEM_LOG_MODES = {"dev", "diag_replay", "ev_density", "heldout"}


def _verify_live_supervisor_handshake(
    out_path: Path,
    heartbeat_path: Optional[str],
    supervisor_pid: Optional[int],
    supervisor_token: Optional[str],
) -> None:
    """Verify this `--mode heldout` process was launched by and is actively bound to a live
    `pccm/run_heldout_supervised.py` parent holding the exclusive OS lock on `.supervisor.lock`!
    """
    if not heartbeat_path:
        raise RuntimeError(
            "BLOCKED: `--mode heldout` REQUIRES active supervisor (`--heartbeat-file`, `--supervisor-pid`, `--supervisor-token`)! "
            "Launch via `python -m pccm.run_heldout_supervised`! Zero files touched."
        )
    if supervisor_pid is None or int(supervisor_pid) <= 0:
        raise RuntimeError("BLOCKED: `--mode heldout` REQUIRES positive `--supervisor-pid`! Zero files touched.")
    if not isinstance(supervisor_token, str) or len(supervisor_token) < 32:
        raise RuntimeError("BLOCKED: `--mode heldout` REQUIRES valid `--supervisor-token`! Zero files touched.")
    out_res = Path(out_path).resolve()
    hb_res = Path(heartbeat_path).resolve()
    exp_hb = out_res.with_suffix(".heartbeat.json").resolve()
    if hb_res != exp_hb:
        raise RuntimeError(
            f"BLOCKED: `--heartbeat-file` ({hb_res}) MUST match canonical supervisor heartbeat ({exp_hb})!"
        )
    sup_pid = int(supervisor_pid)
    if os.getppid() != sup_pid:
        raise RuntimeError(
            f"BLOCKED: `--supervisor-pid` ({sup_pid}) != actual parent PID ({os.getppid()})! Must be launched by active supervisor."
        )
    try:
        os.kill(sup_pid, 0)
    except OSError as exc:
        raise RuntimeError(f"BLOCKED: parent supervisor PID {sup_pid} is not alive: {exc}") from exc

    info_p = out_res.with_suffix(".supervisor.json")
    lock_p = out_res.with_suffix(".supervisor.lock")
    if not info_p.exists() or not lock_p.exists():
        raise RuntimeError(
            f"BLOCKED: missing live supervisor handshake files ({info_p.name} / {lock_p.name})! Zero files touched."
        )
    info = json.loads(info_p.read_text(encoding="utf-8"))
    if (
        info.get("supervisor_pid") != sup_pid
        or info.get("supervisor_token") != supervisor_token
        or info.get("out_path") != str(out_res)
        or info.get("heartbeat_path") != str(hb_res)
    ):
        raise RuntimeError(f"BLOCKED: supervisor handshake metadata mismatch in {info_p}!")

    # Probe kernel lock non-blockingly: MUST fail with BlockingIOError (proving live supervisor holds OS lock!)
    if os.name != "nt":
        import ctypes
        import fcntl
        with lock_p.open("a+") as lf:
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # Good: live supervisor holds the exclusive lock!
            else:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                raise RuntimeError(
                    f"BLOCKED: {lock_p} is NOT locked by an active supervisor process! Launch via `run_heldout_supervised.py`."
                )
        # Arm Linux PR_SET_PDEATHSIG=SIGKILL (FAIL-CLOSED: any load error or non-zero rc BLOCKS startup!)
        if sys.platform.startswith("linux"):
            try:
                libc = ctypes.CDLL("libc.so.6")
                rc = libc.prctl(1, int(signal.SIGKILL), 0, 0, 0)
            except Exception as exc:
                raise RuntimeError(
                    f"BLOCKED: failed to arm Linux prctl(PR_SET_PDEATHSIG, SIGKILL): {exc}"
                ) from exc
            if rc != 0:
                raise RuntimeError(
                    f"BLOCKED: Linux prctl(PR_SET_PDEATHSIG, SIGKILL) failed with rc={rc!r}!"
                )
            if os.getppid() != sup_pid:
                raise RuntimeError(
                    f"BLOCKED: parent supervisor PID {sup_pid} exited during handshake (ppid={os.getppid()})!"
                )


def validate_cli_args_pre_io(args) -> None:
    """Auth-first & split-specific pre-registration check BEFORE opening ANY output/lock/JSONL file!"""
    _ = require_finite_positive_float(getattr(args, "item_timeout_s", FROZEN_ITEM_TIMEOUT_S), "item_timeout_s")
    if args.mode == "heldout":
        if not sys.platform.startswith("linux"):
            raise RuntimeError(
                f"BLOCKED: Stage 1.2 official `--mode heldout` is Linux-only (current platform={sys.platform!r}); "
                "requires POSIX SIGALRM + Linux process supervisor for guaranteed post-timeout isolation! Zero files touched."
            )
        split = getattr(args, "heldout_split", "primary")
        if split == "primary":
            if not getattr(args, "unlock_heldout_primary", False):
                raise RuntimeError(
                    "BLOCKED: `--mode heldout --heldout-split primary` requires explicit `--unlock-heldout-primary`! Zero files touched."
                )
        elif split == "secondary":
            if not getattr(args, "unlock_heldout_secondary", False):
                raise RuntimeError(
                    "BLOCKED: `--mode heldout --heldout-split secondary` requires explicit `--unlock-heldout-secondary` (Stage 4 ONLY)! Zero files touched."
                )
        else:
            raise ValueError(f"Unknown heldout_split={split!r}")
        if not args.lineage_manifest:
            raise ValueError(
                "BLOCKED: `--mode heldout` requires frozen `--lineage-manifest` (`lineage_manifest_v4.json`)! Zero files touched."
            )
        if not getattr(args, "release_manifest", None):
            raise ValueError(
                "BLOCKED: `--mode heldout` requires external `--release-manifest` (`stage12_release_manifest.json`)! Zero files touched."
            )
        exp_rel_sha = getattr(args, "expected_release_manifest_sha256", None)
        if exp_rel_sha is not None and not is_valid_sha256_hex(exp_rel_sha):
            raise ValueError(
                "BLOCKED: `--expected-release-manifest-sha256` must be a valid 64-hex digest! Zero files touched."
            )
        if args.overwrite:
            raise ValueError(
                "BLOCKED: `--overwrite` is forbidden on `--mode heldout`! Use `--resume` to recover or pick a new `--out`."
            )
        if not Path(args.lineage_manifest).exists():
            raise FileNotFoundError(f"Lineage manifest not found: {args.lineage_manifest}")
        if not Path(args.release_manifest).exists():
            raise FileNotFoundError(f"Release manifest not found: {args.release_manifest}")
        # Verify release manifest against FIXED external trusted lockfile (+ optional CLI digest) BEFORE ANY I/O!
        _ = load_and_verify_release_manifest(
            Path(args.release_manifest),
            expected_release_manifest_sha256=exp_rel_sha,
            verify_live_code=True,
        )
        # Mandatory active Linux supervisor handshake (blocks unsupervised launch BEFORE touching any file!)
        _verify_live_supervisor_handshake(
            Path(args.out),
            getattr(args, "heartbeat_file", None),
            getattr(args, "supervisor_pid", None),
            getattr(args, "supervisor_token", None),
        )
    if args.ckpt is None:
        if args.system == "pccm_l1":
            raise ValueError("--ckpt is required when --system=pccm_l1")
        if args.model is None:
            raise ValueError("--model is required when --ckpt is omitted")
        if args.mode not in ("dev", "heldout"):
            raise ValueError(f"--mode={args.mode} requires --ckpt")


def main():
    ap = argparse.ArgumentParser(
        description="Unified PCCM Evaluation Suite (Pre-Registered, Blind-Isolated & Crash-Safe)",
        allow_abbrev=False,
    )
    ap.add_argument("--mode", choices=("dev", "diag_replay", "scale", "serving", "ev_density", "multisession", "gates", "heldout"), required=True)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--selector", choices=("hier_merge_z", "base"), default="hier_merge_z")
    ap.add_argument("--session-mode", choices=("l1", "recompute"), default="l1")
    ap.add_argument("--gate-off", action="store_true")
    ap.add_argument("--fixed-budget", type=int, default=None)
    ap.add_argument("--no-triad", action="store_true")
    ap.add_argument("--system", choices=("pccm_l1", "native_gpu", "snapkv_2560", "quest_40p"), default="pccm_l1")
    ap.add_argument("--per-task", type=int, default=30)
    ap.add_argument("--lineage-manifest", type=str, default=None)
    ap.add_argument("--release-manifest", type=str, default=None, help="External approved Stage 1.2 release manifest (REQUIRED on --mode heldout)")
    ap.add_argument("--expected-release-manifest-sha256", type=str, default=None, help="Pre-registered full-file SHA-256 of `--release-manifest` (REQUIRED on --mode heldout)")
    ap.add_argument("--heartbeat-file", type=str, default=None, help="Atomic per-item heartbeat JSON managed exclusively by Linux supervisor")
    ap.add_argument("--supervisor-pid", type=int, default=None, help="Active parent supervisor PID (REQUIRED on --mode heldout)")
    ap.add_argument("--supervisor-token", type=str, default=None, help="Active supervisor session token (REQUIRED on --mode heldout)")
    ap.add_argument("--heldout-split", choices=("primary", "secondary"), default="primary")
    ap.add_argument("--include-exploratory", action="store_true")
    ap.add_argument("--longbench-only", action="store_true")
    ap.add_argument("--item-timeout-s", type=float, default=FROZEN_ITEM_TIMEOUT_S)
    ap.add_argument("--mt-history-json", type=str, default=None)
    ap.add_argument("--ctx-len", type=int, default=31000)
    ap.add_argument("--concurrencies", type=str, default="1,4,8,12,16,20,24,32,40")
    ap.add_argument("--serving-systems", type=str, default="native_gpu,quest_40p,snapkv_2560,pccm_l1_prod")
    ap.add_argument("--ev-n-per-k", type=int, default=8)
    ap.add_argument("--unlock-heldout-primary", action="store_true")
    ap.add_argument("--unlock-heldout-secondary", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    # 1) Auth-first & fail-fast dependency + upstream-file verification BEFORE touching ANY file!
    validate_cli_args_pre_io(args)
    metric_vers = get_metric_package_versions()
    _ = verify_upstream_ref_files()

    paths = resolve_pccm_paths(model_name_or_path=args.model)
    m_override = paths["model_path"] if args.model is not None else None
    manifest_p = Path(args.lineage_manifest) if args.lineage_manifest else None
    out_path = Path(args.out)
    run_id = args.run_id or f"{args.mode}_{args.system}_{out_path.stem}"
    t0 = time.time()

    # Non-destructive check BEFORE loading model!
    if (args.mode not in ITEM_LOG_MODES) and (not args.overwrite) and out_path.exists():
        raise FileExistsError(f"Refusing to overwrite {out_path}; pass --overwrite or choose a new --out.")

    # Pre-registration cryptographic check BEFORE loading weights or touching blind data!
    prereg_info: Dict = {}
    verified_rel_sha: Optional[str] = None
    if args.mode == "heldout":
        rel_verified = load_and_verify_release_manifest(
            Path(args.release_manifest),
            expected_release_manifest_sha256=args.expected_release_manifest_sha256,
            verify_live_code=True,
        )
        verified_rel_sha = rel_verified["_verified_release_manifest_sha256"]
        ckpt_pre = Path(args.ckpt) if args.ckpt else None
        model_pre = m_override
        if model_pre is None and ckpt_pre is not None and ckpt_pre.exists():
            ck_hdr = torch.load(str(ckpt_pre), map_location="cpu", weights_only=False)
            model_pre = Path(ck_hdr["model_path"])
            del ck_hdr
        prereg_info = verify_preregistered_heldout_launch(
            manifest_path=manifest_p,
            model_path=model_pre,
            ckpt_path=ckpt_pre,
            metric_versions=metric_vers,
            system=args.system,
            selector=args.selector,
            session_mode=args.session_mode,
            gate_off=args.gate_off,
            fixed_budget=args.fixed_budget,
            per_task=args.per_task,
            item_timeout_s=args.item_timeout_s,
            heldout_split=args.heldout_split,
            allow_unregistered=False,
        )

    # Load model / compute full provenance BEFORE opening ItemLogger so --resume verifies full identity!
    hash_w = (args.mode in ("heldout", "gates"))
    if args.ckpt is None:
        base_lm = load_base_model_bf16(m_override)
        tokenizer = AutoTokenizer.from_pretrained(str(m_override))
        lm, pool, router, cfg = base_lm, None, None, None
        prov = collect_provenance(None, m_override, base_lm, lineage_manifest_path=manifest_p, hash_weights=hash_w)
    else:
        ckpt_p = Path(args.ckpt)
        lm, pool, router, cfg, ck = load_pccm_checkpoint(ckpt_p, model_path=m_override)
        m_used = m_override if m_override is not None else Path(ck["model_path"])
        tokenizer = AutoTokenizer.from_pretrained(str(m_used))
        prov = collect_provenance(ckpt_p, m_used, lm.get_base_model(), lineage_manifest_path=manifest_p, hash_weights=hash_w)
        if args.mode == "heldout":
            if int(cfg.budget_max) != int(FROZEN_SINGLE_TURN_BUDGET_MAX):
                raise RuntimeError(
                    f"PRE-REGISTRATION BLOCK: ckpt cfg.budget_max={cfg.budget_max} != frozen {FROZEN_SINGLE_TURN_BUDGET_MAX}"
                )

    blind_heldout = (args.mode == "heldout")
    rel_manifest_sha = verified_rel_sha if args.mode == "heldout" else None
    expected_meta = dict(
        mode=args.mode,
        system=args.system,
        preregistered_system_key=prereg_info.get("preregistered_system_key"),
        ckpt_sha256=prov["ckpt_sha256"],
        model_identity_sha256=prov["model_identity_sha256"],
        code_sha256=prov["code_sha256"],
        release_manifest_sha256=rel_manifest_sha,
        upstream_ref_sha256=prov["upstream_ref_sha256"],
        lineage_manifest_sha256=prov["lineage_manifest_sha256"],
        metric_package_versions=prov["metric_package_versions"],
        per_task=args.per_task,
        heldout_split=args.heldout_split,
        single_turn_budget_max=(int(cfg.budget_max) if cfg is not None else None),
        item_timeout_s=float(args.item_timeout_s),
        blind_mode=blind_heldout,
    )
    item_log = (
        ItemLogger(
            out_path, run_id=run_id, system=args.system, expected_meta=expected_meta,
            resume=args.resume, allow_overwrite=args.overwrite,
        )
        if args.mode in ITEM_LOG_MODES
        else None
    )

    unlock_ok = (
        args.unlock_heldout_primary if args.heldout_split == "primary" else args.unlock_heldout_secondary
    )

    try:
        if args.ckpt is None:
            if args.mode == "dev":
                res = run_dev_baseline_eval(lm, tokenizer, paths, system=args.system, item_log=item_log)
            elif args.mode == "heldout":
                hb_p = Path(args.heartbeat_file) if args.heartbeat_file else None
                res = run_sealed_heldout_eval(
                    lm, None, None, None, tokenizer, paths,
                    system=args.system, per_task=args.per_task, unlock_heldout=unlock_ok,
                    lineage_manifest_path=manifest_p, heldout_split=args.heldout_split,
                    include_exploratory=args.include_exploratory,
                    longbench_only=args.longbench_only, blind_mode=True,
                    item_timeout_s=args.item_timeout_s,
                    out_path=out_path, item_log=item_log, heartbeat_path=hb_p,
                    supervisor_pid=args.supervisor_pid, supervisor_token=args.supervisor_token,
                )
            else:
                raise ValueError(f"--mode={args.mode} requires --ckpt")
        else:
            if args.mode == "dev":
                if args.system == "pccm_l1":
                    res = run_dev_eval(
                        lm, pool, router, cfg, tokenizer, paths,
                        selector=args.selector, gate_off=args.gate_off, fixed_budget=args.fixed_budget,
                        session_mode=args.session_mode, run_triad=(not args.no_triad), item_log=item_log,
                    )
                else:
                    res = run_dev_baseline_eval(lm, tokenizer, paths, system=args.system, item_log=item_log)
            elif args.mode == "diag_replay":
                hist_p = Path(args.mt_history_json) if args.mt_history_json else None
                res = run_diag_replay(
                    lm, pool, router, cfg, tokenizer, paths, mt_history_path=hist_p,
                    selector=args.selector, gate_off=args.gate_off, fixed_budget=args.fixed_budget,
                    item_log=item_log,
                )
            elif args.mode == "scale":
                res = run_scale_benchmark(lm, pool, router, cfg, tokenizer, paths)
            elif args.mode == "serving":
                concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
                srvs = [x.strip() for x in args.serving_systems.split(",") if x.strip()]
                res = run_concurrent_serving_benchmark(
                    lm, pool, router, cfg, tokenizer, paths,
                    ctx_len=args.ctx_len, concurrencies=concs, systems=srvs,
                )
            elif args.mode == "ev_density":
                res = run_evidence_density_eval(
                    lm, pool, router, cfg, tokenizer, paths,
                    n_per_k=args.ev_n_per_k, item_log=item_log,
                )
            elif args.mode == "multisession":
                res = run_multisession_benchmark(lm, pool, router, cfg, tokenizer, paths)
            elif args.mode == "gates":
                bg_g = build_dev_prose_pool(paths["longbench_dir"], tokenizer, max_toks=60000)
                real_p_g = build_mk_niah_suite(tokenizer, bg_g, target_len=7800, n_items=1)[0]["prompt_ids"]
                short_ids_g = format_chat_ids(tokenizer, "What is 17 * 23? Answer briefly.", max_tokens=256)
                base_g = lm.get_base_model()
                dev_g = next(base_g.parameters()).device
                _tid = torch.tensor([short_ids_g], dtype=torch.long, device=dev_g)
                with torch.no_grad(), lm.disable_adapter(), torch.autocast(dev_g.type, dtype=torch.bfloat16, enabled=(dev_g.type == "cuda")):
                    _h = base_g.model(input_ids=_tid, position_ids=torch.arange(_tid.shape[1], device=dev_g)[None], use_cache=False).last_hidden_state
                    nat_short_lg = base_g.lm_head(_h[:, -1:]).detach().cpu()
                del _tid, _h, bg_g
                res = verify_all_8_pccm_gates(
                    lm, pool, router, tokenizer, real_p_g, nat_short_lg, cfg,
                    route_two_pass_fn=route_two_pass_pccm_train, run_128k_gate=False, check_init_uniform=False,
                )
                print("ALL 8 PCCM GATES PASSED:", json.dumps({k: v for k, v in res.items() if k != "gate5_decode"}), flush=True)
            elif args.mode == "heldout":
                hb_p = Path(args.heartbeat_file) if args.heartbeat_file else None
                res = run_sealed_heldout_eval(
                    lm, pool, router, cfg, tokenizer, paths,
                    system=args.system, per_task=args.per_task, unlock_heldout=unlock_ok,
                    lineage_manifest_path=manifest_p, heldout_split=args.heldout_split,
                    include_exploratory=args.include_exploratory,
                    longbench_only=args.longbench_only, blind_mode=True,
                    item_timeout_s=args.item_timeout_s,
                    out_path=out_path, item_log=item_log, heartbeat_path=hb_p,
                    supervisor_pid=args.supervisor_pid, supervisor_token=args.supervisor_token,
                )
            else:
                raise ValueError(args.mode)
    finally:
        if item_log is not None:
            item_log.close()

    res["elapsed_s"] = round(time.time() - t0, 1)
    res["ckpt"] = str(args.ckpt) if args.ckpt else None
    res["preregistered_system_key"] = prereg_info.get("preregistered_system_key")
    res["cfg"] = cfg.to_dict() if cfg is not None else None
    res["provenance"] = prov
    res["items_jsonl"] = str(item_log.path) if (item_log is not None and item_log.path is not None) else None
    res["items_jsonl_sha256"] = (
        sha256_file(item_log.path) if (item_log is not None and item_log.path is not None and item_log.path.exists()) else None
    )
    res["runmeta_sha256"] = (
        sha256_file(item_log.meta_path) if (item_log is not None and item_log.meta_path is not None and item_log.meta_path.exists()) else None
    )
    atomic_json(out_path, res)
    print(f"Saved evaluation result to {out_path} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
