# -*- coding: utf-8 -*-
"""
Hardened Linux External Process Supervisor for Stage 1.2 Blind Held-Out (`pccm/run_heldout_supervised.py`):
Guarantees exclusive run ownership, zero cross-run timeout misattribution, and OS-verified exit isolation:
  1. Acquires an EXCLUSIVE OS kernel lock on `<out>.supervisor.lock` BEFORE touching any heartbeat file
     or spawning any child process (duplicate supervisor launch immediately fails without touching active heartbeat!).
  2. Uniquely owns `--out`, `--heartbeat-file`, `--item-timeout-s`, `--supervisor-pid`, `--supervisor-token`
     and REJECTS any forwarded CLI argument attempting to override or duplicate those flags!
  3. Writes an atomic handshake file `<out>.supervisor.json` verified by the child `eval_suite.py` together
     with live `os.getppid()` and non-blocking flock probe on `<out>.supervisor.lock` (blocks unsupervised runs!).
  4. On parent `SIGINT`/`SIGTERM` or ANY unhandled exception, `finally:` immediately sends `SIGKILL` to the
     child process group (`os.killpg`) and blocks on `proc.wait()` so the child CANNOT continue orphaned!
  5. Before recording a supervisor timeout into `.items.jsonl`, strictly verifies ALL attribution fields:
     `(supervisor_pid, supervisor_token, out_path, run_id, system, heldout_split, task, example_id, prompt_sha256)`.
     Any mismatch raises `ValueError` immediately (writing 0 records and HALTING resume!).
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence

from .eval_suite import ItemLogger, _acquire_exclusive_lock, _release_exclusive_lock
from .frozen_registry import FROZEN_ITEM_TIMEOUT_S, is_valid_sha256_hex, require_finite_positive_float
from .train import atomic_json

SUPERVISOR_OWNED_FLAGS = (
    "--out",
    "--heartbeat-file",
    "--item-timeout-s",
    "--supervisor-pid",
    "--supervisor-token",
)


def validate_and_build_supervised_cmd(
    out_path: Path,
    heartbeat_path: Path,
    item_timeout_s: float,
    extra_args: Sequence[str],
    supervisor_pid: int,
    supervisor_token: str,
    python_exe: Optional[str] = None,
) -> List[str]:
    """Validate forwarded arguments (REJECTING any supervisor-owned flag or abbreviation!) and build canonical child command."""
    t_lim = require_finite_positive_float(item_timeout_s, "item_timeout_s")
    for tok in extra_args:
        t_s = str(tok)
        if t_s == "--":
            raise ValueError("SUPERVISOR BLOCK: stray `--` separator is forbidden in forwarded eval_suite arguments!")
        flag_name = t_s.split("=", 1)[0]
        for owned in SUPERVISOR_OWNED_FLAGS:
            if flag_name == owned or (flag_name.startswith("--") and len(flag_name) >= 3 and owned.startswith(flag_name)):
                raise ValueError(
                    f"SUPERVISOR BLOCK: forwarded argument {t_s!r} conflicts with supervisor-owned flag {owned!r}! "
                    "Pass --out / --item-timeout-s to run_heldout_supervised.py directly, never after `--`."
                )
    out_res = Path(out_path).resolve()
    hb_res = Path(heartbeat_path).resolve()
    exp_hb = out_res.with_suffix(".heartbeat.json").resolve()
    if hb_res != exp_hb:
        raise ValueError(f"SUPERVISOR BLOCK: heartbeat_path ({hb_res}) != canonical ({exp_hb})!")
    exe = python_exe or sys.executable
    return [
        exe, "-u", "-m", "pccm.eval_suite",
        "--out", str(out_res),
        "--heartbeat-file", str(hb_res),
        "--item-timeout-s", str(t_lim),
        "--supervisor-pid", str(int(supervisor_pid)),
        "--supervisor-token", str(supervisor_token),
    ] + [str(x) for x in extra_args]


def _kill_and_confirm_dead(proc: Optional[subprocess.Popen]) -> Optional[int]:
    """Send SIGKILL to the child process group (on POSIX) and BLOCK until the OS confirms exit."""
    if proc is None:
        return None
    if proc.poll() is None:
        if hasattr(os, "killpg") and os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
    rc = proc.wait()
    assert proc.poll() is not None, "Supervisor invariant violated: child process still alive after wait()!"
    return int(rc)


def _record_killed_item_timeout(
    out_path: Path,
    hb: Dict,
    timeout_s: float,
    expected_supervisor_pid: int,
    expected_supervisor_token: str,
    expected_child_pid: Optional[int] = None,
) -> bool:
    """Strictly verify heartbeat attribution against BOTH live supervisor session AND target `.runmeta.json`
    BEFORE touching `.items.jsonl`! On ANY mismatch, raises `ValueError` (0 records written, halts resume!).
    """
    out_res = Path(out_path).resolve()
    meta_p = out_res.with_suffix(".runmeta.json")
    if not meta_p.exists():
        raise ValueError(f"ATTRIBUTION BLOCK: target runmeta missing ({meta_p}); refusing to record timeout!")
    if not isinstance(hb, dict):
        raise ValueError("ATTRIBUTION BLOCK: heartbeat payload is not a JSON object!")
    if hb.get("active") is not True:
        raise ValueError(f"ATTRIBUTION BLOCK: heartbeat active={hb.get('active')!r} != True!")
    if expected_child_pid is not None and hb.get("pid") != int(expected_child_pid):
        raise ValueError(
            f"ATTRIBUTION BLOCK: heartbeat pid={hb.get('pid')!r} != killed child pid={expected_child_pid}"
        )

    # 1) Verify supervisor session ownership
    if hb.get("supervisor_pid") != int(expected_supervisor_pid):
        raise ValueError(
            f"ATTRIBUTION BLOCK: heartbeat supervisor_pid={hb.get('supervisor_pid')!r} != {expected_supervisor_pid}"
        )
    if hb.get("supervisor_token") != expected_supervisor_token:
        raise ValueError("ATTRIBUTION BLOCK: heartbeat supervisor_token mismatch!")
    hb_out = hb.get("out_path")
    if not isinstance(hb_out, str) or Path(hb_out).resolve() != out_res:
        raise ValueError(f"ATTRIBUTION BLOCK: heartbeat out_path={hb_out!r} != target {str(out_res)!r}!")

    # 2) Verify target ledger runmeta attribution (run_id, system, heldout_split, task, example_id, prompt_sha256)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    rid = meta.get("run_id")
    sys_name = meta.get("system")
    split_name = meta.get("heldout_split")
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError(f"ATTRIBUTION BLOCK: target runmeta missing valid run_id: {rid!r}")
    if hb.get("run_id") != rid:
        raise ValueError(f"ATTRIBUTION BLOCK: heartbeat run_id={hb.get('run_id')!r} != target runmeta run_id={rid!r}!")
    if hb.get("system") != sys_name:
        raise ValueError(f"ATTRIBUTION BLOCK: heartbeat system={hb.get('system')!r} != target runmeta system={sys_name!r}!")
    if hb.get("heldout_split") != split_name:
        raise ValueError(
            f"ATTRIBUTION BLOCK: heartbeat heldout_split={hb.get('heldout_split')!r} != target runmeta {split_name!r}!"
        )
    task = hb.get("task")
    ex_id = hb.get("example_id")
    p_sha = hb.get("prompt_sha256")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"ATTRIBUTION BLOCK: heartbeat missing valid task: {task!r}")
    if not isinstance(ex_id, str) or not ex_id.strip():
        raise ValueError(f"ATTRIBUTION BLOCK: heartbeat missing valid example_id: {ex_id!r}")
    if not is_valid_sha256_hex(p_sha):
        raise ValueError(f"ATTRIBUTION BLOCK: heartbeat missing valid 64-hex prompt_sha256: {p_sha!r}")

    # 3) All attribution checks passed -> safely append verified timeout record!
    lg = ItemLogger(out_res, run_id=rid, system=sys_name, expected_meta=meta, resume=True, allow_overwrite=False)
    try:
        if lg.get_completed_verified(task, ex_id, p_sha, turn=0) is not None:
            return False
        rec = dict(
            task=task,
            split=str(hb.get("split", split_name)),
            example_id=ex_id,
            line_idx=hb.get("line_idx"),
            prompt_sha256=p_sha,
            raw_len=int(hb.get("raw_len", 0)),
            prompt_len=int(hb.get("prompt_len", 0)),
            truncated=bool(hb.get("truncated", False)),
            gen_toks=0,
            stop_reason="supervisor_sigkill_timeout",
            status="timeout",
            error_msg=f"External Linux supervisor SIGKILL after {timeout_s:.2f}s wall-clock hang",
            engine_path=f"{sys_name}_supervisor_timeout",
            raw_pred="",
            sel_len=0,
            prefill_s=0.0,
            decode_s=0.0,
        )
        lg.log(rec)
        return True
    finally:
        lg.close()


def supervise_heldout_subprocess(
    cmd_base: Sequence[str],
    out_path: Path,
    heartbeat_path: Path,
    item_timeout_s: float = FROZEN_ITEM_TIMEOUT_S,
    kill_grace_s: float = 15.0,
    poll_interval_s: float = 0.2,
    max_restarts: int = 64,
    cwd: Optional[Path] = None,
    supervisor_token: Optional[str] = None,
    inject_handshake_args: bool = True,
) -> Dict:
    """Supervise a heldout child process with:
      - Exclusive OS lock on `<out>.supervisor.lock` acquired BEFORE touching any heartbeat or child!
      - Guaranteed child SIGKILL + wait() on parent SIGINT/SIGTERM or any exception!
      - Strict 7-field attribution check before recording any timeout (fails closed, halting resume)!
    """
    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            f"BLOCKED: `run_heldout_supervised.py` requires Linux (current platform={sys.platform!r})!"
        )
    t_lim = require_finite_positive_float(item_timeout_s, "item_timeout_s")
    g_lim = require_finite_positive_float(kill_grace_s, "kill_grace_s") if kill_grace_s > 0 else 0.0
    hard_limit = t_lim + g_lim

    out_res = Path(out_path).resolve()
    hb_res = Path(heartbeat_path).resolve()
    exp_hb = out_res.with_suffix(".heartbeat.json").resolve()
    if hb_res != exp_hb:
        raise ValueError(f"SUPERVISOR BLOCK: heartbeat_path ({hb_res}) != canonical ({exp_hb})!")

    # 1) Acquire EXCLUSIVE supervisor lock BEFORE touching any heartbeat file or spawning any child!
    lock_p = out_res.with_suffix(".supervisor.lock")
    info_p = out_res.with_suffix(".supervisor.json")
    out_res.parent.mkdir(parents=True, exist_ok=True)
    lock_fp = _acquire_exclusive_lock(lock_p)

    sup_pid = os.getpid()
    tok = supervisor_token or secrets.token_hex(24)
    active_proc: Optional[subprocess.Popen] = None
    restarts = 0
    killed_events: List[Dict] = []

    # Install clean signal handlers so SIGTERM/SIGINT/SIGHUP unwinds through `finally:` and kills child!
    prev_sigterm = None
    prev_sigint = None
    prev_sighup = None
    def _on_term_signal(signum, frame):
        raise SystemExit(128 + int(signum))
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_term_signal)
        prev_sigint = signal.signal(signal.SIGINT, _on_term_signal)
        if hasattr(signal, "SIGHUP"):
            prev_sighup = signal.signal(signal.SIGHUP, _on_term_signal)
    except ValueError:
        pass

    try:
        atomic_json(info_p, dict(
            supervisor_pid=sup_pid,
            supervisor_token=tok,
            out_path=str(out_res),
            heartbeat_path=str(hb_res),
            item_timeout_s=float(t_lim),
            started_epoch_s=time.time(),
        ))

        while True:
            cmd = list(cmd_base)
            if restarts > 0 and "--resume" not in cmd:
                cmd.append("--resume")
            if inject_handshake_args:
                if "--heartbeat-file" not in cmd:
                    cmd.extend(["--heartbeat-file", str(hb_res)])
                if "--supervisor-pid" not in cmd:
                    cmd.extend(["--supervisor-pid", str(sup_pid)])
                if "--supervisor-token" not in cmd:
                    cmd.extend(["--supervisor-token", tok])
            # Safe to clear stale heartbeat ONLY NOW that we hold the exclusive supervisor lock!
            if hb_res.exists():
                hb_res.unlink(missing_ok=True)

            active_proc = subprocess.Popen(
                cmd,
                cwd=(str(cwd) if cwd is not None else None),
                start_new_session=True,
            )
            child_pid = active_proc.pid
            killed_this_round = False

            while True:
                rc = active_proc.poll()
                if rc is not None:
                    break
                if hb_res.exists():
                    try:
                        hb = json.loads(hb_res.read_text(encoding="utf-8"))
                    except Exception:
                        hb = None
                    if isinstance(hb, dict) and hb.get("active") is True and int(hb.get("pid", -1)) == child_pid:
                        started = float(hb.get("started_epoch_s", time.time()))
                        elapsed = time.time() - started
                        if elapsed > hard_limit:
                            kill_rc = _kill_and_confirm_dead(active_proc)
                            assert active_proc.poll() is not None
                            active_proc = None
                            appended = _record_killed_item_timeout(
                                out_res, hb, hard_limit,
                                expected_supervisor_pid=sup_pid,
                                expected_supervisor_token=tok,
                                expected_child_pid=child_pid,
                            )
                            killed_events.append(dict(
                                killed_pid=child_pid,
                                wait_rc=kill_rc,
                                confirmed_dead_before_resume=True,
                                task=hb.get("task"),
                                example_id=hb.get("example_id"),
                                elapsed_s=round(elapsed, 3),
                                timeout_logged=appended,
                            ))
                            killed_this_round = True
                            break
                time.sleep(poll_interval_s)

            if not killed_this_round:
                rc_fin = active_proc.returncode if active_proc is not None else 0
                active_proc = None
                if rc_fin != 0:
                    raise RuntimeError(f"Supervised child exited with non-zero rc={rc_fin}")
                return dict(status="completed", restarts=restarts, killed_events=killed_events)

            restarts += 1
            if restarts > max_restarts:
                raise RuntimeError(f"Exceeded max_restarts={max_restarts} after repeated hung items!")
    finally:
        # On ANY exit/interrupt/error: kill child process group & confirm dead BEFORE releasing lock!
        if active_proc is not None:
            _kill_and_confirm_dead(active_proc)
            active_proc = None
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
                if prev_sighup is not None and hasattr(signal, "SIGHUP"):
                    signal.signal(signal.SIGHUP, prev_sighup)
            except ValueError:
                pass
        try:
            info_p.unlink(missing_ok=True)
        except Exception:
            pass
        _release_exclusive_lock(lock_fp, lock_p)


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(
        description="Hardened Linux Process Supervisor for PCCM Stage 1.2 Blind Held-Out",
        allow_abbrev=False,
    )
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--item-timeout-s", type=float, default=FROZEN_ITEM_TIMEOUT_S)
    ap.add_argument("--kill-grace-s", type=float, default=15.0)
    ap.add_argument("--poll-interval-s", type=float, default=0.2)
    ap.add_argument("eval_args", nargs=argparse.REMAINDER, help="Arguments passed after `--` to `python -m pccm.eval_suite`")
    args = ap.parse_args(argv)

    extra = list(args.eval_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    out_p = Path(args.out).resolve()
    hb_p = out_p.with_suffix(".heartbeat.json")
    sup_tok = secrets.token_hex(24)
    cmd = validate_and_build_supervised_cmd(
        out_path=out_p,
        heartbeat_path=hb_p,
        item_timeout_s=args.item_timeout_s,
        extra_args=extra,
        supervisor_pid=os.getpid(),
        supervisor_token=sup_tok,
    )
    res = supervise_heldout_subprocess(
        cmd, out_path=out_p, heartbeat_path=hb_p,
        item_timeout_s=args.item_timeout_s, kill_grace_s=args.kill_grace_s,
        poll_interval_s=args.poll_interval_s,
        supervisor_token=sup_tok, inject_handshake_args=False,
    )
    print("SUPERVISOR_DONE:", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
