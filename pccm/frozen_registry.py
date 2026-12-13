# -*- coding: utf-8 -*-
"""
Pre-Registered Cryptographic Registry (`pccm/frozen_registry.py`) for PCCM Stage 1.2 (G1-14).
Enforced at startup BEFORE opening any blind held-out data or writing any output file,
and re-verified at one-shot unblinding in `pccm/score_heldout_paired.py`!
"""
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Dict, Optional, Tuple

_SHA256_FULL_RE = re.compile(r"[0-9a-f]{64}")


def is_valid_sha256_hex(val: object) -> bool:
    """Strict 64-char lowercase hex check using `fullmatch` (rejects trailing newline!)."""
    return isinstance(val, str) and bool(_SHA256_FULL_RE.fullmatch(val))


def require_finite_positive_float(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RuntimeError(f"PRE-REGISTRATION BLOCK: {name}={val!r} must be a finite positive number!")
    f = float(val)
    if (not math.isfinite(f)) or f <= 0.0:
        raise RuntimeError(f"PRE-REGISTRATION BLOCK: {name}={val!r} is non-finite or non-positive!")
    return f

FROZEN_LINEAGE_MANIFEST_SCHEMA = "pccm_lineage_manifest_v4"
FROZEN_LINEAGE_MANIFEST_SHA256 = "40fdbc87e7a53e6178b44a3b88aad2f026753cfebfd0ed7b63f2fda77595d15b"

UPSTREAM_LONGBENCH_COMMIT = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
UPSTREAM_REF_EXPECTED_SHA256: Dict[str, str] = {
    "dataset2prompt.json": "56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30",
    "metrics.py": "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323",
    "pred.py": "fdbb0ab2bb68c822fc35126ac050ec60110396bd14fb6d27bed1969f6361835c",
    "UPSTREAM_COMMIT_SHA.txt": "fc81e95da18a40bbb27f1f9425dc6c0d023b419018c2f2cb1472e808567c5d06",
}

FROZEN_CHECKPOINTS_SHA256: Dict[str, str] = {
    "7b_s1": "a2ebb8525cf85ae4a837b701ba06a88c7179a716400cd6ec7a45f1792cc1ac41",
    "3b_s1": "f27171e54689235cd798581c008c3e3cd0986d172d072f2b6342b4225be7248b",
    "3b_s2": "b3521b11e652a9cb9c224e59d236e2493dc81da59a11b1209e77424e00d9ab54",
    "3b_s3": "b774df6edfcc9d6ffeb2bc3bba038958e95c544a1a7b33d2d30bdb6eb8dcd5a0",
    "3b_fulldir_s1": "5cbe67409a99fd56a3ec4d78fb16e0bedb7e13ef3745872e0ece63d165e055f9",
}

# Stage 4 multi-seed checkpoints (trained identically to 7b_s1 from frozen snapshot; NOT in Stage 1.2 primary 10-system matrix)
STAGE4_CHECKPOINTS_SHA256: Dict[str, str] = {
    "7b_s2": "b98db6ebd4ce63383c2c6666b3319fbdd11c8024e19109766753c09865867ff1",
    "7b_s3": "6c7b0f1d89667bb2daee0eb9b30ee21818e3e806235789fcbd67a260bc5ded7f",
}

FROZEN_BASE_MODELS_SHA256: Dict[str, Dict[str, str]] = {
    "Qwen2.5-7B-Instruct": {
        "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
        "weights_agg_sha256": "a0791add7876547d2f130f332836ea91c15518c531f1810c257e286e6c645734",
    },
    "Qwen2.5-3B-Instruct": {
        "config.json": "eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        "model.safetensors.index.json": "bc8aaa0c87d4335177e01c765f1de0db81661c67c1a72fbfb0d521b09f5ddc56",
        "weights_agg_sha256": "acbce8b6b2f3af31be043228a924e21a58496a6cd7f7a5f44ddb71bf9fa89858",
    },
}

FROZEN_METRIC_PACKAGE_VERSIONS: Dict[str, str] = {
    "rouge": "1.0.1",
    "fuzzywuzzy": "0.18.0",
    "jieba": "0.42.1",
}

# Pre-registered 10-system Stage 1.2 primary blind matrix (must ALL finish or settle before unblinding!)
PREREGISTERED_STAGE12_PRIMARY_SPECS: Dict[str, Dict] = {
    "7b_native_gpu": dict(model="Qwen2.5-7B-Instruct", system="native_gpu", ckpt_sha256=None),
    "7b_snapkv_2560": dict(model="Qwen2.5-7B-Instruct", system="snapkv_2560", ckpt_sha256=None),
    "7b_quest_40p": dict(model="Qwen2.5-7B-Instruct", system="quest_40p", ckpt_sha256=None),
    "7b_pccm_s1": dict(model="Qwen2.5-7B-Instruct", system="pccm_l1", ckpt_sha256=FROZEN_CHECKPOINTS_SHA256["7b_s1"]),
    "3b_native_gpu": dict(model="Qwen2.5-3B-Instruct", system="native_gpu", ckpt_sha256=None),
    "3b_snapkv_2560": dict(model="Qwen2.5-3B-Instruct", system="snapkv_2560", ckpt_sha256=None),
    "3b_quest_40p": dict(model="Qwen2.5-3B-Instruct", system="quest_40p", ckpt_sha256=None),
    "3b_pccm_s1": dict(model="Qwen2.5-3B-Instruct", system="pccm_l1", ckpt_sha256=FROZEN_CHECKPOINTS_SHA256["3b_s1"]),
    "3b_pccm_s2": dict(model="Qwen2.5-3B-Instruct", system="pccm_l1", ckpt_sha256=FROZEN_CHECKPOINTS_SHA256["3b_s2"]),
    "3b_pccm_s3": dict(model="Qwen2.5-3B-Instruct", system="pccm_l1", ckpt_sha256=FROZEN_CHECKPOINTS_SHA256["3b_s3"]),
}
PREREGISTERED_STAGE12_MATRIX = tuple(PREREGISTERED_STAGE12_PRIMARY_SPECS.keys())

# Pre-registered budget, timeout, and validity rules
FROZEN_SINGLE_TURN_BUDGET_MAX = 2048
FROZEN_MULTITURN_TURN0_CAP = 1536
FROZEN_ITEM_TIMEOUT_S = 180.0
FROZEN_INFRA_FAIL_OVERALL_MAX = 0.05   # >5% infra failures (oom/timeout/error) -> INVALID
FROZEN_INFRA_FAIL_TASK_MAX = 0.20      # >20% infra failures on ANY single task -> INVALID
FROZEN_BOOT_N = 20000
FROZEN_BOOT_SEED = 20261212
FROZEN_MARGIN_PTS = -3.0
FROZEN_STRICT_EPS = 1e-9               # Ensures mathematically exact -3.0 (e.g. 0.28 - 0.31) is ALWAYS FAIL!


def sha256_file_exact(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_upstream_ref_files() -> Dict[str, str]:
    ref_dir = Path(__file__).resolve().parent / "upstream_longbench_ref"
    got: Dict[str, str] = {}
    for fname, exp_sha in UPSTREAM_REF_EXPECTED_SHA256.items():
        fp = ref_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Pinned upstream reference file missing: {fp}")
        h = sha256_file_exact(fp)
        if h != exp_sha:
            raise RuntimeError(f"Pinned upstream file tampered ({fname}): got {h} != expected {exp_sha}")
        got[fname] = h
    return got


def compute_model_dir_identity(model_path: Optional[Path], hash_weights: bool = False) -> Dict[str, Optional[str]]:
    if model_path is None or not Path(model_path).exists():
        return {
            "config.json": None,
            "tokenizer.json": None,
            "tokenizer_config.json": None,
            "model.safetensors.index.json": None,
            "weights_agg_sha256": None,
        }
    mp = Path(model_path)
    out: Dict[str, Optional[str]] = {}
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
        fp = mp / fname
        out[fname] = sha256_file_exact(fp) if fp.exists() else None
    if hash_weights:
        shards = sorted([f for f in mp.iterdir() if f.is_file() and f.suffix == ".safetensors"])
        if shards:
            h_all = hashlib.sha256()
            for f in shards:
                sd = sha256_file_exact(f)
                h_all.update(f"{f.name}:{f.stat().st_size}:{sd}\n".encode("utf-8"))
            out["weights_agg_sha256"] = h_all.hexdigest()
        else:
            out["weights_agg_sha256"] = None
    else:
        out["weights_agg_sha256"] = None
    return out


def verify_preregistered_heldout_launch(
    manifest_path: Path,
    model_path: Optional[Path],
    ckpt_path: Optional[Path],
    metric_versions: Dict[str, str],
    system: str = "pccm_l1",
    selector: str = "hier_merge_z",
    session_mode: str = "l1",
    gate_off: bool = False,
    fixed_budget: Optional[int] = None,
    per_task: int = 30,
    item_timeout_s: float = FROZEN_ITEM_TIMEOUT_S,
    heldout_split: str = "primary",
    allow_unregistered: bool = False,
) -> Dict:
    """Hard pre-registration gate called BEFORE opening any held-out data or output files."""
    timeout_val = require_finite_positive_float(item_timeout_s, "item_timeout_s")
    up_hashes = verify_upstream_ref_files()
    man_sha = sha256_file_exact(manifest_path)
    if allow_unregistered and man_sha == FROZEN_LINEAGE_MANIFEST_SHA256:
        raise RuntimeError(
            "PRE-REGISTRATION BLOCK: allow_unregistered=True is FORBIDDEN on the real frozen lineage manifest!"
        )
    model_id = compute_model_dir_identity(model_path, hash_weights=(not allow_unregistered))
    ckpt_sha = sha256_file_exact(ckpt_path) if (ckpt_path is not None and ckpt_path.exists()) else None
    prereg_key: Optional[str] = None

    if not allow_unregistered:
        if man_sha != FROZEN_LINEAGE_MANIFEST_SHA256:
            raise RuntimeError(
                f"PRE-REGISTRATION BLOCK: lineage manifest SHA-256 mismatch!\n"
                f"  got     : {man_sha}\n  expected: {FROZEN_LINEAGE_MANIFEST_SHA256}"
            )
        for pkg, exp_v in FROZEN_METRIC_PACKAGE_VERSIONS.items():
            if metric_versions.get(pkg) != exp_v:
                raise RuntimeError(
                    f"PRE-REGISTRATION BLOCK: metric package {pkg!r} version {metric_versions.get(pkg)!r} != frozen {exp_v!r}"
                )
        if model_path is None:
            raise RuntimeError("PRE-REGISTRATION BLOCK: model_path is None!")
        mname = Path(model_path).name
        if mname not in FROZEN_BASE_MODELS_SHA256:
            raise RuntimeError(
                f"PRE-REGISTRATION BLOCK: base model {mname!r} is NOT in FROZEN_BASE_MODELS_SHA256!"
            )
        for fname, exp_h in FROZEN_BASE_MODELS_SHA256[mname].items():
            if model_id.get(fname) != exp_h:
                raise RuntimeError(
                    f"PRE-REGISTRATION BLOCK: base model {mname}/{fname} SHA-256 mismatch: {model_id.get(fname)} != {exp_h}"
                )
        if per_task != 30:
            raise RuntimeError(f"PRE-REGISTRATION BLOCK: per_task={per_task} != frozen 30")
        if abs(timeout_val - float(FROZEN_ITEM_TIMEOUT_S)) > 1e-6:
            raise RuntimeError(
                f"PRE-REGISTRATION BLOCK: item_timeout_s={timeout_val} != frozen {FROZEN_ITEM_TIMEOUT_S}"
            )
        if system == "pccm_l1":
            if selector != "hier_merge_z" or session_mode != "l1" or gate_off or (fixed_budget is not None):
                raise RuntimeError(
                    f"PRE-REGISTRATION BLOCK: PCCM production flags violated: "
                    f"selector={selector}, session_mode={session_mode}, gate_off={gate_off}, fixed_budget={fixed_budget}"
                )
        if heldout_split == "primary":
            for k, sp in PREREGISTERED_STAGE12_PRIMARY_SPECS.items():
                if sp["model"] == mname and sp["system"] == system and sp["ckpt_sha256"] == ckpt_sha:
                    prereg_key = k
                    break
            if prereg_key is None:
                raise RuntimeError(
                    f"PRE-REGISTRATION BLOCK: launch tuple (model={mname!r}, system={system!r}, ckpt_sha256={ckpt_sha!r}) "
                    f"is NOT in PREREGISTERED_STAGE12_PRIMARY_SPECS!"
                )
    return dict(
        preregistered_system_key=prereg_key,
        lineage_manifest_sha256=man_sha,
        upstream_ref_sha256=up_hashes,
        model_identity_sha256=model_id,
        ckpt_sha256=ckpt_sha,
        metric_package_versions=dict(metric_versions),
    )


def compute_pccm_code_identity() -> Tuple[str, Dict[str, str]]:
    """Compute sorted per-file and aggregate SHA-256 across all `pccm/*.py` source files."""
    pccm_dir = Path(__file__).resolve().parent
    files: Dict[str, str] = {}
    agg = hashlib.sha256()
    for fp in sorted(pccm_dir.glob("*.py")):
        fh = sha256_file_exact(fp)
        files[fp.name] = fh
        agg.update(f"{fp.name}:{fh}\n".encode("utf-8"))
    return agg.hexdigest(), files


# Fixed external trusted release lockfile (OUTSIDE both `pccm/*.py` and `stage12_release_manifest.json`!).
# Official entrypoints ALWAYS derive the approved full-file SHA-256 from this fixed lockfile (no CLI override!).
TRUSTED_RELEASE_LOCKFILE_PATH = (
    Path(__file__).resolve().parent.parent / "pccm_results" / "lineage" / "stage12_release_manifest.sha256"
)


def read_trusted_release_manifest_sha256(lockfile_path: Optional[Path] = None) -> str:
    """Read the single approved 64-hex SHA-256 from the fixed external release lockfile."""
    lp = TRUSTED_RELEASE_LOCKFILE_PATH if lockfile_path is None else Path(lockfile_path)
    if not lp.exists():
        raise FileNotFoundError(
            f"PRE-REGISTRATION BLOCK: fixed trusted external release lockfile missing: {lp}"
        )
    lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: trusted release lockfile {lp} must have exactly 1 non-empty line, got {len(lines)}"
        )
    parts = lines[0].split()
    sha = parts[0] if parts else ""
    if not is_valid_sha256_hex(sha):
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: trusted release lockfile {lp} has invalid 64-hex SHA-256: {sha!r}"
        )
    if len(parts) >= 2 and parts[1] != "stage12_release_manifest.json":
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: trusted release lockfile {lp} targets unexpected file: {parts[1]!r}"
        )
    return sha


def load_and_verify_release_manifest(
    release_manifest_path: Path,
    expected_release_manifest_sha256: Optional[str] = None,
    expected_lineage_sha256: Optional[str] = None,
    verify_live_code: bool = True,
) -> Dict:
    """Verify external Stage 1.2 release manifest (stored OUTSIDE `pccm/*.py` so code hashing is non-circular!).
    Enforces THREE layers of defense:
      1) ALWAYS reads the approved full-file SHA-256 from the fixed trusted lockfile `TRUSTED_RELEASE_LOCKFILE_PATH`!
         If `expected_release_manifest_sha256` is also supplied via CLI, it MUST strictly equal the trusted lockfile!
      2) Full-file SHA-256 of `release_manifest_path` MUST equal the trusted lockfile digest!
      3) Every semantic field (strict key allowlist, exact finite numeric types, platform, matrix, upstream/model/ckpt/
         metric hashes, lineage hash, and live 18/18 `pccm/*.py` parity) MUST match the frozen contract!
    """
    rp = Path(release_manifest_path)
    if not rp.exists():
        raise FileNotFoundError(f"PRE-REGISTRATION BLOCK: release manifest not found: {rp}")
    trusted_sha = read_trusted_release_manifest_sha256()
    if expected_release_manifest_sha256 is not None:
        if not is_valid_sha256_hex(expected_release_manifest_sha256):
            raise RuntimeError(
                f"PRE-REGISTRATION BLOCK: expected_release_manifest_sha256 must be valid 64-hex, got {expected_release_manifest_sha256!r}"
            )
        if expected_release_manifest_sha256 != trusted_sha:
            raise RuntimeError(
                f"PRE-REGISTRATION BLOCK: CLI expected_release_manifest_sha256 != fixed trusted lockfile!\n"
                f"  cli    : {expected_release_manifest_sha256}\n  trusted: {trusted_sha}"
            )
    got_file_sha = sha256_file_exact(rp)
    if got_file_sha != trusted_sha:
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: release manifest file SHA-256 mismatch vs trusted lockfile!\n"
            f"  got    : {got_file_sha}\n  trusted: {trusted_sha}"
        )
    rel = json.loads(rp.read_text(encoding="utf-8"))
    if not isinstance(rel, dict):
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest must be a JSON object!")
    required_keys = {
        "schema_version",
        "official_platform",
        "approved_stage12_matrix",
        "approved_lineage_manifest_schema",
        "approved_lineage_manifest_sha256",
        "approved_code_sha256",
        "approved_code_files_sha256",
        "approved_upstream_ref_sha256",
        "approved_base_models_sha256",
        "approved_checkpoints_sha256",
        "approved_metric_package_versions",
        "approved_item_timeout_s",
        "approved_single_turn_budget_max",
        "approved_boot_n",
        "approved_boot_seed",
        "approved_margin_pts",
    }
    optional_keys = {"release_version", "generated_utc", "notes"}
    missing_k = sorted(required_keys - set(rel.keys()))
    extra_k = sorted(set(rel.keys()) - (required_keys | optional_keys))
    if missing_k or extra_k:
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: release manifest schema keys invalid (missing={missing_k}, extra={extra_k})!"
        )
    if rel.get("schema_version") != "pccm_stage12_release_manifest_v1":
        raise RuntimeError(f"PRE-REGISTRATION BLOCK: unexpected release manifest schema: {rel.get('schema_version')!r}")
    if rel.get("official_platform") != "linux":
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: release manifest official_platform={rel.get('official_platform')!r} != 'linux'!"
        )
    if rel.get("approved_stage12_matrix") != list(PREREGISTERED_STAGE12_MATRIX):
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: release manifest approved_stage12_matrix mismatch: {rel.get('approved_stage12_matrix')!r}"
        )
    if rel.get("approved_lineage_manifest_schema") != FROZEN_LINEAGE_MANIFEST_SCHEMA:
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: release manifest lineage schema={rel.get('approved_lineage_manifest_schema')!r} "
            f"!= {FROZEN_LINEAGE_MANIFEST_SCHEMA!r}"
        )
    if rel.get("approved_upstream_ref_sha256") != UPSTREAM_REF_EXPECTED_SHA256:
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest approved_upstream_ref_sha256 mismatch!")
    if rel.get("approved_base_models_sha256") != FROZEN_BASE_MODELS_SHA256:
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest approved_base_models_sha256 mismatch!")
    if rel.get("approved_checkpoints_sha256") != FROZEN_CHECKPOINTS_SHA256:
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest approved_checkpoints_sha256 mismatch!")
    if rel.get("approved_metric_package_versions") != FROZEN_METRIC_PACKAGE_VERSIONS:
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest approved_metric_package_versions mismatch!")
    to_raw = rel.get("approved_item_timeout_s")
    if isinstance(to_raw, bool) or not isinstance(to_raw, (int, float)):
        raise RuntimeError(f"PRE-REGISTRATION BLOCK: approved_item_timeout_s must be finite number, got {to_raw!r}")
    if abs(require_finite_positive_float(to_raw, "approved_item_timeout_s") - float(FROZEN_ITEM_TIMEOUT_S)) > 1e-6:
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest approved_item_timeout_s mismatch!")
    bmax_raw = rel.get("approved_single_turn_budget_max")
    if isinstance(bmax_raw, bool) or not isinstance(bmax_raw, int) or bmax_raw != int(FROZEN_SINGLE_TURN_BUDGET_MAX):
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest approved_single_turn_budget_max mismatch!")
    bn_raw = rel.get("approved_boot_n")
    bs_raw = rel.get("approved_boot_seed")
    if (
        isinstance(bn_raw, bool) or not isinstance(bn_raw, int) or bn_raw != int(FROZEN_BOOT_N)
        or isinstance(bs_raw, bool) or not isinstance(bs_raw, int) or bs_raw != int(FROZEN_BOOT_SEED)
    ):
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest approved_boot_n/seed mismatch!")
    m_raw = rel.get("approved_margin_pts")
    if (
        isinstance(m_raw, bool)
        or not isinstance(m_raw, (int, float))
        or (not math.isfinite(float(m_raw)))
        or abs(float(m_raw) - float(FROZEN_MARGIN_PTS)) > 1e-12
    ):
        raise RuntimeError(f"PRE-REGISTRATION BLOCK: release manifest approved_margin_pts invalid/mismatch: {m_raw!r}")

    app_code_sha = rel.get("approved_code_sha256")
    app_files = rel.get("approved_code_files_sha256")
    app_lin_sha = rel.get("approved_lineage_manifest_sha256")
    if not is_valid_sha256_hex(app_code_sha):
        raise RuntimeError(f"PRE-REGISTRATION BLOCK: invalid approved_code_sha256: {app_code_sha!r}")
    if not isinstance(app_files, dict) or not app_files:
        raise RuntimeError("PRE-REGISTRATION BLOCK: release manifest missing approved_code_files_sha256!")
    # Recompute internal aggregate consistency over approved_code_files_sha256
    agg = hashlib.sha256()
    for fname in sorted(app_files.keys()):
        fh = app_files[fname]
        if not is_valid_sha256_hex(fh):
            raise RuntimeError(f"PRE-REGISTRATION BLOCK: invalid file hash for {fname!r}: {fh!r}")
        agg.update(f"{fname}:{fh}\n".encode("utf-8"))
    if agg.hexdigest() != app_code_sha:
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: release manifest internal code_sha256 mismatch: "
            f"{agg.hexdigest()} != {app_code_sha}"
        )
    exp_lin = FROZEN_LINEAGE_MANIFEST_SHA256 if expected_lineage_sha256 is None else expected_lineage_sha256
    if app_lin_sha != exp_lin:
        raise RuntimeError(
            f"PRE-REGISTRATION BLOCK: release manifest lineage SHA-256 mismatch: {app_lin_sha} != {exp_lin}"
        )
    if verify_live_code:
        live_agg, live_files = compute_pccm_code_identity()
        if live_agg != app_code_sha or live_files != app_files:
            diff_k = sorted(k for k in (set(live_files) | set(app_files)) if live_files.get(k) != app_files.get(k))
            raise RuntimeError(
                f"PRE-REGISTRATION BLOCK: live `pccm/*.py` code does NOT match approved release manifest! "
                f"live={live_agg}, approved={app_code_sha}, diff_files={diff_k}"
            )
    rel["_verified_release_manifest_sha256"] = trusted_sha
    return rel


def verify_system_runmeta_against_registry(
    meta: Dict,
    manifest_sha256: str,
    expect_split: str = "primary",
    enforce_frozen_registry: bool = True,
    expected_code_sha256: Optional[str] = None,
    expected_release_manifest_sha256: Optional[str] = None,
) -> str:
    """Strictly verify a companion `.runmeta.json` has ALL mandatory identity fields explicitly present
    (INCLUDING `code_sha256`, `release_manifest_sha256`, and non-empty `run_id`!) and matches the pre-registered Stage 1.2 specification.
    """
    if not isinstance(meta, dict):
        raise ValueError("Runmeta must be a JSON object!")
    req_keys = (
        "run_id", "mode", "system", "preregistered_system_key", "code_sha256",
        "model_identity_sha256", "upstream_ref_sha256", "metric_package_versions",
        "lineage_manifest_sha256", "heldout_split", "blind_mode", "per_task", "item_timeout_s",
    )
    missing = [k for k in req_keys if k not in meta]
    if missing:
        raise ValueError(f"Runmeta missing mandatory identity keys: {missing}")
    rid = meta["run_id"]
    if not isinstance(rid, str) or rid.strip() == "":
        raise ValueError(f"Runmeta missing valid non-empty string `run_id`: {rid!r}")
    c_sha = meta["code_sha256"]
    if not is_valid_sha256_hex(c_sha):
        raise ValueError(f"Runmeta missing valid 64-hex `code_sha256`: {c_sha!r}")
    if expected_code_sha256 is not None and c_sha != expected_code_sha256:
        raise ValueError(
            f"Runmeta `code_sha256` mismatch vs approved release manifest: {c_sha} != {expected_code_sha256}"
        )
    if expected_release_manifest_sha256 is not None:
        r_sha = meta.get("release_manifest_sha256")
        if not is_valid_sha256_hex(r_sha) or r_sha != expected_release_manifest_sha256:
            raise ValueError(
                f"Runmeta `release_manifest_sha256` mismatch vs approved release manifest: "
                f"{r_sha!r} != {expected_release_manifest_sha256!r}"
            )
    if meta["mode"] != "heldout":
        raise ValueError(f"Runmeta mode={meta['mode']!r} != 'heldout'")
    if meta["blind_mode"] is not True:
        raise ValueError(f"Runmeta blind_mode={meta['blind_mode']!r} != True")
    if meta["heldout_split"] != expect_split:
        raise ValueError(f"Runmeta heldout_split={meta['heldout_split']!r} != {expect_split!r}")
    if meta["lineage_manifest_sha256"] != manifest_sha256:
        raise ValueError(
            f"Runmeta lineage_manifest_sha256={meta['lineage_manifest_sha256']!r} != {manifest_sha256!r}"
        )
    if meta["per_task"] != 30:
        raise ValueError(f"Runmeta per_task={meta['per_task']!r} != 30")
    t_val = require_finite_positive_float(meta["item_timeout_s"], "runmeta.item_timeout_s")
    if abs(t_val - float(FROZEN_ITEM_TIMEOUT_S)) > 1e-6:
        raise ValueError(f"Runmeta item_timeout_s={t_val} != {FROZEN_ITEM_TIMEOUT_S}")

    mid = meta["model_identity_sha256"]
    if not isinstance(mid, dict):
        raise ValueError("Runmeta model_identity_sha256 must be a dict!")
    for fk in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json", "weights_agg_sha256"):
        if not is_valid_sha256_hex(mid.get(fk)):
            raise ValueError(f"Runmeta model_identity_sha256[{fk!r}] missing or invalid 64-hex: {mid.get(fk)!r}")

    uref = meta["upstream_ref_sha256"]
    if not isinstance(uref, dict):
        raise ValueError("Runmeta upstream_ref_sha256 must be a dict!")
    for fname, exp_h in UPSTREAM_REF_EXPECTED_SHA256.items():
        if uref.get(fname) != exp_h:
            raise ValueError(f"Runmeta upstream_ref_sha256[{fname!r}] mismatch: {uref.get(fname)!r} != {exp_h!r}")

    mvers = meta["metric_package_versions"]
    if not isinstance(mvers, dict):
        raise ValueError("Runmeta metric_package_versions must be a dict!")
    for pkg, exp_v in FROZEN_METRIC_PACKAGE_VERSIONS.items():
        if mvers.get(pkg) != exp_v:
            raise ValueError(f"Runmeta metric_package_versions[{pkg!r}]={mvers.get(pkg)!r} != {exp_v!r}")

    sys_key = meta["preregistered_system_key"]
    if not isinstance(sys_key, str) or not sys_key:
        raise ValueError(f"Runmeta missing valid preregistered_system_key: {sys_key!r}")
    if enforce_frozen_registry and expect_split == "primary":
        if sys_key not in PREREGISTERED_STAGE12_PRIMARY_SPECS:
            raise ValueError(f"Runmeta preregistered_system_key={sys_key!r} is NOT in Stage 1.2 primary matrix!")
        sp = PREREGISTERED_STAGE12_PRIMARY_SPECS[sys_key]
        if meta["system"] != sp["system"]:
            raise ValueError(f"Runmeta system={meta['system']!r} != expected {sp['system']!r} for {sys_key}")
        if meta.get("ckpt_sha256") != sp["ckpt_sha256"]:
            raise ValueError(f"Runmeta ckpt_sha256={meta.get('ckpt_sha256')!r} != expected {sp['ckpt_sha256']!r} for {sys_key}")
        exp_mid = FROZEN_BASE_MODELS_SHA256[sp["model"]]
        for fk, exp_h in exp_mid.items():
            if mid.get(fk) != exp_h:
                raise ValueError(f"Runmeta base model {sp['model']}/{fk} mismatch for {sys_key}: {mid.get(fk)} != {exp_h}")
        if sp["system"] == "pccm_l1" and meta.get("single_turn_budget_max") != FROZEN_SINGLE_TURN_BUDGET_MAX:
            raise ValueError(
                f"Runmeta single_turn_budget_max={meta.get('single_turn_budget_max')!r} != {FROZEN_SINGLE_TURN_BUDGET_MAX}"
            )
    return sys_key
