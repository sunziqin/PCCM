# -*- coding: utf-8 -*-
"""
Architecture-agnostic configuration and cross-platform path resolution for PCCM.
Automatically derives depth splits (`lower_layers`, `read_at`, `route_layers`,
`teacher_layers`) for Qwen2.5-3B (36L), Qwen2.5-7B (28L), Llama-3.1-8B (32L), etc.
"""
from dataclasses import dataclass, asdict
import os
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass
class PCCMConfig:
    # --- Depth & compression topology (auto-derived from backbone `num_hidden_layers`) ---
    num_layers: int = 36
    lower_layers: int = 6
    read_at: int = 24
    route_layers: Tuple[int, ...] = (20, 21, 22, 23)
    teacher_layers: Tuple[int, ...] = (18, 20, 22, 24, 26, 28, 30, 32)
    arch_mode: str = "decoupled"  # "decoupled" (top-stage dir KV removed) | "full_dir" (ablation)

    # --- Compression & lower sliding-window geometry ---
    ratio: int = 4
    sliding_window: int = 1024
    sink_k: int = 4
    low_block: int = 512
    tail_len: int = 512
    gap_cap: int = 64

    # --- Selector & dynamic budget ---
    page_size: int = 64
    snr_mult: float = 2.0
    coalesce_pages: int = 2
    budget_max: int = 2048
    budget_min_active: int = 256
    budget_hist_frac: float = 0.30

    # --- Length-Invariant Monotonic Positive-Cone NO_READ Gate + Causal Archive-Drop KL ---
    gate_dim: int = 8            # 8D length-invariant monotonic positive-cone gate (or 14/20 legacy MLP)
    gate_kl_lo: float = 0.15     # Causal top4_kl <= 0.15 -> y_t4 = 0.0 (covers 100% of chitchat & clean neg)
    gate_kl_hi: float = 0.55     # Causal top4_kl >= 0.55 -> y_t4 = 1.0 (covers diffuse + sparse retrieval)
    gate_mkl_lo: float = 0.06    # Causal mean_kl <= 0.06 -> y_m = 0.0
    gate_mkl_hi: float = 0.18    # Causal mean_kl >= 0.18 -> y_m = 1.0
    gate_tau_lo: float = 0.035   # Legacy diffuse attention mass bounds (retained for ablations)
    gate_tau_hi: float = 0.120
    gate_peak_lo: float = 0.008
    gate_peak_hi: float = 0.025
    gate_skip_thresh: float = 0.20

    # --- Append-Only L1 Working Set (PCCML1Session) ---
    l1_cap: int = 3200
    turn0_budget_cap: int = 1536
    warm_delta_cap: int = 512
    min_new_span: int = 32

    # --- Exact chunked memory-safe attention / routing ---
    chunk_k_route: int = 4096
    sdpa_q_chunk: int = 256
    teacher_gamma: float = 0.7

    # --- Training hyperparameters ---
    cont_len: int = 128
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05  # Kept in config; lm.eval() disables dropout during training per v1/v2.2 audit

    @classmethod
    def from_model_config(cls, hf_config, arch_mode: str = "decoupled", **overrides) -> "PCCMConfig":
        """Derive consistent depth split for any Transformer CausalLM (Qwen2.5-3B/7B, Llama-3-8B, etc.)."""
        if arch_mode not in ("decoupled", "full_dir"):
            raise ValueError(f"Unsupported arch_mode={arch_mode!r}; expected 'decoupled' or 'full_dir'")
        n_layers = int(hf_config.num_hidden_layers)
        lower = max(4, int(round(n_layers / 6.0)))
        mid_end = int(round(2.0 * n_layers / 3.0))
        read_at = mid_end if arch_mode == "decoupled" else n_layers

        # Route layers: always the 4 layers immediately preceding `mid_end`
        # (invariant across `decoupled` vs `full_dir` for clean single-variable ablation!)
        r_start = max(lower, mid_end - 4)
        route_layers = tuple(range(r_start, mid_end))

        # Teacher attention layers: 8 upper-middle/top layers spanning ~[0.50*N, 0.89*N]
        if n_layers == 36:
            # Exact audited Qwen2.5-3B teacher layers
            teacher_layers = (18, 20, 22, 24, 26, 28, 30, 32)
        else:
            t_lo = n_layers // 2
            t_hi = max(t_lo + 7, int(round(n_layers * 0.89)))
            t_hi = min(n_layers - 1, t_hi)
            # 8 evenly spaced distinct layer indices
            idx = sorted({int(round(t_lo + i * (t_hi - t_lo) / 7.0)) for i in range(8)})
            teacher_layers = tuple(idx)

        cfg = cls(
            num_layers=n_layers,
            lower_layers=lower,
            read_at=read_at,
            route_layers=route_layers,
            teacher_layers=teacher_layers,
            arch_mode=arch_mode,
        )
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown PCCMConfig override: {k}")
            setattr(cfg, k, v)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        assert 1 <= self.lower_layers < self.read_at <= self.num_layers, (
            f"Invalid depth split: lower={self.lower_layers}, read_at={self.read_at}, N={self.num_layers}"
        )
        assert len(self.route_layers) >= 1
        assert min(self.route_layers) >= self.lower_layers and max(self.route_layers) < self.read_at, (
            f"route_layers {self.route_layers} must lie within [{self.lower_layers}, {self.read_at})"
        )
        assert self.ratio >= 2 and self.tail_len >= 64 and self.sliding_window >= self.low_block
        assert 0.0 <= self.gate_kl_lo < self.gate_kl_hi
        assert 0.0 <= self.gate_mkl_lo < self.gate_mkl_hi
        assert 0.0 <= self.gate_tau_lo < self.gate_tau_hi <= 1.0
        assert self.gate_dim in (8, 14, 20)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["route_layers"] = list(self.route_layers)
        d["teacher_layers"] = list(self.teacher_layers)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "PCCMConfig":
        dd = dict(d)
        if "route_layers" in dd:
            dd["route_layers"] = tuple(int(x) for x in dd["route_layers"])
        if "teacher_layers" in dd:
            dd["teacher_layers"] = tuple(int(x) for x in dd["teacher_layers"])
        cfg = cls(**dd)
        cfg.validate()
        return cfg


def resolve_pccm_paths(
    model_name_or_path: Optional[str] = None,
    data_root: Optional[str] = None,
    runs_root: Optional[str] = None,
) -> Dict[str, Path]:
    """Cross-platform path resolver supporting Linux AutoDL (`/root/autodl-tmp/pccm`)
    and local Windows GPU (`E:\\dlcm-research-20261116`), with explicit env/CLI overrides.
    """
    env_root = os.environ.get("PCCM_ROOT")
    if env_root:
        base_root = Path(env_root)
    elif Path("/root/autodl-tmp/pccm").exists():
        base_root = Path("/root/autodl-tmp/pccm")
    elif Path(r"E:\dlcm-research-20261116").exists():
        base_root = Path(r"E:\dlcm-research-20261116")
    else:
        base_root = Path.cwd()

    # Data root resolution
    if data_root is not None:
        d_root = Path(data_root)
    elif (base_root / "data").exists():
        d_root = base_root / "data"
    else:
        d_root = base_root

    # LongBench data directory
    lb_candidates = [
        d_root / "longbench" / "data",
        d_root / "longbench_data",
        Path(r"E:\dlcm-research-20261116\data\longbench\data"),
    ]
    lb_dir = next((p for p in lb_candidates if p.exists()), d_root / "longbench" / "data")

    # General training corpora (LongAlpaca / LongAlign)
    la_candidates = [
        d_root / "longalign" / "long.jsonl",
        d_root / "general" / "long.jsonl",
    ]
    lp_candidates = [
        d_root / "longalpaca" / "LongAlpaca-12k.json",
        d_root / "general" / "LongAlpaca-12k.json",
    ]
    longalign_path = next((p for p in la_candidates if p.exists()), la_candidates[0])
    longalpaca_path = next((p for p in lp_candidates if p.exists()), lp_candidates[0])

    # Model path resolution
    models_dir = base_root / "models"
    if model_name_or_path is None:
        model_path = models_dir / "Qwen2.5-3B-Instruct"
    else:
        cand = Path(model_name_or_path)
        if cand.exists():
            model_path = cand
        elif (models_dir / model_name_or_path).exists():
            model_path = models_dir / model_name_or_path
        else:
            model_path = cand

    r_root = Path(runs_root) if runs_root is not None else (base_root / "runs")
    return dict(
        base_root=base_root,
        models_dir=models_dir,
        model_path=model_path,
        data_root=d_root,
        longbench_dir=lb_dir,
        longalign_path=longalign_path,
        longalpaca_path=longalpaca_path,
        runs_root=r_root,
    )
