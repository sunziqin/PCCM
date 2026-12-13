# -*- coding: utf-8 -*-
"""
Format-Invariant Profile-Gated Dynamic Router (`ProfileGatedRouter`) + Exact Chunked FP32
Online Log-Sum-Exp 2-Hop Routing (`chunked_fp32_softmax_archive`, `score_segment_cached`,
`extract_dual_route_probs_train`).

Key Upgrade for PCCM:
  - 20D strictly detached, format-invariant, length-invariant `s_gate` feature vector combining:
      * 14D diffuse/global archive-mass features (`logit_m, m_det, e_bar, r_bar, max_m, min_e, F_1[4], F_2[4]`)
      * +6D sparse spike detectors (`min_e_1h, min_e_2h, max_r_1h, max_r_2h, top5_r_1h, top5_r_2h`)
    so `calib_head` cleanly separates BOTH diffuse long-context tasks AND sparse single-paragraph
    retrieval (`passage_en`, `MK-NIAH`) from zero-archive chitchat — with ZERO access to hidden
    states or templates and 100% gradient isolation from Branch A / Concept-LoRA / pool!
"""
import math
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .config import PCCMConfig
from .layers import get_head_dim, mid_layer_step, native_linear, repeat_kv, rotate_half


def causal_kl_to_y_read(top4_kl: float, mean_kl: float, cfg: PCCMConfig) -> float:
    """Sink-immune Causal Counterfactual Archive-Drop KL target in `[0.0, 1.0]`:
    Maps `D_KL(P_native(full) || P_native(Pinned + Working))` over the first `<= 32` answer tokens:
      - `top4_kl <= gate_kl_lo (0.15)` AND `mean_kl <= gate_mkl_lo (0.06)` -> `0.0` (chitchat / local)
      - `top4_kl >= gate_kl_hi (0.55)` OR  `mean_kl >= gate_mkl_hi (0.18)` -> `1.0` (diffuse or sparse retrieval)
    Completely immune to interior attention sinks (which absorb 6-11% attention weight with ~0.03 causal KL).
    """
    y_t4 = float(min(1.0, max(0.0, (float(top4_kl) - float(cfg.gate_kl_lo)) / max(1e-6, float(cfg.gate_kl_hi - cfg.gate_kl_lo)))))
    y_m = float(min(1.0, max(0.0, (float(mean_kl) - float(cfg.gate_mkl_lo)) / max(1e-6, float(cfg.gate_mkl_hi - cfg.gate_mkl_lo)))))
    return max(y_t4, y_m)


def teacher_peak_to_y_read(t_peak: float, cfg: PCCMConfig, max_c_32: Optional[float] = None) -> float:
    """Legacy attention-mass teacher target (retained for ablations / backward compatibility)."""
    lo = float(cfg.gate_tau_lo)
    hi = float(cfg.gate_tau_hi)
    y_diff = float(min(1.0, max(0.0, (float(t_peak) - lo) / max(1e-6, hi - lo))))
    if max_c_32 is None:
        return y_diff
    p_lo = float(cfg.gate_peak_lo)
    p_hi = float(cfg.gate_peak_hi)
    y_sparse = float(min(1.0, max(0.0, (float(max_c_32) - p_lo) / max(1e-6, p_hi - p_lo))))
    return max(y_diff, y_sparse)


def compute_profile_features_fp32(all_heads_det: torch.Tensor) -> torch.Tensor:
    """Strictly format-invariant & length-invariant 4D profile per head from detached `[H, C]` FP32 probs:
    `[m_h, log(m_h + 1e-4)/5, e_h, log1p(50 * max_c a_{h,c})/4]`.
    NOTE: Uses `50 * max(a)` instead of `C * max(a)` so interior sinks NEVER blow up linearly with `C` at 30K-128K!
    """
    H, C = all_heads_det.shape
    a = all_heads_det.float().clamp_min(0.0)
    m_h = a.sum(dim=-1).clamp(0.0, 1.0)
    lm_h = torch.log(m_h.clamp_min(1e-4)) / 5.0
    p_cond = (a + 1e-9) / (m_h[:, None] + float(C) * 1e-9)
    denom = math.log(max(2, C))
    e_h = -(p_cond * p_cond.clamp_min(1e-12).log()).sum(dim=-1) / denom
    e_h = e_h.clamp(0.0, 1.0)
    r_h = torch.log1p(50.0 * a.max(dim=-1).values) / 4.0
    return torch.stack([m_h, lm_h, e_h, r_h], dim=-1)


def compute_s_gate_features(
    F_prof: torch.Tensor,
    w_det: torch.Tensor,
    m_det: torch.Tensor,
    half: int,
    gate_dim: int = 8,
) -> torch.Tensor:
    """Single source of truth for detached `s_gate` vector fed to Branch B (`calib_head`).
      - `gate_dim == 8` (PCCM default): 8 strictly length-invariant, positive-cone features (every coordinate
        monotonically increases with stronger archive mass or sharper head localization; fixed positive
        physical scaling preserves 100% monotonicity and unit-scale conditioning for online SGD):
        `[m_arc, m_1h_top5, inv_e_1h_top5, inv_e_2h_top5, pmax_1h_top5, pmax_2h_top5, me_1h_top5, me_2h_top5]`.
      - `gate_dim == 14/20`: legacy unconstrained MLP feature sets retained for ablations.
    """
    if gate_dim == 8:
        k5 = min(5, half)
        m_h = F_prof[:, 0]
        inv_e_h = 1.0 - F_prof[:, 2]
        pmax_h = F_prof[:, 3]
        me_h = m_h * inv_e_h
        m_1h_top5 = m_h[:half].topk(k5).values.mean()
        inv_e_1h_top5 = inv_e_h[:half].topk(k5).values.mean()
        inv_e_2h_top5 = inv_e_h[half:].topk(k5).values.mean()
        pmax_1h_top5 = pmax_h[:half].topk(k5).values.mean()
        pmax_2h_top5 = pmax_h[half:].topk(k5).values.mean()
        me_1h_top5 = me_h[:half].topk(k5).values.mean()
        me_2h_top5 = me_h[half:].topk(k5).values.mean()
        return torch.stack([
            (m_det - 0.10) * 8.0,
            (m_1h_top5 - 0.15) * 6.0,
            (inv_e_1h_top5 - 0.50) * 6.0,
            (inv_e_2h_top5 - 0.50) * 6.0,
            (pmax_1h_top5 - 0.10) * 8.0,
            (pmax_2h_top5 - 0.10) * 8.0,
            (me_1h_top5 - 0.03) * 25.0,
            (me_2h_top5 - 0.03) * 25.0,
        ], dim=0)

    F_1 = F_prof[:half].mean(dim=0)
    F_2 = F_prof[half:].mean(dim=0)
    logit_m = torch.log(m_det / (1.0 - m_det)) / 4.0
    e_bar = (w_det * F_prof[:, 2]).sum()
    r_bar = (w_det * F_prof[:, 3]).sum()
    max_m = F_prof[:, 0].max()
    min_e = F_prof[:, 2].min()

    base_14 = torch.cat([
        logit_m.view(1), m_det.view(1), e_bar.view(1), r_bar.view(1),
        max_m.view(1), min_e.view(1), F_1, F_2,
    ], dim=0)
    if gate_dim == 14:
        return base_14
    if gate_dim == 20:
        k_top = min(5, half)
        min_e_1h = F_prof[:half, 2].min()
        min_e_2h = F_prof[half:, 2].min()
        max_r_1h = F_prof[:half, 3].max()
        max_r_2h = F_prof[half:, 3].max()
        top5_r_1h = torch.topk(F_prof[:half, 3], k_top).values.mean()
        top5_r_2h = torch.topk(F_prof[half:, 3], k_top).values.mean()
        return torch.cat([
            base_14,
            min_e_1h.view(1), min_e_2h.view(1),
            max_r_1h.view(1), max_r_2h.view(1),
            top5_r_1h.view(1), top5_r_2h.view(1),
        ], dim=0)
    raise ValueError(f"Unsupported gate_dim={gate_dim}; expected 8, 14, or 20")


class ProfileGatedRouter(nn.Module):
    """Format-Invariant Attention-Profile Dynamic Head Router + Monotonic Positive-Cone NO_READ Gate.
      - ZERO access to hidden states or templates -> 100% immune to ChatML/raw distribution shift.
      - Branch A (ranking weights `w`): zero-initialized residual MLPs over `static_logits` ->
        exact uniform `1/H` at step 0; trains ONLY from `L_rank`.
      - Branch B (`calib_head`): 100% detached `s_gate`:
          * `gate_dim == 8` (default PCCM): 9-parameter Monotonic Positive-Cone Logistic Gate
            `logit = sum(softplus(theta_k) * s_gate_k) + bias`. Provably monotonic: stronger archive
            mass or sharper head focus can NEVER decrease `p_read` out-of-distribution!
          * `gate_dim in (14, 20)`: legacy MLP head for ablations.
        Trains ONLY from `L_gate` with zero gradient leak to Branch A / LoRA / pool.
    """
    def __init__(self, n_heads: int = 128, gate_dim: int = 8):
        super().__init__()
        assert n_heads % 2 == 0 and n_heads >= 2
        assert gate_dim in (8, 14, 20)
        self.n_heads = int(n_heads)
        self.half = self.n_heads // 2
        self.gate_dim = int(gate_dim)

        # Branch A: Dynamic head weighting (zero-init residuals over static prior)
        self.static_logits = nn.Parameter(torch.zeros(self.n_heads))
        self.prof_fc1 = nn.Linear(12, 24)
        self.prof_out = nn.Linear(24, 1)
        self.regime_fc1 = nn.Linear(12, 16)
        self.regime_out = nn.Linear(16, self.n_heads)
        nn.init.zeros_(self.prof_out.weight)
        nn.init.zeros_(self.prof_out.bias)
        nn.init.zeros_(self.regime_out.weight)
        nn.init.zeros_(self.regime_out.bias)

        # Branch B: Strictly isolated NO_READ calibration head
        if self.gate_dim == 8:
            self.calib_theta = nn.Parameter(torch.full((8,), -1.0))
            self.calib_bias = nn.Parameter(torch.zeros(1))
        else:
            cal_hid = 32 if gate_dim == 20 else 24
            self.calib_fc1 = nn.Linear(self.gate_dim, cal_hid)
            self.calib_out = nn.Linear(cal_hid, 1)

    def branch_a_params(self):
        return [
            self.static_logits,
            self.prof_fc1.weight, self.prof_fc1.bias,
            self.prof_out.weight, self.prof_out.bias,
            self.regime_fc1.weight, self.regime_fc1.bias,
            self.regime_out.weight, self.regime_out.bias,
        ]

    def branch_b_params(self):
        if self.gate_dim == 8:
            return [self.calib_theta, self.calib_bias]
        return [
            self.calib_fc1.weight, self.calib_fc1.bias,
            self.calib_out.weight, self.calib_out.bias,
        ]

    def score_gate_logit(self, s_gate: torch.Tensor) -> torch.Tensor:
        if self.gate_dim == 8:
            w_pos = F.softplus(self.calib_theta.float())
            return (s_gate.float() * w_pos).sum() + self.calib_bias.float().squeeze(0)
        return self.calib_out(F.gelu(self.calib_fc1(s_gate))).squeeze(-1)

    @torch.no_grad()
    def extract_s_gate(self, all_heads: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Extract exact detached `s_gate` vector and diagnostics using current Branch A weights."""
        ah_f32 = all_heads.float()
        F_prof = compute_profile_features_fp32(ah_f32)
        F_1 = F_prof[: self.half].mean(dim=0)
        F_2 = F_prof[self.half :].mean(dim=0)
        g_stats = torch.cat([
            F_1, F_2,
            F_prof[: self.half, 0].max().view(1),
            F_prof[self.half :, 0].max().view(1),
            F_prof[: self.half, 2].min().view(1),
            F_prof[self.half :, 2].min().view(1),
        ], dim=0)
        x_h = torch.cat([
            F_prof,
            F_1[None, :].expand(self.n_heads, 4),
            F_2[None, :].expand(self.n_heads, 4),
        ], dim=-1)
        delta_prof = self.prof_out(F.gelu(self.prof_fc1(x_h))).squeeze(-1)
        delta_reg = self.regime_out(F.gelu(self.regime_fc1(g_stats)))
        w = torch.softmax(self.static_logits.float() + delta_prof + delta_reg, dim=-1)
        m_det = (w[:, None] * ah_f32).sum().clamp(1e-6, 1.0 - 1e-6)
        s_gate = compute_s_gate_features(F_prof, w, m_det, self.half, gate_dim=self.gate_dim)
        p_read = torch.sigmoid(self.score_gate_logit(s_gate))
        diag = dict(
            M_arc=float(m_det.item()),
            e_bar=float((w * F_prof[:, 2]).sum().item()),
            r_bar=float((w * F_prof[:, 3]).sum().item()),
            min_e_1h=float(F_prof[: self.half, 2].min().item()),
            max_r_1h=float(F_prof[: self.half, 3].max().item()),
            p_read=float(p_read.item()),
        )
        return s_gate, diag

    def forward(self, _unused_hq, all_heads: torch.Tensor):
        assert all_heads.ndim == 2 and all_heads.shape[0] == self.n_heads, (
            f"Expected all_heads [{self.n_heads}, C], got {tuple(all_heads.shape)}"
        )
        ah_f32 = all_heads.float()
        with torch.no_grad():
            F_prof = compute_profile_features_fp32(ah_f32.detach())
            F_1 = F_prof[: self.half].mean(dim=0)
            F_2 = F_prof[self.half :].mean(dim=0)
            g_stats = torch.cat([
                F_1, F_2,
                F_prof[: self.half, 0].max().view(1),
                F_prof[self.half :, 0].max().view(1),
                F_prof[: self.half, 2].min().view(1),
                F_prof[self.half :, 2].min().view(1),
            ], dim=0)
            x_h = torch.cat([
                F_prof,
                F_1[None, :].expand(self.n_heads, 4),
                F_2[None, :].expand(self.n_heads, 4),
            ], dim=-1)

        with torch.autocast(device_type=ah_f32.device.type, enabled=False):
            delta_prof = self.prof_out(F.gelu(self.prof_fc1(x_h))).squeeze(-1)
            delta_reg = self.regime_out(F.gelu(self.regime_fc1(g_stats)))
            w = torch.softmax(self.static_logits.float() + delta_prof + delta_reg, dim=-1)
            cp_raw = (w[:, None] * ah_f32).sum(dim=0)
            m_arc_raw = cp_raw.sum()
            cp_norm = cp_raw / m_arc_raw.clamp_min(1e-8)

            with torch.no_grad():
                m_det = m_arc_raw.detach().clamp(1e-6, 1.0 - 1e-6)
                w_det = w.detach()
                s_gate = compute_s_gate_features(F_prof, w_det, m_det, self.half, gate_dim=self.gate_dim)
                e_bar = (w_det * F_prof[:, 2]).sum()
                r_bar = (w_det * F_prof[:, 3]).sum()

            p_read_logit = self.score_gate_logit(s_gate)
            p_read = torch.sigmoid(p_read_logit)

        diag = dict(
            M_arc=float(m_det.item()),
            e_bar=float(e_bar.item()),
            r_bar=float(r_bar.item()),
            max_r_1h=float(F_prof[: self.half, 3].max().item()),
            min_e_1h=float(F_prof[: self.half, 2].min().item()),
            p_read=float(p_read.detach().item()),
        )
        return cp_norm, w, p_read_logit, p_read, diag


# ==================== 2. EXACT CHUNKED FP32 ONLINE LOG-SUM-EXP ROUTING ====================
@torch.inference_mode()
def chunked_fp32_softmax_archive(
    q_sub: torch.Tensor,
    k_raw_nkv: torch.Tensor,
    q_abs_pos: Optional[torch.Tensor],
    P: int,
    C: int,
    hd: int,
    chunk_k: int = 4096,
    seg_start: Optional[int] = None,
    seg_len: int = 0,
    w_sub: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact online log-sum-exp FP32 attention over FULL causal unrepeated GQA keys `[nkv, K_tot, hd]`.
    Never materializes `[nq, Q, K_tot]` -> 128K VRAM-safe!
    """
    nq, Q, _ = q_sub.shape
    nkv, K_tot, _ = k_raw_nkv.shape
    n_rep = nq // nkv
    dev = q_sub.device
    scale = 1.0 / math.sqrt(float(hd))

    with torch.autocast(device_type=dev.type, enabled=False):
        q_g = (q_sub.float() * scale).view(nkv, n_rep * Q, hd)
        m_max = torch.full((nkv, n_rep, Q), -float("inf"), device=dev, dtype=torch.float32)
        l_sum = torch.zeros((nkv, n_rep, Q), device=dev, dtype=torch.float32)
        max_q_abs = int(q_abs_pos.max().item()) if q_abs_pos is not None else K_tot - 1

        for k0 in range(0, K_tot, chunk_k):
            if k0 > max_q_abs:
                break
            k1 = min(K_tot, k0 + chunk_k)
            kc = k_raw_nkv[:, k0:k1].float()
            sc = torch.matmul(q_g, kc.transpose(-2, -1)).view(nkv, n_rep, Q, k1 - k0)
            mask_hi = None
            if q_abs_pos is not None:
                ki = torch.arange(k0, k1, device=dev)[None, :]
                m_hi = ki > q_abs_pos[:, None]
                if bool(m_hi.any()):
                    mask_hi = m_hi[None, None, :, :]
                    sc = sc.masked_fill(mask_hi, -float("inf"))
            c_max = sc.max(dim=-1).values
            new_max = torch.maximum(m_max, c_max)
            safe_new_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
            prev_scale = torch.where(torch.isfinite(m_max), torch.exp(m_max - safe_new_max), torch.zeros_like(m_max))
            cur_exp = torch.exp(sc - safe_new_max[..., None])
            if mask_hi is not None:
                cur_exp = cur_exp.masked_fill(mask_hi, 0.0)
            l_sum = l_sum * prev_scale + cur_exp.sum(dim=-1)
            m_max = new_max
            del kc, sc, cur_exp

        log_z = m_max + torch.log(l_sum.clamp_min(1e-30))

        arc_out = torch.zeros((nq, C), device=dev, dtype=torch.float32)
        for c0 in range(0, C, chunk_k):
            c1 = min(C, c0 + chunk_k)
            kc = k_raw_nkv[:, P + c0 : P + c1].float()
            sc = torch.matmul(q_g, kc.transpose(-2, -1)).view(nkv, n_rep, Q, c1 - c0)
            pr = torch.exp(sc - log_z[..., None])
            if w_sub is None:
                assert Q == 1
                arc_out[:, c0:c1] = pr[:, :, 0, :].reshape(nq, c1 - c0)
            else:
                arc_out[:, c0:c1] = (pr * w_sub[None, None, :, None]).sum(dim=2).reshape(nq, c1 - c0)
            del kc, sc, pr

        seg_out = None
        if seg_start is not None and seg_len > 0:
            assert Q == 1
            ks = k_raw_nkv[:, seg_start : seg_start + seg_len].float()
            sc_s = torch.matmul(q_g, ks.transpose(-2, -1)).view(nkv, n_rep, 1, seg_len)
            seg_out = torch.exp(sc_s - log_z[..., None])[:, :, 0, :].reshape(nq, seg_len)
            del ks, sc_s

    return arc_out, seg_out


def _select_active_2hop_indices(seg_w_acc: torch.Tensor, n_route_layers: int, seg_active_len: int):
    w_soft = (seg_w_acc / float(n_route_layers)).clamp_min(0.0).pow(0.7)
    w_norm = w_soft / w_soft.sum().clamp_min(1e-8)
    act_mask = w_norm > max(1.5e-3, 0.25 / float(seg_active_len))
    active_idx = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        active_idx = torch.arange(seg_active_len, device=w_soft.device)
    if active_idx.numel() > 160:
        top_pos = torch.topk(w_norm[active_idx], 160).indices
        active_idx = active_idx[top_pos].sort().values
    w_act = w_norm[active_idx]
    w_act = w_act / w_act.sum().clamp_min(1e-8)
    return active_idx, w_act


def extract_dual_route_probs_train(
    core,
    router: ProfileGatedRouter,
    h_p: torch.Tensor,
    h_c: torch.Tensor,
    h_r: torch.Tensor,
    pos_p: torch.Tensor,
    pos_c: torch.Tensor,
    pos_r: torch.Tensor,
    cfg: PCCMConfig,
    checkpoint: bool = True,
):
    """Differentiable training 2-hop router across `cfg.route_layers`."""
    P, C, L = h_p.shape[1], h_c.shape[1], h_r.shape[1]
    PC = P + C
    nq = int(core.config.num_attention_heads)
    nkv = int(core.config.num_key_value_heads)
    n_rep = nq // nkv
    route_layers = cfg.route_layers
    rset = set(route_layers)
    route_end = max(route_layers) + 1
    seg_active_len = max(1, L - 5)
    seg_w_acc = torch.zeros(seg_active_len, device=h_r.device, dtype=torch.float32)
    layer_q, layer_k_all, head_1hop = [], [], []

    for ly in range(cfg.lower_layers, route_end):
        layer = core.layers[ly]
        if ly in rset:
            attn = layer.self_attn
            hd = get_head_dim(core, layer)
            np_ = layer.input_layernorm(h_p)
            kp = native_linear(attn.k_proj, np_).view(1, P, nkv, hd).transpose(1, 2)
            cp_, sp_ = core.rotary_emb(kp, pos_p)
            kp = kp * cp_[:, None] + rotate_half(kp) * sp_[:, None]

            nc = layer.input_layernorm(h_c)
            kc = attn.k_proj(nc).view(1, C, nkv, hd).transpose(1, 2)
            cc, sc = core.rotary_emb(kc, pos_c)
            kc = kc * cc[:, None] + rotate_half(kc) * sc[:, None]

            nr = layer.input_layernorm(h_r)
            qr = native_linear(attn.q_proj, nr).view(1, L, nq, hd).transpose(1, 2)
            kr = native_linear(attn.k_proj, nr).view(1, L, nkv, hd).transpose(1, 2)
            cr, sr = core.rotary_emb(qr, pos_r)
            qr = qr * cr[:, None] + rotate_half(qr) * sr[:, None]
            kr = kr * cr[:, None] + rotate_half(kr) * sr[:, None]

            k_rep = repeat_kv(torch.cat([kp, kc, kr], dim=2), n_rep)
            with torch.autocast(device_type=h_r.device.type, enabled=False):
                sc_last = torch.matmul(qr[:, :, -1:].float(), k_rep.float().transpose(-2, -1)) / math.sqrt(float(hd))
                pr_last = torch.softmax(sc_last, dim=-1)[0, :, 0, :]
                head_1hop.append(pr_last[:, P:PC])
                seg_w_acc = seg_w_acc + pr_last[:, PC : PC + seg_active_len].detach().mean(dim=0)
            layer_q.append(qr)
            layer_k_all.append(k_rep)

        if ly < route_end - 1:
            if checkpoint and torch.is_grad_enabled():
                h_p, h_c, h_r = grad_ckpt(
                    lambda hp_, hc_, hr_, l_=layer: mid_layer_step(core, l_, hp_, hc_, hr_, pos_p, pos_c, pos_r),
                    h_p, h_c, h_r, use_reentrant=False,
                )
            else:
                h_p, h_c, h_r = mid_layer_step(core, layer, h_p, h_c, h_r, pos_p, pos_c, pos_r)

    with torch.no_grad():
        active_idx, w_act = _select_active_2hop_indices(seg_w_acc, len(route_layers), seg_active_len)

    head_2hop = []
    k_pos_idx = torch.arange(PC + L, device=w_act.device)[None, :]
    for ly_i, ly in enumerate(route_layers):
        hd = get_head_dim(core, core.layers[ly])
        q_seg = layer_q[ly_i]
        k_rep = layer_k_all[ly_i]
        acc_2hop = torch.zeros((nq, C), device=w_act.device, dtype=torch.float32)
        with torch.autocast(device_type=w_act.device.type, enabled=False):
            kf = k_rep[0].float()
            for s0 in range(0, active_idx.numel(), 32):
                sub_idx = active_idx[s0 : s0 + 32]
                q_sub = q_seg[0, :, sub_idx].float()
                sc = torch.matmul(q_sub, kf.transpose(-2, -1)) / math.sqrt(float(hd))
                q_abs = (PC + sub_idx)[:, None]
                sc = sc.masked_fill((k_pos_idx > q_abs)[None, :, :], -1e9)
                pr = torch.softmax(sc, dim=-1)[:, :, P:PC]
                acc_2hop = acc_2hop + (pr * w_act[s0 : s0 + 32][None, :, None]).sum(dim=1)
        head_2hop.append(acc_2hop)

    all_heads = torch.cat(head_1hop + head_2hop, dim=0)
    return router(None, all_heads)


@torch.inference_mode()
def score_segment_cached(
    core,
    lm,
    router: ProfileGatedRouter,
    pc_cache,
    raw_seg: torch.Tensor,
    seg_pos: torch.Tensor,
    P: int,
    C: int,
    cfg: PCCMConfig,
    chunk_k: Optional[int] = None,
    q_chunk: Optional[int] = None,
    return_all_heads: bool = False,
):
    """Exact 128K-safe cached 2-hop router matching `extract_dual_route_probs_train`."""
    L = raw_seg.shape[1]
    base_len = pc_cache.layers[cfg.lower_layers].keys.shape[2]
    nq = int(core.config.num_attention_heads)
    nkv = int(core.config.num_key_value_heads)
    n_rep = nq // nkv
    route_layers = cfg.route_layers
    rset = set(route_layers)
    route_end = max(route_layers) + 1
    seg_active_len = max(1, L - 5)
    seg_w_acc = torch.zeros(seg_active_len, device=raw_seg.device, dtype=torch.float32)
    layer_q, layer_k_raw, head_1hop = [], [], []
    ck = int(cfg.chunk_k_route if chunk_k is None else chunk_k)
    qc = int(cfg.sdpa_q_chunk if q_chunk is None else q_chunk)

    with lm.disable_adapter():
        h = raw_seg
        for ly in range(cfg.lower_layers, route_end):
            layer = core.layers[ly]
            attn = layer.self_attn
            hd = get_head_dim(core, layer)
            res = h
            nt = layer.input_layernorm(h)
            q = attn.q_proj(nt).view(1, L, nq, hd).transpose(1, 2)
            k = attn.k_proj(nt).view(1, L, nkv, hd).transpose(1, 2)
            v = attn.v_proj(nt).view(1, L, nkv, hd).transpose(1, 2)
            del nt
            cos, sin = core.rotary_emb(q, seg_pos.long())
            q = q * cos[:, None] + rotate_half(q) * sin[:, None]
            k = k * cos[:, None] + rotate_half(k) * sin[:, None]
            del cos, sin
            k_pc = pc_cache.layers[ly].keys
            v_pc = pc_cache.layers[ly].values
            k_raw_cat = torch.cat([k_pc, k], dim=2)

            if ly in rset:
                arc_1h, seg_1h = chunked_fp32_softmax_archive(
                    q[0, :, -1:], k_raw_cat[0], None, P, C, hd,
                    chunk_k=ck, seg_start=base_len, seg_len=seg_active_len, w_sub=None,
                )
                head_1hop.append(arc_1h)
                seg_w_acc = seg_w_acc + seg_1h.mean(dim=0)
                layer_q.append(q[0])
                layer_k_raw.append(k_raw_cat[0])
                del seg_1h

            if ly < route_end - 1:
                k_all = repeat_kv(k_raw_cat, n_rep)
                v_all = repeat_kv(torch.cat([v_pc, v], dim=2), n_rep)
                ao_chunks = []
                for q0 in range(0, L, qc):
                    q1 = min(L, q0 + qc)
                    k1 = base_len + q1
                    qi = torch.arange(base_len + q0, base_len + q1, device=h.device)[:, None]
                    ki = torch.arange(k1, device=h.device)[None, :]
                    ao_chunks.append(F.scaled_dot_product_attention(
                        q[:, :, q0:q1], k_all[:, :, :k1], v_all[:, :, :k1],
                        attn_mask=(ki <= qi)[None, None], is_causal=False,
                    ))
                ao = torch.cat(ao_chunks, dim=2)
                del k_all, v_all, ao_chunks
                hm = res + attn.o_proj(ao.transpose(1, 2).contiguous().view(1, L, -1))
                del ao
                h = hm + layer.mlp(layer.post_attention_layernorm(hm))
                del hm
            del q, k, v, k_raw_cat

    active_idx, w_act = _select_active_2hop_indices(seg_w_acc, len(route_layers), seg_active_len)
    head_2hop = []
    for ly_i, ly in enumerate(route_layers):
        hd = get_head_dim(core, core.layers[ly])
        q_seg = layer_q[ly_i]
        k_nkv = layer_k_raw[ly_i]
        acc_2hop = torch.zeros((nq, C), device=w_act.device, dtype=torch.float32)
        for s0 in range(0, active_idx.numel(), 32):
            sub_idx = active_idx[s0 : s0 + 32]
            q_sub = q_seg[:, sub_idx, :]
            q_abs = base_len + sub_idx
            arc_2h, _ = chunked_fp32_softmax_archive(
                q_sub, k_nkv, q_abs, P, C, hd, chunk_k=ck, w_sub=w_act[s0 : s0 + 32],
            )
            acc_2hop = acc_2hop + arc_2h
        head_2hop.append(acc_2hop)

    del layer_q, layer_k_raw
    all_heads = torch.cat(head_1hop + head_2hop, dim=0)
    cp, hw, _, p_read, r_diag = router(None, all_heads)
    if return_all_heads:
        return cp.float().cpu().numpy(), hw.float().cpu().numpy(), float(p_read.item()), r_diag, all_heads
    return cp.float().cpu().numpy(), hw.float().cpu().numpy(), float(p_read.item()), r_diag
