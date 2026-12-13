# -*- coding: utf-8 -*-
"""
Unified, Non-Strawman Long-Context Inference Baselines for Fair Head-to-Head Comparison:
  1. `NativeGPUPrefixSession`  : True dense GPU KV prefix-cache reuse (zero cold handicap).
  2. `NativeCPUOffloadSession` : Faithful full-layer KV offloaded to CPU pinned RAM, streamed
                                 layer-by-layer to GPU with chunked Q/K/V/MLP (`proj_chunk=2048`)
                                 + chunked SDPA (`q_chunk=256`) + delta-only CPU appends (NEVER
                                 artificially OOMs at 64K/128K and NEVER re-copies old KV to CPU!).
  3. `SnapKVSession`           : Faithful SnapKV (Li et al., NeurIPS 2024) with chunked Q/K/V/MLP
                                 + chunked unrepeated GQA observation-window softmax over full causal
                                 `[:T]` (including obs window) + matched GPU KV budget.
  4. `QuestSession`            : Faithful Quest (Tang et al., ICML 2024) with page-0 sink separation,
                                 page-aligned `local_start` (ZERO blind-spot gap!), and matched active budget.

All 4 baselines:
  - Unpack `extract_dec_layers(core)` directly (matching `decode_batch_pccm_exact` decode speed cleanly);
  - Forward the final generated token into the KV cache when `update_cache=True` even on `max_new_tokens`
    (zero multi-turn KV/RoPE desync!);
  - Use `cache.layers[0].keys.dtype` instead of hardcoded dtype.
"""
import math
import time
from typing import Dict, List, Optional, Sequence
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .layers import extract_dec_layers, get_head_dim, repeat_kv, rotate_half


def _kv_cache_mib(cache) -> float:
    tot = 0
    for ly in cache.layers:
        if ly.keys is not None:
            tot += ly.keys.numel() * ly.keys.element_size() + ly.values.numel() * ly.values.element_size()
    return round(tot / 1048576.0, 2)


def _chunked_mlp_o_proj(h_res: torch.Tensor, ao: torch.Tensor, attn_o_proj, post_ln, gate_proj, up_proj, down_proj, act_fn, proj_chunk: int = 2048) -> torch.Tensor:
    """Memory-safe chunked O-projection + SwiGLU MLP so 128K never spikes intermediate_size VRAM."""
    B, L, D = h_res.shape
    out = torch.empty_like(h_res)
    for s0 in range(0, L, proj_chunk):
        s1 = min(L, s0 + proj_chunk)
        hm = h_res[:, s0:s1] + attn_o_proj(ao[:, :, s0:s1].transpose(1, 2).contiguous().view(B, s1 - s0, D))
        mr = post_ln(hm)
        out[:, s0:s1] = hm + down_proj(act_fn(gate_proj(mr)) * up_proj(mr))
        del hm, mr
    return out


# ==================== 1. NATIVE GPU PREFIX-CACHED SESSION ====================
class NativeGPUPrefixSession:
    """True prefix-cached Native Dense GPU session (appends ONLY new delta tokens per turn)."""
    def __init__(self, base_lm, chunk: int = 1024):
        self.base_lm = base_lm
        self.core = base_lm.model
        self.dec_layers = extract_dec_layers(self.core)
        self.dev = next(self.core.parameters()).device
        self.chunk = int(chunk)
        self.cache = DynamicCache(config=self.core.config)
        self.S = 0

    @torch.inference_mode()
    def prefill_delta(self, delta_ids: Sequence[int]) -> torch.Tensor:
        ids = torch.tensor([list(delta_ids)], dtype=torch.long, device=self.dev)
        L = ids.shape[1]
        logits = None
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            for off in range(0, L, self.chunk):
                ed = min(L, off + self.chunk)
                c_pos = torch.arange(self.S + off, self.S + ed, dtype=torch.long, device=self.dev)[None]
                out = self.core(input_ids=ids[:, off:ed], position_ids=c_pos, past_key_values=self.cache, use_cache=True)
                if ed == L:
                    logits = self.base_lm.lm_head(out.last_hidden_state[:, -1:])
                del out
        self.S += L
        del ids
        return logits

    @torch.inference_mode()
    def decode(
        self, first_logits: torch.Tensor, eos_ids, max_new_tokens: int = 180,
        update_cache: bool = True, min_new_tokens: int = 0,
        forced_tokens: Optional[Sequence[int]] = None,
        deadline_perf: Optional[float] = None,
    ) -> List[int]:
        eos_set = set(int(e) for e in eos_ids)
        eos_idx_t = torch.tensor(sorted(eos_set), dtype=torch.long, device=self.dev) if (min_new_tokens > 0 and eos_set) else None
        toks: List[int] = []
        logits = first_logits
        n_steps = len(forced_tokens) if forced_tokens is not None else int(max_new_tokens)
        if n_steps <= 0:
            return []
        n_layers = len(self.core.layers)
        nq = int(self.core.config.num_attention_heads)
        nkv = int(self.core.config.num_key_value_heads)
        n_rep = nq // nkv
        hd = get_head_dim(self.core, self.core.layers[0])
        init_len = self.cache.layers[0].keys.shape[2]
        cache_dtype = self.cache.layers[0].keys.dtype

        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            k_bufs, v_bufs = [], []
            for ly in range(n_layers):
                kb = torch.empty(1, nkv, init_len + n_steps, hd, device=self.dev, dtype=cache_dtype)
                vb = torch.empty(1, nkv, init_len + n_steps, hd, device=self.dev, dtype=cache_dtype)
                kb[:, :, :init_len].copy_(self.cache.layers[ly].keys)
                vb[:, :, :init_len].copy_(self.cache.layers[ly].values)
                if update_cache:
                    self.cache.layers[ly].keys = None
                    self.cache.layers[ly].values = None
                k_bufs.append(kb)
                v_bufs.append(vb)

            pos_all = torch.arange(self.S, self.S + n_steps, dtype=torch.long, device=self.dev)[None]
            cos_all, sin_all = self.core.rotary_emb(logits.new_empty(1, nq, n_steps, hd), pos_all)
            tok_buf = torch.empty((1, 1), dtype=torch.long, device=self.dev)
            cur = init_len

            for si in range(n_steps):
                if deadline_perf is not None and time.perf_counter() > deadline_perf:
                    raise TimeoutError("Item decode wall-clock timeout exceeded")
                if forced_tokens is not None:
                    tok = int(forced_tokens[si])
                else:
                    if min_new_tokens > 0 and len(toks) < min_new_tokens and eos_idx_t is not None:
                        sl = logits[0, 0].clone()
                        sl[eos_idx_t] = -float("inf")
                        tok = int(sl.argmax(-1))
                    else:
                        tok = int(logits[0, 0].argmax(-1))
                    if tok in eos_set and len(toks) >= min_new_tokens:
                        break
                toks.append(tok)
                is_last = (len(toks) >= n_steps)
                # If not updating cache and this is the final token, skip unnecessary forward
                if is_last and (not update_cache):
                    break

                tok_buf.fill_(tok)
                dh = self.core.embed_tokens(tok_buf)
                cc, sc = cos_all[:, si : si + 1], sin_all[:, si : si + 1]
                nxt = cur + 1
                for ly in range(n_layers):
                    in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = self.dec_layers[ly]
                    res = dh
                    nt = in_ln(dh)
                    q = qp(nt).view(1, 1, nq, hd).transpose(1, 2)
                    k = kp(nt).view(1, 1, nkv, hd).transpose(1, 2)
                    v = vp(nt).view(1, 1, nkv, hd).transpose(1, 2)
                    q = q * cc[:, None] + rotate_half(q) * sc[:, None]
                    k = k * cc[:, None] + rotate_half(k) * sc[:, None]
                    k_bufs[ly][:, :, cur:nxt].copy_(k)
                    v_bufs[ly][:, :, cur:nxt].copy_(v)
                    ao = F.scaled_dot_product_attention(
                        q, repeat_kv(k_bufs[ly][:, :, :nxt], n_rep), repeat_kv(v_bufs[ly][:, :, :nxt], n_rep),
                        is_causal=False,
                    )
                    hm = res + op(ao.transpose(1, 2).contiguous().view(1, 1, -1))
                    mr = post_ln(hm)
                    dh = hm + dp(act(gp(mr)) * up_(mr))
                cur = nxt
                if is_last:
                    break
                logits = self.base_lm.lm_head(self.core.norm(dh))

            if update_cache:
                assert cur - init_len == len(toks), f"Cache desync: cur-init={cur-init_len} vs toks={len(toks)}"
                for ly in range(n_layers):
                    self.cache.layers[ly].keys = k_bufs[ly][:, :, :cur].contiguous()
                    self.cache.layers[ly].values = v_bufs[ly][:, :, :cur].contiguous()
                self.S += len(toks)
            del k_bufs, v_bufs, cos_all, sin_all
        return toks

    def memory_breakdown_mib(self) -> Dict[str, float]:
        return dict(gpu_kv_mib=_kv_cache_mib(self.cache), cpu_kv_mib=0.0)


# ==================== 2. FAIR NON-STRAWMAN NATIVE CPU KV OFFLOAD SESSION ====================
class NativeCPUOffloadSession:
    """Faithful Native Full-Attention KV Offloading to CPU pinned RAM (layer-by-layer H2D streaming).
      - Chunks Q/K/V/O projections & MLP (`proj_chunk=2048`) AND SDPA (`q_chunk=256`) so 64K/128K
        NEVER artificially OOMs on activation buffers!
      - Appends ONLY the new `L`-token delta KV on CPU (NEVER copies old `past_len` back GPU->CPU!)
        and re-pins concatenated CPU tensors for maximum PCIe bandwidth!
    """
    def __init__(self, base_lm, q_chunk: int = 256, proj_chunk: int = 2048, pin_memory: bool = True):
        self.base_lm = base_lm
        self.core = base_lm.model
        self.dec_layers = extract_dec_layers(self.core)
        self.dev = next(self.core.parameters()).device
        self.n_layers = len(self.core.layers)
        self.q_chunk = int(q_chunk)
        self.proj_chunk = int(proj_chunk)
        self.pin_memory = bool(pin_memory and self.dev.type == "cuda")
        self.cpu_k: List[Optional[torch.Tensor]] = [None] * self.n_layers
        self.cpu_v: List[Optional[torch.Tensor]] = [None] * self.n_layers
        self.S = 0

    def _pin_cpu(self, t: torch.Tensor) -> torch.Tensor:
        c = t.detach().to("cpu", non_blocking=False).contiguous()
        return c.pin_memory() if self.pin_memory else c

    @torch.inference_mode()
    def prefill_delta(self, delta_ids: Sequence[int]) -> torch.Tensor:
        nq = int(self.core.config.num_attention_heads)
        nkv = int(self.core.config.num_key_value_heads)
        n_rep = nq // nkv
        hd = get_head_dim(self.core, self.core.layers[0])
        L = len(delta_ids)
        ids = torch.tensor([list(delta_ids)], dtype=torch.long, device=self.dev)
        pos = torch.arange(self.S, self.S + L, dtype=torch.long, device=self.dev)[None]

        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            h = self.core.embed_tokens(ids)
            del ids
            for ly in range(self.n_layers):
                in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = self.dec_layers[ly]
                # Chunked Q/K/V projection (prevents 128K activation spike!)
                q = torch.empty((1, nq, L, hd), device=self.dev, dtype=h.dtype)
                k = torch.empty((1, nkv, L, hd), device=self.dev, dtype=h.dtype)
                v = torch.empty((1, nkv, L, hd), device=self.dev, dtype=h.dtype)
                for s0 in range(0, L, self.proj_chunk):
                    s1 = min(L, s0 + self.proj_chunk)
                    nt = in_ln(h[:, s0:s1])
                    qc = qp(nt).view(1, s1 - s0, nq, hd).transpose(1, 2)
                    kc = kp(nt).view(1, s1 - s0, nkv, hd).transpose(1, 2)
                    vc = vp(nt).view(1, s1 - s0, nkv, hd).transpose(1, 2)
                    cos, sin = self.core.rotary_emb(qc, pos[:, s0:s1])
                    q[:, :, s0:s1] = qc * cos[:, None] + rotate_half(qc) * sin[:, None]
                    k[:, :, s0:s1] = kc * cos[:, None] + rotate_half(kc) * sin[:, None]
                    v[:, :, s0:s1] = vc
                    del nt, qc, kc, vc, cos, sin

                # Append ONLY the L new tokens on CPU (ZERO redundant GPU->CPU copy of past_len!)
                k_new_cpu = k.detach().to("cpu", non_blocking=False)
                v_new_cpu = v.detach().to("cpu", non_blocking=False)
                if self.cpu_k[ly] is not None:
                    k_past = self.cpu_k[ly].to(self.dev, non_blocking=True)
                    v_past = self.cpu_v[ly].to(self.dev, non_blocking=True)
                    k_cat = torch.cat([k_past, k], dim=2)
                    v_cat = torch.cat([v_past, v], dim=2)
                    del k_past, v_past
                    self.cpu_k[ly] = self._pin_cpu(torch.cat([self.cpu_k[ly], k_new_cpu], dim=2))
                    self.cpu_v[ly] = self._pin_cpu(torch.cat([self.cpu_v[ly], v_new_cpu], dim=2))
                else:
                    k_cat, v_cat = k, v
                    self.cpu_k[ly] = self._pin_cpu(k_new_cpu)
                    self.cpu_v[ly] = self._pin_cpu(v_new_cpu)
                del k_new_cpu, v_new_cpu, k, v
                past_len = k_cat.shape[2] - L

                k_rep = repeat_kv(k_cat, n_rep)
                v_rep = repeat_kv(v_cat, n_rep)
                ao_chunks = []
                for q0 in range(0, L, self.q_chunk):
                    q1 = min(L, q0 + self.q_chunk)
                    k1 = past_len + q1
                    qi = torch.arange(past_len + q0, past_len + q1, device=self.dev)[:, None]
                    ki = torch.arange(k1, device=self.dev)[None, :]
                    ao_chunks.append(F.scaled_dot_product_attention(
                        q[:, :, q0:q1], k_rep[:, :, :k1], v_rep[:, :, :k1],
                        attn_mask=(ki <= qi)[None, None], is_causal=False,
                    ))
                ao = torch.cat(ao_chunks, dim=2)
                del k_cat, v_cat, k_rep, v_rep, ao_chunks, q
                h_next = _chunked_mlp_o_proj(h, ao, op, post_ln, gp, up_, dp, act, proj_chunk=self.proj_chunk)
                del ao, h
                h = h_next

            logits = self.base_lm.lm_head(self.core.norm(h[:, -1:]))
            del h
        self.S += L
        return logits

    @torch.inference_mode()
    def decode(
        self, first_logits: torch.Tensor, eos_ids, max_new_tokens: int = 64,
        update_cache: bool = True, min_new_tokens: int = 0,
    ) -> List[int]:
        nq = int(self.core.config.num_attention_heads)
        nkv = int(self.core.config.num_key_value_heads)
        n_rep = nq // nkv
        hd = get_head_dim(self.core, self.core.layers[0])
        eos_set = set(int(e) for e in eos_ids)
        eos_idx_t = torch.tensor(sorted(eos_set), dtype=torch.long, device=self.dev) if (min_new_tokens > 0 and eos_set) else None
        toks: List[int] = []
        logits = first_logits
        tok_buf = torch.empty((1, 1), dtype=torch.long, device=self.dev)
        cur_pos = self.S
        new_k_acc = [[] for _ in range(self.n_layers)]
        new_v_acc = [[] for _ in range(self.n_layers)]

        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            for _ in range(max_new_tokens):
                if min_new_tokens > 0 and len(toks) < min_new_tokens and eos_idx_t is not None:
                    sl = logits[0, 0].clone()
                    sl[eos_idx_t] = -float("inf")
                    tok = int(sl.argmax(-1))
                else:
                    tok = int(logits[0, 0].argmax(-1))
                if tok in eos_set and len(toks) >= min_new_tokens:
                    break
                toks.append(tok)
                is_last = (len(toks) >= max_new_tokens)
                if is_last and (not update_cache):
                    break

                tok_buf.fill_(tok)
                dh = self.core.embed_tokens(tok_buf)
                p_t = torch.tensor([[cur_pos]], dtype=torch.long, device=self.dev)
                for ly in range(self.n_layers):
                    in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = self.dec_layers[ly]
                    res = dh
                    nt = in_ln(dh)
                    q = qp(nt).view(1, 1, nq, hd).transpose(1, 2)
                    k = kp(nt).view(1, 1, nkv, hd).transpose(1, 2)
                    v = vp(nt).view(1, 1, nkv, hd).transpose(1, 2)
                    cos, sin = self.core.rotary_emb(q, p_t)
                    q = q * cos[:, None] + rotate_half(q) * sin[:, None]
                    k = k * cos[:, None] + rotate_half(k) * sin[:, None]
                    new_k_acc[ly].append(k)
                    new_v_acc[ly].append(v)

                    k_cpu = self.cpu_k[ly].to(self.dev, non_blocking=True)
                    v_cpu = self.cpu_v[ly].to(self.dev, non_blocking=True)
                    k_all = torch.cat([k_cpu] + new_k_acc[ly], dim=2)
                    v_all = torch.cat([v_cpu] + new_v_acc[ly], dim=2)
                    del k_cpu, v_cpu
                    ao = F.scaled_dot_product_attention(q, repeat_kv(k_all, n_rep), repeat_kv(v_all, n_rep), is_causal=False)
                    del k_all, v_all
                    hm = res + op(ao.transpose(1, 2).contiguous().view(1, 1, -1))
                    mr = post_ln(hm)
                    dh = hm + dp(act(gp(mr)) * up_(mr))
                cur_pos += 1
                if is_last:
                    break
                logits = self.base_lm.lm_head(self.core.norm(dh))

        if update_cache and toks:
            for ly in range(self.n_layers):
                assert len(new_k_acc[ly]) == len(toks)
                nk = torch.cat(new_k_acc[ly], dim=2).detach().to("cpu")
                nv = torch.cat(new_v_acc[ly], dim=2).detach().to("cpu")
                self.cpu_k[ly] = self._pin_cpu(torch.cat([self.cpu_k[ly], nk], dim=2))
                self.cpu_v[ly] = self._pin_cpu(torch.cat([self.cpu_v[ly], nv], dim=2))
            self.S += len(toks)
        return toks

    def memory_breakdown_mib(self) -> Dict[str, float]:
        tot = 0
        for ly in range(self.n_layers):
            if self.cpu_k[ly] is not None:
                tot += self.cpu_k[ly].numel() * self.cpu_k[ly].element_size()
                tot += self.cpu_v[ly].numel() * self.cpu_v[ly].element_size()
        return dict(gpu_kv_mib=0.0, cpu_kv_mib=round(tot / 1048576.0, 2))


# ==================== 3. FAITHFUL SNAPKV SESSION (LI ET AL., NEURIPS 2024) ====================
class SnapKVSession:
    """Faithful SnapKV (Li et al., NeurIPS 2024):
      - Chunked Q/K/V/MLP (`proj_chunk=2048`) + chunked unrepeated-GQA observation-window causal softmax
        over FULL `[:T]` (including observation window, matching official SnapKV!) -> zero 128K OOM!
    """
    def __init__(self, base_lm, kv_budget: int = 2560, obs_window: int = 64, kernel_size: int = 7, proj_chunk: int = 2048):
        self.base_lm = base_lm
        self.core = base_lm.model
        self.dec_layers = extract_dec_layers(self.core)
        self.dev = next(self.core.parameters()).device
        self.kv_budget = int(kv_budget)
        self.obs_window = int(obs_window)
        self.kernel_size = int(kernel_size)
        self.proj_chunk = int(proj_chunk)
        self.cache = DynamicCache(config=self.core.config)
        self.S = 0

    @torch.inference_mode()
    def _snapkv_obs_scores_chunked(self, q_obs: torch.Tensor, k_cat: torch.Tensor, hist_len: int, hd: int, chunk_k: int = 4096) -> torch.Tensor:
        """Exact FP32 causal softmax over full `[:T]` (hist + obs window) using unrepeated GQA keys `[1, nkv, T, hd]`.
        Returns mean attention over `q_obs` on `[0 .. hist_len)` pooled across GQA group: `[1, nkv, hist_len]`.
        """
        _, nq, win, _ = q_obs.shape
        _, nkv, T, _ = k_cat.shape
        n_rep = nq // nkv
        scale = 1.0 / math.sqrt(float(hd))
        q_g = (q_obs[0].float() * scale).view(nkv, n_rep * win, hd)
        q_abs = torch.arange(hist_len, T, device=self.dev)  # [win]

        with torch.autocast(self.dev.type, enabled=False):
            # Pass 1: streaming log-sum-exp over ALL causal keys [0 .. T)
            m_max = torch.full((nkv, n_rep, win), -float("inf"), device=self.dev, dtype=torch.float32)
            l_sum = torch.zeros((nkv, n_rep, win), device=self.dev, dtype=torch.float32)
            for k0 in range(0, T, chunk_k):
                k1 = min(T, k0 + chunk_k)
                kc = k_cat[0, :, k0:k1].float()
                sc = torch.matmul(q_g, kc.transpose(-2, -1)).view(nkv, n_rep, win, k1 - k0)
                mask_hi = None
                if k1 > hist_len:
                    ki = torch.arange(k0, k1, device=self.dev)[None, :]
                    m_hi = ki > q_abs[:, None]
                    if bool(m_hi.any()):
                        mask_hi = m_hi[None, None, :, :]
                        sc = sc.masked_fill(mask_hi, -float("inf"))
                c_max = sc.max(dim=-1).values
                new_max = torch.maximum(m_max, c_max)
                safe_nm = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
                prev_sc = torch.where(torch.isfinite(m_max), torch.exp(m_max - safe_nm), torch.zeros_like(m_max))
                cur_exp = torch.exp(sc - safe_nm[..., None])
                if mask_hi is not None:
                    cur_exp = cur_exp.masked_fill(mask_hi, 0.0)
                l_sum = l_sum * prev_sc + cur_exp.sum(dim=-1)
                m_max = new_max
                del kc, sc, cur_exp
            log_z = m_max + torch.log(l_sum.clamp_min(1e-30))

            # Pass 2: exact probabilities over `[0 .. hist_len)` averaged over `win` and `n_rep`
            aw_kv = torch.empty((1, nkv, hist_len), device=self.dev, dtype=torch.float32)
            for k0 in range(0, hist_len, chunk_k):
                k1 = min(hist_len, k0 + chunk_k)
                kc = k_cat[0, :, k0:k1].float()
                sc = torch.matmul(q_g, kc.transpose(-2, -1)).view(nkv, n_rep, win, k1 - k0)
                pr = torch.exp(sc - log_z[..., None])
                aw_kv[0, :, k0:k1] = pr.mean(dim=(1, 2))
                del kc, sc, pr
        return aw_kv

    @torch.inference_mode()
    def prefill_delta(self, delta_ids: Sequence[int]) -> torch.Tensor:
        n_layers = len(self.core.layers)
        nq = int(self.core.config.num_attention_heads)
        nkv = int(self.core.config.num_key_value_heads)
        n_rep = nq // nkv
        hd = get_head_dim(self.core, self.core.layers[0])
        L = len(delta_ids)
        ids = torch.tensor([list(delta_ids)], dtype=torch.long, device=self.dev)
        pos = torch.arange(self.S, self.S + L, dtype=torch.long, device=self.dev)[None]

        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            h = self.core.embed_tokens(ids)
            del ids
            for ly in range(n_layers):
                in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = self.dec_layers[ly]
                q = torch.empty((1, nq, L, hd), device=self.dev, dtype=h.dtype)
                k = torch.empty((1, nkv, L, hd), device=self.dev, dtype=h.dtype)
                v = torch.empty((1, nkv, L, hd), device=self.dev, dtype=h.dtype)
                for s0 in range(0, L, self.proj_chunk):
                    s1 = min(L, s0 + self.proj_chunk)
                    nt = in_ln(h[:, s0:s1])
                    qc = qp(nt).view(1, s1 - s0, nq, hd).transpose(1, 2)
                    kc = kp(nt).view(1, s1 - s0, nkv, hd).transpose(1, 2)
                    vc = vp(nt).view(1, s1 - s0, nkv, hd).transpose(1, 2)
                    cos, sin = self.core.rotary_emb(qc, pos[:, s0:s1])
                    q[:, :, s0:s1] = qc * cos[:, None] + rotate_half(qc) * sin[:, None]
                    k[:, :, s0:s1] = kc * cos[:, None] + rotate_half(kc) * sin[:, None]
                    v[:, :, s0:s1] = vc
                    del nt, qc, kc, vc, cos, sin

                k_cat, v_cat = self.cache.update(k, v, ly)
                del k, v
                T = k_cat.shape[2]
                past_len = T - L
                k_rep = repeat_kv(k_cat, n_rep)
                v_rep = repeat_kv(v_cat, n_rep)

                ao_chunks = []
                for q0 in range(0, L, 256):
                    q1 = min(L, q0 + 256)
                    k1 = past_len + q1
                    qi = torch.arange(past_len + q0, past_len + q1, device=self.dev)[:, None]
                    ki = torch.arange(k1, device=self.dev)[None, :]
                    ao_chunks.append(F.scaled_dot_product_attention(
                        q[:, :, q0:q1], k_rep[:, :, :k1], v_rep[:, :, :k1],
                        attn_mask=(ki <= qi)[None, None], is_causal=False,
                    ))
                ao = torch.cat(ao_chunks, dim=2)
                del ao_chunks, k_rep, v_rep

                if T > self.kv_budget:
                    win = min(self.obs_window, L, self.kv_budget // 4)
                    hist_len = T - win
                    keep_hist = self.kv_budget - win
                    aw_kv = self._snapkv_obs_scores_chunked(q[:, :, -win:], k_cat, hist_len, hd)
                    if self.kernel_size > 1 and hist_len >= self.kernel_size:
                        pad = self.kernel_size // 2
                        aw_kv = F.max_pool1d(aw_kv, kernel_size=self.kernel_size, stride=1, padding=pad)[:, :, :hist_len]
                    top_idx = torch.topk(aw_kv, keep_hist, dim=-1).indices
                    top_idx, _ = torch.sort(top_idx, dim=-1)
                    g_idx = top_idx.unsqueeze(-1).expand(1, nkv, keep_hist, hd)
                    k_keep = torch.cat([torch.gather(k_cat[:, :, :hist_len], 2, g_idx), k_cat[:, :, hist_len:]], dim=2).contiguous()
                    v_keep = torch.cat([torch.gather(v_cat[:, :, :hist_len], 2, g_idx), v_cat[:, :, hist_len:]], dim=2).contiguous()
                    self.cache.layers[ly].keys = k_keep
                    self.cache.layers[ly].values = v_keep
                    del aw_kv, top_idx, g_idx, k_keep, v_keep

                del q
                h_next = _chunked_mlp_o_proj(h, ao, op, post_ln, gp, up_, dp, act, proj_chunk=self.proj_chunk)
                del ao, h
                h = h_next

            logits = self.base_lm.lm_head(self.core.norm(h[:, -1:]))
            del h
        self.S += L
        return logits

    @torch.inference_mode()
    def decode(
        self, first_logits: torch.Tensor, eos_ids, max_new_tokens: int = 180,
        update_cache: bool = True, min_new_tokens: int = 0,
        forced_tokens: Optional[Sequence[int]] = None,
        deadline_perf: Optional[float] = None,
    ) -> List[int]:
        helper = NativeGPUPrefixSession(self.base_lm)
        helper.cache = self.cache
        helper.S = self.S
        toks = helper.decode(
            first_logits, eos_ids, max_new_tokens=max_new_tokens,
            update_cache=update_cache, min_new_tokens=min_new_tokens,
            forced_tokens=forced_tokens, deadline_perf=deadline_perf,
        )
        if update_cache:
            self.S = helper.S
        return toks

    def memory_breakdown_mib(self) -> Dict[str, float]:
        return dict(gpu_kv_mib=_kv_cache_mib(self.cache), cpu_kv_mib=0.0)


# ==================== 4. FAITHFUL QUEST SESSION (TANG ET AL., ICML 2024) ====================
class QuestSession:
    """Faithful Quest (Tang et al., ICML 2024): full KV + per-page `(k_min, k_max)` bounding boxes.
      - Page 0 `[0..page_size)` strictly preserved as sink page (zero sink/page-0 overlap!).
      - Page-aligned `local_start` eliminates the 0..31-token blind-spot gap!
      - Updates cache cleanly on `max_new_tokens` (zero multi-turn RoPE/KV desync!).
    """
    def __init__(self, base_lm, page_size: int = 32, topk_pages: int = 40, local_win: int = 512):
        self.base_lm = base_lm
        self.core = base_lm.model
        self.dec_layers = extract_dec_layers(self.core)
        self.dev = next(self.core.parameters()).device
        self.n_layers = len(self.core.layers)
        self.page_size = int(page_size)
        self.topk_pages = int(topk_pages)
        self.local_win = int(local_win)
        self.native = NativeGPUPrefixSession(base_lm, chunk=1024)
        self.k_min: List[Optional[torch.Tensor]] = [None] * self.n_layers
        self.k_max: List[Optional[torch.Tensor]] = [None] * self.n_layers

    def rebuild_pages(self):
        for ly in range(self.n_layers):
            kk = self.native.cache.layers[ly].keys
            if kk is None:
                continue
            T = kk.shape[2]
            n_pg = T // self.page_size
            if n_pg > 0:
                blk = kk[:, :, : n_pg * self.page_size].view(1, kk.shape[1], n_pg, self.page_size, kk.shape[3])
                self.k_min[ly] = blk.min(dim=3).values.contiguous()
                self.k_max[ly] = blk.max(dim=3).values.contiguous()
            else:
                self.k_min[ly] = None
                self.k_max[ly] = None

    @torch.inference_mode()
    def prefill_delta(self, delta_ids: Sequence[int]) -> torch.Tensor:
        logits = self.native.prefill_delta(delta_ids)
        self.rebuild_pages()
        return logits

    @torch.inference_mode()
    def decode(
        self, first_logits: torch.Tensor, eos_ids, max_new_tokens: int = 180,
        update_cache: bool = True, min_new_tokens: int = 0,
        forced_tokens: Optional[Sequence[int]] = None,
        deadline_perf: Optional[float] = None,
    ) -> List[int]:
        n_steps = len(forced_tokens) if forced_tokens is not None else int(max_new_tokens)
        if n_steps <= 0:
            return []
        nq = int(self.core.config.num_attention_heads)
        nkv = int(self.core.config.num_key_value_heads)
        n_rep = nq // nkv
        hd = get_head_dim(self.core, self.core.layers[0])
        ps = self.page_size
        active_dense_thresh = ps + self.local_win + self.topk_pages * ps
        init_len = self.native.cache.layers[0].keys.shape[2]
        cache_dtype = self.native.cache.layers[0].keys.dtype
        eos_set = set(int(e) for e in eos_ids)
        eos_idx_t = torch.tensor(sorted(eos_set), dtype=torch.long, device=self.dev) if (min_new_tokens > 0 and eos_set) else None
        logits = first_logits

        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
            k_bufs, v_bufs = [], []
            for ly in range(self.n_layers):
                kb = torch.empty(1, nkv, init_len + n_steps, hd, device=self.dev, dtype=cache_dtype)
                vb = torch.empty(1, nkv, init_len + n_steps, hd, device=self.dev, dtype=cache_dtype)
                kb[:, :, :init_len].copy_(self.native.cache.layers[ly].keys)
                vb[:, :, :init_len].copy_(self.native.cache.layers[ly].values)
                if update_cache:
                    self.native.cache.layers[ly].keys = None
                    self.native.cache.layers[ly].values = None
                k_bufs.append(kb)
                v_bufs.append(vb)

            pos_all = torch.arange(self.native.S, self.native.S + n_steps, dtype=torch.long, device=self.dev)[None]
            cos_all, sin_all = self.core.rotary_emb(logits.new_empty(1, nq, n_steps, hd), pos_all)
            tok_buf = torch.empty((1, 1), dtype=torch.long, device=self.dev)
            offs = torch.arange(ps, device=self.dev)[None, None, None, :]
            sink_pg_idx = torch.arange(ps, device=self.dev)[None, None, :].expand(1, nkv, -1)
            toks: List[int] = []
            cur = init_len

            for si in range(n_steps):
                if deadline_perf is not None and time.perf_counter() > deadline_perf:
                    raise TimeoutError("Item decode wall-clock timeout exceeded")
                if forced_tokens is not None:
                    tok = int(forced_tokens[si])
                else:
                    if min_new_tokens > 0 and len(toks) < min_new_tokens and eos_idx_t is not None:
                        sl = logits[0, 0].clone()
                        sl[eos_idx_t] = -float("inf")
                        tok = int(sl.argmax(-1))
                    else:
                        tok = int(logits[0, 0].argmax(-1))
                    if tok in eos_set and len(toks) >= min_new_tokens:
                        break
                toks.append(tok)
                is_last = (len(toks) >= n_steps)
                if is_last and (not update_cache):
                    break

                tok_buf.fill_(tok)
                dh = self.core.embed_tokens(tok_buf)
                cc, sc = cos_all[:, si : si + 1], sin_all[:, si : si + 1]
                nxt = cur + 1
                # Page-aligned local_start -> ZERO blind-spot gap between candidate pages and local window!
                local_start = (max(ps, nxt - self.local_win) // ps) * ps
                n_hist_pgs = local_start // ps
                loc_idx = torch.arange(local_start, nxt, device=self.dev)[None, None, :].expand(1, nkv, -1) if nxt > active_dense_thresh else None

                for ly in range(self.n_layers):
                    in_ln, post_ln, qp, kp, vp, op, gp, up_, dp, act = self.dec_layers[ly]
                    res = dh
                    nt = in_ln(dh)
                    q = qp(nt).view(1, 1, nq, hd).transpose(1, 2)
                    k = kp(nt).view(1, 1, nkv, hd).transpose(1, 2)
                    v = vp(nt).view(1, 1, nkv, hd).transpose(1, 2)
                    q = q * cc[:, None] + rotate_half(q) * sc[:, None]
                    k = k * cc[:, None] + rotate_half(k) * sc[:, None]
                    k_bufs[ly][:, :, cur:nxt].copy_(k)
                    v_bufs[ly][:, :, cur:nxt].copy_(v)

                    n_av = 0 if self.k_min[ly] is None else min(n_hist_pgs, self.k_min[ly].shape[2])
                    if nxt <= active_dense_thresh or n_av <= 1 + self.topk_pages:
                        ao = F.scaled_dot_product_attention(
                            q, repeat_kv(k_bufs[ly][:, :, :nxt], n_rep), repeat_kv(v_bufs[ly][:, :, :nxt], n_rep),
                            is_causal=False,
                        )
                    else:
                        q_grp = q.view(1, nkv, n_rep, hd).float()
                        q_pos = q_grp.clamp_min(0.0)
                        q_neg = q_grp.clamp_max(0.0)
                        kmn = self.k_min[ly][:, :, 1:n_av, :].float()
                        kmx = self.k_max[ly][:, :, 1:n_av, :].float()
                        sc_p = (torch.einsum("bhrd,bhpd->bhrp", q_pos, kmx) + torch.einsum("bhrd,bhpd->bhrp", q_neg, kmn)).max(dim=2).values
                        top_p = torch.topk(sc_p, self.topk_pages, dim=-1).indices + 1
                        top_p, _ = torch.sort(top_p, dim=-1)
                        pg_idx = (top_p.unsqueeze(-1) * ps + offs).view(1, nkv, -1)
                        keep_idx = torch.cat([sink_pg_idx, pg_idx, loc_idx], dim=-1)
                        g_idx = keep_idx.unsqueeze(-1).expand(1, nkv, -1, hd)
                        k_sel = torch.gather(k_bufs[ly][:, :, :nxt], 2, g_idx)
                        v_sel = torch.gather(v_bufs[ly][:, :, :nxt], 2, g_idx)
                        ao = F.scaled_dot_product_attention(q, repeat_kv(k_sel, n_rep), repeat_kv(v_sel, n_rep), is_causal=False)
                    hm = res + op(ao.transpose(1, 2).contiguous().view(1, 1, -1))
                    mr = post_ln(hm)
                    dh = hm + dp(act(gp(mr)) * up_(mr))
                cur = nxt
                if is_last:
                    break
                logits = self.base_lm.lm_head(self.core.norm(dh))

            if update_cache:
                assert cur - init_len == len(toks), f"Quest cache desync: {cur-init_len} vs {len(toks)}"
                for ly in range(self.n_layers):
                    self.native.cache.layers[ly].keys = k_bufs[ly][:, :, :cur].contiguous()
                    self.native.cache.layers[ly].values = v_bufs[ly][:, :, :cur].contiguous()
                self.native.S += len(toks)
                self.rebuild_pages()
            del k_bufs, v_bufs, cos_all, sin_all
        return toks

    def memory_breakdown_mib(self) -> Dict[str, float]:
        kv_m = _kv_cache_mib(self.native.cache)
        idx_b = sum(
            self.k_min[ly].numel() * self.k_min[ly].element_size() * 2
            for ly in range(self.n_layers) if self.k_min[ly] is not None
        )
        return dict(gpu_kv_mib=kv_m, gpu_idx_mib=round(idx_b / 1048576.0, 2), cpu_kv_mib=0.0)
