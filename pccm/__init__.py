# -*- coding: utf-8 -*-
"""
PCCM: Prefix-Consistent Concept Memory
======================================
Three-tier hierarchical long-context memory with:
  1. Depth-decoupled 4:1 Concept Directory (`c_bank`) stored only in middle layers;
  2. Format-invariant Profile-Gated Dynamic Router (`ProfileGatedRouter`) with
     two-regime sparse+diffuse `NO_READ` gating and strict gradient isolation;
  3. Append-Only L1 Working Set (`PCCML1Session`) with fused delta-only routing,
     set-difference delta readback, and chronological-only hysteresis compaction.
"""

from .config import PCCMConfig, resolve_pccm_paths

__all__ = ["PCCMConfig", "resolve_pccm_paths"]
__version__ = "1.0.0"
