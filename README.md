# PCCM: Prefix-Consistent Concept Memory

**English** | [中文](README_zh.md)

PCCM is an experimental architecture modification for long-context multi-turn LLMs. Without retraining frozen base weights, it adapts standard full-attention models (`Qwen2.5-3B` / `7B`) with a small set of trainable modules into a three-stage **compressed concept directory + on-demand raw readback** layout, targeting the KV-cache memory bottleneck in multi-session serving.

This repository contains the full implementation, evaluation suite, all 4,200 raw per-item predictions, and a candid technical write-up of what worked and what broke: [PCCM_TECHNICAL_REPORT.md](PCCM_TECHNICAL_REPORT.md) ([中文版](PCCM_TECHNICAL_REPORT_zh.md)).

## Motivation

Multi-turn long-context serving runs into a persistent three-way trade-off:

- **Full KV retention (Native / Quest):** Highest accuracy, but KV cache scales linearly with context length. On a single 32 GB GPU running a 7B model at 31K context, you hit OOM at 6–8 concurrent sessions.
- **Query-aware permanent eviction (e.g., SnapKV):** Nearly lossless on single-turn benchmarks where the question sits at the end of the prompt during prefill. In multi-turn sessions, however, once irrelevant KV entries are permanently dropped on Turn 1, switching topics on Turn 2 cannot recover the evicted details.
- **Recomputing compression per query:** Destroys prefix cache reuse across turns.

PCCM tests a middle ground: **keep a 4× compressed, prefix-consistent directory resident on GPU across turns, archive raw shallow features in cheap CPU RAM, and fetch only the missing raw pages back to GPU upper layers when a query needs fine-grained detail.**

```mermaid
flowchart LR
    X["Input Sequence (Prefix + Query)"] --> LOW["Lower Stage: Sliding Window\nW=1024, Sink=4 (7B: L0-4 / 3B: L0-5)"]
    LOW --> POOL["4x LearnedGroupPool"]
    LOW --> CPU["CPU Sidecar Archive\nRaw lower-layer features (64-tok pages)"]
    POOL --> MID["Middle Stage: 4x Concept Directory\n7B: L5-18 / 3B: L6-23\nPrefix-consistent KV + hierarchical router"]
    MID -- "Readback triggered" --> CPU
    CPU -- "Fetch missing delta pages (L1 Working Set)" --> TOP["Upper Stage: Decoupled Readout\n7B: L19-27 / 3B: L24-35\nL1 readback pages + 512 local tail"]
    MID -- "Chitchat skip" --> TOP
    TOP --> OUT["Generation"]
```

## Main Results

Models (`Qwen2.5-7B-Instruct` and `Qwen2.5-3B-Instruct`, BF16) were adapted on a single 32 GB cloud GPU using 400 steps of LoRA + KL distillation (~2.5M tokens) and evaluated against `Native-GPU`, `SnapKV-2560`, and `Quest-40p`. Both the wins and the failure are reported directly below.

### 1. Single-Turn Long-Context Understanding (LongBench, 14 Tasks × 30 Items = 420 Items)

Evaluated with the upstream `THUDM/LongBench` `metrics.py` scorer after deduplicating all evaluation items and source documents against training corpora and earlier development runs.

| Model / System | 14-Task Macro | Diff vs. Native | One-Sided 95% LB | Total Runtime (420 items) |
|---|---:|---:|---:|---:|
| Qwen2.5-7B Native-GPU | **53.21** | — | — | 1,519 s |
| Qwen2.5-7B SnapKV-2560 | 53.13 | -0.08 | -0.87 | 1,473 s |
| Qwen2.5-7B Quest-40p | 52.61 | -0.60 | -1.25 | 1,643 s |
| **Qwen2.5-7B PCCM** | **49.97** | **-3.24** | **-5.34** | **1,262 s** |
| Qwen2.5-3B Native-GPU | **44.19** | — | — | 1,045 s |
| Qwen2.5-3B SnapKV-2560 | 43.82 | -0.37 | -1.24 | 1,040 s |
| Qwen2.5-3B Quest-40p | 43.06 | -1.12 | -2.14 | 1,330 s |
| Qwen2.5-3B PCCM (3 seeds) | 40.01 – 41.62 | -4.18 to -2.56 | -6.44 to -4.80 | ~1,060 s |

On 7B, PCCM reads back only **20.2%** of raw tokens on average, finishes all 420 items faster than all three baselines, and slightly outperforms Native on `2wikimqa` (+3.77), `lcc` (+2.67), `triviaqa` (+0.89), and `multi_news` (+0.23). However, it drops noticeably on tasks requiring global document awareness or multi-hop synthesis (`qasper` -9.54, `hotpotqa` -9.27, `trec` -6.67, `passage_retrieval_en` -6.67), missing our near-lossless quality target by **-3.24 pts** (95% paired doc-clustered bootstrap CI `[-5.74, -0.73]`, `p = 0.0107`).

### 2. Multi-Session 31K Resident Capacity (Qwen2.5-7B, Single 32 GB GPU)

| System | Max Completed Concurrent Sessions | GPU Alloc | CPU RSS | Cold TTFT p50 | Warm TTFT p95 | Topic-Switch B / C Acc |
|---|---:|---:|---:|---:|---:|---:|
| Native-GPU | 8 *(OOM at 9)* | 28.3 GiB | 1.6 GiB | 9.23 s | 0.13 s | 100% / 100% |
| Quest-40p | 6 *(OOM at 8)* | 25.2 GiB | 1.7 GiB | 9.24 s | 0.10 s | 100% / 100% |
| SnapKV-2560 | ≥ 24 *(scan stopped at 24)* | 18.0 GiB | 1.8 GiB | 10.21 s | 0.06 s | 83.3% / 100% |
| **PCCM-L1** | **40** *(OOM serving at 48)* | 28.2 GiB | **10.6 GiB** | **2.89 s** | **0.96 s** | **96.8% / 93.5%** |

*Note: Warm rounds were executed serially across active sessions rather than via continuous batching (e.g., vLLM), so this measures resident memory capacity and topic-switch retention rather than production goodput.*

## What Actually Caused the -3.24 pt Drop?

Inspecting all 420 item-level predictions pinpointed three concrete causes (full breakdown in [PCCM_TECHNICAL_REPORT.md](PCCM_TECHNICAL_REPORT.md#5-where-did-the-324-points-go-item-level-diagnosis)):

1. **Not a gate failure:** On 7B, the skip-readback gate skipped `0/420` items—every single question ran Pass 2 readback.
2. **Single-hop routing misses under a 14%–20% page budget:** On 12K `passage_retrieval_en`, 26/30 predictions matched Native verbatim; on one of the 4 misses (reading only 14% of the prompt), PCCM literally replied *"None of the provided paragraphs match the abstract given."* Similarly, `hotpotqa` often fetched the first-hop entity while missing the second hop, and 300-shot `trec` missed the exemplar containing the exact label phrasing.
3. **Decoupled upper layers lose global context + 400-step LoRA verbosity drift:** Even on `<4K` documents (where PCCM read back 40.5% of the prompt), first-line exact match with Native was only 45.8%. On `qasper` (-9.54), PCCM outputs became **1.39× longer** than Native (e.g., writing a 25-word explanation instead of `one LSTM layer`, tanking token F1), and without any global directory in the top 9 layers it tended to guess rather than output `unanswerable`.

This points to a structural tension in retrofitting frozen full-attention models: keeping directory KV in the top layers kills much of the memory win, while stripping it blinds high-level reasoning to global context. A natural next step is moving on-demand raw readback onto **native linear/hybrid attention backbones (e.g., Gated DeltaNet)**, where $O(1)$ recurrent states maintain global context for free and readback only needs to fix exact-detail recall.

## Repository Layout

```text
.
├── README.md                       # English overview
├── README_zh.md                    # Chinese overview
├── PCCM_TECHNICAL_REPORT.md        # Full technical report (English)
├── PCCM_TECHNICAL_REPORT_zh.md     # Full technical report (Chinese)
├── pccm/                           # Core library (18 modules)
│   ├── config.py                   # Architecture-agnostic 3-stage split config
│   ├── layers.py                   # LearnedGroupPool, lower sliding window, decoupled upper & bounded RoPE
│   ├── router.py                   # Mid-layer routing scores & positive-cone monotonic gate
│   ├── selector.py                 # Hierarchical page router (hier_merge_z)
│   ├── session.py                  # Append-only L1 working set & compaction
│   ├── baselines.py                # Native-GPU, CPU-Offload, SnapKV, Quest implementations
│   ├── train.py                    # LoRA + KL distillation training loop
│   ├── eval_suite.py               # Evaluation, crash-safe resume & serving benchmarks
│   ├── score_heldout_paired.py     # Official upstream scoring & doc-clustered paired bootstrap
│   └── test_cpu.py                 # CPU & Linux supervisor unit tests
└── pccm_results/                   # Saved summaries, per-item predictions & dedup manifests
```


## Quick Start

Requires PyTorch, Transformers, PEFT, and the upstream LongBench metric packages (`rouge==1.0.1`, `fuzzywuzzy==0.18.0`, `jieba==0.42.1`).

```bash
# Run unit tests (routing, selectors, upstream metric parity, resume & locking)
CUDA_VISIBLE_DEVICES=-1 python -u pccm/test_cpu.py

# Run structural equivalence & isolation checks on a checkpoint
python -u -m pccm.eval_suite --mode gates \
  --ckpt path/to/pccm_step0400.pt \
  --lineage-manifest pccm_results/lineage/lineage_manifest_v4.json \
  --overwrite --out gates_out.json

# Re-verify paired LongBench scores from the archived predictions
python -u -m pccm.score_heldout_paired \
  --manifest pccm_results/lineage/lineage_manifest_v4.json \
  --release-manifest pccm_results/lineage/stage12_release_manifest.json \
  --longbench-dir path/to/longbench/data \
  --require-all-jsons <comma-separated 10 system summary JSONs> \
  --cand-jsonl pccm_results/runs/stage12_g1_14_primary/7b_pccm_s1.items.jsonl \
  --ref-jsonl pccm_results/runs/stage12_g1_14_primary/7b_native_gpu.items.jsonl \
  --out recheck.json
```

## Author

Ziqin Sun (孙子钦) — High school student.  
*I'm working on this in limited spare time alongside school, so there are certainly rough edges and incomplete parts—feedback, critiques, and discussions are very welcome.*  
Email: `a15863949882@163.com`
