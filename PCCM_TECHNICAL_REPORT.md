# PCCM Technical Report: Retrofitting Frozen Full-Attention LLMs with a Compressed Directory and On-Demand Readback

**English** | [中文](PCCM_TECHNICAL_REPORT_zh.md)

**Author:** Ziqin Sun (孙子钦), High school student *(working on this in limited spare time; rough edges and gaps are expected—feedback welcome)*  
**Contact:** `a15863949882@163.com`  
**Date:** December 2026

---

## Summary

This note documents the design, evaluation, and failure analysis of **PCCM (Prefix-Consistent Concept Memory)**—an attempt to retrofit frozen `Qwen2.5-3B` and `Qwen2.5-7B` models with a 4× compressed concept directory and CPU-backed on-demand raw page readback, trained under a minimal budget (400 LoRA distillation steps on a single 32 GB GPU).

Upfront summary of what happened:

- **The memory and speed hypothesis held up:** At 31K context on a single 32 GB GPU, `Qwen2.5-7B` resident concurrent sessions scaled from 8 (Native-GPU) and 6 (Quest-40p) to **40** (with 10.6 GiB CPU RAM for raw page archiving and 3.2× faster cold prefill). On 420 LongBench questions, 7B PCCM read back an average of **20.2%** of raw tokens and finished faster than Native, SnapKV, and Quest.
- **Single-turn quality did not hold up:** Across 14 deduplicated LongBench tasks (30 items each, 420 total), `7B PCCM` scored **49.97** macro vs. **53.21** for `7B Native` (**-3.24 pts**, paired doc-clustered bootstrap 95% CI `[-5.74, -0.73]`, `p = 0.0107`). Meanwhile `SnapKV-2560` scored 53.13 (-0.08) and `Quest-40p` scored 52.61 (-0.60). Three `3B` seeds showed the same pattern (-2.56 to -4.18 pts).

Rather than scaling a flawed recipe to larger GPUs, I stopped here and audited all 420 item-level predictions. The error pattern turned out to be remarkably clean—and directly explains why decoupling upper layers on a frozen full-attention model hits a wall.

---

## 1. Motivation: The KV-Cache vs. Multi-Turn Prefix Trade-Off

In multi-turn long-context agent workloads, prefixes grow across turns and standard serving runs into three awkward failure modes:

- **Full KV retention (Native / Quest):** Strongest accuracy, but KV cache grows linearly with context length. At 31K context, a single 32 GB GPU runs out of VRAM after 6–8 concurrent 7B sessions.
- **Query-aware permanent eviction (e.g., SnapKV):** Nearly lossless on single-turn benchmarks where the query is visible at the end of prefill. In multi-turn sessions, evicting non-relevant KV entries on Turn 1 permanently destroys details needed if the user switches topics on Turn 2.
- **Re-encoding compression per query:** Destroys prefix cache reuse across turns, losing to standard prefix-cached models in total compute.

PCCM explores a middle path: **compute prefix compression once and reuse it identically across turns (prefix-consistent); never permanently delete raw details—archive shallow features in CPU RAM and page only the missing spans back to GPU upper layers when needed.**

---

## 2. Architecture

Without altering frozen backbone weights, PCCM splits an $L$-layer Transformer by depth into three stages (`Qwen2.5-7B`: 28 layers $\to$ `5 / 14 / 9`; `Qwen2.5-3B`: 36 layers $\to$ `6 / 18 / 12`):

### 2.1 Lower Stage: Sliding Window + CPU Archive (`L0 .. L_low-1`)
Early layers use a local sliding window ($W=1024$ plus 4 attention sinks). Lower-layer KV memory stays $O(1)$, and because each past token only attends to its preceding local window, its hidden representation is strictly invariant when new turns are appended. These shallow features are archived to CPU RAM in 64-token pages as the source for later readback.

### 2.2 Middle Stage: 4× Prefix-Consistent Concept Directory (`L_low .. L_read-1`)
Every 4 contiguous tokens from the lower stage are pooled into a single concept vector via a lightweight residual `LearnedGroupPool` (zero-initialized so step 0 equals uniform averaging) and passed through standard global attention in the middle layers.

This cuts middle-stage KV cache to $1/4$ while preserving exact prefix reuse across turns. Aggregated attention from the final 4 middle layers drives two decisions:
1. **Whether to read back:** An 8-dimensional monotonic positive-cone gate (non-negative weights to prevent length drift) that can skip Pass 2 on chitchat turns.
2. **Which pages to read back:** A hierarchical block router (`hier_merge_z`) selects relevant pages up to a dynamic budget (`2048` tokens single-turn; `1536` Turn-0 cap in multi-turn L1).

### 2.3 Upper Stage: Decoupled Readout + Append-Only L1 Working Set (`L_read .. L-1`)
This is PCCM's most aggressive design choice—and ultimately the root of its biggest quality penalty: **upper layers completely drop the middle-stage 4× concept directory KV.**

Upper layers attend only to:
- **GPU L1 Working Set** (capacity `3200` tokens): raw lower-layer pages fetched from CPU RAM, projected into the upper stage, and retained across turns so subsequent queries only transfer missing delta pages (triggering in-place compaction when full).
- **Local Tail Window:** the most recent `512` raw tokens so the active query and immediate context stay intact.

Because fetched pages come from non-contiguous positions, upper-layer RoPE uses a bounded jump cap (`gap_cap=64`) between disjoint blocks.

### 2.4 Training & Structural Invariants
Training updates only `LearnedGroupPool`, the gate, and rank-16 mid/upper LoRA adapters using KL distillation against the frozen dense teacher plus sparse retrieval and routing losses. Under a single-GPU budget, each checkpoint was trained for only **400 steps** (~2.5M tokens; ~30 min for 3B, ~50 min for 7B).

Before evaluation, automated checks confirmed key structural invariants:
- Short inputs ($\le 530$ tokens) take the exact native path (`max logit diff = 0.0`);
- Routing is strictly isolated from target answer tokens under counterfactual edits (`diff = 0.0`);
- Appending new prefixes or compacting L1 never mutates historical directory KV (`diff = 0.0`).

---

## 3. Experimental Setup

- **Backbones:** `Qwen2.5-7B-Instruct` and `Qwen2.5-3B-Instruct` (BF16).
- **Baselines:** `Native-GPU`, `SnapKV-2560` (KV budget 2560), and `Quest-40p` (page size 32, top-40 pages + 512 local window).
- **Long-Context Benchmark (LongBench):**
  - To avoid inflated numbers from accidental overlap with training corpora, code repositories, or earlier development runs, all candidate LongBench items and source documents were screened via word/character n-gram matching and exact ID exclusion.
  - After deduplication, `narrativeqa` and `qmsum` had fewer than 30 clean items remaining, so evaluation was fixed on the remaining **14 tasks × 30 items = 420 items** (a disjoint 330-item secondary split was also set aside and remains untouched).
  - All scoring uses the unmodified upstream `THUDM/LongBench` `metrics.py`, templates, and generation lengths, truncating prompts to 11.5K–12K before applying Qwen ChatML (preserving raw completion format for code/completion tasks).
  - All 10 systems ran blind and were scored together once completed, using 20,000-resample document-clustered paired bootstrap for confidence intervals.
- **Multi-Session 31K Resident Test:** On a single 32 GB cloud GPU (~32.2 GiB usable VRAM), we loaded active 31.1K-token sessions until OOM, running serial warm turns (same-topic follow-up, two topic switches `jumpB`/`jumpC`, and chitchat) on the latest 6 sessions per tier.

---

## 4. Results

### 4.1 LongBench 14-Task Summary (420 Items)

All 10 systems completed 420/420 items with zero OOMs, timeouts, or empty outputs.

| System | 14-Task Macro | Non-Dev 11-Task | Diff vs. Native | One-Sided 95% LB | Runtime (420 items) |
|---|---:|---:|---:|---:|---:|
| **7B Native-GPU** | **53.21** | **49.96** | — | — | 1,519.3 s |
| 7B SnapKV-2560 | 53.13 | 49.81 | -0.08 | -0.87 | 1,472.9 s |
| 7B Quest-40p | 52.61 | 49.13 | -0.60 | -1.25 | 1,643.3 s |
| **7B PCCM (S1)** | **49.97** | **47.02** | **-3.24** | **-5.34** | **1,261.9 s** |
| **3B Native-GPU** | **44.19** | **42.38** | — | — | 1,045.1 s |
| 3B SnapKV-2560 | 43.82 | 41.61 | -0.37 | -1.24 | 1,040.1 s |
| 3B Quest-40p | 43.06 | 41.91 | -1.12 | -2.14 | 1,330.3 s |
| 3B PCCM (S1) | 40.01 | 39.20 | -4.18 | -6.44 | 1,087.5 s |
| 3B PCCM (S2) | 40.42 | 39.76 | -3.76 | -6.11 | *(resumed)* |
| 3B PCCM (S3) | 41.62 | 41.89 | -2.56 | -4.80 | 1,045.8 s |

For `7B PCCM` vs. `7B Native`, the two-sided 95% CI is `[-5.74, -0.73]` (`p = 0.0107`). Despite finishing ~17% faster than Native, the 3.24-point quality loss is statistically real and mirrored across all three 3B seeds (mean -3.50 pts).

### 4.2 Per-Task Breakdown on Qwen2.5-7B

| Task | Native | SnapKV | Quest | PCCM | PCCM − Native | Avg. Readback / Prompt |
|---|---:|---:|---:|---:|---:|---:|
| `2wikimqa` | 44.29 | 44.29 | 41.24 | **48.07** | **+3.77** | 1,738 / 7,910 (22%) |
| `lcc` | 66.27 | 61.67 | 64.07 | **68.93** | **+2.67** | 858 / 2,585 (33%) |
| `triviaqa` | 85.43 | 85.43 | 85.40 | **86.32** | **+0.89** | 1,772 / 9,986 (18%) |
| `multi_news` | 25.38 | 25.90 | 26.17 | **25.61** | **+0.23** | 1,072 / 2,949 (36%) |
| `samsum` | 46.64 | 46.51 | 46.69 | 45.49 | -1.15 | 1,047 / 8,043 (13%) |
| `multifieldqa_en` | 42.77 | 41.89 | 44.17 | 41.17 | -1.59 | 1,815 / 7,723 (24%) |
| `passage_count` | 6.67 | 6.67 | 6.67 | 3.33 | -3.33 | 2,002 / 11,730 (17%) |
| `musique` | 30.74 | 30.79 | 26.57 | 26.31 | -4.43 | 2,016 / 11,711 (17%) |
| `repobench-p` | 62.30 | 61.97 | 61.27 | 57.43 | -4.87 | 1,649 / 7,657 (22%) |
| `multifieldqa_zh` | 54.15 | 54.20 | 54.65 | 48.70 | -5.44 | 1,166 / 3,748 (31%) |
| `trec` | 76.67 | 76.67 | 76.67 | 70.00 | -6.67 | 1,692 / 7,135 (24%) |
| `passage_retrieval_en` | 93.33 | 93.33 | 93.33 | 86.67 | -6.67 | 1,803 / 11,902 (15%) |
| `hotpotqa` | 62.30 | 66.38 | 63.03 | 53.03 | **-9.27** | 1,866 / 10,242 (18%) |
| `qasper` | 47.99 | 48.11 | 46.64 | 38.44 | **-9.54** | 1,275 / 4,570 (28%) |

All three 3B seeds show a nearly identical profile: matching or beating Native on `triviaqa` (+3.89 mean), `lcc` (+3.98), and `samsum` (+1.00), while consistently losing on `qasper` (-8.26), `trec` (-11.11), `passage_retrieval_en` (-14.44), and `musique` (-4.19). Scaling from 3B to 7B narrowed the worst single-task drop from -14.5 to -9.5 pts, with zero tasks dropping past -10 pts.

### 4.3 Multi-Session 31K Resident Capacity (7B, Single 32 GB GPU)

| System | Max Completed Sessions | GPU Alloc | CPU RSS | Cold p50 | Warm p95 | TPOT p95 | Cum. Switch B / C Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native-GPU | 8 *(OOM at 9)* | 28,310 MiB | 1,587 MiB | 9.234 s | 0.128 s | 71.54 ms | 100% / 100% |
| Quest-40p | 6 *(OOM at 8)* | 25,206 MiB | 1,685 MiB | 9.244 s | 0.102 s | 33.08 ms | 100% / 100% |
| SnapKV-2560 | ≥ 24 *(stopped at 24)* | 17,992 MiB | 1,847 MiB | 10.209 s | 0.057 s | 26.21 ms | 83.3% / 100% |
| **PCCM-L1** | **40** *(OOM serving at 48)* | 28,185 MiB | **10,586 MiB** | **2.891 s** | **0.961 s** | 32.57 ms | **96.8% / 93.5%** |

Three practical caveats belong right alongside this table:
- The saved GPU VRAM moves into **10.6 GiB of CPU RAM**, and warm turns pay routing + H2D transfer overhead (235.8 MiB cumulative H2D, 24 compactions), pushing warm TTFT p95 up to `0.961 s`.
- `SnapKV-2560` was only scanned up to 24 sessions (its true VRAM ceiling is higher), though topic-switch B accuracy had already slipped to 83.3%.
- Warm turns ran serially rather than under continuous batching (vLLM), so these numbers reflect resident memory capacity rather than live multi-client goodput.

---

## 5. Where Did the 3.24 Points Go? (Item-Level Diagnosis)

Comparing raw 7B PCCM and Native outputs across all 420 items turned out to be much more informative than guessing from aggregate scores.

### 5.1 Ruling Out False Gate Skips
My first suspicion was that the NO_READ gate mistakenly turned off readback on real LongBench queries. That was completely false: **7B PCCM skipped readback on `0/420` items** (and 3B seeds skipped only 5–10/420). Every 7B item ran Pass 2 readback; the losses came entirely from page selection and upper-layer readout.

### 5.2 Cause 1: Single-Hop Routing & 14%–20% Budget Misses
- **`passage_retrieval_en` (-6.67):** 26/30 items matched Native verbatim. All 4 misses were 12,019-token prompts reading back just 14%–16%. On item `0d31a5ea5c`, where Native and SnapKV answered `Paragraph 29`, PCCM output: *"None of the provided paragraphs match the abstract given."* The target paragraph missed the readback window, and with no directory KV left in the upper layers, the model simply reported it wasn't there.
- **`hotpotqa` (-9.27) & `musique` (-4.43):** Errors clustered on 10K–12K two-hop questions. On `fddb2049ab`, Native answered `Porsche`, while PCCM returned only the first-hop series (`Australian Supercars Championship`). A single pass of query-to-directory scoring routinely captures hop 1 while missing hop 2.
- **`trec` (-6.67):** 25/30 matched verbatim; the 5 misses were 7K–10K 300-shot prompts where fetching ~20% of the context missed the exemplar carrying the exact fine-grained label (`Distance, linear measure`), causing PCCM to invent a synonym (`Height`) that scored 0 under exact match.

### 5.3 Cause 2: Global Context Loss from Upper Decoupling + 400-Step LoRA Drift
Bucketing all 420 items by prompt length revealed a surprising result:

| Prompt Length Bucket | Items | Avg. Prompt | Avg. Readback (Share) | First-Line Exact Match vs. Native |
|---|---:|---:|---:|---:|
| **`< 4K`** | 107 | 2,282 | 925 (**40.5%**) | **45.8%** |
| `4K – 8K` | 96 | 5,917 | 1,473 (24.9%) | 49.0% |
| `8K – 12K` | 217 | 11,173 | 1,902 (17.0%) | 48.8% |

**Even on short `<4K` prompts where PCCM read back 40.5% of the document, over half of outputs diverged from Native.** Opening the largest drop—**`qasper` (-9.54, avg. length only 4,570 tokens)**—made two problems immediately visible:

1. **Verbosity inflation hurting token F1:** On `qasper`, PCCM generated an average of `11.7` tokens vs. `8.4` for Native (**1.39× longer**). On `8595332098` (3.2K prompt, 38% readback), Native answered `one LSTM layer`, whereas PCCM wrote *"The encoder uses a forward LSTM to encode the entire past context and a backward LSTM to encode the entire future..."*—factually right, severely penalized by F1.
2. **Broken global abstention & cross-file awareness:** On `710f745238`, both Native and SnapKV answered `unanswerable`; seeing only disconnected chunks without global paper context, PCCM guessed `word embeddings`. Similar cross-file symbol mismatches showed up on `repobench-p` (-4.87).

Two things compounded here: stripping 100% of the directory KV from the top 9 reasoning layers left them blind to document-wide context, and 400 steps of LoRA (~2.5M tokens) was far too short to adapt a dense pretrained model to stitched disjoint pages without drifting away from its concise instruction style.

---

## 6. Takeaways & Next Direction

Even though PCCM missed its single-turn quality target, the 4,200-item postmortem clarified a core architectural tension:

**Retrofitting a frozen full-attention model with decoupled upper layers forces a direct conflict between VRAM savings and global context.** Keep the directory in the top layers and you give back much of the multi-session capacity win; strip it out and high-level reasoning loses global coherence, abstention accuracy, and multi-hop continuity.

Looking at modern **linear and hybrid attention architectures (such as Gated DeltaNet or Mamba)**, the strengths and weaknesses are exact mirror images:
- Linear attention layers maintain a continuously updated $O(1)$ global compressed state at every layer—**global context and prefix-consistent multi-turn caching come for free**;
- Their fundamental limitation is finite state capacity: exact recall of random keys, identifiers, and dense multi-item details degrades as keys collide—which is **precisely what on-demand raw page readback is good at**.

Rather than pushing harder on retrofitting pure dense Transformers, my next step is bringing the prefix-consistent page archive and incremental L1 readback machinery from this project onto native linear/hybrid attention backbones.

---

## Appendix: Raw Data & Artifacts

All raw logs and scripts needed to inspect or re-score these numbers are included in the repository:
- All 10 systems' 420-item predictions & paired bootstrap outputs: `pccm_results/runs/stage12_g1_14_primary/` (primary comparison: `adjudication_primary_g1_14.json`)
- Multi-session 31K serving logs: `pccm_results/runs/serving_p0/serving_7b_32k_p0.json`, `serving_7b_32k_pccm_ceiling.json`
- Structural equivalence checks: `pccm_results/runs/stage11_verify/gates_7b_s1_stage11_v6.json`
- Deduplication & release manifests: `pccm_results/lineage/lineage_manifest_v4.json`, `stage12_release_manifest.json`
