# PCCM: Prefix-Consistent Concept Memory

[English](README.md) | **中文**

PCCM 是一个针对长上下文多轮对话的实验性架构改造项目：在不重训基座权重的前提下，用少量可训练参数把标准全注意力大模型（`Qwen2.5-3B` / `7B`）改造成「压缩概念目录 + 按需原文回读」的三段结构，尝试缓解多用户长上下文服务里的 KV Cache 显存瓶颈。

这个仓库公开了完整实现、评测脚本、全部 4,200 题测试原始预测，以及一份直接交代实验得失的技术报告：[PCCM_TECHNICAL_REPORT_zh.md](PCCM_TECHNICAL_REPORT_zh.md)（[English Version](PCCM_TECHNICAL_REPORT.md)）。

## 为什么要做这个

长上下文多轮服务里一直有个很别扭的三角矛盾：

- **全量保留 KV（原生模型 / Quest）**：准确率最稳，但 KV Cache 随长度线性膨胀。单张 32GB 显卡跑 7B 模型、31K 长度时，同时只能撑 6–8 个并发会话。
- **按问题永久剪枝（SnapKV 等）**：单轮问答几乎不掉分（因为问题就在输入末尾），但在多轮对话里，一旦第一轮把不相关段落的 KV 扔掉了，第二轮用户换个话题时细节就再也找不回来。
- **每轮换问就重算压缩**：直接废掉前缀缓存复用，多轮场景下总算力反而打不过普通模型。

PCCM 想试的是中间路线：**在 GPU 里常驻一份 4× 压缩的前缀一致目录，把原始浅层特征存到便宜的 CPU 内存里；每轮对话先在压缩目录上定位相关页面，再按需把缺的原文页搬回 GPU 顶层做细读。**

```mermaid
flowchart LR
    X["输入序列 (Prefix + Query)"] --> LOW["底层滑窗 (W=1024, Sink=4)\n7B: L0-4 / 3B: L0-5"]
    LOW --> POOL["4x LearnedGroupPool"]
    LOW --> CPU["CPU Sidecar\n归档底层原始特征 (64-tok 分页)"]
    POOL --> MID["中层 4x 概念目录\n7B: L5-18 / 3B: L6-23\n前缀一致 KV 复用 + 层次选页"]
    MID -- "按需触发回读" --> CPU
    CPU -- "增量搬运缺失页 (L1 Working Set)" --> TOP["顶层解耦推理\n7B: L19-27 / 3B: L24-35\n仅看 L1 回读页 + 512 局部尾窗"]
    MID -- "闲聊跳过" --> TOP
    TOP --> OUT["生成输出"]
```

## 实验结果

项目在一张 32GB 云端显卡上用 400 步 LoRA + KL 蒸馏完成适配（约 250 万 token，BF16），随后在两类测试上和原生基座、`SnapKV-2560`、`Quest-40p` 做了对比。结果有成有败，都直接摆在下面。

### 1. 长上下文单轮理解（LongBench 14 任务 × 30 题 = 420 题）

使用官方 `THUDM/LongBench` 的 `metrics.py` 评分脚本，评测题目与训练、开发阶段涉及的文档严格去重。

| 模型 / 方法 | 14 任务宏平均 | 相对原生差值 | 单侧 95% 下界 | 420 题总耗时 |
|---|---:|---:|---:|---:|
| Qwen2.5-7B Native-GPU | **53.21** | — | — | 1,519 s |
| Qwen2.5-7B SnapKV-2560 | 53.13 | -0.08 | -0.87 | 1,473 s |
| Qwen2.5-7B Quest-40p | 52.61 | -0.60 | -1.25 | 1,643 s |
| **Qwen2.5-7B PCCM** | **49.97** | **-3.24** | **-5.34** | **1,262 s** |
| Qwen2.5-3B Native-GPU | **44.19** | — | — | 1,045 s |
| Qwen2.5-3B SnapKV-2560 | 43.82 | -0.37 | -1.24 | 1,040 s |
| Qwen2.5-3B Quest-40p | 43.06 | -1.12 | -2.14 | 1,330 s |
| Qwen2.5-3B PCCM (3 个种子) | 40.01 – 41.62 | -4.18 ~ -2.56 | -6.44 ~ -4.80 | ~1,060 s |

7B PCCM 平均每题只回读 **20.2%** 的原始 token，420 题跑得比三个对照都快，在 `2wikimqa` (+3.77)、`lcc` (+2.67)、`triviaqa` (+0.89)、`multi_news` (+0.23) 上还小幅超过了原生模型；但在需要全局语境或多跳检索的任务上明显掉了分（`qasper` -9.54、`hotpotqa` -9.27、`trec` -6.67、`passage_retrieval_en` -6.67），整体比原生低了 **3.24 分**（95% 文档聚类配对 bootstrap 区间 `[-5.74, -0.73]`，`p = 0.0107`），没达到预期里“接近无损”的目标。

### 2. 31K 多会话驻留容量（Qwen2.5-7B，单卡 32GB）

| 方法 | 实测完成热轮的最高并发数 | GPU 显存 | CPU 内存 | 冷启 p50 | 热轮 p95 | 跳题 B / C 准确率 |
|---|---:|---:|---:|---:|---:|---:|
| Native-GPU | 8（第 9 路 OOM） | 28.3 GiB | 1.6 GiB | 9.23 s | 0.13 s | 100% / 100% |
| Quest-40p | 6（第 8 路 OOM） | 25.2 GiB | 1.7 GiB | 9.24 s | 0.10 s | 100% / 100% |
| SnapKV-2560 | ≥ 24（测试止于 24） | 18.0 GiB | 1.8 GiB | 10.21 s | 0.06 s | 83.3% / 100% |
| **PCCM-L1** | **40**（48 路热服务 OOM） | 28.2 GiB | **10.6 GiB** | **2.89 s** | **0.96 s** | **96.8% / 93.5%** |

*说明：该测试采用串行热轮而非 vLLM 连续批处理，用来观察驻留显存边界与切题保持，不能直接等同于线上高并发 QPS。*

## 查出来的掉分原因

拉回 420 题逐题预测做完排查后，结论挺清楚的（详见 [中文技术报告第 5 节](PCCM_TECHNICAL_REPORT_zh.md#5-324-分到底丢在哪逐题排查)）：

1. **不是门控把回读关掉了**：7B 在 420 题里跳过回读的次数是 `0/420`，每一题都执行了回读。
2. **单跳路由在多跳和 300-shot 任务上会漏页**：12K 的 `passage_retrieval_en` 里 26/30 题与原生逐字相同，漏掉目标段的那题模型直接回答“没有匹配的段落”；`hotpotqa` 经常只捞到第一跳实体而漏掉第二跳；300-shot 的 `trec` 漏掉包含精确类别名的示范后，模型自己造了近义词被判 0 分。
3. **顶层切空全局目录 + 400 步 LoRA 风格漂移**：哪怕在不到 4K、已经回读了 40.5% 原文的短文档上，与原生首行一致率也只有 45.8%。`qasper`（-9.54）上模型回答变啰嗦了 **1.39 倍**（原生答 `one LSTM layer`，PCCM 写了一大句解释导致词级 F1 吃大亏），而且顶层完全看不到全文脉络，面对 `unanswerable` 问题更容易瞎猜。

这背后其实是一个结构性矛盾：**在冻结的全注意力模型上，顶层留目录 KV 就省不下显存，切空目录 KV 就会丢全局语境。** 下一步我准备把“按需原文回读”迁到原生线性/混合注意力架构（比如 Gated DeltaNet）上去——线性状态天生以常数显存维持全局语境，按需回读只需要补它的精确细节短板，两边刚好互补。

## 目录结构

```text
.
├── README.md                       # 英文项目主页
├── README_zh.md                    # 中文项目主页
├── PCCM_TECHNICAL_REPORT.md        # 英文技术报告
├── PCCM_TECHNICAL_REPORT_zh.md     # 中文技术报告
├── pccm/                           # 核心实现（18 个模块）
│   ├── config.py                   # 三段切分配置
│   ├── layers.py                   # 4x 概念池化、滑窗底层、解耦顶层与有界 RoPE 算子
│   ├── router.py                   # 中层路由打分与正锥单调门控
│   ├── selector.py                 # 层次选页路由 (hier_merge_z)
│   ├── session.py                  # 增量 L1 工作集与整理逻辑
│   ├── baselines.py                # Native / CPU-Offload / SnapKV / Quest 对照实现
│   ├── train.py                    # LoRA + KL 蒸馏训练
│   ├── eval_suite.py               # 评测、断点续跑与多会话基准入口
│   ├── score_heldout_paired.py     # 官方指标复算与文档聚类配对 bootstrap
│   └── test_cpu.py                 # 单元测试
└── pccm_results/                   # 所有实验汇总、逐题预测日志与去重清单
```


## 快速运行

环境需要 PyTorch、Transformers、PEFT，以及官方 LongBench 评测依赖（`rouge==1.0.1`、`fuzzywuzzy==0.18.0`、`jieba==0.42.1`）。

```bash
# 运行 CPU 单元测试（路由、选页、指标、续跑逻辑）
CUDA_VISIBLE_DEVICES=-1 python -u pccm/test_cpu.py

# 运行架构一致性检查（短文无损、前缀不变性、L1 整理隔离）
python -u -m pccm.eval_suite --mode gates \
  --ckpt path/to/pccm_step0400.pt \
  --lineage-manifest pccm_results/lineage/lineage_manifest_v4.json \
  --overwrite --out gates_out.json

# 使用仓库中保存的预测文件复算 LongBench 14 任务配对分数
python -u -m pccm.score_heldout_paired \
  --manifest pccm_results/lineage/lineage_manifest_v4.json \
  --release-manifest pccm_results/lineage/stage12_release_manifest.json \
  --longbench-dir path/to/longbench/data \
  --require-all-jsons <逗号分隔的10套系统汇总JSON> \
  --cand-jsonl pccm_results/runs/stage12_g1_14_primary/7b_pccm_s1.items.jsonl \
  --ref-jsonl pccm_results/runs/stage12_g1_14_primary/7b_native_gpu.items.jsonl \
  --out recheck.json
```

## 作者

孙子钦（Ziqin Sun），高中在读。  
*平时时间不是很充足，代码和实验难免有不完善的地方，欢迎大家指出问题和交流讨论。*  
Email: `a15863949882@163.com`
