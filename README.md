# T-CARE: Temporal Chain-Aware Routing and Expansion

面向医疗问诊大模型的**时间链感知证据路由与扩展（Temporal Chain-Aware Routing and Expansion, T-CARE）**代码仓库与完整实验复现包。

T-CARE 针对外部医疗文档持续演进与多跳别名关联场景下的**候选证据缺失**与**证据组织失配**两大难题，在基础图检索（HippoRAG 2）之上引入两个轻量化检索后处理模块：
- **时序证据扩展（Temporal Entity-Anchored Expansion, TEA）**：基于已召回桥接记录反解目标实体，在生效日期与事件作用域双重约束下定向补入缺失的目标版本文档。
- **时间链证据路由（Temporal Chain-aware Evidence Routing, TCER）**：结合问句的现行查询、历史回溯、版本差异对比与冲突识别意图，在固定上下文预算（默认 Top-5）内优先保齐桥接线索与目标版本，抑制同事件过时文档干扰。

T-CARE 无需额外微调、无需追加在线大模型调用，检索后处理仅需约 **4.62 ms/题**，额外显存增量为 **0 MB**，并在 **TMM** 与 **TMR** 两套时序医学问答基准上显著领先 9 种 CCF-A 顶会对比方法。

---

## 目录

- [1. 项目目录结构](#1-项目目录结构)
- [2. 数据集简介与目录](#2-数据集简介与目录)
- [3. 骨干网络与模型下载指南](#3-骨干网络与模型下载指南)
- [4. 环境安装](#4-环境安装)
- [5. T-CARE 实验复现（主实验 / 消融 / 效率）](#5-t-care-实验复现主实验--消融--效率)
- [6. 9 种对比方法串行运行指南](#6-9-种对比方法串行运行指南)
- [7. 已有实验结果目录与核心指标汇总](#7-已有实验结果目录与核心指标汇总)
- [8. 上传 GitHub 指引](#8-上传-github-指引)

---

## 1. 项目目录结构

```text
T-CARE/
├── README.md                                  # 项目完整说明与复现文档
├── LICENSE                                    # 开源协议
├── .gitignore                                 # Git 忽略规则（忽略缓存/日志/锁文件/权重）
├── pyproject.toml / setup.py                  # Python 包配置
├── requirements.txt                           # 完整 Python 依赖清单（T-CARE + 全部9个对比方法）
├── bootstrap_env.sh                           # 一键环境安装 + 骨干模型下载脚本
├── main.py                                    # HippoRAG 2 / StandardRAG 基础索引与检索入口
├── src/
│   └── hipporag/                              # 基础图检索与向量索引引擎
├── reproduce/
│   ├── dataset/                               # 【数据集目录】冻结版 TMM 与 TMR 评测集
│   ├── tcer2/                                 # T-CARE 核心模块：TEA (anchored_expansion.py) 与统一评测脚本
│   ├── realtime/                              # TMR 双意图评测脚本 (run_rmt_generic.py)
│   ├── run_tcer_v5_full.py                    # T-CARE 核心模块：TCER 路由实现与 TMM 评测
│   ├── run_ch4_tmm_fresh_baselines.py         # TMM 统一生成基线运行脚本
│   ├── run_ch4_rmt_all_types.py               # TMR 全四类时序题型评测脚本
│   ├── benchmark_ch4_efficiency.py            # 检索后处理耗时扩展性与显存零增量评测（K=50/100/200）
│   ├── run_ch4_sec435_supplement.py           # 上下文预算敏感性（B=3/5/8）与端到端时延分解评测
│   ├── prepare_ch4_thesis_results.py          # T-CARE 主实验与消融 CSV/JSON 汇总脚本
│   └── summarize_ch4_missing.py               # 紧凑结果汇总脚本
├── baselines/
│   ├── common/
│   │   ├── local_openai_server.py             # 单卡离线 OpenAI 兼容服务端（Qwen2.5-14B + BGE-M3 动态微批）
│   │   ├── ch4_eval_harness.py                # 9 种对比方法统一数据加载、提示词、指标评估与断点续跑框架
│   │   ├── rescore_tmr_truncated.py           # TMR 结果辅助评分脚本
│   │   └── summarize_all9.py                  # 9 种对比方法汇总表生成脚本（Markdown + CSV）
│   ├── adapters/                              # 9 种 CCF-A 对比方法统一适配脚本
│   │   ├── run_ch4_dynamic_rag.py             # Dynamic-RAG (AAAI 2025)
│   │   ├── run_ch4_memorag.py                 # MemoRAG (WWW 2025)
│   │   ├── run_ch4_kirag.py                   # KiRAG (ACL 2025)
│   │   ├── run_ch4_t2rag.py                   # T2RAG (ACL 2026 Findings)
│   │   ├── run_ch4_remindrag.py               # ReMindRAG (NeurIPS 2025)
│   │   ├── run_ch4_hoprag.py                  # HopRAG (ACL 2025 Findings)
│   │   ├── run_ch4_medgraphrag.py             # MedGraphRAG (ACL 2025)
│   │   ├── run_ch4_hypergraphrag.py           # HyperGraphRAG (NeurIPS 2025)
│   │   └── run_ch4_memgraphrag.py             # MemGraphRAG (KDD 2026)
│   ├── third_party/                           # 仅保留运行时直接导入的 2 个上游精简源码包
│   │   ├── HyperGraphRAG-main/hypergraphrag/
│   │   └── MemGraphRAG-main/code/src/
│   └── results_full/                          # 【已有对比实验结果目录】9×2=18 份完整 JSON + 汇总表
├── outputs/                                   # 【已有 T-CARE 实验结果与预构建索引目录】
│   ├── qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final/  # 预构建 TMM 图索引
│   ├── rmt_v1_hipporag_rmt_v1/                # 预构建 TMR 图索引
│   ├── ch4_tmm_*.json                         # TMM 主实验（M1 / +TCER / +TEA / T-CARE）
│   ├── ch4_ab_*.json                          # TMM 9 组内部子组件消融结果
│   ├── ch4_rmt_v11_alltypes_*.json            # TMR 4 类题型全量结果
│   ├── ch4_efficiency_selection.json          # 检索后处理耗时与显存评测结果
│   ├── ch4_sec435_budget_latency.json         # 上下文预算 B={3,5,8} 与端到端时延分解结果
│   └── ch4_thesis_tables/                     # 汇总 CSV 与统计 JSON
└── scripts/                                   # 全部采用相对路径的一键可移植运行脚本
    ├── download_models.sh                     # 骨干模型下载与完整性校验
    ├── build_indexes.sh                       # （可选）从零重建 TMM/TMR 基础图索引
    ├── run_tcare_all.sh                       # 一键串行运行 T-CARE 全部实验
    ├── run_baselines_serial.sh                # 一键串行运行全部 9 种对比方法
    └── run_single_baseline.sh                 # 单独运行任意 1 种对比方法
```

---

## 2. 数据集简介与目录

本项目在两套冻结的时序医学问答基准上开展统一评估，所有文件均位于 **`reproduce/dataset/`** 目录下，开箱即用：

| 基准简称 | 全称 | 问答数 | 文档数 | 核心评测维度 | 覆盖题型 / 推理链 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **TMM** | TempoMed-Mechanism | 1,000 | 2,200 | 词元级 `F1`、关键槽位准确率 `SlotAcc`、现行标签召回率 `LabelRecall`、完整证据覆盖率 `GoldCov` | 5 类多跳时序推理链（人群链、别名链、相互作用链、实验室链、项目路径链，各 200 题） |
| **TMR** | TempoMed-Revision | 321 | 461 | 总体与分题型 `F1`、完整证据覆盖率 `GoldCov` | 4 类真实说明书时序题型（当前状态 165、历史回溯 85、版本差异对比 66、冲突识别 5） |

### 数据集文件清单（`reproduce/dataset/`）

```text
reproduce/dataset/
├── synthetic_chain_temporal_v5_200_final.json              # TMM 1,000 条评测问答
├── synthetic_chain_temporal_v5_200_final_corpus.json       # TMM 2,200 篇文档语料
├── synthetic_chain_temporal_v5_200_final/
│   └── synthetic_chain_temporal_v5_manifest.json           # TMM 槽位评测清单与实体词表
├── rmt_v1_1.json                                           # TMR 321 条评测问答（T-CARE 脚本读取）
├── rmt_v1_1_final.json                                     # TMR 321 条评测问答（对比方法统一评测框架读取）
└── rmt_v1_1_corpus.json                                    # TMR 461 篇真实药品说明书章节语料
```

> 配套锚点索引文件位于 `outputs/rmt_v1_1_anchors.json`（TMR 药品实体锚点缓存，随仓库一并提供）。

---

## 3. 骨干网络与模型下载指南

所有方法（T-CARE、HippoRAG 2 基线及全部 9 种对比方法）均在**完全一致的离线本地骨干模型**下运行，保证评测绝对公平：

| 角色 | 模型名称（HuggingFace Repo ID） | 推理精度 | 磁盘占用 | 用途 |
| :--- | :--- | :---: | :---: | :--- |
| **骨干生成大模型（LLM）** | `Qwen/Qwen2.5-14B-Instruct` | `bfloat16` | ~28 GB（8 个 safetensors 分片） | OpenIE 信息抽取、基线图/记忆构建、最终问答生成 |
| **骨干向量编码器（Embedding）** | `BAAI/bge-m3` | `float16` | ~2.3 GB | 文档/实体/事实 1024 维 L2 归一化稠密向量编码 |

- **硬件要求**：建议使用单卡 **48 GB 显存 GPU**（实测环境：NVIDIA RTX 4090 48 GB，CUDA 12.x），可同时驻留 `Qwen2.5-14B-Instruct` + `BAAI/bge-m3` 进行离线推理与动态微批服务。

### 3.1 模型保存路径规范

本项目所有脚本均通过环境变量 **`HF_HOME`** 定位本地 HuggingFace 缓存目录（默认值为 `/hy-tmp/huggingface_cache`，可自由替换为任意路径）：

```text
$HF_HOME/
└── hub/
    ├── models--Qwen--Qwen2.5-14B-Instruct/
    │   └── snapshots/<commit_hash>/
    │       ├── config.json
    │       ├── tokenizer.json
    │       └── model-00001-of-00008.safetensors ... model-00008-of-00008.safetensors
    └── models--BAAI--bge-m3/
        └── snapshots/<commit_hash>/
            ├── config.json
            ├── tokenizer.json
            └── pytorch_model.bin (或 model.safetensors)
```

### 3.2 模型下载方式与命令

#### 方式一：一键脚本下载（推荐，自动校验完整性）

```bash
# 国内服务器推荐使用 HF 镜像（默认）
export HF_HOME=/hy-tmp/huggingface_cache
export HF_ENDPOINT=https://hf-mirror.com
bash scripts/download_models.sh

# 如可直连 HuggingFace 官方源：
export HF_ENDPOINT=https://huggingface.co
bash scripts/download_models.sh
```

#### 方式二：Python `huggingface_hub` 直接下载

```bash
export HF_HOME=/hy-tmp/huggingface_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-14B-Instruct")
snapshot_download("BAAI/bge-m3", ignore_patterns=["imgs/*", "**/.DS_Store", ".DS_Store"])
print("ALL MODELS DOWNLOADED")
PY
```

#### 方式三：`huggingface-cli` 命令行下载

```bash
export HF_HOME=/hy-tmp/huggingface_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

huggingface-cli download Qwen/Qwen2.5-14B-Instruct
huggingface-cli download BAAI/bge-m3 --exclude "imgs/*" "*.DS_Store"
```

#### 方式四：离线运行环境变量配置（下载完成后强烈建议写入 `~/.bashrc`）

```bash
export HF_HOME=/hy-tmp/huggingface_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
```

#### 本地模型完整性校验命令

```bash
python3 - <<'PY'
import glob, os
hf = os.environ.get("HF_HOME", "/hy-tmp/huggingface_cache")
qwen = glob.glob(f"{hf}/hub/models--Qwen--Qwen2.5-14B-Instruct/snapshots/*/model-*.safetensors")
bge = glob.glob(f"{hf}/hub/models--BAAI--bge-m3/snapshots/*/config.json")
print(f"HF_HOME={hf}")
print(f"Qwen2.5-14B-Instruct safetensors shards: {len(qwen)} (expect >= 8)")
print(f"BAAI/bge-m3 config found: {bool(bge)}")
assert len(qwen) >= 8 and bge, "Model cache incomplete!"
print("CHECK PASSED!")
PY
```

---

## 4. 环境安装

建议在 Linux + Python 3.10+ + PyTorch 2.5.1（CUDA 12.1/12.4）环境中运行：

```bash
# 方式 A：手动安装依赖（模型已下载时推荐）
pip install -r requirements.txt
pip install --no-deps -e .

# 方式 B：一键安装依赖并自动下载校验两个骨干模型
HF_HOME=/hy-tmp/huggingface_cache bash bootstrap_env.sh
```

---

## 5. T-CARE 实验复现（主实验 / 消融 / 效率）

仓库 `outputs/` 中已附带 **TMM** 与 **TMR** 的预构建 HippoRAG 2 图索引，无需耗时数小时重新提取 OpenIE 即可直接运行 T-CARE 全部实验。

### 5.1 一键串行复现全部 T-CARE 实验

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/hy-tmp/huggingface_cache

# 1）检查/续跑模式（跳过 outputs/ 中已存在的冻结 JSON 结果）
bash scripts/run_tcare_all.sh

# 2）全新重跑模式（输出至独立目录 outputs_rerun/，不覆盖冻结结果）
OUT_DIR=outputs_rerun bash scripts/run_tcare_all.sh
```

### 5.2 分步单独运行命令

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/hy-tmp/huggingface_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# (1) TMM 完整 T-CARE 主实验（1,000 QA）
python3 -u reproduce/tcer2/run_ch4_tmm_unified.py   --arm 'TCER+TEA'   --dataset synthetic_chain_temporal_v5_200_final   --index-dir outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final   --baseline-results outputs/qwen14b_hipporag_v5_temporal_prompt_detailed.json   --tcer-results outputs/tcer_v5_full.json   --batch-size 5   --output outputs_rerun/ch4_tmm_TCER_TEA.json

# (2) TMM 单项消融示例（关闭作用域约束 B2_no_scope）
python3 -u reproduce/tcer2/run_anchored_expansion.py   --dataset synthetic_chain_temporal_v5_200_final   --index-dir outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final   --baseline-results outputs/qwen14b_hipporag_v5_temporal_prompt_detailed.json   --tcer-results outputs/tcer_v5_full.json   --all --batch-size 5 --scope off   --output outputs_rerun/ch4_ab_B2_no_scope.json

# (3) TMR 全四类时序题型评测（M1 / A=+TCER / B=+TEA / A+B=T-CARE）
python3 -u reproduce/run_ch4_rmt_all_types.py   --arm A+B   --dataset rmt_v1_1   --index-dir outputs/rmt_v1_hipporag_rmt_v1   --anchors outputs/rmt_v1_1_anchors.json   --batch-size 5   --output outputs_rerun/ch4_rmt_v11_alltypes_ApB.json

# (4) 检索后处理耗时与显存零增量评测（K=50/100/200）
python3 -u reproduce/benchmark_ch4_efficiency.py   --dataset synthetic_chain_temporal_v5_200_final   --index-dir outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final   --limit 100 --candidate-budgets 50,100,200   --output outputs_rerun/ch4_efficiency_selection.json

# (5) 上下文预算敏感性（B=3/5/8）与端到端时延分解
python3 -u reproduce/run_ch4_sec435_supplement.py   --budgets 3,5,8 --arms M1,TCER+TEA --limit 200   --output outputs_rerun/ch4_sec435_budget_latency.json

# (6) （可选）若需从零重建 TMM/TMR 基础 HippoRAG 2 索引：
bash scripts/build_indexes.sh
```

---

## 6. 9 种对比方法串行运行指南

全部 9 种顶会对比方法统一接入 `baselines/common/local_openai_server.py`（单卡离线同时托管 `Qwen2.5-14B-Instruct` 与 `BAAI/bge-m3`，支持动态微批解码）及 `baselines/common/ch4_eval_harness.py`（统一数据集、统一 Top-5 预算、统一 Prompt、统一官方指标与 `--resume` 断点续跑）。

### 6.1 9 种对比方法清单与串行顺序（按由快到慢排列）

| 串行顺序 | 方法标识（`slug`） | 方法名与来源 | 适配脚本 |
| :---: | :--- | :--- | :--- |
| 1 | `dynamic_rag` | Dynamic-RAG (AAAI 2025) | `baselines/adapters/run_ch4_dynamic_rag.py` |
| 2 | `memorag` | MemoRAG (WWW 2025) | `baselines/adapters/run_ch4_memorag.py` |
| 3 | `kirag` | KiRAG (ACL 2025) | `baselines/adapters/run_ch4_kirag.py` |
| 4 | `t2rag` | T2RAG (ACL 2026 Findings) | `baselines/adapters/run_ch4_t2rag.py` |
| 5 | `remindrag` | ReMindRAG (NeurIPS 2025) | `baselines/adapters/run_ch4_remindrag.py` |
| 6 | `hoprag` | HopRAG (ACL 2025 Findings) | `baselines/adapters/run_ch4_hoprag.py` |
| 7 | `medgraphrag` | MedGraphRAG (ACL 2025) | `baselines/adapters/run_ch4_medgraphrag.py` |
| 8 | `hypergraphrag` | HyperGraphRAG (NeurIPS 2025) | `baselines/adapters/run_ch4_hypergraphrag.py` |
| 9 | `memgraphrag` | MemGraphRAG (KDD 2026) | `baselines/adapters/run_ch4_memgraphrag.py` |

> **说明**：`memgraphrag`、`remindrag`、`t2rag` 会自动复用 `outputs/` 中已有的同骨干 `Qwen2.5-14B-Instruct` OpenIE 结果，大幅缩短离线建图时间；所有方法均默认开启 `--resume`，中途断电或中断后重新执行同一命令即可自动续跑。

### 6.2 一键串行运行全部 9 种对比方法

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/hy-tmp/huggingface_cache

# 模式 A：默认断点续跑/核验模式（自动跳过 baselines/results_full 中已满题的文件并重新生成汇总表）
bash scripts/run_baselines_serial.sh

# 模式 B：完整全新串行重跑（输出到独立目录，不覆盖已有冻结结果）
OUT_DIR=baselines/results_rerun bash scripts/run_baselines_serial.sh

# 模式 C：在指定目录强制清零重跑（忽略历史断点）
FORCE_RERUN=1 OUT_DIR=baselines/results_rerun bash scripts/run_baselines_serial.sh
```

脚本执行流程：
1. 自动在后台启动 `baselines/common/local_openai_server.py`（默认监听 `127.0.0.1:8000`）并轮询 `/health` 直至模型加载就绪；
2. 按上表 1→9 顺序，每个方法依次串行运行 `TMR (321 QA)` 与 `TMM (1,000 QA)`，每步日志同步写入 `baselines/logs_serial/<slug>_<ds>.log`；
3. 全部完成后自动运行 `baselines/common/summarize_all9.py` 生成 `summary_all9.md` 与 `summary_all9.csv`；
4. 脚本退出时（含异常退出）通过 `trap cleanup EXIT` 自动优雅关闭本地推理服务并释放显存。

### 6.3 单独运行任意 1 种或指定子集对比方法

```bash
# 仅运行 MemoRAG 在 TMR 上
bash scripts/run_single_baseline.sh memorag tmr baselines/results_single

# 仅运行 Dynamic-RAG 与 KiRAG 在 TMM 上
METHODS_FILTER="dynamic_rag kirag" DATASETS="tmm:1000" OUT_DIR=baselines/results_subset   bash scripts/run_baselines_serial.sh
```

### 6.4 手动启动服务 + 调试单个适配器（可选）

```bash
# 终端 1：启动单卡本地推理服务
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/hy-tmp/huggingface_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -u baselines/common/local_openai_server.py   --host 127.0.0.1 --port 8000   --llm-name Qwen/Qwen2.5-14B-Instruct   --embed-name BAAI/bge-m3

# 终端 2：运行单个适配器（例如 Dynamic-RAG on TMR）
python3 -u baselines/adapters/run_ch4_dynamic_rag.py   --dataset tmr --top-k 5 --resume   --base-url http://127.0.0.1:8000/v1   --output baselines/results_debug/dynamic_rag_tmr.json
```

### 6.5 常用环境变量一览

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `CUDA_VISIBLE_DEVICES` | `0` | 指定运行的 GPU 卡号 |
| `HF_HOME` | `/hy-tmp/huggingface_cache` | 本地 HuggingFace 模型缓存根目录 |
| `LOCAL_LLM_PORT` | `8000` | `local_openai_server.py` 监听端口 |
| `OUT_DIR` | `outputs` / `baselines/results_full` | 实验输出保存目录 |
| `FORCE_RERUN` | `0` | 设为 `1` 时强制重跑并覆盖目标目录内已有输出 |
| `METHODS_FILTER` | 空（全部 9 个） | 空格分隔的方法 `slug` 列表，用于仅跑子集 |
| `DATASETS` | `tmr:321 tmm:1000` | 指定运行的数据集与题数对 |

---

## 7. 已有实验结果目录与核心指标汇总

所有论文报告的冻结实验结果均完整保存在仓库中，无需重跑即可直接核查与二次分析：

### 7.1 结果文件映射

| 结果类别 | 路径 | 包含内容 |
| :--- | :--- | :--- |
| **T-CARE 主实验（TMM）** | `outputs/ch4_tmm_{M1_fresh,TCER_fresh,TEA,TCER_TEA}.json` | HippoRAG 2 基线、+TCER、+TEA、T-CARE（1,000 题逐题记录与统计） |
| **T-CARE 内部消融（TMM）** | `outputs/ch4_ab_{E1..E3,A1..A3,B1..B3}.json` | 9 组模块级与子组件级细粒度消融逐题结果 |
| **T-CARE 主实验与消融（TMR）** | `outputs/ch4_rmt_v11_alltypes_{M1,A,B,ApB}.json` | TMR 321 题全四类题型（当前/历史/版本差异/冲突）逐题结果 |
| **计算效率与预算敏感性** | `outputs/ch4_efficiency_selection.json`<br>`outputs/ch4_sec435_budget_latency.json` | `K={50,100,200}` 耗时与显存监控；`B={3,5,8}` 敏感性与端到端时延分解 |
| **T-CARE 汇总表** | `outputs/ch4_thesis_tables/*.csv` | `tmm_main.csv`、`tmm_by_type.csv`、`tmm_ablation.csv`、`tmr_main_20261118.csv` 等 |
| **9 种对比方法完整结果** | `baselines/results_full/<slug>_{tmm,tmr}.json` | 9×2=18 份逐题 JSON 记录（每份含检索结果、答案、时延、分题型指标） |
| **9 种对比方法总表** | `baselines/results_full/summary_all9.md`<br>`baselines/results_full/summary_all9.csv` | 一键重新生成：`python3 baselines/common/summarize_all9.py --results-dir baselines/results_full` |

### 7.2 核心实验结果总览（TMM & TMR，统一 `Qwen2.5-14B-Instruct` + `BAAI/bge-m3`，Top-5）

| 方法 | 来源 | TMM F1 (%) | TMM SlotAcc (%) | TMM GoldCov (%) | TMR F1 (%) | TMR GoldCov (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| MemGraphRAG | KDD 2026 | 30.41 | 1.90 | 0.90 | 36.51 | 33.02 |
| MedGraphRAG | ACL 2025 | 34.58 | 1.80 | 1.00 | 27.21 | 26.79 |
| HyperGraphRAG | NeurIPS 2025 | 38.37 | 1.90 | 0.40 | 33.11 | 23.68 |
| HopRAG | ACL 2025 | 40.81 | 4.40 | 5.80 | 36.88 | 48.29 |
| ReMindRAG | NeurIPS 2025 | 40.93 | 3.10 | 2.90 | 39.81 | 50.78 |
| KiRAG | ACL 2025 | 42.03 | 7.00 | 7.40 | 41.98 | 67.29 |
| Dynamic-RAG | AAAI 2025 | 42.39 | 11.30 | 15.00 | 43.22 | 64.80 |
| T2RAG | ACL 2026 | 42.42 | 3.90 | 4.20 | 35.24 | 36.45 |
| MemoRAG | WWW 2025 | 47.79 | 11.40 | 14.00 | 40.09 | 56.07 |
| HippoRAG 2 (Baseline) | ICML 2025 | 40.14 | 5.50 | 7.00 | 48.49 | 62.93 |
| **T-CARE (Ours)** | **This Repo** | **66.72** | **52.30** | **67.90** | **50.18** | **74.45** |

---

## 8. 上传 GitHub 指引

仓库中**所有单文件均小于 31 MB**（远低于 GitHub 50 MB 警告阈值与 100 MB 硬限制），且已通过 `.gitignore` 过滤日志、缓存与权重，可直接推送至 GitHub 仓库 `T-CARE`：

```bash
cd /hy-tmp/main/T-CARE   # Windows 下为 Z:\main\T-CARE
git init
git branch -M main
git add .
git commit -m "Initial release: T-CARE code, datasets, baselines, and full experimental results"
git remote add origin https://github.com/<your-username>/T-CARE.git
git push -u origin main
```
