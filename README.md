# paper-agent-amd

> 运行在 **AMD AUP Learning Cloud**（Radeon 8060S / ROCm）上的论文智能体：
> **关键词检索论文 → 选择性入库 → 全文分节检索 → 带章节与页码溯源的多论文综合问答**。
> 本地 Qwen2.5-1.5B + FAISS，手写 RAG 全链路，不依赖 LangChain。

## 工作流

```
① search  关键词 ──► arXiv API ──► 候选列表（标题/年份/摘要/PDF 链接）
② load    挑选候选 ──► 下载 PDF ──► 抽全文 + 识别章节 + 裁掉参考文献 ──► 写入论文库
③ index   全库 chunk 向量化 ──► FAISS 索引（每条带 论文/章节/页码 溯源）
④ ask     问题 ──► 多论文多样化检索 ──► 按论文分组 ──► 生成回答 + 证据表
```

设计上刻意选择**确定性编排（workflow agent）**而非工具调用：1.5B 模型在 function calling 上
不可靠，把"该调哪个工具"交给代码、"该说什么话"交给模型，稳定性和可复现性都更高。

## 当前状态

| 模块 | 文件 | 状态 |
|---|---|---|
| 文本切分（中英混合按 token 预算） | `src/chunker.py` | ✅ |
| 语料解析（摘要级降级路径） | `src/corpus.py` | ✅ |
| PDF 清洗 / 分节 / 裁参考文献 / 带溯源切块 | `src/fulltext.py` | ✅ |
| 论文库注册表（论文单独存储、sha1 校验） | `src/library.py` | ✅ |
| 多论文多样化检索（配额 + MMR） | `src/retrieval.py` | ✅ |
| 手写 mean-pooling 编码器 + 免依赖哈希编码器 | `src/embedder.py` | ✅ |
| Prompt（多论文综合）+ Qwen2.5 流式生成 | `src/generator.py` | ✅ |
| FAISS + numpy 兜底 | `src/vector_store.py` | ✅ |
| 计时与指标落盘（`results/timing.csv`） | `src/timing.py` | ✅ |
| arXiv 关键词检索 | `src/discovery.py` | ✅ |
| PDF 下载与入库（P/U 双前缀同一流程） | `src/fetcher.py` | ✅ |
| 工作流编排 + CLI | `src/agent.py` | ✅ |
| 测试（5 套，前 4 套只需 numpy） | `tests/` | ✅ 226 项断言全通过 |
| **云端预演与算力数据** | `results/preflight.json` | ✅ **已在 AMD AUP 云端完成** |

**云端实测环境**：Radeon 8060S Graphics（64.0 GB 共享内存 / 20 CU）、
torch 2.9.1+rocm7.13.0、hip 7.13.99004-3309c6114a、transformers 5.22.1、faiss-cpu 1.15.1、
pymupdf 2.0、numpy 2.4.6、Python 3.12.3、Linux 6.14.0-1018-oem x86_64（32 核）。

## 目录结构

```
.
├── data/
│   ├── abstracts.jsonl        # 10 篇论文摘要（零下载的降级路径）
│   ├── manifest.csv           # 语料元数据清单
│   ├── queries.txt            # 评测问题集
│   ├── papers/README.md       # 论文清单 + 官方链接 + 版权说明
│   ├── candidates/            # 关键词搜索结果缓存（纯元数据）
│   └── library/               # 论文库
│       ├── library.json       # ✅ 入库：注册表（不含正文）
│       └── P01/ U01/ ...      # 🚫 不入库：PDF、全文、章节、chunk（版权）
├── src/                       # 全部源码（13 个模块）
├── tests/                     # 5 套本地验证（前 4 套不需要 GPU）
├── scripts/01_preflight_amd.py  # 云端预检（矩阵乘 / 带宽 / 依赖 / 联网）
├── docs/                      # 架构、算力规划、实验、运行手册、平台体会
├── results/                   # 预检数据与计时指标（可入库）
├── requirements.txt
├── .gitignore                 # PDF / 全文 / 派生索引 一律不入库
└── .gitattributes             # 统一 LF + 二进制标记
```

> **版权说明**：仓库只提交摘要与元数据。全文是受版权保护的完整表达，
> 由 `python3 src/agent.py load` 从 arXiv / ACL Anthology 现场重建，可通过 `library.json` 里的 sha1 校验。

## 快速开始

```bash
git clone https://github.com/dabidoudou/paper-agent-amd.git
cd paper-agent-amd

# ① 装依赖。注意两点：
#    - 云端镜像只预装 torch / numpy / requests / safetensors，
#      transformers / tokenizers / huggingface_hub / faiss / pymupdf / pypdf 都要自己装
#    - 系统 dist-packages 不可写，必须加 --user（装到 ~/.local，恰好在持久盘上）
#    - 不要装 sentence-transformers，也不要升级 torch（ROCm 定制构建）
python3 -m pip install --user --only-binary=:all: -r requirements.txt

# ② 指定模型缓存到持久盘，并跳过联网检查
export HF_HOME=/home/jovyan/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# ③ 按关键词找论文
python3 src/agent.py search "tree structured chunking retrieval augmented generation" --limit 10
# ④ 挑选入库（序号或 arXiv ID 均可）
python3 src/agent.py load 1 3 5
# ⑤ 建索引
python3 src/agent.py index
# ⑥ 提问（带证据溯源）
python3 src/agent.py ask "固定文本长度分块会带来什么问题？有哪些改进方案？"
```

> ⚠️ 云端镜像**没有 `python` 命令**，只有 `python3`。本文档所有命令统一用 `python3`。

### 诊断与降级通道

| 参数 | 作用 |
|---|---|
| `--dry-run` | 不加载生成模型，只跑检索并打印发给模型的完整 prompt（验证管道用） |
| `--embedder hashing` | 用零依赖的字符 n-gram 编码器替代 e5（完全不需要模型，1 秒内出结果） |
| `--k N` | 注入的证据条数（默认 6） |
| `--min-papers N` | 至少覆盖几篇论文（默认 2）；**设为 1 可关闭"强制跨论文"**，避免问题只涉及一篇时被注入无关证据 |
| `--per-paper-cap N` | 单篇论文最多贡献几条证据（默认 3） |

### 其他子命令

`list`（查看论文库）、`candidates`（查看最近检索结果）、`add <pdf>`（手工添加本地论文，
自动分配 `U` 前缀）、`remove <paper_id>`、`--from <候选文件>`（指定候选缓存）。

## 依赖

| 包 | 用途 | 云端镜像是否预装 |
|---|---|---|
| `torch` | 嵌入与生成 | ✅ **预装 2.9.1+rocm7.13.0**，**切勿升级** |
| `numpy` | 向量运算、numpy 兜底检索 | ✅ 预装 2.4.6 |
| `transformers` | 模型加载 / chat template / 流式生成 | ❌ **必须装**（需 ≥ 4.37 才认识 Qwen2） |
| `huggingface_hub` / `tokenizers` / `safetensors` | `transformers` 的传递依赖 | ❌ 随 transformers 一起装（safetensors 已预装） |
| `faiss-cpu` | 向量索引（可选，缺失自动回退 numpy） | ❌ 需要装 |
| `pymupdf` | PDF 文本抽取（可选回退 `pypdf`） | ❌ 需要装 |
| `certifi` | `discovery.py` 用它修复 CA 路径 | ✅ 已预装 |

`sentence-transformers` **故意不使用**：它会声明 `torch>=...` 依赖，可能把 ROCm 定制构建的
torch 换成 CUDA/CPU 轮子，导致 `torch.cuda.is_available()` 变 False。本项目手写
mean-pooling 编码器（约 20 行）替代它，依赖更少且每步可计时。

## 本地验证（前 4 套无需 GPU）

```bash
python3 tests/test_batch1.py        # 切分 / 语料 / 检索链路
python3 tests/test_batch2.py        # Prompt / 编码器 / 计时 / 惰性加载
python3 tests/test_phase_a.py       # 全文分节 / 论文库 / 多样化检索
python3 tests/test_phase_c.py       # arXiv 检索 / 多论文 prompt / 工作流 dry-run
python3 tests/test_deep_learning.py # torch 路径：本地构造 tiny BERT/Qwen2，离线验证
```

前 4 套只需 `numpy`；第 5 套需要 `torch + transformers`，但**不需要网络**——
它用 `BertConfig` / `Qwen2Config` 现场构造 2 层小模型，验证 mean-pooling 的 mask 广播、
precision 参数名兼容（`torch_dtype` / `dtype`）、chat template、流式生成与 TTFT 计时
等**设备无关**的代码路径。CPU 上通过即说明逻辑正确。

已在两套真实环境下验证：`numpy 2.3.5 + Python 3.13`（无 torch）与
`torch 2.15 + transformers 5.22.1 + faiss 1.15.1 + pymupdf 2.0`（CPU）：
**5 套测试、226 项断言全部通过**。

## 实测基线（AMD Radeon 8060S / ROCm 7.13）

| 指标 | 实测值 |
|---|---|
| 显存带宽 | **213.2 GB/s** |
| bf16 矩阵乘算力（4096³） | **30.0 TFLOP/s**（fp32 仅 3.2，差 9.4 倍） |
| 1.5B(bf16) 解码理论上限 | **69.2 tok/s** |
| 1.5B 实测解码速度 | **19.82–26.17 tok/s**（效率 **29%–38%**） |
| prefill 实测 / 理论上限 | **2,094 / 9,740 tok/s**（**21%**） |
| 嵌入吞吐（热态） | **120.7 块/s** |
| 嵌入冷启动（含首次 shader 编译） | **24.731 s → 3.6 块/s**（与热态差 **34 倍**） |
| 3 篇论文入库 | 18·17·15 页 / 16·10·13 章 / **30·29·28 块（共 87 块）** |
| 索引大小 | **133,632 B（130.5 KiB）**，与公式 `4×384×87` 逐字节相等 |

详细推导见 [`docs/compute_plan.md`](docs/compute_plan.md) 第五节的 Roofline 分析：
prefill 算术强度 ≈ 1,790 FLOP/byte（平衡点 140.7 的 12.7 倍）→ **算力受限**；
decode 算术强度 = 1 FLOP/byte（低 141 倍）→ **带宽受限**。

## 演示视频

一段约 3 分钟的无声操作录像，配硬字幕，从空环境走到带页码溯源的问答结果：

> 视频链接：待上传后填写

字幕文本见 [`media/subtitles.srt`](media/subtitles.srt)，可对照复核演示步骤与脚本输出的对应关系。

## 文档

| 文档 | 内容 |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | 架构设计、调用链、数据契约、已知缺陷 |
| [`docs/compute_plan.md`](docs/compute_plan.md) | 五个成本公式、场景外推、Roofline 分析、算力预算 |
| [`docs/experiment.md`](docs/experiment.md) | 四组云端实测实验与复现命令 |
| [`docs/cloud_runbook.md`](docs/cloud_runbook.md) | 六步上云验收阶梯、故障排查 |
| [`docs/platform_notes.md`](docs/platform_notes.md) | 平台试用体会与 11 条实测摩擦点 |

## 许可

代码 MIT；所收录论文摘要与元数据版权归原作者所有，仅用于课程技术演示。
