# paper-agent-amd

> 运行在 **AMD AUP Learning Cloud**（Radeon 8060S / ROCm 7.13）上的论文问答智能体。
> 输入一个关键词，它到 arXiv 找论文、把选中的论文全文解析成带章节与页码的片段建索引，
> 提问时先检索、再让本地 Qwen2.5-1.5B 只依据检索结果作答，并在答案后标出每条依据出自哪篇论文的第几章第几页。

## 这是什么

围绕"文献证据核对"这一个环节做的系统，不做论文写作、不做实验设计，只做
**给一个问题，返回带章节与页码的答案**。全链路手写，不引入 LangChain 或 sentence-transformers，
原因不是偏好手写，而是云端镜像里的 PyTorch 是 ROCm 定制构建，高层封装会声明 torch 版本下限，
依赖解析一旦判定不满足就会把它换成 CPU/CUDA 轮子，GPU 可用性立刻变假。

数据流分五步：

```
① search  关键词 ──► arXiv API ──► 候选列表（标题/年份/摘要/PDF 链接）
② load    挑选候选 ──► 下载 PDF ──► 抽全文 + 识别章节 + 裁参考文献 ──► 写入论文库
③ index   全库 chunk 向量化 ──► FAISS 索引（每条带 论文/章节/页码 溯源）
④ ask     问题 ──► 多论文多样化检索 ──► 按论文分组 ──► 生成回答 + 证据表
```

编排上用**确定性工作流**而不是工具调用：1.5B 模型在 function calling 上不可靠，
把"该调哪个工具"交给代码、"该说什么话"交给模型，稳定性和可复现性都更好。

检索是两段式：先按论文做覆盖率配额（每篇至少占一条），再用 MMR 抑制同篇内的冗余，
最后按相关度重排。这样"多篇互证"由检索层保证，不依赖模型自觉。

仓库：[`src/`](src) 13 个模块、[`tests/`](tests) 5 套测试共 226 项断言、
[`docs/`](docs) 架构与实验文档、[`results/`](results) 实测数据。

## 怎么装

前置条件：一台 AMD AUP Learning Cloud 实例（镜像已预装 torch / numpy / requests / safetensors）。
云端镜像**只提供 `python3`，没有 `python` 命令**。

```bash
git clone https://github.com/dabidoudou/paper-agent-amd.git
cd paper-agent-amd
```

装依赖。三个坑写在命令注释里，照抄即可：

```bash
# --user 必加：系统 dist-packages 不可写，装到 ~/.local（在持久盘上，换实例还在）
# --only-binary=:all: 必加：避免源码编译吃掉实例时间
# 不要装 sentence-transformers，不要升级 torch（会毁掉 ROCm 构建）
python3 -m pip install --user --only-binary=:all: -r requirements.txt

# 装完核对 torch 版本，应当仍是 2.9.1+rocm7.13.0
python3 -m pip list --format=freeze | grep -i '^torch'
```

把模型缓存指到持久盘，并跳过联网检查：

```bash
export HF_HOME=/home/jovyan/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

云端镜像实际预装情况（2026 年实测）：torch 2.9.1+rocm7.13.0、numpy 2.4.6、requests、safetensors 有；
**transformers、tokenizers、huggingface_hub、faiss、pymupdf、pypdf 都没有**，必须自己装。

## 怎么跑

从空环境到拿到带溯源的答案，六条命令按顺序复制执行：

```bash
# ① 按关键词找论文（结果缓存在 data/candidates/，可反复查看）
python3 src/agent.py search "tree structured chunking retrieval augmented generation" --limit 10

# ② 挑选入库，参数是上一步列表里的序号，也可直接给 arXiv ID
python3 src/agent.py load 1 3 5

# ③ 确认库里有什么（页数 / 章节数 / 切片数）
python3 src/agent.py list

# ④ 建索引
python3 src/agent.py index

# ⑤ 提问
python3 src/agent.py ask "固定文本长度分块会带来什么问题？有哪些改进方案？"
```

跑不动或者只想验证管道时，用这几个开关不用下载模型也能出结果：

```bash
# 不加载生成模型，只检索并打印发给模型的完整 prompt
python3 src/agent.py --dry-run ask "分块粒度对检索有什么影响"

# 用零依赖的字符 n-gram 编码器替代嵌入模型，1 秒内出结果
python3 src/agent.py --embedder hashing ask "分块粒度对检索有什么影响"

# 问题只涉及一篇论文时，关掉"强制跨论文"，避免注入无关证据
python3 src/agent.py ask "固定文本长度分块会带来什么问题" --min-papers 1

# 调整证据条数（默认 6 条）与单篇上限（默认 3 条）
python3 src/agent.py ask "..." --k 10 --per-paper-cap 3
```

其他子命令：`candidates`（看最近一次检索结果）、`add <pdf>`（手工添加本地论文）、
`remove <paper_id>`（删除）、`--from <候选文件>`（指定候选缓存）。

自检与测试（前 4 套只需 numpy，不需要 GPU 和网络）：

```bash
python3 scripts/01_preflight_amd.py   # 云端预检：算力 / 带宽 / 依赖 / 联网，27 项检查

python3 tests/test_batch1.py          # 切分 / 语料 / 检索链路
python3 tests/test_batch2.py          # Prompt / 编码器 / 计时 / 惰性加载
python3 tests/test_phase_a.py         # 全文分节 / 论文库 / 多样化检索
python3 tests/test_phase_c.py         # arXiv 检索 / 多论文 prompt / 工作流 dry-run
python3 tests/test_deep_learning.py   # torch 路径：现场构造 tiny BERT/Qwen2 离线验证
```

5 套测试共 226 项断言，本地已全绿。

## 效果如何

硬件基线（`results/preflight.json`，可在仓库逐项复核）：

| 指标 | 实测值 |
|---|---|
| 显存带宽 | **213.2 GB/s** |
| bf16 矩阵乘算力（4096³） | **30.0 TFLOP/s**（fp32 仅 3.2，差 9.4 倍） |
| 1.5B(bf16) 解码理论上限 | **69.2 tok/s** |
| 1.5B 实测解码速度 | **19.82–26.17 tok/s**（达上限的 **29%–38%**） |
| prefill 实测 / 理论上限 | **2,094 / 9,740 tok/s**（**21%**） |
| 嵌入吞吐（热态） | **120.7 块/秒**（0.729 秒 / 88 块，测量时索引规模） |
| 嵌入冷启动 | **24.731 秒 → 3.6 块/秒**（与热态差 34 倍，含首次 shader 编译） |
| 单次问答首字延迟 | **0.48 秒** |
| 语料规模 | 3 篇 arXiv 论文（18·17·15 页 / 16·10·13 章 / **30·29·28 块，共 87 块**） |
| 索引大小 | **133,632 B**，与公式 `4×384×87` 逐字节相等 |

同一个模型上量出两种不同性质的瓶颈：prefill 算术强度约 1790 FLOP/byte（平衡点 140.7 的 12.7 倍）
→ **受算力限制**；decode 算术强度 1 FLOP/byte（比平衡点低 141 倍）→ **受带宽限制**。
所以优化 prefill 靠算力、优化 decode 只能靠带宽，二者不能混为一谈。

四组对照实验（详见仓库 `docs/experiment.md`）：

| 组 | 变量 | 结果 |
|---|---|---|
| E1 | 检索条数与提问语言 | 英文 10 条、英文 3 条均命中目标论文前三；但 3 条时无关证据占三分之一，回答整体偏移到无关论文主题 |
| E2 | 字面哈希编码器 vs 多语 e5-small | 同一问题相似度由 0.10–0.12 升至 0.80–0.86（约 7 倍区分度），吞吐由 478.2 降至 120.7 块/秒 |
| E3 | 中文提问 vs 英文提问 | 中文使目标论文由首位降至第 3–4 位，区分度由 0.054 收窄到 0.021，命中章节由"方法"退化为"实验设置" |
| E4 | 证据中无关论文占比 | 四分之一时混入错误数据；三分之一时主题整体偏移；归零后同一条命令给出正确回答 |

架构图与演示视频：

- 架构图：仓库 `media/fig1_architecture.png`（脚本 `tools/make_fig_arch.py` 自绘，可重新生成）
- 演示视频（约 3 分钟，无声配硬字幕）：
  <https://pan.baidu.com/s/1gKvOhJnYkoxq_JHcsPOivA?pwd=n23f> 提取码 `n23f`

## 已知问题

如实列出边界，不分轻重缓急地"都能跑"。

| # | 问题 | 影响 | 现在的规避方式 |
|---|---|---|---|
| 1 | **`min_papers` 无条件强制跨论文**：只要已覆盖论文数不足就继续取，不看 Top-1 是否已明显领先 | 1.5B 模型没有证据相关性判别能力，任何无关证据都会被等权使用，导致答案跑题——实测证据 `P03×2+P01×1` 时，答案整段转移到"图像生成的局部扭曲与不一致" | 用 `--min-papers 1` 关闭强制跨论文。根因未修复 |
| 2 | **双栏 PDF 的标题与正文首行合并**：PyMuPDF 按文本流返回，标题行与紧随的正文被拼成一行 | 章节名污染（出现 3 个名为 `Method` 的章节、带正文片段的章节名），溯源可读性下降；检索与回答功能不受影响 | 无。属版面解析能力边界 |
| 3 | **参考文献仅靠行级启发式裁剪**：行首 `References` + 连续 6 行引用特征，没有负样本保护 | 正文若连续 6 行含 `(2023)`/`et al.` 会被误判并截断；参考文献若为纯 arXiv ID 列表则漏裁 | 无。误裁风险未量化 |
| 4 | **答案下限由模型忠实度决定**：证据里混入无关论文时，1.5B 会编造 | 检索命中之后仍可能引入证据之外的内容，例如把另一篇论文的推理成本错误归因为"固定分块导致显存耗尽" | 只能靠减少无关证据（`--k` / `--min-papers` / `--per-paper-cap`）压制，无法根除 |
| 5 | **跨语言退化**：中文提问时，检索把目标论文由第 1 位压到第 3–4 位 | 中文提问的命中章节会由"方法"退化成"实验设置" | 待实现：检索前用同一个 1.5B 把中文问题译成英文再检索 |
| 6 | **中文链路未在真实 PDF 上验证**：库内 3 篇均为英文 | 中文论文的分节规则尚未检验 | 待补：按同一流程入库 5 篇中文论文 |
| 7 | **嵌入冷启动代价高**：首次前向触发 shader 编译，24.7 秒 | 第一次 `index` 或 `ask` 会明显卡顿，吞吐只有 3.6 块/秒 | 预热一次即可，热态 120.7 块/秒 |
| 8 | **CLI 未暴露精度开关**：改 `GEN_DTYPE` 只能改 `src/config.py` | 无法用命令行做 bf16/fp16/fp32 的生成对照 | 需要时直接改 config，`GEN_DTYPE` 确实生效 |
| 9 | **部分 config 常量未接线**：`CHUNK_TARGET_TOKENS` / `CHUNK_OVERLAP_TOKENS` 仍用字面量 384/48 | 改 config 里这两项不生效（当前恰好等于默认值，行为无差异） | 无。改代码里的字面量 |

更完整的缺陷清单（含代码定位、机理与实测数据）见仓库 `docs/architecture.md` 第 7 节，
平台层面的 11 条实测摩擦点见 `docs/platform_notes.md`。

## 许可

代码 MIT；所收录论文摘要与元数据版权归原作者所有，仅用于课程技术演示。
仓库只提交摘要与元数据，全文由 `python3 src/agent.py load` 从 arXiv / ACL Anthology 现场重建。
