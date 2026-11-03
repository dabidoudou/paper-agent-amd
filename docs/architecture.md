# paper-agent-amd 架构设计文档

> 面向"要读懂并讲解这套架构的人"。本文档**以代码为准**：所有函数名、类名、字段名都经过
> `ast.parse` + 符号枚举核对（见文末「核对记录」），所有性能数字都来自
> `results/preflight.json` 与云端实测输出，不是估算。
>
> 阅读路径建议：先看第 1 节的两张图建立全局印象，再读第 3 节的调用链（全篇重点），
> 之后按需查第 2/5 节的表格。第 7/8 节是"这套代码现在还有什么问题"，讲架构时可以主动提。

---

## 目录

| 节 | 内容 | 读者收益 |
|---|---|---|
| 1 | 一句话定位 + 数据流图 + 存储结构 | 5 分钟建立全局印象 |
| 2 | 13 个模块的职责表 | 知道每段代码归谁管 |
| 3 | 一次 `ask` 的完整调用链 | 顺着读完就懂整个系统 |
| 4 | 10 个关键设计决策及权衡 | 知道"为什么这么写"以及代价 |
| 5 | 数据结构契约 | 改代码/接前端时可以照表核对 |
| 6 | 可扩展点 | 判断哪些能直接长成正式项目 |
| 7 | 已知缺陷清单（含新发现的 7 个） | 诚实交代边界 |
| 8 | 文档与代码的偏差 | 避免被旧文档误导 |
| 9 | 核对记录 | 证明本文档没有编造 |

---

## 1. 一句话定位 + 数据流图

### 1.1 一句话

> 一个跑在 AMD ROCm GPU 上的**论文智能体**：从关键词出发自动找论文、选择性入库、
> 把 PDF 全文切成带章节页码溯源的片段，再用本地 Qwen2.5-1.5B 基于这些片段
> **跨多篇论文**回答问题，并把每条结论的**出处（论文 / 章节 / 页码 / 原文摘录）**标出来。

规模：`src/` 13 个模块 **2,674 行**；`tests/` 5 套 **1,350 行 / 226 项断言**。

### 1.2 端到端数据流（标注到函数级）

```
【用户】关键词 "tree structured chunking retrieval augmented generation"
   │
   │  CLI: python3 src/agent.py search "<关键词>" --limit 8
   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ ① 发现 DISCOVERY                                  src/discovery.py       │
│   agent.PaperAgent.search()                                              │
│     └─ discovery.search_arxiv(keywords, limit)                           │
│          ├─ build_search_query()      "a b" → all:a+OR+all:b             │
│          ├─ make_ssl_context()        certifi CA（修 CERTIFICATE_VERIFY）│
│          └─ parse_atom(xml)           Atom XML → list[dict]              │
│     └─ discovery.save_candidates()    → data/candidates/<ts>_<slug>.json │
└──────────────────────────────────────────────────────────────────────────┘
   │  候选列表：[{arxiv_id, title, abstract, authors, year, pdf_url, ...}]
   │
   │  CLI: python3 src/agent.py load 1 2 3
   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ ② 入库 FETCH + FULLTEXT                     src/fetcher.py + fulltext.py │
│   agent.PaperAgent.load(refs)                                            │
│     ├─ discovery.latest_candidates()   取最新候选缓存                     │
│     ├─ agent._pick_candidates()        序号 / arXiv ID → 选中的候选       │
│     └─ fetcher.load_from_candidate()   ← 每篇一次                        │
│          ├─ fetcher.next_paper_id(lib, "P")   → P01, P02, ...            │
│          ├─ fetcher.download_pdf(url)         校验 %PDF 魔数，重试 2 次   │
│          └─ fetcher.load_pdf_bytes()   ★ 检索入库与手工添加的唯一汇合点   │
│               ├─ library.save_pdf()          落盘 + 算 sha1              │
│               ├─ fetcher.extract_pages()     pymupdf(优先)/pypdf 回退     │
│               └─ fulltext.parse_paper()                                   │
│                    ├─ clean_pages()          arXiv 水印/页码/页眉/表格行  │
│                    ├─ find_references_cut()  参考文献两条判据             │
│                    ├─ split_sections()       按标题分节                   │
│                    ├─ chunks_from_sections() 章节内切块（带 §章节+p页码） │
│                    └─ detect_lang()          CJK 占比 → zh/mixed/en       │
│               ├─ library.save_fulltext() / save_sections() / save_chunks()│
│               └─ library.add() + library.save()  注册表原子写入           │
│                                                                          │
│   产物：data/library/P01/{paper.pdf, fulltext.txt, sections.json,         │
│                          chunks.jsonl}                                   │
│        data/library/library.json  （✅ 只有这个进 git）                   │
└──────────────────────────────────────────────────────────────────────────┘
   │  chunks.jsonl：每条 = 一个可检索单元，带 paper_id/section/page
   │
   │  CLI: python3 src/agent.py --embedder bert index
   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ ③ 建索引 EMBED + VECTOR_STORE              src/embedder.py + vector_store│
│   agent.PaperAgent.build_index()                                         │
│     ├─ library.load_chunks()            遍历全库 chunks.jsonl            │
│     ├─ embedder.build_embedder("bert")  → BertEmbedder                   │
│     │    └─ BertEmbedder.load()          AutoModel + _from_pretrained()  │
│     │                                    （torch_dtype / dtype 双路径）  │
│     ├─ BertEmbedder.encode(kind="passage")                                │
│     │    ├─ _prepare()                   加 "passage: " 前缀（E5 要求）  │
│     │    ├─ tokenizer → model.last_hidden_state      [B,T,H]             │
│     │    ├─ mean pooling × attention_mask    ← padding 不污染向量         │
│     │    └─ l2_normalize()               内积 == 余弦                    │
│     └─ vector_store.VectorStore(vectors)                                 │
│          ├─ faiss.IndexFlatIP  （装得上就用）                            │
│          └─ numpy 内积          （faiss 缺失时自动回退）                  │
│                                                                          │
│   产物：data/index/{vectors.npz, chunks.jsonl, meta.json}  （🚫 不入 git）│
└──────────────────────────────────────────────────────────────────────────┘
   │  [n_chunks, dim] 归一化向量 + 对齐的 chunk 元数据
   │
   │  CLI: python3 src/agent.py ask "<问题>" --k 6
   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ ④ 问答 RETRIEVAL + GENERATOR        src/retrieval.py + src/generator.py  │
│   agent.PaperAgent.ask(question, k)                                      │
│     ├─ _ensure_index()                   缓存 / 落盘 / chunk 数过期判定  │
│     ├─ BertEmbedder.encode(kind="query") 加 "query: " 前缀               │
│     ├─ retrieval.retrieve(chunks, vectors, qvec, k, ...)                 │
│     │    ├─ rel = vmat @ q               全库余弦打分                    │
│     │    ├─ 阶段1 coverage               每篇论文先各取 1 条（硬保证跨篇）│
│     │    └─ 阶段2 MMR                   λ·相关 − (1−λ)·与已选最大相似度  │
│     ├─ retrieval.coverage(hits)          跨了几篇、各几条                │
│     ├─ generator.build_citations(hits)   结构化引用（含摘录）            │
│     └─ generator.QwenGenerator.answer()                                  │
│          ├─ build_messages()             证据按论文分组 + 作答约束        │
│          │    └─ build_context()         "■ 论文 P03 《…》\n[1] (P03/…)  │
│          │                                 §3 Methodology p.3"          │
│          └─ generate()                                                   │
│               ├─ render()                tokenizer.apply_chat_template()  │
│               ├─ TextIteratorStreamer + 子线程  逐片收集 → 记 TTFT       │
│               ├─ torch.cuda.synchronize()  → total_s                     │
│               └─ tok_per_s = out_tokens / (total − TTFT)                 │
└──────────────────────────────────────────────────────────────────────────┘
   │
   ▼
【用户】回答正文 + 证据表 + 引用来源
        例：`[1] Tree of Reviews … (P02 §5 Conclusion p.8)`
```

### 1.3 存储结构：哪些进 git，为什么

```
data/
├── abstracts.jsonl          ✅ 进 git   10 篇论文摘要（引文性质，可公开）
├── manifest.csv             ✅ 进 git   语料元数据清单
├── queries.txt              ✅ 进 git   评测问题集
├── papers/README.md         ✅ 进 git   论文清单 + 官方链接 + 版权说明（替代 PDF）
├── candidates/<ts>_<slug>.json  ✅ 进 git   检索缓存：**只有元数据**，无正文
├── library/
│   ├── library.json         ✅ 进 git   注册表：标题/作者/sha1/页数/章节数/块数
│   └── P01/ P02/ P03/       🚫 不进 git  paper.pdf、fulltext.txt、
│       sections.json、chunks.jsonl                                   ← 版权
└── index/                   🚫 不进 git  vectors.npz / chunks.jsonl / meta.json
                                          ← 派生物，`agent.py index` 可重建
```

| 路径 | 入 git | 判断依据 |
|---|---|---|
| `data/library/*/` 正文 | 🚫 | **全文是受版权保护的完整表达**；摘要属引文性质可公开 |
| `data/index/` | 🚫 | 向量是数据的派生物，88 块重建 < 1 秒；序列化索引还会引入 faiss 跨版本兼容问题 |
| `data/candidates/` | ✅ | 只有标题/摘要/链接，无 PDF 字节 |
| `data/library/library.json` | ✅ | 只有元数据；含 `pdf_sha1` 可校验重建结果是否一致 |
| `results/preflight.json` | ✅ | 云端实测原始数据，是报告的唯一数据来源 |

对应 `.gitignore` 规则：`data/papers/*.pdf`、`data/fulltext/`、`data/index/`、`.hf/`、`.tmp/`、`.vendor/`。

---

## 2. 模块职责表

> "被谁调用"只列**生产代码**的调用方；测试的调用单独在表后说明。

| # | 模块 | 职责 | 关键函数 / 类 | 输入 | 输出 | 被谁调用 |
|---|---|---|---|---|---|---|
| 1 | `config.py` | 集中配置（路径 / 模型名 / 超参） | 模块级 18 个常量 | — | — | 见下方「⚠️ config 实际接线情况」 |
| 2 | `chunker.py` | 中英混合文本规范化与按 token 预算切分 | `normalize_text` `merge_cjk_spaces` `estimate_tokens` `split_sentences` `chunk_text` `_join_sentences` `_hard_split` `_overlap_tail` | `str` + target/overlap + 可选 `count_tokens` | `list[str]` | `corpus.build_chunks`、`fulltext.chunks_from_sections` |
| 3 | `corpus.py` | 摘要 JSONL 与块式问题集解析；摘要级切块 | `load_abstracts` `load_queries` `_iter_blocks` `_coerce` `_strip_comments` `parse_paper_id` `paper_index` `build_chunks` | 文件路径 | `list[dict]` | **仅测试**（生产走 `fulltext`，见 §7 缺陷 N4） |
| 4 | `fulltext.py` | PDF 文本 → 清洗 → 分节 → 裁参考文献 → 带溯源切块 | `clean_pages` `is_table_noise` `_numericish` `_edge_key` `is_heading` `is_references_heading` `find_references_cut` `split_sections` `chunks_from_sections` `detect_lang` `parse_paper`；类 `Block` `Section` | `list[str]`（每页一个字符串） | `dict`（fulltext/sections/chunks/stats） | `fetcher.load_pdf_bytes` |
| 5 | `library.py` | 论文库注册表 + 单篇目录管理（原子写入） | 类 `Library`：`save` `add` `remove` `get` `ids` `stats` `papers` `paper_dir` `save_pdf` `pdf_path` `save_fulltext` `save_sections` `save_chunks` `load_chunks` `load_sections` `is_complete` `__len__` `__contains__` `_load_registry` | paper_id + 元数据/字节/JSON | 落盘文件 + `dict` 记录 | `agent.PaperAgent`、`fetcher.*` |
| 6 | `retrieval.py` | 两段式多样化检索（coverage + MMR）+ 证据表 | `retrieve` `group_by_paper` `format_evidence_table` `coverage` `_cosine` | chunks + vectors + query_vec + k/cap/min_papers/λ | `list[hit dict]` | `agent.PaperAgent.ask` |
| 7 | `embedder.py` | 手写 mean-pooling 编码器 + 免依赖哈希编码器 + 工厂 | 类 `BertEmbedder`(`load` `encode` `_prepare`)、`HashingEmbedder`(`load` `encode`)；函数 `build_embedder` `l2_normalize` `_from_pretrained` `hashing_encode` | `list[str]` | `np.ndarray [n, dim]` 已 L2 归一化 | `agent.PaperAgent`（属性 `embedder`） |
| 8 | `generator.py` | Prompt 构造（纯函数）+ Qwen2.5 流式生成 + 引用 | 函数 `build_context` `build_messages` `build_citations` `format_citations` `fallback_prompt` `_hit_label`；类 `QwenGenerator`(`load` `render` `generate` `answer` `_bytes_per_param`)；常量 `SYSTEM_PROMPT` `SYNTHESIS_SYSTEM_PROMPT` `_ANSWER_RULES` | question + hits | messages / 引用列表 / 生成结果 dict | `agent.PaperAgent`（`ask` + 属性 `generator`） |
| 9 | `vector_store.py` | FAISS 优先、numpy 兜底的余弦检索 | 类 `VectorStore`(`build` `search` `size` `n_bytes` `describe` `save_vectors` `from_file`)；函数 `l2_normalize` | `np.ndarray [n,d]` | `(scores, indices)` | `agent.build_index`、测试 |
| 10 | `timing.py` | 分段计时与指标落盘（长格式 CSV/JSON） | 类 `Metrics`：`record` `set_meta` `measure` `repeat` `capture_env` `peak_gpu_mb` `summary` `to_csv` `to_json` `print_table` | 指标名 + 值 | CSV / JSON | **仅测试**（生产未接线，见 §7 缺陷 N2） |
| 11 | `discovery.py` | arXiv 关键词检索（Atom 解析，纯函数可离线测） | `search_arxiv` `build_search_query` `parse_atom` `make_ssl_context` `save_candidates` `load_candidates` `latest_candidates` `format_candidate_list` | 关键词 / XML / 路径 | `list[candidate dict]` / 缓存 JSON | `agent.PaperAgent.search` `load` `last_candidates` |
| 12 | `fetcher.py` | 下载 PDF → 抽页 → 入库（P/U 双前缀同一路径） | `download_pdf` `extract_pages` `next_paper_id` `load_pdf_bytes` `load_from_candidate` `add_local_pdf`；异常 `FetcherError` | URL / 字节 / 路径 | `{record, stats, sections}` | `agent.PaperAgent.load` `add_local` |
| 13 | `agent.py` | 确定性编排 + CLI（search/load/index/ask/list/...） | 类 `PaperAgent`(`search` `load` `add_local` `remove_paper` `list_papers` `build_index` `ask` `_ensure_index` 属性 `embedder` `generator`)；`main` `_pick_candidates` `_print_papers`；异常 `AgentError` | argv / 问题 / refs | CLI 打印 + `dict` | 用户 CLI（`__main__`） |

### ⚠️ config 实际接线情况（区分大小写核对）

| 常量 | 生产代码引用数 | 实际情况 |
|---|---|---|
| `DATA_DIR` | 3（`agent.py`） | ✅ 生效 |
| `GEN_MODEL` | 2（`agent.py`） | ✅ 生效 |
| `GEN_DTYPE` | 5（`agent.py`、`01_preflight_amd.py`） | ✅ 生效 |
| `EMBED_MODEL` | **0** | ❌ **改它无效**：`BertEmbedder.__init__` 自己硬编码了默认值 |
| `EMBED_BATCH_SIZE` `EMBED_MAX_LENGTH` | **0** | ❌ `agent.build_index` 硬编码 `batch_size=16` |
| `QUERY_PREFIX` `PASSAGE_PREFIX` | **0** | ❌ `BertEmbedder` 用同名**构造参数**（小写），不读 config |
| `CHUNK_TARGET_TOKENS` `CHUNK_OVERLAP_TOKENS` | **0** | ❌ `fetcher.load_pdf_bytes` 用硬编码默认参数 `384/48` |
| `TOPK` | **0** | ❌ `agent` 用 `DEFAULT_K = 6` |
| `GEN_MAX_NEW_TOKENS` `GEN_DO_SAMPLE` | **0** | ❌ `QwenGenerator` 硬编码 `256 / False` |
| `INDEX_VECTORS_PATH` `MANIFEST_PATH` `ABSTRACTS_PATH` `QUERIES_PATH` `RESULTS_DIR` | **0** | ❌ `agent` 用 `data/index/vectors.npz`；其余仅测试引用 |

**结论**：18 个常量里只有 3 个真正接线。这是 §7 缺陷 N1，也是 §8 的一条偏差。

### 测试文件职责（5 套 / 25 个 `test_*` / 226 断言）

| 测试 | 覆盖 | 依赖 | 断言数 |
|---|---|---|---|
| `test_batch1.py` | 文本规范化、token 估算、切分不丢句、语料加载、`VectorStore` 建库/排序/兜底/持久化 | numpy | 35 |
| `test_batch2.py` | Prompt 构造、hashing 编码器、`BertEmbedder` 惰性加载、工厂、`Metrics` 落盘、`QwenGenerator` 惰性 | numpy | 41 |
| `test_phase_a.py` | PDF 噪声清洗、标题识别正负样本、分节与裁参考文献、带溯源切块、`Library` 增删查、多样化检索 | numpy | 66 |
| `test_phase_c.py` | arXiv `parse_atom`（离线 XML）、多论文 Prompt 分组、候选挑选、`PaperAgent` 全流程 dry-run、索引过期重建 | numpy（+可选联网） | 50 |
| `test_deep_learning.py` | **torch 真实路径**：本地构造 tiny BERT/Qwen2，验 mean-pooling、chat template、流式、TTFT | torch + transformers（无网络） | 34 |

---

## 3. 一次 `ask` 的完整调用链

> 全篇最重要的一节。假设已执行过 `search` / `load` / `index`，现在敲：
> `python3 src/agent.py ask "What problems does fixed-length chunking cause in RAG?" --k 6`

### 3.1 分层视图

```
┌── 表现层 ────────────────────────────────────────────────┐
│ agent.main()          argparse → 选分支 → 打印结果        │
├── 编排层 ────────────────────────────────────────────────┤
│ agent.PaperAgent      ask() 串起 4 个阶段，维护资源缓存   │
├── 领域层（纯逻辑，无 IO）─────────────────────────────────┤
│ retrieval.retrieve    coverage + MMR + 溯源               │
│ generator.build_*     messages / citations / 上下文       │
├── 模型层（惰性导入 torch）────────────────────────────────┤
│ embedder.BertEmbedder    mean pooling                     │
│ generator.QwenGenerator  chat template + 流式解码         │
├── 存储层 ────────────────────────────────────────────────┤
│ library.Library       chunks.jsonl / library.json        │
│ vector_store          faiss / numpy                       │
└──────────────────────────────────────────────────────────┘
```

分层的三个理由：
1. **纯逻辑层（retrieval / generator 的 `build_*`）不碰 torch、不碰 IO** → 无 GPU、无模型也能单测；
2. **模型层惰性导入** → `--dry-run` 时整条链路在 CPU-only、无 transformers 的环境里也能跑；
3. **存储层只管字节** → 换存储后端（如换成 sqlite/向量数据库）不影响上面三层。

### 3.2 逐函数调用链（14 步）

| 步 | 函数（文件:函数） | 发生了什么 | 耗时归属 | 为什么在这一层 |
|---|---|---|---|---|
| 1 | `agent.main()` | `argparse` 解析出 `cmd="ask"`、`question`、`k`；实例化 `PaperAgent(data_dir, embedder="bert", dry_run=False)` | — | CLI 只做参数翻译，不含业务逻辑 |
| 2 | `PaperAgent.__init__()` | `Library(data/library)` → `_load_registry()` 读 `library.json`；记录 `candidates_dir` / `index_dir`；`_embedder/_generator/_chunks/_vectors` 全置 `None` | IO（读几 KB JSON） | 构造时只建句柄，**不加载模型**（否则 `--dry-run` 就没意义） |
| 3 | `agent.main()` → `PaperAgent.ask(question, k=6)` | 进入问答编排；`per_paper_cap=3`、`min_papers=2` 取自模块常量 | — | 参数默认值集中在 agent 顶部，便于消融 |
| 4 | `PaperAgent._ensure_index()` | 分三种情况：① 进程内已缓存 → 直接返回；② `data/index/vectors.npz` 或 `chunks.jsonl` 缺失 → `build_index()`；③ 都在 → 读盘，再用 `len(library.load_chunks())` 与索引里的 chunk 数比较，不等则重建 | IO（读 88 行 chunks.jsonl + npz） | **索引是派生物**，所以这里承担"失效检测"；检测成本随库规模线性增长（§7 缺陷 N3） |
| 5 | `PaperAgent.ask()` → `self.embedder`（属性） | 首次访问才 `build_embedder("bert")` + `.load()`：`AutoTokenizer` + `_from_pretrained(AutoModel, …)` → `.to(device).eval()`，并记录 `dim=384` | **模型加载（实测 5.10 s，含磁盘→显存）** | 惰性属性 = 延迟到真正需要时；`--dry-run` 下永不触发 |
| 6 | `BertEmbedder.encode([question], kind="query")` | `_prepare()` 给问题加 `"query: "` 前缀（E5 系列要求）→ tokenizer → `model(**enc).last_hidden_state` → `mask` 加权平均 → `l2_normalize` | **嵌入前向：首次含 shader 编译（实测约 19 s），热态 < 50 ms** | 前缀、池化、归一化三件事都在编码器里，调用方只给文本 |
| 7 | `agent.ask()`（计时收尾） | `retrieve_s = now − started` | ⚠️ **`retrieve_s` 把第 5、6 步（模型加载 + 首次编译）全算进去了** → 云端实测显示 `4.99 s` / `6.68 s`，而真实检索只需几十毫秒 | 这是 §7 缺陷 D2 |
| 8 | `retrieval.retrieve(chunks, vectors, qvec, k=6, per_paper_cap=3, min_papers=2, mmr_lambda=0.7, pool_factor=6)` | ① `l2_normalize` 双保险；② `rel = vmat @ q` 对全库 88 块打分（一次矩阵乘）；③ 取 `pool_size = min(n, k×6)` 的候选池；④ **coverage 阶段**：按各论文最高分排序，给前 `min_papers` 篇各取 1 条；⑤ **MMR 阶段**：`mmr = λ·rel − (1−λ)·max_sim(已选)` 逐条填充，同时受 `per_paper_cap` 限制；⑥ 按 `rel` 降序重编号 | 纯 CPU 线性代数（微秒级） | coverage 是"多篇连结"的**硬保证**，放在检索层而不是 prompt 层，才能不靠模型自觉 |
| 9 | `retrieval.coverage(hits)` / `format_evidence_table(hits)` / `generator.build_citations(hits)` | 分别产出：跨篇统计 `{n_hits, n_papers, per_paper}`、命令行证据表、结构化引用（含 90 字摘录） | 纯字符串处理 | 三者都是纯函数，无副作用，可单独测 |
| 10 | `agent.ask()` → `self.generator`（属性） | 首次访问才 `QwenGenerator(model_name=GEN_MODEL, dtype="bfloat16")` + `.load()`：惰性 `import torch` / `from transformers import AutoModelForCausalLM`，`_from_pretrained` 兼容两代参数名，统计 `n_params` 与 `gen_weight_gb` | **生成模型加载（实测 +1.5B 权重 3.08 GB 上显存，数秒）** | 同理惰性；`dry_run` 时这里直接抛 `AgentError` |
| 11 | `generator.QwenGenerator.answer(question, hits)` → `build_messages()` | `n_papers = len({paper_id})`；跨篇时切到 `SYNTHESIS_SYSTEM_PROMPT`（要求指出"一致/互补/差异"），单篇用 `SYSTEM_PROMPT`；user 段 = 【资料】+【要求】+【问题】+【回答】 | 纯字符串 | **提示工程与模型调用分离**：改 prompt 不用碰推理代码 |
| 12 | `build_messages()` → `build_context(hits)` | 证据**按论文分组**：先打印"共 N 篇论文 / M 条证据"，再逐篇输出 `■ 论文 P03 《标题》` 与 `[序号] (paper_id / 标题) §章节 p.页码` + 正文 | 纯字符串 | 实测：分组后模型不再只顺第一条证据说话（跨篇综合的前提） |
| 13 | `QwenGenerator.generate(messages, use_stream=True)` | `render()` → `tokenizer.apply_chat_template(add_generation_prompt=True)`；tokenizer 编码得 `prompt_tokens`；起子线程跑 `model.generate(streamer=TextIteratorStreamer)`，主线程逐片消费并**记录第一个非空片的时间 = TTFT**；`thread.join()`；`torch.cuda.synchronize()`；`total_s`；`out_tokens`；`tok_per_s = out_tokens / (total − ttft)` | **prefill（TTFT）+ decode** | TTFT 与 decode 必须分开测，否则看不出瓶颈；流式也让长回答可交互 |
| 14 | `agent.ask()` 收尾 → `agent.main()` 打印 | `result.update(gen_result)`；`main` 依次打印【问题】、检索统计、证据表、【回答】、生成计时字典、`format_citations(...)` | — | 输出格式集中在 `main`，便于换前端 |

### 3.3 时序图（含耗时归属）

```
用户           agent.main      PaperAgent      Library/Index     Embedder      Retrieval     QwenGenerator
 │  ask ... ────►│                  │                │               │             │              │
 │              │─ PaperAgent( ) ─►│                │               │             │              │
 │              │                  │─ _load_registry ──►│            │             │              │
 │              │─ ask() ─────────►│                │               │             │              │
 │              │                  │─ _ensure_index ────►│          │             │              │
 │              │                  │  (读 npz/jsonl，chunk 数比对)  │             │              │
 │              │                  │─ .embedder ─────────────────────►│           │              │
 │              │                  │                │        load() 5.10s[冷启动]│              │
 │              │                  │─ encode(kind=query) ────────────►│           │              │
 │              │                  │                │  首次前向 ≈19s shader 编译 │              │
 │              │                  │─ retrieve() ────────────────────────────────►│              │
 │              │                  │                │          vmat@q + coverage + MMR（ms 级）  │
 │              │                  │◄── hits[6] ─────────────────────────────────│              │
 │              │                  │─ .generator ──────────────────────────────────────────────►│
 │              │                  │                │                        load 3.08GB 权重    │
 │              │                  │─ answer() ────────────────────────────────────────────────►│
 │              │                  │                │   build_messages → render → 流式 decode    │
 │              │                  │◄── {answer, prompt_tokens, ttft_s, tok_per_s, 引用} ───────│
 │              │◄── result ───────│                │               │             │              │
 │◄── 打印 ─────│                  │                │               │             │              │
```

### 3.4 云端实测耗时分解

| 配置 | `prompt_tokens` | `ttft_s` | `out_tokens` | `tok_per_s` | prefill 有效吞吐 |
|---|---|---|---|---|---|
| 中文 k=6 | 1,790 | 0.855 | 241 | **22.48** | 1790 / 0.855 ≈ **2,094 tok/s** |
| 英文 k=10 | 2,663 | 1.365 | 176 | 19.82 | 2663 / 1.365 ≈ 1,951 tok/s |
| 英文 k=3 | 1,046 | 0.500 | 228 | 26.17 | 1046 / 0.500 ≈ 2,092 tok/s |

**Roofline 交叉验证**（这是架构层面最值得讲的一段）：

| 项 | 数值 | 来源 |
|---|---|---|
| bf16 算力峰值 | 30.0 TFLOP/s（JSON 精确值 29.99） | `preflight.json` `matmul_bfloat16_tflops` |
| fp32 算力 | 3.2 TFLOP/s | 同上 → **矩阵核只对半精度生效，差 9.4×** |
| 显存带宽 | **213.2 GB/s** | `preflight.json` `mem_bandwidth_gbs` |
| Roofline 平衡点 | 30.0e12 / 213.2e9 = **140.7 FLOP/byte** | 推导 |
| prefill 算术强度 | ≈ T_in = 1790 FLOP/byte → 高于平衡点 **12.7×** → **算力受限** | 推导 |
| prefill 理论上限 | 30.0e12 / (2×1.54e9) ≈ **9,740 tok/s** → 实测 **2,094** = **21%** | 推导 + 实测 |
| decode 算术强度 | 每 token 2 FLOP / 读 2 字节 = **1 FLOP/byte** → 低于平衡点 **141×** → **带宽受限** | 推导 |
| decode 上限 | 213.2 / 3.08 GB = **69.2 tok/s** → 实测 **19.82–26.17** = **29%–38%** | `preflight.json` + 实测 |

> 一句话结论：**同一个模型，prefill 吃算力、decode 吃带宽。**
> 优化 prefill 靠算力利用率（矩阵核 / 批处理），优化 decode 只能靠更高的内存带宽 ——
> 而带宽是硬件决定的。这就是"共享内存 GPU 上 7B（15.2 tok/s）已是交互体验边界、
> 14B（7.6 tok/s）明显不够"的物理依据。

---

## 4. 关键设计决策及权衡

每个决策按「选了什么 / 被否决的方案 / 为什么否决 / 代价」四段写。

### D1 · 手写 `transformers` mean-pooling，不用 `sentence-transformers`

| | 内容 |
|---|---|
| **选了什么** | `BertEmbedder`：`AutoTokenizer` → `AutoModel` → `last_hidden_state` → 乘 `attention_mask` 求均值 → L2 归一化（`embedder.py:140-172`） |
| **被否决** | `sentence-transformers` 的 `SentenceTransformer.encode()` |
| **为什么否决** | ① 它声明 `torch>=…` 依赖，pip 一旦判定平台镜像里的 **ROCm 定制 torch** 不满足就会替换成 CUDA/CPU 轮子，`torch.cuda.is_available()` 立刻 False，而实例只剩 60 分钟；② 它把"前缀 / 池化 / 归一化"全藏起来，**拿不到分段计时**，而本课程要求提供算力数据 |
| **代价** | 自己要维护三个易错点：pooling 必须乘 mask（否则 padding 污染向量）、必须 L2 归一化（否则内积 ≠ 余弦）、E5 必须区分 query/passage 前缀。这三点已由 `test_deep_learning.py` 覆盖（"单条与批量结果一致" 就是在测 mask 是否正确） |

### D2 · 中英混合语料按 **token 预算** 切分，不按固定字符数

| | 内容 |
|---|---|
| **选了什么** | `chunk_text(target_tokens=384, overlap_tokens=48)`；无 tokenizer 时用 `estimate_tokens`（CJK 1 字≈1 token，其余 4 字符≈1 token）；接口支持注入真实 `count_tokens` |
| **被否决** | 固定字符数（如"每 512 字一块"） |
| **为什么否决** | 中文 1 字 ≈ 1 token、英文 ≈ 4 字符 1 token，**比例差 4 倍**。同语料里中文摘要 338–612 字符、英文摘要 705–1630 字符，按固定字符切会让中文一刀不切、英文碎成 4 块，两种语言得到完全不同的检索粒度 |
| **代价** | token 数是**估算**（±15%），与真实分词器有偏差；所以 `chunk_text` 留了 `count_tokens` 注入口，但生产代码目前没接（`agent` / `fetcher` 都没传 tokenizer）——即实际用的是估算值 |
| **实测佐证** | `test_batch1` 断言"中英块字符比在 2.0–5.0 之间"，实测 zh 平均 337 字符 / en 平均 971 字符，比值 2.9 —— 同一 token 预算下英文块确实更长 |

### D3 · 在**章节内部**切块，不整篇平铺

| | 内容 |
|---|---|
| **选了什么** | `parse_paper` → `split_sections`（先清洗、先裁参考文献）→ `chunks_from_sections`（逐章节调 `chunk_text`），每个 chunk 携带 `section` / `section_index` / `page` |
| **被否决** | 把全文拼成一个大字符串直接滑窗切块 |
| **为什么否决** | 平铺切块会产出**跨章节边界**的块（后半段是 Method、前半段是 Related Work），语义混杂；更致命的是**丢失溯源能力**——回答只能说"参考了 P03"，无法说"§3 Methodology 第 3 页" |
| **代价** | 切块质量强依赖标题识别准确率：`is_heading` 是启发式（编号标题 / 已知章节名 / 纯中文短标题），双栏 PDF 会把"标题+正文首行"合并成一行（实测 P02 出现 `4 Experiments used as the base models to imple` 这种污染章节名），此时功能正常但章节名难看；引入版面分析（`pymupdf-layout`/`pdfplumber`）可解但代价高 |

### D4 · 检索用「**coverage 配额 + MMR**」两段式，不用朴素 top-k

| | 内容 |
|---|---|
| **选了什么** | `retrieve()`：阶段 1 按各论文最高分给前 `min_papers` 篇各取 1 条；阶段 2 用 MMR（λ=0.7）填充，同时受 `per_paper_cap=3` 限制 |
| **被否决** | 直接取全局相似度 top-k |
| **为什么否决** | 全文建库后 top-k 往往**全落在同一篇论文**里（同一篇论文的 20–30 个块语义高度相关），于是"多篇连结"这个需求根本做不到，答案还会反复引用同一段 |
| **代价** | **这是本项目最大的设计缺陷来源**：`min_papers=2` **无条件生效**，即使一个问题只涉及 1 篇论文也会硬塞第二篇。云端实测已证实危害：k=3 时证据为 `P03×2 + P01×1`（干扰占 1/3），1.5B 模型把答案**整体转移到 P01 的话题（图像生成质量）**；k=10 时干扰占 4/10，答案混入 P01 的"GPU 推理成本"并错误归因为"固定分块导致显存不足"。详见 §7 缺陷 D1 |
| **修正方向** | 自适应覆盖：Top-1 相似度显著领先（如领先 ≥ 0.03）时允许单论文；否则才强制跨篇 |

### D5 · 论文库**只提交注册表，正文不入库**

| | 内容 |
|---|---|
| **选了什么** | git 里只有 `data/library/library.json`（标题/作者/年份/来源 URL/许可/`pdf_sha1`/页数/章节数/块数）；正文（PDF、全文、章节、chunk）全部 `.gitignore` |
| **被否决** | ① 把 PDF 一起提交；② 只提交摘要、不提供全文能力 |
| **为什么否决** | ① **全文是受版权保护的完整表达**，公开仓库托管会侵权；且 PDF 会让 `.git` 永久膨胀（10 篇 ≈ 30 MB，改动即翻倍）；② 只做摘要级 RAG 就失去了"溯源到章节页码"的核心卖点 |
| **代价** | "clone 即跑"退化为"clone + 一条命令"（`agent.py load` 需要联网从 arXiv 重建）；靠 `pdf_sha1` 校验重建结果一致性。摘要（`abstracts.jsonl`）仍提交，作为**零下载的降级路径**与 E3 对照基线 |

### D6 · FAISS 缺失时**自动回退 numpy**

| | 内容 |
|---|---|
| **选了什么** | `VectorStore.build()` 先试 `import faiss` → `IndexFlatIP`；`ImportError` 时把 `backend` 置 `"numpy"`，`search()` 走 `vectors @ q` |
| **被否决** | 强依赖 faiss（装不上就报错退出） |
| **为什么否决** | `faiss-cpu` 在部分 Python 版本/平台缺预编译轮子；本项目 88 块的 numpy 内积是微秒级，**完全不影响体验**，而"依赖装不上 = 演示失败"是不可接受的 |
| **代价** | 两条路径行为要一致：`faiss` 用 `-1` 填充需过滤（已处理 `valid = indices >= 0`）；`numpy` 路径自己 `argsort`。**实测两个后端都真跑过**：本地无 faiss 时 `backend=numpy`，云端装了 faiss 后 `backend=faiss` |

### D7 · **torch 惰性导入**

| | 内容 |
|---|---|
| **选了什么** | `import torch` 写在 `BertEmbedder.load()` / `QwenGenerator.load()` **函数体内**；模块顶层只 import `numpy` / `stdlib` |
| **被否决** | 模块顶层 `import torch` |
| **为什么否决** | 顶层导入会让 `embedder` / `generator` 在没有 torch 的环境里无法 import，于是"Prompt 构造正确吗""工厂分支对吗""dry-run 通不通"这些问题**在无 GPU 机器上完全无法验证** |
| **代价** | 类型注解/IDE 补全变弱；需在文档里说明"模块可 import ≠ 功能可用"（未 `load()` 就 `encode()` 会抛 `RuntimeError`） |
| **实测佐证** | 预检脚本在**无 torch 环境**下也能 import 全部 13 个模块（本地预检时 torch 缺失但"13 个项目模块可导入 全部通过"是 PASS） |

### D8 · `_from_pretrained()` 的 **dtype 双路径**

| | 内容 |
|---|---|
| **选了什么** | 先试 `from_pretrained(..., torch_dtype=X)`，捕获 `TypeError` 再试 `dtype=X`（`embedder.py:34-43`，`generator.load` 复用） |
| **被否决** | 固定写 `torch_dtype=` |
| **为什么否决** | transformers 4.5x 起把 `torch_dtype` 改名为 `dtype`；实测云端 `transformers 5.22.1` 会打印 `[transformers] 'torch_dtype' is deprecated! Use 'dtype' instead!`——**还没报错但已经在迁移路上**，写死会在未来某版本直接崩 |
| **代价** | 首次调用会先撞一次 `TypeError` 再重试（多一次函数调用开销，可忽略）；`TypeError` 捕获过宽，可能掩盖其他构造错误 |

### D9 · PDF 页眉按**归一化后的键**计数

| | 内容 |
|---|---|
| **选了什么** | `_edge_key()` 去掉首尾页码、把残余数字替换为 `#`、转小写后再统计页边行重复；阈值取页数的 **25%**（下限 2） |
| **被否决** | 直接按原文比较页边行是否完全相同 |
| **为什么否决** | 真实论文页眉带页码：`2 J. Singh and C. Merola` / `4 J. Singh and C. Merola` / … 按原文比较会被当成**互不相同的行**，模板噪声完全漏检。实测在一篇 15 页论文里，漏检导致 7/21 个"章节"其实是页眉 |
| **代价** | 归一化会误删正文里恰好"只在页边且数字不同"的合法行（概率很低）；阈值 25% 对超短文档（≤4 页）退化为 2 次即判定，可能误杀 |
| **实测效果** | 修复后同一篇论文：章节 21 → **13**（全部有效），chunk 34 → 29 |

### D10 · **只持久化向量，不持久化索引**

| | 内容 |
|---|---|
| **选了什么** | `data/index/vectors.npz`（归一化向量）+ `chunks.jsonl`（对齐元数据）+ `meta.json`；`VectorStore` 只提供 `save_vectors` / `from_file`，启动时重建索引 |
| **被否决** | `faiss.write_index()` 序列化索引文件 |
| **为什么否决** | 索引是**数据的派生物**：88 块重建 `IndexFlatIP` < 10 ms；而序列化索引会绑定 faiss 版本/平台，跨版本读不出来是经典故障 |
| **代价** | 每次冷启动多一次建索引（本项目可忽略；库到百万级时需重新评估） |

### 其他值得提的实现选择（简述）

| 决策 | 一句话理由 | 代价 |
|---|---|---|
| `Library.save()` 用 `.json.tmp` + `replace()` | 原子写入，避免中途崩溃写坏注册表 | tmp 文件名固定，并发写会互相覆盖（§7 N5） |
| `download_pdf` 校验 `%PDF` 魔数 + 重试 2 次 | 区分"下载到错误页"与"网络抖动"，错误可读 | 重试无退避上限，最坏多等 6 s |
| `extract_pages` 优先 `pymupdf`，回退 `pypdf`，两者都惰性导入 | 云端缺库时仍可 import 模块，只有真抽取才报错 | 两套抽取质量不同，回退路径的排序/双栏表现更差 |
| `find_references_cut` 两遍扫描（先定截断点再分节） | 避免"边分节边回溯删除"的边界错误 | 需先物化全部 `Block`，内存占用随论文长度增长 |
| `paper_id` 用 `P{nn}` / `U{nn}` 双前缀 + `next_paper_id` | 检索入库与手工添加**走同一条 `load_pdf_bytes`**，后续行为完全一致 | `add_local` 不写 `arxiv_id`，导致去重失效（§7 N6） |
| `discovery.parse_atom` 做成纯函数 | 网络与解析分离 → 可用离线 XML 片段单测（`test_phase_c` 就这么做） | — |
| `make_ssl_context()` 优先 `certifi` | 修 `CERTIFICATE_VERIFY_FAILED`（精简发行版 / 企业代理常见） | 多一个依赖，但缺失时能优雅回退 |

---

## 5. 数据结构契约

### 5.1 `data/library/library.json`（✅ 入库）

顶层：`{version: int, papers: {paper_id: record}}`。`REGISTRY_VERSION = 1`。

| 字段 | 类型 | 含义 | 生产者 | 消费者 |
|---|---|---|---|---|
| `version` | int | 注册表格式版本 | `Library._load_registry` | 未来的迁移逻辑 |
| `papers` | dict | `paper_id → record` | `Library.add` | `ids()` `get()` `stats()` `list_papers` |
| `paper_id` | str | `P01`/`U01` | `fetcher.next_paper_id` | 全局主键 |
| `title` | str | 标题（`parse_paper` 自动从首页首行提取） | `fetcher.load_pdf_bytes` | `list` 打印、`build_context` |
| `authors` | list[str] | 作者 | `discovery.parse_atom` | 报告 |
| `year` | int \| null | 年份 | `discovery.parse_atom` | `list` 打印 |
| `venue` | str | 会议/期刊（arXiv 候选未填，为空串） | `fetcher` | 报告 |
| `lang` | str | `zh` / `mixed` / `en` | `fulltext.detect_lang` | `stats()` |
| `source` | str | `arxiv` / `local` | `fetcher` | 追溯 |
| `source_url` | str | arXiv abs 链接 | `discovery.parse_atom` | 版权追溯、重建 |
| `license` | str | `arXiv-non-exclusive` | `discovery.parse_atom` | 版权说明 |
| `added_from` | str | `discovery` / `manual` | `fetcher` | 区分入库方式 |
| `pdf_sha1` | str | PDF 字节 sha1（40 hex） | `Library.save_pdf` | **校验重建一致性** |
| `n_pages` / `n_sections` / `n_chunks` | int | 页数 / 章节数 / 块数 | `fulltext.parse_paper.stats` | `list`、算力表 |
| `status` | str | `loaded` | `fetcher` | 未来支持 `pending`/`failed` |
| `added_at` / `updated_at` | str | ISO 时间戳 | `Library.add` | 审计 |
| `arxiv_id` | str | arXiv 编号（**由 `agent.load` 事后补写**） | `agent.PaperAgent.load` | `load` 的重复检测 |

实测内容（3 篇）：P01 18 页/16 章/30 块、P02 17 页/12 章/30 块、P03 15 页/13 章/28 块。

### 5.2 `data/library/<PID>/chunks.jsonl`（🚫 不入库，每条一行 JSON）

由 `fulltext.chunks_from_sections` 生产，`Library.load_chunks` / `agent._ensure_index` 消费。

| 字段 | 类型 | 含义 |
|---|---|---|
| `chunk_id` | str | `f"{paper_id}#s{section_index}c{local_idx}"`，如 `P03#s3c0` —— **全局唯一**，是溯源的最终锚点 |
| `paper_id` | str | 所属论文 |
| `title` | str | 论文标题（冗余存储，避免取 chunk 时再查注册表） |
| `lang` | str | 语种 |
| `section` | str | 章节名（可能被双栏 PDF 污染，见 §7 D3） |
| `section_index` | int | 章节序号 |
| `page` | int | **章节起始页**（不是 chunk 自身的页；粒度到章节） |
| `chunk_index` | int | 章节内序号 |
| `n_chunks` | int | 该章节共切出几块 |
| `tokens_est` | int | `chunker.estimate_tokens` 估算值 |
| `text` | str | 块正文，**唯一被嵌入的字段** |

> 注意：`corpus.build_chunks` 产出的是**另一套 schema**（`chunk_id = "P01#0"`，无 `section`/`page`），只用于摘要级测试路径，不要与上面混淆。

### 5.3 `retrieve()` 返回的 hit（`retrieval.py:119-131`）

| 字段 | 类型 | 含义 | 消费者 |
|---|---|---|---|
| `rank` | int | 从 1 开始，按 `score` 降序重编号 | `build_context`（`[n]` 编号）、`build_citations` |
| `score` | float | 归一化余弦相似度，保留 6 位 | 证据表、回归判断 |
| `paper_id` | str | 论文编号 | 分组、引用 |
| `title` | str | 标题 | prompt、引用 |
| `section` | str | 章节名 | prompt、引用 |
| `page` | int \| null | 起始页 | prompt、引用 |
| `chunk_id` | str | 块锚点 | 溯源 |
| `lang` | str | 语种 | 统计 |
| `text` | str | 正文（**原样进入 prompt**） | `build_context` |

> 注意 `retrieve()` 的文档字符串里提到 `mmr_score`，但**实际没有返回这个字段**（MMR 分数只用于内部选择）。这是文档与实现的轻微不一致，见 §8。

### 5.4 `results/preflight.json`（✅ 入库）

顶层：`{generated_at, python, platform, n_pass, n_fail, items}`。实测 `n_pass=27, n_fail=0, items=28`（25 PASS + 1 WARN + 2 INFO）。

`items[]` 每条：`{name: str, ok: bool, critical: bool, status: "PASS"|"FAIL"|"WARN"|"INFO", detail: str}`。

另有两条 `status="INFO"` 的伪条目，`detail` 是**嵌套 JSON 字符串**：

| `name` | `detail` 内层字段（实测值） |
|---|---|
| `_torch_info` | `torch` 2.9.1+rocm7.13.0、`hip` 7.13.99004-…、`cuda_available` true、`device_name` Radeon 8060S Graphics、`total_mem_gb` 64.0、`cu_count` 20、`matmul_float32_tflops` 3.2、`matmul_bfloat16_tflops` 29.99、`matmul_float16_tflops` 31.9、`rel_err_*`、**`mem_bandwidth_gbs` 213.2**、**`decode_ceiling_tok_s_1p5b` 69.2**、`peak_alloc_mb` 570.0 |
| `_deps` | `numpy` 2.4.6、`certifi` 2026.07.22、`huggingface_hub` 2.2.0、`faiss` 1.15.1、`pymupdf` 2.0、`transformers` 5.22.1 |

### 5.5 `data/candidates/<ts>_<slug>.json`（✅ 入库）

顶层：`{query, created_at, n_results, results}`；`results[]` 每条 12 个字段，全部来自 `discovery.parse_atom`：

| 字段 | 类型 | 含义 | 消费者 |
|---|---|---|---|
| `source` | str | 固定 `"arxiv"` | `load_from_candidate` → `meta.source` |
| `arxiv_id` | str | **去掉版本号**（`2402.03216`） | 去重、PDF 兜底链接 |
| `title` | str | 空白已折叠 | 注册表 |
| `abstract` | str | 空白已折叠 | 报告/筛选 |
| `authors` | list[str] | 作者 | 注册表 |
| `published` | str | `YYYY-MM-DD` | — |
| `year` | int \| null | 年份 | 注册表 |
| `categories` | list[str] | arXiv 分类 | — |
| `comment` | str | `arxiv:comment` 原文 | — |
| `abs_url` | str | abs 页链接 | `meta.source_url` |
| `pdf_url` | str | PDF 直链（缺失时按 ID 兜底拼接） | `download_pdf` |
| `license` | str | `arXiv-non-exclusive` | 注册表 |

### 5.6 `data/index/meta.json`（🚫 不入库，`build_index` 产出）

| 字段 | 类型 | 含义 |
|---|---|---|
| `built_at` | str | 构建时间 |
| `embedder` | str | `bert` / `hashing` |
| `n_papers` / `n_chunks` | int | 规模（实测 bert: 3 / 88） |
| `dim` | int | bert **384**、hashing **512** |
| `backend` | str | `faiss` / `numpy` |
| `index_bytes` | int | 向量字节数（bert 135,168 = 88×384×4；hashing 229,376 = 88×512×4） |
| `embed_seconds` | float | ⚠️ **含模型加载 + 首次 shader 编译**，实测 24.731 s（缺陷 D2） |
| `chunks_per_second` | float | ⚠️ 由上项推导，实测 3.6（真实热态 **120.7**，差 **34×**） |

---

## 6. 可扩展点

### 6.1 已经设计好的接口（扩展时不该动的地方）

| 接口 | 位置 | 怎么用它扩展 | 需要改什么 |
|---|---|---|---|
| `build_embedder(kind, **kwargs)` 工厂 | `embedder.py:175` | 加新编码器只需再加一个 `if kind == "xxx": return XxxEmbedder(**kwargs)`，并实现 `load()`/`encode(texts, kind, batch_size)` | 只改工厂；`agent` 不用动 |
| `--embedder` CLI 参数 | `agent.main` | `choices=["bert","hashing"]` → 加新 kind 即可做 E3 对照 | 加一个 choice |
| `BertEmbedder(model_name=…)` 构造参数 | `embedder.py:87` | 换 `multilingual-e5-base` 只需传参 | ⚠️ 但 `agent` 走的是无参 `build_embedder(kind)`，见 §7 N1 |
| `Library.add/remove/get/ids/load_chunks` | `library.py` | 在库层面增删论文；`remove(purge=True)` 会连目录一起删 | 无需改 |
| `fetcher.load_pdf_bytes()` | `fetcher.py:107` | **所有入库路径的唯一汇合点**：新数据源（ACL Anthology、本地目录、URL 列表）只需拼出 `pdf_bytes + meta` 就能复用整套清洗/分节/切块 | 新写一个 `load_from_xxx` 薄封装 |
| `retrieval.retrieve(k, per_paper_cap, min_papers, mmr_lambda, pool_factor)` | `retrieval.py:30` | 全部检索策略参数都在签名里，做 E1 消融只需在 CLI 透传 | 给 `--k` 之外再暴露其它参数 |
| `VectorStore(backend="auto"/"faiss"/"numpy")` | `vector_store.py` | 换向量后端（chroma/qdrant）只实现 `build/search/size/n_bytes` 四个成员 | 新写一个类 + 在 `agent` 里换实现 |
| `generator.build_messages()` / `QwenGenerator.generate()` | `generator.py` | 换提示模板只动 `SYSTEM_PROMPT`/`_ANSWER_RULES`；换模型只动 `GEN_MODEL`（生效） | 无需改结构 |
| `Metrics`（record/measure/repeat/capture_env/to_csv/to_json） | `timing.py` | 想采算力数据，直接在 `agent.build_index` / `ask` 里 `with m.measure(...)` 包一层 | ⚠️ 目前完全没接线，见 §7 N2 |
| `discovery.parse_atom()` 纯函数 | `discovery.py:62` | 换数据源（OpenAlex/Semantic Scholar）只需实现"响应 JSON → 统一 candidate dict"，下游 `save_candidates`/`load` 全部复用 | 新写一个 parse + 一个 search |
| `--dry-run` 通道 | `agent` + `PaperAgent.dry_run` | 任何 CI/无 GPU 环境都能跑完整检索链路 | 无需改 |

### 6.2 能直接长大的部分

| 能力 | 现状 | 长大成正式项目的路径 |
|---|---|---|
| 论文发现 | 只用 arXiv（免费无 key，但**只有英文**） | 加 OpenAlex 覆盖中文/跨库；`parse_atom` 的纯函数模式可复制 |
| 全文章节结构 | 启发式标题识别 | 换 `pymupdf-layout` / GROBID 做版面分析，`Section` 结构不变 |
| 证据溯源 | 章节 + 页码 + 摘录 | 加 chunk 内字符偏移，做到"逐句可核对" |
| 多论文综合 | 检索层强制覆盖 + prompt 约束 | 加 rerank（cross-encoder）+ 自适应覆盖 |
| 引用校验 | 只展示引用，不校验 | 加"回答句子 → 引用编号"的对齐检查（faithfulness 自动评分） |

### 6.3 需要重写的部分

| 位置 | 为什么必须重写 |
|---|---|
| `PaperAgent._ensure_index()` 的失效判定 | 现在只比对 chunk **总数**；并发/增量场景需要内容指纹（如 `library.json` 的 mtime + sha1） |
| `agent.build_index()` | 全量重建；库到 30 万块（约 1 万篇）时每次 41 分钟，需要增量索引 |
| `retrieval.retrieve()` 的 coverage 阶段 | 无条件强制跨篇 = 已知缺陷 D1，需改成自适应 |
| `generator.generate()` 的线程模型 | `thread.join()` 无超时，模型挂起时进程无法恢复（§7 N7） |
| `Library` 的写入 | 无文件锁，多进程会互相覆盖（§7 N5） |
| `corpus.py` | 生产已不用；若保留"摘要级降级路径"应把它接回 `agent`，否则考虑删除 |

---

## 7. 已知缺陷清单

### 7.1 已知缺陷（云端实测已暴露）

| # | 缺陷 | 位置 | 机理 | 实测影响 |
|---|---|---|---|---|
| **D1** | `min_papers` **无条件强制跨论文**，向 prompt 注入无关证据 | `retrieval.retrieve`（`src/retrieval.py:86-93`），默认值 `agent.DEFAULT_MIN_PAPERS = 2` | 阶段 1 只要已覆盖论文数 < `min_papers` 就继续取，完全不看 Top-1 是否已遥遥领先。1.5B 模型没有"判断证据相关性"的能力，任何无关证据都会被等权使用 | 三次实测：k=6 中文→编造"GPU 显存不足"；k=10 英文→仍编造，且混入 P01 的推理成本；**k=3 英文→证据 `P03×2+P01×1`（干扰 1/3），答案整段转移到"图像生成的局部扭曲与不一致"** |
| **D2** | `build_index` 与 `ask` 的计时把**模型加载算进编码/检索耗时** | `agent.build_index`（`src/agent.py:166-170`）、`agent.ask`（`src/agent.py:225-227`） | `time.perf_counter()` 在 `self.embedder.encode(...)` **之前**启动，而 `self.embedder` 是惰性属性，首次访问要 `load()`（+ 首次前向的 shader 编译） | `index` 报 `3.6 chunks/s`，真实热态 **120.7 chunks/s**（差 **34×**）；`ask` 报 `retrieve_seconds = 4.99 s / 6.68 s`，真实检索几十毫秒。**✅ 已于 `5335004` 修复** |
| **D3** | 双栏 PDF 的**标题与正文首行合并**，导致章节名污染 | `fulltext.is_heading` / `split_sections`（`src/fulltext.py:171-209`、`259-293`） | 逐行启发式无法感知版面：PyMuPDF 按文本流返回，标题行与紧随的正文被拼成一行（`4 Experiments used as the base models to imple-`），`_NUM_HEAD` 命中后整行成为章节名 | P02 出现 3 个名为 `Method` 的章节、以及带正文片段的章节名；溯源可读性下降，但检索/回答功能不受影响 |
| **D4** | 参考文献**仅靠行级启发式**裁剪 | `fulltext.find_references_cut`（`src/fulltext.py:234-256`） | 两条判据：① 行首 `References`/`参考文献`；② 连续 `CITATION_RUN_MIN = 6` 行匹配引用特征。**没有负样本保护**：若正文连续 6 行都含 `(2023)`/`et al.`/`Journal of` 就会被误判为参考文献并截断；反之若参考文献格式特殊（纯 arXiv ID 列表、无年份）则漏裁 | 修复前 P02 泄漏整段 `Journal of Machine Learning Research … Akari Asai …`；修复后裁净，但误裁风险未量化 |

**上表状态**：**D2（计时埋点）已于 commit `5335004` 修复** —— `build_index` / `ask` 现把
`embed_load_seconds` 从 `embed_seconds` / `retrieve_seconds` 中拆出，模型加载不再混入编码与检索耗时。
**D1（自适应 `min_papers`）尚未修复**：`min_papers` 仍是硬参数，只是新增了 CLI 开关
`--min-papers` / `--per-paper-cap` 供人工关闭强制跨论文。
**D3（双栏版面）与 D4（引用格式）未修复**，属能力边界，已在 `docs/platform_notes.md` 记录。
**D1/D3/D4 的实测影响数据见 `docs/experiment.md`。**

### 7.2 我在审查中新发现的问题（8 个）

> 按「触发条件 → 影响 → 建议」写。这些都是**静默错误**（不报错、结果错），比崩溃更危险。

#### N1 · `config.py` 大部分常量**未接线**，改配置无效

> **状态**：✅ 已于 commit `5335004` 修复（大部分）。
> `agent` 现从 `config` 读取 `DATA_DIR` / `RESULTS_DIR` / `GEN_MODEL` / `GEN_DTYPE` /
> `RETRIEVE_K` / `MIN_PAPERS` / `PER_PAPER_CAP`；`embedder` 读 `EMBED_MODEL`；
> `generator` 读 `GEN_MAX_NEW_TOKENS` / `GEN_DO_SAMPLE`（`generator.py:168`）。
> **残留**：`CHUNK_TARGET_TOKENS` / `CHUNK_OVERLAP_TOKENS` 虽被 `agent` 导入，但未传给
> `fetcher.load_from_candidate` / `add_local_pdf`（二者仍用字面量 `384` / `48`；
> 恰与 config 默认值相同，故当前行为一致，但改 config 仍不会生效）。

- **触发条件**：任何人按 `config.py` 的注释去改 `EMBED_MODEL`、`CHUNK_TARGET_TOKENS`、`GEN_MAX_NEW_TOKENS`、`TOPK` 等"消融参数"。
- **影响**：**改了完全没效果**。`BertEmbedder.__init__` 自带默认值 `"intfloat/multilingual-e5-small"`，`QwenGenerator.__init__` 自带 `max_new_tokens=256 / do_sample=False`，`fetcher.load_pdf_bytes` 自带 `target_tokens=384 / overlap_tokens=48`，`agent` 自带 `DEFAULT_K=6 / batch_size=16`。18 个常量中只有 `DATA_DIR`、`GEN_MODEL`、`GEN_DTYPE` 真正生效（区分大小写核对）。这会让 E1/E2/E3 消融**做出错误的实验记录**。
- **建议**：模块默认参数改为 `None`，在 `load()`/调用处 `from config import X` 兜底；或干脆删掉未接线的常量。

#### N2 · `timing.Metrics` 是**死代码**，`results/timing.csv` 永远不会生成

> **状态**：✅ 已于 commit `5335004` 修复。
> `agent.build_index` 写 `results/timing.csv` + `results/run_index.json`；
> `agent.ask` 写 `results/timing.csv` + `results/run_ask.json`。
> 同时把 `embed_load_seconds` 从 `embed_seconds` 中拆出（一并修复了 D2 的计时污染）。

- **触发条件**：运行任何生产命令（`search`/`load`/`index`/`ask`）。
- **影响**：`src/timing.py` 整套计时设施（`record`/`measure`/`repeat`/`capture_env`/`to_csv`/`to_json`）**只被 `test_batch2.py` 调用**。而 `docs/experiment.md` §5 明确要求"填入 `results/timing.csv`"、`docs/cloud_runbook.md` 的结果回传也提到 `results/timing.csv` —— **这个文件从来没有被生产过**。算力数据实际上靠临时脚本手采。
- **建议**：在 `agent.build_index` / `ask` / `load` 里注入 `Metrics`，或明确把 `timing.py` 标为"仅供测试/未来使用"。

#### N3 · 索引失效判定只看 **chunk 总数**，替换论文时会静默用旧向量

> **状态**：✅ 已于 commit `5335004` 修复。
> 新增 `agent._chunks_fingerprint()`（sha1 摘要），`_ensure_index()` 改为比对**内容指纹**而非行数
> （`src/agent.py:251`、`329`），替换论文时不再静默复用旧向量。

- **触发条件**：对**已存在的 `paper_id`** 重新 `load`（例如重跑 `load 1`，或 `add --id P01` 覆盖），且新旧 chunk 数**恰好相同**。
- **影响**：`_ensure_index()` 判断 `len(index_chunks) == len(library.load_chunks())` 成立 → 不重建 → **检索用的是旧文本的向量，而引用来源（chunk 元数据）已经换新**，答案与证据错位。实测 P02 修复清洗规则后 chunk 从 48 变 30 才触发重建；若两次都是 30 则不会重建。
- **建议**：比对内容指纹（`library.json` 的 `updated_at` 之和、或 chunks.jsonl 的 sha1），而不是行数。

#### N4 · `corpus.py` 在生产代码中**完全未被引用**

> **状态**：**未修复，已记录**。`corpus.py` 被有意保留为「摘要级降级路径 + 测试夹具」，
> 但生产链路（`agent` / `fetcher` / `fulltext`）仍不引用它，
> 两套 chunk schema（`corpus.build_chunks` 的 `P01#0` 无 `section`/`page` vs 生产的 `P01#s2c0`）
> 并存的风险仍在。

- **触发条件**：阅读/维护时以为 `corpus.load_abstracts` / `build_chunks` 是主链路。
- **影响**：`agent` / `fetcher` / `fulltext` 没有任何一个 import `corpus`；`build_chunks`、`load_abstracts`、`load_queries`、`parse_paper_id`、`paper_index` 只在 `tests/` 里出现。同时 `corpus.build_chunks` 产出的 chunk schema（`chunk_id="P01#0"`、无 `section`/`page`）与生产 schema **不一致** —— 两个 schema 并存是维护陷阱。
- **建议**：要么把"摘要级降级路径"接回 `agent`（例如 `--index-from abstracts`），要么标注 `corpus.py` 为测试专用。

#### N5 · `Library.save()` 的 tmp 文件名**固定**且**无文件锁**

> **状态**：**未修复，已记录**。`tmp` 名仍恒定、无文件锁；
> 单人单进程的课程 demo 场景未触发，但多进程并行 `load` 会丢注册表记录并留下孤儿目录。

- **触发条件**：两个进程同时操作同一 `data/library/`（如并行 `load` 两批论文，或 Jupyter 里两个 kernel）。
- **影响**：`self.registry_path.with_suffix(".json.tmp")` 对同一路径恒定 → 两进程写同一个 tmp 文件再 `replace()`，后写者覆盖前写者 → **注册表丢失记录**；更糟的是 `add()` 已经建了目录、`save_pdf` 已经落了 PDF，于是产生"孤儿目录"（`load_chunks()` 只遍历 `ids()`，孤儿目录永久占盘且不可见）。另外 `load_pdf_bytes` 是先 `save_pdf` 再 `extract_pages`，若抽取抛异常，同样留下孤儿 PDF。
- **建议**：tmp 名加 `os.getpid()`；或用 `filelock`；`load_pdf_bytes` 失败时清理已写文件。

#### N6 · `agent.load()` 的重复检测对**手工添加的论文无效**

> **状态**：**未修复，已记录**。判重仍基于 `arxiv_id`，
> 而 `add_local_pdf` 写入的 `arxiv_id` 恒为 `None`，同一篇论文仍可能以 `U01` 与 `P04` 双编号入库。

- **触发条件**：先 `agent.py add paper.pdf`（`add_local_pdf` → `arxiv_id` 恒为 `None`），之后又 `search` + `load` 到同一篇 arXiv 论文。
- **影响**：`known = {p.get("arxiv_id") for p in library.papers.values()}` 里含 `None`，与被加载候选的 `arxiv_id`（如 `"2504.19754"`）不等 → 判定为"新论文" → **同一篇论文以 `U01` 和 `P04` 两个编号入库**，检索时同一段内容出现两次，占用本已紧张的 k 个证据位。
- **建议**：用 `pdf_sha1` 做重复检测（PDF 字节级唯一），或把 `arxiv_id` 也写进 `add_local` 的 meta。

#### N7 · `QwenGenerator.generate()` 流式路径的 `thread.join()` **无超时**

> **状态**：✅ 已于 commit `5335004` 修复。
> 新增 `generator.STREAM_JOIN_TIMEOUT_S = 600`，`thread.join(timeout=STREAM_JOIN_TIMEOUT_S)`，
> 超时后抛出明确错误而不是永久阻塞（`src/generator.py:280-285`）。

- **触发条件**：`model.generate` 在 GPU 上挂起（OOM 后驱动卡死、kernel 死锁）。
- **影响**：主线程在 `for piece in streamer` 或 `thread.join()` 上**永久阻塞**。在 60 分钟限时实例里这意味着会话报废且无错误信息（子线程异常靠 `errors` dict 回传，但只有 `join()` 返回时才会被检查）。这是本项目唯一"能挂死进程"的路径。
- **建议**：`thread.join(timeout=...)` + 超时后 `raise`；或给 `generate` 加 `max_wall_seconds`。

#### N8 · `is_table_noise()` 对**中文表格**无效

> **状态**：**未修复，已记录**。`line.split()` 按空白分词，中文表格行 token 数不足 `min_tokens=6`
> 会直接返回 `False`。触发条件是"中文论文的表格"——本轮云端入库的 3 篇均为英文，
> 该路径未被实测覆盖，因此风险保留。

- **触发条件**：处理中文论文的表格（无空格分词）。
- **影响**：`line.split()` 按空白分词，中文表格行 `方法 参数 准确率 召回率` 只有 4 个 token，未达 `min_tokens=6` → 直接返回 `False` → **中文表格整行进入正文**，污染嵌入。英文表格（`PixArt-α 0.6B 74.97 …`）能被过滤，中文不能 —— 这是语料语种导致的非对称失效。
- **建议**：对 CJK 行改用"数字字符占比"而非"数值型词占比"；或引入 `min_chars` 判据。

> 补充观察（不算缺陷，但值得知道）：`retrieve()` 返回的相似度在 e5-small 上区分度偏低 —— 中文查询 6 条证据落在 `0.799–0.820`（跨度 0.021），英文查询 `0.806–0.860`（跨度 0.054）。排序有效但脆弱，这是 384 维小模型的能力边界，不是代码 bug。

### 7.3 修复优先级建议

| 优先级 | 缺陷 | 理由 | 工作量 | 状态 |
|---|---|---|---|---|
| **P0** | D1（自适应 min_papers） | 直接消除最主要错误源，实测影响答案正确性 | ~30 行 | ⏳ 未修复（已提供 `--min-papers` 人工规避） |
| **P0** | D2（计时埋点） | 数据要进报告，错的数据比没有更糟 | ~10 行 | ✅ `5335004` 已修 |
| **P1** | N3（索引指纹） | 静默错误，排查成本高 | ~15 行 | ✅ `5335004` 已修 |
| **P1** | N1（config 接线） | 否则消融实验全部无效 | ~30 行 | ✅ `5335004` 已修（`CHUNK_*` 两项残留） |
| **P1** | N2（Metrics 接线） | 打通"实测数据 → 报告表格" | ~40 行 | ✅ `5335004` 已修 |
| **P2** | N6（sha1 去重）、N5（文件锁）、N7（超时） | 健壮性问题，单人单进程场景暂不触发 | 各 ~10–20 行 | N7 ✅ 已修；N5/N6 ⏳ 未修复 |
| **P3** | D3（版面分析）、D4（引用格式）、N8（中文表格）、N4（corpus 双 schema） | 影响质量但不影响可用性 | 大 | ⏳ 未修复 |

> 剩余未修复项均已记录触发条件与影响，其中 **D1 是对答案正确性影响最大的一项**。

---

## 8. 文档与代码的偏差

> 逐条对比 `README.md`、`docs/cloud_runbook.md`、`docs/compute_plan.md`、`docs/experiment.md` 与代码现状。

| # | 文档位置 | 文档说法 | 代码/实测实际 | 影响 |
|---|---|---|---|---|
| 1 | `README.md` 依赖表 | `torch` / `transformers` **由 AMD 平台镜像提供** | 云端镜像**只有 torch**（2.9.1+rocm7.13.0），`transformers`/`tokenizers`/`huggingface_hub`/faiss/pymupdf/pypdf **全部缺失**，必须自行安装 | ✅ **已同步**（README 依赖表已改为「预装 / 必须装」两栏，明确标注） |
| 2 | `README.md` 快速开始 | `pip install --only-binary=:all: faiss-cpu pymupdf` | 缺 `transformers` | ✅ **已同步**（改为 `python3 -m pip install --user --only-binary=:all: -r requirements.txt`） |
| 3 | `README.md` 命令示例 | 全部写 `python src/agent.py …` | 云端镜像**没有 `python` 命令**，只有 `python3`（`/usr/bin/python3`，Python 3.12.3） | ✅ **已同步**（README 与 runbook 全部改为 `python3`） |
| 4 | `README.md` 当前状态表 | "云端预演与算力数据 ⏳ 待执行" | 已执行：`results/preflight.json` 存在，3 篇论文已入库 | ✅ **已同步**（改为「已在 AMD AUP 云端完成」并附实测环境） |
| 5 | `README.md` 当前状态表 | "本地测试（**4 套**，无 torch 依赖）" | 实际 **5 套**，其中 `test_deep_learning.py` **需要 torch + transformers** | ✅ **已同步**（README 改为「5 套，前 4 套只需 numpy」） |
| 6 | `README.md` 测试小节 | "**5 套测试、223 项断言**全部通过" | 实测 **226 项**（35+41+66+50+34） | ✅ **已同步**（README 已改为 226） |
| 7 | `README.md` 目录结构 | 只列 `data/`、`src/`、`tests/`、`.gitignore`、`.gitattributes` | 实际还有 `scripts/`、`docs/`、`requirements.txt`、`results/` | ✅ **已同步**（已补全并标注各目录职责） |
| 8 | `README.md` | 未提及 `--embedder hashing` / `--dry-run` 两个关键降级通道 | 二者是"无模型验证"的核心 | ✅ **已同步**（新增「诊断与降级通道」表，含 `--k` / `--min-papers` / `--per-paper-cap`） |
| 9 | `docs/cloud_runbook.md` 第 3 步 | "diff 里**只应出现** faiss-cpu / pymupdf / pypdf" | 实测一次安装引入 18 个包：`transformers`、`tokenizers`、`huggingface_hub`、`pymupdf-layout`、`pymupdf4llm`、`onnxruntime`、`rich`、`typer`、`tabulate`、`protobuf`、`flatbuffers`、`regex`、`markdown-it-py`、`mdurl`、`shellingham`、`annotated-doc` | ✅ **已同步**（runbook 已列出 18 个包的完整清单并注明"这是正常现象"） |
| 10 | `docs/cloud_runbook.md` 第 3 步 | "若出现 **torch** 或 transformers，立即停止" | 这条对 **transformers** 已经过时——`requirements.txt` 现在**必须**装 transformers；只需守住 **torch** 不变 | ✅ **已同步**（改为"唯一需要守住的是 `diff` 里不能出现 `torch==`"） |
| 11 | `docs/cloud_runbook.md` 第 1/4/5/6 步 | 全部用 `python` | 应为 `python3` | ✅ **已同步** |
| 12 | `docs/cloud_runbook.md` 故障表 | "`TypeError: ... 'torch_dtype'` → **改代码**" | 代码已实现 `_from_pretrained()` 双路径（`embedder.py:34`），实测 transformers 5.22.1 只打 deprecation 警告、不报错 | ✅ **已同步**（故障表已改为「代码已兼容，无需改代码」） |
| 13 | `docs/compute_plan.md` §二、§七 | 18 处数据占位符 | 实测数据已齐：带宽 **213.2 GB/s**、bf16 **30.0 TFLOP/s**、fp32 3.2、解码上限 **69.2 tok/s**、实测 **19.82–26.17 tok/s**、嵌入吞吐 **120.7 chunks/s**、设备 Radeon 8060S / 20 CU / 64.0 GB | ✅ **已同步**（全部回填实测值） |
| 14 | `docs/compute_plan.md` §一 符号表 | `N`（chunk 总数）"≈ 每篇 25–40" | 实测 3 篇 = 88 块，即 **28–30 / 篇** ✅ 与区间一致 | 🟢 一致 |
| 15 | `docs/compute_plan.md` §四 | 带宽按 150 / 200 / 256 GB/s 三档估算 | 实测 **213.2 GB/s** | ✅ **已同步**（保留三档作为理论对照，并在表下补注「本机实测 213.2 GB/s，对应 1.5B 上限 69.2 tok/s」） |
| 16 | `docs/compute_plan.md` §四 | 7B ≈ 11–18 tok/s、14B ≈ 5.4–9.1 tok/s | 用实测带宽算：7B = **15.2 tok/s**、14B = **7.6 tok/s** | ✅ **已同步**（compute_plan 与 README 均已用实测口径） |
| 17 | `docs/experiment.md` 全篇 | E1–E4 四组"标准消融" | 云端实际做的是**中/英 × k=6/10/3 三组对照**，暴露的是 D1（干扰项）而非文档假设的 E1–E4 | ✅ **已同步**（整篇重写为实际做过的四组实验 + 复现命令 + 附录记录"做不出来的实验及原因"） |
| 18 | `docs/experiment.md` E3 表 | 列出 `sentence-transformers/all-MiniLM-L6-v2` 作为对照 | 项目**故意不装** sentence-transformers；`--embedder` 只有 `bert`/`hashing` 两个取值，**无法切换嵌入模型** | ✅ **已同步**（E3 改为「字面匹配 vs 多语语义」编码器对照，可复现） |
| 19 | `docs/experiment.md` E2 | "修改 `src/config.py` 的 `GEN_DTYPE` 后重跑" | `GEN_DTYPE` **确实生效**（agent 读取），但 CLI 未暴露 `--dtype`，只能改代码/改 config | ⏳ **未执行**（本轮未做 dtype 三档生成对照；`--dtype` 仍未暴露，列在「未执行的实验」附录） |
| 20 | `docs/experiment.md` E4 | "新增一个 `--no-context` 模式" | 代码里**不存在**该模式，CLI 只接受 `search/load/list/candidates/index/add/remove/ask` + `--data-dir/--embedder/--dry-run/--k/--from/--limit/--id` | ✅ **已同步**（E4 改为「证据干扰剂量-反应」对照，用现有 `--k` / `--min-papers` 即可复现） |
| 21 | `docs/experiment.md` §5 | "填入 `results/timing.csv`" | 该文件**从未被生成**（缺陷 N2：`Metrics` 未接线） | ✅ **已同步**（N2 已在 `5335004` 修复，`timing.csv` 现由 `index`/`ask` 生成；本轮云端实测数据已回填进 §5 表） |
| 22 | `docs/experiment.md` §0 | 9 项数据占位符的算力基线 | 已从 `results/preflight.json` 全部回填 | ✅ **已同步** |
| 23 | `src/retrieval.py` docstring | Returns 里写含 `mmr_score` | 实际 hit 里**没有** `mmr_score` 字段 | 🟡 实现与注释不一致 |
| 24 | `src/library.py` docstring | "正文由 `fetch_papers.py` 从 arXiv/ACL 重建" | 仓库里**没有** `fetch_papers.py`；实际重建入口是 `python3 src/agent.py load …`（内部 `fetcher.load_from_candidate`） | 🟡 文件名不存在 |
| 25 | `src/config.py` docstring | "所有可调参数集中在顶部，做消融实验只需改这里" | 18 个常量只有 3 个接线（缺陷 N1） | 🔴 注释与事实相反 |
| 26 | `docs/platform_notes.md` §二④ | 参考文献裁剪"已在 `fulltext.split_sections` 按 References 截断" | 实现已演进为 `find_references_cut()`（两条判据 + 引用密度兜底），`split_sections` 只是调用方 | ✅ **已同步**（已改为 `fulltext.find_references_cut` 并说明两条判据） |
| 27 | `docs/platform_notes.md` §二⑤ | 6 项未实测的观察项 | 已回填（首次 kernel 编译 ≈19 s、Qwen 下载 4 分 18 秒、60 分钟内可完成全流程等），未采集项明确标注「未采集」 | ✅ **已同步**（§⑤ 表已填，并新增 ⑥–⑪ 共 6 条真实摩擦点） |

**按严重度汇总（本轮回填后）**：27 条中 **22 条已同步修正**（#1–#13、#15–#18、#20–#22、#26、#27），
**#14 复核为「一致」**，**仍有 4 条需代码改动**：
#19（`--dtype` 未暴露，E2 的 dtype 生成对照本轮未执行）、#23（`retrieval.py` 注释提到不存在的 `mmr_score`）、
#24（`library.py` 注释提到不存在的 `fetch_papers.py`）、#25（`config.py` 注释与 N1 残留不符）。
其中 **#1 #2 是最容易踩的一条**，已在 `README.md` 与 `requirements.txt` 双处修正。

**本次云端数据回填已同步的条目**：✅ #1–#13、#15–#22、#26、#27 已随 `README.md` /
`docs/compute_plan.md` / `docs/experiment.md` / `docs/platform_notes.md` / `docs/cloud_runbook.md`
的更新一并修正；#14 复核后确认「一致」，无需改动。
**仍未处理**：#23（`retrieval.py` docstring 提到不存在的 `mmr_score`）、#24（`library.py` docstring
提到不存在的 `fetch_papers.py`）、#25（`config.py` docstring 与 N1 残留）——这三条属源码注释层面，
本次只改文档、未动代码。

---

## 9. 核对记录

### 9.1 静态检查（AST）

执行环境：`C:\Users\dzxhh\.conda\envs\dl-env\python.exe`（Python 3.11.18）。

```
13 个模块全部通过 ast.parse（无语法错误），顶层符号枚举如下：

agent.py       funcs: _pick_candidates, _print_papers, main
               class AgentError; class PaperAgent(search, last_candidates, load, add_local,
                 remove_paper, list_papers, build_index, ask, embedder, generator, _ensure_index)
chunker.py     funcs: merge_cjk_spaces, normalize_text, estimate_tokens, split_sentences,
                 _join_sentences, _hard_split, _overlap_tail, chunk_text
config.py      funcs: -（仅模块级常量）
corpus.py      funcs: load_abstracts, paper_index, _strip_comments, load_queries,
                 _iter_blocks, _coerce, parse_paper_id, build_chunks
discovery.py   funcs: make_ssl_context, build_search_query, parse_atom, search_arxiv,
                 save_candidates, load_candidates, latest_candidates, format_candidate_list
embedder.py    funcs: l2_normalize, _from_pretrained, hashing_encode, build_embedder
               class HashingEmbedder(load, encode); class BertEmbedder(load, encode, _prepare)
fetcher.py     funcs: download_pdf, extract_pages, next_paper_id, load_pdf_bytes,
                 load_from_candidate, add_local_pdf; class FetcherError
fulltext.py    funcs: _numericish, is_table_noise, _edge_key, clean_pages, is_heading,
                 is_references_heading, find_references_cut, split_sections,
                 chunks_from_sections, detect_lang, parse_paper
               class Block; class Section(text, to_dict)
generator.py   funcs: _hit_label, build_context, build_messages, build_citations,
                 format_citations, fallback_prompt
               class QwenGenerator(load, render, generate, answer, _bytes_per_param)
library.py     funcs: -; class Library(save, papers, ids, get, paper_dir, stats, add, remove,
                 save_pdf, pdf_path, save_fulltext, save_sections, save_chunks,
                 load_chunks, load_sections, is_complete)
retrieval.py   funcs: _cosine, retrieve, group_by_paper, format_evidence_table, coverage
timing.py      funcs: -; class Metrics(record, set_meta, measure, repeat, capture_env,
                 peak_gpu_mb, summary, to_csv, to_json, print_table)
vector_store.py funcs: l2_normalize; class VectorStore(build, search, size, n_bytes,
                 describe, save_vectors, from_file)
```

本文档引用的**所有函数名/类名/字段名**均出自上面这份枚举或对应源文件，无凭空构造。

### 9.2 行数核对

| 模块 | 行数 | 模块 | 行数 |
|---|---|---|---|
| `agent.py` | 406 | `fulltext.py` | 387 |
| `generator.py` | 307 | `fetcher.py` | 206 |
| `library.py` | 195 | `embedder.py` | 182 |
| `chunker.py` | 180 | `discovery.py` | 178 |
| `corpus.py` | 167 | `retrieval.py` | 166 |
| `vector_store.py` | 126 | `timing.py` | 127 |
| `config.py` | 47 | **小计** | **2,674** |

测试：`test_batch1` 264 / `test_batch2` 207 / `test_phase_a` 273 / `test_phase_c` 274 / `test_deep_learning` 332 = **1,350 行**。

### 9.3 测试实跑核对（本次文档编写时重新执行）

```
tests/test_batch1.py           PASS= 35  FAIL=0
tests/test_batch2.py           PASS= 41  FAIL=0
tests/test_phase_a.py          PASS= 66  FAIL=0
tests/test_phase_c.py          PASS= 50  FAIL=0
tests/test_deep_learning.py    PASS= 34  FAIL=0
合计 PASS=226  FAIL=0
test_* 函数总数 = 25（5+6+6+5+3）
```

### 9.4 引用核查（区分大小写）

| 核查项 | 方法 | 结果 |
|---|---|---|
| config 18 个常量的生产引用 | `Select-String -CaseSensitive` 扫 `src/`+`scripts/`（排除 `config.py`） | 仅 `DATA_DIR`(3)、`GEN_MODEL`(2)、`GEN_DTYPE`(5) 非零，其余 **15 个为 0** → 支撑 §2 与 §7 N1 |
| `timing.Metrics` 的调用方 | 扫 `src/`+`scripts/`+`tests/` | 只有 `test_batch2.py` → 支撑 §7 N2 |
| `corpus` 的 helper 调用方 | 扫 `src/`+`scripts/` | 全部为 0（仅 `tests/` 使用）→ 支撑 §7 N4 |
| 数据结构字段 | 用 Python 读 `library.json`、`candidates/*.json`、`preflight.json`、`chunks` schema 后逐字段列表 | 与 §5 表一致；`preflight.json` 实测 `items=28`（25 PASS + 1 WARN + 2 INFO） |

> 注：首次用不带 `-CaseSensitive` 的 `Select-String` 时，`embed_model`（字典键）误匹配了 `EMBED_MODEL`，导致误判"已接线"。已改用区分大小写重跑，结论以 9.4 为准 —— 这也是本文档强调"以代码为准"的一个实例。

### 9.5 实测数据出处

| 数据 | 出处 |
|---|---|
| 带宽 213.2 GB/s、bf16 30.0 TFLOP/s、fp32 3.2、fp16 31.9、解码上限 69.2、peak 570 MB、设备 20 CU / 64.0 GB | `results/preflight.json` → `_torch_info` |
| transformers 5.22.1、faiss 1.15.1、pymupdf 2.0、numpy 2.4.6、certifi 2026.07.22、hf_hub 2.2.0 | `results/preflight.json` → `_deps` |
| 3 篇 / 88 块 / 18-16-30、17-12-30、15-13-28 | `data/library/library.json` |
| `prompt_tokens` 1790 / 2663 / 1046、`ttft_s` 0.855 / 1.365 / 0.500、`tok_per_s` 22.48 / 19.82 / 26.17 | 云端 `agent.py ask` 实测输出 |
| 相似度 0.799–0.820（zh k=6）、0.806–0.860（en k=10）、0.10–0.12（hashing） | 云端 `agent.py ask --dry-run` 实测输出 |
| 嵌入热态 120.7 chunks/s、模型加载 5.10 s | 云端 warm-benchmark 脚本实测输出 |
| 索引 `index_bytes` 135,168（bert 88×384×4）、229,376（hashing 88×512×4） | `agent.py index` 实测输出 |

---

*文档版本：与 commit `c40ad55` 及之后的 `fulltext.py` 清洗修复同步。*
