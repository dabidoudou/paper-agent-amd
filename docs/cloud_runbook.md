# AMD AUP Learning Cloud 运行手册

面向 60 分钟实例的操作手册。核心原则：**先用零依赖路径验证管道，再逐层引入模型**，
这样任何失败都能立刻定位是"管道问题"还是"模型/GPU 问题"。

> ⚠️ **云端镜像没有 `python` 命令**，只有 `python3`（`which python` 无输出）。
> 本文所有命令统一用 `python3` / `python3 -m pip`，照抄即可。

---

## 0. 上云前的三件事

### ① 确认代码已推送

```powershell
# 本地（Windows）
git push
git log --oneline -3
```

### ② 确认持久化目录（决定后面要不要重下 3.3GB 模型）

实测结论：**`/home/jovyan` 是持久化目录**（上一会话的目录在下一个实例中仍然存在）。
仍建议做一次探针确认：

```bash
df -h /home/jovyan
echo "persist-test $(date)" > ~/persist_test.txt
cat ~/persist_test.txt
# 关掉实例 → 重新开一个 → 再执行：
cat ~/persist_test.txt   # 还在 = 该目录持久
```

### ③ 设定环境变量（每个新 shell 都要重新执行）

```bash
export HF_HOME=/home/jovyan/hf_cache
export HUGGINGFACE_HUB_CACHE=/home/jovyan/hf_cache/hub
export PIP_CACHE_DIR=/home/jovyan/pip_cache
mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$PIP_CACHE_DIR"

# 确认缓存位置（不要用 du 猜，见「故障排查」最后两行）
python3 -c "from huggingface_hub import constants as c; print('HF_HUB_CACHE =', c.HF_HUB_CACHE)"

# 先存环境基线，出事能回滚
python3 -m pip list --format=freeze > ~/env_before.txt
python3 -c "import torch;print('torch',torch.__version__,'hip',torch.version.hip,'cuda',torch.cuda.is_available())"
```

> 把上面那行 `torch ...` 的输出**复制到记事本**。万一 torch 被 pip 换掉，这就是恢复依据。
> 实测基线：`torch 2.9.1+rocm7.13.0  hip 7.13.99004-3309c6114a  cuda True`。

---

## 1. 六步验收阶梯

### 第 1 步：clone + 零依赖空跑（约 1 分钟）

```bash
git clone https://github.com/dabidoudou/paper-agent-amd.git
cd paper-agent-amd
python3 src/agent.py --dry-run list
```

预期：程序提示「论文库为空。先运行：… `search "关键词"`」
（提示文案里的命令名是 `agent.py` 内置字符串，实际执行请用 `python3`）

失败则说明 Python 或仓库有问题，**不要往下走**。

### 第 2 步：预检（约 2 分钟）

```bash
python3 scripts/01_preflight_amd.py
```

重点看五项：
- `真实矩阵乘` fp32 / bf16 / fp16 是否都 PASS（**只看 `is_available()` 不算数**）
- `相对误差` 是否在预算内 → 决定 `GEN_DTYPE`
- `带宽实测` 与 `解码速度上限` → 写进报告的算力数据
- `transformers 认识 Qwen2 架构` 是否 PASS
- `13 个项目模块可导入`

实测基线：fp32 3.2 / bf16 30.0 / fp16 31.9 TFLOP/s，带宽 **213.2 GB/s**，1.5B 上限 **69.2 tok/s**。

> 若 `带宽实测完成` 只显示 PASS 而没有 GB/s 数字，用下面的命令从 JSON 取全部原始数值：
>
> ```bash
> python3 -c "
> import json
> d = json.load(open('results/preflight.json', encoding='utf-8'))
> info = json.loads([i['detail'] for i in d['items'] if i['name']=='_torch_info'][0])
> for k in ['matmul_float32_tflops','matmul_bfloat16_tflops','matmul_float16_tflops',
>           'mem_bandwidth_gbs','decode_ceiling_tok_s_1p5b','peak_alloc_mb']:
>     print('%-32s %s' % (k, info[k]))
> "
> ```

### 第 3 步：装依赖（约 2 分钟）

```bash
# 注意：必须加 --user（系统 dist-packages 不可写）
python3 -m pip install --user --only-binary=:all: -r requirements.txt

python3 -m pip list --format=freeze > ~/env_after.txt
diff ~/env_before.txt ~/env_after.txt || true
```

**这次安装会引入约 18 个包**（`transformers`、`tokenizers`、`huggingface_hub`、`pymupdf`、
`pymupdf-layout`、`pymupdf4llm`、`onnxruntime`、`faiss-cpu`、`pypdf`、`rich`、`typer`、
`tabulate`、`protobuf`、`flatbuffers`、`regex`、`markdown-it-py`、`mdurl`、`shellingham`、
`annotated-doc`），这是**正常现象**，不要误判为异常。

**唯一需要守住的是一条：`diff` 里不能出现 `torch==`**。
`transformers` 出现在 diff 里是**必须的**（镜像本来就没装它）。
若出现 `torch` 被改动的行，立即停止并按下面「torch 恢复」处理。

### 第 4 步：检索 + 入库（约 5 分钟）

```bash
python3 src/agent.py search "tree structured chunking retrieval augmented generation" --limit 8
python3 src/agent.py --dry-run load 1 2 3
python3 src/agent.py list
```

预期每篇显示 `xx 页 / yy 章 / zz 块`。实测基线（3 篇）：

```
P01  18 页 / 16 章 / 30 块
P02  17 页 / 12 章 / 30 块
P03  15 页 / 13 章 / 28 块     共 3 篇 / 88 块
```

- **页数 = 1** → PDF 抽取失败（可能是扫描版，或 pymupdf 没装上）
- **章节数 = 1** → 章节标题没识别出来；功能正常，只是溯源粒度变粗。把这批 PDF 留下来调 `is_heading`
- **章节名带正文片段**（如 `4 Experiments used as the base models to imple-`）→ 双栏 PDF 的
  标题与正文被 PyMuPDF 合并，已知缺陷 D3，不影响检索

### 第 5 步：免模型建索引（约 1 分钟，不碰 GPU）

```bash
python3 src/agent.py --embedder hashing index
```

预期 `n_chunks` 几十到几百、`dim=512`、`backend=faiss`。

这一步验证了「切块 → 向量 → 建索引 → 落盘 → 加载」整条链路，**完全不依赖 torch**。
再跑一次 dry-run 提问，可在没有任何模型的情况下看到检索结果与完整 prompt：

```bash
python3 src/agent.py --embedder hashing --dry-run ask "固定文本长度分块会带来什么问题？" --k 6
```

> 注意：`hashing` 编码器只有字面重合能力，**跨语言检索会失效**（实测相似度 0.10–0.12，
> 属噪声水平）。它的用途是管道自检，不是效果评估。

### 第 6 步：真模型建索引 + 问答（约 10 分钟，含下载）

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # 模型已下好时必加，能省掉每次数秒的 HEAD 请求

# 6a 嵌入模型（约 470MB，43 个文件）
python3 src/agent.py --embedder bert index

# 6b 生成模型（约 3.08GB，10 个文件）
python3 src/agent.py ask "固定文本长度分块会带来什么问题？有哪些改进方案？" --k 6
```

实测基线：6a 热态 **120.7 块/s**（88 块 0.73 s），冷启动 **24.731 s**（含首次 shader 编译）；
6b 的 TTFT **0.855 s**、解码 **22.48 tok/s**。

**6c 关键对照实验（务必跑，报告里最有价值的一组）**：

```bash
# 关闭"强制跨论文"：问题只涉及一篇时避免注入无关证据
python3 src/agent.py ask "What problems does fixed-length chunking cause in RAG?" --k 3 --min-papers 1

# 默认（强制覆盖 2 篇）：对比看答案是否被干扰项带偏
python3 src/agent.py ask "What problems does fixed-length chunking cause in RAG?" --k 3 --min-papers 2

# 中文 vs 英文（跨语言检索退化）
python3 src/agent.py ask "固定文本长度分块会带来什么问题？" --k 6
python3 src/agent.py ask "What problems does fixed-length chunking cause in RAG?" --k 10
```

实测结论：中文提问使目标论文从 **Top-1 跌至 Top-3**；干扰证据占比 33%–67% 时，
1.5B 模型的答案会编造（"GPU 显存不足"）甚至整体转移到干扰论文主题（图像生成质量）。
详见 `docs/experiment.md` §3、§4。

---

## 2. 截图清单（报告与 README 都用得上）

| 序号 | 内容 | 怎么来 | 实测值 |
|---|---|---|---|
| 01 | 平台实例规格页 | 平台控制台截图 | — |
| 02 | GPU 设备信息 | `python3 -c "import torch;p=torch.cuda.get_device_properties(0);print(torch.cuda.get_device_name(0),p.total_memory//1024**3,'GB',p.multi_processor_count,'CU')"` | Radeon 8060S / 64 GB / 20 CU |
| 03 | 预检报告（矩阵乘 + 带宽） | `python3 scripts/01_preflight_amd.py` 的 §3–§5 | 3.2 / 30.0 / 31.9 TFLOP/s，213.2 GB/s |
| 04 | 关键词检索候选列表 | `agent.py search` 输出 | 8 条候选 |
| 05 | 入库结果（页/章/块数） | `agent.py load` + `agent.py list` | 18·17·15 页 / 88 块 |
| 06 | 检索命中 + 证据表 | `agent.py ask` 前半段 | 6–9 条，覆盖 3 篇 |
| 07 | 最终回答（带 [1][2] 引用） | `agent.py ask` 后半段 | 22.48 tok/s |
| 08 | 消融/对照结果 | 见 `docs/experiment.md` | 见 §1/§3/§4 |

---

## 3. 故障排查

| 症状 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'transformers'` | **镜像本来就没装**（只预装 torch/numpy/requests/safetensors），不是装错了 | `python3 -m pip install --user --only-binary=:all: transformers` |
| `torch.cuda.is_available()` 变 False | torch 被换成 CUDA/CPU 轮子 | 按下面「torch 恢复」处理 |
| `python3 -m pip install` 报 `Permission denied` | 系统 `dist-packages` 不可写 | 加 `--user`（装到 `~/.local`，在持久盘上） |
| 模型下载卡住 | 直连 HF 不稳 | `export HF_ENDPOINT=https://hf-mirror.com` |
| `CERTIFICATE_VERIFY_FAILED` | CA 路径不可用 | `python3 -m pip install --user certifi`（`discovery.py` 会自动用它） |
| `du: cannot access '~/.cache/huggingface'` | 真实缓存在 `hub/` 子目录，且不同 shell 的 `HF_HOME` 可能不同 | 用 `python3 -c "from huggingface_hub import constants as c; print(c.HF_HUB_CACHE)"` 与 `try_to_load_from_cache()` 判定，**不要用 `du` 猜** |
| `DOWNLOAD_DONE` 已打印但找不到模型 | 下载进程与查找进程的 `HF_HOME` 不一致 | 在同一条命令里 `HF_HOME=... python3 -c "..."`，前台跑 |
| `TypeError: ... 'torch_dtype'` | 老版 transformers 参数名差异 | 代码已实现 `_from_pretrained()` 双路径兼容（`embedder.py`），transformers 5.22.1 实测只打 deprecation 警告、不报错 |
| `ImportError: libgomp.so.1` | faiss 缺 OpenMP | `sudo apt-get install -y libgomp1` |
| `CondaToSPermissionError: ... repo.anaconda.com` | 新版 conda 写 ToS 缓存失败 | 改用 conda-forge（`--override-channels -c conda-forge`），或全部走 pip |
| 抽取结果只有 1 页 | 扫描版 PDF | 换论文，或手工 `agent.py add` 一个文本版 |
| 回答里出现编造内容 | 干扰证据过多 / 拒答指令未生效 | **先降 `--min-papers 1` 减少无关证据**，再考虑降 `--k` |
| 检索全是同一篇论文 | 覆盖策略未生效 | 已在 `retrieval.py` 中保证；若出现请记录 query 与 top-k 复现 |
| 首次建索引特别慢（24.7 s） | 模型加载 5.10 s + 首次 shader 编译约 19 s | 正常，热态 120.7 块/s；报告用热态值 |

### torch 恢复（被 pip 换掉时）

```bash
# 用之前记下的版本号，实测云端为 2.9.1+rocm7.13.0
python3 -m pip install --force-reinstall --no-deps torch==2.9.1+rocm7.13.0 \
  --index-url https://download.pytorch.org/whl/rocm7.13.0
python3 -c "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

---

## 4. 时间预算（单次 60 分钟，实测可压缩到 40 分钟）

| 时段 | 动作 | 实测 |
|---|---|---|
| 0–5 | clone + 零依赖空跑 + 持久化验证 | ~3 min |
| 5–8 | **后台启动模型下载**（见下方命令） | 35 s + 4 min 18 s |
| 8–11 | 装依赖 + diff 校验 | ~2 min |
| 11–13 | 跑预检 + 截图 | ~2 min |
| 13–20 | search + load + list + 截图 | ~4 min |
| 20–23 | hashing 建索引（管道自检） | <1 min |
| 23–32 | bert 建索引 + ask + 截图 | ~3 min（热态 0.73 s） |
| 32–45 | 对照实验（§1 的 6b/6c 四组） | ~5 min |
| 45–55 | 补截图 + 保存 results | — |
| 55–60 | 结果打包下载 | — |

后台下载命令（与装依赖并行）：

```bash
nohup python3 -c "
from huggingface_hub import snapshot_download as s
print('e5  ->', s('intfloat/multilingual-e5-small'), flush=True)
print('qwen->', s('Qwen/Qwen2.5-1.5B-Instruct'), flush=True)
" > ~/dl.log 2>&1 &
# 查进度：tail -c 800 ~/dl.log     （tqdm 用 \r 刷新，tail -5 会只看到一行）
```

> 若只给一次 60 分钟：**优先保证 1→6b 全通并截图**，对照实验可只做「中文 vs 英文」一组。

---

## 5. 结果回传

云端实例会销毁，所以每次会话结束前必须把结果带出来：

```bash
# 方式 A（推荐）：用 git 带出来（注意 PDF / 索引已被 .gitignore 挡住）
git config user.name  "dabidoudou"
git config user.email "215285368+dabidoudou@users.noreply.github.com"   # 新容器没有身份
git add results/ data/candidates/ data/library/library.json
git status --porcelain | grep -i '\.pdf$' && echo "⚠️ 有PDF，停下" || echo "✅ 无PDF"
git commit -m "exp: 云端预演结果"
git push
```

```powershell
# 本地拉回
git pull
```

**云端 push 需要凭据**：使用 **fine-grained PAT**（只勾本仓库 `Contents: Read and write`、短期有效），
推完立刻还原 remote URL 并去 GitHub 撤销：

```bash
git remote set-url origin https://dabidoudou:<TOKEN>@github.com/dabidoudou/paper-agent-amd.git
git push
git remote set-url origin https://github.com/dabidoudou/paper-agent-amd.git   # 立即还原
```

更稳妥的方式是**只把 3–4 个小文件下载到本地再推**（`results/preflight.json`、
`data/library/library.json`、`data/candidates/*.json`，合计约 25 KB），
云端不残留任何凭据。

**不要把 PDF、`data/index/`、`data/library/P*/` 提交上去**——它们已在 `.gitignore` 里；
提交前用 `git status --porcelain | grep -i '\.pdf$'` 确认无输出。
