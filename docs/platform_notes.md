# AMD AUP Learning Cloud 平台试用体会

> 用途：课程报告里的「平台试用体会」章节。
> 本文所有条目均来自**云端实测**（Radeon 8060S / ROCm 7.13 / Python 3.12.3）。
> 少数未采集项已明确标注「未采集」，不做估算。

---

## 一、总体印象

平台提供的是**定制化的 JupyterHub 形态**：网页即开发环境，终端、JupyterLab、code-server 三选一，
GPU 资源（本项目为 Radeon 8060S，64.0 GB 共享内存、20 CU）通过 ROCm 暴露给 PyTorch。
最大优点是**开箱即用**——不需要自己装驱动、不需要处理 CUDA 版本地狱，
`torch.cuda.is_available()` 进去就是 True（实测 torch 2.9.1+rocm7.13.0、hip 7.13.99004-3309c6114a）。

最大约束是**限时**（本项目可用的是 60 分钟量级实例），这直接塑造了本项目
"重活一次性、轻活可重复"的设计（见 `compute_plan.md` 第六节）。

---

## 二、上手过程中的实际摩擦点

### ① 依赖冲突是最大的风险，而不是 GPU

这是本项目最重要的经验。`sentence-transformers` 这类"看起来无害"的高层封装会声明
`torch>=1.11` 依赖；一旦 pip 判定平台镜像里的 ROCm 定制 torch 不满足，
就会把它换成 CUDA/CPU 轮子，`torch.cuda.is_available()` 立刻变 False ——
**而实例只剩几十分钟，几乎不可能从容恢复**。

应对（已固化进项目）：

- 手写 mean-pooling 编码器（约 20 行）替代 `sentence-transformers`
- 只用 `python3 -m pip install --only-binary=:all:` 装无 torch 依赖的包
- 装完立刻 `diff` 环境快照，确认 torch 版本未变
- 检索层做 numpy 兜底，即使 faiss 装不上 demo 也不挂

### ② 持久化目录必须先验证，否则模型重下

3.6 GB 的模型如果每次会话都重下，60 分钟窗口会直接废掉一半。
但"哪个目录关机不丢"并不总是显然的。做法是先花 5 分钟做一次探针实验：

```bash
echo "persist-test $(date)" > ~/persist_test.txt   # 关实例 → 重开 → cat 看是否还在
```

实测结论：**`/home/jovyan` 是持久化目录**（上一会话创建的 `testdemo` 在下一个实例中仍然存在）。
确认后再把 `HF_HOME` 指过去。**这 5 分钟能省掉后面 10–20 分钟的下载时间。**

### ③ 共享内存 ≠ 独立显存

64.0 GB 是统一内存，CPU 与 GPU 共享。好处是能装下 1.5B 甚至 7B 模型；
坏处是系统占用、Jupyter kernel、KV cache 会互相挤压，
**不能按"独立显存"的直觉去估容量**。同时跑两个 Python 进程各自加载模型是常见踩坑点。
实测预检阶段的峰值分配为 570 MB，说明 1.5B 的容量压力很小，真正的限制是**带宽（213.2 GB/s）**。

### ④ 中文 PDF 抽取需要额外处理

PyMuPDF 对中文双栏论文的抽取质量总体可用，但有两个高频问题：

- **字间空格**：`检 索 增 强 生 成` —— 不修复会污染嵌入向量（已在 `chunker.merge_cjk_spaces` 处理）
- **参考文献污染**：一篇论文末尾几十条引用会把大量无关标题塞进向量库，
  导致检索质量骤降（已在 `fulltext.find_references_cut` 用「行首标题 + 引用密度兜底」两条判据截断）

这两点不是平台的问题，而是"在云上做中文全文 RAG"必然遇到的工程细节。

### ⑤ 具体观察（实测）

| 观察项 | 记录 |
|---|---|
| 实例启动耗时 | **未采集** |
| `rocm-smi` 输出是否正常 | **未采集**（改用 `torch.cuda.get_device_properties(0)` 获取，返回设备名 / 64.0 GB / 20 CU，一切正常） |
| HF 直连下载速度 | e5-small（43 个小文件）**35 秒**；Qwen2.5-1.5B（10 个文件，约 3.08 GB）**4 分 18 秒**；第二次 `snapshot_download` 命中缓存 **0 秒** |
| 首次 kernel 编译导致的额外耗时 | **约 19 s**（= 冷启动 24.731 s − 模型加载 5.10 s − 实际编码 0.73 s） |
| 实例关闭后 `HF_HOME` 是否保留 | **`/home/jovyan` 持久（已验证）**；但**必须显式 `export HF_HOME`**，否则不同 shell 可能指向不同位置（见 ⑥） |
| 60 分钟内实际能完成到哪一步 | 完成全部六步验收阶梯 + 3 篇论文入库 + 建索引 + 三组问答对照，**约 40 分钟**；剩余时间用于截图与结果回传 |
| 磁盘 | 7261.7 GB 可用 / 10701 GB 总（`df -h`） |
| CPU | 32 核 |
| 系统 | Linux 6.14.0-1018-oem x86_64 / glibc 2.39 |

### ⑥ HF 缓存路径与常见文档不一致，`du` 会骗人

`huggingface_hub 2.2.0` 的缓存实际位于 **`~/.cache/huggingface/hub`**（注意 `hub/` 这一层）。
直接 `du -sh ~/.cache/huggingface` 在某些状态下会报 `No such file or directory`，
让人误以为"没下载成功"。**正确做法是问库本身**：

```bash
# ① 缓存根目录在哪里
python3 -c "from huggingface_hub import constants as c; print(c.HF_HUB_CACHE)"

# ② 某个模型是否真的可用（返回真实路径 = 可用；None = 缺失）
python3 -c "
from huggingface_hub import try_to_load_from_cache as t
print(t('Qwen/Qwen2.5-1.5B-Instruct','config.json'))
"
```

更隐蔽的一层：**不同 shell 里 `HF_HOME` 可能不同**。实测出现过"下载命令跑完了、`DOWNLOAD_DONE`
也打印了，但换一个终端去找模型时 `try_to_load_from_cache` 全是 `None`"的情况——
原因是下载进程与查找进程的 `HF_HOME` 不一致，文件落到了另一处。
**结论：下载前先 `print` 出 `HF_HUB_CACHE`，不要假设默认路径。**

### ⑦ `python3 -m pip install` 不加 `--user` 会失败

系统 `dist-packages` 不可写，实测必须：

```bash
python3 -m pip install --user --only-binary=:all: transformers faiss-cpu pymupdf pypdf
```

`--user` 装到 `~/.local/lib/python3.12/site-packages`，而 `~` 就在持久盘上——
**反而成了优势：下次实例还在，不用重装**。
副作用是会出现 `WARNING: The script ... is installed in '/home/jovyan/.local/bin' which is not on PATH`，
对纯 Python 库无影响。

### ⑧ `transformers` 并不预装

实测镜像只预装 **torch / numpy / requests / safetensors**；
`transformers`、`tokenizers`、`huggingface_hub`、`faiss`、`pymupdf`、`pypdf` **全部缺失**。
第一次 `python3 -c "import torch,transformers"` 会直接 `ModuleNotFoundError: No module named 'transformers'`
——**这不是装错了，是本来就没有**。

安装时唯一必须守住的是 **不要升级 torch**（ROCm 定制构建）。
torch 2.9.1 远超任何 transformers 的下限，所以装 transformers 本身不会触发 torch 升级；
但仍要装完 `diff` 一次环境快照确认。

### ⑨ `HF_HUB_OFFLINE=1` 是个好用的双刃工具

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

- **好处 1（验证）**：设了它仍能跑通，就**证明模型完全在本地**，没有任何下载发生；
  若报 `OfflineModeIsEnabled` / `LocalEntryNotFoundError`，说明缓存不完整。
- **好处 2（提速）**：`huggingface_hub` 每次加载都会发 HEAD 请求检查更新，在不稳定的网络下
  经常卡十几秒；离线模式直接跳过。
- **代价**：以后要下新模型时**必须记得 `unset`**，否则会报离线错误。

### ⑩ conda 的 `envs_dirs` 不可写时会**静默回退**

本机（非云端）踩到的坑：`.condarc` 里配了 `envs_dirs: D:\Software\Anaconda\anaconda3\envs`，
但该目录实际不可写，`conda create -n dl-env` **不报错**，而是把环境建到了 `~/.conda/envs/dl-env`。
后果是所有后续路径（`python.exe` 位置）都与预期不符。
**结论：建环境后先 `conda env list` 确认实际路径，不要相信 `.condarc` 的配置。**

### ⑪ 预检脚本的 detail 只在失败时打印（已修）

`scripts/01_preflight_amd.py` 的 `Report.add()` 最初只在检查失败时输出 detail，
导致**最该看的数字（带宽 213.2 GB/s、bf16 30.0 TFLOP/s、解码上限 69.2 tok/s）只写进了
`results/preflight.json`，终端上看不到**。虽然数据没丢，但现场排查时很误导。
**教训：测量类脚本的关键数字应当无条件打印**，同时保留 JSON 供程序消费。

---

## 三、对平台的建议（若被问及）

1. **镜像里预置 `certifi` 与 CA 证书路径**。部分精简环境会出现
   `CERTIFICATE_VERIFY_FAILED`，本项目在 `discovery.py` 里显式加载 certifi 才恢复正常校验。
2. **在实例页面显著标注"持久化目录"**。目前需要用户自行试错确认，
   而这个信息直接决定模型要不要重下，是新手最容易浪费半小时的地方。
3. **预装 `transformers` 与 `huggingface_hub`**。镜像已有 torch 却没有配套的 transformers，
   等于"有引擎没方向盘"，而这两个都是纯 Python 包，不会污染 ROCm 构建。
4. **`python` 与 `python3` 命名统一**。镜像里只有 `python3`（`which python` 无输出），
   而绝大多数教程写的是 `python`，照抄即失败。

---

## 四、小结

本项目的技术选择几乎全部由平台约束倒推而来：

| 平台约束 | 设计决策 |
|---|---|
| 限时实例 | 六步验收阶梯 + `--dry-run` / `--embedder hashing` 两条降级通道，任何一步失败都能定位 |
| torch 版本脆弱 | 不装 `sentence-transformers`，手写编码器；numpy 兜底；装完 diff 快照 |
| 内存共享、带宽有限 | 选 1.5B 小模型而非 7B+；把解码带宽作为核心分析指标（实测 213.2 GB/s） |
| 中文语料 | 手写字间空格修复 + 参考文献裁剪 + 表格行过滤 |
| 只有 `python3` | 全部文档与命令统一为 `python3` / `python3 -m pip` |
| `dist-packages` 不可写 | 一律 `python3 -m pip install --user`，装到持久盘的 `~/.local` |
| 无法保证环境下一次还在 | 一切可重建：正文现场抓取、索引随时重建（sha1 指纹判定）、注册表校验 sha1 |
