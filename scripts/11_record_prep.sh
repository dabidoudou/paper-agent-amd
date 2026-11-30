#!/usr/bin/env bash
# 录制前的环境准备与预热
#
# 视频只有 3 分钟，不能把时间花在等模型加载和踩环境坑上。
# 这个脚本在正式录制前跑一次，确认六件事，并把模型预热进页缓存。
#
# 用法（在仓库根目录执行）：
#   bash scripts/11_record_prep.sh

set -uo pipefail

export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

c_ok()   { printf '\033[32m[OK]\033[0m   %s\n' "$*"; }
c_info() { printf '\033[36m[INFO]\033[0m %s\n' "$*"; }
c_warn() { printf '\033[33m[WARN]\033[0m %s\n' "$*"; }
c_err()  { printf '\033[31m[FAIL]\033[0m %s\n' "$*"; }
fails=0

echo "═══ 录制前准备 ═══"
echo "  HF_HOME=$HF_HOME"
echo "  HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo

# ① 模型缓存
c_info "① 检查模型缓存"
python3 - <<'PY'
import sys
from huggingface_hub import try_to_load_from_cache as t
ok = True
for model in ("intfloat/multilingual-e5-small", "Qwen/Qwen2.5-1.5B-Instruct"):
    p = t(model, "config.json")
    if p:
        print(f"    {model:36s} 已缓存")
    else:
        ok = False
        print(f"    {model:36s} 未缓存 ✗")
sys.exit(0 if ok else 1)
PY
[ $? -ne 0 ] && { c_err "    模型未缓存，先联网下载：unset HF_HUB_OFFLINE 后重跑"; fails=$((fails+1)); } || c_ok "    模型缓存正常"
echo

# ② 论文库
c_info "② 检查论文库"
if [ -f data/library/library.json ]; then
  python3 - <<'PY'
import json, sys
d = json.load(open("data/library/library.json", encoding="utf-8"))
papers = d.get("papers", {})
if not papers:
    print("    库为空 ✗")
    sys.exit(1)
for pid, r in papers.items():
    print(f"    {pid}  {r.get('n_pages')}页/{r.get('n_sections')}章/{r.get('n_chunks')}块  {(r.get('title') or '')[:40]}")
print(f"    共 {len(papers)} 篇")
PY
  [ $? -ne 0 ] && { c_err "    论文库为空，先跑 search + load"; fails=$((fails+1)); } || c_ok "    论文库正常"
else
  c_err "    找不到 data/library/library.json"
  fails=$((fails+1))
fi
echo

# ③ 索引
c_info "③ 检查向量索引"
if [ -f data/index/vectors.npz ] && [ -f data/index/chunks.jsonl ]; then
  python3 - <<'PY'
import json
m = json.load(open("data/index/meta.json", encoding="utf-8"))
print(f"    embedder={m.get('embedder')} dim={m.get('dim')} n_chunks={m.get('n_chunks')} "
      f"n_papers={m.get('n_papers')} backend={m.get('backend')}")
PY
  c_ok "    索引存在（缺失时 ask 会自动重建，但会拖慢录制）"
else
  c_warn "    索引不存在 —— ask 首次会自动重建，建议先手动跑一次 index"
fi
echo

# ④ 预热：让模型进页缓存
c_info "④ 预热模型（不录，约 30–60 秒）"
python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
try:
    from embedder import build_embedder
    t0 = time.perf_counter()
    emb = build_embedder("bert")
    emb.load()
    emb.encode(["预热一句用于加载权重"], kind="query")
    print(f"    嵌入模型预热完成 {time.perf_counter()-t0:.1f}s")
except Exception as exc:
    print(f"    嵌入模型预热失败：{type(exc).__name__}: {exc}")
    sys.exit(1)
PY
if [ $? -ne 0 ]; then
  c_warn "    嵌入模型预热失败，正式录制时 ask 会较慢"
else
  c_ok "    嵌入模型已预热"
fi

python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
try:
    from generator import QwenGenerator
    t0 = time.perf_counter()
    g = QwenGenerator()
    info = g.load()
    print(f"    生成模型加载 {time.perf_counter()-t0:.1f}s  params={info.get('gen_n_params')}")
except Exception as exc:
    print(f"    生成模型预热失败：{type(exc).__name__}: {exc}")
    sys.exit(1)
PY
if [ $? -ne 0 ]; then
  c_warn "    生成模型预热失败"
  fails=$((fails+1))
else
  c_ok "    生成模型已加载（注意：进程退出后权重仅在页缓存中，首次 ask 仍会加载一次但会快很多）"
fi
echo

# ⑤ 试跑一次完整问答，确认能出结果
c_info "⑤ 试跑一次问答（确认能出结果）"
OUT="$(python3 src/agent.py ask "What chunking strategies does this paper compare?" --k 3 --min-papers 1 2>/dev/null)"
if echo "$OUT" | grep -q "【回答】"; then
  c_ok "    问答链路正常"
  echo "$OUT" | sed -n '/检索：/p' | sed 's/^/    /'
  echo "$OUT" | sed -n '/生成：/p' | sed 's/^/    /'
else
  c_err "    问答未产出回答"
  echo "$OUT" | tail -5 | sed 's/^/    /'
  fails=$((fails+1))
fi
echo

# ⑥ 录制清单
echo "═══ 录制清单 ═══"
cat <<'EOF'
  画面顺序（总长约 2 分 50 秒）：
    0:00–0:10  仓库首页，滚动文件树
    0:10–0:35  ① 安装   bash scripts/10_reinstall_deps.sh install   （2 倍速）
    0:35–0:50  ② 跑通   python3 scripts/01_preflight_amd.py          （只截矩阵乘+带宽）
    0:50–1:30  ③ 输入   agent.py search → --dry-run load 1 2 → list
    1:30–1:50  建索引   agent.py --embedder bert index
    1:50–2:35  ④ 输出   agent.py ask "…" --k 3 --min-papers 1
    2:35–2:50  收尾     仓库地址

  录制前确认：
    · 终端字号 ≥16pt，窗口最大化，只留一个终端
    · 画面无 token / 密码 / 内网地址
    · 不开 --dry-run（否则会刷出 prompt 预览）
    · 中文输入法切到英文，避免弹出候选框
EOF
echo
if [ "$fails" -eq 0 ]; then
  c_ok "准备就绪，可以开始录制"
else
  c_warn "有 $fails 项未通过，建议先处理再录"
fi
exit 0
