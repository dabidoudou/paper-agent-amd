#!/usr/bin/env bash
# 运行前环境自检与预热
#
# 一次性确认六件事，并让模型权重进入页缓存，使后续交互式演示不必等冷启动。
#
# 用法（在仓库根目录执行）：
#   bash scripts/11_env_check.sh

set -uo pipefail

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

c_ok()   { printf '\033[32m[PASS]\033[0m %s\n' "$*"; }
c_info() { printf '\033[36m[INFO]\033[0m %s\n' "$*"; }
c_warn() { printf '\033[33m[WARN]\033[0m %s\n' "$*"; }
c_err()  { printf '\033[31m[FAIL]\033[0m %s\n' "$*"; }
fails=0

echo "环境自检"
echo "  HF_HOME=$HF_HOME"
echo

# ① 模型缓存
echo "① 模型缓存"
python3 - <<'PY'
import sys
from huggingface_hub import try_to_load_from_cache as t
ok = True
for model in ("intfloat/multilingual-e5-small", "Qwen/Qwen2.5-1.5B-Instruct"):
    hit = t(model, "model.safetensors") or t(model, "config.json")
    if hit:
        print(f"   {model:36s} 已就绪")
    else:
        ok = False
        print(f"   {model:36s} 缺失")
sys.exit(0 if ok else 1)
PY
[ $? -ne 0 ] && { c_err "   模型未就绪，先执行 unset HF_HUB_OFFLINE 后联网下载"; fails=$((fails+1)); } || c_ok "   模型缓存完整"
echo

# ② 论文库
echo "② 论文库"
if [ -f data/library/library.json ]; then
  python3 - <<'PY'
import json, sys
d = json.load(open("data/library/library.json", encoding="utf-8"))
papers = d.get("papers", {})
if not papers:
    print("   库为空")
    sys.exit(1)
for pid, r in papers.items():
    print(f"   {pid}  {r.get('n_pages')}页/{r.get('n_sections')}章/{r.get('n_chunks')}块  {(r.get('title') or '')[:38]}")
print(f"   共 {len(papers)} 篇")
PY
  [ $? -ne 0 ] && { c_err "   论文库为空，先执行 search 与 load"; fails=$((fails+1)); } || c_ok "   论文库正常"
else
  c_err "   缺少 data/library/library.json"
  fails=$((fails+1))
fi
echo

# ③ 索引
echo "③ 向量索引"
if [ -f data/index/vectors.npz ] && [ -f data/index/chunks.jsonl ]; then
  python3 - <<'PY'
import json
m = json.load(open("data/index/meta.json", encoding="utf-8"))
print(f"   embedder={m.get('embedder')} dim={m.get('dim')} "
      f"n_chunks={m.get('n_chunks')} n_papers={m.get('n_papers')} backend={m.get('backend')}")
PY
  c_ok "   索引可用"
else
  c_warn "   索引不存在，index 会在下次 ask 时自动重建（首次会慢）"
fi
echo

# ④ 嵌入模型预热
echo "④ 嵌入模型预热"
python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
try:
    from embedder import build_embedder
    t0 = time.perf_counter()
    emb = build_embedder("bert")
    emb.load()
    emb.encode(["预热用于加载权重"], kind="query")
    print(f"   完成 {time.perf_counter()-t0:.1f}s")
except Exception as exc:
    print(f"   失败 {type(exc).__name__}: {exc}")
    sys.exit(1)
PY
[ $? -ne 0 ] && { c_warn "   嵌入模型预热失败"; fails=$((fails+1)); } || c_ok "   嵌入模型已预热"
echo

# ⑤ 生成模型预热
echo "⑤ 生成模型预热"
python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
try:
    from generator import QwenGenerator
    t0 = time.perf_counter()
    g = QwenGenerator()
    info = g.load()
    print(f"   加载 {time.perf_counter()-t0:.1f}s  params={info.get('gen_n_params')}  "
          f"权重约 {info.get('gen_weight_gb')} GB")
except Exception as exc:
    print(f"   失败 {type(exc).__name__}: {exc}")
    sys.exit(1)
PY
[ $? -ne 0 ] && { c_warn "   生成模型预热失败"; fails=$((fails+1)); } || c_ok "   生成模型可用"
echo

# ⑥ 端到端冒烟测试
echo "⑥ 端到端冒烟测试"
OUT="$(python3 src/agent.py ask "What chunking strategies does this paper compare?" --k 3 --min-papers 1 2>/dev/null)"
if echo "$OUT" | grep -q "【回答】"; then
  c_ok "   问答链路正常"
  echo "$OUT" | grep -E "^(检索：|生成：)" | sed 's/^/   /'
else
  c_err "   未产出回答"
  echo "$OUT" | tail -5 | sed 's/^/   /'
  fails=$((fails+1))
fi
echo

# ⑦ 入库可重放性（--force 走本地 PDF，不下载）
echo "⑦ 入库可重放性"
FIRST="$(python3 - <<'PY'
import json
d = json.load(open("data/library/library.json", encoding="utf-8"))
ids = sorted(d.get("papers", {}))
print(ids[0] if ids else "")
PY
)"
if [ -n "$FIRST" ] && [ -f "data/library/$FIRST/paper.pdf" ]; then
  OUT2="$(python3 src/agent.py --dry-run load 1 --force 2>&1)"
  if echo "$OUT2" | grep -qE "重新解析|已用本地 PDF"; then
    c_ok "   --force 走本地 PDF 重解析，无需联网"
    echo "$OUT2" | grep -E "重新解析|✓" | head -3 | sed 's/^/   /'
  else
    c_warn "   --force 未按预期复用本地 PDF"
    echo "$OUT2" | tail -3 | sed 's/^/   /'
  fi
else
  c_warn "   无本地 PDF，跳过该检查"
fi
echo

if [ "$fails" -eq 0 ]; then
  c_ok "环境就绪"
else
  c_warn "有 $fails 项未通过，建议先处理"
fi
exit 0
