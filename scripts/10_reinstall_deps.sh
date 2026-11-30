#!/usr/bin/env bash
# 依赖卸载/重装与 torch 完好性核验
#
# 用途：验证 requirements.txt 能在一套干净环境里完整装回来。
#      脚本把「备份 wheel → 卸载 → 重装 → 核验」串起来，并在每一步前后
#      比对 torch 指纹（版本 + hip + cuda），一旦被动过立刻中止。
#
# 用法（在仓库根目录执行）：
#   bash scripts/10_reinstall_deps.sh backup      # 只备份 wheel（最安全，先跑这个）
#   bash scripts/10_reinstall_deps.sh uninstall   # 卸载 4 个顶层包
#   bash scripts/10_reinstall_deps.sh install     # 重装并核验 torch 未变
#   bash scripts/10_reinstall_deps.sh verify      # 只核验环境
#   bash scripts/10_reinstall_deps.sh all         # backup + uninstall + install + verify
#
# 红线：绝不 uninstall / upgrade torch。它是 ROCm 定制构建，
#      被换成 CUDA/CPU 轮子后 cuda 立即不可用，而实例只有 60 分钟。

set -uo pipefail

TOP_PKGS=(transformers faiss-cpu pymupdf pypdf)
STATE_DIR="${HOME}/install_state"
WHEELS="${HOME}/wheels"
STAMP="$(date +%Y%m%d_%H%M%S)"

mkdir -p "$STATE_DIR"

c_ok()   { printf '\033[32m[OK]\033[0m   %s\n' "$*"; }
c_info() { printf '\033[36m[INFO]\033[0m %s\n' "$*"; }
c_warn() { printf '\033[33m[WARN]\033[0m %s\n' "$*"; }
c_err()  { printf '\033[31m[FAIL]\033[0m %s\n' "$*"; }

# ── torch 指纹 ──────────────────────────────────────────────────────
torch_fingerprint() {
  python3 - <<'PY' 2>/dev/null || echo "IMPORT_FAILED"
import torch
print(f"{torch.__version__}|hip={torch.version.hip}|cuda={torch.cuda.is_available()}")
PY
}

save_baseline() {
  local tag="$1"
  {
    echo "# tag=$tag stamp=$STAMP"
    echo "# torch: $(torch_fingerprint)"
    python3 -m pip list --format=freeze 2>/dev/null | grep -iE '^(torch|transformers|faiss-cpu|pymupdf|pypdf|tokenizers|huggingface-hub)==' || true
  } > "$STATE_DIR/deps_${tag}_${STAMP}.txt"
  c_info "基线已存：$STATE_DIR/deps_${tag}_${STAMP}.txt"
}

# ── 子命令 ──────────────────────────────────────────────────────────
do_backup() {
  c_info "备份 wheel 到 $WHEELS（离线兜底用）"
  mkdir -p "$WHEELS"
  if python3 -m pip download --only-binary=:all: --disable-pip-version-check \
        -r requirements.txt -d "$WHEELS" >/dev/null 2>&1; then
    c_ok "wheel 备份完成：$(ls -1 "$WHEELS" | wc -l) 个文件"
    ls -1 "$WHEELS" | sed 's/^/       /'
  else
    c_warn "wheel 备份失败（不致命，重装时联网即可）"
  fi
}

do_uninstall() {
  save_baseline before_uninstall
  c_info "卸载顶层包：${TOP_PKGS[*]}（不含 torch）"
  python3 -m pip uninstall -y "${TOP_PKGS[@]}" 2>&1 | grep -E 'Successfully uninstalled|WARNING|Skipping' || true

  # 确认真的没了
  local missing=0
  for m in transformers faiss pymupdf pypdf; do
    if python3 -c "import $m" >/dev/null 2>&1; then
      c_warn "  $m 仍可导入"
    else
      c_ok "  $m 已移除"
      missing=$((missing + 1))
    fi
  done
  [ "$missing" -ge 3 ] && c_ok "卸载完成（$missing/4 已移除）" || c_warn "移除不彻底，可重复执行本步"
}

do_install() {
  local before
  before="$(torch_fingerprint)"
  c_info "重装：pip install --user --only-binary=:all: -r requirements.txt"
  echo "-------------------------------------------------------------"
  if [ -d "$WHEELS" ] && [ "$(ls -1 "$WHEELS" 2>/dev/null | wc -l)" -gt 0 ]; then
    c_info "检测到本地 wheel 缓存，优先离线安装"
    python3 -m pip install --user --only-binary=:all: --disable-pip-version-check \
      --find-links "$WHEELS" -r requirements.txt
  else
    python3 -m pip install --user --only-binary=:all: --disable-pip-version-check \
      -r requirements.txt
  fi
  local rc=$?
  echo "-------------------------------------------------------------"
  [ $rc -ne 0 ] && { c_err "安装失败（退出码 $rc）"; return 1; }
  c_ok "安装命令成功"

  save_baseline after_install
  local after
  after="$(torch_fingerprint)"
  echo
  if [ "$before" = "$after" ]; then
    c_ok "torch 未被动过：$after"
  else
    c_err "torch 发生变化！"
    echo "       之前：$before"
    echo "       现在：$after"
    c_err "立刻停止：请按 docs/cloud_runbook.md 的『torch 恢复』一节处理"
    return 2
  fi
}

do_verify() {
  echo "═══ 环境核验 ═══"
  local fp
  fp="$(torch_fingerprint)"
  if [ "$fp" = "IMPORT_FAILED" ]; then
    c_err "torch 无法导入"; return 1
  fi
  echo "  torch: $fp"
  case "$fp" in
    *"hip=None"*) c_err "  不是 ROCm 构建，GPU 不可用" ;;
    *"cuda=False"*) c_err "  cuda 不可用" ;;
    *) c_ok "  ROCm + GPU 正常" ;;
  esac

  echo
  echo "  关键包版本："
  python3 -m pip list --format=freeze 2>/dev/null \
    | grep -iE '^(torch|transformers|faiss-cpu|pymupdf|pypdf|tokenizers|huggingface-hub|numpy)==' \
    | sed 's/^/    /'

  echo
  echo "  导入检查："
  python3 - <<'PY'
import importlib, sys
ok = True
for m in ("torch", "transformers", "faiss", "pymupdf", "numpy"):
    try:
        mod = importlib.import_module(m)
        print(f"    {m:14s} OK   {getattr(mod, '__version__', '?')}")
    except Exception as exc:
        ok = False
        print(f"    {m:14s} FAIL {type(exc).__name__}: {exc}")
try:
    from transformers import Qwen2ForCausalLM, TextIteratorStreamer  # noqa: F401
    print("    Qwen2/Streamer  OK")
except Exception as exc:
    ok = False
    print(f"    Qwen2/Streamer  FAIL {exc}")
sys.exit(0 if ok else 1)
PY
  [ $? -ne 0 ] && { c_err "导入检查未通过"; return 1; }
  c_ok "全部通过"
}

# ── 主流程 ──────────────────────────────────────────────────────────
case "${1:-}" in
  backup)    do_backup ;;
  uninstall) do_uninstall ;;
  install)   do_install ;;
  verify)    do_verify ;;
  all)
    do_backup
    echo
    do_uninstall
    echo
    do_install || exit $?
    echo
    do_verify
    ;;
  *)
    # 打印脚本头部的用法注释（不依赖固定行号）
    awk 'NR>1 { if (/^#/) print substr($0, 3); else exit }' "$0"
    exit 1
    ;;
esac
