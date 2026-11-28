# -*- coding: utf-8 -*-
"""生成结课报告用的架构图（自绘）。输出 media/fig1_architecture.png"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join("media", "fig1_architecture.png")


def box(ax, x, y, w, h, text, fc="#ffffff", ec="#333333", fs=9, bold=False, ls="-"):
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.0, edgecolor=ec, facecolor=fc, linestyle=ls,
        )
    )
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#111111", linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, text="", fs=8, style="->", color="#555555"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.1,
                                shrinkA=2, shrinkB=2))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.018, text,
                ha="center", va="bottom", fontsize=fs, color="#444444")


fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# 阶段一：摄入（左列）
box(ax, 0.02, 0.74, 0.26, 0.19,
    "① 发现与摄入\ndiscovery.py / fetcher.py\n关键词 → arXiv 候选 → 下载 PDF", fc="#eef4fb")
box(ax, 0.02, 0.44, 0.26, 0.24,
    "② 全文结构化\nfulltext.py / chunker.py\n清洗噪声 · 识别章节\n裁参考文献 · 章节内切块", fc="#eef4fb")
box(ax, 0.02, 0.20, 0.26, 0.18,
    "论文库 library.py\nlibrary.json（入库）\nP01/…（PDF、chunk 不入库）", fc="#f7f7f7", ls="--")

# 中间：索引与检索
box(ax, 0.37, 0.62, 0.26, 0.14,
    "③ 向量化 + 索引\nembedder.py（手写 mean-pooling）\nvector_store.py（FAISS / numpy 兜底）", fc="#eef7ee")
box(ax, 0.37, 0.36, 0.26, 0.18,
    "④ 多论文检索 retrieval.py\n阶段1 覆盖配额（每篇先占一条）\n阶段2 MMR 去冗余", fc="#eef7ee")

# 右侧：生成与输出
box(ax, 0.72, 0.52, 0.26, 0.22,
    "⑤ 生成 generator.py\n按论文分组构造 prompt\nQwen2.5-1.5B 流式解码", fc="#fdf3e7")
box(ax, 0.72, 0.20, 0.26, 0.22,
    "输出\n回答 + 引用表\n论文 · 章节 · 页码 · 原文摘录", fc="#fdf3e7")

# 箭头
arrow(ax, 0.15, 0.74, 0.15, 0.685)
arrow(ax, 0.15, 0.44, 0.15, 0.385, "chunks")
arrow(ax, 0.28, 0.56, 0.37, 0.68, "全文块")
arrow(ax, 0.50, 0.62, 0.50, 0.545, "向量")
arrow(ax, 0.50, 0.36, 0.72, 0.56, "证据", fs=8)
arrow(ax, 0.85, 0.52, 0.85, 0.425)

# 追溯链标注
ax.annotate("", xy=(0.28, 0.80), xytext=(0.72, 0.66),
            arrowprops=dict(arrowstyle="-", color="#aa4444", lw=0.8, ls=(0, (4, 3))))
ax.text(0.585, 0.845, "证据溯源：每条命中保留 paper_id / section / page / chunk_id",
        ha="center", va="center", fontsize=8, color="#aa4444")

plt.tight_layout(pad=0.2)
os.makedirs("media", exist_ok=True)
plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("写出", OUT, os.path.getsize(OUT), "字节")
