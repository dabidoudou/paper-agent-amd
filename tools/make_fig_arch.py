# -*- coding: utf-8 -*-
"""生成结课报告用的架构图（自绘）。输出 media/fig1_architecture.png

坐标为归一化数据坐标（0–1）。方框使用 FancyBboxPatch，其 pad=0.012 会把边框
外扩 0.012，因此所有箭头端点都按"真实边框"计算，保证箭头贴边不偏。

版式要点：
  · ② 与 ③ 同高、④ 与 ⑤ 同高，两处连接用水平箭头；
  · ③、④、⑤、输出逐级下移成阶梯；
  · 溯源虚线从 ⑤ 顶边中点向上折、再左折进 ① 右边线，全程避开中间方框。
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join("media", "fig1_architecture.png")
W, H, DPI = 2104, 1423, 300
PAD = 0.012

fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=9, ls="-"):
    """画圆角框并返回含 pad 的真实边框 (x0, y0, x1, y1)。"""
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad={PAD},rounding_size=0.02",
        linewidth=1.0, edgecolor=ec, facecolor=fc, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color="#111111", linespacing=1.5)
    return (x - PAD, y - PAD, x + w + PAD, y + h + PAD)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1,
                                shrinkA=0, shrinkB=0))


def label(x, y, text, ha="center", fs=8, color="#444444"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color)


CX = lambda b: (b[0] + b[2]) / 2      # 框的水平中线
CY = lambda b: (b[1] + b[3]) / 2      # 框的垂直中线

# 左列：摄入与结构化
b1 = box(0.02, 0.74, 0.26, 0.19,
         "① 发现与摄入\ndiscovery.py / fetcher.py\n关键词 → arXiv 候选 → 下载 PDF", fc="#eef4fb")
b2 = box(0.02, 0.44, 0.26, 0.24,
         "② 全文结构化\nfulltext.py / chunker.py\n清洗噪声 · 识别章节\n裁参考文献 · 章节内切块", fc="#eef4fb")
b3 = box(0.02, 0.20, 0.26, 0.18,
         "论文库 library.py\nlibrary.json（入库）\nP01/…（PDF、chunk 不入库）", fc="#f7f7f7", ls="--")

# 中间列：③ 与 ② 同高，④ 随之下降
b4 = box(0.38, 0.49, 0.26, 0.14,
         "③ 向量化 + 索引\nembedder.py\nvector_store.py", fc="#eef7ee")
b5 = box(0.38, 0.24, 0.26, 0.18,
         "④ 多论文检索 retrieval.py\n阶段1 覆盖配额（每篇先占一条）\n阶段2 MMR 去冗余", fc="#eef7ee")

# 右列：⑤ 与 ④ 同高，输出再下一格
b6 = box(0.72, 0.24, 0.26, 0.18,
         "⑤ 生成 generator.py\n按论文分组构造 prompt\nQwen2.5-1.5B 流式解码", fc="#fdf3e7")
b7 = box(0.72, 0.02, 0.26, 0.16,
         "输出\n回答 + 引用表\n论文 · 章节 · 页码 · 原文摘录", fc="#fdf3e7")

# 竖直箭头
arrow(CX(b1), b1[1], CX(b1), b2[3])                  # ①→②
arrow(CX(b2), b2[1], CX(b2), b3[3])                  # ②→论文库
label(b2[2] - 0.006, (b2[1] + b3[3]) / 2, "chunks", ha="right")

# 水平箭头：②与③同高、④与⑤同高
arrow(b2[2], CY(b2), b4[0], CY(b4))                  # ②→③
label((b2[2] + b4[0]) / 2, CY(b2) + 0.028, "全文块")

arrow(CX(b4), b4[1], CX(b4), b5[3])                  # ③→④
label(CX(b4) + 0.008, (b4[1] + b5[3]) / 2, "向量", ha="left")

arrow(b5[2], CY(b5), b6[0], CY(b6))                  # ④→⑤
label((b5[2] + b6[0]) / 2, CY(b5) + 0.028, "证据")

arrow(CX(b6), b6[1], CX(b6), b7[3])                  # ⑤→输出

# 溯源虚线
YX, YTOP = CX(b6), 0.880
ax.plot([YX, YX, b1[2]], [b6[3], YTOP, YTOP],
        ls=(0, (4, 3)), color="#aa4444", lw=0.8)
ax.annotate("", xy=(b1[2], YTOP), xytext=(b1[2] + 0.06, YTOP),
            arrowprops=dict(arrowstyle="->", color="#aa4444", lw=0.8))
label(0.60, 0.902, "溯源：每条命中保留 paper_id / section / page / chunk_id",
      fs=7.5, color="#aa4444")

os.makedirs("media", exist_ok=True)
plt.savefig(OUT, dpi=DPI, facecolor="white")
plt.close(fig)
print(f"写出 {OUT}  {os.path.getsize(OUT):,} 字节  {W}x{H}")
