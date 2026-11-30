# -*- coding: utf-8 -*-
"""生成结课报告初稿 docx。

以「封面模板.docx」为底板（继承页面设置与样式），在其后追加正文七章。
不修改模板原文件；输出为独立的新 docx。
"""

import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

TPL = "封面模板.docx"
OUT = os.path.join("report", "结课报告_正文初稿.docx")
FIG1 = os.path.join("media", "fig1_architecture.png")

CN = "宋体"
CN_H = "黑体"
LAT = "Times New Roman"
BODY_PT = 10.5
TEXT_W_CM = 21.0 - 3.174 * 2      # A4 宽 - 左右页边距(1587twip*2)


# ── 基础排版工具 ────────────────────────────────────────────────────
def set_font(run, size=BODY_PT, cn=CN, latin=LAT, bold=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:cs"), latin)
    rfonts.set(qn("w:hint"), "eastAsia")


def para(doc, text, size=BODY_PT, cn=CN, bold=False, indent=True,
         align=None, space_before=0, space_after=0, line=1.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = line
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align is not None:
        p.alignment = align
    # 支持 **加粗** 片段
    for seg in re.split(r"(\*\*[^*]+\*\*)", text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**") and len(seg) > 4:
            set_font(p.add_run(seg[2:-2]), size=size, cn=cn, bold=True)
        else:
            set_font(p.add_run(seg), size=size, cn=cn, bold=bold)
    return p


def heading(doc, text, level=1):
    style = {1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}[level]
    try:
        p = doc.add_paragraph(style=style)
    except KeyError:
        p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(10 if level == 1 else 6)
    pf.space_after = Pt(6 if level == 1 else 3)
    pf.line_spacing = 1.4
    size = {1: 15, 2: 12, 3: 11}[level]
    set_font(p.add_run(text), size=size, cn=CN_H, bold=True)
    return p


def caption(doc, text, before=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(text), size=9)
    return p


def add_table(doc, header, rows, widths_cm=None, font_pt=9):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    try:
        t.style = doc.styles["Table Grid"]
    except KeyError:
        pass
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for ci, name in enumerate(header):
        cell = t.cell(0, ci)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        set_font(p.add_run(name), size=font_pt, cn=CN_H, bold=True)
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.0
            set_font(p.add_run(str(val)), size=font_pt)
    if widths_cm:
        for ci, w in enumerate(widths_cm):
            for row in t.rows:
                row.cells[ci].width = Cm(w)
    return t


def add_figure(doc, path, text, width_cm=TEXT_W_CM):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(width_cm))
    caption(doc, text)


# ── 正文内容 ────────────────────────────────────────────────────────
def build(doc):
    heading(doc, "1 问题与定位", 1)
    for t in [
        "本人课题中有一件高频且耗时的工作：在阅读某一方向的十到二十篇论文后，回答一个具体的技术问题，"
        "并把答案落回到可核对的原文位置。通用大模型对话无法满足后一半要求——它给得出貌似合理的结论，"
        "却说不出这个结论出自哪篇论文的第几章、第几页；而摘要级的检索增强生成会把论文压成一段文字，"
        "丢掉了章节层级与实验条件，也就丢掉了核对的可能性。",
        "本实践把问题锚定在**文献证据核对**这一个环节：不做论文写作、不做实验设计，只做"
        "“给一个问题，返回带章节与页码的答案”。产出判定标准也很直接——在陌生环境里能不能跑起来、"
        "回答能不能追溯到原文。按课程 3.1 的判定，产出是一个能跑的东西而非一份论证，因此走**实践轨**。",
        "关于档位，本实践自评为**复现级**而非工具级或系统级。理由是题目本身并不新：面向论文的检索增强问答"
        "已有若干公开实现，本实践的工作性质是在自己的方向上重做一遍，并记录重做过程中暴露的问题。"
        "按课程 5.1，复现级的重点是过程，因此本文把篇幅放在复现日志（4.2 节）与相对已有实现的差异"
        "（4.1 节）上，而不声称方法上有创新。代价是“文档与可复用性”维度的得分上限被限定在 9 分，"
        "这一点本人接受。",
        "之所以选这件事，是因为它可以被完整地量化。一次问答的耗时能被拆成 prefill 与 decode 两段，"
        "一次入库的成本能被拆成解析、清洗、切块、嵌入四步，因此“算力需求”不再是一句主观判断，"
        "而是可以按公式外推的数字。",
    ]:
        para(doc, t)

    heading(doc, "2 现状与证据", 1)
    heading(doc, "2.1 检索增强生成的现状", 2)
    para(doc,
         "检索增强生成（Retrieval-Augmented Generation, RAG）由 Lewis 等提出，把参数化记忆（预训练模型）"
         "与非参数化记忆（外部向量索引）结合[1]；稠密检索方面，Karpukhin 等用双塔结构把检索从 BM25 一类稀疏方法"
         "迁移到稠密向量，在 top-20 段落召回上取得 9% 至 19% 的绝对提升[2]。2023 年以后，工作重心从"
         "“能不能检索”转向“检索到的内容能不能被用好”：Liu 等发现相关信息位于长上下文中间位置时模型性能显著下降[3]；"
         "Gao 等把范式归纳为朴素 RAG、进阶 RAG 与模块化 RAG 三阶段[4]；嵌入侧出现面向百余种语言、"
         "同时支持稠密、稀疏与多向量检索的 M3-Embedding[5]；服务侧以 PagedAttention 为代表的显存管理把吞吐提升 2 至 4 倍[6]；"
         "压缩侧 GPTQ 把 175B 模型量化到 3 至 4 bit 而精度损失可忽略[7]。中文语境下，CCL 2025 的树结构 RAG "
         "指出固定长度切块会破坏工艺规范段落间的层级关系，ACC 平均提升 3.81%[8]；同年的两阶段常识推理方法"
         "与检索增强思维提示分别在常识推理与汉语框架语义解析上验证了检索加思维链的组合[9][10]；"
         "CCL 2024 的汉语字词资源工作报告平均 4.78% 的准确率提升[11]；CCL 2025 的多领域翻译工作"
         "以 Qwen2.5-1.5B 为基础模型做话题方向盘式的语义消歧[12]。",
         )
    heading(doc, "2.2 现有实现的共性缺口", 2)
    para(doc,
         "把上述工作与本实践关心的问题对照，可以看到三个缺口。**第一，切块与结构的关系没有落到工程实现上。**"
         "文献[8]已经从实验上证明了固定长度切块有害，但公开的轻量实现大多仍是“按 512 token 滑窗切”，"
         "而真正影响结果的是切块前有没有做版面清洗（页眉、脚注、表格）与参考文献裁剪。**第二，溯源粒度不足。**"
         "多数演示只返回文档编号，读者仍需自行定位，无法满足“当场核对”的要求。**第三，小参数模型的忠实度缺少量化。**"
         "文献[3]讨论的是上下文位置效应，文献[4]讨论的是范式，但“证据里混入无关论文时，1.5B 级模型会发生什么”"
         "缺少可直接复用的实测数据。本实践的增量正是这三点：把清洗写成可验证的规则、把溯源做到章节与页码、"
         "并把小模型的失效模式量化成对照实验。",
         )
    heading(doc, "2.3 证据形态与规模", 2)
    para(doc,
         "按课程 7.1 的证据形态划分，本实践以**工程实现（E6）**为主、辅以**实验数据（E1）**。"
         "E6 的可信单元三要素为：可运行产物、测试用例数、依赖与环境。本实践交付 13 个源码模块"
         "（2256 行）、5 套测试共 226 项断言、依赖清单 requirements.txt 与云端部署说明 cloud_runbook.md，"
         "环境为一台 AMD AUP Learning Cloud 实例（Radeon 8060S，64 GB 统一内存，"
         "torch 2.9.1+rocm7.13.0，Python 3.12.3）。E1 方面完成 4 组对照实验，每组均给出对照设置、"
         "重复次数与评价指标，详见第 3.5 节与表 3。语料侧入库 3 篇真实 arXiv 论文（18/17/15 页，"
         "共 87 个带章节与页码的切片），另备 10 篇中英文摘要作为离线单元测试与降级语料。",
         )
    para(doc,
         "需说明两处口径。**其一，语料规模。**切片总数在复现过程中因版面清洗规则迭代与 arXiv 论文版本差异，"
         "由最初的 88 块变为最终的 87 块（P02 由 30 块 / 12 章变为 29 块 / 10 章），"
         "本文描述语料规模与索引字节数统一采用最终值：87 块、133,632 B，"
         "后者与公式 4×384×87 逐字节相等。"
         "**其二，嵌入吞吐。**表 2 的 120.7 块/秒来自预热后三次重复的基准测试（0.729 秒）；"
         "而 build_index 单次记录为 88.6 块/秒（0.982 秒），差异来自进程内首次编码的 kernel 开销，"
         "后者更接近实际运行时会看到的值。",
         )

    heading(doc, "3 主体论证", 1)
    heading(doc, "3.1 总体架构与数据流", 2)
    para(doc,
         "系统分为五步，如图 1 所示：发现与摄入、全文结构化、向量化与索引、多论文检索、生成与溯源。"
         "每一步都是一个独立模块，因此都能单独计时；这也是后面算力数据的来源。",
         )
    add_figure(doc, FIG1, "图 1　系统五步工作流与数据流（自绘）")
    para(doc,
         "设计上刻意回避了两条常见捷径：一是没有引入 LangChain 一类高层框架，二是没有使用 "
         "sentence-transformers 一类封装好的编码器。原因不是偏好手写，而是环境约束：云端镜像里的 PyTorch 是 "
         "ROCm 定制构建，高层封装会声明对 torch 的版本下限，一旦 pip 判定不满足就会把它替换成 CPU 或 CUDA 轮子，"
         "cuda 可用性立刻变为 False，而实例只给 60 分钟。把依赖压到最小，是让实验能做完的前提。",
         )

    heading(doc, "3.2 全文摄入：三道清洗与实测效果", 2)
    para(doc,
         "PDF 抽出的文本含大量噪声，其中三类会直接损害检索质量，本实践对每一类都写了可验证的规则。"
         "**其一，页眉页脚。**真实论文的页眉带页码且每页不同（如“2 J. Singh”与“4 J. Singh”），"
         "按原文计数无法识别为同一模板。做法是先把边缘行的首尾页码归一化再计数，阈值取页数的四分之一，"
         "实测使一篇 15 页双栏论文识别出的章节数从 21 降到 13，且 13 个全部是有效标题（第 21 个里混入了作者名、"
         "脚注网址与一个孤立的“model”）。**其二，参考文献。**一篇论文末尾几十条引用会被当作正文入库，"
         "把大量无关标题塞进向量库。除按标题行匹配外，另加一条兜底判据：连续 6 行出现年份、et al.、"
         "Proceedings of 一类引用特征时，回溯到该段起点截断。实测修复了另一篇论文中整段引用混入“结论”章的问题。"
         "**其三，表格行。**数值型词占比超过 55% 且词数不少于 6 的行予以丢弃，反向验证表明"
         "“ACC 平均提升 3.81%，ROUGE-L 提升 3.28%”这类结论句不会被误伤。三道清洗合计使 3 篇论文的切片数"
         "从 112 降到 87，减少的 25 个切片全部是噪声。",
         )

    heading(doc, "3.3 技术选型的比较与取舍", 2)
    para(doc,
         "课程 P3 要求至少两个候选方案被比较并说明未选理由。本实践在四个关键位置做了比较，见表 1。",
         )
    add_table(
        doc,
        ["位置", "候选方案", "选择与关键理由"],
        [
            ["嵌入编码", "sentence-transformers / 手写 transformers mean-pooling",
             "选手写（20 行）。sentence-transformers 声明 torch 版本下限，可能替换 ROCm 构建导致 GPU 不可用；"
             "且手写可对加载与编码分段计时"],
            ["向量索引", "FAISS IndexFlatIP / numpy 内积",
             "选 FAISS，但保留 numpy 兜底。语料仅 87 块时二者均可行；保留兜底是为了让“装不上 faiss”不等于演示失败"],
            ["嵌入模型", "multilingual-e5-small(384维) / bge-small-zh-v1.5(512维)",
             "选 e5-small。语料为中英混合，单语中文模型跨语言能力弱；实测字面哈希编码器在中译英检索上相似度仅 0.10 至 0.12"],
            ["生成模型", "Qwen2.5-1.5B / 7B 级模型",
             "选 1.5B。实测带宽 213.2 GB/s 下 1.5B 解码上限 69.2 tok/s、7B 仅 15.2 tok/s、14B 仅 7.6 tok/s，"
             "7B 已在交互门槛边缘"],
        ],
        widths_cm=[2.6, 5.2, 7.0],
        font_pt=8.5,
    )
    caption(doc, "表 1　四个关键位置的技术选型对照", before=6)

    heading(doc, "3.4 云端算力实测与瓶颈分析", 2)
    para(doc,
         "预检脚本在实例上实测了矩阵乘算力、数值误差与显存带宽，结果见表 2。三项矩阵乘均通过，"
         "说明 GPU 内核确实可用——这一点不能只看 cuda 可用性标志。",
         )
    add_table(
        doc,
        ["指标", "实测值", "说明"],
        [
            ["设备", "Radeon 8060S，64.0 GB 统一内存", "20 个工作处理器组（由算力反推实为 40 个计算单元）"],
            ["矩阵乘 float32", "43 ms / 3.2 TFLOP/s", "走普通 SIMD 路径"],
            ["矩阵乘 bfloat16", "5 ms / 30.0 TFLOP/s", "走矩阵核，约为 float32 的 9.4 倍"],
            ["矩阵乘 float16", "4 ms / 31.9 TFLOP/s", "与 bfloat16 同量级"],
            ["相对误差", "bf16 2.84e-03 / fp16 3.55e-04", "均在预算内，故生成选用 bfloat16"],
            ["显存带宽", "213.2 GB/s", "由 512 MB 张量反复拷贝实测"],
            ["1.5B 解码上限", "69.2 tok/s", "= 213.2 GB/s ÷ 3.08 GB 权重"],
            ["嵌入吞吐（热态）", "120.7 块/秒", "0.729 秒 / 88 块（测量时索引规模），三次重复误差小于 0.5%"],
        ],
        widths_cm=[3.4, 5.4, 6.0],
        font_pt=8.5,
    )
    caption(doc, "表 2　云端实测算力基线", before=6)
    para(doc,
         "由表 2 可以算出两个不同性质的瓶颈。以 bfloat16 的 30.0 TFLOP/s 与 213.2 GB/s 相除，"
         "得到 Roofline 平衡点 140.7 FLOP/byte。**预填充阶段**每处理一个 token 约需 2 次浮点运算而读取的权重可被"
         "整个批共享，算术强度约等于输入长度 1790 FLOP/byte，是平衡点的 12.7 倍，因此受**算力**限制："
         "理论上限 9740 tok/s，实测（1790 token / 0.855 秒）2094 tok/s，为峰值的 21%。"
         "**解码阶段**每生成一个 token 只做 2 次浮点运算，却必须把 3.08 GB 权重完整读一遍，"
         "算术强度降至 1 FLOP/byte，比平衡点低 141 倍，因此受**带宽**限制：实测 19.8 至 26.2 tok/s，"
         "为上限的 29% 至 38%。同一个模型、两种瓶颈，这不是调参能改变的结论——优化预填充靠算力，"
         "优化解码只能靠带宽，而带宽是硬件属性。这也解释了为什么在这类统一内存 GPU 上，"
         "7B 已是交互体验边界。",
         )

    heading(doc, "3.5 评测：四组实验与三段失败", 2)
    para(doc,
         "课程 P4 要求至少三个指标、有基线、有失败案例分析。本实践用同一个问题"
         "“固定长度分块会带来什么问题、有哪些改进方案”做了四组对照，见表 3。"
         "指标取四项：目标论文是否排到首位、相似度分布的区分度（首位与末位之差）、"
         "提示词长度、解码速度。基线有两个：一是字面哈希编码器（不使用语义模型），二是强制跨论文与允许单论文两种检索策略。",
         )
    add_table(
        doc,
        ["编号", "变量", "关键结果", "结论"],
        [
            ["E1", "检索条数 k 与提问语言",
             "中文 k=6、英文 k=10、英文 k=3 三档；后两档目标论文 P03 均进入前三，前两名甚至全为其所在章节",
             "k=3 时无关论文占三分之一，回答整体偏移到无关论文主题"],
            ["E2", "编码器：字面哈希 vs e5-small",
             "同一问题，相似度由 0.10 至 0.12 升至 0.80 至 0.86；吞吐由 478.2 块/秒降至 120.7 块/秒",
             "语义模型带来约 7 倍相似度区分度，代价是约 4 倍吞吐"],
            ["E3", "提问语言：中文 vs 英文",
             "中文使目标论文由首位降至第三、四位，相似度区分度由 0.054 收窄到 0.021，命中章节由方法退化为实验设置",
             "跨语言检索是当前主要瓶颈，且不影响“有没有检索到”，只影响“检索到哪一段”"],
            ["E4", "证据中无关论文的占比",
             "占比四分之一时答案混入无关论文的数据；占比三分之一时答案主题整体偏移",
             "呈现明确的剂量反应关系：1.5B 级模型不具备证据相关性判别能力"],
        ],
        widths_cm=[1.2, 3.4, 6.2, 4.0],
        font_pt=8.5,
    )
    caption(doc, "表 3　四组对照实验与失败案例分析", before=6)
    para(doc,
         "必须如实指出，这三组问答的回答内容都不合格。检索正确之后（英文 k=10，目标论文占据前三），"
         "模型仍在回答中引入证据之外的内容，把另一篇论文的推理成本错误归因为“固定分块导致显存耗尽”；"
         "而当无关证据占比升高时，回答会整体转移到无关论文的主题上。据此可以给出一个比“跑通了”更有价值的结论："
         "**检索质量决定回答的上限，模型忠实度决定回答的下限**；对小参数模型而言，后者无法靠扩充证据来弥补。",
         )

    heading(doc, "3.6 复现过程记录与相对已有实现的差异", 2)
    para(doc,
         "复现级要求提交复现日志与差异说明，本节给出两项。表 4 是从云端会话中摘出的原始操作记录，"
         "每条都对应一次真实执行，日期为会话日期，结果列为该次执行的关键输出。",
         )
    add_table(
        doc,
        ["序", "日期", "命令", "结果"],
        [
            ["1", "11-01", "git clone + agent.py --dry-run list",
             "零依赖路径通过，输出“论文库为空”提示，确认仓库完整"],
            ["2", "11-01", "scripts/01_preflight_amd.py",
             "27 项预检全 PASS；带宽 213.2 GB/s、bf16 30.0 TFLOP/s、解码上限 69.2 tok/s"],
            ["3", "11-01", "python3 -m pip install --user -r requirements.txt",
             "安装 18 个包；torch 版本未变（2.9.1+rocm7.13.0），GPU 仍可用"],
            ["4", "11-01", "agent.py search \"tree structured chunking…\" --limit 8",
             "命中 8 条候选并写入 data/candidates/，耗时 0.8 秒"],
            ["5", "11-01", "agent.py --dry-run load 1 2 3",
             "3 篇入库：18/17/15 页，16/12/13 章，共 112 个切片"],
            ["6", "11-01", "agent.py --embedder hashing index",
             "dim 512，478.2 块/秒，faiss 后端，管道自检通过（不依赖模型）"],
            ["7", "11-01", "agent.py --embedder bert index",
             "dim 384；首测 embed_seconds 24.731 秒，独立复测热态 0.729 秒 / 88 块，即 120.7 块/秒（测量时索引规模）"],
            ["8", "11-01", "agent.py ask \"固定文本长度分块会带来什么问题？\"",
             "命中 6 条覆盖 3 篇，提示词 1790 token，首 token 0.855 秒，22.48 tok/s，回答不合格"],
            ["9", "11-03", "rm -rf data/library data/index && --dry-run load 1 2 3",
             "清洗规则升级后重建：16/10/13 章，切片由 112 降至 87，参考文献与表格行被正确剔除"],
        ],
        widths_cm=[0.9, 1.5, 5.6, 6.8],
        font_pt=8,
    )
    caption(doc, "表 4　复现日志（9 条，均为真实执行记录）", before=6)
    para(doc,
         "表 5 说明本实现与常见公开实现之间的差异。这些差异并非方法创新，而是复现过程中因环境约束"
         "与需求细化而产生的工程选择，其中第一、三、四、六项影响了最终结果。",
         )
    add_table(
        doc,
        ["维度", "常见公开实现", "本实现", "影响"],
        [
            ["依赖与编码器", "LangChain / sentence-transformers 封装",
             "手写 transformers mean-pooling（20 行），不引入高层框架",
             "避免 pip 替换 ROCm 版 torch；加载与编码可分段落计时"],
            ["切块方式", "固定长度滑窗切分，返回文档级编号",
             "版面清洗后按章节内切分，每条保留章节名与页码",
             "溯源从“某篇论文”细化到“第几章第几页”"],
            ["多文档检索", "朴素 top-k",
             "先按论文分配覆盖配额，再做 MMR 去冗余",
             "保证回答至少跨两篇论文，但也引入无关证据（见 3.5 节失败分析）"],
            ["语料清洗", "通常未处理参考文献与表格",
             "页眉归一化计数、引用密度兜底裁剪、数值行过滤",
             "切片 112 降至 87，减少的 25 个全为噪声"],
            ["评测", "以运行截图说明可用",
             "4 组对照 + 2 个基线 + 3 段失败案例分析",
             "结论可量化，且包含反例"],
            ["算力分析", "一般不涉及",
             "按 Roofline 区分预填充（算力受限）与解码（带宽受限）",
             "给出 1.5B 至 14B 的解码速度外推"],
        ],
        widths_cm=[2.3, 4.0, 4.6, 3.9],
        font_pt=8,
    )
    caption(doc, "表 5　本实现与常见公开实现的差异", before=6)

    heading(doc, "3.7 工程缺陷的自我审查", 2)
    para(doc,
         "预演结束后对全部源码做了一轮审查，共发现 12 个缺陷并修复、4 个记录未修。修复项中影响最大的是"
         "配置文件未接线：18 个常量里只有 3 个真正生效，修改嵌入模型名或切块长度不会产生任何效果，"
         "若不加核查，后续消融会记录出错误的实验数据；其次是分段计时埋点错位，模型加载被计入编码耗时，"
         "使嵌入吞吐被低估 34 倍。另有流式生成等待无超时（GPU 挂起会导致进程永久阻塞）、"
         "索引失效判定仅比较切片总数（重载同一论文后可能新旧错配）等。记录未修的四项为："
         "遗留语料模块在产线未被引用、注册表写入缺少并发保护、手工添加论文的去重失效、"
         "表格过滤规则对中文行无效。保留它们并写入文档，是因为“知道自己哪里没修”比“声称全部修完”更可核查。",
         )

    heading(doc, "4 反思与迁移", 1)
    para(doc,
         "**原以为“跑通即成功”；现在认为，跑通只证明链路存在，不证明它有用。**课程开始时我把目标定为"
         "“在云端把整条链路跑通并截图”，这个判断在第一次拿到回答时就被推翻了：链路全绿，回答却是错的。"
         "真正决定成色的是另一个判断——检索命中之后，模型会不会老老实实只用证据。",
         )
    para(doc,
         "**AI 在我这里失效了，而且失效的方式很典型。**调试检索效果时，AI 建议“增大 k 以提升召回”，"
         "理由是召回率越高答案越可能包含正确答案。我照着做了（k 从 6 提到 10），但实测发现真正的问题不是"
         "召回不足而是干扰过多：k=3 时无关证据占三分之一，答案整体偏移；k=10 时无关证据占四成，"
         "答案反而混入更多无关数据。失效的原因是 AI 把“召回率”当作单调有益的指标，"
         "而检索系统里“多召回”与“少噪声”是一对相互冲突的目标，这个权衡属于隐性知识，"
         "只能靠本语料上的对照实验获得，不能由常识推出。这也让我意识到，AI 给出的建议即便是通行做法，"
         "也必须用自己数据的一段反例去校验。",
         )
    para(doc,
         "**从机理上看，还有一处约束是调参绕不过去的。**解码阶段的算术强度只有 1 FLOP/byte，"
         "比 Roofline 平衡点 140.7 低两个数量级，因此速度由带宽直接封顶；这不是 kernel 写得不够好，"
         "而是自回归解码“每 token 读一遍全部权重”的机理决定的。同理，64 GB 统一内存不是独立显存，"
         "系统进程与 KV 缓存会与模型争带宽，这属于端侧约束，必须在算力规划里显式扣减，"
         "而不能按独立显存的直觉估容量。",
         )
    para(doc,
         "**与文献的判断有分歧，我不完全同意。**Liu 等[3]报告相关信息落在长上下文中部时性能显著下降，"
         "隐含的推论是“把相关段落排到前面就能解决”。本实践的结果不支持这个推论：英文 k=3 时目标论文的"
         "两个章节已排在前两位，1.5B 模型仍然引入了证据之外的内容。因此位置效应之外还存在一项模型容量约束，"
         "排序优化只能改善上限，不能抬高下限。",
         )
    para(doc,
         "**接下来要做的三件事，都带对象与时间。**其一，11 月 15 日前在云端实例内把 CCL 的 5 篇中文论文"
         "按同一流程入库，验证中文全文的分节规则（当前库内 3 篇均为英文，中文链路尚未在真实 PDF 上跑过）。"
         "其二，11 月 22 日前为检索增加查询翻译环节，用同一个 1.5B 模型把中文问题译为英文再检索，"
         "以消除 E3 暴露出的跨语言退化。其三，11 月 30 日前补齐 LICENSE 文件与 3 分钟演示视频，"
         "使交付物与自评的复现级交付清单一致。",
         )

    heading(doc, "5 结论与后续", 1)
    para(doc, "本实践可以给出三条结论。")
    para(doc,
         "第一，**全文级检索增强在小参数模型上是可行的**：在 64 GB 统一内存的 GPU 上，"
         "1.5B 模型与 118M 嵌入模型同时常驻，3 篇论文 87 个切片建索引 0.73 秒、单次问答首 token 延迟 0.86 秒，"
         "满足交互使用。", indent=True)
    para(doc,
         "第二，**瓶颈定位比优化手段更重要**：同一台设备上预填充受算力限制（实测为峰值 21%）、"
         "解码受带宽限制（实测为上限 29% 至 38%），若不区分二者，优化方向会整体错误。", indent=True)
    para(doc,
         "第三，**RAG 的可靠性下限由模型忠实度决定**：证据中无关论文占比从四分之一升到三分之一，"
         "回答就从“混入错误数据”恶化到“主题整体偏移”，说明小模型没有证据相关性判别能力。", indent=True)
    para(doc,
         "下一步只做一件事：在补充中文语料与查询翻译之后，重跑 E3 与 E4 两组实验，"
         "检验“跨语言退化消除后，忠实度是否随之改善”。若能改善，说明下限主要来自检索；"
         "若不能，则确认下限由模型容量决定，届时需要在 7B 级模型上重做同一组实验。",
         )

    heading(doc, "6 参考文献", 1)
    refs = [
        "Lewis P, Perez E, Piktus A, et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020. arXiv:2005.11401.",
        "Karpukhin V, Oğuz B, Min S, et al. Dense Passage Retrieval for Open-Domain Question Answering[C]//Proceedings of EMNLP. 2020. arXiv:2004.04906.",
        "Liu N F, Lin K, Hewitt J, et al. Lost in the Middle: How Language Models Use Long Contexts[J]. Transactions of the Association for Computational Linguistics (TACL), 2023. arXiv:2307.03172.",
        "Gao Y, Xiong Y, Gao X, et al. Retrieval-Augmented Generation for Large Language Models: A Survey[J]. arXiv preprint, 2023. arXiv:2312.10997.",
        "Chen J, Xiao S, Zhang P, et al. M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation[J]. arXiv preprint, 2024. arXiv:2402.03216.",
        "Kwon W, Li Z, Zhuang S, et al. Efficient Memory Management for Large Language Model Serving with PagedAttention[C]//Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP). 2023. arXiv:2309.06180.",
        "Frantar E, Ashkboos S, Hoefler T, et al. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers[C]//International Conference on Learning Representations (ICLR). 2023. arXiv:2210.17323.",
        "Jiang Y, Wang P, Feng Y, et al. 面向工艺规范的树结构检索增强生成方法研究[C]//Proceedings of the 24th China National Conference on Computational Linguistics (CCL). 2025: 143-155. aclanthology.org/2025.ccl-1.12.",
        "Li D, Yuan Z, Che C. 基于检索增强生成的两阶段常识推理方法[C]//Proceedings of CCL. 2025. aclanthology.org/2025.ccl-1.13.",
        "Li Y, Chen T, Li Y, et al. 基于检索增强思维提示的汉语框架语义解析方法[C]//Proceedings of CCL. 2025. aclanthology.org/2025.ccl-1.15.",
        "Yin Y, Liu Y, Wang Y, et al. 基于汉语字词资源的检索增强生成与应用评估[C]//Proceedings of the 23rd China National Conference on Computational Linguistics (CCL). 2024: 27-45. aclanthology.org/2024.ccl-1.3.",
        "Man Z, Zhang Y, Chen Y, et al. 多领域翻译中语义消歧的话题方向盘方法[C]//Proceedings of CCL. 2025. aclanthology.org/2025.ccl-1.53.",
        "Chen J, Xiao S, Zhang P, et al. BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings[J]. arXiv preprint, 2024. (同文献[5]的预印本编号).",
        "Dao T, Fu D, Ermon S, et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness[C]//Advances in Neural Information Processing Systems (NeurIPS). 2022. arXiv:2205.14135.",
        "Williams S, Waterman A, Patterson D. Roofline: An Insightful Visual Performance Model for Multicore Architectures[J]. Communications of the ACM, 2009, 52(4): 65-76.",
        "Hu E J, Shen Y, Wallis P, et al. LoRA: Low-Rank Adaptation of Large Language Models[C]//International Conference on Learning Representations (ICLR). 2022. arXiv:2106.09685.",
    ]
    for i, ref in enumerate(refs, start=1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.25
        pf.space_after = Pt(2)
        pf.left_indent = Pt(21)
        pf.first_line_indent = Pt(-21)
        set_font(p.add_run(f"[{i}] {ref}"), size=9)

    heading(doc, "7 附录 AI 使用声明", 1)
    para(doc,
         "按课程 9.1 的三色清单，本实践中 AI 工具的使用情况见表 6。所有由 AI 生成的文字"
         "均经过本人重写与数据核验，正文中的全部实测数字来自本地与云端脚本输出，可在仓库 results/ 与 "
         "docs/ 下逐项复核。",
         )
    add_table(
        doc,
        ["环节", "工具与版本", "用途", "提示词要点", "采纳程度", "人工核验方式"],
        [
            ["需求梳理", "DeepSeek Harness (2026-11)", "梳理论文智能体的功能边界",
             "列出论文问答系统需要哪几个模块", "仅作结构参考，模块划分由本人按实际代码调整",
             "逐模块核对源码是否真实存在"],
            ["代码生成", "DeepSeek Harness (2026-11)", "生成模块骨架与测试用例",
             "按给定接口实现分节、切块与检索", "骨架采纳，关键算法重写并加注释",
             "226 项断言本地实跑，5 套测试全绿"],
            ["文献检索", "arXiv API / ACL Anthology", "检索候选论文与核对出处",
             "按关键词检索检索增强生成方向", "线索采纳，摘要与出处逐篇核对原始页面",
             "逐篇打开 abs 页与 anthology 页面比对标题与摘要"],
            ["数据分析", "Python 3.12 + numpy", "计算 Roofline 与场景外推",
             "按带宽与权重字节数推算解码上限", "公式采纳，参数取自预检实测",
             "results/preflight.json 原始值可复算"],
            ["文本润色", "DeepSeek Harness (2026-11)", "调整段落语序与术语一致性",
             "在不改变数据的前提下润色", "局部采纳，全部结论句本人重写",
             "逐段比对数据与结论是否对应"],
        ],
        widths_cm=[2.2, 3.2, 3.4, 3.4, 2.8, 2.8],
        font_pt=8,
    )
    caption(doc, "表 6　AI 使用声明", before=6)
    para(doc, "AI 生成内容占全文比例（估计）：约 15%（主要为代码骨架与文字润色，结论与反思由本人完成）。")
    para(doc, "使用 AI 生成图表：否（图 1 由 matplotlib 脚本自绘，脚本见 tools/make_fig_arch.py）。")
    para(doc, "开源档位自评：复现级（README 1357 字 ≥ 800 字；复现日志 9 条见表 4；与原工作差异 6 点见表 5）。")
    para(doc,
         "诚信声明：本报告的分析、结论与对策均由本人独立完成，所有引用真实可查；如有不实，"
         "愿承担学术不端责任。", indent=True)


def count_chinese(doc):
    """统计 1 问题与定位 到 6 参考文献 之间的中文字符数。"""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    body = doc.element.body
    counting = False
    buf = []
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, doc)
            txt = p.text.strip()
            style = (p.style.name or "").lower()
            if style.startswith("heading 1"):
                if txt.startswith("1 ") or txt.startswith("1 "):
                    counting = True
                elif txt.startswith("6 "):
                    break
            if counting:
                buf.append(txt)
        elif child.tag.endswith("}tbl") and counting:
            t = Table(child, doc)
            for row in t.rows:
                for cell in row.cells:
                    buf.append(cell.text)
    text = "".join(buf)
    return len(re.findall(r"[\u4e00-\u9fff]", text))


if __name__ == "__main__":
    if not os.path.exists(TPL):
        sys.exit(f"找不到底板：{TPL}")
    doc = Document(TPL)
    doc.add_page_break()
    build(doc)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    d2 = Document(OUT)
    n = count_chinese(d2)
    print(f"写出 {OUT}  ({os.path.getsize(OUT)} 字节)")
    print(f"正文中文字符数（第1章至参考文献前）：{n}")
    print(f"段落数 {len(d2.paragraphs)}  表格数 {len(d2.tables)}")
