# -*- coding: utf-8 -*-
"""生成《学号_姓名_声明表.docx》—— 课程三件套之三。

内容须与报告第 7 章「附录 AI 使用声明」的表 6 完全一致（规范 2.1）。
签名与日期留空，由作者手签。
"""

import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

STUDENT_ID = "S202688155"
NAME = "丁泽新"
COURSE = "《人工智能技术科研应用实践》"
OUT_DIR = "report"
OUT = os.path.join(OUT_DIR, f"{STUDENT_ID}_{NAME}_声明表.docx")

CN = "宋体"
CN_H = "黑体"
LAT = "Times New Roman"

ROWS = [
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
]


def set_font(run, size=10.5, cn=CN, latin=LAT, bold=False):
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


def para(doc, text, size=10.5, cn=CN, bold=False, align=None,
         space_before=0, space_after=4, line=1.4):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = line
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    set_font(p.add_run(text), size=size, cn=cn, bold=bold)
    return p


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.8)
    sec.right_margin = Cm(2.8)

    para(doc, "AI 使用声明表", size=18, cn=CN_H, bold=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_before=0, space_after=10)
    para(doc, f"{COURSE}结课报告（实践轨）", size=10.5,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)

    for line in (
        f"学　　号：{STUDENT_ID}",
        f"姓　　名：{NAME}",
        "报告题目：面向学术文献证据核对的检索增强问答系统：复现与工程改进",
        "开源档位：复现级",
    ):
        para(doc, line, size=10.5, space_after=3)

    para(doc, "一、AI 使用情况", size=12, cn=CN_H, bold=True,
         space_before=10, space_after=6)

    header = ["环节", "工具与版本", "用途", "提示词要点", "采纳程度", "人工核验方式"]
    table = doc.add_table(rows=1 + len(ROWS), cols=6)
    try:
        table.style = doc.styles["Table Grid"]
    except KeyError:
        pass
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ci, name in enumerate(header):
        cell = table.cell(0, ci)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        set_font(p.add_run(name), size=9, cn=CN_H, bold=True)
    for ri, row in enumerate(ROWS, start=1):
        for ci, val in enumerate(row):
            cell = table.cell(ri, ci)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            set_font(p.add_run(val), size=9)

    widths = [1.8, 2.9, 3.0, 3.2, 3.2, 3.2]
    for ci, w in enumerate(widths):
        for r in table.rows:
            r.cells[ci].width = Cm(w)

    para(doc, "二、用量与工具说明", size=12, cn=CN_H, bold=True,
         space_before=12, space_after=6)
    para(doc, "AI 生成内容占全文比例（估计）：约 15%"
              "（主要为代码骨架与文字润色，结论与反思由本人独立完成）。", space_after=4)
    para(doc, "使用 AI 生成图表：否。图 1 由 matplotlib 脚本自绘，生成脚本随源文件提交"
              "（tools/make_fig_arch.py）。", space_after=4)
    para(doc, "开源档位自评：复现级"
              "（README 1357 字 ≥ 800 字；复现日志 9 条；与原工作差异 6 点，均见报告正文）。", space_after=4)

    para(doc, "三、诚信声明", size=12, cn=CN_H, bold=True,
         space_before=12, space_after=6)
    para(doc,
         "本报告的分析、结论与对策均由本人独立完成，所有引用真实可查；"
         "文中全部实测数据来自本地与云端脚本输出，可在公开仓库的 results/ 与 docs/ 目录下逐项复核。"
         "如有不实，愿承担学术不端责任。", space_after=18)

    para(doc, "签名：＿＿＿＿＿＿＿＿＿＿＿＿　　　　日期：＿＿＿＿年＿＿月＿＿日",
         size=11, space_before=10)

    os.makedirs(OUT_DIR, exist_ok=True)
    doc.save(OUT)
    print(f"写出 {OUT}  ({os.path.getsize(OUT):,} 字节)")
    print(f"  学号 {STUDENT_ID} / 姓名 {NAME} / 声明条目 {len(ROWS)} 条")


if __name__ == "__main__":
    main()
