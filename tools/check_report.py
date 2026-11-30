# -*- coding: utf-8 -*-
"""对生成的结课报告 docx 做交付前体检（按 check-docx 清单）。"""

import re
import sys
import zipfile
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"

PATH = sys.argv[1] if len(sys.argv) > 1 else "report/结课报告_正文初稿.docx"
SEVEN = ["问题与定位", "现状与证据", "主体论证", "反思与迁移", "结论与后续", "参考文献", "附录 AI 使用声明"]

problems = []


def say(tag, msg):
    print(f"[{tag}] {msg}")
    if tag in ("FAIL", "WARN"):
        problems.append((tag, msg))


z = zipfile.ZipFile(PATH)
names = z.namelist()

# 1 zip 完整性
say("OK" if z.testzip() is None else "FAIL", f"zip CRC: {'ok' if z.testzip() is None else 'bad'}")
dups = sorted({n for n in names if names.count(n) > 1})
say("OK" if not dups else "FAIL", f"重名条目: {dups or '无'}")

# 2 XML 合法性
bad = []
for n in names:
    if n.endswith(".xml") or n.endswith(".rels"):
        try:
            ET.fromstring(z.read(n))
        except ET.ParseError as exc:
            bad.append((n, exc))
say("OK" if not bad else "FAIL", f"XML 解析: {'全部通过' if not bad else bad}")

doc = ET.fromstring(z.read("word/document.xml"))

# 3 图片关系链
rels = ET.fromstring(z.read("word/_rels/document.xml.rels"))
relmap = {r.get("Id"): r.get("Target") for r in rels}
embeds = {e.get(R + "embed") for e in doc.iter() if e.get(R + "embed")}
missing_map = [e for e in embeds if e not in relmap]
missing_file = [relmap[e] for e in embeds if e in relmap and ("word/" + relmap[e]) not in names]
say("OK" if not missing_map and not missing_file else "FAIL",
    f"图片关系: embeds={len(embeds)} 缺映射={missing_map or '无'} 缺文件={missing_file or '无'}")

# 4 样式引用
sroot = ET.fromstring(z.read("word/styles.xml"))
sids = {s.get(W + "styleId") for s in sroot.findall(W + "style")}
used = {p.get(W + "val") for p in doc.iter(W + "pStyle")}
lack = sorted(used - sids)
say("OK" if not lack else "FAIL", f"样式引用: {sorted(used)} -> 缺 {lack or '无'}")

# 5 方框字符与字面残留
#    注意：封面模板自带的填空占位符（****）与全角空格（U+3000）不算问题——
#    前者要用户替换成学号姓名，后者是模板与评分标准规定的题注格式（“图 1　说明”）。
text = "".join(t.text or "" for t in doc.iter(W + "t"))
tmpl = ""
tpl_path = "封面模板.docx"
try:
    tz = zipfile.ZipFile(tpl_path)
    tdoc = ET.fromstring(tz.read("word/document.xml"))
    tmpl = "".join(t.text or "" for t in tdoc.iter(W + "t"))
except Exception:
    pass
for cp, nm in ((0x3000, "全角空格"), (0xA0, "不换行空格")):
    total = text.count(chr(cp))
    in_tpl = tmpl.count(chr(cp))
    own = total - in_tpl
    say("OK" if own <= 0 else "WARN",
        f"{nm}(U+{cp:04X}): 全文 {total} 处，模板自带 {in_tpl} 处，本次新增 {max(own, 0)} 处（题注用全角空格符合规范）")
for cp, nm in ((0x302, "组合扬抑符"), (0x303, "组合波浪"), (0x221A, "纯文本根号")):
    c = text.count(chr(cp))
    say("OK" if c == 0 else "FAIL", f"方框字符 {nm}(U+{cp:04X}): {c} 处")
stars = text.count("**") - tmpl.count("**")
say("OK" if stars <= 0 else "FAIL",
    f"字面 ** 残留: 全文 {text.count('**')} 处，模板占位符 {tmpl.count('**')} 处，本次新增 {max(stars, 0)} 处")
say("OK" if "$" not in text else "FAIL", f"字面 $ 残留: {text.count('$')}")

# 6 七个固定标题（按文字匹配，不依赖样式——手工排版后样式 ID 会变，
#   而机器切段依赖的是标题文字本身）
all_paras = ["".join(x.text or "" for x in p.iter(W + "t")).strip() for p in doc.iter(W + "p")]
h1_style = []
for p in doc.findall(W + "body/" + W + "p"):
    st = p.find(W + "pPr/" + W + "pStyle")
    if st is not None and st.get(W + "val") in ("3",):
        t = "".join(x.text or "" for x in p.iter(W + "t")).strip()
        if t:
            h1_style.append(t)
say("OK", f"样式为标题 1 的段落 {len(h1_style)} 个（仅供参照，机检以文字为准）")

found = 0
for want in SEVEN:
    hit = [s for s in all_paras if want in s and len(s) <= len(want) + 6]
    if hit:
        found += 1
    say("OK" if hit else "FAIL",
        f"  固定标题「{want}」: {hit[0] if hit else '缺失'}")
say("OK" if found == 7 else "FAIL", f"七个固定标题齐备：{found}/7")

# 7 图/表题注与正文引用
paras = ["".join(x.text or "" for x in p.iter(W + "t")).strip() for p in doc.iter(W + "p")]
figs = sorted({int(m.group(1)) for s in paras if (m := re.match(r"^图\s*(\d+)", s))})
tabs = sorted({int(m.group(1)) for s in paras if (m := re.match(r"^表\s*(\d+)", s))})
n_cap = len(figs) + len(tabs)
say("OK" if n_cap >= 3 else "FAIL", f"图表合计 {n_cap} 个（图 {figs} 表 {tabs}，要求 ≥3）")
body = "\n".join(s for s in paras if not re.match(r"^[图表]\s*\d", s))
ref_f = sorted({int(x) for x in re.findall(r"如图\s*(\d+)", body)})
ref_t = sorted({int(x) for x in re.findall(r"见表\s*(\d+)", body)})
say("OK" if set(ref_f) <= set(figs) else "FAIL", f"图引用 {ref_f} 实际 {figs}")
say("OK" if set(ref_t) <= set(tabs) else "FAIL", f"表引用 {ref_t} 实际 {tabs}")
uncited_f = sorted(set(figs) - set(ref_f))
uncited_t = sorted(set(tabs) - set(ref_t))
say("WARN" if (uncited_f or uncited_t) else "OK",
    f"未被正文引用的图表: 图{uncited_f} 表{uncited_t}")

# 8 参考文献条数与引用号
refs = [s for s in paras if re.match(r"^\[\d+\]", s)]
cited = set()
for m in re.finditer(r"\[(\d+(?:\s*[,、\-]\s*\d+)*)\]", body):
    for part in re.split(r"[,、\-]", m.group(1)):
        if part.strip().isdigit():
            cited.add(int(part.strip()))
say("OK" if len(refs) >= 15 else "FAIL", f"参考文献 {len(refs)} 条（要求 ≥15）")
say("OK" if not [i for i in range(1, len(refs) + 1) if i not in cited] else "WARN",
    f"未被引用的文献: {[i for i in range(1, len(refs)+1) if i not in cited] or '无'}")

# 近 3 年占比（2023 起）
recent = sum(1 for s in refs if re.search(r"\b(202[3-6])\b", s))
ratio = recent / len(refs) if refs else 0
say("OK" if ratio >= 0.6 else "FAIL",
    f"近 3 年文献 {recent}/{len(refs)} = {ratio:.0%}（要求 ≥60%）")

# 9 中文字数
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

d = Document(PATH)
counting, buf = False, []
for child in d.element.body.iterchildren():
    if child.tag.endswith("}p"):
        p = Paragraph(child, d)
        t = p.text.strip()
        if (p.style.name or "").lower().startswith("heading 1"):
            if re.match(r"^1\s", t):
                counting = True
            elif re.match(r"^6\s", t):
                break
        if counting:
            buf.append(t)
    elif child.tag.endswith("}tbl") and counting:
        for row in Table(child, d).rows:
            for cell in row.cells:
                buf.append(cell.text)
cn = len(re.findall(r"[\u4e00-\u9fff]", "".join(buf)))
say("OK" if cn >= 2500 else "FAIL", f"正文中文字符 {cn}（要求 ≥2500）")

# 10 反思章字数
refl, on = [], False
for s in paras:
    if "反思与迁移" in s and len(s) < 20:
        on = True
        continue
    if on and re.match(r"^5\s", s):
        break
    if on:
        refl.append(s)
refl_cn = len(re.findall(r"[\u4e00-\u9fff]", "".join(refl)))
say("OK" if refl_cn >= 400 else "FAIL", f"反思与迁移章中文字符 {refl_cn}（要求 ≥400）")

print("\n" + "=" * 60)
fails = [p for p in problems if p[0] == "FAIL"]
warns = [p for p in problems if p[0] == "WARN"]
print(f"FAIL {len(fails)} 项 / WARN {len(warns)} 项")
for t, m in problems:
    print(f"  [{t}] {m}")
sys.exit(1 if fails else 0)
