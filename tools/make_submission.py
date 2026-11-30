# -*- coding: utf-8 -*-
"""打包提交用的「源文件 zip」。

用法：
    python tools/make_submission.py                      # 用默认的报告文件
    python tools/make_submission.py 另一个报告.docx        # 指定填好封面的最终稿

产物：report/S202688155_丁泽新_实践_源文件.zip
"""

import os
import sys
import zipfile

STUDENT_ID = "S202688155"
NAME = "丁泽新"
TYPE = "实践"
ZIP_NAME = f"{STUDENT_ID}_{NAME}_{TYPE}_源文件.zip"
OUT = os.path.join("report", ZIP_NAME)
REPO = "https://github.com/dabidoudou/paper-agent-amd"
VIDEO_FILE = "video_link.txt"          # 一行一个视频地址；不存在则写占位

DEFAULT_REPORT = os.path.join("report", "结课报告_正文初稿.docx")

# (打包内路径, 本地路径)
ITEMS = [
    ("README.md", "README.md"),
    ("LICENSE", "LICENSE"),
    ("repo_link.txt", None),          # 运行时生成
    ("media/fig1_architecture.png", os.path.join("media", "fig1_architecture.png")),
    ("tools/make_fig_arch.py", os.path.join("tools", "make_fig_arch.py")),
    ("tools/build_report.py", os.path.join("tools", "build_report.py")),
    ("tools/build_statement.py", os.path.join("tools", "build_statement.py")),
    ("tools/check_report.py", os.path.join("tools", "check_report.py")),
    ("docs/architecture.md", os.path.join("docs", "architecture.md")),
    ("docs/compute_plan.md", os.path.join("docs", "compute_plan.md")),
    ("docs/experiment.md", os.path.join("docs", "experiment.md")),
]


def main():
    report = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REPORT
    if not os.path.exists(report):
        sys.exit(f"找不到报告文件：{report}")

    os.makedirs("report", exist_ok=True)
    video = "待上传后填写"
    if os.path.exists(VIDEO_FILE):
        with open(VIDEO_FILE, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        if lines:
            video = lines[0]
    missing = []
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        # 仓库链接与视频链接
        z.writestr(
            "repo_link.txt",
            f"代码仓库（公开可访问）：{REPO}\n演示视频：{video}\n",
        )
        # 报告可编辑源文件
        z.write(report, f"report/{os.path.basename(report)}")
        # 其余材料
        for arc, local in ITEMS:
            if local is None:
                continue
            if not os.path.exists(local):
                missing.append(local)
                continue
            z.write(local, arc)

    print(f"写出 {OUT}  ({os.path.getsize(OUT) / 1024:.1f} KB)")
    with zipfile.ZipFile(OUT) as z:
        for info in z.infolist():
            print(f"  {info.file_size:>9,}  {info.filename}")
    if missing:
        print("\n⚠ 未找到（已跳过）：" + "、".join(missing))
    print(f"\n仓库链接：{REPO}")
    print(f"视频链接：{video}")


if __name__ == "__main__":
    main()
