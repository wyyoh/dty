from __future__ import annotations

import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt
from PIL import Image, ImageDraw, ImageFont


SRC = Path(
    r"E:\xwechat_files\wxid_iwxfgqiadyox22_e5b1\msg\attach\940e6c13484256365c8b9a2f95b2f16a\2026-06\Rec\2e7c87050fb5f33a\F\0\论文v2.docx"
)
OUT_DIR = Path(r"E:\研究生\dty\shiyan_v3\output\论文v2_批注修改")
WORK_DOCX = OUT_DIR / "论文v2_批注修改_含批注中间稿.docx"
IMAGE7_ORIG = OUT_DIR / "media" / "image7.png"
IMAGE7_REVISED = OUT_DIR / "media" / "image7_中文纵坐标.png"
FONT_EAST_ASIA = "SimSun"
FONT_ASCII = "Times New Roman"


CN_ABSTRACT = (
    "摘  要：弱网环境下，电子公文等敏感数据传输易受高时延、高丢包和带宽受限影响，"
    "现有固定压缩、分片与加密策略难以兼顾传输效率和安全约束。为解决该问题，本文提出一种"
    "压缩–分片–加密协同优化方法ACFE（Adaptive Compression–Fragmentation–Encryption）。"
    "该方法以文件大小、网络状态（带宽、往返时延（RTT）、丢包率）和业务安全等级为输入，"
    "建立包含压缩耗时、分片开销、加密开销、正常传输时延、期望重传时延及接收端恢复时延的端到端总时延模型。"
    "在满足国密SM4安全等级硬约束的前提下，快速选择使总时延最小的联合优化策略。"
    "仿真实验结果表明，与固定配置、传输控制协议/传输层安全协议（TCP/TLS）、QUIC协议及单一模块优化方案相比，"
    "ACFE在中大文件、高丢包和高RTT条件下能显著降低传输时延并提高吞吐率，同时严格满足安全要求。"
    "参数标定实验验证了模型关键参数的合理性。该方法为弱网环境下的应用层安全文件传输提供了有效的协同优化解决方案。"
)

EN_ABSTRACT = (
    "Abstract: In weak-network environments, the secure transmission of sensitive data such as electronic official documents "
    "is often constrained by high latency, high packet loss, and limited bandwidth, while fixed compression, fragmentation, "
    "and encryption strategies struggle to balance transmission efficiency with security constraints. To address this problem, "
    "this paper proposes an Adaptive Compression–Fragmentation–Encryption (ACFE) method. This method takes file size, network "
    "status (bandwidth, Round Trip Time (RTT), packet loss rate), and business security level as inputs to establish an "
    "end-to-end total delay model encompassing compression time, fragmentation overhead, encryption overhead, normal "
    "transmission delay, expected retransmission delay, and receiver recovery delay. Under the premise of meeting the hard "
    "constraints of the national cryptographic standard SM4 security level, it quickly selects a joint optimization strategy "
    "that minimizes the total delay. Simulation experimental results demonstrate that, compared with fixed configurations, "
    "Transmission Control Protocol/Transport Layer Security (TCP/TLS), QUIC, and single-module optimization schemes, ACFE "
    "significantly reduces transmission delay and improves throughput under conditions of medium to large files, high packet "
    "loss, and high RTT, while strictly meeting security requirements. Parameter calibration experiments verify the rationality "
    "of key model parameters. This method provides an effective collaborative optimization solution for application-layer "
    "secure file transmission in weak network environments."
)


def set_run_fonts(run, size_pt: float | None = None) -> None:
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    run.font.name = FONT_ASCII
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = r_pr._add_rFonts()
    r_fonts.set(qn("w:ascii"), FONT_ASCII)
    r_fonts.set(qn("w:hAnsi"), FONT_ASCII)
    r_fonts.set(qn("w:eastAsia"), FONT_EAST_ASIA)


def replace_paragraph_text(paragraph, text: str) -> None:
    for run in list(paragraph.runs):
        run._element.getparent().remove(run._element)
    run = paragraph.add_run(text)
    set_run_fonts(run)


def revise_docx_text_and_tables() -> None:
    doc = Document(SRC)

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text.startswith("摘  要："):
            replace_paragraph_text(paragraph, CN_ABSTRACT)
        elif text.startswith("Abstract:"):
            replace_paragraph_text(paragraph, EN_ABSTRACT)
        elif text.startswith("尽管TCP/TLS与QUIC"):
            paragraph.text = text.replace(
                "尽管TCP/TLS与QUIC等通用安全传输协议",
                "尽管传输控制协议/传输层安全协议（TCP/TLS）与QUIC等通用安全传输协议",
                1,
            )
            for run in paragraph.runs:
                set_run_fonts(run)
        elif text.startswith("传输协议层优化方面，TCP/TLS提供"):
            paragraph.text = text.replace(
                "传输协议层优化方面，TCP/TLS提供可靠传输与加密基础",
                "传输协议层优化方面，传输控制协议/传输层安全协议（TCP/TLS）提供可靠传输与加密基础",
                1,
            )
            for run in paragraph.runs:
                set_run_fonts(run)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        set_run_fonts(run, 9)

    doc.save(WORK_DOCX)


def revise_figure_6_y_axis() -> None:
    image = Image.open(IMAGE7_ORIG).convert("RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image)

    # Remove only the old y-axis label area; preserve tick labels and the axis itself.
    draw.rectangle((8, int(height * 0.18), 48, int(height * 0.78)), fill="white")

    font_path = Path(r"C:\Windows\Fonts\simhei.ttf")
    font = ImageFont.truetype(str(font_path), 27)
    label = "传输时延 (s)"
    bbox = draw.textbbox((0, 0), label, font=font)
    label_img = Image.new("RGBA", (bbox[2] - bbox[0] + 8, bbox[3] - bbox[1] + 8), (255, 255, 255, 0))
    label_draw = ImageDraw.Draw(label_img)
    label_draw.text((4, 4), label, fill=(0, 0, 0, 255), font=font)
    label_rotated = label_img.rotate(90, expand=True)
    x = 12
    y = (height - label_rotated.height) // 2
    image.paste(label_rotated.convert("RGB"), (x, y), label_rotated)
    image.save(IMAGE7_REVISED)


def replace_docx_media() -> None:
    tmp_docx = WORK_DOCX.with_suffix(".media.tmp.docx")
    with ZipFile(WORK_DOCX, "r") as zin, ZipFile(tmp_docx, "w", compression=ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "word/media/image7.png":
                zout.write(IMAGE7_REVISED, item.filename)
            else:
                zout.writestr(item, zin.read(item.filename))
    shutil.move(tmp_docx, WORK_DOCX)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    revise_docx_text_and_tables()
    revise_figure_6_y_axis()
    replace_docx_media()
    print(WORK_DOCX)
    print(IMAGE7_REVISED)


if __name__ == "__main__":
    main()
