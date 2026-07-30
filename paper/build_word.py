from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIGURE_DIR = ROOT / "results" / "figures"
OUT_DIR = PAPER_DIR / "build"
OUT_PATH = OUT_DIR / "acfe_besti_journal_draft.docx"
EQUATION_DIR = OUT_DIR / "equations"


def set_run_font(run, size: int | float | None = None, bold: bool = False, italic: bool = False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    if size is not None:
        run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def set_paragraph_font(paragraph, size: int | float = 10.5):
    for run in paragraph.runs:
        set_run_font(run, size=size)


def set_cell_text(cell, text: str, bold: bool = False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    run = p.add_run(text)
    set_run_font(run, size=9, bold=bold)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_margins(cell, top=90, start=90, bottom=90, end=90)


def set_cell_margins(cell, top=80, start=80, bottom=80, end=80):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def shade_cell(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_table_borders(table, color="9E9E9E", size="6"):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = tblPr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblPr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_column_widths(table, widths_cm: list[float]):
    for row in table.rows:
        for idx, width in enumerate(widths_cm):
            if idx < len(row.cells):
                row.cells[idx].width = Cm(width)


def add_body_paragraph(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    set_run_font(run, size=10.5)
    return p


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8 if level == 1 else 5)
    p.paragraph_format.space_after = Pt(4)
    p.style = doc.styles[f"Heading {level}"]
    run = p.add_run(text)
    set_run_font(run, size=14 if level == 1 else 12, bold=True)
    return p


def render_latex_equation(latex_source: str) -> Path | None:
    """Render one LaTeX display equation to a PNG image for stable Word output."""
    EQUATION_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(latex_source.encode("utf-8")).hexdigest()[:12]
    tex_path = EQUATION_DIR / f"eq_{digest}.tex"
    pdf_path = EQUATION_DIR / f"eq_{digest}.pdf"
    png_path = EQUATION_DIR / f"eq_{digest}.png"
    if png_path.exists():
        return png_path

    tex_path.write_text(
        "\n".join(
            [
                r"\documentclass[preview,border=3pt]{standalone}",
                r"\usepackage{amsmath,amssymb}",
                r"\begin{document}",
                rf"\[{latex_source}\]",
                r"\end{document}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [
                "xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={EQUATION_DIR}",
                str(tex_path),
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        subprocess.run(
            [
                "pdftocairo",
                "-png",
                "-singlefile",
                "-r",
                "300",
                str(pdf_path),
                str(png_path.with_suffix("")),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    except Exception:
        return None
    return png_path if png_path.exists() else None


def add_equation(doc: Document, latex_source: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    image_path = render_latex_equation(latex_source)
    if image_path is not None:
        with Image.open(image_path) as img:
            width_inches = min(max(img.width / 300, 1.1), 5.8)
        p.add_run().add_picture(str(image_path), width=Inches(width_inches))
    else:
        run = p.add_run(rf"\[{latex_source}\]")
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        run.font.size = Pt(9.5)
    return p


def add_caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_run_font(run, size=9, bold=True)
    return p


def add_figure(doc: Document, filename: str, caption: str):
    path = FIGURE_DIR / filename
    if not path.exists():
        add_body_paragraph(doc, f"【缺图：{filename}】")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(5.9))
    add_caption(doc, caption)


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]], widths_cm: list[float] | None = None):
    add_caption(doc, caption)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True)
        shade_cell(table.rows[0].cells[i], "E9F0F7")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value, align=WD_ALIGN_PARAGRAPH.LEFT if len(value) > 18 else WD_ALIGN_PARAGRAPH.CENTER)
    if widths_cm:
        set_column_widths(table, widths_cm)
    set_table_borders(table)
    doc.add_paragraph()
    return table


def configure_styles(doc: Document):
    styles = doc.styles
    for style_name in ["Normal", "Body Text"]:
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(10.5)
    for idx, size in [(1, 14), (2, 12), (3, 10.5)]:
        style = styles[f"Heading {idx}"]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)


def configure_document(doc: Document):
    section = doc.sections[0]
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)
    section.header_distance = Cm(1.2)
    section.footer_distance = Cm(1.2)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = header.add_run("北京电子科技学院学报投稿论文初稿")
    set_run_font(run, size=9)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)


def add_front_matter(doc: Document):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("弱网环境下基于安全约束的压缩-分片-SM4协同传输优化方法")
    set_run_font(r, size=18, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("作者姓名1，作者姓名2")
    set_run_font(r, size=10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("（1. 单位名称，城市 邮编；2. 单位名称，城市 邮编）")
    set_run_font(r, size=9)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run("摘要：")
    set_run_font(r1, size=10.5, bold=True)
    r2 = p.add_run(
        "针对弱网环境中带宽受限、往返时延较高和分组丢失频繁等因素导致的安全传输效率下降问题，"
        "提出一种基于安全约束的压缩-分片-SM4协同传输优化方法（Adaptive Compression-Fragmentation-Encryption，ACFE）。"
        "该方法以文件规模、带宽、RTT、丢包率和安全需求等级为输入，在压缩等级、分片大小和SM4加密模式构成的候选策略空间中进行联合搜索；"
        "在满足安全等级约束的前提下，依据总传输时延模型选择低时延策略。为避免仅以单一仿真结果支撑结论，"
        "本文同时设计固定配置安全传输、传统TCP/TLS、QUIC安全传输以及三个消融方案作为对比，并引入蒙特卡洛丢包扰动、参数敏感性分析和小规模真实网络验证。"
        "实验结果表明，在100 MB文件、10 MB/s带宽、50 ms RTT和2%丢包率的典型弱网场景下，ACFE总时延为6.371 s，"
        "低于固定配置方案的14.096 s和传统TCP/TLS方案的12.103 s；与调优后的QUIC抽象方案相比，ACFE仍保持约4.5%的时延优势。"
        "真实网络验证结果显示，ACFE在10 MB测试文件上传中较固定配置方案具有更低平均传输时间，但在1 MB小文件场景下固定配置方案可能更优，"
        "说明该方法更适用于中大文件和弱网安全传输场景。"
    )
    set_run_font(r2, size=10.5)

    p = doc.add_paragraph()
    r1 = p.add_run("关键词：")
    set_run_font(r1, size=10.5, bold=True)
    r2 = p.add_run("弱网传输；安全约束；SM4；压缩；分片；协同优化；QUIC")
    set_run_font(r2, size=10.5)

    p = doc.add_paragraph()
    r = p.add_run("中图分类号：TP393；TP309    文献标识码：A    文章编号：待定")
    set_run_font(r, size=9)

    p = doc.add_paragraph()
    r = p.add_run("收稿日期：待定    基金项目：待补充    作者简介：待补充")
    set_run_font(r, size=9)


def build_document() -> Document:
    doc = Document()
    configure_styles(doc)
    configure_document(doc)
    add_front_matter(doc)

    add_heading(doc, "0 引言", 1)
    add_body_paragraph(doc, "移动办公、远程运维、边缘计算和应急通信等场景中，文件传输经常运行在带宽受限、RTT较高、丢包率波动明显的弱网环境。对于一般数据传输任务，弱网主要造成传输时延增加和吞吐率下降；对于安全传输任务，还需要叠加压缩、分片、加密、完整性校验和接收端恢复等处理开销。本文需要解决的问题是：在给定安全等级要求下，如何根据文件大小、带宽、RTT和丢包率联合选择压缩等级、分片大小和SM4加密模式，使传输过程既满足安全约束，又尽可能降低端到端传输时延。")
    add_body_paragraph(doc, "围绕弱网安全传输问题，现有研究和工程实践主要从三个方向展开。第一类方法从传输协议层优化可靠传输。TCP通过拥塞控制和重传机制提供可靠字节流，但在高RTT和随机丢包条件下容易出现窗口收缩和恢复等待问题；QUIC进一步将安全握手、丢包检测、流复用和拥塞控制整合在UDP之上，并通过HTTP/3进入实际应用。近年来也有研究对QUIC在不同网络条件、高速链路和Web传输中的表现进行测量，指出其在连接建立和丢包恢复方面具有优势，但性能仍会受到实现参数、拥塞控制、RTT和丢包模式影响。第二类方法关注多路径传输和视频流等业务适配，国内综述和应用研究表明，多路径QUIC可以提高链路聚合和切换能力，但仍需要针对业务负载和网络状态进行参数调节。第三类方法关注国产密码算法实现，相关工作已从SM4硬件实现、RISC-V指令扩展和白盒SM4等角度降低算法执行开销或增强实现安全性；同时，面向TLS 1.3的国密套件也为国密算法进入安全传输协议提供了规范基础。")
    add_body_paragraph(doc, "上述工作为弱网传输和安全加密提供了重要基础，但仍存在不足。首先，TCP/TLS、QUIC和HTTP/3主要处理传输层或会话层机制，并不直接决定应用层数据是否压缩、采用何种分片粒度以及在不同SM4模式之间如何选择。其次，多路径或业务层优化通常侧重链路选择、流调度或视频码率控制，对文件级安全传输中的“压缩收益-分片重传-加密开销”三者耦合考虑不足。再次，SM4实现优化主要回答“如何更快或更安全地执行密码算法”，但较少讨论在弱网状态变化时如何把加密模式选择与压缩、分片策略联动起来。")
    add_body_paragraph(doc, "要使上述问题得到改善，主要挑战在于三方面。其一，压缩等级与文件规模相关：高压缩能够减少传输数据量，但会增加CPU耗时，且对小文件收益有限。其二，分片大小与丢包率、RTT同时相关：小分片可降低单次重传数据量，却会增加分片数量、元数据处理和RTT累积；大分片减少分片数量，但在丢包时单次重传代价更高。其三，加密模式必须受安全等级约束，不能仅按照耗时最小选择。")
    add_body_paragraph(doc, "为解决上述问题，本文提出基于安全约束的压缩-分片-SM4协同传输优化方法ACFE。该方法以文件大小、带宽、RTT、丢包率和安全需求等级为输入，在压缩等级、分片大小和加密模式构成的候选空间中枚举策略；若某一加密模式安全等级低于用户要求，则直接过滤；对于可行策略，进一步计算压缩耗时、分片开销、加密耗时、正常传输耗时、期望重传开销和接收端恢复开销，最终选择总时延最小的策略。")
    add_body_paragraph(doc, "实验结果表明，在100 MB文件、10 MB/s带宽、50 ms RTT和2%丢包率的典型弱网场景下，ACFE总时延为6.371 s，低于固定配置方案的14.096 s、传统TCP/TLS抽象方案的12.103 s和QUIC抽象方案的10.989 s。消融实验显示，ACFE的优势来自压缩、分片和加密策略的协同作用，而不是单一模块优化。")

    add_heading(doc, "1 相关工作", 1)
    add_heading(doc, "1.1 现存工作", 2)
    add_body_paragraph(doc, "现存工作大体可以分为协议层优化、业务层传输优化和密码算法实现优化三类。协议层优化以TCP、TLS、QUIC和HTTP/3为代表。TCP提供可靠传输基础，TLS和面向TLS 1.3的国密套件为安全通道和国密算法接入提供规范支撑，QUIC则通过集成TLS握手、流复用和丢包检测降低连接建立与传输恢复成本。已有测量研究表明，QUIC在多种网络条件下具有性能潜力，但其收益受链路速率、RTT、丢包率、实现参数和拥塞控制影响。这类工作能够改善传输层行为，但通常不直接处理应用层压缩等级、文件分片粒度和SM4加密模式的联合选择。")
    add_body_paragraph(doc, "业务层传输优化主要面向多路径传输、视频流和移动网络切换等场景。相关综述指出，多路径传输能够利用多条链路的带宽与可靠性，但路径调度、乱序控制和拥塞反馈仍是关键问题；面向视频流的多路径QUIC优化可以改善弱网播放体验，但其目标通常是码率、卡顿和播放连续性，而不是文件传输中的总时延、安全等级和重传成本联合最优。")
    add_body_paragraph(doc, "密码算法实现优化则关注SM4、SM3等国密算法的计算效率和实现安全。已有研究从硬件混合加密、RISC-V指令扩展、物联网硬件架构和白盒SM4等角度提升算法执行效率或抗攻击能力。这些研究说明SM4相关计算开销具有优化空间，也说明不同实现环境下加密成本可能存在差异。然而，其重点仍是密码算法本身的实现效率，而非弱网条件下压缩、分片和加密模式之间的协同决策。")
    add_heading(doc, "1.2 本文工作", 2)
    add_body_paragraph(doc, "与上述现存工作相比，本文工作的出发点不是重新设计传输层协议或底层SM4实现，而是在应用层建立一个面向安全文件传输的协同决策模型。具体而言，本文将压缩等级、分片大小和SM4加密模式统一放入候选策略空间，首先根据安全需求过滤不合规加密模式，再根据总时延模型选择低时延策略。该思路与协议层优化并不冲突，可以部署在TCP/TLS、QUIC或专用安全通道之上；与密码算法实现优化也具有互补性，若底层SM4实现进一步加速，只需重新标定加密成本参数，即可纳入ACFE策略搜索。本文的重点在于刻画弱网条件下“压缩收益、分片重传成本和安全加密开销”的耦合关系，并通过消融实验、调优基线和真实网络验证说明协同优化的必要性与适用边界。")

    add_heading(doc, "2 系统模型与问题描述", 1)
    add_heading(doc, "2.1 网络环境模型", 2)
    add_body_paragraph(doc, "设待传输文件大小为S，链路带宽为B，往返时延为R，丢包率为p。其中B以byte/s计，R以s计。本文实验设置的默认场景为S=100 MB，B=10 MB/s，R=50 ms，p=0.02。参数扫描范围包括带宽1、2、5、10、20 MB/s，RTT为10、30、50、100、200、300 ms，丢包率为0至30%。")
    add_heading(doc, "2.2 压缩与分片模型", 2)
    add_body_paragraph(doc, "压缩等级c∈{0,1,2,3}分别表示不压缩、轻量压缩、中等压缩和强压缩。设压缩率为ρc，单位数据压缩成本为γc，固定启动开销为δc，则压缩后大小Sc和压缩耗时Tcomp为：")
    add_equation(doc, r"S_c = S\rho_c")
    add_equation(doc, r"T_{\mathrm{comp}} = \frac{S}{1\ \mathrm{MB}}\gamma_c + \delta_c")
    add_body_paragraph(doc, "分片大小f从4 KB、16 KB、64 KB、256 KB、1 MB和4 MB中选择。分片数n和分片管理开销Tfrag表示为：")
    add_equation(doc, r"n = \left\lceil \frac{S_c}{f} \right\rceil,\qquad T_{\mathrm{frag}} = n\eta")
    add_heading(doc, "2.3 加密与安全约束", 2)
    add_body_paragraph(doc, "设加密模式m对应安全等级Lm和单位加密成本κm，用户要求安全等级为Lreq。本文考虑SM4-CTR、SM4-CBC、SM4-GCM和SM4-CBC-SM3四类模式。若Lm<Lreq，则该策略不参与低时延搜索。")
    add_equation(doc, r"T_{\mathrm{enc}} = \frac{S_c}{1\ \mathrm{MB}}\kappa_m")
    add_heading(doc, "2.4 总时延模型", 2)
    add_body_paragraph(doc, "本文将总传输时延定义为压缩耗时、分片开销、加密耗时、正常传输耗时、期望重传开销和接收端恢复开销之和：")
    add_equation(doc, r"T_{\mathrm{total}} = T_{\mathrm{comp}} + T_{\mathrm{frag}} + T_{\mathrm{enc}} + T_{\mathrm{trans}} + T_{\mathrm{retrans}} + T_{\mathrm{recv}}")
    add_equation(doc, r"T_{\mathrm{trans}} = \frac{S_c}{B} + n\alpha R")
    add_equation(doc, r"T_{\mathrm{retrans}} = np\left(\frac{f}{B}+R\right),\qquad T_{\mathrm{recv}} = n\mu")
    add_equation(doc, r"\mathrm{Throughput} = \frac{8S}{T_{\mathrm{total}}\times 10^6}")

    add_heading(doc, "3 ACFE协同优化算法", 1)
    add_body_paragraph(doc, "ACFE的候选策略由三元组(c,f,m)构成，其中c为压缩等级，f为分片大小，m为加密模式。候选压缩等级为{0,1,2,3}，候选分片大小为{4 KB,16 KB,64 KB,256 KB,1 MB,4 MB}，候选加密模式为SM4-CTR、SM4-CBC、SM4-GCM和SM4-CBC-SM3。完整搜索空间共有96种组合；在安全等级约束下，部分组合被过滤。")
    add_body_paragraph(doc, "ACFE首先枚举所有候选三元组，对不满足安全等级要求的模式直接跳过；随后调用压缩、分片、加密和传输模型计算可行策略的总时延；最后选择Ttotal最小的策略。")
    add_equation(doc, r"\min_{c,f,m} T_{\mathrm{total}}(S,B,R,p,c,f,m),\qquad \mathrm{s.t.}\ L_m \geq L_{\mathrm{req}}")
    add_body_paragraph(doc, "该算法不依赖复杂启发式参数，便于在论文实验中复现。由于候选空间规模较小，直接枚举在实验场景中具有足够低的计算成本。更重要的是，枚举结果可完整保留，便于后续分析“为何选择该策略”。")

    add_heading(doc, "4 实验设计", 1)
    add_heading(doc, "4.1 实验环境与参数", 2)
    add_body_paragraph(doc, "本文仿真实验由Python实现，实验参数集中配置并保存为CSV结果文件。默认带宽为10 MB/s，默认RTT为50 ms，默认丢包率为2%，默认安全需求为Level 2。文件规模分为小文件和大文件两组：小文件为1 KB、10 KB、100 KB和1 MB；大文件实验的横轴设置为0至1000 MB，每100 MB设置一个测试点，共11个点。其中0 MB表示无载荷基准点，用于固定图中横轴起点，不参与实际压缩、分片和加密策略搜索。")
    add_table(
        doc,
        "表1 主要仿真参数设置",
        ["参数类别", "取值设置"],
        [
            ["带宽", "1、2、5、10、20 MB/s，默认10 MB/s"],
            ["RTT", "10、30、50、100、200、300 ms，默认50 ms"],
            ["丢包率", "0、5%、10%、15%、20%、25%、30%"],
            ["压缩等级", "0、1、2、3；压缩率分别为1.00、0.85、0.65、0.45"],
            ["分片大小", "4 KB、16 KB、64 KB、256 KB、1 MB、4 MB"],
            ["加密模式", "SM4-CTR、SM4-CBC、SM4-GCM、SM4-CBC-SM3"],
            ["安全等级", "Level 1、Level 2、Level 3"],
        ],
        [3.0, 12.5],
    )
    add_heading(doc, "4.2 对比方案与评价指标", 2)
    add_body_paragraph(doc, "对比方案包括固定配置安全传输FCST、传统TCP/TLS、QUIC安全传输抽象模型、调优后的Tuned-TTT、Tuned-QST和FCST-BestStatic，以及Only-Compression、Only-Fragmentation、Only-Encryption三个消融方案。除消融实验和横向公平性对比外，各参数扫描实验仅展示ACFE、FCST、TTT和QST四种方案；消融方案仅在消融实验中单独比较。评价指标包括总传输时延、有效吞吐率、重传开销和安全合规性。")

    add_heading(doc, "5 实验结果与分析", 1)
    add_heading(doc, "5.1 丢包率对传输时延的影响", 2)
    add_body_paragraph(doc, "丢包率从0增加至30%时，各方案时延均有增加，但增幅存在明显差异。ACFE在所有丢包率下均选择强压缩和4 MB分片，在100 MB文件场景下分片数为12，重传开销由0 s增加到1.604 s。相比之下，FCST固定使用64 KB分片，分片数达到1360，丢包率上升后期望重传次数显著增加。")
    add_body_paragraph(doc, "从平均结果看，在0至30%丢包率范围内，ACFE相较FCST的时延降低幅度约为67.78%，相较传统TCP/TLS约为58.28%，相较QST约为55.38%。该结果说明，弱网丢包条件下，应用层分片策略会影响重传成本。")
    add_figure(doc, "figure_loss_vs_time.png", "图1 丢包率与传输时延关系")

    add_heading(doc, "5.2 文件大小对传输时延的影响", 2)
    add_body_paragraph(doc, "大文件规模由0 MB增加至1000 MB时，实验在横轴上每100 MB设置一个测试点，因此能够更清楚地观察不同方案随文件规模增长的变化趋势。除0 MB无载荷基准点外，ACFE随文件大小近似线性增长，但增长斜率低于固定配置和协议抽象基线。在100 MB、500 MB和1000 MB文件下，ACFE平均总时延分别为6.371 s、31.799 s和63.507 s。")
    add_body_paragraph(doc, "与FCST、TTT和QST相比，ACFE的增长曲线更平缓，主要原因是其能够同时减少有效传输数据量并降低分片数量。FCST虽然采用轻量压缩，但固定64 KB分片使分片管理和重传开销偏高；TTT和QST在协议层具有抽象优化能力，但缺少面向文件规模的应用层压缩和分片协同。")
    add_figure(doc, "figure_file_size_vs_time.png", "图2 大文件大小与传输时延关系")

    add_heading(doc, "5.3 小文件场景分析", 2)
    add_body_paragraph(doc, "小文件中压缩收益有限，压缩启动开销、加密启动开销和分片处理开销在总时延中占比上升。实验中，ACFE在1 KB和10 KB文件下选择不压缩，在100 KB文件下选择轻量压缩，在1 MB文件下才转向较高压缩等级。")
    add_body_paragraph(doc, "需要如实说明的是，小文件场景下ACFE并非始终优于所有方案。ACFE相较FCST的平均时延降低约17.40%，但最小值为-6.62%，说明在某些小文件点上固定配置方案可能更快。")
    add_figure(doc, "figure_small_file_vs_time.png", "图3 小文件大小与传输时延关系")

    add_heading(doc, "5.4 吞吐率结果", 2)
    add_body_paragraph(doc, "除0 MB无载荷基准点外，ACFE在100 MB至1000 MB范围内保持约131.6至132.1 Mbit/s的有效吞吐率，高于FCST约59 Mbit/s、TTT约69 Mbit/s和QST约76 Mbit/s。这里的吞吐率以原始应用数据量除以总时延计算，因此反映的是应用层完成原始文件交付的效率。")
    add_figure(doc, "figure_file_size_vs_throughput.png", "图4 大文件大小与有效吞吐率关系")

    add_heading(doc, "5.5 RTT对传输时延的影响", 2)
    add_body_paragraph(doc, "RTT由10 ms增加至300 ms时，ACFE总时延从6.332 s增加至6.585 s，变化相对平缓。其原因在于ACFE选择较大分片，使分片数量保持在较低水平，RTT折算项增长受控。")
    add_figure(doc, "figure_rtt_vs_time.png", "图5 RTT与传输时延关系")

    add_heading(doc, "5.6 安全等级对传输时延的影响", 2)
    add_body_paragraph(doc, "安全需求等级由Level 1提高至Level 3时，ACFE在Level 1选择SM4-CTR，在Level 2选择SM4-CBC，在Level 3选择SM4-GCM，总时延分别约为6.270 s、6.371 s和6.446 s。该结果体现了ACFE的约束优化特征：系统首先过滤不满足安全等级的加密模式，然后在可行策略中选择低时延组合。")
    add_figure(doc, "figure_security_level_vs_time.png", "图6 安全等级与传输时延关系")

    add_heading(doc, "5.7 消融实验", 2)
    add_body_paragraph(doc, "在默认100 MB弱网场景下，ACFE总时延为6.371 s，Only-Compression为8.865 s，Only-Fragmentation为9.379 s，Only-Encryption为14.096 s。该结果说明，ACFE收益来自多环节协同，而非某个单独模块的局部最优。")
    add_figure(doc, "figure_ablation_bar.png", "图7 消融实验传输时延比较")
    add_table(
        doc,
        "表2 默认场景下消融实验结果",
        ["方案", "总时延/s", "吞吐率/(Mbit/s)", "重传开销/s"],
        [
            ["ACFE", "6.371", "131.661", "0.108"],
            ["Only-Compression", "8.865", "94.629", "0.810"],
            ["Only-Fragmentation", "9.379", "89.442", "0.198"],
            ["Only-Encryption", "14.096", "59.510", "1.530"],
        ],
        [4.2, 3.2, 4.0, 3.2],
    )

    add_heading(doc, "5.8 横向对比实验", 2)
    add_body_paragraph(doc, "默认场景下，FCST、TTT和QST的总时延分别为14.096 s、12.103 s和10.989 s，ACFE为6.371 s。加入调优基线后，Tuned-TTT为6.970 s，Tuned-QST为6.673 s，FCST-BestStatic在该默认场景下与ACFE相同。该结果表明，ACFE相较未调优基线优势明显；与调优后的协议抽象方案相比，优势缩小但仍保持较低时延。")
    add_figure(doc, "figure_horizontal_comparison_bar.png", "图8 横向对比方案传输时延比较")

    add_heading(doc, "6 策略选择分析与真实网络验证", 1)
    add_heading(doc, "6.1 策略选择解释", 2)
    add_table(
        doc,
        "表3 ACFE策略选择分析",
        ["场景", "压缩等级", "压缩率", "分片大小", "加密模式", "解释"],
        [
            ["Small File", "1", "0.85", "256 KB", "SM4-CBC", "传输数据量较小，主要避免过高处理和分片开销。"],
            ["Large File", "3", "0.45", "4 MB", "SM4-CBC", "压缩显著减少实际传输数据量，较大分片降低分片数量。"],
            ["High Packet Loss", "3", "0.45", "4 MB", "SM4-CBC", "在单片重传代价和分片数量之间折中，控制重传与RTT累积。"],
            ["High RTT", "3", "0.45", "4 MB", "SM4-CBC", "避免过小分片导致过多往返时延开销。"],
            ["High Security Level", "3", "0.45", "4 MB", "SM4-GCM", "优先满足Level 3安全约束，再选择低时延可行模式。"],
        ],
        [2.8, 1.7, 1.7, 2.0, 2.4, 5.7],
    )
    add_heading(doc, "6.2 参数敏感性分析", 2)
    add_body_paragraph(doc, "当RTT折算系数α由0.02增加至0.10时，ACFE总时延由6.353 s增加至6.401 s；当压缩启动开销缩放因子由0.5增加至5.0时，总时延由6.367 s增加至6.403 s。默认100 MB场景下，最优策略均保持为压缩等级3、4 MB分片和SM4-CBC。")
    add_heading(doc, "6.3 真实网络验证", 2)
    add_body_paragraph(doc, "为避免完全依赖仿真模型，本文实现了localhost环境下的小规模真实网络验证模块。发送端根据ACFE或FCST策略执行压缩、分片和加密，通过socket发送至接收端；接收端完成解密、合并、恢复和hash校验。")
    add_table(
        doc,
        "表4 localhost真实网络验证结果",
        ["方案", "文件/MB", "时间/s", "吞吐率/(Mbit/s)", "成功率"],
        [
            ["ACFE", "1", "0.102", "142.438", "100%"],
            ["FCST", "1", "0.074", "114.315", "100%"],
            ["ACFE", "10", "0.286", "293.570", "100%"],
            ["FCST", "10", "0.424", "197.789", "100%"],
        ],
        [2.2, 2.0, 2.2, 4.0, 2.2],
    )
    add_body_paragraph(doc, "10 MB文件下，ACFE平均传输时间低于FCST；1 MB文件下，固定配置方案更快。这一现象与小文件仿真结论一致：当文件较小时，强压缩和策略调度成本可能抵消数据量减少收益。")

    add_heading(doc, "7 局限性", 1)
    add_body_paragraph(doc, "本文仍存在若干局限。第一，仿真模型对TCP/TLS和QUIC进行了抽象化处理，未完整实现拥塞控制、拥塞窗口演化、ACK延迟和队头阻塞等协议细节。第二，压缩率和加密开销采用经验参数，不同文件类型和硬件平台上的实际成本可能不同。第三，真实网络验证仅在localhost和小规模文件上完成，尚未覆盖真实无线链路、跨地域链路和多并发传输。第四，本文将安全等级离散化为Level 1至Level 3，尚未细化密钥管理、身份认证和抗重放等完整安全协议要求。")

    add_heading(doc, "8 结论", 1)
    add_body_paragraph(doc, "本文针对弱网环境下安全传输效率下降问题，提出了基于安全约束的压缩-分片-SM4协同传输优化方法ACFE。该方法在满足用户安全等级要求的前提下，联合搜索压缩等级、分片大小和加密模式，并以总传输时延最小为目标选择策略。仿真实验表明，ACFE在中大文件、高丢包和高RTT场景中具有较好的时延和吞吐表现；消融实验说明其优势来自压缩、分片和加密的协同作用，而非单一模块优化。真实网络验证进一步表明，ACFE在10 MB文件传输中能够降低实际传输时间，但在1 MB小文件中固定配置可能更快。总体而言，ACFE适用于中大文件、弱网和国产密码安全约束并存的应用层安全传输场景。")

    add_heading(doc, "英文题名、摘要与关键词", 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Security-Constrained Compression-Fragmentation-SM4 Collaborative Transmission Optimization in Weak Network Environments")
    set_run_font(r, size=12, bold=True)
    p = doc.add_paragraph()
    r1 = p.add_run("Abstract: ")
    set_run_font(r1, size=10.5, bold=True)
    r2 = p.add_run("Weak network environments usually suffer from limited bandwidth, high round-trip time and packet loss, which jointly degrade secure data transmission. This paper proposes an Adaptive Compression-Fragmentation-Encryption (ACFE) method under explicit security constraints. Given file size, bandwidth, RTT, packet loss rate and required security level, ACFE enumerates compression levels, fragment sizes and SM4 encryption modes, filters infeasible strategies that do not meet the security requirement, and selects the strategy with the minimum modeled end-to-end transmission time. Comparative experiments are conducted against fixed-configuration secure transmission, traditional TCP/TLS, QUIC-based secure transmission, tuned baselines and ablation variants. Simulation and localhost validation results indicate that ACFE is more suitable for medium and large secure file transfer under weak network conditions.")
    set_run_font(r2, size=10.5)
    p = doc.add_paragraph()
    r1 = p.add_run("Key words: ")
    set_run_font(r1, size=10.5, bold=True)
    r2 = p.add_run("weak network; security constraint; SM4; compression; fragmentation; collaborative optimization; QUIC")
    set_run_font(r2, size=10.5)

    add_heading(doc, "数据与代码可用性声明", 1)
    add_body_paragraph(doc, "本文实验代码、仿真参数、CSV结果和绘图脚本均保存在本地实验项目中。若正式投稿，应将可公开部分整理为匿名仓库或补充材料，并去除作者身份信息。")
    add_heading(doc, "利益冲突声明", 1)
    add_body_paragraph(doc, "作者声明不存在与本文研究相关的利益冲突。")
    add_heading(doc, "人工智能辅助声明", 1)
    add_body_paragraph(doc, "本文初稿在作者设计实验框架、运行代码和审阅结果的基础上，使用人工智能工具辅助完成语言组织和LaTeX/Word排版。作者对论文内容、实验数据和结论负责。")

    add_heading(doc, "参考文献", 1)
    refs = [
        "Yang P. ShangMi (SM) Cipher Suites for TLS 1.3: RFC 8998[S]. IETF, 2021.",
        "Iyengar J, Thomson M. QUIC: A UDP-Based Multiplexed and Secure Transport: RFC 9000[S]. IETF, 2021.",
        "Thomson M, Turner S. Using TLS to Secure QUIC: RFC 9001[S]. IETF, 2021.",
        "Iyengar J, Swett I. QUIC Loss Detection and Congestion Control: RFC 9002[S]. IETF, 2021.",
        "Bishop M. HTTP/3: RFC 9114[S]. IETF, 2022.",
        "Eddy W. Transmission Control Protocol (TCP): RFC 9293[S]. IETF, 2022.",
        "Siag L, Einziger G, Liu W, et al. Characterization and prediction of QUIC's performance under different network conditions[C]//ICC 2023 - IEEE International Conference on Communications. Rome: IEEE, 2023: 3824-3829.",
        "Jaeger B, Zirngibl J, Kempf M, et al. QUIC on the highway: Evaluating performance on high-rate links[C]//2023 IFIP Networking Conference. Barcelona: IEEE, 2023.",
        "Zhang X, Jin S, He Y, et al. QUIC is not quick enough over fast Internet[C]//Proceedings of the ACM Web Conference 2024. New York: ACM, 2024: 2713-2722.",
        "苏金树, 宋丛溪, 计晓岚, 等. 多路径传输技术研究综述[J]. 软件学报, 2025, 36(1): 289-320.",
        "包嘉琪, 胡畅, 赵国强, 等. 基于多路径QUIC的视频流传输优化[J]. 软件导刊, 2023, 22(9): 138-146.",
        "李建立, 莫燕南, 粟涛, 等. 基于国密算法SM2、SM3、SM4的高速混合加密系统硬件设计[J]. 计算机应用研究, 2022, 39(9): 2818-2825, 2831.",
        "王明登, 严迎建, 郭朋飞, 等. 基于RISC-V指令扩展方式的国密算法SM2、SM3和SM4的高效实现[J]. 电子学报, 2024, 52(8): 2850-2865.",
        "Chen R, Li B. Exploration of the high-efficiency hardware architecture of SM4-CCM for IoT applications[J]. Electronics, 2022, 11(6): 935.",
        "Zhao D, Wang Y, Li Y, et al. An efficient masked white-box implementation of SM4[J]. Electronics, 2024, 13(12): 2326.",
    ]
    for i, ref in enumerate(refs, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(18)
        p.paragraph_format.first_line_indent = Pt(-18)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(f"[{i}] {ref}")
        set_run_font(run, size=9)

    return doc


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = build_document()
    doc.save(OUT_PATH)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
