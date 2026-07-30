from __future__ import annotations

import re
import shutil
import zipfile
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from lxml import etree


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
NS = {"w": W_NS, "wp": WP_NS}


PAGE_W = "11907"
PAGE_H = "16160"
MAR_TOP = "1366"
MAR_RIGHT = "1134"
MAR_BOTTOM = "1366"
MAR_LEFT = "1134"
MAR_HEADER = "992"
MAR_FOOTER = "765"
TEXT_WIDTH_TWIPS = 9639
COL_GAP_TWIPS = 426
MAX_COLUMN_EMU = int(8.6 * 360000)


TITLE_CN = "弱网环境下的压缩-分片-加密协同优化方法"
TITLE_EN = (
    "Collaborative optimization of compression, fragmentation and encryption "
    "for weak-network transmission"
)
ABSTRACT_CN = (
    "摘  要：针对弱网环境下敏感文件安全传输中时延高、丢包多和带宽受限问题，"
    "提出一种压缩-分片-加密协同优化方法ACFE。该方法在SM4安全等级约束下，"
    "联合建模压缩、分片、加密、传输重传和接收恢复开销，并枚举选择总时延最小的策略。"
    "仿真结果表明，ACFE在中大文件、高丢包和高RTT场景下可降低端到端传输时延并保持安全合规。"
)
KEYWORDS_CN = "关键词：弱网传输；安全文件传输；压缩优化；分片优化；国密算法；协同优化"
ABSTRACT_EN = (
    "Abstract: A security-constrained adaptive compression-fragmentation-encryption "
    "method is proposed for secure file transfer in weak networks. The method models "
    "compression, fragment management, encryption, transmission, retransmission and "
    "receiver recovery delay, and selects the minimum-delay SM4-based strategy under "
    "the required security level. Simulations show reduced end-to-end delay for medium "
    "and large files under high loss and high RTT."
)
KEYWORDS_EN = (
    "Keywords: weak-network transmission, secure file transfer, compression optimization, "
    "fragmentation optimization, SM4, collaborative optimization"
)


def set_style(paragraph, style_name: str) -> None:
    try:
        paragraph.style = style_name
    except Exception:
        pass


def clear_and_set_text(paragraph, text: str) -> None:
    for run in list(paragraph.runs):
        run._element.getparent().remove(run._element)
    paragraph.add_run(text)


def set_run_font(run, *, size: float | None = None, east_asia: str = "宋体",
                 ascii_font: str = "Times New Roman", bold: bool | None = None) -> None:
    run.font.name = ascii_font
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), ascii_font)
    r_fonts.set(qn("w:hAnsi"), ascii_font)
    r_fonts.set(qn("w:eastAsia"), east_asia)
    r_fonts.set(qn("w:cs"), ascii_font)


def format_runs(paragraph, *, size: float | None = 10.5, east_asia: str = "宋体",
                ascii_font: str = "Times New Roman", bold: bool | None = None) -> None:
    for run in paragraph.runs:
        set_run_font(run, size=size, east_asia=east_asia, ascii_font=ascii_font, bold=bold)


def insert_paragraph_after(paragraph, text: str = "", style: str | None = None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = paragraph.__class__(new_p, paragraph._parent)
    if style:
        set_style(new_para, style)
    if text:
        new_para.add_run(text)
    return new_para


def delete_paragraph(paragraph) -> None:
    element = paragraph._element
    element.getparent().remove(element)
    paragraph._p = paragraph._element = None


def make_section_pr(cols: int) -> OxmlElement:
    sect = OxmlElement("w:sectPr")
    typ = OxmlElement("w:type")
    typ.set(qn("w:val"), "continuous")
    sect.append(typ)

    pg_sz = OxmlElement("w:pgSz")
    pg_sz.set(qn("w:w"), PAGE_W)
    pg_sz.set(qn("w:h"), PAGE_H)
    sect.append(pg_sz)

    pg_mar = OxmlElement("w:pgMar")
    pg_mar.set(qn("w:top"), MAR_TOP)
    pg_mar.set(qn("w:right"), MAR_RIGHT)
    pg_mar.set(qn("w:bottom"), MAR_BOTTOM)
    pg_mar.set(qn("w:left"), MAR_LEFT)
    pg_mar.set(qn("w:header"), MAR_HEADER)
    pg_mar.set(qn("w:footer"), MAR_FOOTER)
    pg_mar.set(qn("w:gutter"), "0")
    sect.append(pg_mar)

    cols_el = OxmlElement("w:cols")
    if cols == 2:
        cols_el.set(qn("w:num"), "2")
        cols_el.set(qn("w:space"), str(COL_GAP_TWIPS))
    else:
        cols_el.set(qn("w:space"), "720")
    sect.append(cols_el)

    doc_grid = OxmlElement("w:docGrid")
    doc_grid.set(qn("w:type"), "lines")
    doc_grid.set(qn("w:linePitch"), "312")
    doc_grid.set(qn("w:charSpace"), "1857")
    sect.append(doc_grid)
    return sect


def add_section_break(paragraph, cols: int) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    old = p_pr.find(qn("w:sectPr"))
    if old is not None:
        p_pr.remove(old)
    p_pr.append(make_section_pr(cols))


def set_body_final_section(doc: Document, cols: int) -> None:
    body = doc._element.body
    old = body.find(qn("w:sectPr"))
    if old is not None:
        body.remove(old)
    body.append(make_section_pr(cols))


def set_para_spacing(paragraph, before: float = 0, after: float = 0,
                     line: float | None = None, first_line_twips: int | None = None) -> None:
    pf = paragraph.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if line is not None:
        pf.line_spacing = line
    if first_line_twips is not None:
        pf.first_line_indent = Pt(first_line_twips / 20)


def normalize_heading_text(text: str) -> tuple[str, str] | None:
    clean = re.sub(r"\s+", " ", text.strip())
    top_patterns = [
        (r"^0[.．、]?\s*引言", "0  引言"),
        (r"^1[.．、]?\s*相关工作", "1  相关工作"),
        (r"^2[.．、]?\s*压缩", "2  压缩-分片-加密协同优化模型"),
        (r"^3[.．、]?\s*ACFE", "3  ACFE协同优化算法"),
        (r"^4[.．、]?\s*实验设计", "4  实验设计"),
        (r"^5[.．、]?\s*实验结果", "5  实验结果与分析"),
        (r"^6[.．、]?\s*参数", "6  参数标定与实验环境"),
        (r"^7[.．、]?\s*局限性", "7  局限性"),
        (r"^8[.．、]?\s*结论", "8  结论"),
    ]
    for pat, repl in top_patterns:
        if re.match(pat, clean):
            return "Heading 2", repl
    m = re.match(r"^(\d+\.\d+)[.．]?\s*(.+)$", clean)
    if m and len(clean) <= 55:
        return "Heading 3", f"{m.group(1)}  {m.group(2).strip()}"
    return None


def text_of(paragraph) -> str:
    return paragraph.text.strip().replace("\u00a0", " ")


def style_front_matter(doc: Document) -> None:
    title = doc.paragraphs[0]
    clear_and_set_text(title, TITLE_CN)
    set_style(title, "Heading 1")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    format_runs(title, size=None, east_asia="黑体", bold=True)

    if len(doc.paragraphs) > 2:
        delete_paragraph(doc.paragraphs[2])
    if len(doc.paragraphs) > 1:
        delete_paragraph(doc.paragraphs[1])

    entries = [
        ("作者姓名1，作者姓名2", "人名"),
        ("（1. 作者单位，省市 邮政编码；2. 作者单位，省市 邮政编码）", "地名"),
        (ABSTRACT_CN, "摘要"),
        (KEYWORDS_CN, "摘要"),
        ("中图分类号：TP393", "摘要"),
        ("文献标志码：A", "摘要"),
        ("doi: 待补充", "摘要"),
        ("通信作者：待补充，邮箱：待补充", "摘要"),
        ("基金项目：待补充", "摘要"),
        (TITLE_EN, "Heading 1"),
        ("AUTHOR Name1, AUTHOR Name2", "人名"),
        ("1. Affiliation, City Postcode, China; 2. Affiliation, City Postcode, China", "地名"),
        (ABSTRACT_EN, "摘要"),
        (KEYWORDS_EN, "摘要"),
    ]
    after = title
    for text, style in entries:
        after = insert_paragraph_after(after, text, style)
        if style in {"人名", "地名", "Heading 1"}:
            after.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if style == "摘要":
            after.alignment = WD_ALIGN_PARAGRAPH.LEFT
        format_runs(after, size=None)

    br = insert_paragraph_after(after, "", "摘要")
    add_section_break(br, 1)


def format_table(table) -> None:
    table.alignment = 1
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    if tbl_pr is None:
        tbl_pr = OxmlElement("w:tblPr")
        tbl.insert(0, tbl_pr)

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "pct")
    tbl_w.set(qn("w:w"), "5000")

    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "autofit")

    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is not None:
        tbl_pr.remove(borders)
    borders = OxmlElement("w:tblBorders")
    for name, val, size in [
        ("top", "single", "8"),
        ("left", "nil", "0"),
        ("bottom", "single", "8"),
        ("right", "nil", "0"),
        ("insideH", "nil", "0"),
        ("insideV", "nil", "0"),
    ]:
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), size)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tbl_pr.append(borders)

    for r_idx, row in enumerate(table.rows):
        for cell in row.cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_borders = tc_pr.find(qn("w:tcBorders"))
            if tc_borders is None:
                tc_borders = OxmlElement("w:tcBorders")
                tc_pr.append(tc_borders)
            for side in ["top", "left", "bottom", "right"]:
                old = tc_borders.find(qn(f"w:{side}"))
                if old is not None:
                    tc_borders.remove(old)
                el = OxmlElement(f"w:{side}")
                if side == "bottom" and r_idx == 0:
                    el.set(qn("w:val"), "single")
                    el.set(qn("w:sz"), "6")
                    el.set(qn("w:color"), "000000")
                else:
                    el.set(qn("w:val"), "nil")
                    el.set(qn("w:sz"), "0")
                tc_borders.append(el)

            tc_mar = tc_pr.find(qn("w:tcMar"))
            if tc_mar is None:
                tc_mar = OxmlElement("w:tcMar")
                tc_pr.append(tc_mar)
            for side in ["top", "left", "bottom", "right"]:
                old = tc_mar.find(qn(f"w:{side}"))
                if old is not None:
                    tc_mar.remove(old)
                mar = OxmlElement(f"w:{side}")
                mar.set(qn("w:w"), "80")
                mar.set(qn("w:type"), "dxa")
                tc_mar.append(mar)

            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER if r_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
                set_style(para, "表文")
                set_para_spacing(para, before=0, after=0, line=1.0)
                format_runs(para, size=7.5, east_asia="宋体", bold=(True if r_idx == 0 else None))


def format_body(doc: Document) -> None:
    ref_mode = False
    ref_no = 1
    body_started = False
    for para in doc.paragraphs:
        txt = text_of(para)
        if not txt and "m:oMath" not in para._p.xml:
            continue

        heading = normalize_heading_text(txt)
        if not body_started:
            if heading and heading[1].startswith("0  引言"):
                body_started = True
            else:
                continue

        if heading:
            style, normalized = heading
            clear_and_set_text(para, normalized)
            set_style(para, style)
            format_runs(para, size=None, east_asia="黑体", bold=True)
            set_para_spacing(para, before=6, after=3)
            ref_mode = False
            continue

        if re.match(r"^参考文献[:：]?$", txt):
            clear_and_set_text(para, "参考文献：")
            set_style(para, "文献")
            format_runs(para, size=None, east_asia="黑体", bold=True)
            ref_mode = True
            continue

        if ref_mode and txt:
            if not re.match(r"^\[\d+\]", txt):
                txt = f"[{ref_no}]\t{txt}"
                clear_and_set_text(para, txt)
            ref_no += 1
            set_style(para, "文献文")
            format_runs(para, size=None)
            set_para_spacing(para, before=0, after=0)
            continue

        if re.match(r"^图\s*\d+", txt):
            set_style(para, "图注")
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            format_runs(para, size=None)
            set_para_spacing(para, before=3, after=6)
            continue

        if re.match(r"^表\s*\d+", txt):
            set_style(para, "表题")
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            format_runs(para, size=None)
            set_para_spacing(para, before=6, after=3)
            continue

        if "m:oMath" in para._p.xml:
            set_style(para, "公式")
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_para_spacing(para, before=3, after=3)
            continue

        set_style(para, "Normal")
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        set_para_spacing(para, before=0, after=0, line=1.0, first_line_twips=420)
        format_runs(para, size=10.5)

    for table in doc.tables:
        format_table(table)

    last = doc.paragraphs[-1]
    if "作者简介" not in last.text:
        p = doc.add_paragraph("作者简介：")
        set_style(p, "作者简介：")
        format_runs(p, size=None, east_asia="黑体", bold=True)
        p = doc.add_paragraph("姓名（出生年-），性别，学位，单位职称，主要研究方向。")
        set_style(p, "作者简介")
        format_runs(p, size=10.5)


def paragraph_text_xml(p) -> str:
    return "".join(p.xpath(".//w:t/text()", namespaces=NS)).strip().replace("\u00a0", " ")


def new_break_paragraph(cols: int) -> etree._Element:
    p = etree.Element(f"{{{W_NS}}}p")
    p_pr = etree.SubElement(p, f"{{{W_NS}}}pPr")
    sect = etree.SubElement(p_pr, f"{{{W_NS}}}sectPr")
    typ = etree.SubElement(sect, f"{{{W_NS}}}type")
    typ.set(f"{{{W_NS}}}val", "continuous")
    pg_sz = etree.SubElement(sect, f"{{{W_NS}}}pgSz")
    pg_sz.set(f"{{{W_NS}}}w", PAGE_W)
    pg_sz.set(f"{{{W_NS}}}h", PAGE_H)
    pg_mar = etree.SubElement(sect, f"{{{W_NS}}}pgMar")
    for key, val in [
        ("top", MAR_TOP),
        ("right", MAR_RIGHT),
        ("bottom", MAR_BOTTOM),
        ("left", MAR_LEFT),
        ("header", MAR_HEADER),
        ("footer", MAR_FOOTER),
        ("gutter", "0"),
    ]:
        pg_mar.set(f"{{{W_NS}}}{key}", val)
    cols_el = etree.SubElement(sect, f"{{{W_NS}}}cols")
    if cols == 2:
        cols_el.set(f"{{{W_NS}}}num", "2")
        cols_el.set(f"{{{W_NS}}}space", str(COL_GAP_TWIPS))
    else:
        cols_el.set(f"{{{W_NS}}}space", "720")
    grid = etree.SubElement(sect, f"{{{W_NS}}}docGrid")
    grid.set(f"{{{W_NS}}}type", "lines")
    grid.set(f"{{{W_NS}}}linePitch", "312")
    grid.set(f"{{{W_NS}}}charSpace", "1857")
    return p


def has_wide_drawing(p) -> bool:
    for ext in p.xpath(".//wp:extent", namespaces=NS):
        try:
            if int(ext.get("cx", "0")) > MAX_COLUMN_EMU:
                return True
        except ValueError:
            continue
    return False


def add_full_width_islands(docx_path: Path) -> None:
    tmp_path = docx_path.with_suffix(".tmp.docx")
    shutil.copyfile(docx_path, tmp_path)
    with zipfile.ZipFile(tmp_path, "r") as zin, zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zout:
        xml_root = etree.fromstring(zin.read("word/document.xml"))
        body = xml_root.find("w:body", NS)
        children = list(body)
        groups: list[tuple[etree._Element, etree._Element]] = []

        for idx, el in enumerate(children):
            if el.tag == f"{{{W_NS}}}tbl":
                start = el
                if idx > 0 and children[idx - 1].tag == f"{{{W_NS}}}p":
                    if re.match(r"^表\s*\d+", paragraph_text_xml(children[idx - 1])):
                        start = children[idx - 1]
                groups.append((start, el))
            elif el.tag == f"{{{W_NS}}}p" and has_wide_drawing(el):
                end = el
                if idx + 1 < len(children) and children[idx + 1].tag == f"{{{W_NS}}}p":
                    if re.match(r"^图\s*\d+", paragraph_text_xml(children[idx + 1])):
                        end = children[idx + 1]
                groups.append((el, end))

        seen = set()
        for start, end in groups:
            if id(start) in seen:
                continue
            seen.add(id(start))
            start.addprevious(new_break_paragraph(2))
            end.addnext(new_break_paragraph(1))

        for item in zin.infolist():
            if item.filename == "word/document.xml":
                data = etree.tostring(xml_root, xml_declaration=True, encoding="UTF-8", standalone=True)
                zout.writestr(item, data)
            else:
                zout.writestr(item, zin.read(item.filename))
    tmp_path.unlink(missing_ok=True)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    source = base_dir / "paper_styled.docx"
    out = base_dir / "论文_通信学报格式稿.docx"

    doc = Document(str(source))
    style_front_matter(doc)
    format_body(doc)
    set_body_final_section(doc, 2)
    doc.save(str(out))
    add_full_width_islands(out)
    print(out)


if __name__ == "__main__":
    main()
