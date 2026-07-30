from __future__ import annotations

import argparse
import copy
import re
import zipfile
from pathlib import Path

from lxml import etree


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
XML = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W}
Q = lambda name: f"{{{W}}}{name}"

CITATION_RE = re.compile(r"\[(?:\d+(?:\s*[-–—,，、]\s*\d+)*)\]")
NUMBER_RE = re.compile(r"\d+")


def paragraph_text(p: etree._Element) -> str:
    return "".join(p.xpath(".//w:t/text()", namespaces=NS))


def cloned_rpr(source_run: etree._Element) -> etree._Element | None:
    rpr = source_run.find(Q("rPr"))
    return copy.deepcopy(rpr) if rpr is not None else None


def make_text_run(text: str, source_run: etree._Element) -> etree._Element:
    run = etree.Element(Q("r"))
    rpr = cloned_rpr(source_run)
    if rpr is not None:
        run.append(rpr)
    t = etree.SubElement(run, Q("t"))
    if text[:1].isspace() or text[-1:].isspace():
        t.set(f"{{{XML}}}space", "preserve")
    t.text = text
    return run


def make_field_runs(bookmark: str, display: str, source_run: etree._Element) -> list[etree._Element]:
    out: list[etree._Element] = []

    begin = etree.Element(Q("r"))
    rpr = cloned_rpr(source_run)
    if rpr is not None:
        begin.append(rpr)
    fld_begin = etree.SubElement(begin, Q("fldChar"))
    fld_begin.set(Q("fldCharType"), "begin")
    fld_begin.set(Q("dirty"), "true")
    out.append(begin)

    instr_run = etree.Element(Q("r"))
    rpr = cloned_rpr(source_run)
    if rpr is not None:
        instr_run.append(rpr)
    instr = etree.SubElement(instr_run, Q("instrText"))
    instr.set(f"{{{XML}}}space", "preserve")
    instr.text = f" REF {bookmark} \\h "
    out.append(instr_run)

    separate = etree.Element(Q("r"))
    rpr = cloned_rpr(source_run)
    if rpr is not None:
        separate.append(rpr)
    fld_sep = etree.SubElement(separate, Q("fldChar"))
    fld_sep.set(Q("fldCharType"), "separate")
    out.append(separate)

    out.append(make_text_run(display, source_run))

    end = etree.Element(Q("r"))
    rpr = cloned_rpr(source_run)
    if rpr is not None:
        end.append(rpr)
    fld_end = etree.SubElement(end, Q("fldChar"))
    fld_end.set(Q("fldCharType"), "end")
    out.append(end)
    return out


def make_hidden_seq_runs(display: str) -> list[etree._Element]:
    out: list[etree._Element] = []

    def hidden_run() -> etree._Element:
        run = etree.Element(Q("r"))
        rpr = etree.SubElement(run, Q("rPr"))
        etree.SubElement(rpr, Q("vanish"))
        return run

    begin = hidden_run()
    fld_begin = etree.SubElement(begin, Q("fldChar"))
    fld_begin.set(Q("fldCharType"), "begin")
    fld_begin.set(Q("dirty"), "true")
    out.append(begin)

    instr_run = hidden_run()
    instr = etree.SubElement(instr_run, Q("instrText"))
    instr.set(f"{{{XML}}}space", "preserve")
    instr.text = " SEQ Bibliography \\* ARABIC "
    out.append(instr_run)

    separate = hidden_run()
    fld_sep = etree.SubElement(separate, Q("fldChar"))
    fld_sep.set(Q("fldCharType"), "separate")
    out.append(separate)

    result = hidden_run()
    result_text = etree.SubElement(result, Q("t"))
    result_text.text = display
    out.append(result)

    end = hidden_run()
    fld_end = etree.SubElement(end, Q("fldChar"))
    fld_end.set(Q("fldCharType"), "end")
    out.append(end)
    return out


def citation_nodes(citation: str, source_run: etree._Element) -> list[etree._Element]:
    nodes: list[etree._Element] = [make_text_run("[", source_run)]
    inner = citation[1:-1]
    cursor = 0
    for match in NUMBER_RE.finditer(inner):
        if match.start() > cursor:
            nodes.append(make_text_run(inner[cursor : match.start()], source_run))
        number = int(match.group())
        if not 1 <= number <= 29:
            raise ValueError(f"Citation number out of range: {number}")
        nodes.extend(make_field_runs(f"bib_ref_{number:03d}", str(number), source_run))
        cursor = match.end()
    if cursor < len(inner):
        nodes.append(make_text_run(inner[cursor:], source_run))
    nodes.append(make_text_run("]", source_run))
    return nodes


def replace_citations_in_run(run: etree._Element) -> tuple[int, int]:
    text_nodes = run.xpath("./w:t", namespaces=NS)
    if len(text_nodes) != 1 or text_nodes[0].text is None:
        return 0, 0
    text = text_nodes[0].text
    matches = list(CITATION_RE.finditer(text))
    if not matches:
        return 0, 0

    parent = run.getparent()
    insert_at = parent.index(run)
    cursor = 0
    replacement: list[etree._Element] = []
    field_count = 0
    for match in matches:
        if match.start() > cursor:
            replacement.append(make_text_run(text[cursor : match.start()], run))
        replacement.extend(citation_nodes(match.group(), run))
        field_count += len(NUMBER_RE.findall(match.group()))
        cursor = match.end()
    if cursor < len(text):
        replacement.append(make_text_run(text[cursor:], run))

    parent.remove(run)
    for offset, node in enumerate(replacement):
        parent.insert(insert_at + offset, node)
    return len(matches), field_count


def patch_document(document_xml: bytes) -> tuple[bytes, dict[str, int]]:
    parser = etree.XMLParser(remove_blank_text=False)
    root = etree.fromstring(document_xml, parser)
    paragraphs = root.xpath(".//w:body/w:p", namespaces=NS)
    ref_heading_index = next(
        i for i, p in enumerate(paragraphs) if paragraph_text(p).strip() == "参考文献"
    )

    references: list[etree._Element] = []
    for p in paragraphs[ref_heading_index + 1 :]:
        style = p.find("./w:pPr/w:pStyle", namespaces=NS)
        if style is not None and style.get(Q("val")) == "a34":
            references.append(p)
        elif references:
            break
    if len(references) != 29:
        raise ValueError(f"Expected 29 bibliography entries, found {len(references)}")

    existing_ids = []
    for value in root.xpath(".//w:bookmarkStart/@w:id", namespaces=NS):
        try:
            existing_ids.append(int(value))
        except ValueError:
            pass
    next_id = max(existing_ids, default=0) + 1

    for number, p in enumerate(references, start=1):
        start = etree.Element(Q("bookmarkStart"))
        start.set(Q("id"), str(next_id))
        start.set(Q("name"), f"bib_ref_{number:03d}")
        end = etree.Element(Q("bookmarkEnd"))
        end.set(Q("id"), str(next_id))
        next_id += 1

        ppr = p.find(Q("pPr"))
        insert_at = 1 if ppr is not None else 0
        source_nodes = [start, *make_hidden_seq_runs(str(number)), end]
        for offset, node in enumerate(source_nodes):
            p.insert(insert_at + offset, node)

    citation_groups = 0
    ref_fields = 0
    body_paragraphs = paragraphs[:ref_heading_index]
    for p in body_paragraphs:
        for run in list(p.xpath(".//w:r", namespaces=NS)):
            groups, fields = replace_citations_in_run(run)
            citation_groups += groups
            ref_fields += fields

    if citation_groups != 10 or ref_fields != 19:
        raise ValueError(
            f"Unexpected citation conversion counts: groups={citation_groups}, fields={ref_fields}"
        )

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True), {
        "bibliography_bookmarks": len(references),
        "citation_groups": citation_groups,
        "ref_fields": ref_fields,
    }


def patch_settings(settings_xml: bytes) -> bytes:
    parser = etree.XMLParser(remove_blank_text=False)
    root = etree.fromstring(settings_xml, parser)
    update = root.find(Q("updateFields"))
    if update is None:
        update = etree.SubElement(root, Q("updateFields"))
    update.set(Q("val"), "true")
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def patch_footer_alt(footer_xml: bytes) -> tuple[bytes, int]:
    parser = etree.XMLParser(remove_blank_text=False)
    root = etree.fromstring(footer_xml, parser)
    changed = 0
    for docpr in root.xpath(".//wp:docPr", namespaces={"wp": WP}):
        if not docpr.get("descr") and not docpr.get("title"):
            docpr.set("descr", "页脚分隔线")
            changed += 1
    return (
        etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True),
        changed,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.input, "r") as zin:
        payload = {item.filename: zin.read(item.filename) for item in zin.infolist()}
        infos = {item.filename: item for item in zin.infolist()}

    payload["word/document.xml"], counts = patch_document(payload["word/document.xml"])
    payload["word/settings.xml"] = patch_settings(payload["word/settings.xml"])
    footer_alt_fixes = 0
    for name in list(payload):
        if name.startswith("word/footer") and name.endswith(".xml"):
            payload[name], fixed = patch_footer_alt(payload[name])
            footer_alt_fixes += fixed
    counts["footer_alt_fixes"] = footer_alt_fixes

    with zipfile.ZipFile(args.output, "w") as zout:
        for name, data in payload.items():
            info = infos[name]
            zout.writestr(info, data)

    print(counts)
    print(args.output)


if __name__ == "__main__":
    main()
