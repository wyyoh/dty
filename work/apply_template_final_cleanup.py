from __future__ import annotations

import argparse
import copy
import re
import zipfile
from pathlib import Path

from lxml import etree


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W}
Q = lambda name: f"{{{W}}}{name}"


def text_of(node: etree._Element) -> str:
    return "".join(node.xpath(".//w:t/text()", namespaces=NS))


def add_fund_mark(root: etree._Element) -> int:
    title = next(
        p
        for p in root.xpath(".//w:body/w:p", namespaces=NS)
        if text_of(p).strip() == "弱网安全文件传输的协同配置建模与协议验证"
    )
    if "*" in text_of(title):
        return 0

    source_run = next(r for r in title.xpath("./w:r", namespaces=NS) if text_of(r))
    run = etree.Element(Q("r"))
    source_rpr = source_run.find(Q("rPr"))
    if source_rpr is not None:
        rpr = copy.deepcopy(source_rpr)
    else:
        rpr = etree.Element(Q("rPr"))
    for old in rpr.findall(Q("vertAlign")):
        rpr.remove(old)
    vert = etree.SubElement(rpr, Q("vertAlign"))
    vert.set(Q("val"), "superscript")
    run.append(rpr)
    t = etree.SubElement(run, Q("t"))
    t.set(f"{{{XML}}}space", "preserve")
    t.text = " *"

    bookmark_end = title.find(Q("bookmarkEnd"))
    if bookmark_end is not None:
        title.insert(title.index(bookmark_end), run)
    else:
        title.append(run)
    return 1


def remove_trailing_separator(root: etree._Element) -> tuple[int, int]:
    body = root.find(Q("body"))
    paragraphs = body.findall(Q("p"))
    removed_line = 0
    removed_empty = 0
    for p in reversed(paragraphs):
        text = text_of(p).strip()
        if text and re.fullmatch(r"[—─_\-]{4,}", text):
            idx = body.index(p)
            body.remove(p)
            removed_line += 1
            if idx > 0:
                prev = body[idx - 1]
                if prev.tag == Q("p") and not text_of(prev).strip() and prev.find(".//w:sectPr", namespaces=NS) is None:
                    body.remove(prev)
                    removed_empty += 1
            break
        if text:
            break
    return removed_line, removed_empty


def patch_header_date(header_xml: bytes) -> tuple[bytes, int]:
    parser = etree.XMLParser(remove_blank_text=False)
    root = etree.fromstring(header_xml, parser)
    changed = 0
    for t in root.xpath(".//w:t", namespaces=NS):
        if (t.text or "").strip() == "修改日期：":
            t.text = "修改日期：2021/07/27"
            changed += 1
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True), changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.input, "r") as zin:
        items = zin.infolist()
        payload = {item.filename: zin.read(item.filename) for item in items}
        infos = {item.filename: item for item in items}

    parser = etree.XMLParser(remove_blank_text=False)
    document = etree.fromstring(payload["word/document.xml"], parser)
    star_added = add_fund_mark(document)
    line_removed, empty_removed = remove_trailing_separator(document)
    payload["word/document.xml"] = etree.tostring(
        document, xml_declaration=True, encoding="UTF-8", standalone=True
    )

    header_dates = 0
    for name in list(payload):
        if name.startswith("word/header") and name.endswith(".xml"):
            payload[name], count = patch_header_date(payload[name])
            header_dates += count

    with zipfile.ZipFile(args.output, "w") as zout:
        for name, data in payload.items():
            zout.writestr(infos[name], data)

    print(
        {
            "fund_mark_added": star_added,
            "trailing_separator_removed": line_removed,
            "adjacent_empty_paragraph_removed": empty_removed,
            "header_dates_restored": header_dates,
        }
    )
    print(args.output)


if __name__ == "__main__":
    main()
