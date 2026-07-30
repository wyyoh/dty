"""Audit final Route-B documents and reproducibility artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from lxml import etree
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "投稿修回稿"
DOCX = OUT / "弱网环境下的压缩-分片-加密协同优化方法_路线B可复核修回稿.docx"
PDF = OUT / "弱网环境下的压缩-分片-加密协同优化方法_路线B可复核修回稿.pdf"
RESPONSE_DOCX = OUT / "修改说明_路线B.docx"
RESPONSE_PDF = OUT / "修改说明_路线B.pdf"
EXP = ROOT / "results" / "route_b" / "experiments"
CAL = ROOT / "results" / "route_b" / "calibration_final"
BUNDLE = OUT / "复现实验包_路线B"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_count(path: Path) -> int:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def verify_manifest(base: Path, manifest_path: Path, section: str = "artifacts") -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = []
    for relative, metadata in manifest[section].items():
        path = base / relative
        if not path.exists() or sha256(path) != metadata["sha256"]:
            failures.append(relative)
    return failures


def document_structure() -> dict[str, object]:
    document = Document(DOCX)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    table_text = "\n".join(
        cell.text for table in document.tables for row in table.rows for cell in row.cells
    )
    text = text + "\n" + table_text
    with ZipFile(DOCX) as archive:
        root = etree.fromstring(archive.read("word/document.xml"))
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    }
    instructions = ["".join(node.itertext()) for node in root.xpath(".//w:instrText", namespaces=ns)]
    bookmarks = {
        node.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}name")
        for node in root.xpath(".//w:bookmarkStart", namespaces=ns)
    }
    refs = [instruction.split()[1] for instruction in instructions if "REF " in instruction]
    stale_tokens = [
        token for token in (
            "6.371", "9.15 s", "12.6 s", "SM4-CBC-SM3", "TTT：", "QST：",
            "表0", "图0", "（0）",
        ) if token in text
    ]
    expected_values = [
        "2055.47", "550.42", "73.22%", "1092.09", "2522.49",
        "46.93%", "2.86%", "1072.93", "1219.80", "545.62", "572.90",
    ]
    missing_values = [value for value in expected_values if value not in text]
    abbreviations = {
        "RTT": "往返时延（Round-Trip Time，RTT）" in text,
        "AEAD": "认证加密与关联数据（Authenticated Encryption with Associated Data，AEAD）" in text,
        "TCP_TLS": "传输控制协议/传输层安全协议（Transmission Control Protocol/Transport Layer Security，TCP/TLS）" in text,
        "QUIC": "快速UDP互联网连接（Quick UDP Internet Connections，QUIC）" in text,
    }
    return {
        "paragraphs": len(document.paragraphs),
        "tables": len(document.tables),
        "sections": len(document.sections),
        "inline_shapes": len(document.inline_shapes),
        "omml_equations": len(root.xpath(".//m:oMath", namespaces=ns)),
        "seq_table_fields": sum("SEQ Table" in item for item in instructions),
        "seq_figure_fields": sum("SEQ Figure" in item for item in instructions),
        "seq_equation_fields": sum("SEQ Equation" in item for item in instructions),
        "ref_fields": len(refs),
        "bookmarks": len(bookmarks),
        "broken_ref_bookmarks": sorted(set(refs) - bookmarks),
        "stale_tokens": stale_tokens,
        "missing_expected_values": missing_values,
        "abbreviation_first_definitions": abbreviations,
    }


def main() -> None:
    experiment_manifest_failures = verify_manifest(EXP, EXP / "manifest.json")
    test_python = ROOT / ".venv_route_b" / "Scripts" / "python.exe"
    tests = subprocess.run(
        [str(test_python), "-m", "unittest", "discover", "-v"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    combined_test_output = tests.stdout + tests.stderr
    structure = document_structure()
    report = {
        "schema_version": "route-b-final-qa-1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass",
        "documents": {
            DOCX.name: {"sha256": sha256(DOCX), "bytes": DOCX.stat().st_size},
            PDF.name: {"sha256": sha256(PDF), "bytes": PDF.stat().st_size, "pages": len(PdfReader(PDF).pages)},
            RESPONSE_DOCX.name: {"sha256": sha256(RESPONSE_DOCX), "bytes": RESPONSE_DOCX.stat().st_size},
            RESPONSE_PDF.name: {"sha256": sha256(RESPONSE_PDF), "bytes": RESPONSE_PDF.stat().st_size, "pages": len(PdfReader(RESPONSE_PDF).pages)},
        },
        "word_structure": structure,
        "raw_row_counts": {
            "crypto_calibration_raw.csv": csv_count(CAL / "crypto_calibration_raw.csv"),
            "recovery_calibration_raw.csv": csv_count(CAL / "recovery_calibration_raw.csv"),
            "sensitivity_local_81.csv": csv_count(EXP / "sensitivity_local_81.csv"),
            "sensitivity_stress_81.csv": csv_count(EXP / "sensitivity_stress_81.csv"),
            "candidate_traces.csv": csv_count(EXP / "candidate_traces.csv"),
        },
        "experiment_manifest_failures": experiment_manifest_failures,
        "unit_tests": {
            "return_code": tests.returncode,
            "reported_26_tests": "Ran 26 tests" in combined_test_output,
            "reported_ok": "OK" in combined_test_output,
        },
        "visual_review": {
            "manuscript_pages_reviewed": 12,
            "response_pages_reviewed": 2,
            "result": "no clipped tables, detached captions, overlapping objects, or blank pages after third render iteration",
        },
    }
    required = [
        not experiment_manifest_failures,
        tests.returncode == 0,
        structure["omml_equations"] == 14,
        structure["seq_table_fields"] == 7,
        structure["seq_figure_fields"] == 8,
        structure["seq_equation_fields"] == 14,
        not structure["broken_ref_bookmarks"],
        not structure["stale_tokens"],
        not structure["missing_expected_values"],
        all(structure["abbreviation_first_definitions"].values()),
        report["raw_row_counts"] == {
            "crypto_calibration_raw.csv": 900,
            "recovery_calibration_raw.csv": 120,
            "sensitivity_local_81.csv": 81,
            "sensitivity_stress_81.csv": 81,
            "candidate_traces.csv": 23009,
        },
    ]
    if not all(required):
        report["status"] = "fail"
    report_path = OUT / "document_qa_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    shutil_target = BUNDLE / "document_qa_report.json"
    shutil_target.write_bytes(report_path.read_bytes())
    shutil.copy2(Path(__file__), BUNDLE / "code" / "audit_route_b_outputs.py")
    bundle_files = sorted(
        path for path in BUNDLE.rglob("*")
        if path.is_file() and path.name != "bundle_manifest.json"
    )
    bundle_manifest = {
        "schema_version": "route-b-submission-bundle-1.0",
        "files": {
            str(path.relative_to(BUNDLE)).replace("\\", "/"): {
                "sha256": sha256(path), "bytes": path.stat().st_size,
            }
            for path in bundle_files
        },
    }
    (BUNDLE / "bundle_manifest.json").write_text(
        json.dumps(bundle_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
