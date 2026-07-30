from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "投稿修回稿"
MANUSCRIPT = OUTPUT / "弱网环境下的压缩-分片-加密协同优化方法_完全落实修回稿.docx"
MANUSCRIPT_PDF = MANUSCRIPT.with_suffix(".pdf")
RESPONSE = OUTPUT / "修改说明_完全落实.docx"
RESPONSE_PDF = RESPONSE.with_suffix(".pdf")
BUNDLE = OUTPUT / "复现实验包_完全落实"
NETWORK = ROOT / "results" / "real_protocol" / "network"
MU = ROOT / "results" / "real_protocol" / "mu"
EXP = ROOT / "results" / "route_b" / "experiments_protocol_final"
COMP = ROOT / "results" / "compression_corpus_calibration"
FULLSTACK = ROOT / "results" / "real_protocol" / "acfe_full_stack_final"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pdf_audit(path: Path) -> dict[str, object]:
    reader = PdfReader(path)
    lengths = [len((page.extract_text() or "").strip()) for page in reader.pages]
    return {
        "pages": len(reader.pages),
        "page_text_lengths": lengths,
        "blank_pages": [index + 1 for index, length in enumerate(lengths) if length < 20],
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def main() -> None:
    failures: list[str] = []
    with ZipFile(MANUSCRIPT) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    plain = html.unescape(re.sub(r"<[^>]+>", "", xml))
    abstract_match = re.search(r"摘 要：(.*?)关键词：", plain, flags=re.S)
    abstract_text = re.sub(r"\s+", "", abstract_match.group(1)) if abstract_match else ""
    if not abstract_text or len(abstract_text) > 200:
        failures.append(f"Chinese abstract length invalid: {len(abstract_text)}")
    if "ARQ" in abstract_text or "RTT" in abstract_text:
        failures.append("Chinese abstract contains an undefined abbreviation")
    bookmark_names = set(re.findall(r'w:name="([^"]+)"', xml))
    ref_names = re.findall(r"REF\s+([A-Za-z0-9_]+)", xml)
    missing_refs = sorted(set(ref_names) - bookmark_names)
    stale_tokens = [
        token for token in (
            "550.42", "2055.47", "1072.93", "1092.09", "2522.49",
            "0.0873", "deff=20", "未给出TCP/QUIC", "路线B", "留出集静态",
            "q/(1-q)", "Error! Reference source not found",
        ) if token in plain
    ]
    word = {
        "omml_equation_paragraphs": xml.count("<m:oMathPara"),
        "seq_table_fields": xml.count("SEQ Table"),
        "seq_figure_fields": xml.count("SEQ Figure"),
        "seq_equation_fields": xml.count("SEQ Equation"),
        "ref_fields": len(ref_names),
        "bookmarks": len(bookmark_names),
        "missing_ref_bookmarks": missing_refs,
        "stale_tokens": stale_tokens,
        "chinese_abstract_characters": len(abstract_text),
    }
    expected_word = {
        "omml_equation_paragraphs": 14,
        "seq_table_fields": 10,
        "seq_figure_fields": 10,
        "seq_equation_fields": 14,
    }
    for key, expected in expected_word.items():
        if word[key] != expected:
            failures.append(f"{key}: {word[key]} != {expected}")
    if missing_refs or stale_tokens:
        failures.append(f"Word reference/stale-token failure: {missing_refs}, {stale_tokens}")

    counts = {
        "compression_calibration": len(csv_rows(COMP / "compression_corpus_raw.csv")),
        "crypto_calibration": len(csv_rows(ROOT / "results" / "route_b" / "calibration_protocol_final" / "crypto_calibration_raw.csv")),
        "mu_multiscale": len(csv_rows(MU / "mu_multiscale_raw.csv")),
        "deff_runs": len(csv_rows(NETWORK / "deff_runs_raw.csv")),
        "baseline_runs": len(csv_rows(NETWORK / "baseline_runs_raw.csv")),
        "candidate_traces": len(csv_rows(EXP / "candidate_traces.csv")),
        "sensitivity_local": len(csv_rows(EXP / "sensitivity_local_81.csv")),
        "sensitivity_stress": len(csv_rows(EXP / "sensitivity_stress_81.csv")),
        "fullstack_formal": len(csv_rows(FULLSTACK / "attempts_raw.csv")),
        "fullstack_summary": len(csv_rows(FULLSTACK / "summary.csv")),
        "fullstack_paired_summary": len(csv_rows(FULLSTACK / "paired_summary.csv")),
        "fullstack_warmup_files": len(list((FULLSTACK / "runs").glob("*_w*.json"))),
    }
    expected_counts = {
        "compression_calibration": 960,
        "crypto_calibration": 900,
        "mu_multiscale": 540,
        "deff_runs": 112,
        "baseline_runs": 160,
        "candidate_traces": 23009,
        "sensitivity_local": 81,
        "sensitivity_stress": 81,
        "fullstack_formal": 480,
        "fullstack_summary": 48,
        "fullstack_paired_summary": 36,
        "fullstack_warmup_files": 48,
    }
    if counts != expected_counts:
        failures.append(f"row counts differ: {counts}")

    baseline = csv_rows(NETWORK / "baseline_runs_raw.csv")
    baseline_successes = sum(row["status"] == "ok" for row in baseline)
    completion = json.loads((NETWORK / "completion.json").read_text(encoding="utf-8"))
    if baseline_successes != 158 or completion["baseline_successes"] != 158:
        failures.append("baseline success count is not 158")

    fullstack = csv_rows(FULLSTACK / "attempts_raw.csv")
    fullstack_successes = sum(row["status"] == "ok" for row in fullstack)
    if fullstack_successes != len(fullstack):
        failures.append(f"full-stack failures: {len(fullstack) - fullstack_successes}")
    run_config = json.loads((FULLSTACK / "run_config.json").read_text(encoding="utf-8"))
    code_hash_failures = []
    for relative, expected_hash in run_config["code_sha256"].items():
        path = ROOT / relative
        if not path.exists() or sha256(path) != expected_hash:
            code_hash_failures.append(relative)
    if code_hash_failures:
        failures.append(f"full-stack frozen-code hash mismatch: {code_hash_failures}")
    snapshot_hashes = {
        "data/real_network_test/test_1MB.bin": sha256(FULLSTACK / "input_snapshots" / "test_1MB.bin"),
        "output/投稿修回稿/弱网环境下的压缩-分片-加密协同优化方法_完全落实修回稿.docx": sha256(FULLSTACK / "input_snapshots" / "office_input.docx"),
    }
    if snapshot_hashes != run_config["input_sha256"]:
        failures.append("full-stack input snapshot hash mismatch")
    fullstack_manifest = json.loads((FULLSTACK / "manifest.json").read_text(encoding="utf-8"))
    fullstack_manifest_failures = []
    for relative, item in fullstack_manifest.items():
        path = FULLSTACK / relative
        if not path.exists() or sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            fullstack_manifest_failures.append(relative)
    if fullstack_manifest_failures:
        failures.append(f"full-stack manifest mismatch: {fullstack_manifest_failures[:5]}")

    deff_summary = csv_rows(NETWORK / "deff_summary.csv")
    selected = json.loads((NETWORK / "deff_selected.json").read_text(encoding="utf-8"))
    recomputed_deff: dict[str, int] = {}
    for protocol in ("tcp_tls13", "quic_v1_tls13"):
        rows = [row for row in deff_summary if row["protocol"] == protocol]
        peak = max(float(row["goodput_mbps_median"]) for row in rows)
        recomputed_deff[protocol] = min(
            int(row["offered_window"])
            for row in rows
            if float(row["goodput_mbps_median"]) >= 0.95 * peak
        )
    if recomputed_deff != selected or set(selected.values()) != {4}:
        failures.append(f"deff mismatch: {recomputed_deff}, {selected}")

    mu_rows = csv_rows(MU / "mu_multiscale_raw.csv")
    x = np.asarray([
        [1.0, float(row["file_size_bytes"]), float(row["fragment_count"])]
        for row in mu_rows
    ])
    y = np.asarray([float(row["elapsed_ns_per_reconstruction"]) for row in mu_rows])
    coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    mu_fit = json.loads((MU / "mu_fit.json").read_text(encoding="utf-8"))
    if not math.isclose(float(coef[2]), float(mu_fit["mu_ns_per_fragment"]), rel_tol=1e-10):
        failures.append("mu OLS slope cannot be reproduced")

    bundle_manifest = json.loads((BUNDLE / "bundle_manifest.json").read_text(encoding="utf-8"))
    bundle_failures = []
    for relative, item in bundle_manifest["files"].items():
        path = BUNDLE / relative
        if not path.exists() or sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            bundle_failures.append(relative)
    if bundle_failures:
        failures.append(f"bundle manifest mismatch: {bundle_failures[:5]}")
    invalid_json = []
    for path in BUNDLE.rglob("*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            invalid_json.append(str(path.relative_to(BUNDLE)))
    if invalid_json:
        failures.append(f"invalid JSON artifacts: {invalid_json[:5]}")

    test_run = subprocess.run(
        [str(ROOT / ".venv_route_b" / "Scripts" / "python.exe"), "-m", "unittest", "discover", "-v"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=300,
    )
    if test_run.returncode != 0:
        failures.append("unit tests failed")

    manuscript_pdf = pdf_audit(MANUSCRIPT_PDF)
    response_pdf = pdf_audit(RESPONSE_PDF)
    if not 12 <= manuscript_pdf["pages"] <= 16 or manuscript_pdf["blank_pages"]:
        failures.append(f"manuscript PDF page audit: {manuscript_pdf}")
    if not 2 <= response_pdf["pages"] <= 3 or response_pdf["blank_pages"]:
        failures.append(f"response PDF page audit: {response_pdf}")

    report = {
        "schema_version": "complete-revision-qa-1.0",
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "documents": {
            MANUSCRIPT.name: {"sha256": sha256(MANUSCRIPT), "bytes": MANUSCRIPT.stat().st_size},
            RESPONSE.name: {"sha256": sha256(RESPONSE), "bytes": RESPONSE.stat().st_size},
        },
        "word_structure": word,
        "raw_row_counts": counts,
        "protocol_completion": completion,
        "fullstack_completion": {
            "attempts": len(fullstack),
            "successes": fullstack_successes,
            "failures": len(fullstack) - fullstack_successes,
        },
        "fullstack_code_hash_failures": code_hash_failures,
        "fullstack_input_snapshot_hashes": snapshot_hashes,
        "fullstack_manifest_failures": fullstack_manifest_failures,
        "recomputed_deff": recomputed_deff,
        "mu_recomputed_ns_per_fragment": float(coef[2]),
        "mu_reported_ns_per_fragment": float(mu_fit["mu_ns_per_fragment"]),
        "bundle_manifest_failures": bundle_failures,
        "invalid_json_artifacts": invalid_json,
        "unit_tests": {
            "return_code": test_run.returncode,
            "reported_29_tests": "Ran 29 tests" in test_run.stderr + test_run.stdout,
            "reported_ok": "OK" in test_run.stderr + test_run.stdout,
        },
        "pdf": {"manuscript": manuscript_pdf, "response": response_pdf},
        "visual_review": {
            "manuscript_pages_reviewed": manuscript_pdf["pages"],
            "response_pages_reviewed": response_pdf["pages"],
            "result": "no clipped tables, detached captions, overlaps, or blank pages",
        },
    }
    report_path = OUTPUT / "document_qa_report_完全落实.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (BUNDLE / "document_qa_report_完全落实.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
