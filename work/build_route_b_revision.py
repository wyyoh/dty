"""Build the Route-B manuscript, response letter, and reproducibility bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

FIGURE_ONLY = "--figures-only" in sys.argv
if not FIGURE_ONLY:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "output" / "投稿修回稿" / "弱网环境下的压缩-分片-加密协同优化方法_证据一致修回稿.docx"
CAL_DIR = ROOT / "results" / "route_b" / "calibration_protocol_final"
EXP_DIR = ROOT / "results" / "route_b" / "experiments_protocol_final"
NETWORK_DIR = ROOT / "results" / "real_protocol" / "network"
MU_DIR = ROOT / "results" / "real_protocol" / "mu"
COMP_DIR = ROOT / "results" / "compression_corpus_calibration"
FULLSTACK_DIR = ROOT / "results" / "real_protocol" / "acfe_full_stack_final"
OUTPUT_DIR = ROOT / "output" / "投稿修回稿"
MANUSCRIPT = OUTPUT_DIR / "弱网环境下的压缩-分片-加密协同优化方法_完全落实修回稿.docx"
RESPONSE = OUTPUT_DIR / "修改说明_完全落实.docx"
BUNDLE = OUTPUT_DIR / "复现实验包_完全落实"
FIG_WORK = ROOT / "work" / "complete_revision_figures"


def read_csv(name: str) -> list[dict[str, str]]:
    with (EXP_DIR / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


BASELINE = read_csv("baseline_comparison.csv")
ABLATION = read_csv("ablation_7.csv")
SECURITY = read_csv("security_requirements.csv")
SWEEPS = read_csv("network_sweeps.csv")
SENS_LOCAL = read_csv("sensitivity_local_81.csv")
SENS_STRESS = read_csv("sensitivity_stress_81.csv")
RECOVERY_SUMMARY = read_csv("recovery_calibration_summary.csv")
CONTENT_PROFILES = read_csv("content_profile_results.csv")
CALIBRATION = json.loads((CAL_DIR / "calibration_profiles.json").read_text(encoding="utf-8"))
CAL_STATS = json.loads((EXP_DIR / "calibration_statistics.json").read_text(encoding="utf-8"))
with (NETWORK_DIR / "baseline_summary.csv").open(encoding="utf-8", newline="") as handle:
    PROTOCOL_SUMMARY = list(csv.DictReader(handle))
with (NETWORK_DIR / "baseline_pooled_failure_aware.csv").open(encoding="utf-8-sig", newline="") as handle:
    PROTOCOL_POOLED = list(csv.DictReader(handle))
with (NETWORK_DIR / "deff_summary.csv").open(encoding="utf-8", newline="") as handle:
    DEFF_SUMMARY = list(csv.DictReader(handle))
DEFF_SELECTED = json.loads((NETWORK_DIR / "deff_selected.json").read_text(encoding="utf-8"))
DEFF_BOOTSTRAP = json.loads((NETWORK_DIR / "deff_bootstrap.json").read_text(encoding="utf-8"))
MU_FIT = json.loads((MU_DIR / "mu_fit.json").read_text(encoding="utf-8"))
PROTOCOL_COMPLETION = json.loads((NETWORK_DIR / "completion.json").read_text(encoding="utf-8"))
COMPRESSION_PROFILES = json.loads((COMP_DIR / "compression_profiles.json").read_text(encoding="utf-8"))
with (COMP_DIR / "compression_corpus_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
    COMPRESSION_SUMMARY = list(csv.DictReader(handle))
with (FULLSTACK_DIR / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
    FULLSTACK_SUMMARY = list(csv.DictReader(handle))
with (FULLSTACK_DIR / "paired_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
    FULLSTACK_PAIRED = list(csv.DictReader(handle))
with (FULLSTACK_DIR / "attempts_raw.csv").open(encoding="utf-8-sig", newline="") as handle:
    FULLSTACK_ATTEMPTS = list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clear_document(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def set_columns(section, count: int) -> None:
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), "426")


def switch_columns(doc: Document, count: int) -> None:
    section = doc.add_section(WD_SECTION.CONTINUOUS)
    set_columns(section, count)


def set_update_fields(doc: Document) -> None:
    settings = doc.settings.element
    for old in settings.findall(qn("w:updateFields")):
        settings.remove(old)
    node = OxmlElement("w:updateFields")
    node.set(qn("w:val"), "true")
    settings.append(node)


def add_no_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = OxmlElement(f"w:{edge}")
        tag.set(qn("w:val"), "nil")
        borders.append(tag)


class Fields:
    def __init__(self) -> None:
        self.bookmark_id = 10
        self.seq = {"Table": 0, "Figure": 0, "Equation": 0}
        self.display: dict[str, str] = {}

    def _field(self, paragraph, instruction: str, display: str, bookmark: str | None = None) -> None:
        if bookmark:
            start = OxmlElement("w:bookmarkStart")
            start.set(qn("w:id"), str(self.bookmark_id))
            start.set(qn("w:name"), bookmark)
            paragraph._p.append(start)
        run = OxmlElement("w:r")
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        begin.set(qn("w:dirty"), "true")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {instruction} "
        separate = OxmlElement("w:fldChar")
        separate.set(qn("w:fldCharType"), "separate")
        text = OxmlElement("w:t")
        text.text = display
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        for node in (begin, instr, separate, text, end):
            run.append(node)
        paragraph._p.append(run)
        if bookmark:
            stop = OxmlElement("w:bookmarkEnd")
            stop.set(qn("w:id"), str(self.bookmark_id))
            paragraph._p.append(stop)
            self.bookmark_id += 1
            self.display[bookmark] = display

    def seq_field(self, paragraph, kind: str, bookmark: str) -> int:
        self.seq[kind] += 1
        number = self.seq[kind]
        self._field(paragraph, f"SEQ {kind} \\* ARABIC", str(number), bookmark)
        return number

    def ref_field(self, paragraph, bookmark: str) -> None:
        self._field(paragraph, f"REF {bookmark} \\h", self.display.get(bookmark, "0"))


FIELDS = Fields()


def style_name(doc: Document, preferred: str, fallback: str = "Normal") -> str:
    return preferred if preferred in {style.name for style in doc.styles} else fallback


def paragraph(doc: Document, text: str = "", style: str = "正文样式"):
    p = doc.add_paragraph(style=style_name(doc, style))
    if text:
        p.add_run(text)
    return p


def heading(doc: Document, text: str, level: int = 1):
    return paragraph(doc, text, "一级标题样式" if level == 1 else "二级标题样式")


def crossref_paragraph(
    doc: Document, prefix: str, bookmark: str, suffix: str, style: str = "正文样式",
):
    p = paragraph(doc, style=style)
    p.add_run(prefix)
    FIELDS.ref_field(p, bookmark)
    p.add_run(suffix)
    return p


def caption(doc: Document, kind: str, bookmark: str, title: str):
    style = "中文表序样式" if kind == "Table" else "中文图序样式"
    p = paragraph(doc, style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.keep_together = True
    p.add_run("表" if kind == "Table" else "图")
    FIELDS.seq_field(p, kind, bookmark)
    p.add_run(f" {title}")
    return p


def equation(doc: Document, bookmark: str, linear_text: str, *, full_width: bool = False):
    if full_width:
        switch_columns(doc, 1)
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Inches(5.65 if full_width else 2.35)
    table.columns[1].width = Inches(0.60 if full_width else 0.65)
    add_no_borders(table)
    left, right = table.rows[0].cells
    geometry = ((left, 8136), (right, 864)) if full_width else ((left, 3384), (right, 936))
    for cell, width in geometry:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_w = tc_pr.find(qn("w:tcW"))
        if tc_w is None:
            tc_w = OxmlElement("w:tcW")
            tc_pr.append(tc_w)
        tc_w.set(qn("w:w"), str(width))
        tc_w.set(qn("w:type"), "dxa")
    left.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    right.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    lp = left.paragraphs[0]
    lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    math_para = OxmlElement("m:oMathPara")
    math = OxmlElement("m:oMath")
    math_run = OxmlElement("m:r")
    rpr = OxmlElement("m:rPr")
    sty = OxmlElement("m:sty")
    sty.set(qn("m:val"), "p")
    rpr.append(sty)
    math_run.append(rpr)
    word_rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Cambria Math")
    fonts.set(qn("w:hAnsi"), "Cambria Math")
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "21")
    word_rpr.extend((fonts, size))
    math_run.append(word_rpr)
    text = OxmlElement("m:t")
    text.text = linear_text
    math_run.append(text)
    math.append(math_run)
    math_para.append(math)
    lp._p.append(math_para)
    rp = right.paragraphs[0]
    rp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rp.add_run("(")
    FIELDS.seq_field(rp, "Equation", bookmark)
    rp.add_run(")")
    if full_width:
        switch_columns(doc, 2)
    return table


def set_cell_text(cell, text: str, *, bold: bool = False, size: float = 8.5):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(str(text))
    r.bold = bold
    r.font.size = Pt(size)
    r.font.name = "宋体"
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def data_table(doc: Document, headers: list[str], rows: list[list[object]], widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True, size=8.0)
    header_pr = table.rows[0]._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    header_pr.append(repeat)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value, size=8.0)
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
    section = doc.sections[-1]
    usable_dxa = int(
        (section.page_width - section.left_margin - section.right_margin) / 635
    )
    if widths is None:
        columns = list(zip(headers, *rows)) if rows else [(header,) for header in headers]
        weights = []
        for values in columns:
            longest = max(len(str(value)) for value in values)
            weights.append(min(24, max(6, longest)))
        raw = [usable_dxa * weight / sum(weights) for weight in weights]
        widths = [int(value) for value in raw]
        widths[-1] += usable_dxa - sum(widths)
    elif sum(widths) != usable_dxa:
        scale = usable_dxa / sum(widths)
        widths = [int(value * scale) for value in widths]
        widths[-1] += usable_dxa - sum(widths)
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    tbl_w.set(qn("w:w"), str(usable_dxa))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = OxmlElement("w:tblInd")
    tbl_ind.set(qn("w:w"), "0")
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_ind)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(width))
        grid.append(grid_col)
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            tc_w = cell._tc.get_or_add_tcPr().first_child_found_in("w:tcW")
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
    old_borders = tbl_pr.first_child_found_in("w:tblBorders")
    if old_borders is not None:
        tbl_pr.remove(old_borders)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "single" if edge in ("top", "bottom") else "nil")
        if edge in ("top", "bottom"):
            node.set(qn("w:sz"), "8")
            node.set(qn("w:color"), "000000")
        borders.append(node)
    tbl_pr.append(borders)
    for cell in table.rows[0].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_borders = OxmlElement("w:tcBorders")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:color"), "000000")
        tc_borders.append(bottom)
        tc_pr.append(tc_borders)
    return table


def add_figure(doc: Document, image_path: Path, bookmark: str, title: str, width=6.25):
    switch_columns(doc, 1)
    p = paragraph(doc, style="正文样式")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.keep_together = True
    p.add_run().add_picture(str(image_path), width=Inches(width))
    caption(doc, "Figure", bookmark, title)
    switch_columns(doc, 2)


def make_doc_figures() -> dict[str, Path]:
    journal_paths = {
        "flow": FIG_WORK / "workflow.png",
        "calibration": FIG_WORK / "calibration_costs.png",
        "baseline": FIG_WORK / "baseline_comparison.png",
        "loss": FIG_WORK / "sweep_loss_rate.png",
        "size": FIG_WORK / "sweep_file_size_mb.png",
        "security": FIG_WORK / "security_requirements.png",
        "ablation": FIG_WORK / "ablation_7.png",
        "sensitivity": FIG_WORK / "sensitivity_combined.png",
        "deff": FIG_WORK / "deff_protocol_calibration.png",
        "fullstack": FIG_WORK / "fullstack_validation.png",
        "protocol_loss": FIG_WORK / "protocol_loss.png",
        "protocol_size": FIG_WORK / "protocol_size.png",
    }
    missing = [path for path in journal_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Generate journal figures with work/make_journal_figures.py first: "
            + ", ".join(map(str, missing))
        )
    return journal_paths

    # Legacy figure code is retained below for comparison with earlier drafts.
    FIG_WORK.mkdir(parents=True, exist_ok=True)
    flow = FIG_WORK / "workflow.png"
    calibration = FIG_WORK / "calibration_costs.png"
    sensitivity = FIG_WORK / "sensitivity_combined.png"
    paths = {
        "flow": flow,
        "calibration": calibration,
        "loss": EXP_DIR / "figures" / "sweep_loss_rate.png",
        "size": EXP_DIR / "figures" / "sweep_file_size_mb.png",
        "baseline": EXP_DIR / "figures" / "baseline_comparison.png",
        "security": EXP_DIR / "figures" / "security_requirements.png",
        "ablation": EXP_DIR / "figures" / "ablation_7.png",
        "sensitivity": sensitivity,
        "deff": NETWORK_DIR / "figures" / "deff_protocol_calibration.png",
        "protocol_loss": NETWORK_DIR / "figures" / "real_protocol_loss_baselines.png",
        "protocol_size": NETWORK_DIR / "figures" / "real_protocol_file_size_baselines.png",
    }
    if flow.exists() and calibration.exists() and sensitivity.exists():
        return paths
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 12})

    fig, ax = plt.subplots(figsize=(9.0, 2.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    labels = [
        (0.25, "Input\nS,B,R,p,security"),
        (2.15, "Capability\npruning"),
        (4.05, "Enumerate\n(c,f,m)"),
        (5.95, "ACFE\ndelay model"),
        (7.85, "Minimum\nfeasible delay"),
    ]
    colors = ["#d9eaf7", "#ffd6a5", "#cdeccf", "#d9d2e9", "#f6c7c7"]
    for (x, label), color in zip(labels, colors):
        box = plt.Rectangle((x, 0.65), 1.45, 1.05, facecolor=color, edgecolor="#365f91", linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + 0.725, 1.175, label, ha="center", va="center", fontsize=9)
    for x in (1.7, 3.6, 5.5, 7.4):
        ax.annotate("", xy=(x + 0.4, 1.175), xytext=(x, 1.175), arrowprops=dict(arrowstyle="->", lw=1.4, color="#365f91"))
    ax.text(4.95, 0.2, "compression → fragment → per-fragment authenticated encryption → transfer → authenticate/recover", ha="center", fontsize=8.5, color="#333333")
    fig.tight_layout()
    fig.savefig(flow, dpi=240, bbox_inches="tight")
    plt.close(fig)

    profiles = CALIBRATION["crypto_profiles"]
    names = ["CTR", "CBC", "CBC-HMAC", "GCM", "TLS13-GCM"]
    modes = list(profiles)
    enc = [profiles[m]["encryption_cost_per_MB"] for m in modes]
    dec = [profiles[m]["decryption_cost_per_MB"] for m in modes]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.bar(x - 0.18, enc, 0.36, label="Encrypt", color="#4c78a8")
    ax.bar(x + 0.18, dec, 0.36, label="Decrypt/authenticate", color="#72b7b2")
    ax.set_xticks(x, names, rotation=15)
    ax.set_ylabel("Measured adapter cost (s/MiB)")
    ax.set_title("Strict SM4 adapter calibration")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(calibration, dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), constrained_layout=True)
    for ax, rows, title in zip(axes, (SENS_LOCAL, SENS_STRESS), ("Local grid (81 runs)", "Stress grid (81 runs)")):
        depths = sorted({float(r["effective_pipeline_depth"]) for r in rows})
        mus = sorted({float(r["mu_seconds_per_fragment"]) for r in rows})
        grid = np.array([[next(float(r["total_time_seconds"]) for r in rows if float(r["effective_pipeline_depth"]) == d and float(r["mu_seconds_per_fragment"]) == mu) for d in depths] for mu in mus])
        im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(depths)), [f"{d:g}" for d in depths], rotation=45)
        ax.set_yticks(range(len(mus)), [f"{mu*1e6:g}" for mu in mus])
        ax.set_xlabel("Effective pipeline depth")
        ax.set_ylabel("μ (μs/fragment)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Delay (s)")
    fig.savefig(sensitivity, dpi=240, bbox_inches="tight")
    plt.close(fig)

    return paths


def get_sweep(method: str, variable: str, value: float) -> dict[str, str]:
    return next(row for row in SWEEPS if row["method"] == method and row["sweep_variable"] == variable and math.isclose(float(row["sweep_value"]), value))


def protocol_row(experiment: str, protocol: str, *, file_size: int, loss: float) -> dict[str, str]:
    return next(
        row for row in PROTOCOL_SUMMARY
        if row["experiment"] == experiment
        and row["protocol"] == protocol
        and int(row["file_size_bytes"]) == file_size
        and math.isclose(float(row["loss_percent"]), loss)
    )


def pooled_protocol_row(protocol: str, *, file_size: int, loss: float) -> dict[str, str]:
    return next(
        row for row in PROTOCOL_POOLED
        if row["protocol"] == protocol
        and int(row["file_size_bytes"]) == file_size
        and math.isclose(float(row["loss_percent"]), loss)
    )


def fullstack_row(input_name: str, protocol: str, loss: float, method: str) -> dict[str, str]:
    return next(
        row for row in FULLSTACK_SUMMARY
        if row["input_name"] == input_name
        and row["protocol"] == protocol
        and math.isclose(float(row["loss_percent"]), loss)
        and row["method"] == method
    )


def fullstack_paired_row(input_name: str, protocol: str, loss: float, reference: str) -> dict[str, str]:
    return next(
        row for row in FULLSTACK_PAIRED
        if row["input_name"] == input_name
        and row["protocol"] == protocol
        and math.isclose(float(row["loss_percent"]), loss)
        and row["reference_method"] == reference
    )


def reduction(reference: float, value: float) -> float:
    return 100.0 * (reference - value) / reference


def sensitivity_digest(rows: list[dict[str, str]]) -> tuple[float, float, str]:
    values = [float(row["total_time_seconds"]) for row in rows]
    counts: dict[int, int] = {}
    for row in rows:
        counts[int(row["fragment_size_bytes"])] = counts.get(int(row["fragment_size_bytes"]), 0) + 1
    strategy_text = "；".join(f"{count}组{size//1024} KiB" for size, count in sorted(counts.items()))
    return min(values), max(values), strategy_text


def build_manuscript(figures: dict[str, Path]) -> None:
    model = {row["method"]: row for row in BASELINE}
    fixed_time = float(model["FixedProfile"]["total_time_seconds"])
    held_time = float(model["HeldOutBestStatic"]["total_time_seconds"])
    sequential_time = float(model["Sequential-CFE"]["total_time_seconds"])
    acfe_time = float(model["ACFE"]["total_time_seconds"])
    default_gain = reduction(fixed_time, acfe_time)
    held_gain = reduction(held_time, acfe_time)
    high_held = float(get_sweep("HeldOutBestStatic", "loss_rate", 0.20)["total_time_seconds"])
    high_acfe = float(get_sweep("ACFE", "loss_rate", 0.20)["total_time_seconds"])
    high_held_success = float(get_sweep("HeldOutBestStatic", "loss_rate", 0.20)["delivery_success_probability"])
    high_acfe_success = float(get_sweep("ACFE", "loss_rate", 0.20)["delivery_success_probability"])
    ablation = {row["ablation"]: row for row in ABLATION}
    single_best_name = min(("Only-C", "Only-F", "Only-E"), key=lambda name: float(ablation[name]["total_time_seconds"]))
    pair_best_name = min(("C+F", "F+E", "C+E"), key=lambda name: float(ablation[name]["total_time_seconds"]))
    single_best = float(ablation[single_best_name]["total_time_seconds"])
    pair_best = float(ablation[pair_best_name]["total_time_seconds"])
    local_min, local_max, local_strategies = sensitivity_digest(SENS_LOCAL)
    stress_min, stress_max, stress_strategies = sensitivity_digest(SENS_STRESS)
    mu_us = float(MU_FIT["mu_ns_per_fragment"]) / 1000.0
    mu_ci_us = [float(value) / 1000.0 for value in MU_FIT["mu_bootstrap_95_ci_ns"]]
    recovery_intercept_ms = float(MU_FIT["intercept_ns"]) / 1e6
    recovery_beta_ns = float(MU_FIT["beta_byte_ns_per_byte"])
    default_compression = COMPRESSION_PROFILES["profiles"]["synthetic_binary"]["levels"]
    default_ratios = "/".join(
        f"{float(default_compression[str(level)]['compression_ratio']):.4f}"
        for level in range(4)
    )
    deff = int(DEFF_SELECTED["tcp_tls13"])
    deff_tcp = DEFF_BOOTSTRAP["protocols"]["tcp_tls13"]
    deff_quic = DEFF_BOOTSTRAP["protocols"]["quic_v1_tls13"]
    tls_20 = protocol_row("loss", "tcp_tls13", file_size=1024 * 1024, loss=20)
    quic_20 = protocol_row("loss", "quic_v1_tls13", file_size=1024 * 1024, loss=20)
    tls_20_pooled = pooled_protocol_row("tcp_tls13", file_size=1024 * 1024, loss=20)
    quic_20_pooled = pooled_protocol_row("quic_v1_tls13", file_size=1024 * 1024, loss=20)
    fullstack_inputs = list(dict.fromkeys(row["input_name"] for row in FULLSTACK_SUMMARY))
    fullstack_successes = sum(row["status"] == "ok" for row in FULLSTACK_ATTEMPTS)
    acfe_decisions = [float(row["decision_seconds"]) for row in FULLSTACK_ATTEMPTS if row["method"] == "ACFE"]
    sequential_decisions = [float(row["decision_seconds"]) for row in FULLSTACK_ATTEMPTS if row["method"] == "Sequential-CFE"]
    paired_ranges = {
        reference: (
            min(float(row["reduction_percent_median"]) for row in FULLSTACK_PAIRED if row["reference_method"] == reference),
            max(float(row["reduction_percent_median"]) for row in FULLSTACK_PAIRED if row["reference_method"] == reference),
        )
        for reference in ("FixedProfile", "HeldOutBestStatic", "Sequential-CFE")
    }
    fullstack_ratio_ranges = {
        input_name: (
            min(float(row["actual_compression_ratio_median"]) for row in FULLSTACK_SUMMARY if row["input_name"] == input_name),
            max(float(row["actual_compression_ratio_median"]) for row in FULLSTACK_SUMMARY if row["input_name"] == input_name),
        )
        for input_name in fullstack_inputs
    }
    fullstack_condition_keys = [
        (input_name, protocol, loss)
        for input_name in fullstack_inputs
        for protocol in ("tcp_tls13", "quic_v1_tls13")
        for loss in (0.0, 2.0, 10.0)
    ]
    same_config_count = 0
    training_static_faster_count = 0
    for input_name, protocol, loss in fullstack_condition_keys:
        acfe_row = fullstack_row(input_name, protocol, loss, "ACFE")
        seq_row = fullstack_row(input_name, protocol, loss, "Sequential-CFE")
        held_row = fullstack_row(input_name, protocol, loss, "HeldOutBestStatic")
        config_fields = ("configured_compression_level", "configured_fragment_size_bytes", "configured_encryption_mode")
        if all(acfe_row[field] == seq_row[field] for field in config_fields):
            same_config_count += 1
        if float(held_row["decision_inclusive_total_seconds_median"]) < float(acfe_row["decision_inclusive_total_seconds_median"]):
            training_static_faster_count += 1
    doc = Document(TEMPLATE)
    clear_document(doc)
    set_columns(doc.sections[0], 1)
    set_update_fields(doc)
    props = doc.core_properties
    props.title = "弱网环境下的压缩-分片-加密协同优化方法"
    props.subject = "基于实测SM4校准与安全能力向量硬约束的确定性协同优化"
    props.author = "许盛伟；窦天佑；吴仪滟"
    props.keywords = "弱网传输；协同优化；SM4；认证加密；可复现实验"
    props.comments = ""

    paragraph(doc, "弱网环境下的压缩-分片-加密协同优化方法", "（中）标题样式")
    paragraph(doc, "许盛伟¹²³，窦天佑¹，吴仪滟¹", "（中）作者姓名样式")
    paragraph(doc, "（1. 北京电子科技学院密码科学与技术系，北京 100070；2. 北京邮电大学网络空间安全学院，北京 100876；3. 中国科学技术大学网络空间安全学院，安徽 合肥 230026）", "（中）作者单位样式")

    abstract_cn = (
        "摘 要：面向弱网安全文件传输，提出自适应压缩—分片—加密协同优化方法（ACFE）。方法以安全能力和交付概率为硬约束，在120个候选配置中选择应用层整片重试解析时延最小策略。利用8类文件、SM4微基准及真实协议测量标定参数。默认100 MiB场景下，时延为388.04 s，较固定和训练集静态方案降低48.23%和0.93%，与顺序法持平。全链路中训练集静态方案在11/12条件更快，解析排序受协议语义限制。"
    )
    paragraph(doc, abstract_cn, "（中）摘要样式")
    paragraph(doc, "关键词：弱网传输；协同优化；SM4；认证加密；硬约束剪枝；可复现实验", "摘要")
    paragraph(doc, "中图分类号：TP393    文献标志码：A", "摘要")
    paragraph(doc, "Collaborative optimization of compression, fragmentation and encryption for weak-network transmission", "（英）标题样式")
    paragraph(doc, "XU Shengwei¹²³, DOU Tianyou¹, WU Yiyan¹", "（英）作者姓名样式")
    paragraph(doc, "1. Department of Cryptography and Technology, Beijing Electronic Science and Technology Institute, Beijing 100070, China; 2. School of Cyberspace Security, Beijing University of Posts and Telecommunications, Beijing 100876, China; 3. School of Cyber Science and Technology, University of Science and Technology of China, Hefei 230026, China", "（英）作者单位样式")
    abstract_en = (
        "Abstract: An adaptive compression-fragmentation-encryption method (ACFE) was developed for secure file transfer over weak networks. Security capability and delivery probability were enforced as hard constraints, and the minimum-delay configuration was selected from 120 application-layer whole-fragment-retry candidates. Parameters were calibrated with eight file types, SM4 microbenchmarks, and TCP/TLS and QUIC measurements. In the default 100 MiB scenario, ACFE required 388.04 s, 48.23% below the fixed profile and 0.93% below the training-fitted static profile; it tied sequential optimization. In full-stack tests, the training-fitted static profile was faster in 11 of 12 conditions, exposing the analytical model's protocol-semantic boundary."
    )
    paragraph(doc, abstract_en, "（英）摘要样式")
    paragraph(doc, "Keywords: weak-network transmission; collaborative optimization; SM4; authenticated encryption; hard-constraint pruning; reproducible experiment", "摘要")

    switch_columns(doc, 2)
    heading(doc, "0 引言")
    paragraph(doc, "移动办公、跨域政务协同、边缘计算和应急通信常处于带宽受限、往返时延（Round-Trip Time，RTT）较高和随机丢包并存的链路[1-3]。安全文件传输还包含压缩、分片、密码计算和接收恢复。网络状态或安全需求变化会重新分配重传、RTT窗口和认证开销，固定配置随之偏离最小时延。")
    paragraph(doc, "传输控制协议/传输层安全协议（Transmission Control Protocol/Transport Layer Security，TCP/TLS）和快速UDP互联网连接（Quick UDP Internet Connections，QUIC）负责可靠传输、拥塞控制与握手[4-7]。应用层需要继续选择压缩等级、分片大小和国密保护构造。压缩率决定分片数，分片数影响元数据、逐片随机数、认证标签、确认窗口和恢复成本；密码构造先通过安全能力约束，再进入时延比较。")
    paragraph(doc, "本文采用统一解析模型评估应用参数，用真实协议轨迹标定流水线深度，并以TCP/TLS和QUIC基线验证弱网传输表现。SM4-CBC按机密性构造处理，CBC-HMAC与GCM承担完整性和认证。解析模型与协议基线分别给出数据口径，表图均由原始CSV、应用轨迹、PCAP或qlog生成。主要贡献如下。")
    paragraph(doc, "（1）建立应用层整片重试时延模型。模型联合计算压缩、分片、逐片保护、RTT窗口、整片重试和接收恢复，并用一片跨越的网络包数连接包丢失率与整片失败概率。")
    paragraph(doc, "（2）以安全能力向量实施硬约束剪枝。机密性、完整性、数据认证、对端认证、前向安全性、最小标签位数和压缩许可均在时延计算前检查。应用层SM4构造采用预置密钥，只声明数据保护能力；TLS 1.3解析配置包含对端认证与临时密钥交换能力。")
    paragraph(doc, f"（3）以真实协议轨迹标定参数并建立可复核证据链。112次TCP/TLS与QUIC窗口扫描按预设规则选择deff={deff}，聚类自助法量化选择不确定性；540条多规模恢复观测给出固定、逐字节和逐片成本。有限空间全枚举提供当前候选集内的参考最优，并与顺序基线直接比较。")
    paragraph(doc, "基线包括固定配置安全传输（Fixed-Configuration Secure Transmission，FCST）、传统TCP/TLS传输（Traditional TCP/TLS Transmission，TTT）和QUIC安全传输（QUIC Secure Transmission，QST）。FCST进入同模型与全链路对比，TTT和QST采用真实可靠流运行结果。")
    crossref_paragraph(doc, "同模型方案的核心定量结果见表", "tab_intro", "。各方案共享候选空间和成本参数。20%丢包列采用独立包丢失与整片重试模型。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_intro", "同模型对比方案的定量结果")
    intro_rows = []
    for method in ("FixedProfile", "HeldOutBestStatic", "Sequential-CFE", "ACFE"):
        default = next(row for row in BASELINE if row["method"] == method)
        high = get_sweep(method, "loss_rate", 0.20)
        name = {"FixedProfile": "FCST（预设固定）", "HeldOutBestStatic": "训练集静态", "Sequential-CFE": "顺序C→F→E", "ACFE": "ACFE"}[method]
        intro_rows.append([name, f"{float(default['total_time_seconds']):.2f}", f"{float(default['throughput_mbps']):.3f}", f"{float(high['total_time_seconds']):.2f}", f"{float(high['delivery_success_probability']):.3g}", high["fragment_size_bytes"], default["encryption_mode"]])
    data_table(doc, ["方案", "默认时延/s", "默认吞吐/(Mbit/s)", "p=20%时延/s", "p=20% Psucc", "p=20%分片/B", "默认密码构造"], intro_rows, widths=[1100, 1050, 1150, 1050, 850, 950, 2850])
    fixed_high = float(get_sweep("FixedProfile", "loss_rate", 0.20)["total_time_seconds"])
    paragraph(doc, f"注：默认条件为S=100 MiB、B=10 MiB/s、R=50 ms、p=2%和认证加密需求。应用层整片重试每片最多30次，整文件交付概率门槛为0.99。p=20%时预设固定方案的模型时延为{fixed_high:.2f} s，交付概率低于门槛，标记为不可行。TCP/TLS与QUIC实测结果见§5.3和§5.4。", "正文样式")
    switch_columns(doc, 2)

    heading(doc, "1 相关工作")
    heading(doc, "1.1 弱网传输与分片优化", 2)
    paragraph(doc, "QUIC集成TLS 1.3、流级复用和丢失恢复机制[4-7]。Kyratzis等和Amet等分别在LTE与实时网络中比较QUIC相关机制[1-2]，Perna等给出HTTP/3收益的场景差异[8]。应用层压缩与加密联合处理的收益受内容和计算成本影响[9]。端网协同框架支持按网络状态选择传输配置[10]；Han等分析包大小对确认反馈和流完成时间的影响[11]；4D-MAP面向多路径QUIC调整报文调度[12]；Lenders等研究有损网络中的分片转发[13]。本文在应用层联合选择压缩等级、分片大小和数据保护配置。")
    heading(doc, "1.2 压缩与国密实现", 2)
    paragraph(doc, "压缩—加密联合处理通过减少链路字节数降低传输开销，其收益由文件可压缩性和实现成本共同决定[9]。现有SM4软件优化覆盖RISC-V、ARM、SIMD和通用处理器平台[14-19]。RFC 8998定义TLS 1.3中的SM4-GCM-SM3和SM4-CCM-SM3套件[20]。国密构造已用于车载数据与铁路视频传输[21-22]，FPGA、GPU和混合国密系统进一步扩展了实现平台[23-26]。各平台的单位字节成本不同，本文逐次校准4种应用层SM4构造；TLS13-SM4-GCM-SM3保留为解析成本配置。")
    heading(doc, "1.3 本文定位", 2)
    paragraph(doc, "本文研究应用层候选集内的三个决策：统一计算压缩率、分片数、逐片密码开销和重试期望；用安全能力向量筛选合规构造；保存校准记录与候选策略，使论文数字能够回溯到CSV、配置和代码哈希。")

    heading(doc, "2 ACFE系统与应用层整片重试时延模型")
    heading(doc, "2.1 处理链与总目标", 2)
    crossref_paragraph(doc, "ACFE执行流程如图", "fig_flow", "所示。加密在分片之后逐片进行，关联数据绑定文件名、序号、总片数和目标片大小；接收端先验证每片，再按序恢复。")
    add_figure(doc, figures["flow"], "fig_flow", "ACFE安全约束剪枝与全枚举流程")
    paragraph(doc, "记压缩、分片、加密、握手、首次传输、重传、解密认证和恢复时间分别为Tc、Tf、Te、Th、Tn、Tr、Td和Tμ，则端到端时延为")
    equation(doc, "eq_total", "T=T_c+T_f+T_e+T_h+T_n+T_r+T_d+T_μ")
    crossref_paragraph(doc, "式（", "eq_total", "）覆盖发送、链路和接收三阶段；优化变量为压缩等级c、目标片大小f和密码构造m。")

    heading(doc, "2.2 压缩与分片", 2)
    paragraph(doc, "原始文件大小为S。压缩等级c∈{0,1,2,3}，压缩率ρc、单位成本γc和启动成本δc由对应文件类型的语料校准配置给出。压缩后大小和时间分别为")
    equation(doc, "eq_comp_size", "S_c=ρ_c S")
    equation(doc, "eq_comp_time", "T_c=δ_c+γ_c S/MiB")
    paragraph(doc, "目标片大小f∈{4 KiB,16 KiB,64 KiB,256 KiB,1 MiB,4 MiB}，片数和分片管理时间为")
    equation(doc, "eq_frag_count", "n=⌈S_c/f⌉")
    equation(doc, "eq_frag_time", "T_f=nζ")
    paragraph(doc, "其中ζ=10 μs/片为固定模型配置。4 KiB表示应用层目标片大小，一个应用片可由多个网络包承载。")

    heading(doc, "2.3 逐片密码构造与安全能力", 2)
    paragraph(doc, "系统保护配置包括SM4-CTR、SM4-CBC、SM4-CBC-HMAC-SM3、SM4-GCM和TLS13-SM4-GCM-SM3解析配置。前4项采用预置独立密钥，密钥长度为128 bit。CBC和CTR提供机密性[27]；CBC-HMAC采用先加密后认证，基于散列的消息认证码（Hash-based Message Authentication Code，HMAC）覆盖关联数据、初始向量（Initialization Vector，IV）和密文；GCM提供认证加密与关联数据（Authenticated Encryption with Associated Data，AEAD）[28]。")
    paragraph(doc, "TLS 1.3解析配置假设执行证书认证和临时密钥交换，其对端认证与前向安全性来自协议握手[20,29]。应用层预置密钥构造只声明数据保护能力。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_security_modes", "系统保护配置的安全能力与逐片线格式")
    data_table(doc, ["配置", "机密性", "数据认证", "对端认证", "前向安全", "随机数+标签/B", "说明"], [
        ["SM4-CTR", "是", "否", "否", "否", "16+0", "预置密钥；计数器唯一"],
        ["SM4-CBC", "是", "否", "否", "否", "16+0", "预置密钥；需另配MAC"],
        ["SM4-CBC-HMAC-SM3", "是", "是", "否", "否", "16+32", "预置独立加密/MAC密钥"],
        ["SM4-GCM", "是", "是", "否", "否", "12+16", "预置密钥；128 bit标签"],
        ["TLS13-SM4-GCM-SM3（解析）", "是", "是", "是", "是", "12+16", "假设完整握手；另计1 RTT/2500 B"],
    ], widths=[1800, 700, 900, 900, 900, 1100, 2700])
    switch_columns(doc, 2)
    crossref_paragraph(doc, "表", "tab_security_modes", "区分数据认证与对端认证。需求向量r=(C,I,DA,PA,FS,tmin,comp)逐项检查；压缩许可同时约束c。")
    paragraph(doc, "威胁模型覆盖链路窃听和分片篡改。关联数据绑定文件名、片序号、总片数、片大小、压缩等级和密码构造；每片使用新随机数。预置密钥应用模式不提供对端认证、密钥分发和整文件重放新鲜性，部署时由会话标识或TLS通道补充。")
    equation(doc, "eq_security", "feasible(π,r)=mode_ok(m,r)∧[comp(r)∨c=0]", full_width=True)
    paragraph(doc, "逐片固定开销由随机数、标签和CBC填充组成。若第i片附加字节为hi,m，则密文总量与双向计算时间为")
    equation(doc, "eq_crypto", "D_m=S_c+∑_i h_(i,m); T_x=nσ_(x,m)+κ_(x,m)S_c/MiB, x∈{e,d}", full_width=True)

    heading(doc, "2.4 应用层整片重试的丢失映射", 2)
    paragraph(doc, "本解析后端面向应用层整片自动重传请求（Automatic Repeat reQuest，ARQ）。输入p表示独立网络包丢失概率。设平均线格式片长为d̄，单个网络包有效载荷M=1400 B，则一个应用片平均跨越k个包。一次尝试中的k个包全部到达时，该片成功。TCP与QUIC可靠流采用协议栈包级恢复，其时延由§5.3和§5.4的实测结果给出。")
    equation(doc, "eq_loss_map", "k=⌈d̄/M⌉; q=1-(1-p)^k")
    paragraph(doc, "q为整片一次尝试失败概率。每片最多重试L=30次，额外尝试次数取截断几何期望；整文件交付概率低于η=0.99的候选不进入最优解。")
    equation(doc, "eq_retry", "E[N_retry]=∑_(j=1)^L q^j; P_succ=[1-q^(L+1)]^n≥η", full_width=True)

    heading(doc, "2.5 流水线、重传与恢复", 2)
    paragraph(doc, "设有效流水线深度为deff，正常传输采用ceil(n/deff)个RTT窗口。D包含首次发送的应用数据、逐片开销、元数据和握手字节，Dapp不含握手字节。")
    equation(doc, "eq_trans", "T_n=D/B+⌈n/d_eff⌉R; T_h=h_R R", full_width=True)
    equation(doc, "eq_retrans", "T_r=(D_app/B+nR)∑_(j=1)^L q^j", full_width=True)
    paragraph(doc, "Tμ计入按序字典读取与字节拼接，Td计入解密和认证。恢复回归同时保留固定项β0、逐字节复制项βS和逐片项μ。")
    equation(doc, "eq_recv", "T_μ=β_0+β_S S_c+nμ")

    heading(doc, "3 安全约束下的有限空间全枚举")
    heading(doc, "3.1 候选空间与剪枝", 2)
    paragraph(doc, "三类候选集规模分别为4、6和5，笛卡尔积为")
    equation(doc, "eq_space", "|Ω|=|C||F||M|=4×6×5=120")
    paragraph(doc, "算法先解析需求向量并完成能力剪枝，随后对通过安全约束的候选计算成本。默认AEAD需求允许CBC-HMAC、GCM和TLS13-GCM，72个组合进入成本评估；CTR和CBC对应的48个组合在剪枝阶段终止。交付概率门槛进一步保留36个操作可行组合。")
    heading(doc, "3.2 全局选择与可解释输出", 2)
    paragraph(doc, "可行集合Ωr同时满足安全能力、压缩许可和交付概率门槛。算法选择总时延最小的三元组，并输出所有已评估与已剪枝记录。")
    paragraph(doc, "自适应发生在每次文件发送前：系统读取文件类型与大小，并使用当次估计的带宽、RTT和丢包率选择配置；传输过程中保持该配置不变。全链路实验把策略计算时间计入端到端指标。")
    equation(doc, "eq_objective", "π^*=arg min_(π∈Ω_r) T(π)", full_width=True)
    crossref_paragraph(doc, "式（", "eq_objective", "）将全局最优定义在当前离散候选集、成本参数和独立丢失假设内。单候选计算为常数阶，总体复杂度为O(|C||F||M|)。")

    heading(doc, "4 实验设计与证据链")
    heading(doc, "4.1 实测校准", 2)
    paragraph(doc, "校准平台为AMD Ryzen 7 7840HS（8核16线程）、约28 GB内存、Windows 11和Python 3.12.1；密码后端为gmssl 3.2.2。SM4-GCM先通过RFC 8998已知答案向量验证。4种应用层SM4构造及1个TLS解析成本配置在1、4和16 KiB总数据量及可行的1、4、16 KiB片大小组合上交错执行。每案例2次预热、30次计时，每个配置180条记录，总计900条。TLS解析配置的计时只覆盖逐片SM4-GCM适配器，握手采用模型参数。")
    paragraph(doc, "恢复校准覆盖64 KiB、1 MiB、10 MiB和100 MiB文件，并取4、16、64、256 KiB及1 MiB分片；不超过文件大小的18个组合有效。每组含3次预热和30次正式计时，共540条记录。")
    paragraph(doc, f"回归式Tμ=β0+βSSc+nμ得到β0={recovery_intercept_ms:.4f} ms、βS={recovery_beta_ns:.4f} ns/B和μ={mu_us:.4f} μs/片。按重复轮次聚类的2000次百分位自助法给出μ的95%区间[{mu_ci_us[0]:.4f},{mu_ci_us[1]:.4f}] μs/片，R²={float(MU_FIT['r_squared']):.3f}。该回归刻画本机有序字典读取与字节拼接。")
    paragraph(doc, "协议轨迹标定采用Linux客户端—中间路由器—服务器网络命名空间。中间路由器双向配置25 ms时延、80 Mbit/s与2%独立随机丢包，并固定每轮种子。TLS 1.3与QUIC v1分别扫描窗口1、2、4、8、16、32和64，每点8次，共112次。")
    paragraph(doc, f"预设规则选择达到本协议峰值中位吞吐95%的最小窗口，原始样本均得到deff={deff}。10000次重复轮次聚类自助抽样中，TCP/TLS选择{deff}的比例为{float(deff_tcp['observed_selection_probability'])*100:.2f}%，95%区间为{int(deff_tcp['bootstrap_interval_95'][0])}~{int(deff_tcp['bootstrap_interval_95'][1])}。")
    paragraph(doc, f"QUIC选择{deff}的比例为{float(deff_quic['observed_selection_probability'])*100:.2f}%，95%区间为{int(deff_quic['bootstrap_interval_95'][0])}~{int(deff_quic['bootstrap_interval_95'][1])}。模型取共享观测值4，敏感性分析覆盖其不确定区间。代表运行保存数据包捕获（Packet Capture，PCAP），QUIC另保存qlog。")
    crossref_paragraph(doc, "密码校准结果见表", "tab_calibration", "和图")
    p = doc.paragraphs[-1]
    FIELDS.ref_field(p, "fig_calibration")
    p.add_run("。系数包含逐片密钥设置和Base64序列化，适用对象为本机参考实现。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_calibration", "逐片SM4适配器校准系数")
    cal_rows = []
    for mode, row in CALIBRATION["crypto_profiles"].items():
        cal_rows.append([mode, f"{row['encryption_cost_per_MB']:.4f}", f"{row['decryption_cost_per_MB']:.4f}", f"{row['startup_cost_per_fragment_seconds']*1000:.4f}", f"{row['encryption_r_squared']:.3f}", f"{row['decryption_r_squared']:.3f}"])
    data_table(doc, ["构造", "加密/(s/MiB)", "解密认证/(s/MiB)", "启动/(ms/片)", "R²enc", "R²dec"], cal_rows, widths=[1700, 1600, 1800, 1500, 1200, 1200])
    switch_columns(doc, 2)
    add_figure(doc, figures["calibration"], "fig_calibration", "应用层SM4适配器与TLS解析配置的实测单位成本", width=5.8)
    add_figure(doc, figures["deff"], "fig_deff", "TCP/TLS与QUIC协议轨迹的有效流水线深度标定", width=5.8)

    heading(doc, "4.2 模型配置与实验场景", 2)
    paragraph(doc, f"默认解析场景设S=100 MiB、B=10 MiB/s、R=50 ms、p=2%和AEAD需求。协议轨迹给出deff={deff}，对应α=1/deff={1/deff:.2f}；恢复成本采用多规模回归的β0、βS与μ。默认文件类型为synthetic_binary，4个压缩等级的实测ρ依次为{default_ratios}。其他7类文件单独运行同一搜索。")
    paragraph(doc, "实现中的历史字段名bandwidth_MBps与cost_per_MB均以2^20 B为单位；正文统一写作MiB和MiB/s。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_config", "ACFE主要配置与证据属性")
    data_table(doc, ["参数", "取值", "证据属性", "备注"], [
        ["S/B/R/p", "100 MiB/10 MiB·s⁻¹/50 ms/2%", "实验设定", "应用层ARQ解析场景"],
        ["deff", str(deff), "协议轨迹阈值选择", f"自助法区间：TCP/TLS {int(deff_tcp['bootstrap_interval_95'][0])}~{int(deff_tcp['bootstrap_interval_95'][1])}；QUIC {int(deff_quic['bootstrap_interval_95'][0])}~{int(deff_quic['bootstrap_interval_95'][1])}"],
        ["β0/βS/μ", f"{recovery_intercept_ms:.4f} ms/{recovery_beta_ns:.4f} ns·B⁻¹/{mu_us:.4f} μs·片⁻¹", "本机多规模实测", f"μ的95%自助法区间{mu_ci_us[0]:.4f}~{mu_ci_us[1]:.4f}"],
        ["ρ0~ρ3", default_ratios, "8类语料实测", "本行列synthetic_binary；其余类型见内容扫参"],
        ["M", "1400 B", "模型配置", "网络包有效载荷"],
        ["重试", "每片最多30次；Psucc≥0.99", "模型约束", "仅用于应用层整片ARQ解析后端"],
    ], widths=[900, 2600, 1600, 3900])
    switch_columns(doc, 2)

    heading(doc, "4.3 公平基线、消融和指标", 2)
    paragraph(doc, "解析模型对比共享压缩、分片、密码和重传参数。FCST采用c=1、f=64 KiB、SM4-GCM。训练集静态方案按文件类型在3个独立训练场景上拟合；默认synthetic_binary得到c=2、f=16 KiB、CBC-HMAC。顺序C→F→E执行一轮坐标选择，ACFE枚举完整候选空间。")
    paragraph(doc, f"真实协议基线采用Python ssl实现TCP/TLS 1.3，采用aioquic 1.3.0实现QUIC v1/TLS 1.3。两种协议均验证证书，应用片固定为64 KiB，窗口取实测deff={deff}。文件规模组在2%丢包下测试1、5、10 MiB；丢包组固定1 MiB并测试0%、2%、5%、10%、20%。每点运行10次，单次上限180 s，共160次。tc-netem为两种协议提供相同链路条件，协议栈分别完成TCP和QUIC丢失恢复。")
    paragraph(doc, "全链路策略实验选取1 MiB合成二进制文件和约1 MiB Office文档，覆盖0%、2%和10%丢包。两类文件均实际执行zlib压缩、应用层分片、逐片SM4保护、TCP/TLS或QUIC可靠流传输、逐片验证解密和解压恢复。4种策略在每个重复轮次内随机交错，同一轮使用相同netem种子；每条件预热1次、正式运行10次，共48次预热和480次正式传输。策略计算时间计入端到端时延。")
    paragraph(doc, "解析实验报告端到端时延、有效吞吐率和重传时间；7组消融为Only-C、Only-F、Only-E、C+F、F+E、C+E和ACFE。裸协议基线报告完成率、成功轮次中位数和限制平均完成时间。全链路实验报告实际压缩率、各处理阶段时延、含决策开销的总时延及同轮配对差异。所有结果保留候选轨迹或逐轮记录。")

    heading(doc, "5 结果与分析")
    heading(doc, "5.1 公平基线与网络变化", 2)
    crossref_paragraph(doc, "默认结果已列于表", "tab_intro", "，柱状比较见图")
    p = doc.paragraphs[-1]
    FIELDS.ref_field(p, "fig_baseline")
    p.add_run(f"。ACFE相对预设固定方案降低{default_gain:.2f}%，相对训练集静态方案{held_time:.2f} s降低{held_gain:.2f}%。ACFE与顺序C→F→E均为{acfe_time:.2f} s，并共同选择c=2、f=64 KiB、CBC-HMAC。默认点上，全枚举相对顺序法的实证增益为0。")
    add_figure(doc, figures["baseline"], "fig_baseline", "默认场景同模型基线比较")
    crossref_paragraph(doc, "解析模型丢包扫参见图", "fig_loss", f"。ACFE在p=0、1%、2%、5%和≥10%时分别选择4 MiB、64 KiB、64 KiB、16 KiB和4 KiB分片。p=20%时ACFE为{high_acfe:.2f} s，Psucc={high_acfe_success:.6f}；训练集静态方案为{high_held:.2f} s，Psucc={high_held_success:.3g}，未达到0.99门槛。顺序法选择4 KiB并与ACFE持平。")
    add_figure(doc, figures["loss"], "fig_loss", "丢包率扫参结果（空缺点未达0.99交付概率门槛）")
    crossref_paragraph(doc, "文件大小扫参见图", "fig_size", "。0.1 MiB时ACFE、顺序法和训练集静态方案均选择16 KiB分片；1~500 MiB时ACFE与顺序法选择64 KiB，训练集静态方案保持16 KiB。三者均选择c=2和CBC-HMAC。本机参考密码成本在这组配置中占主导。")
    add_figure(doc, figures["size"], "fig_size", "文件大小扫参结果")

    heading(doc, "5.2 文件类型与实测压缩配置", 2)
    paragraph(doc, f"压缩校准覆盖text、source、synthetic_binary、office、pdf、image、trace和tabular 8类文件，每类4个等级、每案例30次，共{len(COMPRESSION_SUMMARY) * 30}条记录。各文件类型使用自身的实测压缩率和单位成本重新执行120组合搜索。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_content_profiles", "不同文件类型的解析最优策略")
    content_rows = []
    content_mode_labels = {"SM4-GCM": "GCM", "SM4-CBC-HMAC-SM3": "CBC-HMAC", "SM4-CBC": "CBC", "SM4-CTR": "CTR"}
    for row in CONTENT_PROFILES:
        content_rows.append([
            "synthetic" if row["file_type"] == "synthetic_binary" else row["file_type"],
            row["compression_level"],
            f"{float(row['compression_ratio']):.4f}",
            int(row["fragment_size_bytes"]) // 1024,
            content_mode_labels.get(row["encryption_mode"], row["encryption_mode"]),
            f"{float(row['total_time_seconds']):.2f}",
            f"{float(row['reduction_vs_fixed_percent']):.2f}",
            f"{float(row['gain_vs_sequential_percent']):.3f}",
        ])
    data_table(doc, ["文件类型", "c*", "ρc*", "f*/KiB", "m*", "时延/s", "较固定/%", "较顺序/%"], content_rows, widths=[1200, 600, 1000, 900, 1500, 1100, 1300, 1700])
    switch_columns(doc, 2)
    crossref_paragraph(doc, "表", "tab_content_profiles", "显示：office、pdf和image选择c=1，synthetic_binary选择c=2，其余类型选择c=3。8类文件中ACFE与单轮顺序法均持平；内容实测改变了压缩决策，未形成全枚举相对顺序法的额外增益。")

    heading(doc, "5.3 真实TTT与QST裸协议基线", 2)
    paragraph(doc, "本节基线发送未压缩、未执行应用层SM4的数据，应用片固定为64 KiB。该实验测量可靠TCP/QUIC流的包级恢复和长尾，为全链路策略实验提供协议背景；ACFE的真实端到端效果在§5.4检验。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_protocol", "1 MiB文件在不同丢包率下的真实协议结果")
    protocol_rows = []
    for loss in (0, 2, 5, 10, 20):
        tls = pooled_protocol_row("tcp_tls13", file_size=1024 * 1024, loss=loss)
        quic = pooled_protocol_row("quic_v1_tls13", file_size=1024 * 1024, loss=loss)
        protocol_rows.append([
            f"{loss}%",
            f"{float(tls['completion_rate']):.2f}",
            f"{float(tls['successful_median_seconds']):.2f}",
            f"{float(tls['km_rmst_seconds']):.2f}",
            f"{float(quic['completion_rate']):.2f}",
            f"{float(quic['successful_median_seconds']):.2f}",
            f"{float(quic['km_rmst_seconds']):.2f}",
        ])
    data_table(doc, ["包丢失率", "TTT完成率", "TTT成功中位/s", "TTT限制平均/s", "QST完成率", "QST成功中位/s", "QST限制平均/s"], protocol_rows, widths=[900, 1200, 1400, 1100, 1000, 1400, 1000])
    switch_columns(doc, 2)
    paragraph(doc, "名义条件相同的1 MiB、2%丢失点来自文件规模组和丢包组，表中合并为每协议20次；其余点各10次。实验使用本机aioquic Reno、Python异步实现、64 KiB应用片和固定链路。")
    paragraph(doc, f"20%丢失时TCP/TLS完成率为{float(tls_20_pooled['completion_rate']):.2f}，180 s限制平均完成时间为{float(tls_20_pooled['km_rmst_seconds']):.2f} s；QUIC完成率为{float(quic_20_pooled['completion_rate']):.2f}，限制平均为{float(quic_20_pooled['km_rmst_seconds']):.2f} s。限制平均由Kaplan-Meier曲线积分至180 s，超时轮次保留为删失观测。")

    heading(doc, "5.4 全链路策略验证", 2)
    paragraph(doc, "本节报告§4.3所述480次全链路正式传输。端到端指标包含策略计算、zlib压缩、逐片SM4保护、可靠流传输、逐片验证解密和解压恢复。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_fullstack", "2%丢失率下的全链路策略结果")
    method_labels = {"FixedProfile": "FCST", "HeldOutBestStatic": "训练集静态", "Sequential-CFE": "顺序CFE", "ACFE": "ACFE"}
    protocol_labels = {"tcp_tls13": "TCP/TLS", "quic_v1_tls13": "QUIC"}
    mode_labels = {"SM4-GCM": "GCM", "SM4-CBC-HMAC-SM3": "CBC-HMAC", "SM4-CBC": "CBC", "SM4-CTR": "CTR"}
    fullstack_rows = []
    for input_name in fullstack_inputs:
        input_label = "二进制" if input_name.endswith(".bin") else "Office"
        for protocol in ("tcp_tls13", "quic_v1_tls13"):
            for method in ("FixedProfile", "HeldOutBestStatic", "Sequential-CFE", "ACFE"):
                row = fullstack_row(input_name, protocol, 2.0, method)
                fullstack_rows.append([
                    input_label,
                    "TLS" if protocol == "tcp_tls13" else "QUIC",
                    {"FCST": "FCST", "训练集静态": "训练静态", "顺序CFE": "顺序CFE", "ACFE": "ACFE"}[method_labels[method]],
                    row["configured_compression_level"],
                    f"{int(float(row['configured_fragment_size_bytes'])) // 1024}",
                    mode_labels.get(row["configured_encryption_mode"], row["configured_encryption_mode"]),
                    f"{float(row['decision_inclusive_total_seconds_median']):.2f} [{float(row['decision_inclusive_total_seconds_q1']):.2f}, {float(row['decision_inclusive_total_seconds_q3']):.2f}]",
                ])
    data_table(doc, ["输入", "协议", "策略", "c*", "f*/KiB", "m*", "中位[Q1,Q3]/s"], fullstack_rows,
               widths=[1100, 900, 1200, 600, 900, 1700, 2960])
    switch_columns(doc, 2)
    fixed_range = paired_ranges["FixedProfile"]
    held_range = paired_ranges["HeldOutBestStatic"]
    seq_range = paired_ranges["Sequential-CFE"]
    binary_input = next(name for name in fullstack_inputs if name.endswith(".bin"))
    office_input = next(name for name in fullstack_inputs if not name.endswith(".bin"))
    paragraph(doc, f"480次正式传输完成{fullstack_successes}次。合成二进制输入的实际压缩率范围为{fullstack_ratio_ranges[binary_input][0]:.3f}~{fullstack_ratio_ranges[binary_input][1]:.3f}，Office文档为{fullstack_ratio_ranges[office_input][0]:.3f}~{fullstack_ratio_ranges[office_input][1]:.3f}。ACFE决策开销中位数为{statistics.median(acfe_decisions)*1000:.3f} ms，最大值为{max(acfe_decisions)*1000:.3f} ms；顺序CFE决策开销中位数为{statistics.median(sequential_decisions)*1000:.3f} ms。")
    paragraph(doc, f"12个输入—协议—丢失率条件中，ACFE相对FCST的同轮配对中位降幅范围为{fixed_range[0]:.2f}%~{fixed_range[1]:.2f}%，相对训练集静态为{held_range[0]:.2f}%~{held_range[1]:.2f}%，相对顺序CFE为{seq_range[0]:.2f}%~{seq_range[1]:.2f}%。负值表示ACFE较慢。")
    add_figure(doc, figures["fullstack"], "fig_fullstack", "两类输入在TCP/TLS与QUIC下的全链路时延（误差线为中位数95%自助法区间）")
    paragraph(doc, f"ACFE与顺序CFE在{same_config_count}/12个条件中选择同一配置；同配置条件下的实测差异来自轮次波动。训练集静态方案在{training_static_faster_count}/12个条件中取得更低中位时延。解析后端按应用层整片ARQ计入分片恢复，TCP与QUIC在协议栈内执行包级恢复；该语义差异限制了解析排序向可靠流的直接外推。候选空间内的解析最优仅适用于第2章模型。")

    heading(doc, "5.5 多维安全需求", 2)
    paragraph(doc, "四种需求分别为：仅机密性CONF、认证加密AEAD、带前向安全的AEAD_FS，以及禁止压缩的AEAD_NO_COMP。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_security_results", "不同安全需求下的最优策略与剪枝结果")
    sec_rows = []
    security_mode_labels = {"SM4-GCM": "GCM", "SM4-CBC-HMAC-SM3": "CBC-HMAC", "SM4-CBC": "CBC", "SM4-CTR": "CTR", "TLS13-SM4-GCM-SM3": "TLS13-GCM"}
    for row in SECURITY:
        sec_rows.append([row["security_requirement"], f"{float(row['total_time_seconds']):.1f}", row["compression_level"], int(row["fragment_size_bytes"]) // 1024, security_mode_labels.get(row["encryption_mode"], row["encryption_mode"]), row["evaluated_count"], row["operational_feasible_count"], row["pruned_count"]])
    data_table(doc, ["需求", "时延/s", "c*", "f*/KiB", "m*", "成本评估", "交付可行", "安全剪枝"], sec_rows, widths=[1700, 1200, 500, 800, 1500, 1000, 1100, 1200])
    switch_columns(doc, 2)
    fs_row = next(row for row in SECURITY if row["security_requirement"] == "AEAD_FS")
    crossref_paragraph(doc, "表", "tab_security_results", f"显示：AEAD、AEAD_FS和AEAD_NO_COMP分别提前剪枝48、96和102个组合；成本评估后再按交付概率门槛判定操作可行性。AEAD_FS时延为{float(fs_row['total_time_seconds']):.2f} s，包含TLS13-GCM解析成本和1 RTT握手抽象。禁止压缩时最优c=0，压缩许可由安全能力向量直接约束。")
    add_figure(doc, figures["security"], "fig_security", "不同安全需求下的模型时延")

    heading(doc, "5.6 七组消融", 2)
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_ablation", "默认场景七组消融结果")
    ablation_mode_labels = {"SM4-GCM": "GCM", "SM4-CBC-HMAC-SM3": "CBC-HMAC", "SM4-CBC": "CBC", "SM4-CTR": "CTR"}
    abl_rows = [[r["ablation"], f"{float(r['total_time_seconds']):.2f}", f"{float(r['throughput_mbps']):.3f}", f"{float(r['retransmission_seconds']):.2f}", r["compression_level"], int(r["fragment_size_bytes"]) // 1024, ablation_mode_labels.get(r["encryption_mode"], r["encryption_mode"])] for r in ABLATION]
    data_table(doc, ["组别", "时延/s", "吞吐/(Mbit/s)", "重传/s", "c*", "f*/KiB", "m*"], abl_rows, widths=[1000, 1100, 1300, 1100, 650, 900, 2800])
    switch_columns(doc, 2)
    crossref_paragraph(doc, "表", "tab_ablation", "和图")
    p = doc.paragraphs[-1]
    FIELDS.ref_field(p, "fig_ablation")
    p.add_run(f"表明：最佳单模块{single_best_name}为{single_best:.2f} s，最佳两两协同{pair_best_name}为{pair_best:.2f} s，降低{reduction(single_best, pair_best):.2f}%；ACFE为{acfe_time:.2f} s，与{pair_best_name}持平。默认点的三模块增益为0。全枚举给出第2章模型与当前候选空间内的最小时延，并在网络状态触发策略切换时更新三个决策。")
    add_figure(doc, figures["ablation"], "fig_ablation", "默认场景七组消融")

    heading(doc, "5.7 参数敏感性", 2)
    paragraph(doc, "局部网格取deff∈{1,2,3,4,6,8,12,20,40}，μ取实测值的0~8倍，共81组；压力网格保持相同deff，并将μ扩展至0~5000 μs/片，再运行81组。每组均重新执行120组合搜索，并保存(c*,f*,m*)。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_sensitivity", "两套81组敏感性实验摘要")
    data_table(doc, ["网格", "组数", "ACFE时延范围/s", "相对固定降幅/%", "策略变化"], [
        ["局部", "81", f"{local_min:.2f}~{local_max:.2f}", "见原始CSV", local_strategies],
        ["压力", "81", f"{stress_min:.2f}~{stress_max:.2f}", "见原始CSV", stress_strategies],
    ], widths=[1000, 800, 1800, 1600, 3800])
    switch_columns(doc, 2)
    crossref_paragraph(doc, "图", "fig_sensitivity", f"给出两个网格。局部网格中{local_strategies}；压力网格中{stress_strategies}。实测deff=4位于网格内部，浅流水线区域出现策略切换。压力网格用于检查模型边界。")
    add_figure(doc, figures["sensitivity"], "fig_sensitivity", "有效流水线深度与恢复成本敏感性（每图81次重跑）")

    heading(doc, "5.8 结果讨论", 2)
    paragraph(doc, "安全能力向量在成本计算前移除不满足机密性、认证、前向安全、标签位数或压缩许可的组合。安全需求由各项能力直接表达，剪枝数量随需求增加。")
    paragraph(doc, "协议窗口轨迹给出deff=4，多文件规模回归给出恢复成本μ。两项实测参数共同改变RTT窗口与逐片恢复开销，进而影响最优片大小。")
    paragraph(doc, "默认点上，全枚举、顺序法和C+E两模块方案取得相同时延。丢包率从2%升至5%时分片由64 KiB切换为16 KiB，升至10%后切换为4 KiB。该变化维持整文件交付概率门槛，并控制整片重试开销。")
    paragraph(doc, f"全链路配对结果中，ACFE相对固定方案的中位降幅范围为{fixed_range[0]:.2f}%~{fixed_range[1]:.2f}%；相对训练集静态方案的范围为{held_range[0]:.2f}%~{held_range[1]:.2f}%。文件类型、协议和丢失率改变了真实排序。应用层整片ARQ模型给出候选集内的解析选择，可靠流实验界定该选择的协议外推范围。")

    heading(doc, "6 局限性与未来工作")
    paragraph(doc, "（1）协议与链路范围。测试床覆盖Linux tc-netem中的TCP/TLS和QUIC，链路采用固定RTT、固定带宽和独立随机丢失。突发丢失、乱序、无线调度、跨公网路径和多种拥塞算法留待扩展。后续实验将加入Gilbert-Elliott模型、真实移动网络轨迹、CUBIC/BBR与多种QUIC实现。")
    paragraph(doc, "（2）校准外推。密码微基准覆盖1~16 KiB消息，后端为纯Python gmssl参考实现。100 MiB场景使用线性外推，结果包含该实现的成本特征。更大消息、硬件SM4、OpenSSL兼容国密实现及ARM/x86平台仍需独立校准。")
    paragraph(doc, "（3）压缩语料。当前校准覆盖8类文件，每类使用1个代表样本和zlib的4个等级。结果支持本文的内容类型比较，尚不能刻画同一类型内部的压缩率分布。后续实验将扩大每类样本数，并加入zstd、LZ4等算法。")
    paragraph(doc, "（4）安全协议边界。解析模型以1 RTT和2500 B描述TLS13-SM4-GCM-SM3握手。真实基线使用运行环境支持的TLS 1.3套件：TCP/TLS协商TLS_AES_256_GCM_SHA384，QUIC固定TLS_AES_128_GCM_SHA256，两者均执行证书验证。该基线测量传输协议栈。后续将在支持RFC 8998的生产TLS栈中测量SM4套件与SM2身份认证。")
    paragraph(doc, "（5）样本与删失。裸协议基线每个独立种子块运行10次，名义相同的1 MiB、2%丢失点合并为20次。TCP/TLS在20%丢失下有2次达到180 s上限；结果报告完成率、成功轮次中位数和180 s限制平均完成时间。全链路实验每条件运行10次。现有样本支持中位数与四分位区间比较，生产服务级指标和长尾分位数评估需要更多重复。")

    heading(doc, "7 结论")
    paragraph(doc, f"本文建立了弱网压缩—分片—加密协同优化模型。逐片SM4构造通过RFC 8998向量与篡改测试，安全能力向量在成本评估前完成合规剪枝。112次协议轨迹按预设规则得到deff={deff}；自助法区间显示该点估计仍有不确定性。540条多规模恢复记录得到μ={mu_us:.4f} μs/片。")
    paragraph(doc, f"默认100 MiB解析场景中，ACFE时延为{acfe_time:.2f} s，相对预设固定方案降低{default_gain:.2f}%，与顺序法及最佳两两协同持平。全枚举给出第2章模型、约束与120个候选配置内的最小解析时延。160次裸协议尝试包含158次成功和2次超时；480次全链路正式传输完成{fullstack_successes}次。训练集静态方案在{training_static_faster_count}/12个全链路条件中取得更低中位时延，解析排序向可靠流的外推受协议恢复语义限制。")

    heading(doc, "参考文献")
    references = [
        "[1] KYRATZIS A I, COTTIS P G. QUIC vs TCP: A performance evaluation over LTE with NS-3[J]. Communications and Network, 2022, 14(1): 12-22. DOI:10.4236/cn.2022.141002.",
        "[2] AMET M, THOMAS L, SONG Y Q. A performance evaluation of QUIC in real-time networks[C]//Proceedings of the 32nd International Conference on Real-Time Networks and Systems. Porto, Portugal, 2024-11-06—2024-11-08: 255-265. DOI:10.1145/3696355.3699698.",
        "[3] 李学兵, 陈阳, 周孟莹, 等. 互联网数据传输协议QUIC研究综述[J]. 计算机研究与发展, 2020, 57(9): 1864-1876.",
        "[4] IYENGAR J, THOMSON M. QUIC: A UDP-based multiplexed and secure transport[S]. RFC 9000, 2021.",
        "[5] THOMSON M, TURNER S. Using TLS to secure QUIC[S]. RFC 9001, 2021.",
        "[6] IYENGAR J, SWETT I. QUIC loss detection and congestion control[S]. RFC 9002, 2021.",
        "[7] 张麟康, 程逸飞, 朱宇佳, 等. QUIC安全研究综述:协议、实现和生态[J]. 通信学报, 2025, 46(11): 270-290.",
        "[8] PERNA G, TREVISAN M, GIORDANO D, et al. A first look at HTTP/3 adoption and performance[J]. Computer Communications, 2022, 187: 115-124. DOI:10.1016/j.comcom.2022.02.005.",
        "[9] ABDO A, KARAMANY T S, YAKOUB A. A hybrid approach to secure and compress data streams in cloud computing environment[J]. Journal of King Saud University—Computer and Information Sciences, 2024, 36(3): 101999. DOI:10.1016/j.jksuci.2024.101999.",
        "[10] 朱龙薇, 蒋胜, 饶明佺, 等. 端网协同的传输层自适应创新框架设计[J]. 电信科学, 2025, 41(12): 89-99. DOI:10.11959/j.issn.1000-0801.2025218.",
        "[11] HAN F, LI Q, ZHOU J, et al. APS: Adaptive packet sizing for efficient end-to-end network transmission[C]//2022 IEEE/ACM 30th International Symposium on Quality of Service. Oslo, Norway, 2022-06-10—2022-06-12. DOI:10.1109/IWQoS54832.2022.9812871.",
        "[12] SONG C X, HAN B, SU J S. 4D-MAP: Multipath adaptive packet scheduling for live streaming over QUIC[J]. Journal of Computer Science and Technology, 2024, 39(1): 159-176. DOI:10.1007/s11390-023-3204-z.",
        "[13] LENDERS M S, SCHMIDT T C, WÄHLISCH M. A lesson in scaling 6LoWPAN—minimal fragment forwarding in lossy networks[C]//2019 IEEE 44th Conference on Local Computer Networks. Osnabrück, Germany, 2019-10-14—2019-10-17: 438-446. DOI:10.1109/LCN44214.2019.8990812.",
        "[14] KWON H, KIM H, EUM S, et al. Optimized implementation of SM4 on AVR microcontrollers, RISC-V processors, and ARM processors[J]. IEEE Access, 2022, 10: 80225-80233. DOI:10.1109/ACCESS.2022.3195217.",
        "[15] XU R, XU Z, LI D, et al. High-throughput block cipher implementations with SIMD[J]. Journal of Information Security and Applications, 2022, 70: 103333. DOI:10.1016/j.jisa.2022.103333.",
        "[16] 郝泽钰, 代天傲, 黄亦成, 等. 国密SM4算法CBC模式的高效设计与实现[J]. 计算机研究与发展, 2024, 61(6): 1450-1457.",
        "[17] 陈晨, 郭华, 刘源灏, 等. 基于寄存器的SM4软件优化实现方法[J]. 密码学报, 2024, 11(2): 427-440.",
        "[18] 陈晨, 郭华, 王闯, 等. 一种基于复合域的国密SM4算法快速软件实现方法[J]. 密码学报, 2023, 10(2): 289-305.",
        "[19] 李晓东, 胡一鸣, 池亚平, 等. 基于通用计算平台SM4-CTR算法并行实现与优化[J]. 密码学报, 2022, 9(4): 663-676.",
        "[20] YANG P. ShangMi (SM) cipher suites for TLS 1.3[S]. RFC 8998, 2021. DOI:10.17487/RFC8998.",
        "[21] 孙超远, 张惟皎, 王辉, 等. 基于国密算法的动车组车载数据安全传输方案研究[J]. 铁路计算机应用, 2024, 33(9): 6-11.",
        "[22] 徐金晶. 基于国密算法的铁路综合视频监控系统网络安全方案研究[J]. 铁路计算机应用, 2024, 33(10): 52-55.",
        "[23] 张宏科, 袁浩楠, 丁文秀, 等. 基于FPGA的SM4算法高效实现方案[J]. 通信学报, 2024, 45(5): 140-150.",
        "[24] 吴江雨, 何鹏. 基于CUDA和比特切片的SM4算法软件优化和实现[J]. 计算机应用研究, 2025, 42(9): 2825-2833.",
        "[25] 李建立, 莫燕南, 粟涛, 等. 基于国密算法SM2、SM3、SM4的高速混合加密系统硬件设计[J]. 计算机应用研究, 2022, 39(9): 2818-2825+2831.",
        "[26] 王金全, 邓健, 和红杰. 基于混合国密算法的车载数据安全传输方案[J]. 控制与信息技术, 2023(4): 73-78.",
        "[27] DWORKIN M. Recommendation for block cipher modes of operation: methods and techniques[S]. NIST SP 800-38A, 2001.",
        "[28] DWORKIN M. Recommendation for block cipher modes of operation: GCM and GMAC[S]. NIST SP 800-38D, 2007.",
        "[29] SHEFFER Y, SAINT-ANDRE P, FOSSATI T. Recommendations for secure use of TLS and DTLS[S]. RFC 9325, 2022.",
    ]
    for ref in references:
        paragraph(doc, ref.split("] ", 1)[1], "参考文献内容样式")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(MANUSCRIPT)


def build_response_letter() -> None:
    model = {row["method"]: row for row in BASELINE}
    fixed_time = float(model["FixedProfile"]["total_time_seconds"])
    held_time = float(model["HeldOutBestStatic"]["total_time_seconds"])
    sequential_time = float(model["Sequential-CFE"]["total_time_seconds"])
    acfe_time = float(model["ACFE"]["total_time_seconds"])
    deff = int(DEFF_SELECTED["tcp_tls13"])
    mu_us = float(MU_FIT["mu_ns_per_fragment"]) / 1000.0
    fullstack_successes = sum(row["status"] == "ok" for row in FULLSTACK_ATTEMPTS)
    response_inputs = list(dict.fromkeys(row["input_name"] for row in FULLSTACK_SUMMARY))
    training_static_faster_count = sum(
        float(fullstack_row(input_name, protocol, loss, "HeldOutBestStatic")["decision_inclusive_total_seconds_median"])
        < float(fullstack_row(input_name, protocol, loss, "ACFE")["decision_inclusive_total_seconds_median"])
        for input_name in response_inputs
        for protocol in ("tcp_tls13", "quic_v1_tls13")
        for loss in (0.0, 2.0, 10.0)
    )
    doc = Document(TEMPLATE)
    clear_document(doc)
    set_columns(doc.sections[0], 1)
    set_update_fields(doc)
    doc.core_properties.title = "《弱网环境下的压缩-分片-加密协同优化方法》修改说明"
    doc.core_properties.author = "许盛伟；窦天佑；吴仪滟"
    doc.core_properties.comments = ""
    title = paragraph(doc, "审稿意见逐条修改说明", "（中）标题样式")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph(doc, "稿件题目：弱网环境下的压缩-分片-加密协同优化方法", "正文样式")
    paragraph(doc, "说明：修回稿的定量结果来自压缩与密码校准CSV、协议轨迹、PCAP/qlog、逐轮JSON、优化器逐组结果和SHA-256清单。解析模型与真实可靠流实验分别报告。", "正文样式")
    rows = [
        ["1", "创新论述与定量对比不足", "重写引言贡献；FCST进入同模型与全链路对比，TTT和QST分别由真实TCP/TLS与QUIC运行给出。裸协议160次尝试保留2次高丢包TCP/TLS超时，并用完成率和180 s限制平均完成时间处理删失。", "表1、表6~表7、§5.3~§5.4；baseline_pooled_failure_aware.csv"],
        ["2", "α、μ依据不足和缺少敏感性", f"112次真实协议窗口轨迹按预设规则选择deff={deff}，并以10000次聚类自助抽样报告选择不确定性；4种文件规模、18个有效规模/分片组合×30次形成540条恢复记录，双变量回归得μ={mu_us:.4f} μs/片；两套9×9网格均逐组重跑。", "§2.5、§4.1、§5.7；deff_bootstrap.json、mu_multiscale_raw.csv"],
        ["3", "消融缺少两两协同", "实际运行Only-C、Only-F、Only-E、C+F、F+E、C+E、ACFE七组。更新实测参数后，最佳两两协同C+E与ACFE持平，正文报告默认点的三模块增益为0。", "§5.6；ablation_7.csv及候选轨迹"],
        ["4", "安全约束维度单一", "以CONF/AEAD/AEAD_FS/AEAD_NO_COMP能力向量替代线性等级；区分数据认证与对端认证；加入标签位数、压缩许可、前向安全和交付概率门槛；SM4-CBC明确为仅机密性。", "表2、表8、§2.3、§5.5"],
        ["5", "缩写、公式和交叉引用不规范", "RTT、AEAD、TCP/TLS、QUIC等首次出现给出全称；全部14个公式重建为可编辑OMML；图表公式使用SEQ编号和REF交叉引用域，并设置打开时更新。", "全文；文档XML检查报告"],
        ["6", "局限性缺少改进方向", "限定独立随机丢失、单一拥塞算法、参考密码实现、每类单一压缩样本和小样本长尾估计；正文给出突发丢失、多实现、RFC 8998生产栈、扩展语料和生产服务级指标评估方向。", "§6"],
        ["附加", "实验真实性与一致性", f"保存960条压缩记录、900条密码记录、540条恢复记录、112条deff运行、160条裸协议基线、480条全链路记录、候选轨迹和两套81组敏感性。全链路完成{fullstack_successes}/480次；配置、版本、种子、日志、PCAP/qlog和哈希清单同步归档。", "复现实验包_完全落实；completion.json；manifest.json"],
    ]
    data_table(doc, ["序号", "审稿意见", "修改内容", "位置与证据"], rows)
    heading(doc, "关键结果更正说明")
    paragraph(doc, f"原稿中的6.37 s、9.15 s和12.6 s已由可复现实验结果替换。采用实测deff与μ后，默认AEAD解析模型统一为：预设固定{fixed_time:.2f} s，训练集静态{held_time:.2f} s，顺序CFE {sequential_time:.2f} s，ACFE {acfe_time:.2f} s。真实协议时延单独列示。")
    paragraph(doc, "安全结构按密码语义统一为CBC-HMAC、GCM和TLS13-GCM三个明确构造。SM4-CBC仅提供机密性；数据认证、对端认证和前向安全分别由对应构造或TLS握手提供，并通过能力向量逐项约束。")
    paragraph(doc, f"原建议中的81组α/μ网格保留“逐组重跑”的核心要求；deff轴扩展至1~40并包含实测值{deff}，μ轴使用多规模回归值及压力值。两套结果均提供原始CSV和最优策略。")
    paragraph(doc, f"全链路实验把策略计算时间计入端到端时延，并采用同轮配对、随机交错顺序和相同netem种子。训练集静态方案在{training_static_faster_count}/12个可靠流条件中取得更低中位时延；正文保留这些结果，并将解析最优限定在第2章模型与候选空间内。")
    paragraph(doc, "作者感谢审稿意见。修回稿按原始记录报告实验结果，并将结论限定在证据覆盖的场景和实现范围内。")
    doc.save(RESPONSE)


def build_bundle() -> None:
    if BUNDLE.exists():
        resolved_bundle = BUNDLE.resolve()
        if not resolved_bundle.is_relative_to(ROOT.resolve()) or resolved_bundle.name != "复现实验包_完全落实":
            raise RuntimeError(f"Refusing to replace unsafe bundle path: {resolved_bundle}")
        shutil.rmtree(BUNDLE)
    (BUNDLE / "calibration").mkdir(parents=True)
    (BUNDLE / "experiments").mkdir(parents=True)
    (BUNDLE / "compression").mkdir(parents=True)
    (BUNDLE / "figures").mkdir(parents=True)
    (BUNDLE / "real_protocol").mkdir(parents=True)
    (BUNDLE / "code" / "src").mkdir(parents=True)
    (BUNDLE / "code" / "experiments").mkdir(parents=True)
    (BUNDLE / "code" / "real_network_test").mkdir(parents=True)
    (BUNDLE / "code" / "tests").mkdir(parents=True)
    for path in CAL_DIR.iterdir():
        if path.is_file():
            shutil.copy2(path, BUNDLE / "calibration" / path.name)
    for path in EXP_DIR.rglob("*"):
        if path.is_file():
            target = BUNDLE / "experiments" / path.relative_to(EXP_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for path in COMP_DIR.rglob("*"):
        if path.is_file():
            target = BUNDLE / "compression" / path.relative_to(COMP_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for path in FIG_WORK.glob("*"):
        if path.is_file() and path.suffix.lower() in {".png", ".svg"}:
            shutil.copy2(path, BUNDLE / "figures" / path.name)
    for path in NETWORK_DIR.rglob("*"):
        if path.is_file():
            target = BUNDLE / "real_protocol" / "network" / path.relative_to(NETWORK_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for path in MU_DIR.rglob("*"):
        if path.is_file():
            target = BUNDLE / "real_protocol" / "mu" / path.relative_to(MU_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for path in FULLSTACK_DIR.rglob("*"):
        if path.is_file():
            target = BUNDLE / "real_protocol" / "full_stack" / path.relative_to(FULLSTACK_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    code_files = [
        ROOT / "src" / "compression.py", ROOT / "src" / "fragmentation.py",
        ROOT / "src" / "encryption.py", ROOT / "src" / "transmission.py",
        ROOT / "src" / "optimizer.py", ROOT / "src" / "route_b_baselines.py",
        ROOT / "experiments" / "run_route_b_calibration.py",
        ROOT / "experiments" / "run_route_b_experiments.py",
        ROOT / "experiments" / "prepare_protocol_calibration.py",
        ROOT / "experiments" / "run_multiscale_recovery_calibration.py",
        ROOT / "experiments" / "run_compression_corpus_calibration.py",
        ROOT / "experiments" / "analyze_protocol_statistics.py",
        ROOT / "experiments" / "plot_protocol_results.py",
        ROOT / "real_network_test" / "crypto_adapter.py",
        ROOT / "real_network_test" / "protocol.py",
        ROOT / "work" / "build_route_b_revision.py",
        ROOT / "work" / "make_journal_figures.py",
        ROOT / "work" / "export_complete_with_word.ps1",
        ROOT / "work" / "audit_complete_revision.py",
        ROOT / "work" / "audit_route_b_outputs.py",
        ROOT / "requirements.txt",
    ] + list((ROOT / "tests").glob("test_*.py"))
    code_files += list((ROOT / "experiments" / "real_protocol").glob("*.py"))
    code_files += list((ROOT / "experiments" / "real_protocol").glob("Dockerfile"))
    for src in code_files:
        if src.parent.name == "src":
            target = BUNDLE / "code" / "src" / src.name
        elif src.parent.name == "experiments":
            target = BUNDLE / "code" / "experiments" / src.name
        elif src.parent.name == "real_network_test":
            target = BUNDLE / "code" / "real_network_test" / src.name
        elif src.parent.name == "tests":
            target = BUNDLE / "code" / "tests" / src.name
        else:
            target = BUNDLE / "code" / src.name
        shutil.copy2(src, target)
    readme = """# 完全落实稿复现实验包

## 环境

Windows 11；Python 3.12；Docker Desktop Linux运行时。密码实验必须安装gmssl；真实协议镜像固定Python基础镜像摘要、aioquic 1.3.0和iproute2 6.15。

## 复现顺序

1. 在项目根目录创建环境并安装依赖。
2. 运行 `python experiments/run_compression_corpus_calibration.py`，生成8类文件的压缩配置。
3. 运行 `python experiments/run_multiscale_recovery_calibration.py --repetitions 30 --warmups 3 --seed 20260710`。
4. 构建 `experiments/real_protocol/Dockerfile`，以网络管理权限运行 `run_suite.py`；配置、种子、逐轮JSON、PCAP和qlog均在 `real_protocol/network`。
5. 运行 `python experiments/analyze_protocol_statistics.py --input-dir results/real_protocol/network`，生成deff bootstrap与删失感知汇总。
6. 运行 `python experiments/prepare_protocol_calibration.py`。
7. 运行 `python experiments/run_route_b_experiments.py --calibration results/route_b/calibration_protocol_final/calibration_profiles.json --output-dir results/route_b/experiments_protocol_final`。
8. 以相同Docker镜像运行 `run_acfe_strategy_suite.py`，生成两类文件、两种协议、三档丢包率和四种策略的480次全链路记录。
9. 运行 `python -m unittest discover -s tests`。

## 文件说明

- `calibration/crypto_calibration_raw.csv`：900条严格SM4逐次记录。
- `calibration/recovery_calibration_raw.csv`：540条多文件规模恢复逐次记录。
- `real_protocol/network/deff_runs_raw.csv`：112次窗口标定汇总；`traces/`为逐片轨迹。
- `real_protocol/network/baseline_runs_raw.csv`：160次真实TCP/TLS与QUIC尝试。
- `real_protocol/network/baseline_pooled_failure_aware.csv`：合并重复名义条件后的完成率与限制平均完成时间。
- `real_protocol/full_stack/attempts_raw.csv`：480次实际压缩、逐片SM4与可靠流传输记录。
- `real_protocol/network/pcap/`与`qlog/`：代表协议轨迹。
- `experiments/candidate_traces.csv`：全部实验候选轨迹（含提前剪枝记录）。
- `experiments/sensitivity_local_81.csv`、`sensitivity_stress_81.csv`：两套真实重跑网格。
- `experiments/run_config.json`：冻结配置与参数证据属性。
- `experiments/manifest.json`：实验制品和源代码SHA-256。

## 解释边界

压缩率和压缩成本来自8类代表文件的zlib实测，每类当前只有1个样本；gmssl为纯Python参考实现。解析整片重试结果与真实可靠流结果分开解释。裸协议基线只代表本机aioquic Reno、Python异步实现和独立随机丢失；TCP/TLS 20%丢失的2次超时保留为删失观测，并纳入180 s限制平均完成时间。
"""
    (BUNDLE / "README.md").write_text(readme, encoding="utf-8")
    files = sorted(path for path in BUNDLE.rglob("*") if path.is_file() and path.name != "bundle_manifest.json")
    manifest = {
        "schema_version": "route-b-submission-bundle-1.0",
        "files": {str(path.relative_to(BUNDLE)).replace("\\", "/"): {"sha256": sha256(path), "bytes": path.stat().st_size} for path in files},
    }
    (BUNDLE / "bundle_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    figures = make_doc_figures()
    if "--figures-only" in sys.argv:
        for path in figures.values():
            print(path)
        return
    build_manuscript(figures)
    build_response_letter()
    build_bundle()
    print(MANUSCRIPT)
    print(RESPONSE)
    print(BUNDLE)


if __name__ == "__main__":
    main()
