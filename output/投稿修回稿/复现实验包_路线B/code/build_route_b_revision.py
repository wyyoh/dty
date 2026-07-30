"""Build the Route-B manuscript, response letter, and reproducibility bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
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
CAL_DIR = ROOT / "results" / "route_b" / "calibration_final"
EXP_DIR = ROOT / "results" / "route_b" / "experiments"
OUTPUT_DIR = ROOT / "output" / "投稿修回稿"
MANUSCRIPT = OUTPUT_DIR / "弱网环境下的压缩-分片-加密协同优化方法_路线B可复核修回稿.docx"
RESPONSE = OUTPUT_DIR / "修改说明_路线B.docx"
BUNDLE = OUTPUT_DIR / "复现实验包_路线B"
FIG_WORK = ROOT / "work" / "route_b_doc_figures"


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
CALIBRATION = json.loads((CAL_DIR / "calibration_profiles.json").read_text(encoding="utf-8"))
CAL_STATS = json.loads((EXP_DIR / "calibration_statistics.json").read_text(encoding="utf-8"))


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


def equation(doc: Document, bookmark: str, linear_text: str):
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Inches(2.35)
    table.columns[1].width = Inches(0.65)
    add_no_borders(table)
    left, right = table.rows[0].cells
    for cell, width in ((left, 3384), (right, 936)):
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
    size.set(qn("w:val"), "18")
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
    rp.add_run("（")
    FIELDS.seq_field(rp, "Equation", bookmark)
    rp.add_run("）")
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
    table.autofit = True
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True, size=8.0)
        shade = OxmlElement("w:shd")
        shade.set(qn("w:fill"), "D9EAF7")
        table.rows[0].cells[i]._tc.get_or_add_tcPr().append(shade)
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
        (5.95, "Route-B\ndelay model"),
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
    ax.set_ylabel("Measured adapter cost (s/MB)")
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


def build_manuscript(figures: dict[str, Path]) -> None:
    doc = Document(TEMPLATE)
    clear_document(doc)
    set_columns(doc.sections[0], 1)
    set_update_fields(doc)
    props = doc.core_properties
    props.title = "弱网环境下的压缩-分片-加密协同优化方法（路线B可复核修回稿）"
    props.subject = "基于实测SM4校准与安全能力向量硬约束的确定性协同优化"
    props.comments = "All numerical claims are generated from results/route_b artifacts."

    paragraph(doc, "弱网环境下的压缩-分片-加密协同优化方法", "（中）标题样式")
    paragraph(doc, "许盛伟¹²³，窦天佑¹，吴仪滟¹", "（中）作者姓名样式")
    paragraph(doc, "（1. 北京电子科技学院密码科学与技术系，北京 100070；2. 北京邮电大学网络空间安全学院，北京 100876；3. 中国科学技术大学网络空间安全学院，安徽 合肥 230026）", "（中）作者单位样式")

    abstract_cn = (
        "摘 要：针对弱网安全文件传输中压缩、分片和加密参数相互耦合且安全约束难以验证的问题，提出一种可复核的自适应压缩—分片—加密协同优化方法（ACFE）。方法采用“压缩—分片—逐片认证加密—传输—逐片认证与恢复”处理链，以机密性、完整性、认证、前向安全性、标签强度和压缩许可组成安全能力向量，在计算时延前剪除不合规组合；随后在4×6×5=120个有限组合上完整枚举，获得给定模型空间内的全局最优解。使用RFC 8998向量验证SM4-GCM实现，并在AMD Ryzen 7 7840HS平台对5种逐片SM4构造进行每案例30次交错校准。默认100 MB、10 MB/s、50 ms、包丢失率2%的AEAD场景下，ACFE时延为550.42 s，较预设固定方案降低73.22%，但与留出集静态方案和单轮顺序优化持平；包丢失率20%时，ACFE通过将分片从16 KB调整为4 KB，相对留出集静态方案降低56.71%。7组消融显示，最佳单模块到最佳两两协同降低46.93%，两两协同到三模块全搜索再降低2.86%。两套81组敏感性实验均由优化器逐组重跑。结果支持安全硬约束和丢包自适应分片的价值，同时表明默认场景不能证明全搜索优于公平顺序基线。"
    )
    paragraph(doc, abstract_cn, "（中）摘要样式")
    paragraph(doc, "关键词：弱网传输；协同优化；SM4；认证加密；硬约束剪枝；可复现实验", "摘要")
    paragraph(doc, "中图分类号：TP393    文献标志码：A", "摘要")
    paragraph(doc, "Collaborative optimization of compression, fragmentation and encryption for weak-network transmission", "（英）标题样式")
    paragraph(doc, "Xu Shengwei¹²³, Dou Tianyou¹, Wu Yiyan¹", "（英）作者姓名样式")
    paragraph(doc, "1. Department of Cryptography and Science Technology, Beijing Electronic Science and Technology Institute, Beijing 100070, China; 2. School of Cyberspace Security, Beijing University of Posts and Telecommunications, Beijing 100876, China; 3. School of Cyber Science and Technology, University of Science and Technology of China, Hefei 230026, China", "（英）作者单位样式")
    abstract_en = (
        "Abstract: A reproducible adaptive compression-fragmentation-encryption (ACFE) method is presented for secure file transfer over weak networks. The processing chain compresses data, fragments the compressed payload, applies authenticated protection independently to every fragment, transfers the protected fragments, and authenticates and reconstructs them at the receiver. Security is represented by a capability vector covering confidentiality, integrity, authentication, forward secrecy, tag strength, and whether compression is permitted. Non-compliant candidates are pruned before latency evaluation, and the remaining candidates are exhaustively evaluated in a finite 4×6×5 space. The SM4-GCM implementation was validated against the RFC 8998 known-answer vector, and five strict SM4 constructions were calibrated with 30 interleaved repetitions per case. Under the default 100 MB, 10 MB/s, 50 ms, and 2% packet-loss AEAD setting, ACFE required 550.42 s, 73.22% less than a predeclared fixed profile, but it tied a held-out best-static profile and one-pass sequential optimization. At 20% packet loss, ACFE reduced latency by 56.71% relative to the held-out static profile by adapting the fragment size from 16 KB to 4 KB. Seven-group ablation and two independently executed 9×9 sensitivity grids show where the gains arise and, equally importantly, where global enumeration provides no empirical advantage over a fair sequential baseline."
    )
    paragraph(doc, abstract_en, "（英）摘要样式")
    paragraph(doc, "Keywords: weak-network transmission; collaborative optimization; SM4; authenticated encryption; hard-constraint pruning; reproducible experiment", "摘要")

    switch_columns(doc, 2)
    heading(doc, "0 引言")
    paragraph(doc, "移动办公、跨域政务协同、边缘计算和应急通信使文件传输频繁运行在带宽受限、往返时延（Round-Trip Time，RTT）较高和随机丢包并存的链路上[1-3]。安全文件传输还叠加压缩、分片、密码计算和接收恢复开销。固定参数在某一网络条件下可能合理，但当丢包率或安全需求变化时，单片重传、RTT窗口和认证开销会重新分配，原配置不再保证端到端时延最小。")
    paragraph(doc, "传输控制协议/传输层安全协议（Transmission Control Protocol/Transport Layer Security，TCP/TLS）和快速UDP互联网连接（Quick UDP Internet Connections，QUIC）主要处理传输层可靠性、拥塞控制与握手[4-7]；应用层仍需决定是否压缩、如何分片以及采用何种国密保护构造。压缩改变后续分片数，分片数又同时影响元数据、逐片随机数或标签、确认窗口和恢复成本；密码构造则必须先满足安全能力要求，不能以时延排序替代合规判定。")
    paragraph(doc, "现稿采用路线B重建方法与证据链：不再把SM4-CBC描述为具有完整性，也不再使用未经校准的TCP/QUIC惩罚系数作为定量基线；所有新增表图均直接由同一模型、同一候选空间和保存的原始CSV产生。本文的主要贡献如下。")
    paragraph(doc, "（1）建立逐片认证加密与包级丢失耦合的端到端模型。输入丢包率定义为网络包级概率，并依据一片跨越的网络包数推导整片失败概率，从而恢复“小片增加RTT窗口、大片增加整片重传风险”的双向权衡。")
    paragraph(doc, "（2）以安全能力向量实施硬约束剪枝。机密性、完整性、认证、前向安全性、最小标签位数和压缩许可均在时延计算前检查；前向安全性归属于TLS 1.3密钥协商，而不归属于SM4分组模式本身。")
    paragraph(doc, "（3）在有限空间内完整枚举并保留全部候选轨迹。AEAD默认需求下，120个组合中72个进入成本评估，48个因能力不足被提前剪枝；全枚举保证给定离散空间内的全局最优，但实验也诚实报告其与公平顺序基线持平的场景。")
    crossref_paragraph(doc, "同模型方案的核心定量结果见表", "tab_intro", "。表中不使用跨论文、跨平台数据作直接性能排名；20%丢包结果仅适用于本文独立包丢失和整片重试模型。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_intro", "同模型对比方案的定量结果")
    intro_rows = []
    for method in ("FixedProfile", "HeldOutBestStatic", "Sequential-CFE", "ACFE"):
        default = next(row for row in BASELINE if row["method"] == method)
        high = get_sweep(method, "loss_rate", 0.20)
        name = {"FixedProfile": "预设固定", "HeldOutBestStatic": "留出集静态", "Sequential-CFE": "顺序C→F→E", "ACFE": "ACFE"}[method]
        intro_rows.append([name, f"{float(default['total_time_seconds']):.2f}", f"{float(default['throughput_mbps']):.3f}", f"{float(high['total_time_seconds']):.2f}", high["fragment_size_bytes"], default["encryption_mode"]])
    data_table(doc, ["方案", "默认时延/s", "默认吞吐/(Mbit·s⁻¹)", "p=20%时延/s", "p=20%分片/B", "默认密码构造"], intro_rows)
    paragraph(doc, "注：默认条件S=100 MB、B=10 MB/s、R=50 ms、p=2%、需求=AEAD。预设固定方案在p=20%时延为2.746×10⁶ s，源于64 KB整片在独立包丢失模型下的重复失败期望；该数值不是TCP实测值。", "正文样式")
    switch_columns(doc, 2)

    heading(doc, "1 相关工作")
    heading(doc, "1.1 弱网传输与分片优化", 2)
    paragraph(doc, "QUIC通过集成TLS 1.3、流级复用和改进的恢复机制降低连接建立与队头阻塞[4-7]。Kyratzis等和Amet等分别在LTE与实时网络中比较QUIC相关机制[1-2]，Perna等指出HTTP/3收益具有场景依赖性[8]。应用层分片方面，Han等展示了包大小对确认反馈和流完成时间的影响[11]，Lenders等讨论了有损网络中的分片转发[13]。这些工作说明包/片粒度必须与丢失机制共同建模，但并不直接给出压缩和国密构造的联合选择。")
    heading(doc, "1.2 压缩与国密实现", 2)
    paragraph(doc, "压缩—加密联合处理可减少链路字节数，但收益依赖文件可压缩性和实现成本[9]。SM4软件与硬件优化研究覆盖RISC-V、ARM、SIMD、FPGA和GPU等平台[14-19,23-26]，表明单位字节成本强烈依赖实现。RFC 8998规定了TLS 1.3中的SM4-GCM-SM3和SM4-CCM-SM3套件[20]。因此，密码成本不能跨平台直接搬用，本研究保存本机严格SM4适配器的逐次校准记录，并把外推限制写入局限性。")
    heading(doc, "1.3 本文定位", 2)
    paragraph(doc, "本文不声称取代TCP、QUIC或硬件SM4优化，而是在应用层给定候选集内解决三个问题：用统一目标函数连接压缩率、分片数、逐片密码开销和重试期望；用能力向量而非单一“安全等级”过滤不合规组合；保存每次校准和每个候选策略，使结果能够从论文数字回溯到CSV、配置和代码哈希。")

    heading(doc, "2 路线B系统与时延模型")
    heading(doc, "2.1 处理链与总目标", 2)
    crossref_paragraph(doc, "路线B执行流程如图", "fig_flow", "所示。加密在分片之后逐片进行，关联数据绑定文件名、序号、总片数和目标片大小；接收端先验证每片，再按序恢复。")
    add_figure(doc, figures["flow"], "fig_flow", "路线B安全约束剪枝与全枚举流程")
    paragraph(doc, "记压缩、分片、加密、握手、首次传输、重传、解密认证和恢复时间分别为Tc、Tf、Te、Th、Tn、Tr、Td和Tμ，则端到端时延为")
    equation(doc, "eq_total", "T=Tc+Tf+Te+Th+Tn+Tr+Td+Tμ")
    crossref_paragraph(doc, "式（", "eq_total", "）覆盖发送、链路和接收三阶段；优化变量为压缩等级c、目标片大小f和密码构造m。")

    heading(doc, "2.2 压缩与分片", 2)
    paragraph(doc, "原始文件大小为S。压缩等级c∈{0,1,2,3}，压缩率ρc、单位成本γc和启动成本δc由配置给出。本文ρc及压缩成本是显式确定性模型假设，不称为本机实测。压缩后大小和时间分别为")
    equation(doc, "eq_comp_size", "Sc=ρc·S")
    equation(doc, "eq_comp_time", "Tc=δc+γc·S/MB")
    paragraph(doc, "目标片大小f∈{4 KB,16 KB,64 KB,256 KB,1 MB,4 MB}，片数和分片管理时间为")
    equation(doc, "eq_frag_count", "n=ceil(Sc/f)")
    equation(doc, "eq_frag_time", "Tf=n·η")
    paragraph(doc, "其中η=10 μs/片为固定模型配置。与旧稿不同，4 KB不再被描述为接近链路MTU；它是应用层候选片大小，片内仍可能包含多个网络包。")

    heading(doc, "2.3 逐片密码构造与安全能力", 2)
    paragraph(doc, "候选构造为SM4-CTR、SM4-CBC、SM4-CBC-HMAC-SM3、SM4-GCM和TLS13-SM4-GCM-SM3。SM4密钥长度均为128 bit。CBC和CTR本身只提供机密性[27]；CBC-HMAC采用先加密后认证，HMAC-SM3覆盖关联数据、IV和密文；GCM提供认证加密与关联数据（Authenticated Encryption with Associated Data，AEAD）[28]；TLS13构造的前向安全性来自临时密钥交换和协议语义[20,29]。")
    switch_columns(doc, 1)
    doc.add_page_break()
    caption(doc, "Table", "tab_security_modes", "候选构造的安全能力与逐片线格式")
    data_table(doc, ["构造", "机密性", "完整性/认证", "前向安全", "逐片随机数+标签/B", "说明"], [
        ["SM4-CTR", "是", "否", "否", "16+0", "要求计数器唯一"],
        ["SM4-CBC", "是", "否", "否", "16+0", "PKCS#7填充；需另配MAC"],
        ["SM4-CBC-HMAC-SM3", "是", "是", "否", "16+32", "Encrypt-then-MAC"],
        ["SM4-GCM", "是", "是", "否", "12+16", "128 bit认证标签"],
        ["TLS13-SM4-GCM-SM3", "是", "是", "是", "12+16", "另计1 RTT/2500 B握手抽象"],
    ])
    switch_columns(doc, 2)
    crossref_paragraph(doc, "表", "tab_security_modes", "给出的能力属于构造或协议，而不是把模式强行排成线性等级。需求向量r=(C,I,A,FS,tmin,comp)逐项检查；任一必需能力不满足即剪枝。")
    equation(doc, "eq_security", "feasible(m,r)=1 ⇔ capabilities(m) ⊇ r")
    paragraph(doc, "逐片固定开销由随机数、标签和CBC填充组成。若第i片附加字节为hi,m，则密文总量与双向计算时间为")
    equation(doc, "eq_crypto", "Dm=Sc+Σhi,m ; Tx=nσx,m+κx,mSc/MB, x∈{e,d}")

    heading(doc, "2.4 包丢失到整片重试的映射", 2)
    paragraph(doc, "输入p定义为独立网络包丢失概率。设平均线格式片长为d̄，单个网络包有效载荷M=1400 B，则一片平均跨越k个包；只有k个包全部到达，该片尝试才成功。")
    equation(doc, "eq_loss_map", "k=ceil(d̄/M) ; q=1−(1−p)^k")
    paragraph(doc, "q为整片一次尝试失败概率。不限重试次数时，额外尝试次数服从几何期望；固定方案在高p和大k下会出现很大的理论期望，这是该应用层整片重试模型的结果。")
    equation(doc, "eq_retry", "E[Nretry]=q/(1−q)")

    heading(doc, "2.5 流水线、重传与恢复", 2)
    paragraph(doc, "设有效流水线深度为deff，正常传输采用ceil(n/deff)个RTT窗口。D包含首次发送的应用数据、逐片开销、元数据和握手字节，Dapp不含握手字节。")
    equation(doc, "eq_trans", "Tn=D/B+ceil(n/deff)·R ; Th=hR·R")
    equation(doc, "eq_retrans", "Tr=(Dapp/B+nR)·q/(1−q)")
    paragraph(doc, "恢复时间只覆盖按序字典读取与字节拼接；解密和认证已计入Td。")
    equation(doc, "eq_recv", "Tμ=n·μ")

    heading(doc, "3 安全约束下的有限空间全枚举")
    heading(doc, "3.1 候选空间与剪枝", 2)
    paragraph(doc, "三类候选集规模分别为4、6和5，笛卡尔积为")
    equation(doc, "eq_space", "|Ω|=|C|·|F|·|M|=4×6×5=120")
    paragraph(doc, "算法先解析需求向量，再剪除密码能力不足或违反压缩许可的组合；只有可行候选调用成本模型。默认AEAD需求可用CBC-HMAC、GCM和TLS13-GCM，共72个组合进入评估，CTR和CBC对应的48个组合不计算时延。")
    heading(doc, "3.2 全局选择与可解释输出", 2)
    paragraph(doc, "在可行集合Ωr内，算法选择总时延最小的三元组，并输出所有已评估与已剪枝记录。")
    equation(doc, "eq_objective", "π*=arg minπ∈Ωr T(π)")
    crossref_paragraph(doc, "由式（", "eq_objective", "）可知，“全局最优”严格限定在当前离散候选集、成本参数和独立丢失假设内，不表示对真实协议栈的无条件最优。单候选计算为常数阶，总体复杂度为O(|C||F||M|)。")

    heading(doc, "4 实验设计与证据链")
    heading(doc, "4.1 实测校准", 2)
    paragraph(doc, "校准平台为AMD Ryzen 7 7840HS（8核16线程）、约28 GB内存、Windows 11和Python 3.12.1；密码后端为gmssl 3.2.2，禁用AES或流密码替代。SM4-GCM先通过RFC 8998已知答案向量验证，5种模式再在1、4和16 KB总数据量及可行的1、4、16 KB片大小组合上交错执行。每案例2次预热、30次计时，每种模式180条记录，总计900条。")
    paragraph(doc, "恢复校准固定总数据64 KB，片数取1、4、16和64；每组30次计时，每次内部循环500次后折算，得到120条记录。OLS斜率μ=0.0873 μs/片，固定种子分层百分位bootstrap（10000次）95%区间为[0.0797,0.0956] μs/片，R²=0.819。该区间刻画本机字节拼接微基准，不代表解密或网络栈成本。")
    crossref_paragraph(doc, "密码校准结果见表", "tab_calibration", "和图")
    p = doc.paragraphs[-1]
    FIELDS.ref_field(p, "fig_calibration")
    p.add_run("。系数包含适配器密钥设置和Base64序列化，因此绝对速度只适用于该参考实现。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_calibration", "逐片SM4适配器校准系数")
    cal_rows = []
    for mode, row in CALIBRATION["crypto_profiles"].items():
        cal_rows.append([mode, f"{row['encryption_cost_per_MB']:.4f}", f"{row['decryption_cost_per_MB']:.4f}", f"{row['startup_cost_per_fragment_seconds']*1000:.4f}", f"{row['encryption_r_squared']:.3f}", f"{row['decryption_r_squared']:.3f}"])
    data_table(doc, ["构造", "加密/(s·MB⁻¹)", "解密认证/(s·MB⁻¹)", "平均启动/ms·片⁻¹", "R²enc", "R²dec"], cal_rows)
    switch_columns(doc, 2)
    add_figure(doc, figures["calibration"], "fig_calibration", "严格SM4适配器的实测单位成本")

    heading(doc, "4.2 模型配置与实验场景", 2)
    paragraph(doc, "默认场景S=100 MB、B=10 MB/s、R=50 ms、p=2%、需求=AEAD；deff=20（等价α=1/deff=0.05），μ使用上述实测斜率。压缩率ρ={1.00,0.85,0.65,0.45}及其成本仍是确定性模型配置，不是文件语料实测。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_config", "路线B主要配置与证据属性")
    data_table(doc, ["参数", "取值", "证据属性", "备注"], [
        ["S/B/R/p", "100 MB/10 MB·s⁻¹/50 ms/2%", "实验设定", "网络扫参另行变化"],
        ["deff", "20", "协议配置", "局部8~60敏感性"],
        ["μ", "0.0873 μs/片", "本机实测", "95% bootstrap区间0.0797~0.0956"],
        ["ρ0~ρ3", "1.00/0.85/0.65/0.45", "模型假设", "尚无多文件类型语料校准"],
        ["M", "1400 B", "模型配置", "网络包有效载荷"],
        ["重试", "不限次数几何期望", "模型假设", "压力结果不等价于TCP实测"],
    ])
    switch_columns(doc, 2)

    heading(doc, "4.3 公平基线、消融和指标", 2)
    paragraph(doc, "全部对比共享同一压缩、分片、密码和重传模型。预设固定方案采用c=1、f=64 KB、SM4-GCM；留出集静态方案在3个不含测试点的训练场景上最小化相对ACFE延迟后固定为c=3、f=16 KB、CBC-HMAC；顺序C→F→E在测试环境中只执行一轮坐标选择；ACFE完整枚举。旧稿TTT/QST使用未经校准的惩罚因子，路线B不将其作为定量证据。")
    paragraph(doc, "指标为端到端时延、以原始比特数除以总时延得到的有效吞吐率，以及重传时间。7组消融分别为Only-C、Only-F、Only-E、C+F、F+E、C+E和ACFE；每一行均由优化器实际执行并保存候选轨迹。")

    heading(doc, "5 结果与分析")
    heading(doc, "5.1 公平基线与网络变化", 2)
    crossref_paragraph(doc, "默认结果已列于表", "tab_intro", "，柱状比较见图")
    p = doc.paragraphs[-1]
    FIELDS.ref_field(p, "fig_baseline")
    p.add_run("。ACFE相对预设固定方案降低73.22%，但与留出集静态和顺序C→F→E均为550.42 s，三者共同选择c=3、f=16 KB、CBC-HMAC。故默认点只能证明预设固定参数不合适，不能证明全枚举优于公平顺序或良好静态配置。")
    add_figure(doc, figures["baseline"], "fig_baseline", "默认场景同模型基线比较")
    crossref_paragraph(doc, "丢包扫参见图", "fig_loss", "。ACFE在p=0、1%、2%和≥5%时分别选择4 MB、64 KB、16 KB和4 KB分片，说明包级丢失映射恢复了分片粒度的自适应。p=20%时ACFE为1092.09 s，留出集静态为2522.49 s，降低56.71%；顺序法也选择4 KB并与ACFE持平。")
    add_figure(doc, figures["loss"], "fig_loss", "丢包率扫参结果（纵轴对数刻度）")
    crossref_paragraph(doc, "文件大小扫参见图", "fig_size", "。0.1~500 MB范围内三种自适应/良好静态方法在本模型中保持相同策略，时延近似随文件大小线性增长；该结果反映本机参考密码成本占主导，而不是普适的文件规模规律。")
    add_figure(doc, figures["size"], "fig_size", "文件大小扫参结果")

    heading(doc, "5.2 多维安全需求", 2)
    paragraph(doc, "四种需求分别为：仅机密性CONF、认证加密AEAD、带前向安全的AEAD_FS，以及禁止压缩的AEAD_NO_COMP。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_security_results", "不同安全需求下的最优策略与剪枝结果")
    sec_rows = []
    for row in SECURITY:
        sec_rows.append([row["security_requirement"], f"{float(row['total_time_seconds']):.2f}", row["compression_level"], row["fragment_size_bytes"], row["encryption_mode"], row["evaluated_count"], row["pruned_count"]])
    data_table(doc, ["需求", "时延/s", "c*", "f*/B", "m*", "评估数", "剪枝数"], sec_rows)
    switch_columns(doc, 2)
    crossref_paragraph(doc, "表", "tab_security_results", "显示：AEAD、AEAD_FS和AEAD_NO_COMP分别提前剪枝48、96和102个组合。AEAD_FS时延增加到1072.93 s，来源于TLS13-GCM参考实现成本和1 RTT握手抽象；禁止压缩时最优c=0，证明压缩许可可以作为硬约束而非事后惩罚。")
    add_figure(doc, figures["security"], "fig_security", "不同安全需求下的模型时延")

    heading(doc, "5.3 七组消融", 2)
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_ablation", "默认场景七组消融结果")
    abl_rows = [[r["ablation"], f"{float(r['total_time_seconds']):.2f}", f"{float(r['throughput_mbps']):.3f}", f"{float(r['retransmission_seconds']):.2f}", r["compression_level"], r["fragment_size_bytes"], r["encryption_mode"]] for r in ABLATION]
    data_table(doc, ["组别", "时延/s", "吞吐/(Mbit·s⁻¹)", "重传/s", "c*", "f*/B", "m*"], abl_rows)
    switch_columns(doc, 2)
    crossref_paragraph(doc, "表", "tab_ablation", "和图")
    p = doc.paragraphs[-1]
    FIELDS.ref_field(p, "fig_ablation")
    p.add_run("表明：最佳单模块Only-E为1067.59 s，最佳两两协同C+E为566.60 s，降低46.93%；ACFE进一步降至550.42 s，相对C+E再降低2.86%。因此三模块联动存在小而非压倒性的增量，不能再使用人为“交互效应”数值夸大贡献。")
    add_figure(doc, figures["ablation"], "fig_ablation", "默认场景七组消融")

    heading(doc, "5.4 参数敏感性", 2)
    paragraph(doc, "局部网格取deff∈{8,10,12,15,20,25,30,40,60}，μ取实测值的0~8倍，共81组；压力网格保持相同deff，并将μ扩展至0~5000 μs/片，再运行81组。每组均重新执行120组合搜索，并保存(c*,f*,m*)。")
    switch_columns(doc, 1)
    caption(doc, "Table", "tab_sensitivity", "两套81组敏感性实验摘要")
    data_table(doc, ["网格", "组数", "ACFE时延范围/s", "相对固定降幅/%", "策略变化"], [
        ["局部", "81", "545.62~561.22", "72.76~73.43", "81组均c=3,f=16 KB,CBC-HMAC"],
        ["压力", "81", "545.62~572.90", "72.29~73.43", "79组16 KB；2组在μ=5 ms时转64 KB"],
    ])
    switch_columns(doc, 2)
    crossref_paragraph(doc, "图", "fig_sensitivity", "给出两个网格。局部范围内策略稳定；只有恢复成本被放大到实测值约5.7×10⁴倍且流水线较浅时，最优片大小才由16 KB变为64 KB。该压力结果用于边界检查，不是实测平台统计。")
    add_figure(doc, figures["sensitivity"], "fig_sensitivity", "有效流水线深度与恢复成本敏感性（每图81次重跑）")

    heading(doc, "5.5 结果讨论", 2)
    paragraph(doc, "第一，安全硬约束确实改变可评估空间，且能表达“禁止压缩”和“前向安全”这类无法由单一等级准确描述的要求。第二，丢包自适应主要体现在分片维度：p升高时更小片降低整片失败概率；在带宽、RTT和文件规模扫参中，当前成本配置未触发策略切换。第三，默认点上全枚举与顺序法相同，说明该成本函数在该区域可由一次坐标选择找到同一解；全枚举的确定性保证仍成立，但其经验增益不能被夸大。第四，绝对时延受纯Python SM4实现支配，本文结果更适合验证决策与证据链，而不是预测生产系统吞吐。")

    heading(doc, "6 局限性与未来工作")
    paragraph(doc, "（1）协议抽象。独立包丢失、平均片长和整片重试忽略拥塞窗口、选择性确认、突发丢失及底层TCP/QUIC分段恢复；高丢包固定方案的巨大期望值因此只能解释模型压力。后续将在Linux tc-netem/ns-3与真实QUIC/TCP栈中对照验证，并加入有限重试和失败概率。")
    paragraph(doc, "（2）校准外推。密码微基准只覆盖1~16 KB且采用纯Python gmssl参考实现；线性外推到100 MB会放大实现特征。后续应覆盖更大消息、硬件SM4、OpenSSL兼容国密实现及ARM/x86平台，并将每个平台的系数作为独立配置发布。")
    paragraph(doc, "（3）压缩证据不足。ρc、γc、δc和η仍是确定性假设，没有文本、Office、图像、归档文件和已压缩文件的原始语料测量。后续将按文件类型报告压缩率分布和启动成本，使c能够真实随文件内容变化。")
    paragraph(doc, "（4）安全协议边界。TLS13-SM4-GCM-SM3仅以1 RTT和2500 B抽象握手，未实现证书验证、重放防护、密钥轮换和SM2身份认证。后续将把密钥协商与身份认证作为独立能力及成本维度，并验证nonce唯一性和密钥生命周期管理。")
    paragraph(doc, "（5）基线范围。路线B为避免无依据惩罚因子，未给出TCP/QUIC实测定量比较；这满足数据一致性但降低了外部可比性。后续真实测试床将以相同文件、链路轨迹和安全套件比较固定应用参数、TCP/TLS和QUIC。")

    heading(doc, "7 结论")
    paragraph(doc, "本文以路线B重建了弱网压缩—分片—加密协同优化的模型、实现和证据链。逐片SM4构造通过RFC 8998向量与篡改测试，安全需求改为能力向量并在成本评估前剪枝；包级丢失被映射为片级失败，使分片粒度在丢包变化时产生可解释的调整。实测校准、7组消融、4类安全需求、两套81组敏感性和网络扫参均保存原始行与候选轨迹。结果表明，ACFE相对预设固定方案和高丢包留出集静态方案具有明显收益，但在默认及多数组合上与公平顺序法持平。由此得到的更稳妥结论是：有限空间全枚举提供安全合规和离散全局最优保证，实际性能优势取决于网络变化是否触发跨维度策略切换。")

    heading(doc, "参考文献")
    references = [
        "[1] Kyratzis A I, Cottis P G. QUIC vs TCP: A performance evaluation over LTE with NS-3[J]. Communications and Network, 2022, 14(1): 12-22.",
        "[2] Amet M, Thomas L, Song Y Q. A performance evaluation of QUIC in real-time networks[C]//RTNS. 2024: 255-265.",
        "[3] 李学兵, 陈阳, 周孟莹, 等. 互联网数据传输协议QUIC研究综述[J]. 计算机研究与发展, 2020, 57(9): 1864-1876.",
        "[4] Iyengar J, Thomson M. QUIC: A UDP-based multiplexed and secure transport[S]. RFC 9000, 2021.",
        "[5] Thomson M, Turner S. Using TLS to secure QUIC[S]. RFC 9001, 2021.",
        "[6] Iyengar J, Swett I. QUIC loss detection and congestion control[S]. RFC 9002, 2021.",
        "[7] 张麟康, 程逸飞, 朱宇佳, 等. QUIC安全研究综述:协议、实现和生态[J]. 通信学报, 2025, 46(11): 270-290.",
        "[8] Perna G, Trevisan M, Giordano D, et al. A first look at HTTP/3 adoption and performance[J]. Computer Communications, 2022.",
        "[9] Abdo A, Karamany T S, Yakoub A. A hybrid approach to secure and compress data streams in cloud computing[J]. Journal of King Saud University—Computer and Information Sciences, 2024, 36(3): 101999.",
        "[10] 朱龙薇, 蒋胜, 饶明佺, 等. 端网协同的传输层自适应创新框架设计[J]. 电信科学, 2025, 41(12): 89-99.",
        "[11] Han F, Li Q, Zhou J, et al. APS: Adaptive packet sizing for efficient end-to-end network transmission[C]//IEEE/ACM IWQoS. 2022.",
        "[12] 宋丛溪, 韩彪, 苏金树. 4D-MAP: 面向直播的多路径QUIC自适应报文调度[J]. JCST, 2024, 39(1): 159-176.",
        "[13] Lenders S M, Schmidt C T, Wählisch M. A lesson in scaling 6LoWPAN—minimal fragment forwarding in lossy networks[J]. CoRR, 2019, abs/1905.08089.",
        "[14] Kwon H, Kim H, Eum S, et al. Optimized implementation of SM4 on AVR, RISC-V, and ARM[J]. IEEE Access, 2022, 10: 80225-80233.",
        "[15] Xu R, Xu Z, Li D, et al. High-throughput block cipher implementations with SIMD[J]. Journal of Information Security and Applications, 2022, 70.",
        "[16] 郝泽钰, 代天傲, 黄亦成, 等. 国密SM4算法CBC模式的高效设计与实现[J]. 计算机研究与发展, 2024, 61(6): 1450-1457.",
        "[17] 陈晨, 郭华, 刘源灏, 等. 基于寄存器的SM4软件优化实现方法[J]. 密码学报, 2024, 11(2): 427-440.",
        "[18] 陈晨, 郭华, 王闯, 等. 一种基于复合域的国密SM4算法快速软件实现方法[J]. 密码学报, 2023, 10(2): 289-305.",
        "[19] 李晓东, 胡一鸣, 池亚平, 等. 基于通用计算平台SM4-CTR算法并行实现与优化[J]. 密码学报, 2022, 9(4): 663-676.",
        "[20] Yang P, Lee P, Shen Y, et al. ShangMi (SM) cipher suites for TLS 1.3[S]. RFC 8998, 2021.",
        "[21] 孙超远, 张惟皎, 王辉, 等. 基于国密算法的动车组车载数据安全传输方案研究[J]. 铁路计算机应用, 2024, 33(9): 6-11.",
        "[22] 徐金晶. 基于国密算法的铁路综合视频监控系统网络安全方案研究[J]. 铁路计算机应用, 2024, 33(10): 52-55.",
        "[23] 张宏科, 袁浩楠, 丁文秀, 等. 基于FPGA的SM4算法高效实现方案[J]. 通信学报, 2024, 45(5): 140-150.",
        "[24] 吴江雨, 何鹏. 基于CUDA和比特切片的SM4算法软件优化和实现[J]. 计算机应用研究, 2025, 42(9): 2825-2833.",
        "[25] 李建立, 莫燕南, 粟涛, 等. 基于国密算法SM2、SM3、SM4的高速混合加密系统硬件设计[J]. 计算机应用研究, 2022, 39(9): 2818-2825+2831.",
        "[26] 王金全, 邓健, 和红杰. 基于混合国密算法的车载数据安全传输方案[J]. 控制与信息技术, 2023(4): 73-78.",
        "[27] Dworkin M. Recommendation for block cipher modes of operation: methods and techniques[S]. NIST SP 800-38A, 2001.",
        "[28] Dworkin M. Recommendation for block cipher modes of operation: GCM and GMAC[S]. NIST SP 800-38D, 2007.",
        "[29] Sheffer Y, Saint-Andre P, Fossati T. Recommendations for secure use of TLS and DTLS[S]. RFC 9325, 2022.",
    ]
    for ref in references:
        paragraph(doc, ref.split("] ", 1)[1], "参考文献内容样式")
    paragraph(doc, "[作者简介]", "（中）作者简介样式")
    paragraph(doc, "许盛伟（1977—），男，博士，教授、博士生导师，主要研究方向为密码学与信息安全。", "正文样式")
    paragraph(doc, "窦天佑（2003—），男，硕士研究生，主要研究方向为文件智能安全传输。", "正文样式")
    paragraph(doc, "吴仪滟（2004—），女，硕士研究生，主要研究方向为文件智能安全传输与细粒度访问控制。", "正文样式")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(MANUSCRIPT)


def build_response_letter() -> None:
    doc = Document(TEMPLATE)
    clear_document(doc)
    set_columns(doc.sections[0], 1)
    set_update_fields(doc)
    title = paragraph(doc, "审稿意见逐条修改说明（路线B）", "（中）标题样式")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph(doc, "稿件题目：弱网环境下的压缩-分片-加密协同优化方法", "正文样式")
    paragraph(doc, "说明：本次修回不再沿用缺少原始记录的旧数字。所有新增定量结果来自results/route_b目录中的校准原始CSV、优化器逐组运行结果和SHA-256清单；仍未实测的压缩参数已在正文明确标为模型假设。", "正文样式")
    rows = [
        ["1", "创新论述与定量对比不足", "重写引言贡献；新增同模型定量表；取消未经校准的TTT/QST数值，改用预设固定、留出集静态、顺序CFE和ACFE公平比较。默认点如实报告三种公平方法持平，高丢包报告分片自适应收益。", "表1；§0、§1.3、§5.1；baseline_comparison.csv、network_sweeps.csv"],
        ["2", "α、μ依据不足和缺少敏感性", "将α解释为1/deff，默认deff=20；对恢复过程做4种片数×30次实测并给出μ及bootstrap区间；局部与压力两个9×9网格均逐组重跑。", "§2.5、§4.1、§5.4；120条恢复记录；两份81行CSV"],
        ["3", "消融缺少两两协同", "实际运行Only-C、Only-F、Only-E、C+F、F+E、C+E、ACFE七组。最佳单模块→两两协同降低46.93%，两两协同→ACFE再降低2.86%，未编造三因素交互项。", "表6、图7、§5.3；ablation_7.csv及候选轨迹"],
        ["4", "安全约束维度单一", "以CONF/AEAD/AEAD_FS/AEAD_NO_COMP能力向量替代线性等级；加入标签位数、压缩许可和前向安全；SM4-CBC明确为仅机密性，前向安全归属于TLS密钥协商。", "表2、表5、§2.3、§5.2"],
        ["5", "缩写、公式和交叉引用不规范", "RTT、AEAD、TCP/TLS、QUIC等首次出现给出全称；全部14个公式重建为可编辑OMML；图表公式使用SEQ编号和REF交叉引用域，并设置打开时更新。", "全文；文档XML检查报告"],
        ["6", "局限性缺少改进方向", "针对协议抽象、校准外推、压缩证据、安全协议边界和基线范围分别给出tc-netem/ns-3、跨平台实测、文件语料、完整握手和真实协议对比路线。", "§6"],
        ["附加", "实验真实性与一致性", "实现严格SM4适配器，RFC8998向量和篡改测试通过；900条密码记录、120条恢复记录、23009条候选轨迹、两套81组敏感性均保存；输出配置、日志、清单和单元测试。", "复现实验包_路线B；manifest.json；26项测试"],
    ]
    data_table(doc, ["序号", "审稿意见", "修改内容", "位置与证据"], rows)
    heading(doc, "关键结果更正说明")
    paragraph(doc, "旧稿6.37 s、9.15 s、12.6 s等数字来自不同或未说明的模型版本，已全部删除。路线B默认AEAD结果统一为：预设固定2055.47 s，留出集静态550.42 s，顺序CFE 550.42 s，ACFE 550.42 s。绝对时延受纯Python SM4参考实现校准支配，正文不外推为生产TLS性能。")
    paragraph(doc, "原建议要求把SM4-CBC列为带完整性的Level 2并直接与TLS安全等级对应，该表述不符合模式安全语义。本次修回采用CBC-HMAC、GCM和TLS13-GCM三个明确构造，并用能力向量逐项约束。")
    paragraph(doc, "原建议中的81组α/μ网格保留了“逐组重跑”的核心要求，但参数轴改为更易解释的有效流水线深度deff和实测μ倍数；另增加μ至5 ms/片的压力网格。两套结果均提供原始CSV和最优策略。")
    paragraph(doc, "作者感谢审稿意见。此次修改优先保证可核验性：当真实结果不能支持原有优势表述时，正文已主动收缩结论，而未通过估算或硬编码补齐。")
    doc.save(RESPONSE)


def build_bundle() -> None:
    if BUNDLE.exists():
        resolved_bundle = BUNDLE.resolve()
        if not resolved_bundle.is_relative_to(ROOT.resolve()) or resolved_bundle.name != "复现实验包_路线B":
            raise RuntimeError(f"Refusing to replace unsafe bundle path: {resolved_bundle}")
        shutil.rmtree(BUNDLE)
    (BUNDLE / "calibration").mkdir(parents=True)
    (BUNDLE / "experiments").mkdir(parents=True)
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
    code_files = [
        ROOT / "src" / "compression.py", ROOT / "src" / "fragmentation.py",
        ROOT / "src" / "encryption.py", ROOT / "src" / "transmission.py",
        ROOT / "src" / "optimizer.py", ROOT / "src" / "route_b_baselines.py",
        ROOT / "experiments" / "run_route_b_calibration.py",
        ROOT / "experiments" / "run_route_b_experiments.py",
        ROOT / "real_network_test" / "crypto_adapter.py",
        ROOT / "real_network_test" / "protocol.py",
        ROOT / "work" / "build_route_b_revision.py",
        ROOT / "work" / "audit_route_b_outputs.py",
        ROOT / "requirements.txt",
    ] + list((ROOT / "tests").glob("test_*.py"))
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
    readme = """# 路线B复现实验包

## 环境

Windows 11；Python 3.12；依赖见 `code/requirements.txt`。密码实验必须安装 gmssl，代码禁止AES或流密码回退。

## 复现顺序

1. 在项目根目录创建环境并安装依赖。
2. 运行 `python experiments/run_route_b_calibration.py --output-dir results/route_b/calibration_final --repetitions 30 --warmups 2 --recovery-inner-loops 500`。
3. 运行 `python experiments/run_route_b_experiments.py --calibration results/route_b/calibration_final/calibration_profiles.json --output-dir results/route_b/experiments`。
4. 运行 `python -m unittest discover -v`。

## 文件说明

- `calibration/crypto_calibration_raw.csv`：900条严格SM4逐次记录。
- `calibration/recovery_calibration_raw.csv`：120条恢复逐次记录。
- `experiments/candidate_traces.csv`：全部实验候选轨迹（含提前剪枝记录）。
- `experiments/sensitivity_local_81.csv`、`sensitivity_stress_81.csv`：两套真实重跑网格。
- `experiments/run_config.json`：冻结配置与参数证据属性。
- `experiments/manifest.json`：实验制品和源代码SHA-256。

## 解释边界

压缩率和压缩成本仍是确定性模型假设；gmssl为纯Python参考实现；高丢包结果采用独立包丢失与应用层整片重试。论文已将这些内容列为局限性，禁止将绝对时延外推为生产协议栈性能。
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
