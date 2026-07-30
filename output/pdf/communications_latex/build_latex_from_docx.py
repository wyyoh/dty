from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from docx import Document
from lxml import etree


ROOT = Path(__file__).resolve().parent
DOCX = ROOT.parents[2] / "formatted_output" / "论文_通信学报格式稿.docx"
FIG_DIR = ROOT / "figures"
TEX = ROOT / "论文_通信学报_LaTeX版.tex"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
}


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = text.replace("\u202f", " ")
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = text.replace("，", "，").replace("；", "；")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tex_escape(text: str) -> str:
    text = clean_text(text)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = "".join(repl.get(ch, ch) for ch in text)
    out = out.replace("<", r"\textless{}").replace(">", r"\textgreater{}")
    return out


def paragraph_text(el: etree._Element) -> str:
    return clean_text("".join(el.xpath(".//w:t/text()", namespaces=NS)))


def paragraph_style(el: etree._Element) -> str:
    vals = el.xpath("./w:pPr/w:pStyle/@w:val", namespaces=NS)
    return vals[0] if vals else ""


def table_rows(table) -> list[list[str]]:
    return [[clean_text(cell.text) for cell in row.cells] for row in table.rows]


def extract_figures() -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DOCX) as z:
        rels = etree.fromstring(z.read("word/_rels/document.xml.rels"))
        relmap = {r.get("Id"): r.get("Target") for r in rels}
        document = etree.fromstring(z.read("word/document.xml"))
        embeds = document.xpath("//a:blip/@r:embed", namespaces=NS)
        out: dict[str, str] = {}
        for embed in embeds:
            target = relmap.get(embed)
            if not target or not target.lower().endswith(".png"):
                continue
            name = Path(target).name
            dest_name = name.lower()
            dest = FIG_DIR / dest_name
            dest.write_bytes(z.read("word/" + target))
            out[embed] = f"figures/{dest_name}"
        return out


def picture_embed(el: etree._Element) -> str | None:
    embeds = el.xpath(".//a:blip/@r:embed", namespaces=NS)
    return embeds[0] if embeds else None


FIGURE_CAPTIONS = [
    "ACFE协同优化执行流程",
    "丢包率与传输时延关系",
    "大文件大小与传输时延关系",
    "小文件大小与传输时延关系",
    "RTT与传输时延关系",
    "安全等级与传输时延关系",
    "消融实验传输时延对比",
]


TABLE_CAPTIONS = [
    "安全等级与加密模式映射",
    "主要实验参数",
    "默认场景消融实验结果",
    "ACFE在典型场景下的最优策略",
]


DISPLAY_EQUATIONS = [
    r"T_{\mathrm{total}}=T_{\mathrm{comp}}+T_{\mathrm{frag}}+T_{\mathrm{enc}}+T_{\mathrm{tx}}+T_{\mathrm{retx}}+T_{\mathrm{rec}}",
    r"S_c=r_l S",
    r"T_{\mathrm{comp}}(l,S)=c_l S+b_l",
    r"n=\left\lceil\frac{S_c}{f}\right\rceil",
    r"T_{\mathrm{frag}}=n c_f",
    r"T_{\mathrm{enc}}=e_m S_c",
    r"T_{\mathrm{tx}}=\frac{S_c}{B}+\alpha nR",
    r"T_{\mathrm{retx}}=p n\left(\frac{f}{B}+\alpha R\right)",
    r"T_{\mathrm{rec}}=n c_r(q_m)",
    r"|\Omega|=|L|\,|F|\,|M|=4\times 6\times 4=96",
    r"m^{*}=\arg\min_{(l,f,m)\in\Omega,\;q_m\ge L_{\mathrm{req}}} T_{\mathrm{total}}(l,f,m)",
    r"\alpha_{\mathrm{eq}}=\frac{T_{\mathrm{obs}}-S_c/B}{nR}",
]


def display_equation(eq: str) -> str:
    return "\\begin{equation}\n" + eq + "\n\\end{equation}\n"


def inline_override(text: str) -> str | None:
    if text.startswith("为了刻画弱网环境下安全文件传输过程"):
        return ("为了刻画弱网环境下安全文件传输过程中的端到端性能开销，本文建立统一总时延模型。"
                "设待传输原始文件大小为 $S$，链路带宽为 $B$，往返时延为 $R$，网络丢包率为 $p$。"
                "在给定压缩等级 $l$、分片大小 $f$ 与加密模式 $m$ 的条件下，系统总时延定义为发送端计算开销、链路传输开销、弱网重传开销以及接收端恢复开销之和：")
    if text.startswith("其中， 表示压缩耗时"):
        return ("其中，$T_{\\mathrm{comp}}$ 表示压缩耗时，$T_{\\mathrm{frag}}$ 表示分片管理开销，"
                "$T_{\\mathrm{enc}}$ 表示加密处理时间，$T_{\\mathrm{tx}}$ 表示基础网络传输时间，"
                "$T_{\\mathrm{retx}}$ 表示弱网环境下的期望重传时间，$T_{\\mathrm{rec}}$ 表示接收端解密、验签与数据重组恢复开销。")
    if text.startswith("在压缩阶段"):
        return ("在压缩阶段，ACFE系统根据文件属性与网络状态动态选择压缩等级。设压缩等级集合为 "
                "$L=\\{0,1,2,3\\}$，分别对应不压缩、轻量压缩、中等压缩与强压缩。不同压缩等级对应不同压缩率 $r_l$、单位数据压缩成本 $c_l$ 与固定启动开销 $b_l$。压缩后文件大小表示为：")
    if text.startswith("其中 ，压缩等级越高"):
        return "其中，$0<r_l\\le 1$。压缩等级越高，通常能够获得更低的压缩率，但计算代价随之增加。压缩耗时建模为："
    if text.startswith("压缩完成后"):
        return ("压缩完成后，系统执行动态分片处理。设分片大小为 $f$，从4 KB、16 KB、64 KB、256 KB、1 MB和4 MB中选择。"
                "则压缩后文件被划分为 $n$ 个数据分片。分片数和分片管理开销表示为：")
    if text.startswith("其中 为单个分片平均管理成本"):
        return "其中，$c_f$ 为单个分片平均管理成本。分片大小直接影响后续网络传输特性：较大分片能够减少RTT相关控制开销，但单次丢包后的重传代价更高。"
    if text.startswith("在安全处理阶段"):
        return ("在安全处理阶段，本文采用四种国密配置模式：SM4-CTR、SM4-CBC、SM4-GCM以及SM4-CBC-SM3。"
                "不同模式在安全特性、认证能力及计算开销上存在显著差异。本文将安全等级映射为三级结构，并为每种加密模式赋予对应的安全等级 $q_m$，如表1所示。")
    if text.startswith("设加密模式 对应单位加密成本"):
        return ("设加密模式 $m$ 对应单位加密成本 $e_m$，用户要求的最低安全等级为 $L_{\\mathrm{req}}$。"
                "若某模式的 $q_m<L_{\\mathrm{req}}$，则该策略被视为不可行，直接从候选策略空间中剪枝。加密过程的计算耗时定义为：")
    if text.startswith("其中 为压缩后的文件大小"):
        return "其中，$S_c$ 为压缩后的文件大小。该公式仅考虑数据主体的加密开销，认证标签、填充等附加开销已在传输与重传模型中通过头部参数体现。"
    if text.startswith("设压缩后文件大小为"):
        return "设压缩后文件大小为 $S_c$，分片大小为 $f$，分片数量为 $n$。则正常传输时延 $T_{\\mathrm{tx}}$ 定义为数据传输时间与分片级往返时延开销之和："
    if text.startswith("其中，为链路可用带宽"):
        return "其中，$B$ 为链路可用带宽，$R$ 为往返时延，$\\alpha$ 为RTT折算系数，默认取0.05，用于避免将每个分片均按完整RTT串行计算而过度放大时延。"
    if text.startswith("在丢包率为"):
        return "在丢包率为 $p$ 的独立随机丢包模型下，每个分片丢失后需进行重传。本文采用期望重传模型，期望重传时延 $T_{\\mathrm{retx}}$ 可近似表示为："
    if text.startswith("该公式假设每个分片"):
        return "该公式假设每个分片以概率 $p$ 丢失，并进行一次重传。分片越小，单次重传代价越低，但分片数量 $n$ 增多会使总体重传概率上升；分片越大，单次重传代价越高，但 $n$ 减小。"
    if text.startswith("接收端恢复开销"):
        return "接收端恢复开销 $T_{\\mathrm{rec}}$ 包括分片重组、解密、验签以及最终文件恢复等处理，其建模为单个分片的平均恢复成本 $c_r$ 与分片数量的乘积："
    if text.startswith("其中 为单个分片的平均恢复成本"):
        return "其中，$c_r$ 为单个分片的平均恢复成本，通过接收端基准测试获得，并随加密模式的安全等级变化。默认取值为：Level 1下1.000 ms/分片，Level 2下2.000 ms/分片，Level 3下3.000 ms/分片。"
    if text.startswith("ACFE算法的核心思想"):
        return "ACFE算法的核心思想是将多模块优化转化为统一时延驱动的离散策略搜索问题。候选策略由三元组 $(l,f,m)$ 构成，其中 $l$ 为压缩等级，$f$ 为分片大小，$m$ 为SM4加密模式。"
    if text.startswith("压缩等级候选集合为"):
        return "压缩等级候选集合为 $L$，分片大小候选集合为 $F$，加密模式候选集合为 $M$。完整搜索空间大小为："
    if text.startswith("为满足业务安全需求"):
        return "为满足业务安全需求，ACFE首先执行安全约束剪枝。对于每个候选策略 $(l,f,m)$，若其对应的安全等级 $q_m<L_{\\mathrm{req}}$，则直接将其从候选集合中过滤。"
    if text.startswith("对剪枝后的可行策略集合"):
        return "对剪枝后的可行策略集合，算法依次调用第1章定义的时延模型计算各策略的总时延 $T_{\\mathrm{total}}$。最终选择使总时延最小的策略 $m^{*}$ 作为输出。优化目标可形式化表述为："
    if text.startswith("本文实验采用Python实现"):
        return "本文实验采用Python实现端到端时延仿真模型，所有参数与第1章模型一致。默认实验场景为：文件大小100 MB，链路带宽10 MB/s，往返时延50 ms，丢包率2%，安全需求等级Level 2。"
    if text.startswith("总传输时延"):
        return "总传输时延 $T_{\\mathrm{total}}$、有效吞吐率（原始文件大小/$T_{\\mathrm{total}}$）、重传开销以及策略选择合理性。"
    if text.startswith("固定 MB、 MB/s"):
        return "固定文件大小100 MB、带宽10 MB/s、RTT 50 ms，改变丢包率 $p$ 从0\\%到30\\%。实验结果如图2所示。"
    if text.startswith("大文件场景"):
        return "大文件场景（50 MB至1 GB）：ACFE的时延增长斜率明显低于其他方案。在1 GB文件下，ACFE相比FCST降低了约52\\%的传输时间，主要得益于强压缩（$r_l=0.45$）大幅减少传输数据量，同时大分片（4 MB）减少了分片管理与RTT开销。"
    if text.startswith("随着安全等级从 Level 1"):
        return "随着安全等级从Level 1提升至Level 3，ACFE总时延略有增加，但在Level 3下仍显著优于固定配置方案。这得益于安全约束剪枝机制：系统仅在满足 $q_m\\ge L_{\\mathrm{req}}$ 的子空间中搜索最优策略。"
    if text.startswith("为验证传输模型中两个关键参数"):
        return "为验证传输模型中两个关键参数 $\\alpha$ 与 $c_r$ 的取值合理性，本节在典型网络与硬件环境下进行了标定实验。"
    if text.startswith("实验环境：硬件平台"):
        return "实验环境：硬件平台为Intel i5-14600KF (3.50 GHz)、32 GB DDR5 RAM、Windows 11系统。网络仿真参数为带宽10 MB/s，RTT分别设为50 ms与100 ms。分片设置采用64 KB和256 KB至1 MB，流水线深度为10。"
    if text.startswith("反映流水线传输"):
        return "$\\alpha$ 反映流水线传输中每个分片分摊的协议开销比例，其工程近似值约为0.05。为验证该常数近似的合理性，我们变化分片数量（15至60），测量传输总时延 $T_{\\mathrm{obs}}$，并计算等效系数："
    if text.startswith("其中 为协议开销"):
        return "其中，$T_{\\mathrm{obs}}-S_c/B$ 为协议开销（总时延减去纯带宽串行传输时间）。"
    if text.startswith("实验结果如图 7 所示"):
        return "实验结果表明，在典型大分片场景下，$\\alpha$ 均值分别为0.0416（RTT=50 ms）与0.0505（RTT=100 ms），均与模型默认值0.05高度吻合。$\\alpha$ 对RTT变化不敏感，随 $n$ 增大呈现小幅波动。"
    if text.startswith("表示接收端对单个分片"):
        return "$c_r$ 表示接收端对单个分片进行解密、验签及重组所需的平均时间，其取值主要取决于安全等级对应的加密算法复杂度。"
    if text.startswith("Level 1"):
        return "Level 1（SM4-CTR）：实测0.955 ms/分片，默认值1.000 ms/分片，偏差4.5\\%；"
    if text.startswith("Level 2"):
        return "Level 2（SM4-GCM）：实测1.906 ms/分片，默认值2.000 ms/分片，偏差4.7\\%；"
    if text.startswith("Level 3"):
        return "Level 3（SM4-CBC-SM3）：实测2.862 ms/分片，默认值3.000 ms/分片，偏差4.6\\%。"
    if text.startswith("三个安全等级的"):
        return "三个安全等级的 $c_r$ 比例约为1:2:3，与各加密模式的计算复杂度一致。此外，$c_r$ 随分片大小变化微弱，可近似视为仅与安全等级相关的常数。"
    if text.startswith("= 0.05在"):
        return "$\\alpha=0.05$ 在 $n\\ge 20$ 的典型场景下与实测均值（0.0416至0.0505）高度吻合，且对RTT变化不敏感，可作为协议层常数使用。"
    if text.startswith("的实测值与默认值偏差"):
        return "$c_r$ 的实测值与默认值偏差小于5\\%，比例关系1:2:3符合加密算法复杂度排序，验证了默认值的合理性。"
    return None


def paragraph_to_latex(text: str) -> str:
    override = inline_override(text)
    if override is not None:
        return override + "\n\n"
    return tex_escape(text) + "\n\n"


def table_latex(rows: list[list[str]], caption: str, table_no: int) -> str:
    n = len(rows[0])
    env = "table*" if table_no in {1, 4} else "table"
    width = r"\textwidth" if env == "table*" else r"\linewidth"
    if n == 3:
        spec = r"lXX"
    elif n == 4 and table_no == 1:
        spec = r"p{0.13\textwidth}p{0.16\textwidth}XX"
    elif n == 4:
        spec = r"lccc"
    elif n == 6:
        spec = r"p{0.13\textwidth}p{0.08\textwidth}p{0.08\textwidth}p{0.10\textwidth}p{0.11\textwidth}X"
    else:
        spec = "X" * n

    out = [f"\\begin{{{env}}}[!t]\n\\centering\n\\caption{{{tex_escape(caption)}}}\n\\small\n"]
    out.append(f"\\begin{{tabularx}}{{{width}}}{{{spec}}}\n\\toprule\n")
    for i, row in enumerate(rows):
        out.append(" & ".join(tex_escape(c) for c in row) + r" \\" + "\n")
        out.append("\\midrule\n" if i == 0 else "")
    out.append("\\bottomrule\n\\end{tabularx}\n")
    out.append(f"\\end{{{env}}}\n\n")
    return "".join(out)


def figure_latex(path: str, caption: str, fig_no: int) -> str:
    wide = fig_no >= 5
    env = "figure*" if wide else "figure"
    width = r"0.78\textwidth" if wide else r"0.96\linewidth"
    return (
        f"\\begin{{{env}}}[!t]\n"
        "\\centering\n"
        f"\\includegraphics[width={width}]{{{path}}}\n"
        f"\\caption{{{tex_escape(caption)}}}\n"
        f"\\end{{{env}}}\n\n"
    )


def build_body(figures: dict[str, str], tables: list[list[list[str]]]) -> str:
    with zipfile.ZipFile(DOCX) as z:
        document = etree.fromstring(z.read("word/document.xml"))
        body = document.find("w:body", NS)

    out: list[str] = []
    fig_no = 0
    table_no = 0
    eq_no = 0
    in_refs = False
    refs: list[str] = []
    skip_caption = False
    seen_subsections: set[str] = set()

    children = list(body)
    i = 15
    while i < len(children):
        el = children[i]
        if el.tag.endswith("}tbl"):
            table_no += 1
            out.append(table_latex(tables[table_no - 1], TABLE_CAPTIONS[table_no - 1], table_no))
            i += 1
            continue

        if not el.tag.endswith("}p"):
            i += 1
            continue

        text = paragraph_text(el)
        style = paragraph_style(el)
        embed = picture_embed(el)

        if skip_caption:
            skip_caption = False
            i += 1
            continue

        if embed and embed in figures:
            fig_no += 1
            out.append(figure_latex(figures[embed], FIGURE_CAPTIONS[fig_no - 1], fig_no))
            if i + 1 < len(children) and paragraph_text(children[i + 1]).startswith("图"):
                skip_caption = True
            i += 1
            continue

        if not text:
            # Empty display-math paragraphs in the DOCX correspond to the model equations.
            math_count = len(el.xpath(".//m:oMath|.//m:oMathPara", namespaces=NS))
            if math_count and eq_no < len(DISPLAY_EQUATIONS):
                out.append(display_equation(DISPLAY_EQUATIONS[eq_no]))
                eq_no += 1
            i += 1
            continue

        if text.startswith("参考文献"):
            in_refs = True
            i += 1
            continue

        if in_refs:
            if text.startswith("作者简介"):
                break
            else:
                refs.append(re.sub(r"^\[\d+\]\s*", "", text))
                i += 1
                continue

        if text.startswith("作者简介"):
            break

        if style == "2":
            out.append(f"\\section*{{{tex_escape(text)}}}\n")
        elif style == "3":
            if text in seen_subsections:
                i += 1
                continue
            seen_subsections.add(text)
            out.append(f"\\subsection*{{{tex_escape(text)}}}\n")
            if text.startswith("6.1"):
                # The DOCX stores this formula in a way that is not exposed as visible text.
                pass
        elif text.startswith("表") and i + 1 < len(children) and children[i + 1].tag.endswith("}tbl"):
            pass
        else:
            out.append(paragraph_to_latex(text))
            if text.startswith("反映流水线传输") and eq_no < len(DISPLAY_EQUATIONS):
                out.append(display_equation(DISPLAY_EQUATIONS[-1]))

        i += 1

    if refs:
        out.append("\\begin{thebibliography}{99}\n\\setlength{\\itemsep}{0pt}\n")
        for idx, ref in enumerate(refs, 1):
            out.append(f"\\bibitem{{ref{idx}}} {tex_escape(ref)}\n")
        out.append("\\end{thebibliography}\n\n")

    out.append("\\section*{作者简介}\n姓名（出生年-），性别，学位，单位职称，主要研究方向。\n")
    return "".join(out)


def preamble(front: dict[str, str]) -> str:
    return rf"""\documentclass[UTF8,fontset=windows,twocolumn,10pt]{{ctexart}}
\usepackage[a4paper,top=2.4cm,bottom=2.4cm,left=2.0cm,right=2.0cm,columnsep=0.72cm]{{geometry}}
\usepackage{{fontspec}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs,tabularx,array}}
\usepackage{{caption}}
\usepackage{{stfloats}}
\usepackage{{balance}}
\setmainfont{{Times New Roman}}
\setCJKmainfont{{SimSun}}
\captionsetup[figure]{{font=small,labelsep=quad}}
\captionsetup[table]{{font=small,labelsep=quad,position=top}}
\renewcommand{{\figurename}}{{图}}
\renewcommand{{\tablename}}{{表}}
\setlength{{\parindent}}{{2em}}
\setlength{{\parskip}}{{0pt}}
\linespread{{1.05}}
\pagestyle{{plain}}
\begin{{document}}
\twocolumn[{{
\begin{{center}}
{{\zihao{{3}}\heiti {front["title_cn"]}\par}}
\vspace{{0.5em}}
{{\zihao{{5}} {front["authors_cn"]}\par}}
{{\zihao{{5}} {front["aff_cn"]}\par}}
\vspace{{0.5em}}
\begin{{minipage}}{{0.94\textwidth}}
{{\zihao{{5}}\heiti 摘\quad 要：}}{{\zihao{{5}} {front["abstract_cn"]}\par}}
{{\zihao{{5}}\heiti 关键词：}}{{\zihao{{5}} {front["keywords_cn"]}\par}}
{{\zihao{{5}} 中图分类号：TP393\quad 文献标志码：A\quad doi: 待补充\par}}
{{\zihao{{5}} 通信作者：待补充，邮箱：待补充\par}}
{{\zihao{{5}} 基金项目：待补充\par}}
\vspace{{0.6em}}
\begin{{center}}{{\zihao{{3}}\bfseries {front["title_en"]}\par}}\end{{center}}
\begin{{center}}{{\zihao{{5}} {front["authors_en"]}\par}}\end{{center}}
\begin{{center}}{{\zihao{{5}} {front["aff_en"]}\par}}\end{{center}}
{{\zihao{{5}}\bfseries Abstract: }}{{\zihao{{5}} {front["abstract_en"]}\par}}
{{\zihao{{5}}\bfseries Keywords: }}{{\zihao{{5}} {front["keywords_en"]}\par}}
\end{{minipage}}
\vspace{{1.0em}}
\end{{center}}
}}]
"""


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    figures = extract_figures()
    doc = Document(str(DOCX))
    tables = [table_rows(t) for t in doc.tables]
    front = {
        "title_cn": tex_escape(doc.paragraphs[0].text),
        "authors_cn": tex_escape(doc.paragraphs[1].text),
        "aff_cn": tex_escape(doc.paragraphs[2].text),
        "abstract_cn": tex_escape(doc.paragraphs[3].text.replace("摘  要：", "")),
        "keywords_cn": tex_escape(doc.paragraphs[4].text.replace("关键词：", "")),
        "title_en": tex_escape(doc.paragraphs[10].text),
        "authors_en": tex_escape(doc.paragraphs[11].text),
        "aff_en": tex_escape(doc.paragraphs[12].text),
        "abstract_en": tex_escape(doc.paragraphs[13].text.replace("Abstract:", "").strip()),
        "keywords_en": tex_escape(doc.paragraphs[14].text.replace("Keywords:", "").strip()),
    }
    tex = preamble(front) + build_body(figures, tables) + "\\balance\n\\end{document}\n"
    TEX.write_text(tex, encoding="utf-8")
    print(TEX)


if __name__ == "__main__":
    main()
