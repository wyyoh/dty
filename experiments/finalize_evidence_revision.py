from __future__ import annotations

import csv
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\yy257\Documents\Codex\2026-07-09\new-chat\outputs\弱网环境下的压缩-分片-加密协同优化方法_修订稿.docx")
OUTDIR = ROOT / "output" / "投稿修回稿"
OUT = OUTDIR / "弱网环境下的压缩-分片-加密协同优化方法_证据一致修回稿.docx"
FIG8 = OUTDIR / "figure8_ablation_verified.png"
FIG9 = OUTDIR / "figure9_sensitivity_verified.png"


def load_csv(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def font(size, bold=False):
    p = Path(r"C:\Windows\Fonts\simhei.ttf" if bold else r"C:\Windows\Fonts\simsun.ttc")
    return ImageFont.truetype(str(p), size)


def draw_charts(ablation, sensitivity):
    labels = [r["scheme_name"].replace("Compression", "C").replace("Fragmentation", "F").replace("Encryption", "E") for r in ablation]
    vals = [float(r["total_time"]) for r in ablation]
    im = Image.new("RGB", (1800, 1050), "white"); d = ImageDraw.Draw(im)
    left, top, right, bottom = 170, 150, 1680, 830
    d.text((580, 45), "7组消融实验总时延对比", font=font(44, True), fill="#222222")
    d.line((left, top, left, bottom), fill="#444444", width=3); d.line((left, bottom, right, bottom), fill="#444444", width=3)
    ymax = 15.0
    for tick in range(0, 16, 3):
        y = bottom - tick / ymax * (bottom-top); d.line((left, y, right, y), fill="#dddddd")
        d.text((95, y-15), str(tick), font=font(25), fill="#555555")
    slot=(right-left)/len(vals)
    for i,(lab,val) in enumerate(zip(labels,vals)):
        x=left+slot*(i+.5); y=bottom-val/ymax*(bottom-top)
        color="#999999" if i<3 else ("#4472c4" if i<6 else "#c9423a")
        d.rounded_rectangle((x-55,y,x+55,bottom), radius=8, fill=color)
        d.text((x-45,y-38),f"{val:.2f}",font=font(23),fill="#222222")
        bbox=d.textbbox((0,0),lab,font=font(24)); d.text((x-(bbox[2]-bbox[0])/2,bottom+22),lab,font=font(24),fill="#222222")
    d.text((35,430),"总时延 (s)",font=font(27),fill="#333333")
    im.save(FIG8)

    alphas=sorted({float(r["alpha"]) for r in sensitivity}); mus=sorted({float(r["mu_ms"]) for r in sensitivity})
    lookup={(float(r["alpha"]),float(r["mu_ms"])):float(r["reduction_percent"]) for r in sensitivity}
    lo=min(lookup.values()); hi=max(lookup.values())
    im=Image.new("RGB",(1800,1200),"white"); d=ImageDraw.Draw(im); cell=92; x0=250; y0=170
    d.text((420,45),"α–μ参数敏感性：ACFE相对FCST时延降低百分比",font=font(40,True),fill="#222222")
    for j,mu in enumerate(mus):
        for i,a in enumerate(alphas):
            v=lookup[(a,mu)]; t=(v-lo)/(hi-lo); color=(int(232-195*t),int(242-140*t),int(252-75*t))
            x=x0+i*cell; y=y0+j*cell; d.rectangle((x,y,x+cell,y+cell),fill=color,outline="white",width=2)
            d.text((x+17,y+31),f"{v:.1f}",font=font(20,True),fill="white" if t>.55 else "#223344")
    for i,a in enumerate(alphas): d.text((x0+i*cell+15,y0-45),f"{a:.2f}",font=font(23),fill="#333333")
    for j,mu in enumerate(mus): d.text((x0-75,y0+j*cell+31),f"{mu:.1f}",font=font(23),fill="#333333")
    d.text((x0+360,y0-95),"α",font=font(27),fill="#333333"); d.text((75,y0+380),"μ (ms)",font=font(27),fill="#333333")
    d.text((250,1050),f"81组确定性模型仿真；降幅范围 {lo:.1f}%–{hi:.1f}%；所有组合的最优策略均为 c=3、f=4 MB、SM4-CBC。",font=font(25),fill="#333333")
    im.save(FIG9)


def setp(p, text):
    p.clear(); p.add_run(text)


def findp(doc, needle):
    return next(p for p in doc.paragraphs if needle in p.text)


def replace_picture_before(doc, caption_needle, image, width):
    cap=findp(doc,caption_needle); body=doc._body._element; idx=list(body).index(cap._p)
    for el in reversed(list(body)[:idx]):
        if el.tag.endswith("}p") and (el.xpath('.//w:drawing') or el.xpath('.//w:pict')):
            p=next(p for p in doc.paragraphs if p._p is el); p.clear(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(image),width=Inches(width)); return


def main():
    OUTDIR.mkdir(parents=True,exist_ok=True)
    ab=load_csv("ablation_results.csv"); se=load_csv("sensitivity_analysis.csv"); draw_charts(ab,se)
    shutil.copy2(SOURCE,OUT); doc=Document(OUT)
    # Evidence labels and unsupported calibration claims.
    setp(findp(doc,"本文通过预实验统计确定参数"),
         "本文实验属于确定性解析模型仿真。RTT折算系数α用于描述流水线条件下每片RTT贡献，默认取α=0.05；接收恢复成本μ在当前可复现程序中默认取0.02 ms/片。二者均为模型参数，而非本研究新测得的硬件统计量。由于缺少独立的原始基准测量记录，本文不报告均值、标准差或置信区间，并在§5.5通过81组网格搜索检验参数变化对结论的影响。")
    setp(findp(doc,"为验证参数设置的合理性"),
         "为检验模型结论对参数设定的依赖，本文保留统一的文件规模、带宽、RTT、丢包率和安全约束，仅改变α与μ并重新执行完整策略搜索。该分析用于验证模型内部稳健性，不等同于真实协议栈或硬件平台的外部有效性验证。")
    setp(findp(doc,"Level 1 下μ取1.0 ms/分片"),
         "接收端恢复开销以Trecv=nμ建模。当前可复现程序默认μ=0.02 ms/片；该值仅作为确定性模型参数，不按安全等级赋予未经测量的统计差异。考虑到平台、实现和验证流程会改变μ，§5.5进一步在1.0–5.0 ms/片范围内进行压力敏感性分析。")
    setp(findp(doc,"Level 2采用SM4-CBC替代 CTR后引入完整性保护"),
         "安全等级变化主要体现为候选加密模式及其模型成本变化。需要强调，SM4-CBC本身仅提供机密性，不提供完整性或认证；若业务要求完整性，应组合独立MAC/摘要校验，或选择GCM等认证加密模式。本文Level 2默认仿真采用SM4-CBC，因此不得将其表述为CBC本身引入完整性保护。")
    # Verified ablation result: no invented three-way marginal benefit.
    setp(findp(doc,"在默认场景下，ACFE的总时延为6.37 s"),
         "在默认100 MB模型场景下，7组消融均由同一优化器实际执行并写入原始CSV。ACFE总时延为6.371 s；三个单模块方案分别为8.865、9.379和14.096 s。两两协同中，压缩+分片为6.371 s，分片+加密为9.379 s，压缩+加密为8.865 s。由于Level 2下ACFE与压缩+分片方案均选择SM4-CBC，二者时延相同；因此本实验支持压缩与分片协同的显著贡献，但不能据此声称默认场景存在额外的三因素交互增益。")
    for p in doc.paragraphs:
        if "进一步计算阶梯增益可知" in p.text:
            setp(p,"阶梯比较显示：从最佳单模块方案（仅压缩，8.865 s）到最佳两两协同方案（压缩+分片，6.371 s），模型时延降低28.1%；从该两两协同方案到ACFE的增量为0。该零增量反映了默认Level 2约束下加密模式选择退化为固定SM4-CBC，而非证明加密维度始终无用；其边际价值需要在更高安全等级、多维安全约束或不同加密成本条件下另行验证。")
    setp(findp(doc,"为检验α和μ取值偏差对结论的影响"),
         "为检验α和μ取值偏差对结论的影响，在默认网络场景下设置α∈[0.02,0.10]、步长0.01，μ∈[1.0,5.0] ms、步长0.5 ms，共81组组合。每组均重新枚举96个候选策略（其中72个满足Level 2约束），并记录ACFE与使用同一α、μ的FCST时延、降幅及最优策略。完整逐行结果见随稿CSV。")
    setp(findp(doc,"在全部81组参数组合下"),
         "81组模型仿真中，ACFE相对FCST的时延降低范围为52.5%–73.4%，全部为正。所有组合的最优策略均保持c*=3、f*=4 MB、m*=SM4-CBC，未发生边沿调整。该结果仅说明在给定候选空间和解析成本函数下，策略对α、μ压力变化稳定；由于μ增大会显著放大FCST大量小分片的恢复成本，降幅随μ和α上升而扩大，不能外推为真实网络中的同等收益。")
    # Update ablation table by identifying its method column.
    amap={r["scheme_name"]:r for r in ab}; zh={"仅压缩":"Only-Compression","仅分片":"Only-Fragmentation","仅加密":"Only-Encryption","压缩+分片":"Compression+Fragmentation","分片+加密":"Fragmentation+Encryption","压缩+加密":"Compression+Encryption","ACFE":"ACFE"}
    for table in doc.tables:
        if any("两两协同" in c.text for row in table.rows for c in row.cells):
            for row in table.rows[1:]:
                key=zh.get(row.cells[0].text.strip())
                if key and key in amap:
                    r=amap[key]; row.cells[2].text=f'{float(r["total_time"]):.3f}'; row.cells[3].text=f'{float(r["throughput"]):.3f}'; row.cells[4].text=f'{float(r["retransmission_overhead"]):.3f}'
    replace_picture_before(doc,"图8",FIG8,3.3); replace_picture_before(doc,"图9",FIG9,3.2)
    # First-definition fix in Chinese abstract.
    abstract=findp(doc,"摘  要：")
    txt=abstract.text.replace("实验结果表明", "确定性模型仿真结果表明")
    txt=txt.replace("高RTT", "高往返时延（Round-Trip Time, RTT）")
    setp(abstract,txt)
    english=findp(doc,"Abstract:")
    setp(english,english.text.replace("Experimental results show", "Deterministic model simulations show"))
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__": main()
