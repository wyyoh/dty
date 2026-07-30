"""Render monochrome Chinese journal figures and matching SVG sources."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "route_b" / "experiments_protocol_final"
NET = ROOT / "results" / "real_protocol" / "network"
FULLSTACK = ROOT / "results" / "real_protocol" / "acfe_full_stack_final"
CAL = ROOT / "results" / "route_b" / "calibration_protocol_final"
OUT = ROOT / "work" / "complete_revision_figures"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{name}.png"
    svg = OUT / f"{name}.svg"
    fig.savefig(png, dpi=360, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png


def framed(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    ax.tick_params(direction="in", width=0.6, length=3)
    ax.grid(axis="y", color="0.82", linewidth=0.45, linestyle=":")


def bar_figure(data, labels, ylabel, name, hatches=None):
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    x = np.arange(len(data))
    bars = ax.bar(x, data, color="white", edgecolor="black", linewidth=0.7)
    for index, bar in enumerate(bars):
        bar.set_hatch((hatches or ["", "//", "xx", "..", "++", "\\", "oo"])[index % 7])
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.6, len(data) - 0.4)
    framed(ax)
    fig.tight_layout()
    return save(fig, name)


def main() -> dict[str, Path]:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    })
    outputs: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.1)
    ax.axis("off")
    labels = [
        (0.1, "输入\nS、B、R、p及安全需求"),
        (2.1, "安全能力与\n交付概率剪枝"),
        (4.1, "枚举\n(c, f, m)"),
        (6.1, "应用层整片重试\n时延计算"),
        (8.1, "输出最小\n可行时延"),
    ]
    for x, label in labels:
        ax.add_patch(plt.Rectangle((x, 0.55), 1.7, 0.9, facecolor="white", edgecolor="black", linewidth=0.8))
        ax.text(x + 0.85, 1.0, label, ha="center", va="center")
    for x in (1.8, 3.8, 5.8, 7.8):
        ax.annotate("", xy=(x + 0.3, 1.0), xytext=(x, 1.0), arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.text(5.0, 0.18, "压缩 → 分片 → 逐片保护 → 传输 → 认证与恢复", ha="center")
    outputs["flow"] = save(fig, "workflow")

    calibration = json.loads((CAL / "calibration_profiles.json").read_text(encoding="utf-8"))
    profiles = calibration["crypto_profiles"]
    modes = list(profiles)
    labels = ["CTR", "CBC", "CBC-HMAC", "GCM", "TLS解析"]
    x = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.bar(x - 0.18, [profiles[m]["encryption_cost_per_MB"] for m in modes], 0.36,
           label="加密", color="white", edgecolor="black", hatch="//", linewidth=0.7)
    ax.bar(x + 0.18, [profiles[m]["decryption_cost_per_MB"] for m in modes], 0.36,
           label="解密/认证", color="0.72", edgecolor="black", hatch="..", linewidth=0.7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("单位成本/(s/MiB)")
    ax.legend(frameon=True, edgecolor="black")
    framed(ax)
    outputs["calibration"] = save(fig, "calibration_costs")

    baseline = rows(EXP / "baseline_comparison.csv")
    display = {"FixedProfile": "FCST", "HeldOutBestStatic": "训练集静态", "Sequential-CFE": "顺序CFE", "ACFE": "ACFE"}
    outputs["baseline"] = bar_figure(
        [float(r["total_time_seconds"]) for r in baseline],
        [display[r["method"]] for r in baseline], "端到端时延/s", "baseline_comparison")

    sweep = rows(EXP / "network_sweeps.csv")
    styles = {
        "FixedProfile": ("-", "o"), "HeldOutBestStatic": ("--", "s"),
        "Sequential-CFE": ("-.", "^"), "ACFE": (":", "D"),
    }
    for variable, key, xlabel, logx, logy in (
        ("loss_rate", "loss", "网络包丢失率/%", False, False),
        ("file_size_mb", "size", "原始文件大小/MiB", True, True),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 3.1))
        for method in styles:
            selected = sorted(
                (r for r in sweep if r["sweep_variable"] == variable and r["method"] == method),
                key=lambda r: float(r["sweep_value"]),
            )
            xs, ys = [], []
            for r in selected:
                xs.append(float(r["sweep_value"]) * (100 if variable == "loss_rate" else 1))
                feasible = r.get("operational_compliant", "True").lower() == "true"
                ys.append(float(r["total_time_seconds"]) if feasible else math.nan)
            line, marker = styles[method]
            ax.plot(xs, ys, linestyle=line, marker=marker, color="black", linewidth=0.9,
                    markersize=3.5, markerfacecolor="white", label=display[method])
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("端到端时延/s")
        ax.legend(frameon=True, edgecolor="black", ncol=2)
        framed(ax)
        outputs[key] = save(fig, f"sweep_{variable}")

    security = rows(EXP / "security_requirements.csv")
    outputs["security"] = bar_figure(
        [float(r["total_time_seconds"]) for r in security],
        [r["security_requirement"] for r in security], "端到端时延/s", "security_requirements")
    ablation = rows(EXP / "ablation_7.csv")
    outputs["ablation"] = bar_figure(
        [float(r["total_time_seconds"]) for r in ablation],
        [r["ablation"] for r in ablation], "端到端时延/s", "ablation_7")

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), constrained_layout=True)
    for ax, filename, title in zip(
        axes, ("sensitivity_local_81.csv", "sensitivity_stress_81.csv"),
        ("(a) 局部网格", "(b) 压力网格"),
    ):
        data = rows(EXP / filename)
        depths = sorted({float(r["effective_pipeline_depth"]) for r in data})
        mus = sorted({float(r["mu_seconds_per_fragment"]) for r in data})
        grid = np.array([[next(float(r["total_time_seconds"]) for r in data
                               if float(r["effective_pipeline_depth"]) == d
                               and float(r["mu_seconds_per_fragment"]) == mu)
                          for d in depths] for mu in mus])
        image = ax.imshow(grid, aspect="auto", origin="lower", cmap="Greys")
        ax.set_xticks(range(len(depths)), [f"{d:g}" for d in depths], rotation=45)
        ax.set_yticks(range(len(mus)), [f"{mu*1e6:g}" for mu in mus])
        ax.set_xlabel("有效流水线深度")
        ax.set_ylabel("恢复成本/(μs/片)")
        ax.set_title(title, fontsize=7.5)
        fig.colorbar(image, ax=ax, shrink=0.78, label="时延/s")
        framed(ax)
    outputs["sensitivity"] = save(fig, "sensitivity_combined")

    deff = rows(NET / "deff_summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for protocol, label, line, marker in (
        ("tcp_tls13", "TCP/TLS", "-", "o"),
        ("quic_v1_tls13", "QUIC", "--", "s"),
    ):
        data = sorted((r for r in deff if r["protocol"] == protocol), key=lambda r: int(r["offered_window"]))
        ax.errorbar([int(r["offered_window"]) for r in data],
                    [float(r["goodput_mbps_median"]) for r in data],
                    yerr=[float(r["goodput_mbps_stdev"]) for r in data],
                    color="black", linestyle=line, marker=marker, markerfacecolor="white",
                    linewidth=0.9, markersize=3.5, capsize=2, label=label)
    ax.axvline(4, color="black", linewidth=0.7, linestyle=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("应用层窗口/片")
    ax.set_ylabel("有效吞吐率/(Mbit/s)")
    ax.legend(frameon=True, edgecolor="black")
    framed(ax)
    outputs["deff"] = save(fig, "deff_protocol_calibration")

    fullstack = rows(FULLSTACK / "summary.csv")
    input_names = list(dict.fromkeys(row["input_name"] for row in fullstack))
    protocol_specs = (("tcp_tls13", "TCP/TLS"), ("quic_v1_tls13", "QUIC"))
    method_specs = {
        "FixedProfile": ("FCST", "-", "o"),
        "HeldOutBestStatic": ("训练集静态", "--", "s"),
        "Sequential-CFE": ("顺序CFE", "-.", "^"),
        "ACFE": ("ACFE", ":", "D"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), sharex=True)
    for row_index, input_name in enumerate(input_names):
        for col_index, (protocol, protocol_label) in enumerate(protocol_specs):
            ax = axes[row_index, col_index]
            for method, (method_label, line, marker) in method_specs.items():
                data = sorted(
                    (row for row in fullstack
                     if row["input_name"] == input_name
                     and row["protocol"] == protocol
                     and row["method"] == method),
                    key=lambda row: float(row["loss_percent"]),
                )
                xs = [float(row["loss_percent"]) for row in data]
                ys = [float(row["decision_inclusive_total_seconds_median"]) for row in data]
                low = [float(row["decision_inclusive_total_seconds_median_ci95_low"]) for row in data]
                high = [float(row["decision_inclusive_total_seconds_median_ci95_high"]) for row in data]
                ax.errorbar(
                    xs, ys,
                    yerr=[[y - lo for y, lo in zip(ys, low)], [hi - y for y, hi in zip(ys, high)]],
                    color="black", linestyle=line, marker=marker, markerfacecolor="white",
                    linewidth=0.8, markersize=3.2, capsize=1.8, label=method_label,
                )
            file_label = "合成二进制" if input_name.endswith(".bin") else "Office文档"
            ax.set_title(f"({chr(97 + row_index * 2 + col_index)}) {file_label}—{protocol_label}", fontsize=7.5)
            ax.set_xticks([0, 2, 10])
            ax.set_xlabel("网络包丢失率/%")
            ax.set_ylabel("含决策端到端时延/s")
            framed(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, edgecolor="black")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    outputs["fullstack"] = save(fig, "fullstack_validation")

    pooled = rows(NET / "baseline_pooled_failure_aware.csv")
    for dimension, key, xlabel in (("loss", "protocol_loss", "网络包丢失率/%"), ("size", "protocol_size", "文件大小/MiB")):
        fig, ax = plt.subplots(figsize=(6.5, 3.0))
        for protocol, label, line, marker in (
            ("tcp_tls13", "TCP/TLS", "-", "o"),
            ("quic_v1_tls13", "QUIC", "--", "s"),
        ):
            data = [r for r in pooled if r["protocol"] == protocol]
            if dimension == "loss":
                data = [r for r in data if int(r["file_size_bytes"]) == 1024**2]
                data.sort(key=lambda r: int(r["loss_percent"]))
                xs = [int(r["loss_percent"]) for r in data]
            else:
                data = [r for r in data if int(r["loss_percent"]) == 2]
                data.sort(key=lambda r: int(r["file_size_bytes"]))
                xs = [int(r["file_size_bytes"]) / 1024**2 for r in data]
            ax.plot(xs, [float(r["km_rmst_seconds"]) for r in data], color="black",
                    linestyle=line, marker=marker, markerfacecolor="white", linewidth=0.9,
                    markersize=3.5, label=label)
        if dimension == "size":
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("180 s限制平均完成时间/s")
        ax.legend(frameon=True, edgecolor="black")
        framed(ax)
        outputs[key] = save(fig, key)

    return outputs


if __name__ == "__main__":
    print(json.dumps({key: str(value) for key, value in main().items()}, ensure_ascii=False, indent=2))
