"""Plotting utilities for paper figures.

All figures are generated with matplotlib only and saved at 300 dpi. Labels are
kept in English to avoid font issues in paper-generation environments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from .utils import FIGURE_RESULTS_DIR, RESULTS_DIR


SCHEME_ORDER = [
    "ACFE",
    "FCST",
    "TTT",
    "QST",
]

PAPER_STYLE = {
    "ACFE": {"marker": "o", "linestyle": "-", "linewidth": 2.4},
    "FCST": {"marker": "s", "linestyle": "--", "linewidth": 1.8},
    "TTT": {"marker": "^", "linestyle": "-.", "linewidth": 1.8},
    "QST": {"marker": "D", "linestyle": ":", "linewidth": 2.0},
    "Only-Compression": {"marker": "v", "linestyle": "--", "linewidth": 1.6},
    "Only-Fragmentation": {"marker": "P", "linestyle": "-.", "linewidth": 1.6},
    "Only-Encryption": {"marker": "X", "linestyle": ":", "linewidth": 1.6},
}


def _prepare_matplotlib():
    """Import and configure matplotlib for publication-style figures."""

    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 120,
        }
    )
    return plt


def _read_results_csv(csv_name: str) -> pd.DataFrame:
    """Read a CSV file from the results directory."""

    csv_path = RESULTS_DIR / csv_name
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing result CSV: {csv_path}")
    return pd.read_csv(csv_path)


def _save_figure(output_name: str) -> Path:
    """Return the output path for a figure and ensure the figure directory exists."""

    FIGURE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURE_RESULTS_DIR / output_name


def _ordered_schemes(dataframe: pd.DataFrame, schemes: Sequence[str] | None = None) -> list[str]:
    """Return schemes in a stable paper-friendly order."""

    available = set(dataframe["scheme_name"].dropna().unique())
    requested = list(schemes or SCHEME_ORDER)
    ordered = [scheme for scheme in requested if scheme in available]
    ordered.extend(sorted(available - set(ordered)))
    return ordered


def _plot_line_dataframe(
    dataframe: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    output_name: str,
    title: str,
    x_label: str,
    y_label: str,
    schemes: Sequence[str] | None = None,
    x_tick_labels: dict[float, str] | None = None,
    yerr_column: str | None = None,
) -> Path:
    """Draw a multi-scheme line chart from a results DataFrame."""

    plt = _prepare_matplotlib()
    output_path = _save_figure(output_name)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for scheme_name in _ordered_schemes(dataframe, schemes):
        scheme_data = dataframe[dataframe["scheme_name"] == scheme_name].sort_values(x_column)
        if scheme_data.empty:
            continue
        style = PAPER_STYLE.get(scheme_name, {})
        if yerr_column and yerr_column in scheme_data.columns:
            ax.errorbar(
                scheme_data[x_column],
                scheme_data[y_column],
                yerr=scheme_data[yerr_column],
                label=scheme_name,
                markersize=4.5,
                capsize=2,
                elinewidth=0.6,
                alpha=0.95,
                **style,
            )
        else:
            ax.plot(
                scheme_data[x_column],
                scheme_data[y_column],
                label=scheme_name,
                markersize=4.5,
                **style,
            )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(ncol=2, frameon=True)

    if x_tick_labels:
        ticks = sorted(x_tick_labels)
        ax.set_xticks(ticks)
        ax.set_xticklabels([x_tick_labels[tick] for tick in ticks])
        if len(ticks) > 8:
            ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def _preferred_column(dataframe: pd.DataFrame, preferred: str, fallback: str) -> str:
    """Return preferred column if present, otherwise fallback."""

    return preferred if preferred in dataframe.columns else fallback


def _plot_bar_dataframe(
    dataframe: pd.DataFrame,
    *,
    schemes: Sequence[str],
    output_name: str,
    title: str,
    x_label: str,
    y_label: str,
) -> Path:
    """Draw a bar chart from a results DataFrame."""

    plt = _prepare_matplotlib()
    output_path = _save_figure(output_name)

    ordered = [scheme for scheme in schemes if scheme in set(dataframe["scheme_name"])]
    plot_data = dataframe.set_index("scheme_name").loc[ordered].reset_index()

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.bar(plot_data["scheme_name"], plot_data["total_time"], width=0.58)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_line_chart(
    *,
    records: Sequence[dict],
    x_key: str,
    y_key: str,
    series_key: str,
    output_path: str | Path,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    """Draw a line chart from flat experiment records.

    This generic helper is kept for compatibility with earlier experiment
    scripts. New paper figures should use the named functions below.
    """

    dataframe = pd.DataFrame(records).rename(
        columns={series_key: "scheme_name", x_key: "__x__", y_key: "__y__"}
    )
    output_path = Path(output_path)
    _plot_line_dataframe(
        dataframe,
        x_column="__x__",
        y_column="__y__",
        output_name=output_path.name,
        title=title,
        x_label=x_label,
        y_label=y_label,
    )


def plot_bar_chart(
    *,
    records: Sequence[dict],
    category_key: str,
    value_key: str,
    output_path: str | Path,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    """Draw a bar chart for single-axis comparisons."""

    dataframe = pd.DataFrame(records).rename(
        columns={category_key: "scheme_name", value_key: "total_time"}
    )
    output_path = Path(output_path)
    _plot_bar_dataframe(
        dataframe,
        schemes=list(dataframe["scheme_name"]),
        output_name=output_path.name,
        title=title,
        x_label=x_label,
        y_label=y_label,
    )


def plot_loss_vs_time() -> Path:
    """Generate figure_loss_vs_time.png from loss_experiment.csv."""

    dataframe = _read_results_csv("loss_experiment.csv")
    loss_ticks = {
        float(value): f"{int(round(float(value) * 100))}%"
        for value in sorted(dataframe["loss_rate"].dropna().unique())
    }
    return _plot_line_dataframe(
        dataframe,
        x_column="loss_rate",
        y_column=_preferred_column(dataframe, "total_time_mean", "total_time"),
        yerr_column="total_time_ci95",
        output_name="figure_loss_vs_time.png",
        title="Packet Loss Rate vs Transmission Time",
        x_label="Packet Loss Rate",
        y_label="Transmission Time (s)",
        x_tick_labels=loss_ticks,
    )


def plot_file_size_vs_time() -> Path:
    """Generate figure_file_size_vs_time.png from file_size_experiment.csv."""

    dataframe = _read_results_csv("file_size_experiment.csv")
    file_size_ticks = {
        float(value): str(int(round(float(value))))
        for value in sorted(dataframe["file_size_mb"].dropna().unique())
    }
    return _plot_line_dataframe(
        dataframe,
        x_column="file_size_mb",
        y_column=_preferred_column(dataframe, "total_time_mean", "total_time"),
        yerr_column="total_time_ci95",
        output_name="figure_file_size_vs_time.png",
        title="File Size vs Transmission Time",
        x_label="File Size (MB)",
        y_label="Transmission Time (s)",
        x_tick_labels=file_size_ticks,
    )


def plot_small_file_vs_time() -> Path:
    """Generate figure_small_file_vs_time.png from small_file_experiment.csv."""

    dataframe = _read_results_csv("small_file_experiment.csv")
    return _plot_line_dataframe(
        dataframe,
        x_column="file_size_kb",
        y_column=_preferred_column(dataframe, "total_time_mean", "total_time"),
        yerr_column="total_time_ci95",
        output_name="figure_small_file_vs_time.png",
        title="Small File Size vs Transmission Time",
        x_label="Small File Size (KB)",
        y_label="Transmission Time (s)",
    )


def plot_file_size_vs_throughput() -> Path:
    """Generate figure_file_size_vs_throughput.png from throughput_experiment.csv."""

    dataframe = _read_results_csv("throughput_experiment.csv")
    file_size_ticks = {
        float(value): str(int(round(float(value))))
        for value in sorted(dataframe["file_size_mb"].dropna().unique())
    }
    return _plot_line_dataframe(
        dataframe,
        x_column="file_size_mb",
        y_column=_preferred_column(dataframe, "effective_throughput_mean", "throughput"),
        output_name="figure_file_size_vs_throughput.png",
        title="File Size vs Throughput",
        x_label="File Size (MB)",
        y_label="Effective Throughput (Mbps)",
        x_tick_labels=file_size_ticks,
    )


def plot_rtt_vs_time() -> Path:
    """Generate figure_rtt_vs_time.png from rtt_experiment.csv."""

    dataframe = _read_results_csv("rtt_experiment.csv")
    return _plot_line_dataframe(
        dataframe,
        x_column="rtt_ms",
        y_column=_preferred_column(dataframe, "total_time_mean", "total_time"),
        yerr_column="total_time_ci95",
        output_name="figure_rtt_vs_time.png",
        title="RTT vs Transmission Time",
        x_label="RTT (ms)",
        y_label="Transmission Time (s)",
    )


def plot_security_level_vs_time() -> Path:
    """Generate figure_security_level_vs_time.png from security_level_experiment.csv."""

    dataframe = _read_results_csv("security_level_experiment.csv")
    return _plot_line_dataframe(
        dataframe,
        x_column="security_req",
        y_column=_preferred_column(dataframe, "total_time_mean", "total_time"),
        yerr_column="total_time_ci95",
        output_name="figure_security_level_vs_time.png",
        title="Security Level vs Transmission Time",
        x_label="Security Level",
        y_label="Transmission Time (s)",
        x_tick_labels={1: "Level 1", 2: "Level 2", 3: "Level 3"},
    )


def plot_ablation_bar() -> Path:
    """Generate figure_ablation_bar.png from ablation_results.csv."""

    dataframe = _read_results_csv("ablation_results.csv")
    return _plot_bar_dataframe(
        dataframe,
        schemes=["ACFE", "Only-Compression", "Only-Fragmentation", "Only-Encryption"],
        output_name="figure_ablation_bar.png",
        title="Ablation Study",
        x_label="Scheme",
        y_label="Transmission Time (s)",
    )


def plot_horizontal_comparison_bar() -> Path:
    """Generate figure_horizontal_comparison_bar.png from horizontal_comparison_results.csv."""

    dataframe = _read_results_csv("horizontal_comparison_results.csv")
    return _plot_bar_dataframe(
        dataframe,
        schemes=["ACFE", "FCST", "FCST-BestStatic", "TTT", "Tuned-TTT", "QST", "Tuned-QST"],
        output_name="figure_horizontal_comparison_bar.png",
        title="Horizontal Comparison with Tuned Baselines",
        x_label="Scheme",
        y_label="Transmission Time (s)",
    )


def plot_all_figures() -> list[Path]:
    """Generate all paper figures from CSV files under results/."""

    return [
        plot_loss_vs_time(),
        plot_file_size_vs_time(),
        plot_small_file_vs_time(),
        plot_file_size_vs_throughput(),
        plot_rtt_vs_time(),
        plot_security_level_vs_time(),
        plot_ablation_bar(),
        plot_horizontal_comparison_bar(),
    ]
