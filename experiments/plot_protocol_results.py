from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "results" / "real_protocol" / "network"
OUTPUT = NETWORK / "figures"


def read(name: str) -> list[dict[str, str]]:
    with (NETWORK / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})

    deff = read("deff_summary.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    labels = {"tcp_tls13": "TCP/TLS 1.3", "quic_v1_tls13": "QUIC v1/TLS 1.3"}
    colors = {"tcp_tls13": "#4c78a8", "quic_v1_tls13": "#f58518"}
    for protocol in labels:
        rows = sorted((r for r in deff if r["protocol"] == protocol), key=lambda r: int(r["offered_window"]))
        ax.errorbar(
            [int(r["offered_window"]) for r in rows],
            [float(r["goodput_mbps_median"]) for r in rows],
            yerr=[float(r["goodput_mbps_stdev"]) for r in rows],
            marker="o", capsize=3, linewidth=1.6, label=labels[protocol], color=colors[protocol],
        )
    ax.axvline(4, color="#555555", linestyle="--", linewidth=1, label="selected $d_{eff}=4$")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("Offered application window (fragments)")
    ax.set_ylabel("Median goodput (Mbit/s)")
    ax.set_title("Protocol-trace calibration of effective pipeline depth")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT / "deff_protocol_calibration.png", dpi=240)
    plt.close(fig)

    summary = read("baseline_summary.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for protocol in labels:
        rows = sorted(
            (r for r in summary if r["protocol"] == protocol and r["experiment"] == "loss"),
            key=lambda r: float(r["loss_percent"]),
        )
        ax.errorbar(
            [float(r["loss_percent"]) for r in rows],
            [float(r["total_seconds_median"]) for r in rows],
            yerr=[float(r["total_seconds_stdev"]) for r in rows],
            marker="o", capsize=3, linewidth=1.6, label=labels[protocol], color=colors[protocol],
        )
    ax.set_yscale("log")
    ax.set_xticks([0, 2, 5, 10, 20])
    ax.set_xlabel("Packet loss configured by tc-netem (%)")
    ax.set_ylabel("Median end-to-end time (s, log scale)")
    ax.set_title("Real 1 MiB protocol baselines (10 attempts per point)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT / "real_protocol_loss_baselines.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for protocol in labels:
        rows = sorted(
            (r for r in summary if r["protocol"] == protocol and r["experiment"] == "file_size"),
            key=lambda r: int(r["file_size_bytes"]),
        )
        ax.errorbar(
            [int(r["file_size_bytes"]) / 1024**2 for r in rows],
            [float(r["total_seconds_median"]) for r in rows],
            yerr=[float(r["total_seconds_stdev"]) for r in rows],
            marker="o", capsize=3, linewidth=1.6, label=labels[protocol], color=colors[protocol],
        )
    ax.set_xticks([1, 5, 10])
    ax.set_xlabel("File size (MiB), packet loss 2%")
    ax.set_ylabel("Median end-to-end time (s)")
    ax.set_title("Real protocol baselines across file sizes")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT / "real_protocol_file_size_baselines.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
