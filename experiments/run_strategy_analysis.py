"""Generate the ACFE strategy-selection analysis table."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.environment import NetworkEnvironment
from src.fragmentation import KB, MB
from src.optimizer import ACFEOptimizer, ACFECandidateResult
from src.utils import RESULTS_DIR, ensure_results_directories


SCENARIOS = [
    {
        "scenario": "Small File",
        "file_size": 100 * KB,
        "bandwidth": 10.0,
        "rtt": 50.0,
        "loss_rate": 0.01,
        "security_req": 2,
    },
    {
        "scenario": "Large File",
        "file_size": 500 * MB,
        "bandwidth": 10.0,
        "rtt": 50.0,
        "loss_rate": 0.01,
        "security_req": 2,
    },
    {
        "scenario": "High Packet Loss",
        "file_size": 100 * MB,
        "bandwidth": 10.0,
        "rtt": 50.0,
        "loss_rate": 0.05,
        "security_req": 2,
    },
    {
        "scenario": "High RTT",
        "file_size": 100 * MB,
        "bandwidth": 10.0,
        "rtt": 300.0,
        "loss_rate": 0.02,
        "security_req": 2,
    },
    {
        "scenario": "High Security Level",
        "file_size": 100 * MB,
        "bandwidth": 10.0,
        "rtt": 50.0,
        "loss_rate": 0.02,
        "security_req": 3,
    },
]


def format_size(size_bytes: int) -> str:
    """Format a byte size for a compact paper table."""

    if size_bytes >= MB and size_bytes % MB == 0:
        return f"{size_bytes // MB} MB"
    if size_bytes >= KB and size_bytes % KB == 0:
        return f"{size_bytes // KB} KB"
    return f"{size_bytes} B"


def generate_explanation(scenario: dict, candidate: ACFECandidateResult) -> str:
    """Generate a Chinese explanation for the selected ACFE strategy."""

    compression_level = candidate.parameters.compression_level
    fragment_size = format_size(candidate.parameters.fragment_size_bytes)
    encryption_mode = candidate.parameters.encryption_mode

    if scenario["scenario"] == "Small File":
        return (
            f"小文件场景下，传输数据量较小，ACFE 主要避免过高的处理和分片开销；"
            f"最终选择压缩等级 {compression_level}、分片 {fragment_size}，在保证安全等级的同时降低总时延。"
        )
    if scenario["scenario"] == "Large File":
        return (
            f"大文件场景下，压缩能够显著减少实际传输数据量，因此 ACFE 倾向于选择较高压缩等级；"
            f"当前选择压缩等级 {compression_level}，并配合 {fragment_size} 分片以降低传输时间。"
        )
    if scenario["scenario"] == "High Packet Loss":
        return (
            f"高丢包场景下，分片大小会影响丢包后的重传成本；ACFE 在单片重传代价和分片数量之间折中，"
            f"选择 {fragment_size} 分片以控制重传开销和 RTT 累积。"
        )
    if scenario["scenario"] == "High RTT":
        return (
            f"高 RTT 场景下，过小分片会带来更多往返时延开销，因此 ACFE 倾向于选择较大分片；"
            f"当前选择 {fragment_size} 分片以减少 RTT 对总时延的放大。"
        )
    if scenario["scenario"] == "High Security Level":
        return (
            f"高安全等级下，系统首先满足安全约束，因此只在 Level 3 加密模式中选择；"
            f"当前选择 {encryption_mode}，在满足完整性/认证需求的同时使总时延最小。"
        )
    return "ACFE 在满足安全约束的候选策略中选择总时延最小的组合。"


def candidate_to_record(scenario: dict, candidate: ACFECandidateResult) -> dict[str, object]:
    """Convert an ACFE candidate and scenario metadata into one table row."""

    return {
        "scenario": scenario["scenario"],
        "selected_compression_level": candidate.parameters.compression_level,
        "compression_ratio": candidate.compression.compression_ratio,
        "selected_fragment_size": candidate.parameters.fragment_size_bytes,
        "selected_fragment_size_label": format_size(candidate.parameters.fragment_size_bytes),
        "fragment_count": candidate.fragmentation.fragment_count,
        "selected_encryption_mode": candidate.parameters.encryption_mode,
        "total_time": candidate.total_time,
        "throughput": candidate.throughput,
        "retransmission_overhead": candidate.retransmission_overhead,
        "explanation": generate_explanation(scenario, candidate),
    }


def candidate_to_topk_record(
    scenario: dict,
    candidate: ACFECandidateResult,
    rank: int,
) -> dict[str, object]:
    """Convert a candidate into a Top-K strategy analysis row."""

    return {
        "scenario": scenario["scenario"],
        "rank": rank,
        "compression_level": candidate.parameters.compression_level,
        "compression_ratio": candidate.compression.compression_ratio,
        "fragment_size": candidate.parameters.fragment_size_bytes,
        "fragment_size_label": format_size(candidate.parameters.fragment_size_bytes),
        "fragment_count": candidate.fragmentation.fragment_count,
        "encryption_mode": candidate.parameters.encryption_mode,
        "security_level": candidate.encryption.security_level,
        "total_time": candidate.total_time,
        "throughput": candidate.throughput,
        "retransmission_overhead": candidate.retransmission_overhead,
    }


def build_markdown_table(dataframe: pd.DataFrame) -> str:
    """Build a Markdown table without requiring optional pandas dependencies."""

    columns = [
        ("scenario", "Scenario"),
        ("selected_compression_level", "Compression Level"),
        ("compression_ratio", "Compression Ratio"),
        ("selected_fragment_size_label", "Fragment Size"),
        ("fragment_count", "Fragment Count"),
        ("selected_encryption_mode", "Encryption Mode"),
        ("total_time", "Total Time (s)"),
        ("throughput", "Throughput (Mbps)"),
        ("retransmission_overhead", "Retransmission Overhead (s)"),
        ("explanation", "Explanation"),
    ]

    header = "| " + " | ".join(title for _, title in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [header, separator]
    for _, row in dataframe.iterrows():
        cells: list[str] = []
        for column, _ in columns:
            value = row[column]
            if column in {"compression_ratio", "total_time", "throughput", "retransmission_overhead"}:
                value = f"{float(value):.4f}"
            cells.append(str(value).replace("\n", " "))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def run_experiment() -> pd.DataFrame:
    """Run ACFE strategy analysis and save results/strategy_analysis.csv."""

    ensure_results_directories()
    optimizer = ACFEOptimizer()
    records: list[dict[str, object]] = []
    topk_records: list[dict[str, object]] = []

    for scenario in SCENARIOS:
        environment = NetworkEnvironment(
            bandwidth_MBps=scenario["bandwidth"],
            rtt_ms=scenario["rtt"],
            loss_rate=scenario["loss_rate"],
        )
        result = optimizer.optimize(
            file_size_bytes=scenario["file_size"],
            environment=environment,
            security_req=scenario["security_req"],
        )
        records.append(candidate_to_record(scenario, result.best_strategy))
        feasible_candidates = sorted(result.feasible_candidates, key=lambda item: item.total_time)
        for rank, candidate in enumerate(feasible_candidates[:5], start=1):
            topk_records.append(candidate_to_topk_record(scenario, candidate, rank))

    dataframe = pd.DataFrame(records)
    output_path = RESULTS_DIR / "strategy_analysis.csv"
    dataframe.to_csv(output_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(topk_records).to_csv(
        RESULTS_DIR / "strategy_topk_analysis.csv",
        index=False,
        encoding="utf-8-sig",
    )

    markdown_table = build_markdown_table(dataframe)
    (RESULTS_DIR / "strategy_analysis.md").write_text(markdown_table, encoding="utf-8")
    print(markdown_table)
    return dataframe


if __name__ == "__main__":
    run_experiment()
