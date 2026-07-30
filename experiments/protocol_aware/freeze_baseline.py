"""Freeze the legacy ACFE baseline with hashes, environment, and tests.

The workspace is not currently a Git repository.  This command therefore
creates a content-addressed baseline identifier from every scoped source and
evidence file instead of inventing a commit identifier.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCOPE = ROOT / "config" / "protocol_aware" / "baseline_scope.json"
DEFAULT_OUTPUT = ROOT / "results" / "protocol_aware" / "baseline"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_scoped_files(
    paths: Iterable[str],
    *,
    excluded_names: set[str],
    excluded_suffixes: set[str],
    excluded_path_prefixes: tuple[str, ...],
) -> Iterable[Path]:
    seen: set[Path] = set()
    for relative in paths:
        target = (ROOT / relative).resolve()
        if not target.exists():
            continue
        candidates = [target] if target.is_file() else target.rglob("*")
        for candidate in candidates:
            if not candidate.is_file():
                continue
            if any(part in excluded_names for part in candidate.parts):
                continue
            if candidate.suffix.lower() in excluded_suffixes:
                continue
            resolved = candidate.resolve()
            relative = resolved.relative_to(ROOT).as_posix()
            if any(
                relative == prefix or relative.startswith(f"{prefix}/")
                for prefix in excluded_path_prefixes
            ):
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            yield resolved


def installed_versions() -> dict[str, str | None]:
    packages = ("aioquic", "cryptography", "gmssl", "matplotlib", "pandas")
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def run_tests(arguments: list[str]) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    command = [sys.executable, *arguments]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return completed, command


def build_manifest(
    scope: dict[str, Any],
    test_result: subprocess.CompletedProcess[str],
    command: list[str],
    scope_path: Path,
) -> dict[str, Any]:
    excluded_names = set(scope.get("excluded_names", []))
    excluded_suffixes = {suffix.lower() for suffix in scope.get("excluded_suffixes", [])}
    excluded_path_prefixes = tuple(
        prefix.rstrip("/") for prefix in scope.get("excluded_path_prefixes", [])
    )
    code_files = list(
        iter_scoped_files(
            scope["code_paths"],
            excluded_names=excluded_names,
            excluded_suffixes=excluded_suffixes,
            excluded_path_prefixes=excluded_path_prefixes,
        )
    )
    evidence_files = list(
        iter_scoped_files(
            scope["evidence_paths"],
            excluded_names=excluded_names,
            excluded_suffixes=excluded_suffixes,
            excluded_path_prefixes=excluded_path_prefixes,
        )
    )

    def records(files: Iterable[Path]) -> list[dict[str, Any]]:
        output = []
        for path in sorted(files, key=lambda item: item.relative_to(ROOT).as_posix()):
            relative = path.relative_to(ROOT).as_posix()
            output.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        return output

    code_records = records(code_files)
    evidence_records = records(evidence_files)
    identity_payload = json.dumps(
        {"code": code_records, "evidence": evidence_records},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    baseline_id = hashlib.sha256(identity_payload).hexdigest()
    return {
        "schema_version": "paft-baseline-manifest-1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_id": baseline_id,
        "version_control": {
            "type": "none",
            "note": "Workspace has no .git directory; baseline_id is content-addressed.",
        },
        "scope_file": scope_path.resolve().relative_to(ROOT).as_posix(),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "python_executable": sys.executable,
            "processor": platform.processor(),
            "cwd": str(ROOT),
            "packages": installed_versions(),
            "environment_keys_recorded": sorted(
                key
                for key in ("CI", "CONTAINER", "DOCKER_CONTAINER")
                if key in os.environ
            ),
        },
        "tests": {
            "command": command,
            "exit_code": test_result.returncode,
            "passed": test_result.returncode == 0,
            "report_file": "unittest_report.txt",
        },
        "counts": {
            "code_files": len(code_records),
            "evidence_files": len(evidence_records),
        },
        "code_files": code_records,
        "evidence_files": evidence_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", type=Path, default=DEFAULT_SCOPE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    test_result, command = run_tests(list(scope["test_command"]))
    args.output.mkdir(parents=True, exist_ok=True)
    report = "\n".join(
        part.rstrip()
        for part in (test_result.stdout, test_result.stderr)
        if part.strip()
    ) + "\n"
    (args.output / "unittest_report.txt").write_text(report, encoding="utf-8")
    manifest = build_manifest(scope, test_result, command, args.scope)
    (args.output / "baseline_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "baseline_id": manifest["baseline_id"],
        "tests_passed": manifest["tests"]["passed"],
        "code_files": manifest["counts"]["code_files"],
        "evidence_files": manifest["counts"]["evidence_files"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return test_result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
