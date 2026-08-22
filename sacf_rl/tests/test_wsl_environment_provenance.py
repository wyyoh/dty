from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from sacf_rl.experiments import linux_netem_runner, matrix_artifacts
from sacf_rl.experiments.matrix_plan import domain_hash
from sacf_rl.online.evaluation_builder import _verify_environment


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
V1_BINDING_DOMAIN = "sacf-linux-netem-environment-binding-v1"
V2_BINDING_DOMAIN = "sacf-linux-netem-environment-binding-v2"
BASE_BINDING_FIELDS = (
    "platform_class",
    "system",
    "kernel_release",
    "kernel_version",
    "proc_version",
    "python",
    "python_executable",
    "cpu",
    "logical_cpu_count",
    "physical_cpu_count",
    "packages",
)


def _probe_payload(path: str = "/mnt/c/Windows/System32/wsl.exe") -> dict[str, object]:
    stdout = (
        "WSL version: 2.5.9.0\r\n"
        "Kernel version: 6.6.87.2-1\r\n"
        "Windows version: 10.0.26200.9168\r\n"
    ).encode("utf-16-le")
    stderr = b""
    return {
        "schema_version": 1,
        "source": "absolute_wsl_exe_version_probe",
        "executable_path": path,
        "executable_bytes": 278528,
        "executable_sha256": "a" * 64,
        "argv": [path, "--version"],
        "returncode": 0,
        "stdout_encoding": "utf-16-le",
        "stdout_raw_base64": base64.b64encode(stdout).decode("ascii"),
        "stderr_raw_base64": base64.b64encode(stderr).decode("ascii"),
        "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
        "stdout_lines": [
            "WSL version: 2.5.9.0",
            "Kernel version: 6.6.87.2-1",
            "Windows version: 10.0.26200.9168",
        ],
        "stderr_lines": [],
        "parsed_version": "2.5.9.0",
    }


def _environment(*, with_probe: bool) -> dict[str, object]:
    payload: dict[str, object] = {
        "created_utc": "2026-08-22T00:00:00+00:00",
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "is_wsl2": True,
        "wsl_application_version": "2.5.9.0",
        "wsl_version_output": ["WSL version: 2.5.9.0"],
        "system": "Linux",
        "kernel_release": "6.18.33.2-microsoft-standard-WSL2",
        "kernel_version": "#1 SMP Microsoft WSL2",
        "proc_version": "Linux version 6.18.33.2-microsoft-standard-WSL2",
        "python": "3.12.3 (fixture)",
        "python_executable": "/root/research/venv/bin/python",
        "os_release": {"ID": "ubuntu", "PRETTY_NAME": "Ubuntu 24.04.4 LTS"},
        "ubuntu_version": "Ubuntu 24.04.4 LTS",
        "cpu": "fixture cpu",
        "logical_cpu_count": 16,
        "physical_cpu_count": 8,
        "memory_total_bytes": 16 * 1024**3,
        "memory_available_bytes": 12 * 1024**3,
        "swap_total_bytes": 4 * 1024**3,
        "swap_used_bytes": 0,
        "load_average_1_5_15": [0.1, 0.2, 0.3],
        "packages": {
            "sacf-rl": "0.1.0",
            "torch": "2.9.1+cpu",
            "aioquic": "1.3.0",
        },
    }
    if with_probe:
        probe = _probe_payload()
        payload["environment_schema_version"] = 2
        payload["wsl_application_provenance"] = probe
        payload["wsl_application_version"] = probe["parsed_version"]
        payload["wsl_version_output"] = probe["stdout_lines"]
        payload["environment_binding_domain"] = V2_BINDING_DOMAIN
        payload["environment_binding_hash"] = linux_netem_runner._environment_binding(payload)
    else:
        payload["environment_binding_hash"] = domain_hash(
            V1_BINDING_DOMAIN,
            {key: payload.get(key) for key in BASE_BINDING_FIELDS},
        )
    return payload


def test_live_wsl_probe_records_absolute_binary_raw_streams_and_semver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = (tmp_path / "wsl.exe").resolve()
    executable.write_bytes(b"fixture-wsl-binary")
    stdout = "WSL version: 2.5.9.0\r\nKernel version: 6.6.87.2-1\r\n".encode(
        "utf-16-le"
    )
    stderr = "fixture diagnostic\r\n".encode("utf-16-le")

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert argv == [str(executable), "--version"]
        assert kwargs["shell"] is False
        assert kwargs["capture_output"] is True
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(matrix_artifacts.subprocess, "run", fake_run)

    provenance = matrix_artifacts._probe_wsl_application_provenance(executable)

    assert provenance["source"] == "absolute_wsl_exe_version_probe"
    assert provenance["executable_path"] == str(executable)
    assert provenance["executable_sha256"] == hashlib.sha256(
        b"fixture-wsl-binary"
    ).hexdigest()
    assert provenance["executable_bytes"] == len(b"fixture-wsl-binary")
    assert provenance["returncode"] == 0
    assert provenance["stdout_raw_base64"] == base64.b64encode(stdout).decode("ascii")
    assert provenance["stderr_raw_base64"] == base64.b64encode(stderr).decode("ascii")
    assert provenance["stdout_lines"][0] == "WSL version: 2.5.9.0"
    assert provenance["stderr_lines"] == ["fixture diagnostic"]
    assert provenance["parsed_version"] == "2.5.9.0"


@pytest.mark.parametrize(
    "failure",
    ["nonzero", "malformed", "timeout", "empty", "odd", "nul", "oversized"],
)
def test_live_wsl_probe_fails_closed_on_unusable_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    executable = (tmp_path / "wsl.exe").resolve()
    executable.write_bytes(b"fixture-wsl-binary")
    stdout = "WSL version: 2.5.9.0\r\n".encode("utf-16-le")
    if failure == "malformed":
        stdout = "WSL version unavailable\r\n".encode("utf-16-le")
    elif failure == "empty":
        stdout = b""
    elif failure == "odd":
        stdout = b"x"
    elif failure == "nul":
        stdout = "WSL version: 2.5.9.0\x00\r\n".encode("utf-16-le")
    elif failure == "oversized":
        stdout = (
            "WSL version: 2.5.9.0\r\n"
            + "x" * (matrix_artifacts.MAX_WSL_VERSION_STREAM_BYTES + 1)
        ).encode("utf-16-le")
    returncode = 1 if failure == "nonzero" else 0
    if failure == "timeout":
        def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
            raise subprocess.TimeoutExpired(argv, 15)
    else:
        def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(
                argv,
                returncode,
                stdout=stdout,
                stderr=b"",
            )
    monkeypatch.setattr(matrix_artifacts.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="WSL application provenance"):
        matrix_artifacts._probe_wsl_application_provenance(executable)


def test_live_wsl_probe_rejects_executable_mutation_during_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = (tmp_path / "wsl.exe").resolve()
    executable.write_bytes(b"fixture-wsl-binary")
    stdout = "WSL version: 2.5.9.0\r\n".encode("utf-16-le")
    records = iter(
        (
            {"bytes": 18, "sha256": "a" * 64, "identity": [1, 2, 3, 4]},
            {"bytes": 18, "sha256": "b" * 64, "identity": [1, 2, 3, 5]},
        )
    )
    monkeypatch.setattr(
        matrix_artifacts,
        "_stable_executable_record",
        lambda _path: next(records),
    )
    monkeypatch.setattr(
        matrix_artifacts.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv,
            0,
            stdout=stdout,
            stderr=b"",
        ),
    )

    with pytest.raises(RuntimeError, match="changed during the version probe"):
        matrix_artifacts._probe_wsl_application_provenance(executable)


def test_formal_wsl_discovery_ignores_path_injected_executable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = tmp_path / "wsl.exe"
    fake.write_bytes(b"untrusted-path-binary")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(
        matrix_artifacts,
        "_FIXED_WSL_EXECUTABLE",
        tmp_path / "missing-fixed-system32" / "wsl.exe",
    )

    with pytest.raises(RuntimeError, match="fixed executable"):
        matrix_artifacts._resolve_wsl_executable()


@pytest.mark.parametrize(
    "lines",
    [
        ["WSLg version: 1.0.66", "WSL version: 2.5.9.0"],
        ["Kernel version: 6.6.87.2-1", "WSL version: 2.5.9.0"],
        ["WSL version: 2.5.9.0 previous 2.4.0.0"],
        ["WSL version: 2.5.9.0.1"],
    ],
)
def test_canonical_wsl_version_parser_rejects_ambiguous_or_wrong_product(
    lines: list[str],
) -> None:
    with pytest.raises(RuntimeError, match="WSL application provenance"):
        matrix_artifacts._parse_wsl_application_version(lines)


def test_formal_environment_rejects_unproved_version_environment_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SACF_WSL_VERSION", "9.9.9.9")
    monkeypatch.setattr(matrix_artifacts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        matrix_artifacts.platform,
        "release",
        lambda: "6.18.33.2-microsoft-standard-WSL2",
    )
    monkeypatch.setattr(
        matrix_artifacts,
        "_resolve_wsl_executable",
        lambda: (_ for _ in ()).throw(RuntimeError("fixture missing wsl.exe")),
    )

    with pytest.raises(RuntimeError, match="fixture missing wsl.exe"):
        matrix_artifacts.environment_metadata(
            require_wsl_application_provenance=True,
        )


def test_runner_probes_formal_environment_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        linux_netem_runner,
        "git_state",
        lambda _root: {
            "commit": "c" * 40,
            "branch": "fixture",
            "dirty": False,
            "porcelain": [],
        },
    )

    def fail_probe(*, require_wsl_application_provenance: bool) -> dict[str, object]:
        assert require_wsl_application_provenance is True
        raise RuntimeError("fixture WSL application provenance failure")

    monkeypatch.setattr(linux_netem_runner, "environment_metadata", fail_probe)
    output = tmp_path / "must-not-exist"
    args = linux_netem_runner.build_parser().parse_args(
        [
            "--config",
            str(CONFIG_ROOT / "experiment_wsl_smoke.yaml"),
            "--output",
            str(output),
            "--only-profile",
            "stable_good",
            "--only-transport",
            "tls",
            "--only-method",
            "FCST",
            "--only-size",
            "1",
            "--only-content",
            "mixed",
        ]
    )

    with pytest.raises(RuntimeError, match="WSL application provenance failure"):
        linux_netem_runner.run(args)

    assert not output.exists()


def test_v2_environment_binding_covers_entire_wsl_probe() -> None:
    original = _environment(with_probe=True)
    changed = json.loads(json.dumps(original))
    changed_probe = changed["wsl_application_provenance"]
    assert isinstance(changed_probe, dict)
    changed_probe["executable_sha256"] = "b" * 64

    assert linux_netem_runner._environment_binding(original) != (
        linux_netem_runner._environment_binding(changed)
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("is_wsl2", False),
        ("network_execution", "forged"),
        ("measurement_class", "forged"),
        ("os_release", {"ID": "forged"}),
        ("ubuntu_version", "forged"),
    ],
)
def test_v2_environment_binding_covers_formal_platform_fields(
    field: str,
    value: object,
) -> None:
    original = _environment(with_probe=True)
    changed = json.loads(json.dumps(original))
    changed[field] = value

    assert linux_netem_runner._environment_binding(original) != (
        linux_netem_runner._environment_binding(changed)
    )


def test_environment_verifier_accepts_v2_probe_and_legacy_sealed_root(
    tmp_path: Path,
) -> None:
    for label, environment in (
        ("v2", _environment(with_probe=True)),
        ("legacy", _environment(with_probe=False)),
    ):
        root = tmp_path / label
        root.mkdir()
        (root / "environment.json").write_text(
            json.dumps(environment, ensure_ascii=False),
            encoding="utf-8",
        )
        manifest = {
            "platform_class": "WSL2",
            "environment_binding_hash": environment["environment_binding_hash"],
        }
        if label == "v2":
            manifest.update({
                "environment_schema_version": 2,
                "environment_binding_domain": V2_BINDING_DOMAIN,
            })

        assert _verify_environment(
            root,
            manifest,
            require_formal_provenance=label == "v2",
        ) == environment


def test_formal_environment_verifier_rejects_v1_downgrade(tmp_path: Path) -> None:
    environment = _environment(with_probe=False)
    (tmp_path / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "platform_class": "WSL2",
        "environment_binding_hash": environment["environment_binding_hash"],
    }

    with pytest.raises(ValueError, match="schema v2"):
        _verify_environment(tmp_path, manifest, require_formal_provenance=True)


def test_formal_native_linux_environment_rejects_wsl_probe(tmp_path: Path) -> None:
    environment = _environment(with_probe=True)
    environment.update({
        "platform_class": "native_linux",
        "is_wsl2": False,
        "kernel_release": "6.18.0-native",
        "kernel_version": "#1 native",
        "proc_version": "Linux version 6.18.0-native",
    })
    environment["environment_binding_hash"] = linux_netem_runner._environment_binding(
        environment
    )
    (tmp_path / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "platform_class": "native_linux",
        "environment_schema_version": 2,
        "environment_binding_domain": V2_BINDING_DOMAIN,
        "environment_binding_hash": environment["environment_binding_hash"],
    }

    with pytest.raises(ValueError, match="native Linux evidence contains WSL"):
        _verify_environment(tmp_path, manifest)


def test_formal_native_linux_v2_requires_empty_wsl_fields(tmp_path: Path) -> None:
    environment = _environment(with_probe=True)
    environment.update({
        "platform_class": "native_linux",
        "is_wsl2": False,
        "kernel_release": "6.18.0-native",
        "kernel_version": "#1 native",
        "proc_version": "Linux version 6.18.0-native",
        "wsl_application_provenance": None,
        "wsl_application_version": None,
        "wsl_version_output": [],
    })
    environment["environment_binding_hash"] = linux_netem_runner._environment_binding(
        environment
    )
    (tmp_path / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "platform_class": "native_linux",
        "environment_schema_version": 2,
        "environment_binding_domain": V2_BINDING_DOMAIN,
        "environment_binding_hash": environment["environment_binding_hash"],
    }

    assert _verify_environment(tmp_path, manifest) == environment


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kernel_release", "6.18.33.2-microsoft-standard-WSL2"),
        ("kernel_version", "#1 Microsoft WSL2 kernel"),
        ("proc_version", "Linux version 6.18.33.2-WSL2"),
    ],
)
def test_formal_native_linux_v2_rejects_resigned_wsl_kernel_identity(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    environment = _environment(with_probe=True)
    environment.update({
        "platform_class": "native_linux",
        "is_wsl2": False,
        "kernel_release": "6.18.0-native",
        "kernel_version": "#1 native",
        "proc_version": "Linux version 6.18.0-native",
        "wsl_application_provenance": None,
        "wsl_application_version": None,
        "wsl_version_output": [],
        field: value,
    })
    environment["environment_binding_hash"] = linux_netem_runner._environment_binding(
        environment
    )
    (tmp_path / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "platform_class": "native_linux",
        "environment_schema_version": 2,
        "environment_binding_domain": V2_BINDING_DOMAIN,
        "environment_binding_hash": environment["environment_binding_hash"],
    }

    with pytest.raises(ValueError, match="native Linux evidence contains WSL"):
        _verify_environment(tmp_path, manifest)


def test_environment_verifier_rejects_duplicate_json_key(tmp_path: Path) -> None:
    environment = _environment(with_probe=True)
    serialized = json.dumps(environment, ensure_ascii=False)
    duplicate = '{"environment_schema_version":2,' + serialized[1:]
    (tmp_path / "environment.json").write_text(duplicate, encoding="utf-8")
    manifest = {
        "platform_class": "WSL2",
        "environment_schema_version": 2,
        "environment_binding_domain": V2_BINDING_DOMAIN,
        "environment_binding_hash": environment["environment_binding_hash"],
    }

    with pytest.raises(ValueError, match="duplicate JSON key"):
        _verify_environment(tmp_path, manifest)


@pytest.mark.parametrize("target", ["environment", "manifest", "probe"])
def test_formal_environment_rejects_float_schema_versions(
    tmp_path: Path,
    target: str,
) -> None:
    environment = _environment(with_probe=True)
    manifest = {
        "platform_class": "WSL2",
        "environment_schema_version": 2,
        "environment_binding_domain": V2_BINDING_DOMAIN,
        "environment_binding_hash": environment["environment_binding_hash"],
    }
    if target == "environment":
        environment["environment_schema_version"] = 2.0
    elif target == "manifest":
        manifest["environment_schema_version"] = 2.0
    else:
        provenance = environment["wsl_application_provenance"]
        assert isinstance(provenance, dict)
        provenance["schema_version"] = 1.0
    environment["environment_binding_hash"] = linux_netem_runner._environment_binding(
        environment
    )
    manifest["environment_binding_hash"] = environment["environment_binding_hash"]
    (tmp_path / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="exact schema v2|probe status"):
        _verify_environment(tmp_path, manifest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("returncode", 1),
        ("executable_path", "wsl.exe"),
        ("parsed_version", "not-a-version"),
        ("stdout_lines", ["WSL version: 8.8.8.8"]),
        ("stdout_raw_base64", base64.b64encode(b"forged").decode("ascii")),
    ],
)
def test_environment_verifier_rejects_resigned_invalid_wsl_probe(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    environment = _environment(with_probe=True)
    provenance = environment["wsl_application_provenance"]
    assert isinstance(provenance, dict)
    provenance[field] = value
    environment["environment_binding_hash"] = linux_netem_runner._environment_binding(
        environment
    )
    (tmp_path / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest = {
        "platform_class": "WSL2",
        "environment_schema_version": 2,
        "environment_binding_domain": V2_BINDING_DOMAIN,
        "environment_binding_hash": environment["environment_binding_hash"],
    }

    with pytest.raises(ValueError, match="WSL application provenance"):
        _verify_environment(tmp_path, manifest)


def test_end_probe_rejects_changed_wsl_application_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = _environment(with_probe=True)
    changed = _probe_payload()
    changed["executable_sha256"] = "b" * 64
    monkeypatch.setattr(
        matrix_artifacts,
        "_probe_wsl_application_provenance",
        lambda: changed,
    )

    with pytest.raises(RuntimeError, match="changed during the run"):
        matrix_artifacts.assert_wsl_application_provenance_unchanged(environment)


def test_rebuild_drift_does_not_publish_complete_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "run"
    journal = matrix_artifacts.AttemptJournal(output)
    journal.register_files([], planning_only=False, marker="pre-rebuild")
    manifest_path = output / "manifest.json"
    before = manifest_path.read_bytes()
    monkeypatch.setattr(
        linux_netem_runner,
        "assert_wsl_application_provenance_unchanged",
        lambda _environment: (_ for _ in ()).throw(
            RuntimeError("fixture changed during the run")
        ),
    )
    plan = {
        "plan_hash": "a" * 64,
        "timeout_s": 300.0,
        "tasks": [],
        "deployable_transfer_count": 0,
        "analysis_only_count": 0,
    }

    with pytest.raises(RuntimeError, match="changed during the run"):
        linux_netem_runner._rebuild_from_attempts(
            output,
            journal,
            plan=plan,
            result_class="wsl2_netns_netem_real_protocol",
            expected_tasks=0,
            analysis_only_count=0,
            skipped=[],
            bootstrap_replicates=10,
            seed=20260729,
            environment=_environment(with_probe=True),
        )

    assert manifest_path.read_bytes() == before
    assert json.loads(before)["marker"] == "pre-rebuild"


@pytest.mark.parametrize(
    "case",
    ["legacy_root", "resigned_legacy_root", "live_probe_drift"],
)
def test_resume_rejects_v1_or_changed_wsl_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    monkeypatch.setattr(
        linux_netem_runner,
        "git_state",
        lambda _root: {
            "commit": "c" * 40,
            "branch": "fixture",
            "dirty": False,
            "porcelain": [],
        },
    )
    initial = _environment(with_probe=True)
    current = json.loads(json.dumps(initial))
    monkeypatch.setattr(
        linux_netem_runner,
        "environment_metadata",
        lambda **_kwargs: json.loads(json.dumps(current)),
    )
    monkeypatch.setattr(
        linux_netem_runner,
        "assert_wsl_application_provenance_unchanged",
        lambda _environment: None,
    )
    output = tmp_path / case
    common = [
        "--config",
        str(CONFIG_ROOT / "experiment_wsl_smoke.yaml"),
        "--output",
        str(output),
        "--only-profile",
        "stable_good",
        "--only-transport",
        "tls",
        "--only-method",
        "FCST",
        "--only-size",
        "1",
        "--only-content",
        "mixed",
    ]
    assert linux_netem_runner.run(
        linux_netem_runner.build_parser().parse_args(common)
    )["status"] == "dry_run"

    if case in {"legacy_root", "resigned_legacy_root"}:
        legacy = _environment(with_probe=False)
        if case == "resigned_legacy_root":
            legacy["environment_binding_hash"] = initial["environment_binding_hash"]
        (output / "environment.json").write_text(
            json.dumps(legacy, ensure_ascii=False), encoding="utf-8"
        )
    else:
        provenance = current["wsl_application_provenance"]
        assert isinstance(provenance, dict)
        provenance["executable_sha256"] = "b" * 64
        current["environment_binding_hash"] = linux_netem_runner._environment_binding(
            current
        )

    with pytest.raises(RuntimeError, match="plan hash differs|resume environment"):
        linux_netem_runner.run(
            linux_netem_runner.build_parser().parse_args([*common, "--resume"])
        )
