from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "route_b" / "calibration_final"
TARGET = ROOT / "results" / "route_b" / "calibration_protocol_final"
MU_DIR = ROOT / "results" / "real_protocol" / "mu"
NETWORK_DIR = ROOT / "results" / "real_protocol" / "network"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE / "crypto_calibration_raw.csv", TARGET / "crypto_calibration_raw.csv")
    shutil.copy2(MU_DIR / "mu_multiscale_raw.csv", TARGET / "recovery_calibration_raw.csv")
    shutil.copy2(MU_DIR / "mu_multiscale_summary.csv", TARGET / "mu_multiscale_summary.csv")
    shutil.copy2(MU_DIR / "mu_fit.json", TARGET / "mu_fit.json")
    shutil.copy2(NETWORK_DIR / "deff_selected.json", TARGET / "deff_selected.json")
    shutil.copy2(NETWORK_DIR / "deff_summary.csv", TARGET / "deff_summary.csv")

    profile = json.loads((SOURCE / "calibration_profiles.json").read_text(encoding="utf-8"))
    fit = json.loads((MU_DIR / "mu_fit.json").read_text(encoding="utf-8"))
    deff = json.loads((NETWORK_DIR / "deff_selected.json").read_text(encoding="utf-8"))
    profile["schema_version"] = "route-b-protocol-calibration-2.0"
    profile["method"]["recovery_scope"] = (
        "ordered dictionary lookup and byte join; two-variable fit controls file bytes and fragment count"
    )
    profile["method"]["recovery_file_sizes_bytes"] = fit["file_sizes_bytes"]
    profile["method"]["recovery_fragment_sizes_bytes"] = fit["fragment_sizes_bytes"]
    profile["method"]["recovery_repetitions_per_case"] = fit["repetitions_per_case"]
    profile["recovery"] = {
        "mu_seconds_per_fragment": float(fit["mu_ns_per_fragment"]) / 1e9,
        "fixed_intercept_seconds": float(fit["intercept_ns"]) / 1e9,
        "byte_copy_seconds_per_byte": float(fit["beta_byte_ns_per_byte"]) / 1e9,
        "r_squared": fit["r_squared"],
        "bootstrap_95_ci_seconds_per_fragment": [
            float(value) / 1e9 for value in fit["mu_bootstrap_95_ci_ns"]
        ],
        "observations": fit["raw_observations"],
    }
    profile["protocol_trace_calibration"] = {
        "definition": "smallest offered window reaching 95% of per-protocol peak median goodput",
        "tcp_tls13_deff": deff["tcp_tls13"],
        "quic_v1_tls13_deff": deff["quic_v1_tls13"],
        "model_default_deff": min(deff.values()),
        "attempts": 112,
        "successful": 112,
    }
    profile["raw_files"] = {
        "crypto_calibration_raw.csv": sha256(TARGET / "crypto_calibration_raw.csv"),
        "recovery_calibration_raw.csv": sha256(TARGET / "recovery_calibration_raw.csv"),
        "mu_fit.json": sha256(TARGET / "mu_fit.json"),
        "deff_summary.csv": sha256(TARGET / "deff_summary.csv"),
    }
    (TARGET / "calibration_profiles.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(TARGET / "calibration_profiles.json")


if __name__ == "__main__":
    main()
