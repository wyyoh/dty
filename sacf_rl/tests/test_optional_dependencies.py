from __future__ import annotations

import subprocess
import sys

from sacf_rl.common.optional_dependencies import optional_version


def test_optional_version_returns_none_for_absent_distribution() -> None:
    assert optional_version("sacf-rl-package-that-does-not-exist") is None


def test_optional_version_returns_base_dependency_version() -> None:
    assert optional_version("PyYAML") is not None


def test_basic_cli_and_netem_imports_do_not_eagerly_load_rl_or_quic() -> None:
    script = (
        "import sys; import sacf_rl.cli; import sacf_rl.experiments.netem; "
        "assert 'gymnasium' not in sys.modules; "
        "assert 'sb3_contrib' not in sys.modules; "
        "assert 'aioquic' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
