"""Helpers that keep optional feature groups optional at import time."""

from __future__ import annotations

import importlib.metadata


def optional_version(distribution: str) -> str | None:
    """Return an installed distribution version, or ``None`` when absent."""

    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def require_optional(module: str, *, feature: str, extra: str) -> None:
    """Raise a focused installation error for a requested optional feature."""

    import importlib.util

    if importlib.util.find_spec(module) is None:
        raise RuntimeError(
            f"{feature} requires optional dependency group '{extra}'; "
            f"install with: pip install 'sacf-rl[{extra}]'"
        )
