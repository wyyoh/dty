"""Bounded JSON-lines event logging with mandatory secret redaction."""

from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, TextIO


_SENSITIVE_KEYS = {
    "key",
    "file_key",
    "encryption_key",
    "mac_key",
    "plaintext",
    "full_tag",
    "absolute_path",
}


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): "<redacted>" if str(key).lower() in _SENSITIVE_KEYS else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    return value


class JsonEventLogger(AbstractContextManager["JsonEventLogger"]):
    """Write one canonical JSON object per event and close deterministically."""

    def __init__(self, path: str | Path, run_id: str, component: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.component = component
        self._stream: TextIO = self.path.open("a", encoding="utf-8", newline="\n")

    def log(self, event: str, **fields: Any) -> None:
        """Append a redacted, timestamped event."""

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "component": self.component,
            "event": event,
            **fields,
        }
        self._stream.write(json.dumps(_redact(record), sort_keys=True, separators=(",", ":")) + "\n")
        self._stream.flush()

    def close(self) -> None:
        """Close the underlying stream once."""

        if not self._stream.closed:
            self._stream.close()

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

