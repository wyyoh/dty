"""Runtime capability detection without optimistic security assumptions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import os
import platform
import shutil
import socket
import sys
from typing import Any


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@dataclass(frozen=True, slots=True)
class RuntimeCapabilities:
    """Features that the current host can truthfully execute."""

    python: str
    platform: str
    is_linux: bool
    is_admin: bool
    tcp_info: bool
    tc_netem: bool
    zstandard: bool
    torch: bool
    gymnasium: bool
    maskable_ppo: bool
    aioquic: bool
    gmssl_sm4: bool
    hashlib_sm3: bool
    sm4_ctr: bool
    sm4_cbc: bool
    sm4_cbc_hmac_sm3: bool
    sm4_gcm_vetted: bool
    mock_aead: bool
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        value = asdict(self)
        value["notes"] = list(self.notes)
        return value


def detect_capabilities() -> RuntimeCapabilities:
    """Inspect optional runtime features and conservative crypto availability."""

    is_linux = sys.platform.startswith("linux")
    gmssl = _module_available("gmssl")
    sm3 = "sm3" in hashlib.algorithms_available
    notes: list[str] = []
    if not is_linux:
        notes.append("TCP_INFO and tc/netem adapters require Linux; simulation remains available.")
    if not gmssl:
        notes.append("gmssl is absent; SM4 CTR/CBC profiles are masked.")
    if not sm3:
        notes.append("OpenSSL hashlib exposes no SM3; CBC-HMAC-SM3 is masked.")
    notes.append(
        "SM4-GCM is masked because this project has no vetted library backend; "
        "the legacy hand-written GHASH implementation is intentionally excluded."
    )

    is_admin = False
    if is_linux:
        geteuid = getattr(os, "geteuid", None)
        is_admin = bool(geteuid and geteuid() == 0)
    else:
        try:
            import ctypes

            is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
        except (AttributeError, OSError):
            is_admin = False

    return RuntimeCapabilities(
        python=platform.python_version(),
        platform=platform.platform(),
        is_linux=is_linux,
        is_admin=is_admin,
        tcp_info=is_linux and hasattr(socket, "TCP_INFO"),
        tc_netem=is_linux and shutil.which("tc") is not None,
        zstandard=_module_available("zstandard"),
        torch=_module_available("torch"),
        gymnasium=_module_available("gymnasium"),
        maskable_ppo=_module_available("sb3_contrib"),
        aioquic=_module_available("aioquic"),
        gmssl_sm4=gmssl,
        hashlib_sm3=sm3,
        sm4_ctr=gmssl,
        sm4_cbc=gmssl,
        sm4_cbc_hmac_sm3=gmssl and sm3,
        sm4_gcm_vetted=False,
        mock_aead=True,
        notes=tuple(notes),
    )

