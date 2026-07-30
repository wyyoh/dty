"""Stable action IDs independent of current backend availability."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

from sacf_rl.common.config import ALLOWED_FRAGMENT_SIZES
from sacf_rl.data_plane.models import ApplicationCryptoProfile


ACTION_SCHEMA_VERSION = 1
CRYPTO_ORDER = (
    ApplicationCryptoProfile.NONE,
    ApplicationCryptoProfile.SM4_CTR,
    ApplicationCryptoProfile.SM4_CBC,
    ApplicationCryptoProfile.SM4_CBC_HMAC_SM3,
    ApplicationCryptoProfile.SM4_GCM,
    ApplicationCryptoProfile.AES_256_GCM,
    ApplicationCryptoProfile.MOCK_AEAD,
)


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """One compression-fragmentation-application-crypto tuple."""

    action_id: int
    compression_id: int
    fragment_size: int
    crypto_profile: ApplicationCryptoProfile

    def to_dict(self) -> dict[str, int | str]:
        value = asdict(self)
        value["crypto_profile"] = self.crypto_profile.value
        return value


class ActionCodec:
    """Enumerate stable Discrete IDs; unsupported profiles remain maskable IDs."""

    def __init__(self) -> None:
        actions: list[ActionSpec] = []
        lookup: dict[tuple[int, int, ApplicationCryptoProfile], int] = {}
        for compression_id in range(4):
            for fragment_size in ALLOWED_FRAGMENT_SIZES:
                for crypto_profile in CRYPTO_ORDER:
                    action_id = len(actions)
                    action = ActionSpec(action_id, compression_id, fragment_size, crypto_profile)
                    actions.append(action)
                    lookup[(compression_id, fragment_size, crypto_profile)] = action_id
        self._actions = tuple(actions)
        self._lookup = lookup

    def __len__(self) -> int:
        return len(self._actions)

    @property
    def schema_hash(self) -> str:
        payload = json.dumps(
            {
                "version": ACTION_SCHEMA_VERSION,
                "fields": ["compression_id", "fragment_size", "application_crypto_profile"],
                "actions": [action.to_dict() for action in self._actions],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def encode(
        self,
        compression_id: int,
        fragment_size: int,
        crypto_profile: ApplicationCryptoProfile | str,
    ) -> int:
        """Encode a tuple or raise instead of silently remapping it."""

        key = (compression_id, fragment_size, ApplicationCryptoProfile(crypto_profile))
        try:
            return self._lookup[key]
        except KeyError as exc:
            raise ValueError(f"action tuple is outside schema: {key}") from exc

    def decode(self, action_id: int) -> ActionSpec:
        """Decode a strict integer Discrete ID."""

        if not isinstance(action_id, int) or isinstance(action_id, bool) or not 0 <= action_id < len(self):
            raise ValueError(f"invalid action_id: {action_id}")
        return self._actions[action_id]

    def validate(self, action_id: int) -> bool:
        try:
            self.decode(action_id)
        except ValueError:
            return False
        return True

    def list_actions(self) -> tuple[ActionSpec, ...]:
        return self._actions

    def iter_ids(self) -> Iterable[int]:
        return range(len(self._actions))

    def save(self, path: str | Path) -> None:
        payload = {
            "version": ACTION_SCHEMA_VERSION,
            "fields": ["compression_id", "fragment_size", "application_crypto_profile"],
            "schema_hash": self.schema_hash,
            "actions": [action.to_dict() for action in self._actions],
        }
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load_and_validate(cls, path: str | Path) -> "ActionCodec":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        codec = cls()
        if raw.get("version") != ACTION_SCHEMA_VERSION or raw.get("schema_hash") != codec.schema_hash:
            raise ValueError("action schema hash mismatch")
        if raw.get("actions") != [action.to_dict() for action in codec.list_actions()]:
            raise ValueError("action IDs or fields changed")
        return codec

