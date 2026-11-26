"""Model registry and SHA-256 verification for GGUF bake-off candidates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "models.json"
_HASH_CHUNK_BYTES = 1024 * 1024


class VerificationError(RuntimeError):
    """Raised when a local GGUF file is missing or fails its SHA-256 check."""


@dataclass(frozen=True)
class ModelSpec:
    """One official GGUF model entry in the bake-off registry."""

    id: str
    aliases: tuple[str, ...]
    repo: str
    repo_url: str
    filename: str
    download_url: str
    quantization: str
    size_bytes: int
    sha256: str
    license: str
    notes: str = ""
    server_args: tuple[str, ...] = ()

    def matches(self, name: str) -> bool:
        key = name.strip().lower()
        return key == self.id.lower() or any(key == alias.lower() for alias in self.aliases)


def _parse_entry(raw: dict[str, Any]) -> ModelSpec:
    aliases_raw = raw.get("aliases", [])
    if not isinstance(aliases_raw, list):
        raise ValueError(f"model {raw.get('id')!r}: aliases must be a list")
    server_args_raw = raw.get("server_args", [])
    if not isinstance(server_args_raw, list) or not all(
        isinstance(arg, str) and arg for arg in server_args_raw
    ):
        raise ValueError(
            f"model {raw.get('id')!r}: server_args must be a list of non-empty strings"
        )
    sha = str(raw["sha256"]).strip().lower()
    if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
        raise ValueError(f"model {raw.get('id')!r}: invalid sha256 {sha!r}")
    return ModelSpec(
        id=str(raw["id"]),
        aliases=tuple(str(a) for a in aliases_raw),
        repo=str(raw["repo"]),
        repo_url=str(raw["repo_url"]),
        filename=str(raw["filename"]),
        download_url=str(raw["download_url"]),
        quantization=str(raw["quantization"]),
        size_bytes=int(raw["size_bytes"]),
        sha256=sha,
        license=str(raw["license"]),
        notes=str(raw.get("notes", "")),
        server_args=tuple(server_args_raw),
    )


def load_registry(path: Path | None = None) -> tuple[ModelSpec, ...]:
    """Load the official GGUF model registry from JSON."""
    registry_path = path or DEFAULT_REGISTRY_PATH
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    raw_models = payload.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError(f"{registry_path}: 'models' must be a non-empty list")
    specs = tuple(_parse_entry(entry) for entry in raw_models)
    seen: set[str] = set()
    for spec in specs:
        for key in (spec.id.lower(), *(a.lower() for a in spec.aliases)):
            if key in seen:
                raise ValueError(f"{registry_path}: duplicate model id/alias {key!r}")
            seen.add(key)
    return specs


def resolve_models(
    registry: tuple[ModelSpec, ...],
    requested: list[str] | tuple[str, ...] | None,
) -> tuple[ModelSpec, ...]:
    """Resolve CLI model names (ids or aliases); empty or ['all'] returns all."""
    if not requested or (len(requested) == 1 and requested[0].strip().lower() == "all"):
        return registry
    resolved: list[ModelSpec] = []
    seen_ids: set[str] = set()
    available = ", ".join(spec.id for spec in registry)
    for token in requested:
        match = next((spec for spec in registry if spec.matches(token)), None)
        if match is None:
            raise ValueError(f"unknown model {token!r}; available: {available}")
        if match.id not in seen_ids:
            resolved.append(match)
            seen_ids.add(match.id)
    return tuple(resolved)


def sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_gguf(spec: ModelSpec, models_dir: Path) -> Path:
    """Verify that ``models_dir / spec.filename`` exists and matches its SHA-256."""
    gguf_path = models_dir / spec.filename
    if not gguf_path.is_file():
        raise VerificationError(
            f"missing GGUF for {spec.id}: expected {gguf_path}. "
            f"Download from {spec.download_url} into {models_dir}."
        )
    actual = sha256_file(gguf_path)
    if actual != spec.sha256:
        raise VerificationError(
            f"SHA-256 mismatch for {gguf_path}: expected {spec.sha256}, got {actual}"
        )
    return gguf_path
