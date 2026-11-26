"""Base-model bake-off harness for the Ride LLM stack (D-132 stage 0, T58)."""

from __future__ import annotations

from vehicle_ml.ride_llm.bakeoff.registry import (
    DEFAULT_REGISTRY_PATH,
    ModelSpec,
    VerificationError,
    load_registry,
    resolve_models,
    sha256_file,
    verify_gguf,
)
from vehicle_ml.ride_llm.bakeoff.runner import (
    BakeoffConfig,
    BakeoffRow,
    render_markdown,
    run_bakeoff,
)

__all__ = [
    "BakeoffConfig",
    "BakeoffRow",
    "DEFAULT_REGISTRY_PATH",
    "ModelSpec",
    "VerificationError",
    "load_registry",
    "render_markdown",
    "resolve_models",
    "run_bakeoff",
    "sha256_file",
    "verify_gguf",
]
