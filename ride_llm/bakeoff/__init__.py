"""Top-level command shim delegating to `vehicle_ml.ride_llm.bakeoff`."""

from vehicle_ml.ride_llm.bakeoff import (
    BakeoffConfig,
    BakeoffRow,
    ModelSpec,
    VerificationError,
    load_registry,
    render_markdown,
    resolve_models,
    run_bakeoff,
    sha256_file,
    verify_gguf,
)

__all__ = [
    "BakeoffConfig",
    "BakeoffRow",
    "ModelSpec",
    "VerificationError",
    "load_registry",
    "render_markdown",
    "resolve_models",
    "run_bakeoff",
    "sha256_file",
    "verify_gguf",
]
