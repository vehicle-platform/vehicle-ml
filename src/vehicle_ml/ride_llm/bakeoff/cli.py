"""CLI entry point for `python -m vehicle_ml.ride_llm.bakeoff`."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from vehicle_ml.ride_llm.bakeoff.llama import (
    DEFAULT_CTX_SIZE,
    DEFAULT_PARALLEL,
    DEFAULT_STARTUP_TIMEOUT_S,
    LlamaServerError,
    LlamaServerHandle,
)
from vehicle_ml.ride_llm.bakeoff.registry import (
    ModelSpec,
    VerificationError,
    load_registry,
    resolve_models,
    verify_gguf,
)
from vehicle_ml.ride_llm.bakeoff.runner import (
    DEFAULT_BASE_URL,
    DEFAULT_MODELS_DIR,
    DEFAULT_OUT_DIR,
    BakeoffConfig,
    run_bakeoff,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vehicle_ml.ride_llm.bakeoff",
        description="Run the Ride LLM base-model bake-off harness (D-132 stage 0).",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Optional custom model registry JSON (defaults to built-in official Qwen list).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-models", help="Print the official GGUF candidate registry.")

    verify_p = sub.add_parser("verify", help="Verify local GGUF files against SHA-256.")
    verify_p.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Model ids/aliases from the registry, or 'all'.",
    )
    verify_p.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory holding downloaded GGUF files (default: ../local/models).",
    )

    run_p = sub.add_parser("run", help="Run llama-server + chat-eval per model and compare.")
    run_p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model ids/aliases from the registry (or 'all').",
    )
    run_p.add_argument(
        "--locales",
        nargs="+",
        choices=("en", "tr"),
        default=["en", "tr"],
        help="Locales to evaluate (default: en tr).",
    )
    run_p.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory holding downloaded GGUF files (default: ../local/models).",
    )
    run_p.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Running vehicle-server base URL (default: http://127.0.0.1:8000).",
    )
    run_p.add_argument(
        "--token-file",
        type=Path,
        required=True,
        help="File holding a vehicle-server user token (never printed).",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for comparison.md, comparison.json and per-model raw files "
        "(default: src/vehicle_ml/ride_llm/bakeoff/out/, git-ignored).",
    )
    run_p.add_argument(
        "--llama-server",
        type=Path,
        default=None,
        help="Path to llama-server binary (or set LLAMA_SERVER_BIN).",
    )
    run_p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for llama-server (default: 127.0.0.1).",
    )
    run_p.add_argument(
        "--port",
        type=int,
        default=0,
        help="Port for llama-server (0 picks a free port; set a fixed port for two-terminal runs).",
    )
    run_p.add_argument("--ctx-size", type=int, default=DEFAULT_CTX_SIZE)
    run_p.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL)
    run_p.add_argument("--startup-timeout", type=float, default=DEFAULT_STARTUP_TIMEOUT_S)
    run_p.add_argument("--timeout", type=float, default=120.0, help="Seconds per question.")
    run_p.add_argument(
        "--chat-eval-cmd",
        default=None,
        help="Override command prefix for `vehicle-server chat-eval`.",
    )
    run_p.add_argument(
        "--heldout-dir",
        type=Path,
        default=None,
        help="Optional run-1 held-out eval directory (auto-detected if present).",
    )
    run_p.add_argument(
        "--skip-heldout",
        action="store_true",
        help="Skip the run-1 held-out set even when present on disk.",
    )
    run_p.add_argument("--only", default=None, help="Comma-separated chat-eval question ids.")
    return parser


def _cmd_list_models(registry: tuple[ModelSpec, ...]) -> int:
    for spec in registry:
        aliases = ", ".join(spec.aliases) if spec.aliases else "-"
        print(
            f"{spec.id}  quant={spec.quantization}  license={spec.license}  "
            f"aliases=[{aliases}]\n"
            f"  repo:   {spec.repo_url}\n"
            f"  file:   {spec.filename} ({spec.size_bytes} bytes)\n"
            f"  sha256: {spec.sha256}"
        )
        if spec.notes:
            print(f"  note:   {spec.notes}")
    return 0


def _cmd_verify(registry: tuple[ModelSpec, ...], args: argparse.Namespace) -> int:
    models = resolve_models(registry, args.models)
    failed = False
    for spec in models:
        try:
            path = verify_gguf(spec, args.models_dir)
            print(f"OK   {spec.id}: {path}")
        except VerificationError as exc:
            print(f"FAIL {spec.id}: {exc}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


def _announce_ready(spec: ModelSpec, server: LlamaServerHandle) -> None:
    print(f"[bakeoff] {spec.id} ready on {server.openai_url} (running evaluations...)")


def _cmd_run(registry: tuple[ModelSpec, ...], args: argparse.Namespace) -> int:
    models = resolve_models(registry, args.models)
    cmd_override = tuple(shlex.split(args.chat_eval_cmd)) if args.chat_eval_cmd else None
    config = BakeoffConfig(
        models=models,
        locales=tuple(args.locales),
        models_dir=args.models_dir,
        base_url=args.base_url,
        token_file=args.token_file,
        out_dir=args.out,
        llama_bin=args.llama_server,
        host=args.host,
        port=args.port,
        ctx_size=args.ctx_size,
        parallel=args.parallel,
        startup_timeout_s=args.startup_timeout,
        question_timeout_s=args.timeout,
        chat_eval_cmd=cmd_override,
        heldout_dir=args.heldout_dir,
        include_heldout=not args.skip_heldout,
        only=args.only,
    )
    rows, md_path, json_path = run_bakeoff(config, on_model_ready=_announce_ready)
    print(f"Wrote {len(rows)} rows -> {md_path} and {json_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        registry = load_registry(args.registry)
        if args.command == "list-models":
            return _cmd_list_models(registry)
        if args.command == "verify":
            return _cmd_verify(registry, args)
        return _cmd_run(registry, args)
    except (ValueError, VerificationError, LlamaServerError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
