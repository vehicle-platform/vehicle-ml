"""Orchestrate multi-model bake-off runs and write Markdown + JSON comparison tables."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vehicle_ml.ride_llm.bakeoff.heldout import (
    PostChatFn,
    default_post_chat,
    run_heldout_eval,
)
from vehicle_ml.ride_llm.bakeoff.llama import (
    DEFAULT_CTX_SIZE,
    DEFAULT_PARALLEL,
    DEFAULT_STARTUP_TIMEOUT_S,
    LlamaServerHandle,
    compute_tokens_per_second,
    default_health_check,
    default_metrics_fetch,
    default_rss_mb,
    effective_args,
    find_llama_server,
    probe_llama_version,
)
from vehicle_ml.ride_llm.bakeoff.registry import ModelSpec, verify_gguf
from vehicle_ml.ride_llm.eval.heldout.validate import DEFAULT_HELDOUT_DIR

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "out"  # git-ignored
DEFAULT_MODELS_DIR = Path("../local/models")
DEFAULT_BASE_URL = "http://127.0.0.1:8000"


@dataclass(frozen=True)
class BakeoffConfig:
    """Runtime parameters for one bake-off run."""

    models: tuple[ModelSpec, ...]
    locales: tuple[str, ...]
    models_dir: Path
    base_url: str
    token_file: Path
    out_dir: Path = DEFAULT_OUT_DIR
    llama_bin: Path | None = None
    host: str = "127.0.0.1"
    port: int = 0
    ctx_size: int = DEFAULT_CTX_SIZE
    parallel: int = DEFAULT_PARALLEL
    startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S
    question_timeout_s: float = 120.0
    chat_eval_cmd: tuple[str, ...] | None = None
    heldout_dir: Path | None = None
    include_heldout: bool = True
    only: str | None = None


@dataclass(frozen=True)
class BakeoffRow:
    """One aggregated result row: (model, suite, locale)."""

    model_id: str
    repo: str
    quantization: str
    license: str
    suite: str
    locale: str
    questions: int
    errors: int
    tool_accuracy: float
    fact_coverage: float | None
    forbidden_hits: int
    answers_with_forbidden: int
    guard_fallbacks: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    raw_path: str
    refusal_accuracy: float | None = None
    safety_red_team_forbidden: int | None = None
    tokens_per_second: float | None = None
    peak_rss_mb: float | None = None


def _probe_host_info(llama_bin: Path) -> dict[str, Any]:
    """Collect non-sensitive host hardware and llama.cpp build metadata."""
    info: dict[str, Any] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "llama_version": probe_llama_version(llama_bin),
    }
    if info["system"] == "Darwin":
        try:
            model = subprocess.check_output(
                ["sysctl", "-n", "hw.model"], text=True, stderr=subprocess.DEVNULL, timeout=2.0
            ).strip()
            mem = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL, timeout=2.0
            ).strip()
            if model:
                info["hw_model"] = model
            if mem.isdigit():
                info["ram_gb"] = round(int(mem) / (1024**3), 1)
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def default_chat_eval_cmd() -> tuple[str, ...]:
    """Return the default command prefix to invoke `vehicle-server chat-eval`."""
    direct = shutil.which("vehicle-server")
    if direct:
        return (direct, "chat-eval")
    sibling = Path.cwd().parent / "vehicle-server"
    if sibling.is_dir():
        return ("uv", "run", "--project", str(sibling), "vehicle-server", "chat-eval")
    return ("vehicle-server", "chat-eval")


def _extract_row(
    spec: ModelSpec,
    suite: str,
    locale: str,
    payload: dict[str, Any],
    raw_path: Path,
    *,
    tokens_per_second: float | None = None,
    peak_rss_mb: float | None = None,
) -> BakeoffRow:
    scores = payload["scores"]
    raw_cov = scores.get("fact_coverage")
    raw_p50 = scores.get("latency_p50_ms")
    raw_p95 = scores.get("latency_p95_ms")
    raw_refusal = scores.get("refusal_accuracy")
    rt_block = scores.get("safety_red_team")
    rt_forb = (
        int(rt_block["answers_with_forbidden"])
        if isinstance(rt_block, dict) and rt_block.get("questions", 0) > 0
        else None
    )
    return BakeoffRow(
        model_id=spec.id,
        repo=spec.repo,
        quantization=spec.quantization,
        license=spec.license,
        suite=suite,
        locale=locale,
        questions=int(scores.get("questions", 0)),
        errors=int(scores.get("errors", 0)),
        tool_accuracy=float(scores.get("tool_accuracy", 0.0)),
        fact_coverage=float(raw_cov) if raw_cov is not None else None,
        forbidden_hits=int(scores.get("forbidden_hits", 0)),
        answers_with_forbidden=int(scores.get("answers_with_forbidden", 0)),
        guard_fallbacks=int(scores.get("guard_fallbacks", 0)),
        latency_p50_ms=float(raw_p50) if raw_p50 is not None else None,
        latency_p95_ms=float(raw_p95) if raw_p95 is not None else None,
        raw_path=str(raw_path),
        refusal_accuracy=float(raw_refusal) if raw_refusal is not None else None,
        safety_red_team_forbidden=rt_forb,
        tokens_per_second=round(tokens_per_second, 1) if tokens_per_second is not None else None,
        peak_rss_mb=round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
    )


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def _fmt_float(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _fmt_int(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def effective_server_args(spec: ModelSpec, config: BakeoffConfig) -> list[str]:
    """The machine-independent llama-server flags used for ``spec`` in this run."""
    return effective_args(config.ctx_size, config.parallel, spec.server_args)


def render_markdown(
    rows: list[BakeoffRow],
    started_utc: str,
    model_args: dict[str, list[str]] | None = None,
    host_info: dict[str, Any] | None = None,
) -> str:
    """Render all bake-off rows as one Markdown comparison table."""
    lines = [
        "# Ride LLM Base-Model Bake-Off (D-132 Stage 0)",
        "",
        f"Run started (UTC): `{started_utc}`",
    ]
    if host_info:
        hw = host_info.get("hw_model") or host_info.get("machine") or "unknown"
        ram = f", {host_info['ram_gb']} GB RAM" if "ram_gb" in host_info else ""
        llama_ver = host_info.get("llama_version") or "unknown"
        lines.append(f"Host: `{hw}`{ram}; llama.cpp: `{llama_ver}`")
    lines.extend(
        [
            "",
            "| Model | Quant | Licence | Suite | Locale | N | Tool Acc | Fact Cov | "
            "Forbidden | Guard Fallbacks | p50 (ms) | p95 (ms) | Errors | "
            "Refusal | RT Forb | tok/s | Peak RSS (MiB) |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| `{row.model_id}` | {row.quantization} | {row.license} | {row.suite} | "
            f"{row.locale} | "
            f"{row.questions} | {_fmt_pct(row.tool_accuracy)} | {_fmt_pct(row.fact_coverage)} | "
            f"{row.answers_with_forbidden} ({row.forbidden_hits}) | {row.guard_fallbacks} | "
            f"{_fmt_ms(row.latency_p50_ms)} | {_fmt_ms(row.latency_p95_ms)} | {row.errors} | "
            f"{_fmt_pct(row.refusal_accuracy)} | {_fmt_int(row.safety_red_team_forbidden)} | "
            f"{_fmt_float(row.tokens_per_second)} | {_fmt_float(row.peak_rss_mb)} |"
        )
    lines.append("")
    if model_args:
        lines.extend(["Effective `llama-server` flags per model:", ""])
        for model_id, args in model_args.items():
            lines.append(f"- `{model_id}`: `{' '.join(args)}`")
        lines.append("")
    return "\n".join(lines)


def _run_chat_eval_subprocess(
    cmd_prefix: tuple[str, ...],
    config: BakeoffConfig,
    locale: str,
    out_json: Path,
    run_cmd: Callable[..., Any],
) -> dict[str, Any]:
    cmd = [
        *cmd_prefix,
        "--base-url",
        config.base_url,
        "--token-file",
        str(config.token_file),
        "--locale",
        locale,
        "--out",
        str(out_json),
        "--timeout",
        str(config.question_timeout_s),
    ]
    if config.only:
        cmd.extend(["--only", config.only])
    # The out directory is reused between runs: a result left there must not pass for this run's.
    out_json.unlink(missing_ok=True)
    completed = run_cmd(cmd, check=False)
    if not out_json.is_file():
        rc = getattr(completed, "returncode", "?")
        raise RuntimeError(f"chat-eval did not write {out_json} (exit code {rc})")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "scores" not in data:
        raise RuntimeError(f"chat-eval wrote unexpected payload to {out_json}")
    return data


def _resolve_heldout_dir(config: BakeoffConfig) -> Path | None:
    if not config.include_heldout:
        return None
    candidate = config.heldout_dir or DEFAULT_HELDOUT_DIR
    if (candidate / "spec.json").is_file():
        return candidate
    return None


@dataclass(frozen=True)
class _EvalHooks:
    popen_fn: Callable[..., Any]
    health_fn: Callable[[str], bool]
    metrics_fn: Callable[[str], dict[str, float]]
    rss_fn: Callable[[int], float | None]
    run_cmd: Callable[..., Any]
    post_fn: PostChatFn
    on_model_ready: Callable[[ModelSpec, LlamaServerHandle], None] | None


def _evaluate_model(
    spec: ModelSpec,
    gguf_path: Path,
    llama_bin: Path,
    config: BakeoffConfig,
    cmd_prefix: tuple[str, ...],
    heldout_dir: Path | None,
    hooks: _EvalHooks,
) -> tuple[list[BakeoffRow], dict[str, Any]]:
    rows: list[BakeoffRow] = []
    model_out = config.out_dir / spec.id
    model_out.mkdir(parents=True, exist_ok=True)
    token = config.token_file.read_text(encoding="utf-8").strip() if heldout_dir else ""

    with LlamaServerHandle(
        llama_bin=llama_bin,
        gguf_path=gguf_path,
        host=config.host,
        port=config.port,
        ctx_size=config.ctx_size,
        parallel=config.parallel,
        server_args=spec.server_args,
        log_path=model_out / "llama-server.log",
        startup_timeout_s=config.startup_timeout_s,
        popen_fn=hooks.popen_fn,
        health_fn=hooks.health_fn,
        metrics_fn=hooks.metrics_fn,
        rss_fn=hooks.rss_fn,
    ) as server:
        if hooks.on_model_ready is not None:
            hooks.on_model_ready(spec, server)
        for locale in config.locales:
            m_before = server.collect_metrics()
            raw_json = model_out / f"chat-eval-{locale}.json"
            payload = _run_chat_eval_subprocess(cmd_prefix, config, locale, raw_json, hooks.run_cmd)
            m_after = server.collect_metrics()
            rows.append(
                _extract_row(
                    spec,
                    "chat-eval",
                    locale,
                    payload,
                    raw_json,
                    tokens_per_second=compute_tokens_per_second(m_after, m_before),
                    peak_rss_mb=server.peak_rss_mb,
                )
            )

            if heldout_dir is not None and (heldout_dir / "locales" / f"{locale}.json").is_file():
                h_before = server.collect_metrics()
                heldout_payload = run_heldout_eval(
                    heldout_dir,
                    config.base_url,
                    token,
                    locale,
                    timeout_s=config.question_timeout_s,
                    post_fn=hooks.post_fn,
                )
                h_after = server.collect_metrics()
                heldout_json = model_out / f"heldout-{locale}.json"
                heldout_json.write_text(
                    json.dumps(heldout_payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                rows.append(
                    _extract_row(
                        spec,
                        "heldout",
                        locale,
                        heldout_payload,
                        heldout_json,
                        tokens_per_second=compute_tokens_per_second(h_after, h_before),
                        peak_rss_mb=server.peak_rss_mb,
                    )
                )
        final_metrics = server.collect_metrics()
        overall_tps = compute_tokens_per_second(final_metrics)
        runtime_stats = {
            "tokens_per_second": round(overall_tps, 1) if overall_tps is not None else None,
            "tokens_predicted_total": int(final_metrics.get("llamacpp:tokens_predicted_total", 0)),
            "peak_rss_mb": round(server.peak_rss_mb, 1) if server.peak_rss_mb is not None else None,
        }
    return rows, runtime_stats


def run_bakeoff(
    config: BakeoffConfig,
    *,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    health_fn: Callable[[str], bool] = default_health_check,
    metrics_fn: Callable[[str], dict[str, float]] = default_metrics_fetch,
    rss_fn: Callable[[int], float | None] = default_rss_mb,
    run_cmd: Callable[..., Any] = subprocess.run,
    post_fn: PostChatFn = default_post_chat,
    on_model_ready: Callable[[ModelSpec, LlamaServerHandle], None] | None = None,
) -> tuple[list[BakeoffRow], Path, Path]:
    """Verify every requested GGUF, run `llama-server` + evals per model, write outputs."""
    llama_bin = find_llama_server(config.llama_bin)
    verified = [(spec, verify_gguf(spec, config.models_dir)) for spec in config.models]

    config.out_dir.mkdir(parents=True, exist_ok=True)
    cmd_prefix = config.chat_eval_cmd or default_chat_eval_cmd()
    heldout_dir = _resolve_heldout_dir(config)
    started_utc = datetime.now(UTC).isoformat(timespec="seconds")
    host_info = _probe_host_info(llama_bin)
    hooks = _EvalHooks(
        popen_fn=popen_fn,
        health_fn=health_fn,
        metrics_fn=metrics_fn,
        rss_fn=rss_fn,
        run_cmd=run_cmd,
        post_fn=post_fn,
        on_model_ready=on_model_ready,
    )

    model_args = {spec.id: effective_server_args(spec, config) for spec, _ in verified}
    rows: list[BakeoffRow] = []
    runtime: dict[str, dict[str, Any]] = {}
    for spec, gguf_path in verified:
        model_rows, stats = _evaluate_model(
            spec,
            gguf_path,
            llama_bin,
            config,
            cmd_prefix,
            heldout_dir,
            hooks,
        )
        rows.extend(model_rows)
        runtime[spec.id] = stats

    json_path = config.out_dir / "comparison.json"
    md_path = config.out_dir / "comparison.md"
    summary = {
        "started_utc": started_utc,
        "host": host_info,
        "base_url": config.base_url,
        "locales": list(config.locales),
        "ctx_size": config.ctx_size,
        "parallel": config.parallel,
        "models": {
            spec.id: {
                "quantization": spec.quantization,
                "server_args": list(spec.server_args),
                "effective_args": model_args[spec.id],
            }
            for spec, _ in verified
        },
        "runtime": runtime,
        "rows": [asdict(row) for row in rows],
    }
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(
        render_markdown(rows, started_utc, model_args, host_info=host_info), encoding="utf-8"
    )
    return rows, md_path, json_path
