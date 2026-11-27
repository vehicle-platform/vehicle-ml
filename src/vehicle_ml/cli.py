"""CLI for the vehicle-ml data layer."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from vehicle_ml.data.store import KINDS, SessionStore
from vehicle_ml.dataset import build_dataset, write_dataset
from vehicle_ml.evaluate import evaluate, evaluate_seeds, parse_seeds
from vehicle_ml.marks import (
    format_summary,
    label_windows,
    load_marks,
    windows_from_data_dir,
    windows_from_features,
)


def _parse_bands(text: str | None) -> dict[str, list[tuple[float, float]]]:
    if not text:
        return {}
    bands: dict[str, list[tuple[float, float]]] = {}
    current: str | None = None
    for item in text.split(","):
        if ":" in item:
            channel, ranges = item.split(":", 1)
            if not channel or not ranges:
                raise ValueError(f"invalid band {item!r}; expected channel:low-high")
            current = channel
            bands.setdefault(current, [])
        else:
            if current is None:
                raise ValueError(f"invalid band {item!r}; expected channel:low-high")
            ranges = item
        for value in ranges.split(","):
            if "-" not in value:
                raise ValueError(f"invalid band {value!r}; expected low-high")
            low, high = value.split("-", 1)
            bands[current].append((float(low), float(high)))
    return bands


def _parse_holdout(text: str | None) -> tuple[str | None, tuple[float, float] | None]:
    if text is None:
        return None, None
    parts = text.split(":")
    if len(parts) != 3 or not parts[0] or not parts[1] or not parts[2]:
        raise ValueError(f"invalid holdout {text!r}; expected axis:LOW:HIGH")
    axis, low, high = parts
    try:
        band = (float(low), float(high))
    except ValueError:
        raise ValueError(f"invalid holdout {text!r}; LOW and HIGH must be numbers") from None
    return axis, band


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vehicle-ml")
    commands = parser.add_subparsers(dest="command", required=True)

    dataset = commands.add_parser("dataset", help="build a windowed feature dataset")
    dataset.add_argument("--data-dir", required=True)
    dataset.add_argument("--out", required=True)
    dataset.add_argument("--kinds", default="telemetry,imu")
    dataset.add_argument("--channels", default="all")
    dataset.add_argument("--window-ms", type=int, default=2_000)
    dataset.add_argument("--stride-ms", type=int, default=1_000)
    dataset.add_argument("--max-gap-ms", type=int, default=500)
    dataset.add_argument("--seed", type=int, default=0)
    dataset.add_argument("--bands", default=None)

    evaluation = commands.add_parser(
        "evaluate", help="compare the physics and no-physics detectors"
    )
    evaluation.add_argument("--data-dir", required=True)
    evaluation.add_argument("--out", required=True)
    evaluation.add_argument("--config", required=True)
    seed_group = evaluation.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, default=0, help="split seed (default: 0)")
    seed_group.add_argument(
        "--seeds",
        default=None,
        help="comma-separated split seeds, e.g. 0,1,2: one evaluation per seed plus "
        "mean/min/max per metric",
    )
    evaluation.add_argument(
        "--target-false-alarms-per-hour",
        type=float,
        default=1.0,
        help="target false alarms per hour of healthy riding (default: 1.0)",
    )
    evaluation.add_argument("--window-ms", type=int, default=10_000)
    evaluation.add_argument("--stride-ms", type=int, default=5_000)
    evaluation.add_argument("--max-gap-ms", type=int, default=500)
    evaluation.add_argument(
        "--holdout",
        default=None,
        metavar="AXIS:LOW:HIGH",
        help="hold out an operating-point band, e.g. temperature:30:45",
    )
    evaluation.add_argument(
        "--hybrid",
        action="store_true",
        help="add the physics-weighted hybrid score (tuned on validation only)",
    )

    marks_cmd = commands.add_parser(
        "marks",
        help="summarise ride marks and map them onto local windows as weak labels (proposed)",
    )
    marks_cmd.add_argument("--marks", required=True, help="local marks JSONL file")
    source_group = marks_cmd.add_mutually_exclusive_group()
    source_group.add_argument(
        "--features",
        default=None,
        help="local features.parquet with session_id/start_ms/end_ms windows",
    )
    source_group.add_argument(
        "--data-dir",
        default=None,
        help="local vehicle-server data directory to cut windows from",
    )
    marks_cmd.add_argument("--kinds", default="telemetry,imu")
    marks_cmd.add_argument("--channels", default="all")
    marks_cmd.add_argument("--window-ms", type=int, default=2_000)
    marks_cmd.add_argument("--stride-ms", type=int, default=1_000)
    marks_cmd.add_argument("--max-gap-ms", type=int, default=500)
    marks_cmd.add_argument(
        "--before-s",
        type=float,
        default=0.0,
        help="seconds before window start_ms still matched by a mark (inclusive)",
    )
    marks_cmd.add_argument(
        "--after-s",
        type=float,
        default=0.0,
        help="seconds after window end_ms still matched by a mark (inclusive)",
    )
    return parser


def _run_marks(args: argparse.Namespace) -> int:
    try:
        loaded = load_marks(args.marks)
        if args.features is not None:
            windows = windows_from_features(args.features)
        elif args.data_dir is not None:
            kinds = [kind.strip() for kind in args.kinds.split(",") if kind.strip()]
            channels = (
                None
                if args.channels == "all"
                else [name.strip() for name in args.channels.split(",") if name.strip()]
            )
            if channels == []:
                raise ValueError("--channels must name at least one channel or be 'all'")
            windows = windows_from_data_dir(
                args.data_dir,
                kinds=kinds,
                channels=channels,
                window_ms=args.window_ms,
                stride_ms=args.stride_ms,
                max_gap_ms=args.max_gap_ms,
            )
        else:
            windows = []
        result = label_windows(loaded, windows, before_s=args.before_s, after_s=args.after_s)
    except ValueError as exc:
        print(f"vehicle-ml: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"vehicle-ml: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(format_summary(result))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "marks":
        return _run_marks(args)
    if args.command == "evaluate":
        try:
            holdout_axis, holdout_band = _parse_holdout(args.holdout)
            options = {
                "target_false_alarms_per_hour": args.target_false_alarms_per_hour,
                "window_ms": args.window_ms,
                "stride_ms": args.stride_ms,
                "max_gap_ms": args.max_gap_ms,
                "holdout_axis": holdout_axis,
                "holdout_band": holdout_band,
                "hybrid": args.hybrid,
            }
            if args.seeds is not None:
                seeds = parse_seeds(args.seeds)
                result = evaluate_seeds(args.data_dir, args.out, args.config, seeds, **options)
                print(f"wrote {result.json_path} and {result.markdown_path} ({len(seeds)} seeds)")
                return 0
            result = evaluate(args.data_dir, args.out, args.config, seed=args.seed, **options)
        except ValueError as exc:
            print(f"vehicle-ml: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"vehicle-ml: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        mode = "faults" if result.data["faults_present"] else "false alarms only"
        print(f"wrote {result.json_path} and {result.markdown_path} ({mode})")
        return 0

    try:
        kinds = [kind.strip() for kind in args.kinds.split(",") if kind.strip()]
        unknown = [kind for kind in kinds if kind not in KINDS]
        if unknown:
            raise ValueError(f"unknown kinds: {', '.join(unknown)}")
        channels = (
            None
            if args.channels == "all"
            else [name.strip() for name in args.channels.split(",") if name.strip()]
        )
        if channels == []:
            raise ValueError("--channels must name at least one channel or be 'all'")
        bands = _parse_bands(args.bands)
        store = SessionStore(args.data_dir)
        result = build_dataset(
            args.data_dir,
            args.out,
            kinds=kinds,
            channels=channels,
            window_ms=args.window_ms,
            stride_ms=args.stride_ms,
            max_gap_ms=args.max_gap_ms,
            seed=args.seed,
            bands=bands,
        )
        write_dataset(result, args.out, store.sessions(), kinds)
    except ValueError as exc:
        print(f"vehicle-ml: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"vehicle-ml: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        f"wrote {len(result.features)} windows to {args.out} "
        f"({len(result.split['train'])} train sessions)"
    )
    return 0
