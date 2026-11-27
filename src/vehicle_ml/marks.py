"""Ride event marks as weak window labels (proposed, D-133 items 4-5, card T65).

**Proposed** offline labelling layer for `vehicle-ml`. Consumes the JSONL export produced by
`vehicle-server marks export` (D-133 item 5) and maps each mark onto existing `Window` objects
on the raw `device_time_ms` axis.

Rules (D-133 items 4-5):
- Marks are weak, rider-consented labels only: never ground truth and never a safety input.
- Every JSONL line is validated; a malformed line raises `MarkFormatError` naming its 1-based
  line number and is never skipped silently.
- Any non-empty `kind` not in `KNOWN_MARK_KINDS` is bucketed under `UNKNOWN_KIND_BUCKET`
  (`"unknown"`) so per-kind totals reconcile with the total mark count.
- `note` is ignored even when present in the JSONL file: training never reads rider free text.
- Clock mapping is owned by `vehicle-server` (D-133 item 5). A record without an integer
  `device_time_ms` is counted as `unmapped` and is never mapped from `offset_s`.
- A window `w` is labelled by a mapped mark `m` when `m.session_id == w.session_id` and
  `w.start_ms - before_s * 1000 <= m.device_time_ms <= w.end_ms + after_s * 1000`
  (both ends inclusive).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from vehicle_ml.data.store import KINDS, SessionStore
from vehicle_ml.dataset import _kind_frames
from vehicle_ml.windows import TIME_COLUMN, Window, align_frames, make_windows

KNOWN_MARK_KINDS: tuple[str, ...] = (
    "misfire",
    "noise",
    "vibration",
    "warning_light",
    "rough_road",
    "traffic",
    "other",
)
UNKNOWN_KIND_BUCKET = "unknown"
_KNOWN_KIND_SET = frozenset(KNOWN_MARK_KINDS)


class MarkFormatError(ValueError):
    """Raised when a marks JSONL file contains a malformed line or invalid field."""

    def __init__(self, path: Path, line_number: int, message: str) -> None:
        self.path = path
        self.line_number = line_number
        super().__init__(f"{path}:{line_number}: {message}")


@dataclass(frozen=True)
class Mark:
    """One validated ride mark record (rider `note` is intentionally absent)."""

    session_id: str
    mark_id: str
    kind: str  # canonical bucket: one of KNOWN_MARK_KINDS or UNKNOWN_KIND_BUCKET
    device_time_ms: int | None
    time_kind: str | None = None
    raw_kind: str = ""


@dataclass(frozen=True)
class WindowLabel:
    """Weak label assignment for one `Window`."""

    session_id: str
    start_ms: int
    end_ms: int
    kinds: tuple[str, ...]
    mark_ids: tuple[str, ...]
    mark_count: int


@dataclass(frozen=True)
class LabelingResult:
    """Per-window weak labels plus reconciling mark and window summary counts."""

    labels: list[WindowLabel]
    total_marks: int
    mapped_marks: int
    unmapped_marks: int
    matched_marks: int
    unmatched_marks: int
    multi_mark_windows: int
    counts_by_kind: dict[str, int]
    matched_counts_by_kind: dict[str, int]


def _require_non_empty_str(record: dict[str, Any], field: str, path: Path, line_number: int) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise MarkFormatError(path, line_number, f"{field!r} must be a non-empty string")
    return value.strip()


def _parse_optional_device_time(record: dict[str, Any], path: Path, line_number: int) -> int | None:
    if "device_time_ms" not in record or record["device_time_ms"] is None:
        return None
    value = record["device_time_ms"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise MarkFormatError(path, line_number, "'device_time_ms' must be an integer when set")
    return value


def _parse_optional_time_kind(record: dict[str, Any], path: Path, line_number: int) -> str | None:
    if "time_kind" not in record or record["time_kind"] is None:
        return None
    value = record["time_kind"]
    if not isinstance(value, str) or not value.strip():
        raise MarkFormatError(path, line_number, "'time_kind' must be a non-empty string when set")
    return value.strip()


def _parse_line(raw_line: str, path: Path, line_number: int) -> Mark:
    try:
        parsed = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise MarkFormatError(path, line_number, f"invalid JSON: {exc.msg}") from None
    if not isinstance(parsed, dict):
        raise MarkFormatError(path, line_number, "expected a JSON object")

    session_id = _require_non_empty_str(parsed, "session_id", path, line_number)
    mark_id = _require_non_empty_str(parsed, "mark_id", path, line_number)
    raw_kind = _require_non_empty_str(parsed, "kind", path, line_number)
    canonical_kind = raw_kind if raw_kind in _KNOWN_KIND_SET else UNKNOWN_KIND_BUCKET
    device_time_ms = _parse_optional_device_time(parsed, path, line_number)
    time_kind = _parse_optional_time_kind(parsed, path, line_number)
    # Intentionally ignore `note` (and `offset_s`): training never reads rider text, and
    # `offset_s` is display-only (D-133 item 5).
    return Mark(
        session_id=session_id,
        mark_id=mark_id,
        kind=canonical_kind,
        device_time_ms=device_time_ms,
        time_kind=time_kind,
        raw_kind=raw_kind,
    )


def load_marks(path: str | Path) -> list[Mark]:
    """Load and validate every JSONL line from `path` into `Mark` records.

    An empty file returns `[]`. Any invalid line raises `MarkFormatError` with its 1-based line
    number. Unknown `kind` values are bucketed under `UNKNOWN_KIND_BUCKET`. Rider `note` fields
    are ignored. Records missing `device_time_ms` keep `device_time_ms=None` (never inferred
    from `offset_s`).
    """
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if text == "":
        return []
    marks: list[Mark] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise MarkFormatError(file_path, line_number, "blank line is not valid JSONL")
        marks.append(_parse_line(line, file_path, line_number))
    return marks


def label_windows(
    marks: Sequence[Mark],
    windows: Sequence[Window],
    before_s: float = 0.0,
    after_s: float = 0.0,
) -> LabelingResult:
    """Assign weak labels to `Window` objects using inclusive tolerance bounds on `device_time_ms`.

    A window matches a mark when `mark.session_id == window.session_id` and
    `window.start_ms - before_s * 1000 <= mark.device_time_ms <= window.end_ms + after_s * 1000`.
    """
    if not math.isfinite(before_s) or not math.isfinite(after_s) or before_s < 0 or after_s < 0:
        raise ValueError("before_s and after_s must be finite non-negative numbers")

    before_ms = before_s * 1000.0
    after_ms = after_s * 1000.0

    by_session: dict[str, list[tuple[int, Window]]] = {}
    for idx, window in enumerate(windows):
        by_session.setdefault(window.session_id, []).append((idx, window))

    per_window_kinds: list[list[str]] = [[] for _ in windows]
    per_window_ids: list[list[str]] = [[] for _ in windows]

    counts_by_kind: dict[str, int] = {}
    matched_counts_by_kind: dict[str, int] = {}
    unmapped_marks = 0
    matched_marks = 0
    unmatched_marks = 0

    for mark in marks:
        counts_by_kind[mark.kind] = counts_by_kind.get(mark.kind, 0) + 1
        if mark.device_time_ms is None:
            unmapped_marks += 1
            continue

        hits = 0
        for idx, window in by_session.get(mark.session_id, ()):
            low = window.start_ms - before_ms
            high = window.end_ms + after_ms
            if low <= mark.device_time_ms <= high:
                per_window_kinds[idx].append(mark.kind)
                per_window_ids[idx].append(mark.mark_id)
                hits += 1

        if hits == 0:
            unmatched_marks += 1
        else:
            matched_marks += 1
            matched_counts_by_kind[mark.kind] = matched_counts_by_kind.get(mark.kind, 0) + 1

    labels: list[WindowLabel] = []
    multi_mark_windows = 0
    for idx, window in enumerate(windows):
        kinds = tuple(sorted(set(per_window_kinds[idx])))
        ids = tuple(per_window_ids[idx])
        mark_count = len(ids)
        if mark_count > 1:
            multi_mark_windows += 1
        labels.append(
            WindowLabel(
                session_id=window.session_id,
                start_ms=window.start_ms,
                end_ms=window.end_ms,
                kinds=kinds,
                mark_ids=ids,
                mark_count=mark_count,
            )
        )

    total_marks = len(marks)
    mapped_marks = total_marks - unmapped_marks
    return LabelingResult(
        labels=labels,
        total_marks=total_marks,
        mapped_marks=mapped_marks,
        unmapped_marks=unmapped_marks,
        matched_marks=matched_marks,
        unmatched_marks=unmatched_marks,
        multi_mark_windows=multi_mark_windows,
        counts_by_kind=counts_by_kind,
        matched_counts_by_kind=matched_counts_by_kind,
    )


def windows_from_features(features_path: str | Path) -> list[Window]:
    """Build lightweight `Window` descriptors from a local `features.parquet` file."""
    frame = pd.read_parquet(features_path)
    required = ("session_id", "start_ms", "end_ms")
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"features file is missing column(s): {', '.join(missing)}")
    empty_times = np.array([], dtype=np.int64)
    windows: list[Window] = []
    for session_id, start_ms, end_ms in zip(
        frame["session_id"].tolist(),
        frame["start_ms"].tolist(),
        frame["end_ms"].tolist(),
        strict=True,
    ):
        windows.append(
            Window(
                session_id=str(session_id),
                start_ms=int(start_ms),
                end_ms=int(end_ms),
                times_ms=empty_times,
                channels={},
            )
        )
    return windows


def windows_from_data_dir(
    data_dir: str | Path,
    *,
    kinds: Sequence[str] = ("telemetry", "imu"),
    channels: Sequence[str] | None = None,
    window_ms: int = 2_000,
    stride_ms: int = 1_000,
    max_gap_ms: int = 500,
) -> list[Window]:
    """Cut `Window` objects directly from a local `vehicle-server` data directory."""
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise ValueError(f"unknown kinds: {', '.join(unknown)}")
    if not kinds:
        raise ValueError("at least one kind is required")
    store = SessionStore(data_dir)
    sessions = store.sessions()
    all_windows: list[Window] = []
    for session_id in [str(sid) for sid in sessions["session_id"]]:
        frames, _ = _kind_frames(store, session_id, kinds, channels)
        if not frames:
            continue
        base_kind = max(frames, key=lambda kind: (len(frames[kind]), -KINDS.index(kind)))
        combined = frames[base_kind].copy()
        used_channels = [
            str(col) for col in combined.columns if col not in {"session_id", TIME_COLUMN}
        ]
        for kind, frame in frames.items():
            if kind == base_kind:
                continue
            extra = [str(col) for col in frame.columns if col not in {"session_id", TIME_COLUMN}]
            aligned = align_frames(combined, frame, extra, tolerance_ms=max_gap_ms)
            for col in extra:
                combined[col] = aligned[col]
            used_channels.extend(extra)
        windows, _ = make_windows(
            combined,
            used_channels,
            window_ms=window_ms,
            stride_ms=stride_ms,
            max_gap_ms=max_gap_ms,
        )
        all_windows.extend(windows)
    return all_windows


def format_summary(result: LabelingResult) -> str:
    """Format a plain-text CLI summary of weak-label counts."""
    lines = [
        f"marks: {result.total_marks} "
        f"(mapped: {result.mapped_marks}, matched: {result.matched_marks}, "
        f"unmatched: {result.unmatched_marks}, unmapped: {result.unmapped_marks})",
        f"windows: {len(result.labels)} "
        f"(labelled: {sum(1 for item in result.labels if item.mark_count > 0)}, "
        f"multi_mark: {result.multi_mark_windows})",
        "counts_by_kind:",
    ]
    ordered_kinds = [
        kind for kind in (*KNOWN_MARK_KINDS, UNKNOWN_KIND_BUCKET) if kind in result.counts_by_kind
    ]
    for kind in sorted(result.counts_by_kind):
        if kind not in ordered_kinds:
            ordered_kinds.append(kind)
    if not ordered_kinds:
        lines.append("  (none)")
    else:
        for kind in ordered_kinds:
            total = result.counts_by_kind[kind]
            matched = result.matched_counts_by_kind.get(kind, 0)
            lines.append(f"  {kind}: {total} (matched: {matched})")
    return "\n".join(lines)
