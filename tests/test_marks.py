"""Tests for ride marks weak-label loader, window labeller, and CLI (G8-2, D-133 items 4-5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from vehicle_ml.cli import main as cli_main
from vehicle_ml.marks import (
    UNKNOWN_KIND_BUCKET,
    Mark,
    MarkFormatError,
    label_windows,
    load_marks,
    windows_from_data_dir,
    windows_from_features,
)
from vehicle_ml.windows import Window


def _write_jsonl(path: Path, records: list[dict[str, Any] | str]) -> Path:
    lines = [rec if isinstance(rec, str) else json.dumps(rec) for rec in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _window(session_id: str, start_ms: int, end_ms: int) -> Window:
    return Window(
        session_id=session_id,
        start_ms=start_ms,
        end_ms=end_ms,
        times_ms=np.array([start_ms, end_ms], dtype=np.int64),
        channels={},
    )


def test_load_marks_valid_unknown_kind_note_ignored_and_unmapped(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "marks.jsonl",
        [
            {
                "session_id": "ride-1",
                "mark_id": "m1",
                "offset_s": 12.5,
                "kind": "misfire",
                "has_note": True,
                "note": "private rider text must never be kept",
                "device_time_ms": 17_500,
                "time_kind": "imu",
            },
            {
                "session_id": "ride-1",
                "mark_id": "m2",
                "offset_s": 25.0,
                "kind": "clutch_slip",  # unknown kind -> own bucket ("unknown")
                "has_note": False,
                "device_time_ms": 30_000,
                "time_kind": "telemetry",
            },
            {
                "session_id": "ride-2",
                "mark_id": "m3",
                "offset_s": 5.0,
                "kind": "noise",
                "has_note": False,
                # Missing device_time_ms -> unmapped, never inferred from offset_s.
            },
        ],
    )
    loaded = load_marks(path)
    assert len(loaded) == 3

    assert loaded[0] == Mark(
        session_id="ride-1",
        mark_id="m1",
        kind="misfire",
        device_time_ms=17_500,
        time_kind="imu",
        raw_kind="misfire",
    )
    # Rider note is never stored on Mark.
    assert not hasattr(loaded[0], "note")
    assert "private rider text" not in repr(loaded[0])

    # Unknown kind maps to the neutral "unknown" bucket.
    assert loaded[1].kind == UNKNOWN_KIND_BUCKET
    assert loaded[1].raw_kind == "clutch_slip"

    # Missing device_time_ms stays None even when offset_s is present.
    assert loaded[2].device_time_ms is None
    assert loaded[2].time_kind is None


def test_load_marks_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert load_marks(empty) == []


@pytest.mark.parametrize(
    ("lines", "expected_line", "match"),
    [
        (['{"session_id":"r1","mark_id":"m1","kind":"noise"}', "not-json"], 2, "invalid JSON"),
        (['{"session_id":"r1","mark_id":"m1","kind":"noise"}', ""], 2, "blank line"),
        (["[1, 2, 3]"], 1, "JSON object"),
        (['{"mark_id":"m1","kind":"noise"}'], 1, "session_id"),
        (['{"session_id":"r1","mark_id":"","kind":"noise"}'], 1, "mark_id"),
        (['{"session_id":"r1","mark_id":"m1","kind":""}'], 1, "kind"),
        (
            ['{"session_id":"r1","mark_id":"m1","kind":"noise","device_time_ms":12.5}'],
            1,
            "device_time_ms",
        ),
        (
            ['{"session_id":"r1","mark_id":"m1","kind":"noise","device_time_ms":true}'],
            1,
            "device_time_ms",
        ),
        (
            ['{"session_id":"r1","mark_id":"m1","kind":"noise","time_kind":123}'],
            1,
            "time_kind",
        ),
    ],
)
def test_load_marks_bad_lines_report_line_number(
    tmp_path: Path, lines: list[str], expected_line: int, match: str
) -> None:
    path = _write_jsonl(tmp_path / "bad.jsonl", lines)
    with pytest.raises(MarkFormatError, match=match) as exc_info:
        load_marks(path)
    assert exc_info.value.line_number == expected_line
    assert f":{expected_line}:" in str(exc_info.value)


def test_label_windows_edges_tolerances_multi_mark_unmatched_and_unmapped() -> None:
    windows = [
        _window("s1", 10_000, 12_000),  # idx 0
        _window("s1", 15_000, 17_000),  # idx 1
    ]
    marks = [
        # Exact left edge of window 0 (no tolerance needed).
        Mark("s1", "edge-start", "misfire", 10_000),
        # Exact right edge of window 0 (second mark on window 0 -> multi_mark).
        Mark("s1", "edge-end", "vibration", 12_000),
        # 1 ms outside window 1 on the left without tolerance; hits with before_s=1.0.
        Mark("s1", "tol-before", "noise", 14_000),
        # 1 s outside window 1 on the right; hits with after_s=1.0.
        Mark("s1", "tol-after", "rough_road", 18_000),
        # Far outside every window in s1.
        Mark("s1", "outside", "traffic", 50_000),
        # Session with no windows at all.
        Mark("s-missing", "no-windows", "other", 11_000),
        # Unmapped record (device_time_ms is None).
        Mark("s1", "unmapped", UNKNOWN_KIND_BUCKET, None, raw_kind="future_kind"),
    ]

    # Without tolerance: only edge-start and edge-end match window 0.
    no_tol = label_windows(marks, windows, before_s=0.0, after_s=0.0)
    assert no_tol.total_marks == 7
    assert no_tol.mapped_marks == 6
    assert no_tol.unmapped_marks == 1
    assert no_tol.matched_marks == 2
    assert no_tol.unmatched_marks == 4
    assert no_tol.multi_mark_windows == 1
    assert sum(no_tol.counts_by_kind.values()) == no_tol.total_marks
    assert sum(no_tol.matched_counts_by_kind.values()) == no_tol.matched_marks
    assert no_tol.labels[0].kinds == ("misfire", "vibration")
    assert no_tol.labels[0].mark_ids == ("edge-start", "edge-end")
    assert no_tol.labels[0].mark_count == 2
    assert no_tol.labels[1].mark_count == 0

    # With before_s=1.0, after_s=1.0: exact tolerance edges (14_000 and 18_000) match window 1.
    with_tol = label_windows(marks, windows, before_s=1.0, after_s=1.0)
    assert with_tol.matched_marks == 4
    assert with_tol.unmatched_marks == 2  # outside + no-windows
    assert with_tol.unmapped_marks == 1
    assert with_tol.multi_mark_windows == 2
    assert with_tol.labels[1].kinds == ("noise", "rough_road")
    assert with_tol.labels[1].mark_ids == ("tol-before", "tol-after")

    # 1 ms past tolerance edge must not match.
    just_outside = [
        Mark("s1", "too-early", "noise", 13_999),
        Mark("s1", "too-late", "noise", 18_001),
    ]
    res_miss = label_windows(just_outside, [windows[1]], before_s=1.0, after_s=1.0)
    assert res_miss.matched_marks == 0
    assert res_miss.unmatched_marks == 2


def test_label_windows_rejects_negative_tolerance() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        label_windows([], [], before_s=-0.1, after_s=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        label_windows([], [], before_s=0.0, after_s=float("nan"))


def test_cli_marks_with_features_and_data_dir_and_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    marks_path = _write_jsonl(
        tmp_path / "marks.jsonl",
        [
            {
                "session_id": "s1",
                "mark_id": "m1",
                "kind": "misfire",
                "offset_s": 1.0,
                "has_note": True,
                "note": "secret note text",
                "device_time_ms": 6_000,
                "time_kind": "telemetry",
            },
            {
                "session_id": "s1",
                "mark_id": "m2",
                "kind": "custom_kind",
                "offset_s": 50.0,
                "has_note": False,
                "device_time_ms": 99_000,
                "time_kind": "telemetry",
            },
            {
                "session_id": "s2",
                "mark_id": "m3",
                "kind": "noise",
                "offset_s": 2.0,
                "has_note": False,
            },
        ],
    )
    features_path = tmp_path / "features.parquet"
    pd.DataFrame(
        {
            "session_id": ["s1", "s1"],
            "start_ms": [5_000, 7_000],
            "end_ms": [7_000, 9_000],
        }
    ).to_parquet(features_path, index=False)

    assert len(windows_from_features(features_path)) == 2

    rc = cli_main(
        [
            "marks",
            "--marks",
            str(marks_path),
            "--features",
            str(features_path),
            "--before-s",
            "0.5",
            "--after-s",
            "0.5",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "marks: 3 (mapped: 2, matched: 1, unmatched: 1, unmapped: 1)" in out
    assert "misfire: 1 (matched: 1)" in out
    assert "noise: 1 (matched: 0)" in out
    assert "unknown: 1 (matched: 0)" in out
    assert "secret note text" not in out

    # Marks-only invocation (no windows) succeeds and reports all mapped marks as unmatched.
    rc_only = cli_main(["marks", "--marks", str(marks_path)])
    assert rc_only == 0
    assert "unmatched: 2, unmapped: 1" in capsys.readouterr().out

    # Empty marks file prints (none).
    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("", encoding="utf-8")
    assert cli_main(["marks", "--marks", str(empty_path)]) == 0
    assert "(none)" in capsys.readouterr().out

    # Bad marks file returns exit code 2 with line number on stderr.
    bad_path = _write_jsonl(tmp_path / "bad.jsonl", ["{bad json"])
    rc_bad = cli_main(["marks", "--marks", str(bad_path)])
    assert rc_bad == 2
    assert ":1:" in capsys.readouterr().err

    # Missing features columns raises ValueError -> exit code 2.
    bad_feat = tmp_path / "bad_features.parquet"
    pd.DataFrame({"session_id": ["s1"]}).to_parquet(bad_feat, index=False)
    rc_feat = cli_main(["marks", "--marks", str(marks_path), "--features", str(bad_feat)])
    assert rc_feat == 2
    assert "missing column" in capsys.readouterr().err


def test_windows_from_data_dir_and_cli_with_synthetic_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.synthetic import make_data_dir

    data_dir = make_data_dir(tmp_path / "store")
    windows = windows_from_data_dir(data_dir, kinds=("telemetry", "imu"))
    assert len(windows) > 0
    first = windows[0]

    marks_path = _write_jsonl(
        tmp_path / "store-marks.jsonl",
        [
            {
                "session_id": first.session_id,
                "mark_id": "m-hit",
                "kind": "vibration",
                "device_time_ms": first.start_ms,
                "time_kind": "imu",
            }
        ],
    )
    rc = cli_main(
        [
            "marks",
            "--marks",
            str(marks_path),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "marks: 1 (mapped: 1, matched: 1, unmatched: 0, unmapped: 0)" in out
    assert "vibration: 1 (matched: 1)" in out


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
def test_a_unicode_line_separator_in_a_note_does_not_split_the_record(
    tmp_path: Path, separator: str
) -> None:
    """vehicle-server exports with ensure_ascii=False, so these reach the file unescaped."""
    record = {
        "session_id": "ride-1",
        "mark_id": "m1",
        "kind": "noise",
        "note": f"first{separator}second",
        "device_time_ms": 10,
    }
    path = tmp_path / "marks.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    assert [mark.mark_id for mark in load_marks(path)] == ["m1"]
