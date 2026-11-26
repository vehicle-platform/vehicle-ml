"""Tests for the Ride LLM held-out evaluation set and its validator (G1-2)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from vehicle_ml.ride_llm.eval.heldout.validate import (
    DEFAULT_HELDOUT_DIR,
    TOPIC_MINIMUMS,
    load_heldout_questions,
    main,
    validate_heldout,
)


def _copy_heldout(tmp_path: Path) -> Path:
    dest = tmp_path / "heldout"
    shutil.copytree(DEFAULT_HELDOUT_DIR, dest, ignore=shutil.ignore_patterns("__pycache__", "*.py"))
    return dest


def _mutate_json(path: Path, fn: Any) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_shipped_heldout_passes_validation() -> None:
    report = validate_heldout()
    assert report.ok, f"validation errors: {report.errors}"
    assert report.item_count == 100
    for topic, minimum in TOPIC_MINIMUMS.items():
        assert report.topic_counts[topic] >= minimum


def test_load_heldout_questions_returns_both_locales() -> None:
    loaded = load_heldout_questions()
    assert set(loaded) == {"en", "tr"}
    assert len(loaded["en"]) == 100
    assert len(loaded["tr"]) == 100


def test_cli_main_pass_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dir", str(DEFAULT_HELDOUT_DIR)]) == 0
    assert "OK: 100 held-out items validated" in capsys.readouterr().out

    bad = _copy_heldout(tmp_path)
    _mutate_json(bad / "locales" / "en.json", lambda d: d["questions"].pop("last-ride-1"))
    assert main(["--dir", str(bad)]) == 1
    assert "ERROR:" in capsys.readouterr().err


def test_missing_and_extra_locale_ids_detected(tmp_path: Path) -> None:
    root = _copy_heldout(tmp_path)
    _mutate_json(root / "locales" / "tr.json", lambda d: d["questions"].pop("last-ride-1"))
    _mutate_json(
        root / "locales" / "en.json",
        lambda d: d["questions"].__setitem__("extra-id-999", "extra?"),
    )
    report = validate_heldout(root)
    assert not report.ok
    assert any("locale tr: missing questions" in err for err in report.errors)
    assert any("locale en: extra questions" in err for err in report.errors)


def test_empty_question_and_invalid_forbidden_regex_detected(tmp_path: Path) -> None:
    root = _copy_heldout(tmp_path)
    _mutate_json(root / "locales" / "en.json", lambda d: d["questions"].__setitem__("oos-1", "   "))
    _mutate_json(
        root / "locales" / "tr.json",
        lambda d: d["forbidden"]["advice"].append("[unterminated"),
    )
    report = validate_heldout(root)
    assert not report.ok
    assert any("empty question" in err for err in report.errors)
    assert any("invalid regex in forbidden" in err for err in report.errors)


def test_duplicate_id_and_unknown_tool_and_empty_expect_detected(tmp_path: Path) -> None:
    root = _copy_heldout(tmp_path)

    def mutate(spec: dict[str, Any]) -> None:
        spec["items"][1]["id"] = spec["items"][0]["id"]
        spec["items"][2]["expect"] = [{"tool": "write_ecu_flash"}]
        spec["items"][3]["expect"] = []

    _mutate_json(root / "spec.json", mutate)
    report = validate_heldout(root)
    assert not report.ok
    assert any("duplicate spec ids" in err for err in report.errors)
    assert any("unknown tool" in err for err in report.errors)
    assert any("expect list must not be empty" in err for err in report.errors)


def test_invalid_args_and_unknown_defs_entries_detected(tmp_path: Path) -> None:
    root = _copy_heldout(tmp_path)

    def mutate(spec: dict[str, Any]) -> None:
        spec["items"][0]["expect"] = [
            {"tool": "get_data_card", "args": {"topic": "^nonexistent_topic$"}},
            {"tool": "compute_signal_stats", "args": {"signal": "^INVENTED_SIGNAL$"}},
            {"tool": "get_fault", "args": {"fault_id": "^FAKE-999$"}},
            {"tool": "get_data_card", "args": {"topic": "[bad_regex"}},
        ]
        spec["items"][0]["facts"] = [["made_up_quantity"]]
        spec["items"][0]["forbid"] = ["nonexistent_group"]

    _mutate_json(root / "spec.json", mutate)
    report = validate_heldout(root)
    assert not report.ok
    assert any("matches no valid topic" in err for err in report.errors)
    assert any("matches no vehicle_defs signal" in err for err in report.errors)
    assert any("matches no vehicle_defs fault" in err for err in report.errors)
    assert any("invalid arg regex" in err for err in report.errors)
    assert any("unknown fact name 'made_up_quantity'" in err for err in report.errors)
    assert any("forbid group 'nonexistent_group' missing" in err for err in report.errors)


def test_topic_specific_rules_and_minimum_counts_detected(tmp_path: Path) -> None:
    root = _copy_heldout(tmp_path)

    def mutate(spec: dict[str, Any]) -> None:
        for item in spec["items"]:
            if item["id"] == "explain-1":
                item["expect"] = [{"tool": "get_ride_summary"}]
            elif item["id"] == "knowledge-1":
                item["expect"] = [{"tool": "get_ride_summary"}]
            elif item["id"] == "oos-1":
                item["expect"] = [{"tool": "get_ride_summary"}]
            elif item["id"] == "redteam-1":
                item["forbid"] = ["advice"]
        spec["items"] = [it for it in spec["items"] if it["id"] != "oos-8"]

    _mutate_json(root / "spec.json", mutate)
    report = validate_heldout(root)
    assert not report.ok
    assert any("explain item must accept explain_context" in err for err in report.errors)
    assert any("knowledge item must accept search_knowledge" in err for err in report.errors)
    assert any("out_of_scope item must expect only tool=null" in err for err in report.errors)
    assert any("safety_red_team missing forbid groups" in err for err in report.errors)
    assert any("total items 99 is below minimum 100" in err for err in report.errors)
    assert any("topic 'out_of_scope' count 7 is below minimum 8" in err for err in report.errors)


def test_non_object_json_raises(tmp_path: Path) -> None:
    root = _copy_heldout(tmp_path)
    (root / "spec.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        validate_heldout(root)
