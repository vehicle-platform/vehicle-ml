"""Tests for the Ride LLM template dataset scaffold and guards (G1-3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vehicle_ml.defs import faults
from vehicle_ml.ride_llm.data import templates
from vehicle_ml.ride_llm.data.templates import (
    ContaminationError,
    NumberGuardError,
    check_heldout_contamination,
    check_numbers_grounded,
    generate_pairs,
    main,
    ngram_overlap,
    write_jsonl_dataset,
)
from vehicle_ml.ride_llm.eval.heldout.validate import ALLOWED_TOOLS, load_heldout_questions


def test_generate_small_sample_and_write_jsonl(tmp_path: Path) -> None:
    pairs = generate_pairs(per_family=3, seed=7)
    assert len(pairs) > 0
    assert {pair.locale for pair in pairs} == {"en", "tr"}
    for pair in pairs:
        assert pair.tool_call["tool"] in ALLOWED_TOOLS
        check_numbers_grounded(pair.answer, pair.tool_result)

    route_path, answer_path = write_jsonl_dataset(pairs, tmp_path)
    route_rows = [json.loads(line) for line in route_path.read_text(encoding="utf-8").splitlines()]
    answer_rows = [
        json.loads(line) for line in answer_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(route_rows) == len(pairs)
    assert len(answer_rows) == len(pairs)
    assert route_rows[0]["kind"] == "tool_call"
    assert answer_rows[0]["kind"] == "answer"


def test_cli_main_writes_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--out-dir", str(tmp_path), "--per-family", "2", "--seed", "1"])
    assert exit_code == 0
    assert "Wrote" in capsys.readouterr().out
    assert (tmp_path / "route.jsonl").is_file()
    assert (tmp_path / "answer.jsonl").is_file()


def test_number_guard_accepts_grounded_and_rejects_invented() -> None:
    tool_result = {
        "signal": "COOLANT_TEMP",
        "min": 72.0,
        "max": 101.5,
        "flag": True,
        "tags": ["20261118-090000-1234", 5],
    }
    check_numbers_grounded("Coolant went from 72 to 101.5 degC over 5 samples.", tool_result)
    with pytest.raises(NumberGuardError, match="99.9"):
        check_numbers_grounded("Coolant reached 99.9 degC.", tool_result)


def test_contamination_guard_rejects_heldout_overlap() -> None:
    heldout = load_heldout_questions()
    sample_en = heldout["en"]["coolant-1"]
    assert ngram_overlap(sample_en, sample_en) == 1.0
    assert ngram_overlap("", "coolant temp") == 0.0
    with pytest.raises(ContaminationError, match="en:coolant-1"):
        check_heldout_contamination([sample_en], heldout)


def test_complaints_i18n_and_v033_complaints_consumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_displayable = dict(faults.FAULTS["IGN-001"])
    sample_displayable["complaints"] = ("engine cranks without firing",)

    sample_unconfirmed = dict(faults.FAULTS["COL-001"])
    sample_unconfirmed["complaints"] = ("radiator boiling over in traffic",)

    patched_faults = {
        "IGN-001": sample_displayable,
        "COL-001": sample_unconfirmed,
    }

    monkeypatch.setattr(faults, "FAULTS", patched_faults, raising=False)
    monkeypatch.setattr(
        faults,
        "COMPLAINTS_I18N",
        {
            "tr": {
                "IGN-001": ("synthetic locale complaint alpha",),
                "COL-001": ("synthetic locale complaint beta",),
            }
        },
        raising=False,
    )

    pairs = generate_pairs(per_family=4, seed=11)
    tr_symptoms = [p for p in pairs if p.locale == "tr" and p.template_id == "symptom_check"]
    en_symptoms = [p for p in pairs if p.locale == "en" and p.template_id == "symptom_check"]
    assert len(tr_symptoms) == 2
    assert {p.tool_result["kind"] for p in tr_symptoms} == {"catalog_match", "data_only"}
    assert any("engine cranks without firing" in p.question for p in en_symptoms)


def test_signal_unit_rejects_unknown_signal() -> None:
    with pytest.raises(KeyError, match="not found in vehicle_defs"):
        templates._signal_unit("NONEXISTENT_SIGNAL")


def test_first_measurable_signal_fallback() -> None:
    assert templates._first_measurable_signal({"needs": ["sensor.vibration"]}) == "COOLANT_TEMP"
