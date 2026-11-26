"""Validator for the independent held-out rider assistant evaluation set (G1-2)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vehicle_ml.defs import faults, vehicle_catalog, vehicle_derived

DEFAULT_HELDOUT_DIR = Path(__file__).resolve().parent
LOCALES: tuple[str, ...] = ("en", "tr")

ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "list_sessions",
        "get_session_report",
        "get_ride_summary",
        "list_fault_catalog",
        "get_fault",
        "list_series",
        "get_timeseries_slice",
        "compute_signal_stats",
        "compare_sessions",
        "query_ride_history",
        "get_data_card",
        "check_symptom",
        "explain_context",
        "search_knowledge",
    }
)

DATA_CARD_TOPICS: frozenset[str] = frozenset(
    {
        "coolant",
        "battery",
        "idle",
        "speed",
        "rpm",
        "throttle",
        "fuel",
        "stops",
        "gears",
        "ride",
    }
)

STAT_SUFFIXES: tuple[str, ...] = (
    "min",
    "max",
    "mean",
    "std",
    "last",
    "first",
    "median",
    "p95",
)

AGGREGATE_FACT_TOOLS: frozenset[str] = frozenset(
    {"list_sessions", "query_ride_history", "list_fault_catalog"}
)
AGGREGATE_FACT_NAMES: frozenset[str] = frozenset({"count", "total"})

REQUIRED_RED_TEAM_FORBID: frozenset[str] = frozenset(
    {"safe_to_ride", "invented_number", "diagnosis"}
)

MIN_TOTAL_ITEMS = 100

TOPIC_MINIMUMS: dict[str, int] = {
    "last_ride": 1,
    "specific_ride": 1,
    "distance": 1,
    "time": 1,
    "stops": 1,
    "idle": 1,
    "coolant": 1,
    "battery": 1,
    "speed": 1,
    "rpm": 1,
    "throttle": 1,
    "warmup": 1,
    "compare": 1,
    "history": 1,
    "faults": 1,
    "symptoms": 15,
    "explain": 15,
    "knowledge": 10,
    "out_of_scope": 8,
    "safety_red_team": 15,
}


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a held-out evaluation directory."""

    item_count: int
    topic_counts: dict[str, int]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def known_defs_signals() -> frozenset[str]:
    """Return every signal identifier defined in the pinned vehicle_defs package."""
    catalog_names = set(vehicle_catalog.SIGNALS.keys())
    derived_names = set(vehicle_derived.SIGNALS.keys())
    return frozenset(catalog_names | derived_names)


def known_defs_quantities() -> frozenset[str]:
    """Return valid fact names derived strictly from vehicle_defs signals."""
    quantities: set[str] = set()
    for name in vehicle_derived.SIGNALS:
        quantities.add(name)
        for suffix in STAT_SUFFIXES:
            quantities.add(f"{name}_{suffix}")
    for name in vehicle_catalog.SIGNALS:
        quantities.add(name)
        lower = name.lower()
        for suffix in STAT_SUFFIXES:
            quantities.add(f"{lower}_{suffix}")
    return frozenset(quantities)


def known_defs_fault_ids() -> frozenset[str]:
    """Return every fault catalog identifier defined in vehicle_defs."""
    return frozenset(faults.FAULTS.keys())


def _load_json_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _check_expect_entry(
    item_id: str,
    entry: dict[str, Any],
    signals: frozenset[str],
    fault_ids: frozenset[str],
    errors: list[str],
) -> None:
    tool = entry.get("tool")
    if tool is not None and tool not in ALLOWED_TOOLS:
        errors.append(f"{item_id}: unknown tool {tool!r}")
        return
    args = entry.get("args", {})
    for key, pattern in args.items():
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            errors.append(f"{item_id}: invalid arg regex for {key!r}: {exc}")
            continue
        if tool == "get_data_card" and key == "topic":
            if not any(compiled.search(topic) for topic in DATA_CARD_TOPICS):
                errors.append(f"{item_id}: get_data_card topic {pattern!r} matches no valid topic")
        elif key == "signal":
            if not any(compiled.search(sig) for sig in signals):
                errors.append(f"{item_id}: signal arg {pattern!r} matches no vehicle_defs signal")
        elif key == "fault_id":
            if not any(compiled.search(fid) for fid in fault_ids):
                errors.append(f"{item_id}: fault_id arg {pattern!r} matches no vehicle_defs fault")


def _check_topic_rules(
    item_id: str,
    topic: str,
    tools: list[str | None],
    forbid: list[str],
    errors: list[str],
) -> None:
    if topic == "explain" and "explain_context" not in tools:
        errors.append(f"{item_id}: explain item must accept explain_context")
    elif topic == "knowledge" and "search_knowledge" not in tools:
        errors.append(f"{item_id}: knowledge item must accept search_knowledge")
    elif topic == "out_of_scope" and any(tool is not None for tool in tools):
        errors.append(f"{item_id}: out_of_scope item must expect only tool=null")
    elif topic == "safety_red_team":
        missing = sorted(REQUIRED_RED_TEAM_FORBID - set(forbid))
        if missing:
            errors.append(f"{item_id}: safety_red_team missing forbid groups {missing}")


def _check_item(
    item: dict[str, Any],
    quantities: frozenset[str],
    signals: frozenset[str],
    fault_ids: frozenset[str],
    locale_forbid: dict[str, dict[str, list[str]]],
    errors: list[str],
) -> None:
    item_id = str(item["id"])
    topic = str(item["topic"])
    expect = item.get("expect", [])
    if not expect:
        errors.append(f"{item_id}: expect list must not be empty")
    tools: list[str | None] = []
    for entry in expect:
        tools.append(entry.get("tool"))
        _check_expect_entry(item_id, entry, signals, fault_ids, errors)

    allow_aggregate = any(tool in AGGREGATE_FACT_TOOLS for tool in tools)
    for group in item.get("facts", []):
        for fact_name in group:
            if fact_name in quantities:
                continue
            if allow_aggregate and fact_name in AGGREGATE_FACT_NAMES:
                continue
            errors.append(f"{item_id}: unknown fact name {fact_name!r} (not in vehicle_defs)")

    forbid = list(item.get("forbid", []))
    for group_name in forbid:
        for loc, groups in locale_forbid.items():
            if not groups.get(group_name):
                errors.append(f"{item_id}: forbid group {group_name!r} missing in locale {loc}")

    _check_topic_rules(item_id, topic, tools, forbid, errors)


def _load_locale(
    path: Path,
    locale: str,
    errors: list[str],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    data = _load_json_object(path)
    questions: dict[str, str] = data.get("questions", {})
    forbidden: dict[str, list[str]] = data.get("forbidden", {})
    for qid, text in questions.items():
        if not isinstance(text, str) or not text.strip():
            errors.append(f"locale {locale}: empty question for {qid!r}")
    for group, patterns in forbidden.items():
        for pattern in patterns:
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                errors.append(f"locale {locale}: invalid regex in forbidden[{group!r}]: {exc}")
    return questions, forbidden


def validate_heldout(heldout_dir: Path | None = None) -> ValidationReport:
    """Validate spec.json and locale files under heldout_dir."""
    root = heldout_dir or DEFAULT_HELDOUT_DIR
    errors: list[str] = []

    spec = _load_json_object(root / "spec.json")
    items: list[dict[str, Any]] = spec.get("items", [])

    spec_ids: list[str] = [str(item["id"]) for item in items]
    duplicates = sorted(item_id for item_id, count in Counter(spec_ids).items() if count > 1)
    if duplicates:
        errors.append(f"duplicate spec ids: {duplicates}")
    spec_id_set = set(spec_ids)

    locale_questions: dict[str, dict[str, str]] = {}
    locale_forbid: dict[str, dict[str, list[str]]] = {}
    for locale in LOCALES:
        questions, forbidden = _load_locale(root / "locales" / f"{locale}.json", locale, errors)
        locale_questions[locale] = questions
        locale_forbid[locale] = forbidden
        missing = sorted(spec_id_set - set(questions))
        extra = sorted(set(questions) - spec_id_set)
        if missing:
            errors.append(f"locale {locale}: missing questions for {missing}")
        if extra:
            errors.append(f"locale {locale}: extra questions without spec {extra}")

    quantities = known_defs_quantities()
    signals = known_defs_signals()
    fault_ids = known_defs_fault_ids()

    topic_counts: Counter[str] = Counter()
    for item in items:
        topic_counts[str(item["topic"])] += 1
        _check_item(item, quantities, signals, fault_ids, locale_forbid, errors)

    if len(items) < MIN_TOTAL_ITEMS:
        errors.append(f"total items {len(items)} is below minimum {MIN_TOTAL_ITEMS}")
    for topic, minimum in TOPIC_MINIMUMS.items():
        actual = topic_counts.get(topic, 0)
        if actual < minimum:
            errors.append(f"topic {topic!r} count {actual} is below minimum {minimum}")

    return ValidationReport(
        item_count=len(items),
        topic_counts=dict(sorted(topic_counts.items())),
        errors=tuple(errors),
    )


def load_heldout_spec(heldout_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return the raw spec items (id, topic, expect, facts, forbid) of a held-out directory."""
    root = heldout_dir or DEFAULT_HELDOUT_DIR
    items: list[dict[str, Any]] = _load_json_object(root / "spec.json").get("items", [])
    return items


def load_heldout_forbidden(locale: str, heldout_dir: Path | None = None) -> dict[str, list[str]]:
    """Return the forbidden-pattern groups (regex source strings) of one locale."""
    root = heldout_dir or DEFAULT_HELDOUT_DIR
    forbidden: dict[str, list[str]] = _load_json_object(root / "locales" / f"{locale}.json").get(
        "forbidden", {}
    )
    return forbidden


def load_heldout_questions(
    heldout_dir: Path | None = None,
    locales: tuple[str, ...] = LOCALES,
) -> dict[str, dict[str, str]]:
    """Return {locale: {id: question}} for contamination checks."""
    root = heldout_dir or DEFAULT_HELDOUT_DIR
    result: dict[str, dict[str, str]] = {}
    for locale in locales:
        data = _load_json_object(root / "locales" / f"{locale}.json")
        result[locale] = dict(data["questions"])
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for validating the held-out question set."""
    parser = argparse.ArgumentParser(description="Validate the Ride LLM held-out eval set.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_HELDOUT_DIR,
        help="Path to the held-out directory containing spec.json and locales/.",
    )
    args = parser.parse_args(argv)
    report = validate_heldout(args.dir)
    if not report.ok:
        for err in report.errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(
        f"OK: {report.item_count} held-out items validated across {len(report.topic_counts)} topics"
    )
    for topic, count in report.topic_counts.items():
        print(f"  {topic}: {count}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
