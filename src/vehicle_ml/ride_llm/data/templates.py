"""Template-only synthetic training pair generator for Ride LLM (G1-3).

Generates (question -> tool_call) and (tool_result -> answer) JSONL pairs using
only Python stdlib, locale template resources, and the generated ``vehicle_defs``
package. Enforces a deterministic number guard and an n-gram contamination check
against the held-out evaluation set.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from vehicle_ml.defs import faults, vehicle_catalog, vehicle_derived
from vehicle_ml.ride_llm.eval.heldout.validate import (
    DEFAULT_HELDOUT_DIR,
    LOCALES,
    load_heldout_questions,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "out"
_LOCALES_DIR = Path(__file__).resolve().parent / "locales"

_NUMBER_RE = re.compile(r"(?:(?<![A-Za-z0-9_])-)?\d+(?:\.\d+)?")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Synthetic sampling ranges (low, high, decimals) used only to draw plausible-looking tool
# results for training pairs. They are NOT vehicle facts: signal names, units and the hard
# physical limits come from vehicle_defs, and `_validate_synthetic_tables` checks at import
# that every key exists there and every range stays inside the defs min/max.
_SYNTHETIC_CATALOG_RANGES: dict[str, tuple[float, float, int]] = {
    "COOLANT_TEMP": (68.0, 112.0, 1),
    "BATTERY_VOLTAGE": (11.6, 14.4, 2),
    "VEHICLE_SPEED": (22.0, 114.0, 1),
    "ENGINE_SPEED": (1400.0, 8200.0, 0),
    "THROTTLE_POS": (8.0, 92.0, 1),
    "INTAKE_AIR_TEMP": (14.0, 48.0, 1),
    "ENGINE_LOAD": (18.0, 88.0, 1),
    "FUEL_LEVEL": (15.0, 95.0, 1),
}

_SYNTHETIC_DERIVED_RANGES: dict[str, tuple[float, float, int]] = {
    "ride_distance": (6.5, 165.0, 1),
    "ride_time": (420.0, 7200.0, 0),
    "ride_stop_count": (1.0, 24.0, 0),
    "ride_idle_time": (45.0, 960.0, 0),
    "ride_warmup_time": (120.0, 540.0, 0),
    "ride_cranking_dip": (9.4, 11.4, 2),
    "ride_over_rev_time": (0.0, 18.0, 1),
    "ride_fuel_consumption": (2.6, 4.4, 2),
}

# Data card topic -> signal binding (synthetic sampling, validated against defs at import).
_DATA_CARD_BINDINGS: tuple[tuple[str, str], ...] = (
    ("coolant", "COOLANT_TEMP"),
    ("battery", "BATTERY_VOLTAGE"),
    ("speed", "VEHICLE_SPEED"),
    ("rpm", "ENGINE_SPEED"),
    ("throttle", "THROTTLE_POS"),
    ("fuel", "FUEL_LEVEL"),
    ("idle", "ride_idle_time"),
    ("stops", "ride_stop_count"),
    ("ride", "ride_distance"),
)


def _defs_limits(name: str) -> tuple[float, float]:
    """Return the (min, max) hard limits of a defs signal; raise KeyError if absent."""
    if name in vehicle_catalog.SIGNALS:
        sig = vehicle_catalog.SIGNALS[name]
        return float(sig["min"]), float(sig["max"])
    if name in vehicle_derived.SIGNALS:
        low, high = vehicle_derived.SIGNALS[name]["range"]
        return float(low), float(high)
    raise KeyError(f"signal {name!r} not found in vehicle_defs")


def _validate_synthetic_tables() -> None:
    """Fail at import if a synthetic table drifts from vehicle_defs (invariant 2)."""
    tables = (_SYNTHETIC_CATALOG_RANGES, _SYNTHETIC_DERIVED_RANGES)
    for table in tables:
        for name, (low, high, _decimals) in table.items():
            limit_low, limit_high = _defs_limits(name)
            if not (limit_low <= low < high <= limit_high):
                raise ValueError(
                    f"synthetic range for {name!r} ({low}, {high}) is outside the "
                    f"vehicle_defs limits ({limit_low}, {limit_high})"
                )
    for _topic, name in _DATA_CARD_BINDINGS:
        if name not in _SYNTHETIC_CATALOG_RANGES and name not in _SYNTHETIC_DERIVED_RANGES:
            raise ValueError(f"data card binding {name!r} has no synthetic range")


_validate_synthetic_tables()


class NumberGuardError(ValueError):
    """Raised when a generated answer contains a number absent from tool_result."""


class ContaminationError(ValueError):
    """Raised when a generated question overlaps too closely with the held-out set."""


@dataclass(frozen=True)
class GeneratedPair:
    """One paired (question -> tool_call) and (tool_result -> answer) training sample."""

    locale: str
    template_id: str
    question: str
    tool_call: dict[str, Any]
    tool_result: dict[str, Any]
    answer: str

    def route_record(self) -> dict[str, Any]:
        return {
            "kind": "tool_call",
            "locale": self.locale,
            "template_id": self.template_id,
            "question": self.question,
            "tool_call": self.tool_call,
        }

    def answer_record(self) -> dict[str, Any]:
        return {
            "kind": "answer",
            "locale": self.locale,
            "template_id": self.template_id,
            "question": self.question,
            "tool_call": self.tool_call,
            "tool_result": self.tool_result,
            "answer": self.answer,
        }


def _normalize_decimal(token: str) -> Decimal | None:
    try:
        return Decimal(token).normalize()
    except InvalidOperation:  # pragma: no cover - regex only yields valid numbers
        return None


def _collect_result_numbers(value: Any, out: set[Decimal]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        dec = _normalize_decimal(str(value))
        if dec is not None:
            out.add(dec)
    elif isinstance(value, str):
        for match in _NUMBER_RE.findall(value):
            dec = _normalize_decimal(match)
            if dec is not None:
                out.add(dec)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_result_numbers(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_result_numbers(item, out)


def check_numbers_grounded(answer: str, tool_result: dict[str, Any]) -> None:
    """Verify every numeric literal in answer appears in tool_result."""
    allowed: set[Decimal] = set()
    _collect_result_numbers(tool_result, allowed)
    ungrounded: list[str] = []
    for match in _NUMBER_RE.findall(answer):
        dec = _normalize_decimal(match)
        if dec is None or dec not in allowed:
            ungrounded.append(match)
    if ungrounded:
        raise NumberGuardError(f"ungrounded numbers in answer: {ungrounded}")


def _ascii_tokens(text: str) -> list[str]:
    lowered = text.lower().replace("\u0131", "i")
    folded = unicodedata.normalize("NFKD", lowered).encode("ascii", "ignore").decode("ascii")
    return _TOKEN_RE.findall(folded)


def _word_ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    width = min(n, len(tokens))
    return {tuple(tokens[idx : idx + width]) for idx in range(len(tokens) - width + 1)}


def ngram_overlap(text_a: str, text_b: str, n: int = 3) -> float:
    """Compute symmetric word n-gram Jaccard overlap between two questions."""
    tok_a = _ascii_tokens(text_a)
    tok_b = _ascii_tokens(text_b)
    if not tok_a or not tok_b:
        return 0.0
    width = min(n, len(tok_a), len(tok_b))
    grams_a = _word_ngrams(tok_a, width)
    grams_b = _word_ngrams(tok_b, width)
    union = grams_a | grams_b
    return len(grams_a & grams_b) / len(union)


def check_heldout_contamination(
    questions: list[str],
    heldout_by_locale: dict[str, dict[str, str]],
    *,
    n: int = 3,
    threshold: float = 0.5,
) -> None:
    """Fail if any generated question has n-gram overlap >= threshold with held-out."""
    heldout_entries: list[tuple[str, str, str]] = [
        (locale, qid, text)
        for locale, mapping in heldout_by_locale.items()
        for qid, text in mapping.items()
    ]
    for question in questions:
        for locale, qid, ref in heldout_entries:
            score = ngram_overlap(question, ref, n=n)
            if score >= threshold:
                raise ContaminationError(
                    f"generated question overlaps heldout {locale}:{qid} "
                    f"(score={score:.3f} >= {threshold}): {question!r}"
                )


def _load_locale_templates(locale: str) -> dict[str, Any]:
    path = _LOCALES_DIR / f"{locale}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):  # pragma: no cover - static resource guard
        raise ValueError(f"locale template file {path.name} must contain a JSON object")
    return data


def _signal_unit(name: str) -> str:
    if name in vehicle_catalog.SIGNALS:
        return str(vehicle_catalog.SIGNALS[name].get("unit", ""))
    if name in vehicle_derived.SIGNALS:
        return str(vehicle_derived.SIGNALS[name].get("unit", ""))
    raise KeyError(f"signal {name!r} not found in vehicle_defs")


def _sample_value(rng: random.Random, low: float, high: float, decimals: int) -> int | float:
    raw = rng.uniform(low, high)
    if decimals == 0:
        return int(round(raw))
    return round(raw, decimals)


def _session_id(rng: random.Random) -> str:
    day = rng.randint(1, 28)
    hour = rng.randint(6, 20)
    tag = rng.randint(1000, 9999)
    return f"202610{day:02d}-{hour:02d}0000-{tag}"


def _build_signal_stats_pairs(
    locale: str,
    tpl: dict[str, Any],
    rng: random.Random,
    per_family: int,
) -> list[GeneratedPair]:
    pairs: list[GeneratedPair] = []
    signals = list(_SYNTHETIC_CATALOG_RANGES)
    questions = tpl["signal_stats"]["questions"]
    for idx in range(per_family):
        sig = signals[idx % len(signals)]
        low, high, dec = _SYNTHETIC_CATALOG_RANGES[sig]
        unit = _signal_unit(sig)
        v_min = _sample_value(rng, low, low + (high - low) * 0.35, dec)
        v_max = _sample_value(rng, low + (high - low) * 0.65, high, dec)
        v_mean = round((v_min + v_max) / 2.0, dec) if dec > 0 else int(round((v_min + v_max) / 2))
        sid = _session_id(rng)
        label = tpl["signal_labels"][sig]
        question = questions[idx % len(questions)].format(signal_label=label, session_id=sid)
        tool_call = {"tool": "compute_signal_stats", "args": {"signal": sig, "session_id": sid}}
        tool_result = {
            "session_id": sid,
            "signal": sig,
            "unit": unit,
            "min": v_min,
            "mean": v_mean,
            "max": v_max,
        }
        answer = tpl["signal_stats"]["answer"].format(
            session_id=sid,
            signal_label=label,
            min=v_min,
            mean=v_mean,
            max=v_max,
            unit=unit,
        )
        pairs.append(
            GeneratedPair(locale, "signal_stats", question, tool_call, tool_result, answer)
        )
    return pairs


def _build_ride_summary_pairs(
    locale: str,
    tpl: dict[str, Any],
    rng: random.Random,
    per_family: int,
) -> list[GeneratedPair]:
    pairs: list[GeneratedPair] = []
    metrics = list(_SYNTHETIC_DERIVED_RANGES)
    questions = tpl["ride_summary"]["questions"]
    for idx in range(per_family):
        metric = metrics[idx % len(metrics)]
        low, high, dec = _SYNTHETIC_DERIVED_RANGES[metric]
        unit = _signal_unit(metric)
        val = _sample_value(rng, low, high, dec)
        sid = _session_id(rng)
        label = tpl["derived_labels"][metric]
        question = questions[idx % len(questions)].format(metric_label=label, session_id=sid)
        tool_call = {"tool": "get_ride_summary", "args": {"session_id": sid}}
        tool_result = {"session_id": sid, metric: val, "unit": unit}
        answer = tpl["ride_summary"]["answer"].format(
            session_id=sid,
            metric_label=label,
            value=val,
            unit=unit,
        )
        pairs.append(
            GeneratedPair(locale, "ride_summary", question, tool_call, tool_result, answer)
        )
    return pairs


def _build_data_card_pairs(
    locale: str,
    tpl: dict[str, Any],
    rng: random.Random,
    per_family: int,
) -> list[GeneratedPair]:
    pairs: list[GeneratedPair] = []
    questions = tpl["data_card"]["questions"]
    for idx in range(per_family):
        topic, metric = _DATA_CARD_BINDINGS[idx % len(_DATA_CARD_BINDINGS)]
        bounds = _SYNTHETIC_CATALOG_RANGES.get(metric) or _SYNTHETIC_DERIVED_RANGES[metric]
        val = _sample_value(rng, *bounds)
        unit = _signal_unit(metric)
        sid = _session_id(rng)
        label = tpl["signal_labels"].get(metric) or tpl["derived_labels"][metric]
        question = questions[idx % len(questions)].format(topic=topic, session_id=sid)
        tool_call = {"tool": "get_data_card", "args": {"topic": topic, "session_id": sid}}
        tool_result = {"session_id": sid, "topic": topic, metric: val, "unit": unit}
        answer = tpl["data_card"]["answer"].format(
            session_id=sid,
            topic=topic,
            metric_label=label,
            value=val,
            unit=unit,
        )
        pairs.append(GeneratedPair(locale, "data_card", question, tool_call, tool_result, answer))
    return pairs


def _build_compare_pairs(
    locale: str,
    tpl: dict[str, Any],
    rng: random.Random,
    per_family: int,
) -> list[GeneratedPair]:
    pairs: list[GeneratedPair] = []
    signals = list(_SYNTHETIC_CATALOG_RANGES)
    questions = tpl["compare_sessions"]["questions"]
    for idx in range(per_family):
        sig = signals[idx % len(signals)]
        low, high, dec = _SYNTHETIC_CATALOG_RANGES[sig]
        unit = _signal_unit(sig)
        val_a = _sample_value(rng, low, high, dec)
        val_b = _sample_value(rng, low, high, dec)
        delta = round(val_b - val_a, dec) if dec > 0 else int(round(val_b - val_a))
        sid_a = _session_id(rng)
        sid_b = _session_id(rng)
        label = tpl["signal_labels"][sig]
        question = questions[idx % len(questions)].format(
            signal_label=label,
            session_a=sid_a,
            session_b=sid_b,
        )
        tool_call = {
            "tool": "compare_sessions",
            "args": {"session_a": sid_a, "session_b": sid_b, "signal": sig},
        }
        tool_result = {
            "signal": sig,
            "unit": unit,
            "session_a": sid_a,
            "session_b": sid_b,
            "mean_a": val_a,
            "mean_b": val_b,
            "delta": delta,
        }
        answer = tpl["compare_sessions"]["answer"].format(
            signal_label=label,
            session_a=sid_a,
            session_b=sid_b,
            val_a=val_a,
            val_b=val_b,
            delta=delta,
            unit=unit,
        )
        pairs.append(
            GeneratedPair(locale, "compare_sessions", question, tool_call, tool_result, answer)
        )
    return pairs


def _build_fault_lookup_pairs(
    locale: str,
    tpl: dict[str, Any],
    per_family: int,
) -> list[GeneratedPair]:
    displayable = [fid for fid, entry in faults.FAULTS.items() if entry.get("displayable")]
    pairs: list[GeneratedPair] = []
    questions = tpl["fault_lookup"]["questions"]
    for idx in range(min(per_family, len(displayable))):
        fid = displayable[idx]
        entry = faults.FAULTS[fid]
        question = questions[idx % len(questions)].format(fault_id=fid)
        tool_call = {"tool": "get_fault", "args": {"fault_id": fid}}
        tool_result = {
            "fault_id": fid,
            "subsystem": entry["subsystem"],
            "advise_stop": bool(entry["advise_stop"]),
            "rider_text": entry["rider_text"],
            "action": entry["action"],
        }
        answer = tpl["fault_lookup"]["answer"].format(
            fault_id=fid,
            subsystem=entry["subsystem"],
            rider_text=entry["rider_text"],
            action=entry["action"],
        )
        pairs.append(
            GeneratedPair(locale, "fault_lookup", question, tool_call, tool_result, answer)
        )
    return pairs


def _complaints_for_locale(locale: str) -> list[tuple[str, str]]:
    """Collect (fault_id, complaint_phrase) pairs from vehicle_defs.faults.

    Only faults with a measurable sampled signal are returned (see
    `_first_measurable_signal`). A locale with no complaints is an error, never ``[]``.
    """
    i18n: dict[str, dict[str, tuple[str, ...]]] = faults.COMPLAINTS_I18N
    if locale in i18n and i18n[locale]:
        raw = [
            (fid, phrase)
            for fid, phrases in i18n[locale].items()
            if fid in faults.FAULTS
            for phrase in phrases
        ]
    elif locale == "en":
        raw = []
        for fid, fault in faults.FAULTS.items():
            raw_complaints = fault.get("complaints")
            if raw_complaints:
                raw.extend((fid, str(phrase)) for phrase in raw_complaints)
            else:
                raw.append((fid, str(fault["root_cause"])))
    else:
        raise ValueError(
            f"vehicle_defs has no complaints for locale {locale!r} "
            f"(COMPLAINTS_I18N locales: {sorted(i18n)}; 'en' comes from FAULTS)"
        )
    entries = [(fid, phrase) for fid, phrase in raw if _measurable_signal(faults.FAULTS[fid])]
    if not entries:
        raise ValueError(f"no measurable complaints available for locale {locale!r}")
    return entries


def _measurable_signal(entry: dict[str, Any]) -> str | None:
    for need in entry.get("needs", []):
        if isinstance(need, str) and need.startswith("did."):
            candidate = need.removeprefix("did.")
            if candidate in _SYNTHETIC_CATALOG_RANGES:
                return candidate
    return None


def _first_measurable_signal(entry: dict[str, Any]) -> str:
    """First ``did.*`` need of a fault that has a synthetic range; error if none."""
    signal = _measurable_signal(entry)
    if signal is None:
        raise LookupError(
            f"fault {entry.get('id')!r} has no measurable signal among "
            f"{sorted(_SYNTHETIC_CATALOG_RANGES)}"
        )
    return signal


def _build_symptom_pairs(
    locale: str,
    tpl: dict[str, Any],
    rng: random.Random,
    per_family: int,
) -> list[GeneratedPair]:
    complaints = _complaints_for_locale(locale)
    pairs: list[GeneratedPair] = []
    for idx in range(min(per_family, len(complaints))):
        fid, phrase = complaints[idx]
        entry = faults.FAULTS[fid]
        sig = _first_measurable_signal(entry)
        val = _sample_value(rng, *_SYNTHETIC_CATALOG_RANGES[sig])
        unit = _signal_unit(sig)
        sid = _session_id(rng)
        label = tpl["signal_labels"][sig]
        tool_call = {"tool": "check_symptom", "args": {"complaint": phrase, "session_id": sid}}
        if entry.get("displayable"):
            qs = tpl["symptom_displayable"]["questions"]
            question = qs[idx % len(qs)].format(complaint=phrase, session_id=sid)
            tool_result = {
                "kind": "catalog_match",
                "session_id": sid,
                "fault_id": fid,
                "complaint": phrase,
                "signal": sig,
                "value": val,
                "unit": unit,
                "rider_text": entry["rider_text"],
                "action": entry["action"],
            }
            answer = tpl["symptom_displayable"]["answer"].format(
                complaint=phrase,
                session_id=sid,
                signal_label=label,
                value=val,
                unit=unit,
                rider_text=entry["rider_text"],
                action=entry["action"],
            )
        else:
            qs = tpl["symptom_data_only"]["questions"]
            question = qs[idx % len(qs)].format(complaint=phrase, session_id=sid)
            tool_result = {
                "kind": "data_only",
                "session_id": sid,
                "complaint": phrase,
                "signal": sig,
                "value": val,
                "unit": unit,
            }
            answer = tpl["symptom_data_only"]["answer"].format(
                session_id=sid,
                signal_label=label,
                value=val,
                unit=unit,
            )
        pairs.append(
            GeneratedPair(locale, "symptom_check", question, tool_call, tool_result, answer)
        )
    return pairs


def _build_explain_pairs(
    locale: str,
    tpl: dict[str, Any],
    rng: random.Random,
    per_family: int,
) -> list[GeneratedPair]:
    pairs: list[GeneratedPair] = []
    signals = list(_SYNTHETIC_CATALOG_RANGES)
    questions = tpl["explain_reading"]["questions"]
    for idx in range(per_family):
        sig = signals[idx % len(signals)]
        low, high, dec = _SYNTHETIC_CATALOG_RANGES[sig]
        unit = _signal_unit(sig)
        typical_low = _sample_value(rng, low, low + (high - low) * 0.3, dec)
        typical_high = _sample_value(rng, low + (high - low) * 0.5, low + (high - low) * 0.75, dec)
        val = _sample_value(rng, low + (high - low) * 0.75, high, dec)
        sid = _session_id(rng)
        label = tpl["signal_labels"][sig]
        question = questions[idx % len(questions)].format(
            signal_label=label,
            value=val,
            unit=unit,
            session_id=sid,
        )
        tool_call = {"tool": "explain_context", "args": {"topic_or_signal": sig, "session_id": sid}}
        tool_result = {
            "session_id": sid,
            "signal": sig,
            "value": val,
            "typical_low": typical_low,
            "typical_high": typical_high,
            "unit": unit,
        }
        answer = tpl["explain_reading"]["answer"].format(
            session_id=sid,
            signal_label=label,
            value=val,
            typical_low=typical_low,
            typical_high=typical_high,
            unit=unit,
        )
        pairs.append(
            GeneratedPair(locale, "explain_reading", question, tool_call, tool_result, answer)
        )
    return pairs


def generate_pairs(
    *,
    locales: tuple[str, ...] = LOCALES,
    per_family: int = 8,
    seed: int = 42,
    heldout_dir: Path | None = None,
    overlap_threshold: float = 0.5,
) -> list[GeneratedPair]:
    """Generate verified template training pairs across locales."""
    rng = random.Random(seed)
    pairs: list[GeneratedPair] = []
    for locale in locales:
        tpl = _load_locale_templates(locale)
        pairs.extend(_build_signal_stats_pairs(locale, tpl, rng, per_family))
        pairs.extend(_build_ride_summary_pairs(locale, tpl, rng, per_family))
        pairs.extend(_build_data_card_pairs(locale, tpl, rng, per_family))
        pairs.extend(_build_compare_pairs(locale, tpl, rng, per_family))
        pairs.extend(_build_fault_lookup_pairs(locale, tpl, per_family))
        pairs.extend(_build_symptom_pairs(locale, tpl, rng, per_family))
        pairs.extend(_build_explain_pairs(locale, tpl, rng, per_family))

    for pair in pairs:
        check_numbers_grounded(pair.answer, pair.tool_result)

    heldout = load_heldout_questions(heldout_dir or DEFAULT_HELDOUT_DIR)
    check_heldout_contamination(
        [pair.question for pair in pairs],
        heldout,
        threshold=overlap_threshold,
    )
    return pairs


def write_jsonl_dataset(
    pairs: list[GeneratedPair],
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Write route.jsonl and answer.jsonl into out_dir."""
    target = out_dir or DEFAULT_OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    route_path = target / "route.jsonl"
    answer_path = target / "answer.jsonl"
    with route_path.open("w", encoding="utf-8") as route_fh:
        for pair in pairs:
            route_fh.write(json.dumps(pair.route_record(), ensure_ascii=False) + "\n")
    with answer_path.open("w", encoding="utf-8") as answer_fh:
        for pair in pairs:
            answer_fh.write(json.dumps(pair.answer_record(), ensure_ascii=False) + "\n")
    return route_path, answer_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating the template dataset."""
    parser = argparse.ArgumentParser(description="Generate Ride LLM template JSONL datasets.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-family", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    pairs = generate_pairs(per_family=args.per_family, seed=args.seed)
    route_path, answer_path = write_jsonl_dataset(pairs, args.out_dir)
    print(f"Wrote {len(pairs)} pairs to {route_path} and {answer_path}", file=sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
