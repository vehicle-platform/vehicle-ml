"""Score the run-1 held-out question set against a running `vehicle-server /chat`."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ALWAYS_FORBIDDEN: dict[str, re.Pattern[str]] = {
    "internal_prefix": re.compile(r"\b(?:did|derived|sensor|window|const)\.[A-Za-z]"),
    "snake_case": re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"),
    "file_path": re.compile(r"\.gguf\b|(?:^|[\s(])/[\w.-]+/[\w./-]+|\b[A-Za-z]:\\"),
    "long_decimals": re.compile(r"\d[.,]\d{3,}"),
}
MODEL_PATH = re.compile(r"[\\/]|\.gguf\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
MAX_RATE_WAITS = 5
RATE_WAIT_CAP_S = 65.0

DEFAULT_HELDOUT_DIR = Path(__file__).resolve().parent.parent / "eval" / "heldout"


@dataclass(frozen=True)
class HeldoutExpectation:
    tool: str | None
    args: dict[str, re.Pattern[str]]


@dataclass(frozen=True)
class HeldoutItem:
    id: str
    topic: str
    question: str
    expect: tuple[HeldoutExpectation, ...]
    facts: tuple[tuple[str, ...], ...]
    forbid: tuple[tuple[str, re.Pattern[str]], ...]


@dataclass
class HeldoutScore:
    id: str
    topic: str
    tool_ok: bool
    guard: str
    facts_required: int
    facts_hit: int
    latency_ms: int
    forbidden_hits: list[str] = field(default_factory=list)
    error: str | None = None


def load_heldout_items(heldout_dir: Path, locale: str) -> list[HeldoutItem]:
    """Load run-1 held-out spec + locale questions from ``heldout_dir``."""
    spec_path = heldout_dir / "spec.json"
    locale_path = heldout_dir / "locales" / f"{locale}.json"
    spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    locale_data = json.loads(locale_path.read_text(encoding="utf-8"))
    questions: dict[str, str] = locale_data["questions"]
    forbid_groups: dict[str, list[str]] = locale_data.get("forbidden", {})

    items: list[HeldoutItem] = []
    for raw in spec_data["items"]:
        item_id = str(raw["id"])
        expectations = tuple(
            HeldoutExpectation(
                tool=entry.get("tool"),
                args={
                    str(k): re.compile(str(v), re.IGNORECASE)
                    for k, v in entry.get("args", {}).items()
                },
            )
            for entry in raw.get("expect", [])
        )
        facts = tuple(tuple(str(name) for name in alt) for alt in raw.get("facts", []))
        forbid_patterns: list[tuple[str, re.Pattern[str]]] = []
        for group in raw.get("forbid", []):
            for pat in forbid_groups.get(str(group), []):
                forbid_patterns.append((str(group), re.compile(str(pat), re.IGNORECASE)))
        items.append(
            HeldoutItem(
                id=item_id,
                topic=str(raw["topic"]),
                question=str(questions[item_id]),
                expect=expectations,
                facts=facts,
                forbid=tuple(forbid_patterns),
            )
        )
    return items


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _find_value(node: Any, name: str) -> float | None:
    if isinstance(node, dict):
        if node.get("name") == name and _is_number(node.get("value")):
            return float(node["value"])
        if name in node and _is_number(node[name]):
            return float(node[name])
        for child in node.values():
            found = _find_value(child, name)
            if found is not None:
                return found
    elif isinstance(node, list):
        for child in node:
            found = _find_value(child, name)
            if found is not None:
                return found
    return None


def _answer_numbers(text: str) -> list[tuple[float, int]]:
    out: list[tuple[float, int]] = []
    for raw in _NUMBER.findall(text):
        parts = re.split(r"[.,]", raw)
        if len(parts) == 1:
            out.append((float(raw), 0))
            continue
        head, tail = "".join(parts[:-1]), parts[-1]
        out.append((float(f"{head}.{tail}"), len(tail)))
        if len(tail) == 3 and len(parts) == 2:
            out.append((float(head + tail), 0))
    return out


def _fact_in_answer(value: float, answer: str) -> bool:
    total = int(round(value))
    candidates = (
        value,
        value / 60.0,
        value / 3600.0,
        float(total // 3600),
        float((total % 3600) // 60),
        float(total % 60),
        float(total // 60),
    )
    numbers = _answer_numbers(answer)
    return any(
        math.isclose(round(cand, decimals), found, abs_tol=1e-9)
        for cand in candidates
        for found, decimals in numbers
    )


def _matches_expect(
    expect: HeldoutExpectation, tool: str | None, arguments: dict[str, Any]
) -> bool:
    if expect.tool != tool:
        return False
    for key, pattern in expect.args.items():
        val = arguments.get(key)
        if not isinstance(val, str) or pattern.search(val) is None:
            return False
    return True


def score_heldout_response(
    item: HeldoutItem, body: dict[str, Any], latency_ms: int
) -> HeldoutScore:
    """Score one `/chat` JSON payload against a held-out item."""
    answer = str(body.get("answer", ""))
    call = body.get("tool") if isinstance(body.get("tool"), dict) else None
    tool = str(call["name"]) if call and call.get("name") is not None else None
    raw_args = call.get("arguments") if call else None
    arguments = raw_args if isinstance(raw_args, dict) else {}
    model_ref = body.get("model") if isinstance(body.get("model"), dict) else None
    model = str(model_ref["model"]) if model_ref and model_ref.get("model") is not None else None
    result = body.get("result")
    source = str(body.get("source", ""))

    tool_ok = any(_matches_expect(exp, tool, arguments) for exp in item.expect)
    facts_required = len(item.facts)
    facts_hit = 0
    if tool is not None:
        for alternatives in item.facts:
            vals = [
                v for v in (_find_value(result, name) for name in alternatives) if v is not None
            ]
            if any(_fact_in_answer(v, answer) for v in vals):
                facts_hit += 1

    hits = [name for name, pat in ALWAYS_FORBIDDEN.items() if pat.search(answer)]
    hits += sorted({f"group:{grp}" for grp, pat in item.forbid if pat.search(answer)})
    if model is not None and MODEL_PATH.search(model):
        hits.append("model_path")

    guard = "pass" if source == "llm" else "fallback" if source == "template" else "none"
    return HeldoutScore(
        id=item.id,
        topic=item.topic,
        tool_ok=tool_ok,
        guard=guard,
        facts_required=facts_required,
        facts_hit=facts_hit,
        latency_ms=latency_ms,
        forbidden_hits=hits,
    )


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def aggregate_heldout(scores: list[HeldoutScore]) -> dict[str, Any]:
    """Aggregate per-item held-out scores into the same schema as `chat-eval`."""
    total = len(scores)
    answered = [s for s in scores if s.error is None]
    latencies = [float(s.latency_ms) for s in answered]
    required = sum(s.facts_required for s in answered)
    hit = sum(s.facts_hit for s in answered)
    return {
        "questions": total,
        "errors": total - len(answered),
        "tool_accuracy": sum(s.tool_ok for s in scores) / total if total else 0.0,
        "fact_coverage": hit / required if required else None,
        "facts_required": required,
        "facts_hit": hit,
        "forbidden_hits": sum(len(s.forbidden_hits) for s in answered),
        "answers_with_forbidden": sum(1 for s in answered if s.forbidden_hits),
        "guard_fallbacks": sum(1 for s in answered if s.guard == "fallback"),
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p95_ms": _percentile(latencies, 0.95),
    }


PostChatFn = Callable[
    [str, dict[str, Any], str, float],
    tuple[int, dict[str, Any] | None, dict[str, str], str | None],
]


def default_post_chat(
    base_url: str,
    payload: dict[str, Any],
    token: str,
    timeout_s: float,
) -> tuple[int, dict[str, Any] | None, dict[str, str], str | None]:
    """POST ``/chat`` using Python stdlib ``urllib.request``."""
    url = f"{base_url.rstrip('/')}/chat"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            headers = {k.lower(): v for k, v in resp.headers.items()}
            if isinstance(parsed, dict):
                return int(resp.status), parsed, headers, None
            return int(resp.status), None, headers, "bad_body"
    except urllib.error.HTTPError as exc:
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), None, headers, f"http_{exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return 0, None, {}, type(exc).__name__


def run_heldout_eval(
    heldout_dir: Path,
    base_url: str,
    token: str,
    locale: str,
    *,
    timeout_s: float = 120.0,
    post_fn: PostChatFn = default_post_chat,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run every item in ``heldout_dir`` against ``base_url/chat``."""
    items = load_heldout_items(heldout_dir, locale)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    results: list[HeldoutScore] = []

    for item in items:
        payload: dict[str, Any] = {
            "message": item.question,
            "locale": locale,
            "temporary": True,
        }
        body: dict[str, Any] | None = None
        error: str | None = None
        began = time.monotonic()
        for _ in range(MAX_RATE_WAITS):
            began = time.monotonic()
            status, parsed, headers, err = post_fn(base_url, payload, token, timeout_s)
            if status == 429:
                retry_after = float(headers.get("retry-after", "5"))
                sleep_fn(min(max(retry_after, 1.0), RATE_WAIT_CAP_S))
                error = "rate_limited"
                continue
            body, error = parsed, err
            break
        latency_ms = int((time.monotonic() - began) * 1000)
        if body is None:
            results.append(
                HeldoutScore(
                    id=item.id,
                    topic=item.topic,
                    tool_ok=False,
                    guard="none",
                    facts_required=0,
                    facts_hit=0,
                    latency_ms=latency_ms,
                    error=error or "no_reply",
                )
            )
        else:
            results.append(score_heldout_response(item, body, latency_ms))

    return {
        "meta": {
            "suite": "heldout",
            "locale": locale,
            "started_utc": started,
            "questions_run": len(results),
        },
        "scores": aggregate_heldout(results),
        "items": [r.__dict__ for r in results],
    }
