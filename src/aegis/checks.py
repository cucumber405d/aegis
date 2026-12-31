"""Deterministic answer checks. FAIL escalates once, WARN is only reported."""

from __future__ import annotations

import json
import re
from collections import Counter

from .types import Assessment, CallResult, CheckResult, RouteRequest, Severity, TaskType

_FENCE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)
_CODE = re.compile(r"```.*?```", re.DOTALL)


def check_answer(req: RouteRequest, assessment: Assessment, call: CallResult) -> tuple[CheckResult, ...]:
    text = call.text.strip()
    results = [
        CheckResult(name="not-empty", passed=bool(text)),
        CheckResult(
            name="complete",
            passed=call.finish_reason != "length",
            detail="" if call.finish_reason != "length" else "cut off at the token limit",
        ),
        no_loop(text),
    ]
    if req.expect_json:
        results.append(_valid_json(text))
    if assessment.task not in (TaskType.TRANSLATE, TaskType.CODE) and not req.expect_json:
        results.append(_same_script(req.prompt, text))
    return tuple(results)


# tag::no-loop[]
def no_loop(text: str) -> CheckResult:
    """Small models sometimes repeat one line forever."""
    lines = [s for s in (line.strip() for line in _CODE.sub("", text).splitlines()) if len(s) > 20]
    line, count = Counter(lines).most_common(1)[0] if lines else ("", 0)
    looping = count >= 5
    return CheckResult(name="no-loop", passed=not looping, detail=f"{count}x: {line[:60]}" if looping else "")


# end::no-loop[]


def _valid_json(text: str) -> CheckResult:
    match = _FENCE.match(text)
    try:
        json.loads(match.group(1) if match else text)
    except ValueError as exc:
        return CheckResult(name="valid-json", passed=False, detail=str(exc))
    return CheckResult(name="valid-json", passed=True)


def _cyrillic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("\u0400" <= c <= "\u04ff" for c in letters) / len(letters) if letters else 0.0


def _same_script(prompt: str, answer: str) -> CheckResult:
    # Only a warning: "answer in English" inside a Russian prompt is legitimate.
    prompt_share, answer_share = _cyrillic_share(prompt), _cyrillic_share(_CODE.sub("", answer))
    mismatch = (prompt_share > 0.6 and answer_share < 0.2) or (prompt_share < 0.1 and answer_share > 0.6)
    return CheckResult(
        name="same-script",
        passed=not mismatch,
        severity=Severity.WARN,
        detail="answer uses another alphabet than the prompt" if mismatch else "",
    )
