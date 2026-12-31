"""Numbers with their uncertainty. Pure functions."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from statistics import NormalDist, fmean

from ..types import Frozen
from .grade import Label
from .hard import Family
from .logic import Method
from .questions import Group

# tag::points[]
POINTS = {Label.CORRECT: 1, Label.WRONG: -1, Label.UNKNOWN: 0, Label.BROKEN: 0}
# end::points[]
RESAMPLES = 2000
MUCH_FASTER = 2


class Settings(Frozen):
    temperature: float
    thinking: bool | None = None  # None: the model cannot think, nothing is sent

    @property
    def name(self) -> str:
        think = {None: "", True: ", thinking on", False: ", thinking off"}[self.thinking]
        return f"temp {self.temperature:g}{think}"


class Record(Frozen):
    """One answer."""

    question: str
    group: Group | Method | Family
    settings: Settings
    repeat: int
    label: Label
    answer: str = ""
    seconds: float = 0
    tokens: int = 0
    gpu_c: float | None = None  # hottest moment during the answer
    gpu_w: float | None = None


class Share(Frozen):
    value: float
    low: float
    high: float


class Summary(Frozen):
    settings: Settings
    questions: int
    runs: int
    labels: dict[Label, float]  # shares of all runs
    score: float  # -1 to 1
    trust: Share | None  # right values among the given values; None if it never answered
    traps_caught: float | None
    groups: dict[Group, float]  # share of correct
    stable: float | None  # questions with the same label in every repeat
    stable_wrong: float | None
    seconds: float  # per answer


class Comparison(Frozen):
    other: Settings
    difference: float
    low: float
    high: float

    @property
    def proven(self) -> bool:
        return self.low > 0 or self.high < 0


class Advice(Frozen):
    """Two answers, because "not proven worse" does not mean "as good": the user weighs time and risk."""

    reliable: Settings  # highest score
    fast: Settings | None  # best score among clearly faster settings
    comparisons: tuple[Comparison, ...]  # the reliable one against each other


# tag::wilson[]
def wilson(share: float, n: float, confidence: float = 0.95) -> tuple[float, float]:
    """Interval for a share. Stays inside 0..1 and works near the ends, unlike the simple formula."""
    if n <= 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    centre = share + z * z / (2 * n)
    spread = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


# end::wilson[]


# tag::paired[]
def paired(a: Sequence[float], b: Sequence[float], comparisons: int = 1) -> tuple[float, float, float]:
    """Mean of a - b over the same questions with a bootstrap interval, 95% for all comparisons together."""
    differences = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(0)
    n = len(differences)
    means = sorted(fmean(rng.choices(differences, k=n)) for _ in range(RESAMPLES))
    tail = 0.025 / max(1, comparisons)
    low = means[int(tail * RESAMPLES)]
    high = means[min(RESAMPLES - 1, math.ceil((1 - tail) * RESAMPLES) - 1)]
    return fmean(differences), low, high


# end::paired[]


def summarize(records: Sequence[Record]) -> list[Summary]:
    by_settings: dict[Settings, list[Record]] = defaultdict(list)
    for r in records:
        by_settings[r.settings].append(r)
    return [_summary(settings, rows) for settings, rows in by_settings.items()]


def _summary(settings: Settings, rows: list[Record]) -> Summary:
    by_question: dict[str, list[Record]] = defaultdict(list)
    for r in rows:
        by_question[r.question].append(r)
    repeats = len(rows) / len(by_question)
    right = sum(r.label is Label.CORRECT and r.group is not Group.TRAP for r in rows)
    given = right + sum(r.label is Label.WRONG for r in rows)
    traps = [r for r in rows if r.group is Group.TRAP]
    repeated = [q for q in by_question.values() if len(q) > 1]
    same = [q for q in repeated if len({r.label for r in q}) == 1]
    trust = None
    if given:
        # Repeats of one question are not new evidence, so they do not narrow the interval.
        low, high = wilson(right / given, given / repeats)
        trust = Share(value=right / given, low=low, high=high)
    return Summary(
        settings=settings,
        questions=len(by_question),
        runs=len(rows),
        labels={label: sum(r.label is label for r in rows) / len(rows) for label in Label},
        score=fmean(POINTS[r.label] for r in rows),
        trust=trust,
        traps_caught=fmean(r.label is Label.CORRECT for r in traps) if traps else None,
        groups={
            g: fmean(r.label is Label.CORRECT for r in rows if r.group is g)
            for g in Group
            if any(r.group is g for r in rows)
        },
        stable=len(same) / len(repeated) if repeated else None,
        stable_wrong=sum(q[0].label is Label.WRONG for q in same) / len(repeated) if repeated else None,
        seconds=fmean(r.seconds for r in rows),
    )


def _scores(records: Sequence[Record], settings: Settings) -> dict[str, float]:
    points: dict[str, list[int]] = defaultdict(list)
    for r in records:
        if r.settings == settings:
            points[r.question].append(POINTS[r.label])
    return {question: fmean(p) for question, p in points.items()}


def advise(records: Sequence[Record], summaries: Sequence[Summary]) -> Advice:
    """Compare the best settings with the others on the questions that both have answered."""
    # Equal scores: the quicker settings lead.
    best = max(summaries, key=lambda s: (s.score, -s.seconds))
    others = [s for s in summaries if s.settings != best.settings]
    best_scores = _scores(records, best.settings)
    comparisons = []
    for other in others:
        scores = _scores(records, other.settings)
        shared = sorted(best_scores.keys() & scores.keys())
        if not shared:
            continue
        mean, low, high = paired(
            [best_scores[q] for q in shared], [scores[q] for q in shared], comparisons=len(others)
        )
        comparisons.append(Comparison(other=other.settings, difference=mean, low=low, high=high))
    quick = [s for s in others if s.seconds * MUCH_FASTER <= best.seconds]
    fast = max(quick, key=lambda s: (s.score, -s.seconds)).settings if quick else None
    return Advice(reliable=best.settings, fast=fast, comparisons=tuple(comparisons))
