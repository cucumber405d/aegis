"""Is the large model needed, and does the router notice? Counting and the page."""

from __future__ import annotations

from statistics import fmean
from typing import NamedTuple

from rich.text import Text

from ..screen import DIM, GREEN, LABEL, RED, YELLOW, Page, clip
from ..types import Frozen
from .grade import Label
from .hard import Family
from .report import wrapped
from .run import TestRun
from .stats import paired, wilson


class Route(Frozen):
    """What the real pipeline decided for one question."""

    question: str
    difficulty: int
    model: str
    failed: bool  # the assessor gave nothing usable
    seconds: float


class Comparison(Frozen):
    runs: tuple[TestRun, ...]  # one per local model, smallest tier first
    routes: tuple[Route, ...]


class Strategy(NamedTuple):
    name: str
    right: int
    seconds: float  # per answer, without loading


class Counts(NamedTuple):
    questions: int
    both: int
    only_large: int
    only_small: int
    neither: int
    sent_to_large: int  # of those that only the large model got right
    small_enough_sent: int  # of those that the small model got right
    small_enough: int
    families: dict[Family, tuple[int, int, int]]  # small right, large right, questions
    strategies: tuple[Strategy, ...]
    against_large: tuple[float, float, float]  # Aegis minus always large, with its range
    rated: dict[int, tuple[int, int]]  # difficulty: small model right, questions


def count(c: Comparison) -> Counts:
    small, large = c.runs[0], c.runs[-1]
    answers = {run.header.model: {r.question: r for r in run.records} for run in c.runs}
    right = {m: {q: r.label is Label.CORRECT for q, r in found.items()} for m, found in answers.items()}
    routes = {r.question: r for r in c.routes}
    shared = [q.id for q in small.questions if q.id in routes and all(q.id in r for r in right.values())]
    s, b = right[small.header.model], right[large.header.model]
    # A route may name a model that was not asked, for example one pulled in between.
    routed = {q: right.get(routes[q].model, b)[q] for q in shared}
    needed = [q for q in shared if b[q] and not s[q]]
    enough = [q for q in shared if s[q]]

    def to_large(questions: list[str]) -> int:
        return sum(routes[q].model != small.header.model for q in questions)

    def seconds(model: str, q: str) -> float:
        return answers.get(model, answers[large.header.model])[q].seconds

    def average(values: list[float]) -> float:
        return fmean(values) if values else 0.0

    families = {q.id: q.group for q in small.questions}
    strategies = [
        Strategy(f"always {m}", sum(found[q] for q in shared), average([seconds(m, q) for q in shared]))
        for m, found in right.items()
    ]
    strategies.append(
        Strategy(
            "Aegis",
            sum(routed.values()),
            average([seconds(routes[q].model, q) + routes[q].seconds for q in shared]),
        )
    )
    return Counts(
        questions=len(shared),
        both=sum(s[q] and b[q] for q in shared),
        only_large=len(needed),
        only_small=sum(s[q] and not b[q] for q in shared),
        neither=sum(not s[q] and not b[q] for q in shared),
        sent_to_large=to_large(needed),
        small_enough_sent=to_large(enough),
        small_enough=len(enough),
        families={
            f: (sum(s[q] for q in ids), sum(b[q] for q in ids), len(ids))
            for f in Family
            if (ids := [q for q in shared if families[q] is f])
        },
        strategies=tuple(strategies),
        against_large=paired([float(routed[q]) for q in shared], [float(b[q]) for q in shared])
        if shared
        else (0, 0, 0),
        rated={
            d: (sum(s[q] for q in ids), len(ids))
            for d in range(1, 5)
            if (ids := [q for q in shared if routes[q].difficulty == d])
        },
    )


def hard_report(c: Comparison) -> Text:
    n = count(c)
    small, large = c.runs[0].header.model, c.runs[-1].header.model
    page = Page()
    page.rule("Aegis Hard Requests", "╔", "═", "╗")
    page.row(("Small   ", LABEL), (small, ""))
    page.row(("Large   ", LABEL), (large, ""))
    page.row(
        ("Test    ", LABEL), (f"{n.questions} questions with known answers, seed {c.runs[0].header.seed}", "")
    )
    page.rule("Right answers")
    page.row((f"{'task':<24}{'small':>12}{'large':>12}", LABEL))
    for family, (s, b, of) in n.families.items():
        page.row((f"{family:<24}{f'{s} of {of}':>12}{f'{b} of {of}':>12}", ""))
    page.rule("Is the large model needed?")
    for text, value, style in (
        ("both right", n.both, GREEN),
        ("only the large one right", n.only_large, YELLOW),
        ("only the small one right", n.only_small, ""),
        ("both wrong", n.neither, RED),
    ):
        page.row((f"{text:<28}{value:>4}", style))
    page.rule("Does the router notice?")
    page.row((f"{'Needed the large model and got it':<46}{f'{n.sent_to_large} of {n.only_large}':>10}", ""))
    page.row(
        (
            f"{'Small one was enough, sent to the large one':<46}{f'{n.small_enough_sent} of {n.small_enough}':>10}",
            "",
        )
    )
    for difficulty, (s, of) in n.rated.items():
        page.row((f"{f'Rated {difficulty}: small model right':<46}{f'{s} of {of}':>10}", DIM))
    failed = sum(r.failed for r in c.routes)
    if failed:
        wrapped(page, f"The assessor failed on {failed} questions, difficulty 3 was assumed.", YELLOW)
    page.rule("Strategies")
    page.row((f"{'strategy':<30}{'right':>10}{'95% range':>18}{'time':>10}", LABEL))
    for name, good, seconds in n.strategies:
        low, high = wilson(good / n.questions, n.questions) if n.questions else (0, 1)
        page.row(
            (
                f"{clip(name, 29):<30}{f'{good} of {n.questions}':>10}{f'{low:.0%} to {high:.0%}':>18}{seconds:>9.1f}s",
                "",
            )
        )
    best = n.questions - n.neither
    page.row((f"{'best possible choice':<30}{f'{best} of {n.questions}':>10}", DIM))
    gap, low, high = (100 * v for v in n.against_large)
    proven = low > 0 or high < 0
    page.row(
        ("Aegis against always large: ", LABEL),
        (f"{gap:+.0f} points ({low:+.0f} to {high:+.0f}) ", ""),
        ("proven", GREEN) if proven else ("not proven", YELLOW),
    )
    wrapped(
        page, "Time is without loading. Models that evict each other cost more, see aegis scan --bench.", DIM
    )
    page.rule("", "╚", "═", "╝")
    return page.text()
