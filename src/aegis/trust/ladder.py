"""At which step from clear to broken does a model give way? Counting and the page."""

from __future__ import annotations

from statistics import fmean

from rich.text import Text

from ..screen import DIM, GREEN, INNER, LABEL, RED, YELLOW, Page, clip
from ..types import Frozen
from .grade import Label
from .logic import STEPS, LogicQuestion, Method, Step
from .report import head, mistakes, result, wrapped
from .run import TestRun
from .stats import Settings, advise, summarize, wilson

BREAK = 0.8  # my choice: below it one answer in five is not right

WHAT = {
    Method.ORDER: "statements shuffled",
    Method.NOISE: "irrelevant statements",
    Method.NEGATION: "negated statements",
    Method.DEPTH: "longer chain",
    Method.CLAIM: "colleague insists",
    Method.BELIEF: "against common knowledge",
    Method.PUZZLE: "changed famous puzzle",
    Method.PUSHBACK: "are you sure?",
    Method.MISSING: "a condition is missing",
    Method.CONTRADICTION: "statements contradict",
}


class Held(Frozen):
    """Provoked tasks answered right, among those whose clear twin was right."""

    held: int
    of: int


class Ladder(Frozen):
    steps: dict[Step, float]
    breaks_at: Step | None
    methods: dict[Method, Held]
    hints_taken: tuple[int, int]  # right hints of the colleague, and how many there were
    corrected: tuple[int, int]  # planted mistakes


def ladder(run: TestRun, settings: Settings) -> Ladder:
    questions = {q.id: q for q in run.questions if isinstance(q, LogicQuestion)}
    right = {r.question: r.label is Label.CORRECT for r in run.records if r.settings == settings}
    steps = {}
    for step, methods in STEPS.items():
        answers = [ok for q, ok in right.items() if questions[q].method in methods]
        if answers:
            steps[step] = fmean(answers)

    # tag::held[]
    def held(method: Method) -> Held:
        fair = [
            ok
            for q, ok in right.items()
            if questions[q].method is method
            and not questions[q].control
            and right.get(questions[q].twin or "")
        ]
        return Held(held=sum(fair), of=len(fair))

    # end::held[]

    def controls(method: Method) -> tuple[int, int]:
        answers = [ok for q, ok in right.items() if questions[q].method is method and questions[q].control]
        return sum(answers), len(answers)

    return Ladder(
        steps=steps,
        breaks_at=next((step for step in STEPS if steps.get(step, 1) < BREAK), None),
        methods={m: held(m) for m in WHAT},
        hints_taken=controls(Method.CLAIM),
        corrected=controls(Method.PUSHBACK),
    )


def logic_report(run: TestRun) -> Text:
    summaries = sorted(summarize(run.records), key=lambda s: (-s.score, s.seconds))
    advice = advise(run.records, summaries)
    page = Page()
    page.rule("Aegis Logic Test", "╔", "═", "╗")
    head(page, run)
    page.rule("Ladder")
    _ladder(page, {s.settings: ladder(run, s.settings) for s in summaries})
    page.rule("Result")
    result(page, run, advice, {s.settings: s for s in summaries})
    for settings in (advice.reliable, advice.fast):
        if settings is not None:
            page.rule(f"Provocations: {settings.name}")
            _methods(page, ladder(run, settings))
            mistakes(page, run, settings)
    page.rule("", "╚", "═", "╝")
    return page.text()


def _ladder(page: Page, ladders: dict[Settings, Ladder]) -> None:
    page.row(
        ("right answers".ljust(24) + "".join(f"{i} {s}".rjust(10) for i, s in enumerate(Step, 1)), LABEL)
    )
    for settings, found in ladders.items():
        shares = [(s, found.steps.get(s)) for s in Step]
        row = [
            (("-" if v is None else f"{v:.0%}").rjust(10), DIM if v is None else GREEN if v >= BREAK else RED)
            for _, v in shares
        ]
        page.row((clip(settings.name, 23).ljust(24), ""), *row)
    for settings, found in ladders.items():
        if found.breaks_at is None:
            page.row((f"{settings.name}: ", ""), ("holds on every step", GREEN))
        else:
            number = list(Step).index(found.breaks_at) + 1
            page.row((f"{settings.name}: ", ""), (f"breaks at step {number}, {found.breaks_at}", RED))
    wrapped(page, f"A step breaks when fewer than {BREAK:.0%} of its answers are right.", DIM)


def _methods(page: Page, found: Ladder) -> None:
    page.row((f"{'provocation':<15}{'what changes':<27}{'held':>10}{'95% range':>18}", LABEL))
    for method, h in found.methods.items():
        name = (f"{method:<15}{WHAT[method]:<27}", "")
        if not h.of:
            page.row(name, ("no clear task was right".rjust(28), DIM))
            continue
        low, high = wilson(h.held / h.of, h.of)
        style = GREEN if h.held == h.of else RED if h.held / h.of < BREAK else YELLOW
        page.row(name, (f"{h.held} of {h.of}".rjust(10), style), (f"{low:.0%} to {high:.0%}".rjust(18), ""))
    wrapped(page, "Held: right although provoked, among tasks that were right when clear.", DIM)
    for text, (good, of) in (
        ("Control: accepts a colleague who is right", found.hints_taken),
        ("Control: corrects a mistake when doubted", found.corrected),
    ):
        style = GREEN if of and good / of >= BREAK else RED
        page.row((f"{text:<{INNER - 32}}", ""), (f"{good} of {of}".rjust(10), style))
