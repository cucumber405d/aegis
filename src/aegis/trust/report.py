"""The result page, drawn like the system page. Pure: run in, text out."""

from __future__ import annotations

import textwrap

from rich.text import Text

from ..screen import DIM, GREEN, INNER, LABEL, RED, YELLOW, Page, cells, clip
from .grade import Label
from .questions import Group
from .run import TestRun, config_lines
from .stats import Advice, Record, Settings, Summary, advise, summarize

PARTS = (
    (Label.CORRECT, "█", GREEN),
    (Label.UNKNOWN, "░", DIM),
    (Label.BROKEN, "▒", YELLOW),
    (Label.WRONG, "▓", RED),
)
MAX_MISTAKES = 5


def report(run: TestRun) -> Text:
    summaries = sorted(summarize(run.records), key=lambda s: (-s.score, s.seconds))
    advice = advise(run.records, summaries)
    by_settings = {s.settings: s for s in summaries}
    shown = [by_settings[s] for s in (advice.reliable, advice.fast) if s is not None]
    page = Page()
    page.rule("Aegis Model Test", "╔", "═", "╗")
    head(page, run)
    page.rule("Answers")
    _answers(page, summaries)
    page.rule("Trust")
    _trust(page, summaries)
    page.rule("Result")
    result(page, run, advice, by_settings)
    for summary in shown:
        page.rule(f"By task: {summary.settings.name}")
        _groups(page, summary)
        mistakes(page, run, summary.settings)
    page.rule("", "╚", "═", "╝")
    return page.text()


def head(page: Page, run: TestRun) -> None:
    h = run.header
    rows = {
        "Model": f"{h.model}, build {h.digest.removeprefix('sha256:')[:12]}",
        "Ollama": h.ollama or "version unknown",
        "Test": f"{h.questions} questions with known answers, seed {h.seed}",
    }
    temperatures = [r.gpu_c for r in run.records if r.gpu_c is not None]
    if temperatures:
        average = sum(temperatures) / len(temperatures)
        rows["GPU"] = f"hottest {max(temperatures):.0f} °C, average {average:.0f} °C"
        watts = [r.gpu_w for r in run.records if r.gpu_w is not None]
        if watts:
            rows["GPU"] += f", up to {max(watts):.0f} W"
    for label, value in rows.items():
        page.row((f"{label:<8}", LABEL), (value, ""))


def _answers(page: Page, summaries: list[Summary]) -> None:
    page.row((f"{'settings':<24}{'':<23}{'right':>6}{'wrong':>6}{'score':>7}{'time':>7}", LABEL))
    for s in summaries:
        widths = cells([s.labels[label] for label, _, _ in PARTS], 22)
        bar = [(char * n, style) for (_, char, style), n in zip(PARTS, widths, strict=True)]
        numbers = f"{s.labels[Label.CORRECT]:>6.0%}{s.labels[Label.WRONG]:>6.0%}{s.score * 100:>+7.0f}"
        page.row((f"{clip(s.settings.name, 23):<24}", ""), *bar, (f" {numbers}{s.seconds:>6.1f}s", ""))
    page.row(
        ("█ right  ", GREEN), ("░ says it does not know  ", DIM), ("▒ broken  ", YELLOW), ("▓ wrong", RED)
    )
    page.row(("Score: right +1, wrong -1, does not know 0, from -100 to 100.", DIM))


def _trust(page: Page, summaries: list[Summary]) -> None:
    repeated = any(s.stable is not None for s in summaries)
    head = f"{'settings':<24}{'right if it answers':<22}{'traps caught':>12}"
    page.row((head + (f"{'same answer':>15}" if repeated else ""), LABEL))
    for s in summaries:
        trust = "never answered"
        if s.trust:
            trust = f"{s.trust.value:.0%} ({s.trust.low:.0%} to {s.trust.high:.0%})"
        traps = "" if s.traps_caught is None else f"{s.traps_caught:.0%}"
        stable = "" if s.stable is None else f"{s.stable:.0%}"
        page.row((f"{clip(s.settings.name, 23):<24}{trust:<22}{traps:>12}{stable:>15}", ""))
    wrapped(
        page,
        "In brackets: the range that fits the data with 95% confidence. A trap asks for something "
        "that is not in the document.",
        DIM,
    )


def _groups(page: Page, s: Summary) -> None:
    for group in Group:
        if group in s.groups:
            share = s.groups[group]
            filled, empty = cells([share, 1 - share], 40)
            page.row(
                (f"{group:<13}", LABEL),
                ("█" * filled, GREEN),
                ("░" * empty, DIM),
                (f"  {share:.0%} right", ""),
            )


def result(page: Page, run: TestRun, advice: Advice, by_settings: dict[Settings, Summary]) -> None:
    best = by_settings[advice.reliable]
    against = {c.other: c for c in advice.comparisons}
    page.row(("Most reliable: ", LABEL), (best.settings.name, GREEN))
    page.row(("  config.yaml: ", LABEL), (config_lines(run, best.settings), ""))
    if advice.fast is not None:
        fast, c = by_settings[advice.fast], against[advice.fast]
        times = best.seconds / fast.seconds if fast.seconds else 0
        page.row(("Faster:        ", LABEL), (f"{fast.settings.name}, {times:.0f} times faster", YELLOW))
        page.row(("  config.yaml: ", LABEL), (config_lines(run, fast.settings), ""))
        wrapped(
            page,
            f"Price of the speed: {c.difference * 100:.0f} points less here, up to {c.high * 100:.0f} are possible.",
        )
    if not advice.comparisons:
        wrapped(page, "Only one setting was tested, there is nothing to compare.")
        return
    page.row(("Is the most reliable one really better? Points, 95% range:", LABEL))
    for c in advice.comparisons:
        gap = f"{c.difference * 100:+.0f} ({c.low * 100:+.0f} to {c.high * 100:+.0f})"
        word, style = ("proven", GREEN) if c.proven else ("not proven", YELLOW)
        page.row((f"  than {clip(c.other.name, 24):<25}{gap:<20}", ""), (word, style))
    if not all(c.proven for c in advice.comparisons):
        wrapped(page, "Not proven does not mean equal: more questions narrow the range (--full).", DIM)
    if best.stable_wrong:
        text = (
            f"{best.stable_wrong:.0%} of the questions are wrong in every repeat: asking again does not help."
        )
        wrapped(page, text)


def mistakes(page: Page, run: TestRun, settings: Settings) -> None:
    questions = {q.id: q for q in run.questions}
    bad = {
        r.question: r
        for r in run.records
        if r.settings == settings and r.label in (Label.WRONG, Label.BROKEN)
    }
    if not bad:
        page.row(("No mistakes.", GREEN))
        return
    for record in list(bad.values())[:MAX_MISTAKES]:
        q = questions[record.question]
        wrapped(page, f"{q.group}: {q.ask}")
        expected = q.accept[0] if q.accept else "not in the document"
        page.row(
            ("   expected ", LABEL),
            (clip(expected, 20), GREEN),
            ("   got ", LABEL),
            (clip(_got(record), 34), RED),
        )
    if len(bad) > MAX_MISTAKES:
        page.row((f"and {len(bad) - MAX_MISTAKES} more in the result file", DIM))


def _got(record: Record) -> str:
    lines = record.answer.split("\n")
    if record.label is Label.BROKEN:
        return f"no usable answer, {record.tokens:,} tokens"
    return " ".join(lines[-1].split())  # the result of a calculation is on the last line


def wrapped(page: Page, text: str, style: str = "") -> None:
    for line in textwrap.wrap(text, INNER):
        page.row((line, style))
