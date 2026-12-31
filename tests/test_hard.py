"""A second solver reads the finished prompts. The generator and the solver must agree on every one."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import re
from collections import Counter

import pytest

from aegis.screen import WIDTH
from aegis.trust.compare import Comparison, count, hard_report
from aegis.trust.grade import Label
from aegis.trust.hard import DOCUMENTS, Family, generate_hard
from aegis.trust.logic import grade_logic
from aegis.trust.questions import LANGUAGES, MONTHS
from aegis.types import AegisError
from conftest import FakeAssessor, FakeOllama

# --- the second solver ---

DAY = {
    "en": r"(\d+) (\w+) (\d{4})",
    "de": r"(\d+)\. (\w+) (\d{4})",
    "ru": r"(\d+) (\w+) (\d{4})",
}


def days(text, language):
    return [
        dt.date(int(y), MONTHS[language].index(m) + 1, int(d)) for d, m, y in re.findall(DAY[language], text)
    ]


def parts(q):
    document, _, rest = q.prompt.partition("</document>")
    return document.removeprefix("<document>\n").strip().splitlines(), rest.strip().splitlines()[0]


def solve_editions(q):
    lines, ask = parts(q)
    [moment] = days(ask, q.language)
    name = re.search(r"\b[A-Z]\d\d\b", ask)[0]
    editions = [(days(line, q.language)[0], line) for line in lines[1:]]
    in_effect = [line for day, line in sorted(editions) if day <= moment and name in line]
    return int(re.search(rf"{name} (\d+)", in_effect[-1])[1])


def solve_tariff(q):
    lines, ask = parts(q)
    price = {n: int(p) for n, p in re.findall(r"\b([A-H]) (\d+)", lines[1])}
    [long], [club], [notice, late], [clean, free] = (
        [int(n) for n in re.findall(r"\d+", line[2:])] for line in lines[2:6]
    )
    name = re.search(r"\b([A-H])\b(?= (?:for|für|на))", ask)[1]
    booked, ahead = map(int, re.findall(r"\d+", ask))
    rent = sum(price[name] / (2 if day >= long else 1) for day in range(1, booked + 1))
    if re.match(r"A club|Ein Verein|Клуб", ask):
        rent -= rent * club / 100
    return rent + (late if ahead < notice else 0) + (clean if booked > free else 0)


LOOKUP = {
    "en": (
        r"^(\w+) works in department (\d+)", r"^Department (\d+) is led by (\w+)", r"^The stand-in for (\w+) is (\w+)",
        r"^(\w+) sits in room (\d+)", r"Start with (\w+)", "head",
    ),
    "de": (
        r"^(\w+) arbeitet in Abteilung (\d+)", r"^Abteilung (\d+) wird von (\w+)", r"^Die Vertretung von (\w+) ist (\w+)",
        r"^(\w+) sitzt in Raum (\d+)", r"Beginne mit (\w+)", "Leitung",
    ),
    "ru": (
        r"^(\w+) работает в отделе (\d+)", r"^Отделом (\d+) руководит (\w+)",
        r"^Замещает сотрудника (\w+) сотрудник (\w+)", r"^(\w+) сидит в комнате (\d+)", r"Начни с сотрудника (\w+)",
        "руководителю",
    ),
}  # fmt: skip


def solve_lookup(q):
    lines, ask = parts(q)
    text = "\n".join(lines)
    *facts, start, head_word = LOOKUP[q.language]
    works, leads, stands, sits = (dict(re.findall(p, text, re.MULTILINE)) for p in facts)
    person = re.search(start, ask)[1]
    for step in ask.split(". ")[1:-1]:
        person = leads[works[person]] if head_word in step else stands[person]
    return int(sits[person])


def run_program(q):
    """Only programs that Aegis wrote itself are run, never an answer of a model."""
    program = re.search(r"```python\n(.*?)\n```", q.prompt, re.DOTALL)[1]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(program, {})
    return int(out.getvalue())


SOLVERS = {Family.EDITIONS: solve_editions, Family.TARIFF: solve_tariff, Family.LOOKUP: solve_lookup}


@pytest.mark.parametrize("seed", range(20))
def test_the_second_solver_agrees(seed):
    for q in generate_hard(18, seed):
        assert SOLVERS.get(q.family, run_program)(q) == int(q.accept[0]), q.prompt


def test_no_answer_is_negative():
    """Grading reads the digits only: a minus sign would be lost."""
    assert all(q.accept[0].isdigit() for seed in range(20) for q in generate_hard(18, seed))


def test_same_seed_same_questions():
    assert generate_hard(10, 3) == generate_hard(10, 3)
    assert generate_hard(10, 3) != generate_hard(10, 4)


def test_sizes_languages_and_families_are_mixed():
    questions = generate_hard(9, 1)
    assert len({q.id for q in questions}) == len({q.prompt for q in questions}) == 54
    pairs = Counter((q.family, q.size, q.language) for q in questions)
    assert len(pairs) == len(Family) * 3 * len(LANGUAGES) and set(pairs.values()) == {1}


def test_the_question_never_shows_the_answer_of_a_program():
    for q in generate_hard(9, 1):
        assert (q.family in DOCUMENTS) == q.prompt.startswith("<document>")


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("{a}", Label.CORRECT),
        ("First 12, then 13.\n**{a}**", Label.CORRECT),
        ("so 3 + 4 = 7\n{a} EUR", Label.CORRECT),
        ("999999", Label.WRONG),
        ("{a}\nThat was hard.", Label.BROKEN),
        ("", Label.BROKEN),
    ],
)
def test_grading(answer, label):
    q = generate_hard(3, 1)[0]
    assert grade_logic(q, answer.format(a=q.accept[0]), "stop") is label


# --- the comparison ---


class TwoModels(FakeOllama):
    """The small model fails where `fails` says so, the large one knows everything but `hopeless`."""

    def __init__(self, fails=lambda q: False, hopeless=lambda q: False):
        super().__init__({"tiny", "small"})
        self.known = {q.prompt: q for q in generate_hard(10, 1)}
        self.fails, self.hopeless = fails, hopeless
        self.asked = []

    async def chat(self, model, prompt, **kw):
        q = self.known[prompt]
        self.asked.append(model)
        wrong = self.hopeless(q) or (model == "tiny" and self.fails(q))
        self.answer = lambda *_: "999999" if wrong else q.accept[0]
        return await super().chat(model, prompt, **kw)


class BySize(FakeAssessor):
    """Rates tasks of size 3 as difficulty 2, everything else as 1."""

    async def assess(self, req):
        self.difficulty = (
            2 if next(q for q in generate_hard(10, 1) if q.prompt == req.prompt).size == 3 else 1
        )
        return await super().assess(req)


async def compare(service):
    return await service.compare(lambda p: None, lambda text: None)


async def test_a_router_that_sees_the_hard_ones_beats_the_small_model(make_service):
    ollama = TwoModels(fails=lambda q: q.size == 3)
    n = count(await compare(make_service(ollama=ollama, assessor=BySize())))
    assert (n.questions, n.both, n.only_large, n.only_small, n.neither) == (60, 42, 18, 0, 0)
    assert (n.sent_to_large, n.small_enough_sent, n.small_enough) == (18, 0, 42)
    assert {s.name: s.right for s in n.strategies} == {"always tiny": 42, "always small": 60, "Aegis": 60}
    assert n.against_large == (0, 0, 0)
    assert n.rated == {1: (42, 42), 2: (0, 18)}


async def test_rating_everything_easy_costs_the_hard_answers(make_service):
    ollama = TwoModels(fails=lambda q: q.size == 3, hopeless=lambda q: q.family is Family.ALIAS)
    n = count(await compare(make_service(ollama=ollama, assessor=FakeAssessor(difficulty=1))))
    assert (n.sent_to_large, n.only_large, n.neither) == (0, 15, 10)
    assert {s.name: s.right for s in n.strategies} == {"always tiny": 35, "always small": 50, "Aegis": 35}
    assert n.against_large[2] < 0  # proven worse than the large model alone
    assert n.families[Family.ALIAS] == (0, 0, 10)


async def test_models_are_asked_one_after_the_other_and_only_once(make_service):
    ollama = TwoModels()
    service = make_service(ollama=ollama)
    await compare(service)
    assert ollama.asked == ["tiny"] * 60 + ["small"] * 60
    await compare(service)
    assert len(ollama.asked) == 120


async def test_one_model_is_not_enough(make_service):
    ollama = TwoModels()
    ollama.models = {"small"}
    with pytest.raises(AegisError, match="two active local models"):
        await compare(make_service(ollama=ollama))
    assert not ollama.asked


async def test_a_failed_assessor_is_counted_like_in_real_use(make_service):
    result = await compare(make_service(ollama=TwoModels(), assessor=FakeAssessor(error=AegisError("down"))))
    assert all(r.failed and r.difficulty == 3 and r.model == "small" for r in result.routes)
    assert "assessor failed on 60 questions" in hard_report(result).plain


async def test_only_shared_questions_are_compared(make_service):
    result = await compare(make_service(ollama=TwoModels()))
    small, large = result.runs
    shorter = large.model_copy(update={"records": large.records[5:]})
    n = count(Comparison(runs=(small, shorter), routes=result.routes))
    assert n.questions == 55 and n.both == 55


async def test_report(make_service):
    ollama = TwoModels(fails=lambda q: q.size == 3)
    page = hard_report(await compare(make_service(ollama=ollama, assessor=BySize()))).plain
    assert {len(line) for line in page.splitlines()} == {WIDTH}
    assert "18 of 18" in page and "always tiny" in page and "best possible choice" in page
