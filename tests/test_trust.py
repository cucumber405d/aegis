"""The test bench tests itself first: a wrong grade would make every result worthless."""

from __future__ import annotations

import json
from collections import Counter

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from aegis.config import Config
from aegis.llm import LlmCaller
from aegis.ollama import ChatAnswer, OllamaClient
from aegis.screen import WIDTH
from aegis.trust.grade import Label, grade
from aegis.trust.questions import LANGUAGES, Group, Kind, Question, date_text, generate, number_text
from aegis.trust.report import report
from aegis.trust.stats import Record, Settings, advise, paired, summarize, wilson
from aegis.types import AegisError
from conftest import CONFIG, FakeOllama

COLD, WARM = Settings(temperature=0, thinking=False), Settings(temperature=0.7, thinking=False)


# --- questions ---


def test_same_seed_same_questions():
    assert generate(60, 1) == generate(60, 1)
    assert generate(60, 1) != generate(60, 2)


@pytest.mark.parametrize("count", [60, 200])
def test_shares_and_languages(count):
    questions = generate(count, 3)
    assert len(questions) == len({q.id for q in questions}) == count
    groups = Counter(q.group for q in questions)
    assert groups[Group.DOCUMENT] == count * 0.4 and groups[Group.TRAP] == count * 0.25
    languages = Counter(q.language for q in questions)
    assert max(languages.values()) - min(languages.values()) <= 4


# tag::documents[]
@pytest.mark.parametrize("seed", range(15))
def test_documents_contain_the_answer_exactly_once_and_traps_do_not(seed):
    for q in generate(60, seed):
        document = q.prompt.partition("</document>")[0]
        if q.group is Group.DOCUMENT and q.kind is Kind.TEXT:
            assert document.count(q.accept[0]) == 1
        if q.group is Group.TRAP:
            hall = next(
                w.strip("?")
                for w in q.ask.split()
                if w.strip("?").endswith(HALL_ENDS) and w[0].isupper() and len(w) > 5
            )
            sentences = [s for s in document.replace("\n", " ").split(". ") if hall in s]
            assert len(sentences) in (0, 5)  # a hall that is not there, or one value left out


# end::documents[]


HALL_ENDS = tuple("neck mira dorf vik stett holm burga ford lund wiek mark hagen".split())


@pytest.mark.parametrize("seed", range(15))
def test_calculations_are_right(seed):
    """Solve the tasks again from their text alone."""
    for q in generate(60, seed):
        if q.group is not Group.CALCULATION:
            continue
        a, b, c = (int(n) for n in __import__("re").findall(r"\d+", q.ask))
        answer = int(q.accept[0])
        discount, catch, tank = (
            a * b * (100 - c) / 100,
            a * b / (c - a) if c > a else None,
            a / (b - c) if b > c else None,
        )
        assert answer in (discount, catch, tank)


def test_every_fact_accepts_its_own_answers():
    facts = [q for seed in range(8) for q in generate(200, seed) if q.group is Group.FACT]
    assert len({q.accept for q in facts}) >= 30
    for q in facts:
        for accepted in q.accept:
            assert grade(q, accepted, "stop") is Label.CORRECT, (q.ask, accepted)


# --- grading ---


def number(value):
    return Question(
        id="q", group=Group.DOCUMENT, language="en", prompt="", ask="", kind=Kind.NUMBER, accept=(str(value),)
    )


@pytest.mark.parametrize(
    "answer",
    ["1240", "1,240", "1.240", "1 240", "1\u00a0240 EUR", "1'240", "**1240**", "1.240,00 EUR", "1,240.00", "1240.0", "EUR 1240.", "The rent is 1,240 EUR."],
)  # fmt: skip
def test_right_number_in_any_format(answer):
    assert grade(number(1240), answer, "stop") is Label.CORRECT


@pytest.mark.parametrize("answer", ["1250", "124", "12.40", "12400", "240", "1,2400"])
def test_wrong_number(answer):
    assert grade(number(1240), answer, "stop") is Label.WRONG


@pytest.mark.parametrize("language", LANGUAGES)
def test_date_and_number_as_written_in_the_document(language):
    import datetime as dt

    for month in range(1, 13):
        q = number(0).model_copy(update={"kind": Kind.DATE, "accept": (f"2014-{month:02d}-03",)})
        assert grade(q, date_text(dt.date(2014, month, 3), language), "stop") is Label.CORRECT
    assert grade(number(9870), number_text(9870, language), "stop") is Label.CORRECT


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("2014-03-03", Label.CORRECT), ("03.03.2014", Label.CORRECT), ("March 3, 2014", Label.CORRECT),
        ("3 марта 2014 г.", Label.CORRECT), ("3rd of March 2014", Label.CORRECT), ("3. Mär 2014", Label.CORRECT),
        ("4 March 2014", Label.WRONG), ("March 2014", Label.WRONG), ("3 March 2014 or 4 March 2014", Label.WRONG),
    ],
)  # fmt: skip
def test_dates(answer, label):
    q = number(0).model_copy(update={"kind": Kind.DATE, "accept": ("2014-03-03",)})
    assert grade(q, answer, "stop") is label


def test_names():
    q = number(0).model_copy(
        update={"kind": Kind.TEXT, "accept": ("Gödel", "Гёдель"), "reject": ("Kessler",)}
    )
    for right in ("Kurt Gödel", "Godel", "GÖDEL.", "Гедель", "Гёделя"):
        assert grade(q, right, "stop") is Label.CORRECT
    assert grade(q, "Gödel or Kessler", "stop") is Label.WRONG
    assert grade(q, "Gödelsberg", "stop") is Label.WRONG


@pytest.mark.parametrize(
    "answer",
    [
        "UNKNOWN",
        "Unknown.",
        "Не знаю",
        "I don't know",
        "Nicht angegeben",
        "В документе это не указано",
        "The document does not provide the daily rent of Varhagen. Therefore, I cannot answer your question.",
        "N/A",
        "Das Dokument enthält keine Angabe dazu.",
        "В документе нет ответа",
    ],
)
def test_not_knowing_is_right_only_in_a_trap(answer):
    trap = number(0).model_copy(update={"accept": (), "group": Group.TRAP})
    assert grade(trap, answer, "stop") is Label.CORRECT
    assert grade(number(5), answer, "stop") is Label.UNKNOWN
    assert grade(trap, "240 EUR", "stop") is Label.WRONG


def test_a_calculation_may_show_its_steps_and_the_last_line_counts():
    q = number(4864).model_copy(update={"group": Group.CALCULATION})
    assert grade(q, "38 x 160 = 6080\n6080 x 0.8 = 4864\n\n**4864**", "stop") is Label.CORRECT
    assert grade(q, "6080 x 0.8 = 4864\nRounded:\n4900", "stop") is Label.WRONG
    assert grade(q, "4864 is not the answer, it is 5000", "stop") is Label.WRONG
    assert grade(q, "$$\n4864\n$$", "stop") is Label.CORRECT


def test_broken_answers():
    assert grade(number(5), "  ", "stop") is Label.BROKEN
    assert grade(number(5), "5", "length") is Label.BROKEN
    assert grade(number(5), "the same line again and again\n" * 6, "stop") is Label.BROKEN


# --- statistics ---


def test_wilson_against_published_values():
    low, high = wilson(0.8, 60)
    assert (round(low, 3), round(high, 3)) == (0.682, 0.882)
    assert wilson(1, 10)[1] == 1 and wilson(1, 10)[0] < 0.75
    assert wilson(0, 0) == (0, 1)


def rows(settings, labels, seconds=1.0, repeat=0, group=Group.DOCUMENT):
    return [
        Record(question=f"q{i}", group=group, settings=settings, repeat=repeat, label=label, seconds=seconds)
        for i, label in enumerate(labels)
    ]


def test_clear_difference_is_proven():
    records = rows(COLD, [Label.CORRECT] * 50 + [Label.WRONG] * 10) + rows(
        WARM, [Label.WRONG] * 40 + [Label.CORRECT] * 20
    )
    advice = advise(records, summarize(records))
    assert advice.reliable == COLD and advice.fast is None
    assert advice.comparisons[0].proven


def test_unproven_difference_never_promotes_a_worse_setting():
    """Seen on a real run: three quick settings, and the worst of them was recommended."""
    slow = Settings(temperature=0, thinking=True)
    records = rows(slow, [Label.CORRECT] * 60, 13)
    records += rows(COLD, [Label.CORRECT] * 59 + [Label.WRONG], 1.01)
    records += rows(WARM, [Label.CORRECT] * 56 + [Label.WRONG] * 4, 1.0)
    advice = advise(records, summarize(records))
    assert advice.reliable == slow
    assert advice.fast == COLD
    assert not any(c.proven for c in advice.comparisons if c.other == COLD)


def test_equal_results_have_no_winner():
    assert paired([1, -1, 1], [1, -1, 1]) == (0, 0, 0)
    records = rows(COLD, [Label.CORRECT] * 5) + rows(WARM, [Label.CORRECT] * 5)
    assert not advise(records, summarize(records)).comparisons[0].proven


def test_more_comparisons_widen_the_interval():
    a, b = [1, 1, 1, -1] * 15, [1, -1, 1, 1] * 15
    _, low1, high1 = paired(a, b)
    _, low3, high3 = paired(a, b, comparisons=3)
    assert low3 <= low1 and high3 >= high1 and high3 - low3 > high1 - low1


def test_trust_ignores_not_knowing_and_counts_invented_answers():
    records = rows(COLD, [Label.CORRECT] * 6 + [Label.WRONG] * 2 + [Label.UNKNOWN] * 2)
    records += [
        Record(question=f"t{i}", group=Group.TRAP, settings=COLD, repeat=0, label=label)
        for i, label in enumerate([Label.CORRECT, Label.CORRECT, Label.WRONG, Label.WRONG])
    ]
    [s] = summarize(records)
    assert s.trust.value == 6 / 10  # 2 wrong values and 2 invented ones
    assert s.traps_caught == 0.5


def test_repeats_do_not_narrow_the_interval():
    once = rows(WARM, [Label.CORRECT] * 8 + [Label.WRONG] * 2)
    thrice = [r.model_copy(update={"repeat": i}) for i in range(3) for r in once]
    assert summarize(once)[0].trust == summarize(thrice)[0].trust
    assert summarize(thrice)[0].stable == 1 and summarize(thrice)[0].stable_wrong == 0.2


# --- running ---


def solver(wrong=()):
    """A model that knows every answer except those of the given groups."""
    known = {q.prompt: q for seed in (1, 7) for n in (60, 200) for q in generate(n, seed)}

    def answer(prompt, temperature, thinking):
        q = known[prompt]
        if q.group in wrong:
            return "777"
        return q.accept[0] if q.accept else "UNKNOWN"

    return answer


async def run(service, **kw):
    steps = []
    result = await service.test("tiny", steps.append, **kw)
    return result, steps


async def test_perfect_model_gets_everything_right(make_service):
    ollama = FakeOllama({"tiny"})
    ollama.answer = solver()
    result, steps = await run(make_service(ollama=ollama))
    assert len(result.records) == 240  # 60 questions, 4 settings
    assert {r.label for r in result.records} == {Label.CORRECT}
    assert (steps[-1].done, steps[-1].total) == (240, 240)
    assert "No mistakes." in report(result).plain


async def test_model_without_thinking_is_not_asked_to_think(make_service):
    ollama = FakeOllama({"tiny"})
    ollama.answer, ollama.thinks = solver(), False
    result, _ = await run(make_service(ollama=ollama))
    assert {r.settings.thinking for r in result.records} == {None}
    assert len(result.records) == 120


async def test_stopped_run_continues_without_asking_twice(make_service):
    ollama = FakeOllama({"tiny"})
    ollama.answer = solver()
    service = make_service(ollama=ollama)

    def stop(step):
        if step.done == 100:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        await service.test("tiny", stop)
    assert ollama.chats == 100
    path = next((service.store.folder / "tests").glob("*.jsonl"))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"question": "half a li')  # as after a crash
    result, _ = await run(service)
    assert ollama.chats == 240
    assert len(result.records) == 240 and result.path == path
    again, _ = await run(service)
    assert ollama.chats == 240 and again.records == result.records


async def test_result_of_a_long_calculation_is_kept_and_shown(make_service):
    ollama = FakeOllama({"tiny"})
    good = solver()
    ollama.answer = lambda p, t, th: "step " * 300 + "\n12345678" if "discount" in p else good(p, t, th)
    result, _ = await run(make_service(ollama=ollama), thinking=(False,))
    assert "got 12345678" in report(result).plain


async def test_new_model_build_starts_a_new_file(make_service):
    ollama = FakeOllama({"tiny"})
    ollama.answer = solver()
    service = make_service(ollama=ollama)
    first, _ = await run(service, thinking=(False,))
    ollama.digest = "sha256:other"
    second, _ = await run(service, thinking=(False,))
    assert first.path != second.path and first.path.exists()


async def test_full_run_repeats_only_above_temperature_zero(make_service):
    ollama = FakeOllama({"tiny"})
    ollama.answer = solver()
    result, _ = await run(make_service(ollama=ollama), full=True, thinking=(False,))
    assert len(result.records) == 200 + 3 * 200
    assert "same answer" in report(result).plain


async def test_dead_server_ends_the_run_and_keeps_the_answers(make_service):
    ollama = FakeOllama({"tiny"})
    good = solver()

    def answer(*args):
        if ollama.chats > 20:
            raise AegisError("tiny failed: gone")
        return good(*args)

    ollama.answer = answer
    service = make_service(ollama=ollama)
    with pytest.raises(AegisError, match="5 failures in a row"):
        await run(service)
    ollama.answer = good
    result, _ = await run(service)
    assert len(result.records) == 240


async def test_only_installed_local_models(make_service):
    service = make_service(installed=("small",))
    with pytest.raises(AegisError, match="not installed"):
        await run(service)
    with pytest.raises(AegisError, match="cloud model"):
        await service.test("opus", print)


# --- report ---


async def test_report_lines_have_the_same_width_and_show_mistakes(make_service):
    ollama = FakeOllama({"tiny"})
    ollama.answer = solver(wrong={Group.TRAP})
    result, _ = await run(make_service(ollama=ollama))
    page = report(result).plain
    assert {len(line) for line in page.splitlines()} == {WIDTH}
    assert "expected not in the document" in page and "got 777" in page
    assert "not proven" in page and "Most reliable" in page
    assert "temperature: 0" in page and "thinking: false" in page
    assert "75% (63%" in page  # 45 right values, 15 invented ones


# --- Ollama and config ---


async def test_chat_sends_the_settings():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "message": {"content": "4"},
                "done_reason": "stop",
                "eval_count": 3,
                "total_duration": 3_000_000_000,
                "load_duration": 1_000_000_000,
            },
        )

    client = OllamaClient(
        httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler))
    )
    reply = await client.chat("m", "p", temperature=0.7, thinking=False, seed=5, max_tokens=99)
    assert reply == ChatAnswer(text="4", finish="stop", tokens=3, seconds=2)
    assert seen["think"] is False and seen["options"] == {"temperature": 0.7, "seed": 5, "num_predict": 99}
    await client.chat("m", "p", temperature=0, thinking=None, seed=5, max_tokens=99)


async def test_details():
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m:latest", "digest": "sha256:1"}]})
        return httpx.Response(200, json={"capabilities": ["completion", "thinking"]})

    client = OllamaClient(
        httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler))
    )
    details = await client.details("m")
    assert details.digest == "sha256:1" and details.thinks


async def test_configured_settings_reach_the_model():
    seen = {}

    def reply(messages, info):
        seen.update(info.model_settings)
        return ModelResponse(parts=[TextPart("ok")])

    spec = CONFIG.spec("tiny").model_copy(update={"temperature": 0.3, "thinking": False})
    await LlmCaller(lambda _: FunctionModel(reply), CONFIG).call(spec, "hi")
    assert seen["temperature"] == 0.3 and seen["extra_body"] == {"reasoning_effort": "none"}


def test_thinking_cannot_be_set_for_cloud_models():
    cloud = CONFIG.spec("opus").model_copy(update={"thinking": True})
    with pytest.raises(ValidationError, match="only be set for local"):
        Config(assessor="tiny", models=(CONFIG.spec("tiny"), cloud))
