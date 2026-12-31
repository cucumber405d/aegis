"""GPU temperature: read, shown, kept with every answer, and a stop before it gets too hot."""

from __future__ import annotations

import asyncio
import json

import pytest

from aegis import heat
from aegis.config import Limits
from aegis.heat import Heat, HeatWatch, heat_text, parse_heat
from aegis.screen import WIDTH, screen
from aegis.trust.ladder import logic_report
from aegis.trust.report import report
from aegis.trust.stats import Record
from aegis.types import AegisError
from conftest import FakeOllama

WARM = Heat(celsius=71, watts=180.4, limit_watts=200)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(heat, "EVERY", 0.001)


def readings(*celsius):
    """Gives the values in turn, then the last one for ever."""
    left = list(celsius)

    def read():
        value = left.pop(0) if len(left) > 1 else left[0]
        return None if value is None else Heat(celsius=value, watts=150)

    return read


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("71, 180.43, 200.00\n", Heat(celsius=71, watts=180.43, limit_watts=200)),
        ("71, [N/A], [N/A]", Heat(celsius=71)),  # laptops often hide the power
        ("50, 30, 200\n83, 210, 300\n", Heat(celsius=83, watts=210, limit_watts=300)),  # the hottest card
        ("", None),
        ("No devices were found", None),
        ("[N/A], 10, 20", None),
    ],
)
def test_parse(text, expected):
    assert parse_heat(text) == expected


def test_text():
    assert heat_text(71, 180.4) == "71 °C, 180 W"
    assert heat_text(71, None) == "71 °C"
    assert heat_text(None, None) == ""


async def test_peak_between_two_answers():
    async with HeatWatch(readings(60, 78, 62), limit=85) as watch:
        await asyncio.sleep(0.1)
        assert watch.take().celsius == 78
        assert watch.take().celsius == 62  # the old peak does not come back
    assert watch.peak.celsius == 78  # of the whole run


async def test_one_odd_reading_is_not_too_hot():
    async with HeatWatch(readings(70, 99, 70), limit=85) as watch:
        await asyncio.sleep(0.05)
        assert not watch.too_hot


async def test_two_readings_in_a_row_are():
    async with HeatWatch(readings(70, 85, 86, 70), limit=85) as watch:
        await asyncio.sleep(0.05)
        assert watch.too_hot  # stays, although the card has cooled down since


async def test_a_card_without_a_sensor_is_no_problem():
    async with HeatWatch(readings(None), limit=85) as watch:
        await asyncio.sleep(0.01)
        assert watch.take() is None and not watch.too_hot


async def test_the_watch_ends_with_the_run():
    count = 0

    def read():
        nonlocal count
        count += 1
        return WARM

    async with HeatWatch(read, limit=85):
        await asyncio.sleep(0.01)
    seen = count
    await asyncio.sleep(0.02)
    assert count == seen


# --- in the test bench ---


def service(make_service, read):
    return make_service(ollama=FakeOllama({"tiny"}), heat=read)


async def run(service, on_answer=lambda p: None, **kw):
    return await service.test("tiny", on_answer, temperatures=(0,), thinking=(False,), **kw)


async def test_shown_with_every_answer_and_kept_in_the_file(make_service):
    steps = []
    result = await run(service(make_service, lambda: WARM), steps.append)
    assert {(s.gpu_c, s.gpu_w) for s in steps} == {(71, 180.4)}
    rows = [json.loads(line) for line in result.path.read_text(encoding="utf-8").splitlines()[1:]]
    assert {(r["gpu_c"], r["gpu_w"]) for r in rows} == {(71, 180.4)}


@pytest.mark.parametrize(("suite", "page"), [("trust", report), ("logic", logic_report)])
async def test_the_page_names_the_hottest_moment(make_service, suite, page):
    result = await run(service(make_service, lambda: WARM), suite=suite)
    text = page(result).plain
    assert "hottest 71 °C, average 71 °C, up to 180 W" in text
    assert {len(line) for line in text.splitlines()} == {WIDTH}


async def test_no_sensor_no_line(make_service):
    result = await run(service(make_service, lambda: None))
    assert "°C" not in report(result).plain


async def test_too_hot_stops_the_run_and_the_next_one_continues(make_service):
    ollama = FakeOllama({"tiny"})
    hot = make_service(ollama=ollama, heat=lambda: Heat(celsius=88))
    answer = ollama.answer

    async def slow(*args, **kw):  # long enough for two readings
        await asyncio.sleep(0.02)
        return await FakeOllama.chat(ollama, *args, **kw)

    ollama.chat = slow
    with pytest.raises(AegisError, match="88 °C") as stopped:
        await run(hot)
    assert "same command continues" in stopped.value.hint
    asked = ollama.chats
    assert 1 <= asked < 60
    del ollama.chat
    ollama.answer = answer
    result = await run(make_service(ollama=ollama, heat=lambda: WARM))
    assert ollama.chats == 60 and len(result.records) == 60  # nothing asked twice


def test_records_from_before_have_no_temperature():
    old = '{"question":"a","group":"fact","settings":{"temperature":0},"repeat":0,"label":"correct"}'
    assert Record.model_validate_json(old).gpu_c is None


def test_limit_is_a_setting():
    assert Limits().max_gpu_temp_c == 85
    with pytest.raises(ValueError):
        Limits(max_gpu_temp_c=120)  # above the shutdown temperature of the card it would never act


# --- on the system page ---


async def test_scan_shows_the_temperature(make_service):
    page = screen(await service(make_service, lambda: WARM).scan()).plain
    assert "71 °C, 180 W of 200 W" in page


async def test_scan_warns_when_hot(make_service):
    found = (await service(make_service, lambda: Heat(celsius=86)).scan()).findings
    assert any("86 °C" in f.text and "nvidia-smi -pl" in f.fix for f in found)


async def test_measuring_reports_its_peak(make_service):
    result = await make_service(heat=lambda: WARM).bench(lambda text: None)
    assert result.bench.peak_c == 71
    assert "Hottest while measuring: 71 °C" in screen(result).plain
