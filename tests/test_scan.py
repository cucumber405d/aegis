"""System scan: parsing, judgement, measuring, and its effect on routing."""

from __future__ import annotations

import json

import httpx
import pytest

from aegis.hardware import Hardware, parse_nvidia_smi
from aegis.ollama import Loaded, OllamaClient, Timing
from aegis.router import select_model
from aegis.scan import Bench, Fit, Level, ModelBench, ScanReport, findings, fit, verdict
from aegis.screen import WIDTH, memory_map, screen
from aegis.types import AegisError, Assessment, DataClass, ModelStatus, RouteRequest, TaskType
from conftest import CONFIG, FakeAssessor, FakeCaller, FakeOllama

RTX = Hardware(gpu="RTX 4070", vram_gb=12, vram_used_gb=2.3, ram_gb=32, ram_free_gb=16, free_disk_gb=200)


def texts(report):
    return [f"{f.text} {f.fix}" for f in report.findings]


# --- machine ---


def test_nvidia_smi_output():
    name, total, used, driver = parse_nvidia_smi("NVIDIA GeForce RTX 4070, 12282, 2284, 595.79\n")
    assert (name, driver) == ("NVIDIA GeForce RTX 4070", "595.79")
    assert (round(total, 1), round(used, 1)) == (12.0, 2.2)


def test_largest_of_several_gpus_counts():
    assert parse_nvidia_smi("Small, 4096, 0, 1.0\nBig, 24576, 1024, 1.0\n")[0] == "Big"


@pytest.mark.parametrize("text", ["", "No devices were found", "RTX, [N/A], [N/A], 1.0"])
def test_unusable_nvidia_smi_output_is_unknown(text):
    assert parse_nvidia_smi(text) is None


# --- fit and verdict ---


@pytest.mark.parametrize(
    ("size", "hw", "ollama", "expected"),
    [
        (6.6, RTX, 0, Fit.FULL),
        (9.3, RTX, 0, Fit.PARTIAL),  # 11.2 GB needed, 9.7 free
        (17, RTX, 0, Fit.PARTIAL),
        (60, RTX, 0, Fit.NO),
        (
            6.6,
            RTX.model_copy(update={"vram_used_gb": 10}),
            7.5,
            Fit.FULL,
        ),  # Ollama's own share is free to reuse
        (6.6, Hardware(), 0, Fit.UNKNOWN),
    ],
)
def test_fit(size, hw, ollama, expected):
    assert fit(size, hw, ollama) is expected


def test_verdict_limits():
    assert [verdict(v) for v in (30, 29.9, 10, 9.9)] == ["fast", "ok", "ok", "slow"]


# --- Ollama calls ---


def client(handler):
    http = httpx.AsyncClient(base_url="http://localhost:11434", transport=httpx.MockTransport(handler))
    return OllamaClient(http)


async def test_generate_converts_timings():
    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] is False
        assert body["options"]["num_predict"] == 64
        assert "num_ctx" not in body["options"]  # measure the window Ollama really uses
        return httpx.Response(
            200,
            json={
                "load_duration": 2_000_000_000,
                "prompt_eval_count": 1000,
                "prompt_eval_duration": 500_000_000,
                "eval_count": 64,
                "eval_duration": 1_600_000_000,
            },
        )

    timing = await client(handler).generate("m", "p", 64)
    assert timing == Timing(load_s=2, prompt_tps=2000, gen_tps=40)


async def test_generate_without_counts_is_an_error():
    with pytest.raises(AegisError, match="no timings"):
        await client(lambda _: httpx.Response(200, json={"response": ""})).generate("m", "p", 8)


async def test_generate_reports_the_ollama_error():
    with pytest.raises(AegisError, match="out of memory"):
        await client(lambda _: httpx.Response(500, json={"error": "out of memory"})).generate("m", "p", 8)


async def test_sizes_and_loaded():
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "a:latest", "size": 3_000_000_000}]})
        ps = {"name": "a:latest", "size": 4_000_000_000, "size_vram": 3_000_000_000, "context_length": 4096}
        return httpx.Response(200, json={"models": [ps]})

    assert await client(handler).sizes() == {"a": 3.0}
    assert await client(handler).loaded() == {"a": Loaded(size_gb=4, vram_gb=3, context=4096)}


# --- service ---


async def test_passport_works_without_ollama(make_service):
    report = await make_service(ollama=FakeOllama(up=False), hw=RTX).scan()
    assert not report.ollama_up
    assert {m.id for m in report.models} == {"tiny", "small", "medium"}
    assert "Ollama does not answer" in screen(report).plain


async def test_passport_lists_models_outside_the_config(make_service):
    report = await make_service(installed=("tiny", "stranger"), hw=RTX).scan()
    stranger = next(m for m in report.models if m.id == "stranger")
    assert stranger.installed and not stranger.configured


async def test_bench_measures_installed_config_models_and_is_saved(make_service):
    ollama = FakeOllama({"tiny", "small", "stranger"})
    service = make_service(ollama=ollama, hw=RTX)
    steps = []
    report = await service.bench(steps.append)
    assert [m.id for m in report.bench.models] == ["tiny", "small"]
    assert report.bench.models[0].gen_tps == 50
    assert service.store.load().bench == report.bench
    assert steps
    # Every prompt differs from its first character on, so the prompt cache cannot help.
    long_prompts = [p for _, p in ollama.prompts if len(p) > 1000]
    assert len({p[:20] for p in long_prompts}) == len(long_prompts)


async def test_slow_first_run_does_not_count_as_the_speed(make_service):
    """Seen on a real machine: 16 t/s right after loading, although the model fits the GPU."""
    ollama = FakeOllama({"tiny", "small"})
    ollama.cold_tps = 16
    report = await make_service(ollama=ollama, hw=RTX).bench(lambda _: None)
    first = report.bench.models[0]
    assert (first.load_s, first.first_tps, first.gen_tps) == (3, 16, 50)
    assert any("first answer after loading" in a for a in texts(report))


async def test_models_of_other_programs_in_memory_are_named(make_service):
    ollama = FakeOllama({"tiny", "stranger"})
    ollama.memory = ["stranger"]
    report = await make_service(ollama=ollama, hw=RTX).bench(lambda _: None)
    assert report.bench.others == ("stranger",)
    assert any("stranger" in a for a in texts(report))


async def test_one_broken_model_does_not_stop_the_bench(make_service):
    ollama = FakeOllama({"tiny", "small"})
    ollama.broken = {"tiny"}
    report = await make_service(ollama=ollama, hw=RTX).bench(lambda _: None)
    assert report.bench.models[0].error
    assert report.bench.models[1].gen_tps == 50
    assert "could not be measured" in screen(report).plain


async def test_bench_needs_ollama_and_a_model(make_service):
    with pytest.raises(AegisError, match="Ollama does not answer"):
        await make_service(ollama=FakeOllama(up=False)).bench(lambda _: None)
    with pytest.raises(AegisError, match="No model"):
        await make_service(installed=()).bench(lambda _: None)


async def test_switching_cost_is_measured(make_service):
    ollama = FakeOllama({"tiny", "small"})
    ollama.slots = 1
    report = await make_service(ollama=ollama, hw=RTX).bench(lambda _: None)
    assert report.bench.switch_s == 6  # the worker and the assessor each load again
    assert any("evict" in a for a in texts(report))
    roomy = await make_service(hw=RTX).bench(lambda _: None)
    assert roomy.bench.switch_s < 1
    assert not any("evict" in a for a in texts(roomy))


# --- findings ---

GOOD = ModelBench(id="small", load_s=3, prompt_tps=900, gen_tps=40, gpu_share=1, context=32_768)


def report_with(hw=RTX, up=True, **model):
    bench = Bench(gpu=hw.gpu, models=(GOOD.model_copy(update=model),))
    return ScanReport(hardware=hw, ollama_up=up, models=(), bench=bench)


def judged(**kw):
    return [(f.level, f"{f.text} {f.fix}") for f in findings(report_with(**kw), CONFIG)]


def test_only_good_news_when_everything_is_fine():
    assert {level for level, _ in judged()} == {Level.OK}


@pytest.mark.parametrize(
    ("change", "level", "words"),
    [
        ({"gpu_share": 0.6}, Level.WARN, "60% on the GPU"),
        ({"gpu_share": 0}, Level.FAIL, "runs on the CPU"),
        ({"context": 4096}, Level.WARN, "long input is cut"),
        ({"context": 65_536}, Level.WARN, "takes VRAM"),
        ({"gen_tps": 3}, Level.WARN, "very slow"),
        ({"up": False}, Level.FAIL, "ollama serve"),
        ({"hw": RTX.model_copy(update={"os": "Windows 11", "driver": "537.13"})}, Level.FAIL, "551.61"),
        ({"hw": Hardware(vendors=("Intel", "NVIDIA"))}, Level.FAIL, "CUDA Toolkit is not needed"),
        ({"hw": Hardware(vendors=("AMD",))}, Level.INFO, "AMD"),
        ({"hw": RTX.model_copy(update={"free_disk_gb": 4})}, Level.WARN, "disk"),
    ],
)
def test_findings_name_the_problem_and_the_fix(change, level, words):
    assert any(found == level and words in text for found, text in judged(**change))


def test_current_driver_is_fine():
    hw = RTX.model_copy(update={"os": "Windows 11", "driver": "595.79"})
    assert (Level.OK, "NVIDIA driver 595.79 works. ") in judged(hw=hw)


def test_urgent_findings_come_first():
    levels = [level for level, _ in judged(gpu_share=0, context=4096)]
    assert levels == sorted(levels, key=list(Level).index)
    assert levels[0] is Level.FAIL


# --- screen ---


async def test_every_line_of_the_screen_has_the_same_width(make_service):
    ollama = FakeOllama({"tiny", "small", "a-model-with-a-very-long-name-from-somebody:70b-instruct-q4_K_M"})
    for hw in (RTX, Hardware()):
        for report in (
            await make_service(ollama=ollama, hw=hw).scan(),
            await make_service(ollama=ollama, hw=hw).bench(lambda _: None),
        ):
            assert {len(line) for line in screen(report).plain.splitlines()} == {WIDTH}


async def test_nothing_is_cut_off_for_ordinary_names(make_service):
    ollama = FakeOllama({"tiny", "small", "gemma4:12b"})
    ollama.contexts = {"tiny": 131_072}
    report = await make_service(ollama=ollama, hw=RTX).bench(lambda _: None)
    assert "…" not in screen(report).plain
    assert "131,072" in screen(report).plain


def test_memory_map_shows_who_holds_the_vram():
    gib = 2**30 / 1e9
    loaded = {
        "tiny": Loaded(size_gb=3 * gib, vram_gb=3 * gib),
        "small": Loaded(size_gb=6 * gib, vram_gb=4 * gib),
    }
    parts = memory_map(12, 9, loaded)
    assert [(p.name, round(p.gb, 1)) for p in parts] == [
        ("tiny", 3.0),
        ("small", 4.0),
        ("other programs", 2.0),
        ("free", 3.0),
    ]


def test_memory_map_never_shows_negative_memory():
    parts = memory_map(12, 1, {"tiny": Loaded(size_gb=5, vram_gb=5)})
    assert all(p.gb >= 0 for p in parts)


# --- effect on routing ---


def pick(difficulty, data_class=DataClass.CONFIDENTIAL, status=("tiny", "small"), **kw):
    return select_model(
        RouteRequest(prompt="hi", data_class=data_class),
        Assessment(task=TaskType.CHAT, difficulty=difficulty, reason="t"),
        CONFIG,
        dict.fromkeys(status, ModelStatus.ACTIVE),
        True,
        **kw,
    )


def test_model_that_cannot_fit_is_not_suggested():
    assert pick(3).pull_suggestion == "medium"
    assert pick(3, too_big={"medium"}).pull_suggestion is None


def test_slow_model_is_used_only_without_another_sufficient_one():
    assert pick(1, slow={"tiny"}).model == "small"
    assert pick(1, status=("tiny",), slow={"tiny"}).model == "tiny"
    assert pick(2, slow={"small"}).model == "small"  # tiny is fast but not sufficient


def test_slow_local_model_never_pushes_confidential_data_out():
    assert pick(1, slow={"tiny", "small"}).model in {"tiny", "small"}


async def test_service_does_not_suggest_what_the_gpu_cannot_hold(make_service):
    request = RouteRequest(prompt="hi")
    big = make_service(assessor=FakeAssessor(3), caller=FakeCaller())
    small = make_service(assessor=FakeAssessor(3), caller=FakeCaller(), hw=RTX)
    unknown = make_service(assessor=FakeAssessor(3), caller=FakeCaller(), hw=Hardware())
    assert (await big.pipeline.run(request)).final.decision.pull_suggestion == "medium"
    assert (await small.pipeline.run(request)).final.decision.pull_suggestion is None
    assert (await unknown.pipeline.run(request)).final.decision.pull_suggestion == "medium"


async def test_bench_of_another_gpu_is_ignored(make_service):
    service = make_service(hw=RTX)
    slow = ModelBench(id="tiny", load_s=1, prompt_tps=9, gen_tps=2, gpu_share=0, context=4096)
    service.state.bench = Bench(gpu="RTX 4070", models=(slow,))
    assert (await service.machine()).slow == {"tiny"}
    service.state.bench = Bench(gpu="Old card", models=(slow,))
    assert (await service.machine()).slow == frozenset()
