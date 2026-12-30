"""System scan: parsing, judgement, measuring, and its effect on routing."""

from __future__ import annotations

import json

import httpx
import pytest

from aegis.hardware import Hardware, parse_nvidia_smi
from aegis.ollama import Loaded, OllamaClient, Timing
from aegis.router import select_model
from aegis.scan import Bench, Fit, ModelBench, ScanReport, advice, fit, render, verdict
from aegis.types import AegisError, Assessment, DataClass, ModelStatus, RouteRequest, TaskType
from conftest import CONFIG, FakeAssessor, FakeCaller, FakeOllama

RTX = Hardware(gpu="RTX 4070", vram_gb=12, vram_used_gb=2.3, ram_gb=32, ram_free_gb=16, free_disk_gb=200)


# --- machine ---


def test_nvidia_smi_output():
    name, total, used = parse_nvidia_smi("NVIDIA GeForce RTX 4070, 12282, 2284\n")
    assert name == "NVIDIA GeForce RTX 4070"
    assert (round(total, 1), round(used, 1)) == (12.0, 2.2)


def test_largest_of_several_gpus_counts():
    assert parse_nvidia_smi("Small, 4096, 0\nBig, 24576, 1024\n")[0] == "Big"


@pytest.mark.parametrize("text", ["", "No devices were found", "RTX, [N/A], [N/A]"])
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
    assert "Ollama does not answer" in render(report)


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
    assert any("first answer after loading" in a for a in report.advice)


async def test_models_of_other_programs_in_memory_are_named(make_service):
    ollama = FakeOllama({"tiny", "stranger"})
    ollama.memory = ["stranger"]
    report = await make_service(ollama=ollama, hw=RTX).bench(lambda _: None)
    assert report.bench.others == ("stranger",)
    assert any("stranger" in a for a in report.advice)


async def test_one_broken_model_does_not_stop_the_bench(make_service):
    ollama = FakeOllama({"tiny", "small"})
    ollama.broken = {"tiny"}
    report = await make_service(ollama=ollama, hw=RTX).bench(lambda _: None)
    assert report.bench.models[0].error
    assert report.bench.models[1].gen_tps == 50
    assert "failed" in render(report)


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
    assert any("reloading" in a for a in report.advice)
    roomy = await make_service(hw=RTX).bench(lambda _: None)
    assert roomy.bench.switch_s < 1
    assert not any("reloading" in a for a in roomy.advice)


# --- advice ---


def report_with(**kw):
    bench = ModelBench(id="small", load_s=3, prompt_tps=900, gen_tps=40, gpu_share=1, context=32_768, **kw)
    return ScanReport(hardware=RTX, ollama_up=True, models=(), bench=Bench(gpu="RTX 4070", models=(bench,)))


def test_no_advice_when_everything_is_fine():
    assert advice(report_with(), CONFIG) == []


def test_advice_names_the_problem_and_the_fix():
    base = report_with()

    def changed(**kw):
        model = base.bench.models[0].model_copy(update=kw)
        bench = base.bench.model_copy(update={"models": (model,)})
        return " ".join(advice(base.model_copy(update={"bench": bench}), CONFIG))

    assert "60% on the GPU" in changed(gpu_share=0.6)
    assert "OLLAMA_CONTEXT_LENGTH" in changed(context=4096)
    assert "takes VRAM" in changed(context=65_536)
    assert "slow" in changed(gen_tps=3)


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
