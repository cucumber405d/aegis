"""System scan: what fits, how fast it is, what to change. The benchmark is the only I/O."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Collection
from enum import StrEnum

from .config import Config
from .hardware import VRAM_FACTOR, Hardware, exceeds_gpu
from .ollama import OllamaClient
from .types import AegisError, Frozen

FAST_TPS, OK_TPS = 30, 10  # generated tokens per second; reading speed of a person is about 5
AVOID_TPS = 5
SWITCH_LIMIT_S = 1.0

OnStep = Callable[[str], None]


class Fit(StrEnum):
    FULL = "fits the GPU"
    PARTIAL = "partly on the CPU"
    NO = "too big"
    UNKNOWN = "unknown"


class ModelFit(Frozen):
    id: str
    size_gb: float
    installed: bool
    configured: bool
    fit: Fit


class ModelBench(Frozen):
    id: str
    load_s: float | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None  # second run, the model is warm
    first_tps: float | None = None  # first run, right after loading
    gpu_share: float | None = None
    context: int | None = None
    error: str | None = None


class Bench(Frozen):
    gpu: str | None  # a result is only valid for the card it was measured on
    models: tuple[ModelBench, ...]
    worker: str | None = None
    others: tuple[str, ...] = ()  # models outside the config that were in memory
    switch_s: float | None = None  # loading time of one assessor -> worker round trip


class ScanReport(Frozen):
    hardware: Hardware
    ollama_up: bool
    ollama_version: str | None = None
    models: tuple[ModelFit, ...]
    bench: Bench | None = None
    advice: tuple[str, ...] = ()


def fit(size_gb: float, hw: Hardware, ollama_vram_gb: float) -> Fit:
    """Estimate from free memory. Memory held by Ollama itself can be reused."""
    if hw.vram_gb is None or hw.vram_used_gb is None:
        return Fit.UNKNOWN
    need = size_gb * VRAM_FACTOR
    free = min(hw.vram_gb, hw.vram_gb - hw.vram_used_gb + ollama_vram_gb)
    if need <= free:
        return Fit.FULL
    if hw.ram_free_gb is not None and need > free + hw.ram_free_gb:
        return Fit.NO
    return Fit.PARTIAL


def verdict(tps: float) -> str:
    return "fast" if tps >= FAST_TPS else "ok" if tps >= OK_TPS else "slow"


def _prompt() -> str:
    """About 1000 tokens. The random start keeps Ollama's prompt cache out of the measurement."""
    filler = "The office checks every form, writes a short note and sends it to the next desk. "
    return f"{uuid.uuid4().hex}\n{filler * 60}\nWrite a detailed report about the work of this office."


async def _wait_unloaded(client: OllamaClient, names: Collection[str]) -> None:
    """Ollama frees memory in the background. After 10 s measure anyway."""
    short = {n.removesuffix(":latest") for n in names}
    for _ in range(20):
        if not short & (await client.loaded()).keys():
            return
        await asyncio.sleep(0.5)


async def benchmark(
    client: OllamaClient, config: Config, installed: Collection[str], gpu: str | None, on_step: OnStep
) -> Bench:
    names = [m.id for m in config.models if m.is_local and m.id.removesuffix(":latest") in installed]
    if not names:
        raise AegisError("No model from the config is installed.", "Pull one first (F8 or `aegis pull`).")
    known = {m.id.removesuffix(":latest") for m in config.models}
    others = tuple(sorted((await client.loaded()).keys() - known))
    results = []
    for name in names:
        on_step(f"Measuring {name}")
        for other in names:
            await client.unload(other)  # every model gets the whole GPU
        await _wait_unloaded(client, names)
        try:
            cold = await client.generate(name, _prompt(), 128)
            # The first run can be several times slower, so only the second one is the speed.
            warm = await client.generate(name, _prompt(), 128)
        except AegisError as exc:
            results.append(ModelBench(id=name, error=str(exc)))
            continue
        loaded = (await client.loaded()).get(name.removesuffix(":latest"))
        results.append(
            ModelBench(
                id=name,
                load_s=cold.load_s,
                prompt_tps=warm.prompt_tps,
                gen_tps=warm.gen_tps,
                first_tps=cold.gen_tps,
                gpu_share=loaded.vram_gb / loaded.size_gb if loaded and loaded.size_gb else None,
                context=loaded.context if loaded else None,
            )
        )
    working = [r.id for r in results if r.error is None]
    worker = next((name for name in reversed(working) if name != config.assessor), None)
    switch = None
    if worker and config.assessor in working:
        on_step(f"Measuring the switch {config.assessor} / {worker}")
        try:
            loads = [
                (await client.generate(name, "Say hi.", 4)).load_s
                for name in (config.assessor, worker, config.assessor, worker)
            ]
            switch = sum(loads[2:])  # both were loaded once: whatever loads now was evicted
        except AegisError:
            pass  # shown as not measured
    return Bench(gpu=gpu, models=tuple(results), worker=worker, others=others, switch_s=switch)


def advice(report: ScanReport, config: Config) -> list[str]:
    hw, tips = report.hardware, []
    if hw.vram_gb is None:
        tips.append("No NVIDIA GPU found: fit is unknown. Measure to see the real speed.")
    for m in report.models:
        if m.configured and not m.installed and exceeds_gpu(m.size_gb, hw):
            tips.append(
                f"{m.id} needs about {m.size_gb * VRAM_FACTOR:.0f} GB VRAM. Aegis will not suggest it."
            )
    if report.bench is None:
        return tips
    for b in report.bench.models:
        spec = next((m for m in config.models if m.id == b.id), None)
        if spec is None or b.error:
            continue
        if b.gpu_share is not None and b.gpu_share < 0.99:
            tips.append(
                f"{b.id} runs only {b.gpu_share:.0%} on the GPU. Close programs that use the GPU "
                f"or lower OLLAMA_CONTEXT_LENGTH."
            )
        if b.context and b.context < spec.context:
            tips.append(
                f"{b.id} has a {b.context:,} token window, the config says {spec.context:,}: long input is cut. "
                f"Set OLLAMA_CONTEXT_LENGTH={spec.context} or lower context in the config, then measure again."
            )
        if b.context and b.context > spec.context:
            tips.append(
                f"{b.id} has a {b.context:,} token window, Aegis uses only {spec.context:,}. The rest takes VRAM. "
                f"Set the context length of Ollama to {spec.context} (app settings or OLLAMA_CONTEXT_LENGTH)."
            )
        if b.gen_tps and b.first_tps and b.gen_tps > 2 * b.first_tps:
            tips.append(
                f"{b.id}: the first answer after loading is slow, {b.first_tps:.0f} instead of {b.gen_tps:.0f} "
                f"tokens/s. Fewer reloads help."
            )
        if b.gen_tps is not None and b.gen_tps < AVOID_TPS:
            tips.append(f"{b.id} is very slow. Aegis uses it only if no other model is strong enough.")
    if report.bench.others:
        names = ", ".join(report.bench.others)
        tips.append(f"Loaded by other programs and taking memory during the measurement: {names}.")
    switch, worker = report.bench.switch_s, report.bench.worker
    if switch is not None and switch > SWITCH_LIMIT_S:
        tips.append(
            f"{config.assessor} and {worker} do not stay in memory together: reloading costs about "
            f"{switch:.1f} s per request. Free VRAM, lower the context, or use {worker} as the assessor too."
        )
    return tips


def _gb(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.1f} GB"


def render(report: ScanReport) -> str:
    hw, bench = report.hardware, report.bench
    free = hw.vram_gb - hw.vram_used_gb if hw.vram_gb is not None and hw.vram_used_gb is not None else None
    ollama = report.ollama_version or "version unknown"
    lines = [
        "SYSTEM",
        f"  OS      {hw.os or 'unknown'}",
        f"  CPU     {hw.cpu or 'unknown'}, {hw.cores or '?'} threads",
        f"  RAM     {_gb(hw.ram_gb)}, free {_gb(hw.ram_free_gb)}",
        f"  GPU     {hw.gpu or 'unknown'}",
        f"  VRAM    {_gb(hw.vram_gb)}, free {_gb(free)}",
        f"  Disk    free {_gb(hw.free_disk_gb)}",
        f"  Ollama  {ollama if report.ollama_up else 'Ollama does not answer. Start it with `ollama serve`.'}",
        "",
        "MODELS (estimate from size and free memory)",
    ]
    for m in report.models:
        note = "" if m.installed else ", not installed"
        note += "" if m.configured else ", not in the config"
        lines.append(f"  {m.id:<24}{m.size_gb:5.1f} GB  {m.fit}{note}")
    lines += ["", "SPEED"]
    if bench is None:
        lines.append("  Not measured yet.")
    else:
        lines.append(f"  {'model':<24}{'load':>7}{'read t/s':>10}{'write t/s':>11}{'on GPU':>8}{'window':>9}")
        for b in bench.models:
            if b.error or b.load_s is None or b.prompt_tps is None or b.gen_tps is None:
                lines.append(f"  {b.id:<24} failed: {b.error}")
                continue
            share = "?" if b.gpu_share is None else f"{b.gpu_share:.0%}"
            window = "?" if b.context is None else f"{b.context:,}"
            lines.append(
                f"  {b.id:<24}{b.load_s:>6.1f}s{b.prompt_tps:>10.0f}{b.gen_tps:>11.1f}{share:>8}{window:>9}"
                f"  {verdict(b.gen_tps)}"
            )
        if bench.switch_s is not None:
            lines.append(f"  Loading per request, assessor and {bench.worker}: {bench.switch_s:.1f}s")
    lines += ["", "ADVICE"]
    lines += [f"  {i}. {tip}" for i, tip in enumerate(report.advice, 1)] or ["  Nothing to change."]
    return "\n".join(lines)
