"""System scan: what fits, how fast it is, what to change. The benchmark is the only I/O."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Collection
from enum import StrEnum

from .config import Config
from .hardware import MIN_DRIVER, VRAM_FACTOR, Hardware, driver_too_old, exceeds_gpu
from .heat import Heat
from .ollama import Loaded, OllamaClient
from .types import AegisError, Frozen

FAST_TPS, OK_TPS = 30, 10  # generated tokens per second; reading speed of a person is about 5
AVOID_TPS = 5
SWITCH_LIMIT_S = 1.0
LOW_DISK_GB = 10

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
    peak_c: float | None = None  # hottest moment of the GPU while measuring
    switch_s: float | None = None  # loading time of one assessor -> worker round trip


class Level(StrEnum):
    """Ordered from urgent to fine."""

    FAIL = "fail"
    WARN = "warn"
    INFO = "info"
    OK = "ok"


class Finding(Frozen):
    level: Level
    text: str
    fix: str = ""


class ScanReport(Frozen):
    hardware: Hardware
    heat: Heat | None = None
    ollama_up: bool
    ollama_version: str | None = None
    models: tuple[ModelFit, ...]
    bench: Bench | None = None
    loaded: dict[str, Loaded] = {}  # in memory right now
    findings: tuple[Finding, ...] = ()


# tag::fit[]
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


# end::fit[]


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
        # tag::measure[]
        for other in names:
            await client.unload(other)  # every model gets the whole GPU
        await _wait_unloaded(client, names)
        try:
            cold = await client.generate(name, _prompt(), 128)
            # The first run can be several times slower, so only the second one is the speed.
            warm = await client.generate(name, _prompt(), 128)
        # end::measure[]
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


def findings(report: ScanReport, config: Config) -> list[Finding]:
    """What is fine, what to fix and how. Urgent first."""
    found = [
        *_gpu_findings(report),
        *_model_findings(report, config),
        *_bench_findings(report, config),
    ]
    if report.heat and report.heat.celsius >= config.limits.max_gpu_temp_c:
        found.append(
            Finding(
                level=Level.WARN,
                text=f"The GPU is hot: {report.heat.celsius:.0f} °C.",
                fix="Clean the fans, or cap the power as administrator: nvidia-smi -pl <watts>.",
            )
        )
    disk = report.hardware.free_disk_gb
    if disk is not None and disk < LOW_DISK_GB:
        found.append(
            Finding(
                level=Level.WARN,
                text=f"Only {disk:.0f} GB of disk are free.",
                fix="Remove models you do not use: ollama rm <model>.",
            )
        )
    order = list(Level)
    return sorted(found, key=lambda f: order.index(f.level))


def _gpu_findings(report: ScanReport) -> list[Finding]:
    hw = report.hardware
    if not report.ollama_up:
        return [Finding(level=Level.FAIL, text="Ollama does not answer.", fix="Start it: ollama serve.")]
    if hw.gpu is None:
        if "NVIDIA" in hw.vendors:
            text = "An NVIDIA card is installed, but its driver does not answer. Models run on the CPU."
            fix = "Install the current NVIDIA driver and restart Ollama. The CUDA Toolkit is not needed."
            return [Finding(level=Level.FAIL, text=text, fix=fix)]
        cards = " and ".join(hw.vendors) or "no supported"
        text = f"No NVIDIA card ({cards} graphics): GPU memory is unknown."
        return [Finding(level=Level.INFO, text=text, fix="Measure to see the real speed.")]
    if driver_too_old(hw):
        minimum = MIN_DRIVER[(hw.os or "").split(" ")[0]]
        text = f"NVIDIA driver {hw.driver} is too old, Ollama needs {minimum:.2f}."
        return [Finding(level=Level.FAIL, text=text, fix="Update the driver and restart Ollama.")]
    return [Finding(level=Level.OK, text=f"NVIDIA driver {hw.driver or 'version unknown'} works.")]


def _model_findings(report: ScanReport, config: Config) -> list[Finding]:
    return [
        Finding(
            level=Level.INFO,
            text=f"{m.id} needs about {m.size_gb * VRAM_FACTOR:.0f} GB VRAM. Aegis will not suggest it.",
        )
        for m in report.models
        if m.configured and not m.installed and exceeds_gpu(m.size_gb, report.hardware)
    ]


def _bench_findings(report: ScanReport, config: Config) -> list[Finding]:
    bench, found = report.bench, []
    if bench is None:
        return [Finding(level=Level.INFO, text="Speed is not measured yet.", fix="aegis scan --bench")]
    windows: dict[tuple[int, int], list[str]] = {}
    on_gpu = []
    for b in bench.models:
        if b.error:
            found.append(Finding(level=Level.FAIL, text=f"{b.id} could not be measured.", fix=b.error))
            continue
        spec = next((m for m in config.models if m.id == b.id), None)
        if spec is None:
            continue
        if b.context and b.context != spec.context:
            windows.setdefault((b.context, spec.context), []).append(b.id)
        if b.gpu_share is not None and b.gpu_share >= 0.99:
            on_gpu.append(b.id)
        elif b.gpu_share is not None and report.hardware.gpu:
            nothing = b.gpu_share < 0.01
            where = "runs on the CPU" if nothing else f"is only {b.gpu_share:.0%} on the GPU"
            fix = "Close programs that use the GPU, lower the context, or try OLLAMA_KV_CACHE_TYPE=q8_0."
            found.append(
                Finding(level=Level.FAIL if nothing else Level.WARN, text=f"{b.id} {where}.", fix=fix)
            )
        if b.gen_tps and b.first_tps and b.gen_tps > 2 * b.first_tps:
            text = f"{b.id}: first answer after loading is slow, {b.first_tps:.0f} t/s instead of {b.gen_tps:.0f}."
            found.append(Finding(level=Level.INFO, text=text, fix="Fewer reloads help."))
        if b.gen_tps is not None and b.gen_tps < AVOID_TPS:
            text = f"{b.id} is very slow. Aegis uses it only if no other model is strong enough."
            found.append(Finding(level=Level.WARN, text=text, fix="Use a smaller model."))
    for (actual, wanted), names in windows.items():
        effect = "long input is cut" if actual < wanted else "the rest takes VRAM"
        found.append(
            Finding(
                level=Level.WARN,
                text=f"Window is {actual:,} tokens, Aegis uses {wanted:,}: {effect} ({', '.join(names)}).",
                fix=f"Set the context length to {wanted} in the Ollama app or OLLAMA_CONTEXT_LENGTH={wanted}.",
            )
        )
    if bench.others:
        text = f"Other programs had models in memory during the measurement: {', '.join(bench.others)}."
        found.append(Finding(level=Level.WARN, text=text, fix="Close them and measure again."))
    if bench.switch_s is not None and bench.switch_s > SWITCH_LIMIT_S:
        text = f"{config.assessor} and {bench.worker} evict each other: reloading costs {bench.switch_s:.1f} s per request."
        fix = f"Free VRAM, lower the context, or use {bench.worker} as the assessor too."
        found.append(Finding(level=Level.WARN, text=text, fix=fix))
    elif bench.switch_s is not None:
        text = f"{config.assessor} and {bench.worker} stay in memory together."
        found.append(Finding(level=Level.OK, text=text))
    if on_gpu:
        found.append(Finding(level=Level.OK, text=f"Fully on the GPU: {', '.join(on_gpu)}."))
    return found
