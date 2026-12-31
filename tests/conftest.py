"""Fakes for everything external. No test touches the network or a real model."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from aegis.config import Config
from aegis.hardware import Hardware
from aegis.ollama import ChatAnswer, Loaded, ModelDetails, Timing
from aegis.service import Service
from aegis.store import StateStore
from aegis.types import AegisError, Assessment, CallResult, ModelSpec, Provider, TaskType


def spec(id: str, tier: int, *, cloud: bool = False, context: int = 32_768, **kw) -> ModelSpec:
    if cloud:
        kw = {"price_in": tier, "price_out": tier * 5} | kw
    provider = Provider.ANTHROPIC if cloud else Provider.OLLAMA
    return ModelSpec(id=id, provider=provider, tier=tier, context=context, **kw)


CONFIG = Config(
    assessor="tiny",
    models=(
        spec("tiny", 1, size_gb=3),
        spec("small", 2, size_gb=6),
        spec("medium", 3, size_gb=17),
        spec("sonnet", 3, cloud=True, context=1_000_000),
        spec("opus", 4, cloud=True, context=1_000_000),
    ),
)


# tag::fake-assessor[]
class FakeAssessor:
    def __init__(self, difficulty: int = 1, task: TaskType = TaskType.CHAT, error: Exception | None = None):
        self.difficulty, self.task, self.error = difficulty, task, error

    async def assess(self, req) -> Assessment:
        if self.error:
            raise self.error
        return Assessment(task=self.task, difficulty=self.difficulty, reason="fake")


# end::fake-assessor[]


class FakeCaller:
    """Answers per model id; an exception instance is raised."""

    def __init__(self, answers: dict[str, str | Exception | CallResult] | None = None):
        self.answers = answers or {}
        self.calls: list[tuple[str, str]] = []
        self.gate: asyncio.Event | None = None  # set to hold calls open

    async def call(self, spec: ModelSpec, prompt: str) -> CallResult:
        self.calls.append((spec.id, prompt))
        if self.gate:
            await self.gate.wait()
        answer = self.answers.get(spec.id, f"Answer from {spec.id}.")
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, CallResult):
            return answer
        return CallResult(text=answer, finish_reason="stop", tokens_in=100, tokens_out=50)


class FakeOllama:
    def __init__(self, installed: set[str] | None = None, up: bool = True):
        self.models, self.up = set(installed or ()), up
        self.gate: asyncio.Event | None = None
        self.contexts: dict[str, int] = {}
        self.broken: set[str] = set()
        self.slots = 2  # models that fit into memory together
        self.memory: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.answer = lambda prompt, temperature, thinking: "UNKNOWN"
        self.thinks = True
        self.digest = "sha256:abc"
        self.chats = 0
        self.cold_tps = 50.0  # speed of the first run after loading

    async def sizes(self) -> dict[str, float]:
        return dict.fromkeys(await self.installed(), 3.0)

    async def loaded(self) -> dict[str, Loaded]:
        contexts = dict.fromkeys(self.memory, 32_768) | self.contexts
        return {name: Loaded(size_gb=4, vram_gb=4, context=c) for name, c in contexts.items()}

    async def version(self) -> str | None:
        return "0.40.0" if self.up else None

    async def generate(self, model: str, prompt: str, max_tokens: int) -> Timing:
        self.prompts.append((model, prompt))
        if self.gate:
            await self.gate.wait()
        if model in self.broken:
            raise AegisError(f"{model} failed: out of memory")
        load = 0.1 if model in self.memory else 3.0
        self.memory = [*(m for m in self.memory if m != model), model][-self.slots :]
        return Timing(load_s=load, prompt_tps=1000, gen_tps=50 if load < 1 else self.cold_tps)

    async def details(self, model: str) -> ModelDetails:
        return ModelDetails(digest=self.digest, thinks=self.thinks)

    async def chat(self, model, prompt, *, temperature, thinking, seed, max_tokens, history=()) -> ChatAnswer:
        self.chats += 1
        if self.gate:
            await self.gate.wait()
        text = self.answer("\n".join([*(t for _, t in history), prompt]), temperature, thinking)
        return ChatAnswer(text=text, finish="stop", tokens=5, seconds=2 if thinking else 1)

    async def unload(self, model: str) -> None:
        self.memory = [m for m in self.memory if m != model]

    async def installed(self) -> set[str]:
        if not self.up:
            raise AegisError("Ollama does not answer.", "Start it with `ollama serve`.")
        return set(self.models)

    async def pull(self, model, on_progress) -> None:
        on_progress("pulling", 50, 100)
        if self.gate:
            await self.gate.wait()
        self.models.add(model)
        on_progress("success", 100, 100)


@pytest.fixture
def make_service(tmp_path: Path):
    def make(
        installed=("tiny", "small"),
        *,
        cloud=False,
        assessor=None,
        caller=None,
        ollama=None,
        hw=None,
        heat=lambda: None,
    ) -> Service:
        return Service(
            config=CONFIG,
            ollama=ollama or FakeOllama(set(installed)),
            assessor=assessor or FakeAssessor(),
            caller=caller or FakeCaller(),
            store=StateStore(tmp_path / "state.json"),
            cloud_ready=cloud,
            hardware=lambda: hw or Hardware(free_disk_gb=500, vram_gb=24),
            heat=heat,
        )

    return make
