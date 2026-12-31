"""Composition root shared by the CLI and the TUI. Never imports Textual."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import httpx

from .config import Config, aegis_home, load_config
from .evals import StrategyReport, load_cases, qualify
from .hardware import Hardware, exceeds_gpu, probe, pull_problems
from .heat import HeatWatch, ReadHeat, read_heat
from .llm import Assessor, Caller, LlmAssessor, LlmCaller, model_factory
from .ollama import OllamaClient, Progress
from .pipeline import Pipeline
from .scan import AVOID_TPS, Bench, ModelFit, OnStep, ScanReport, benchmark, findings, fit
from .store import StateStore
from .trust.compare import Comparison, Route
from .trust.run import OnAnswer, TestRun, run_test
from .trust.stats import Settings
from .types import AegisError, Machine, ModelStatus, RouteRequest


class Service:
    def __init__(
        self,
        config: Config,
        ollama: OllamaClient,
        assessor: Assessor,
        caller: Caller,
        store: StateStore,
        cloud_ready: bool,
        hardware: Callable[[], Hardware],
        config_path: Path | None = None,
        heat: ReadHeat = read_heat,
    ) -> None:
        self.config = config
        self.assessor = assessor
        self.store = store
        self.state = store.load()
        self.cloud_ready = cloud_ready
        self.config_path = config_path
        self._ollama = ollama
        self._hardware = hardware
        self._heat = heat
        self._pulling: set[str] = set()
        self._probed: Hardware | None = None
        self.pipeline = Pipeline(config, assessor, caller, self.statuses, cloud_ready, machine=self.machine)

    async def statuses(self) -> dict[str, ModelStatus]:
        """Status of every configured model. An unreachable Ollama means nothing is installed."""
        try:
            installed = await self._ollama.installed()
        except AegisError:
            installed = set()
        result = {}
        for m in self.config.models:
            if not m.is_local:
                result[m.id] = ModelStatus.ACTIVE
            elif m.id in self._pulling:
                result[m.id] = ModelStatus.PULLING
            elif m.id.removesuffix(":latest") not in installed:
                result[m.id] = ModelStatus.ALLOWED
            elif m.id in self.state.candidates:
                result[m.id] = ModelStatus.CANDIDATE
            else:
                result[m.id] = ModelStatus.ACTIVE  # installed by the user before: trusted as is
        return result

    async def check_ollama(self) -> None:
        """Raise a helpful error when Ollama is down."""
        await self._ollama.installed()

    async def context_warnings(self) -> list[str]:
        """Ollama cuts long input silently when its window is smaller than the configured one."""
        loaded = await self._ollama.loaded()
        return [
            f"{m.id} runs with a {actual:,} token window, the config says {m.context:,}: long input is cut. "
            f"Set OLLAMA_CONTEXT_LENGTH={m.context} and restart Ollama, or lower context in the config."
            for m in self.config.models
            if m.is_local
            and (entry := loaded.get(m.id.removesuffix(":latest")))
            and (actual := entry.context or m.context) < m.context
        ]

    async def _probe(self) -> Hardware:
        self._probed = await asyncio.to_thread(self._hardware)
        return self._probed

    async def machine(self) -> Machine:
        """Limits for routing. The GPU is read once per session, free memory plays no role here."""
        hw = self._probed or await self._probe()
        bench = self._valid_bench(hw)
        return Machine(
            too_big=frozenset(m.id for m in self.config.models if m.is_local and exceeds_gpu(m.size_gb, hw)),
            slow=frozenset(m.id for m in bench.models if m.gen_tps is not None and m.gen_tps < AVOID_TPS)
            if bench
            else frozenset(),
        )

    def _valid_bench(self, hw: Hardware) -> Bench | None:
        bench = self.state.bench
        return bench if bench and bench.gpu == hw.gpu else None

    async def scan(self) -> ScanReport:
        """Read the machine and judge every known local model. Changes nothing."""
        hw = await self._probe()
        try:
            sizes, up = await self._ollama.sizes(), True
        except AegisError:
            sizes, up = {}, False
        loaded = await self._ollama.loaded()
        ollama_vram = sum(m.vram_gb for m in loaded.values())
        configured = {m.id.removesuffix(":latest"): m for m in self.config.models if m.is_local}
        models = tuple(
            ModelFit(
                id=name,
                size_gb=(size := sizes.get(name) or configured[name].size_gb),
                installed=name in sizes,
                configured=name in configured,
                fit=fit(size, hw, ollama_vram),
            )
            for name in [*configured, *sorted(sizes.keys() - configured.keys())]
        )
        report = ScanReport(
            hardware=hw,
            heat=await asyncio.to_thread(self._heat),
            ollama_up=up,
            ollama_version=await self._ollama.version(),
            models=models,
            bench=self._valid_bench(hw),
            loaded=loaded,
        )
        return report.model_copy(update={"findings": tuple(findings(report, self.config))})

    async def bench(self, on_step: OnStep) -> ScanReport:
        """Measure the installed models of the config and remember the result for routing."""
        installed = await self._ollama.installed()
        hw = await self._probe()
        async with HeatWatch(self._heat, self.config.limits.max_gpu_temp_c) as watch:
            bench = await benchmark(self._ollama, self.config, installed, hw.gpu, on_step)
        self.state.bench = bench.model_copy(update={"peak_c": watch.peak.celsius if watch.peak else None})
        self.save_state()
        return await self.scan()

    async def pull(self, model_id: str, on_progress: Progress) -> str | None:
        """Pull an allowlisted model; it stays a candidate until qualified. Returns a hardware warning."""
        spec = self.config.spec(model_id)  # raises for anything outside the allowlist
        if not spec.is_local:
            raise AegisError(f"{model_id} is a cloud model, there is nothing to pull.")
        if model_id in self._pulling:
            raise AegisError(f"{model_id} is already being pulled.")
        if model_id.removesuffix(":latest") in await self._ollama.installed():
            raise AegisError(f"{model_id} is already installed.")
        # tag::pull[]
        problem, warning = pull_problems(spec, await asyncio.to_thread(self._hardware))
        if problem:
            raise AegisError(f"Cannot pull {model_id}: {problem}.", "Free some space first.")
        self._pulling.add(model_id)
        try:
            # Recorded before the download, so a crash cannot leave an untested model active.
            self.state.candidates.add(model_id)
            self.save_state()
            await self._ollama.pull(model_id, on_progress)
        finally:
            self._pulling.discard(model_id)
        # end::pull[]
        return warning

    async def qualify(self, model_id: str) -> tuple[bool, StrategyReport]:
        """Run the golden cases on one model and activate it if it passes."""
        spec = self.config.spec(model_id)
        passed, report = await qualify(self.pipeline, spec, load_cases())
        if passed:
            self.state.candidates.discard(model_id)
        elif spec.is_local:
            self.state.candidates.add(model_id)
        self.save_state()
        return passed, report

    async def test(
        self,
        model_id: str,
        on_answer: OnAnswer,
        *,
        full: bool = False,
        seed: int = 1,
        temperatures: Sequence[float] = (0, 0.7),
        thinking: Sequence[bool] = (False, True),
        suite: str = "trust",
    ) -> TestRun:
        """Ask questions with known answers under several settings. A stopped run continues next time."""
        spec = self.config.spec(model_id)
        if not spec.is_local:
            raise AegisError(f"{model_id} is a cloud model. Only local models can be tested for now.")
        if model_id.removesuffix(":latest") not in await self._ollama.installed():
            raise AegisError(f"{model_id} is not installed.", f"aegis pull {model_id}")
        details = await self._ollama.details(model_id)
        modes: Sequence[bool | None] = thinking if details.thinks else (None,)
        return await run_test(
            self._ollama,
            model_id,
            details.digest,
            [Settings(temperature=t, thinking=m) for m in modes for t in temperatures],
            folder=self.store.folder / "tests",
            full=full,
            seed=seed,
            max_tokens=self.config.limits.reserve_output_tokens,
            on_answer=on_answer,
            suite=suite,
            heat=self._heat,
            max_gpu_temp_c=self.config.limits.max_gpu_temp_c,
        )

    async def compare(self, on_answer: OnAnswer, on_step: OnStep, *, seed: int = 1) -> Comparison:
        """Ask every active local model the hard questions, then let the real pipeline route them."""
        status = await self.statuses()
        local = [m for m in self.config.models if m.is_local and status[m.id] is ModelStatus.ACTIVE]
        if len(local) < 2:
            raise AegisError("The comparison needs two active local models.", "Pull one: aegis pull <model>.")
        runs = []
        for spec in sorted(local, key=lambda m: m.tier):  # one after the other: nothing is reloaded
            on_step(f"Asking {spec.id}")
            runs.append(
                await self.test(
                    spec.id, on_answer, seed=seed, temperatures=(0,), thinking=(False,), suite="hard"
                )
            )
        on_step(f"Routing with {self.config.assessor}")
        routes = []
        for question in runs[0].questions:
            started = time.monotonic()
            # Confidential by default, so only local models are considered.
            assessment, failed, _, decision = await self.pipeline.route(RouteRequest(prompt=question.prompt))
            routes.append(
                Route(
                    question=question.id,
                    difficulty=assessment.difficulty,
                    model=decision.model,
                    failed=failed,
                    seconds=time.monotonic() - started,
                )
            )
        return Comparison(runs=tuple(runs), routes=tuple(routes))

    def save_state(self) -> None:
        self.store.save(self.state)


def build_service(
    env: Mapping[str, str], config_path: Path | None = None
) -> tuple[Service, httpx.AsyncClient]:
    """Wire the real dependencies. The caller closes the HTTP client."""
    home = aegis_home(env)
    if config_path is not None and not config_path.exists():
        raise AegisError(f"No such file: {config_path}", "Check --config.")
    path = config_path or home / "config.yaml"
    config = load_config(path)
    key = env.get("ANTHROPIC_API_KEY") or None
    factory = model_factory(config, key)
    # trust_env=False: a proxy from the environment must not see local traffic.
    http = httpx.AsyncClient(base_url=config.ollama.base_url, trust_env=False)
    models_dir = (
        Path(env["OLLAMA_MODELS"]) if env.get("OLLAMA_MODELS") else Path.home() / ".ollama" / "models"
    )
    service = Service(
        config=config,
        ollama=OllamaClient(http),
        assessor=LlmAssessor(factory, config),
        caller=LlmCaller(factory, config),
        store=StateStore(home / "state.json"),
        cloud_ready=key is not None,
        hardware=lambda: probe(models_dir),
        config_path=path if path.exists() else None,
    )
    return service, http
