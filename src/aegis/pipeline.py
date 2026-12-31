"""One request from input check to checked answer."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum

from .checks import check_answer
from .config import Config
from .guard import check_input, render_prompt
from .llm import MODEL_ERRORS, Assessor, Caller
from .router import select_model
from .types import (
    AegisError,
    Assessment,
    Attempt,
    Machine,
    ModelStatus,
    RouteDecision,
    RouteRequest,
    RunResult,
    TaskType,
)

log = logging.getLogger("aegis")


class Stage(StrEnum):
    INPUT = "Check input"
    ASSESS = "Assess"
    ROUTE = "Route"
    ANSWER = "Answer"
    VERIFY = "Verify"
    ESCALATE = "Escalate"


OnStage = Callable[[Stage, str], None]
MachineSource = Callable[[], Awaitable[Machine]]
StatusSource = Callable[[], Awaitable[Mapping[str, ModelStatus]]]

# Used when the assessor fails. Moderate avoids sending hard work to the weakest model.
FALLBACK = Assessment(task=TaskType.CHAT, difficulty=3, reason="assessor failed, assuming moderate")


async def _unknown_machine() -> Machine:
    return Machine()


class Pipeline:
    def __init__(
        self,
        config: Config,
        assessor: Assessor,
        caller: Caller,
        status: StatusSource,
        cloud_ready: bool,
        clock: Callable[[], float] = time.monotonic,
        machine: MachineSource = _unknown_machine,
    ) -> None:
        self._config = config
        self._assessor = assessor
        self._caller = caller
        self._status = status
        self._cloud_ready = cloud_ready
        self._clock = clock
        self._machine = machine

    async def route(
        self, req: RouteRequest, on_stage: OnStage = lambda *_: None
    ) -> tuple[Assessment, bool, tuple[str, ...], RouteDecision]:
        """Decide without calling the answering model."""
        on_stage(Stage.INPUT, "")
        warnings = check_input(req, self._config.limits)
        on_stage(Stage.ASSESS, self._config.assessor)
        failed = False
        try:
            assessment = await self._assessor.assess(req)
        except MODEL_ERRORS as exc:
            log.warning("assessor failed: %s", type(exc).__name__)
            assessment, failed = FALLBACK, True
            warnings += (f"assessor {self._config.assessor} failed, assuming moderate difficulty",)
        on_stage(Stage.ROUTE, f"{assessment.task}, difficulty {assessment.difficulty}")
        try:
            return assessment, failed, warnings, await self._select(req, assessment)
        except AegisError as exc:
            if failed and (await self._status()).get(self._config.assessor) is ModelStatus.ALLOWED:
                exc.hint = f"Start Ollama and pull the assessor first: {self._config.assessor}."
            raise

    async def run(
        self, req: RouteRequest, *, escalate: bool = True, on_stage: OnStage = lambda *_: None
    ) -> RunResult:
        assessment, failed, warnings, decision = await self.route(req, on_stage)
        on_stage(Stage.ANSWER, decision.model)
        # tag::escalate[]
        attempts = [await self._attempt(req, assessment, decision, on_stage)]
        if escalate and not attempts[0].ok:
            first = attempts[0]
            # A broken call may be retried on an equal model, a bad answer needs a stronger one.
            tier = self._config.spec(decision.model).tier
            try:
                second = await self._select(
                    req, assessment, exclude={decision.model}, min_tier=tier if first.error else tier + 1
                )
            except AegisError as exc:
                log.info("no escalation: %s", exc)
            else:
                on_stage(Stage.ESCALATE, second.model)
                attempts.append(await self._attempt(req, assessment, second, on_stage))
        # end::escalate[]
        result = RunResult(
            assessment=assessment, assessor_failed=failed, warnings=warnings, attempts=tuple(attempts)
        )
        if result.final.call is None:
            errors = "; ".join(f"{a.decision.model}: {a.error}" for a in attempts)
            raise AegisError(f"No model answered ({errors}).", "Check Ollama, the network and the API key.")
        return result

    async def answer_with(self, model_id: str, req: RouteRequest) -> Attempt:
        """Call one fixed model: used for baselines and qualification."""
        assessment = Assessment(task=TaskType.CHAT, difficulty=1, reason="fixed model")
        decision = RouteDecision(model=model_id, rule="fixed", reason="chosen by the caller")
        return await self._attempt(req, assessment, decision, lambda *_: None)

    async def _select(self, req: RouteRequest, assessment: Assessment, **kwargs) -> RouteDecision:
        machine = await self._machine()
        return select_model(
            req,
            assessment,
            self._config,
            await self._status(),
            self._cloud_ready,
            too_big=machine.too_big,
            slow=machine.slow,
            **kwargs,
        )

    async def _attempt(
        self, req: RouteRequest, assessment: Assessment, decision: RouteDecision, on_stage: OnStage
    ) -> Attempt:
        spec = self._config.spec(decision.model)
        started = self._clock()
        try:
            call = await self._caller.call(spec, render_prompt(req))
        except MODEL_ERRORS as exc:
            log.warning("%s failed: %s", spec.id, type(exc).__name__)
            return Attempt(
                decision=decision, error=str(exc) or type(exc).__name__, latency_s=self._clock() - started
            )
        latency = self._clock() - started
        on_stage(Stage.VERIFY, spec.id)
        return Attempt(
            decision=decision,
            call=call,
            checks=check_answer(req, assessment, call),
            cost_usd=spec.cost(call.tokens_in, call.tokens_out),
            latency_s=latency,
        )
