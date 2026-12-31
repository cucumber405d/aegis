"""Quality measurement: routing accuracy, answers against baselines, model qualification."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import Field, ValidationError
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from .llm import Assessor
from .pipeline import Pipeline
from .types import AegisError, Assessment, Attempt, DataClass, Frozen, ModelSpec, RouteRequest, TaskType

PASS_MARK = 0.8


class EvalCase(Frozen):
    name: str
    prompt: str
    task: TaskType
    difficulty: int = Field(ge=1, le=4)
    # Answer check: every group needs at least one hit, case-insensitive. Empty: routing only.
    must_contain: tuple[tuple[str, ...], ...] = ()


# tag::route-report[]
class RouteReport(Frozen):
    cases: int
    failed: int  # the assessor returned nothing usable
    task_accuracy: float
    exact: float
    within_one: float
    under_routed: float  # rated easier than the label: the dangerous direction
    over_routed: float  # rated harder: only costs money
    misses: tuple[str, ...]


# end::route-report[]


class StrategyReport(Frozen):
    strategy: str
    cases: int
    passed: int
    cost_usd: float
    latency_s: float


def load_cases(path: Path | None = None) -> list[EvalCase]:
    try:
        if path is not None:
            text = path.read_text(encoding="utf-8")
        else:
            text = files("aegis").joinpath("golden.yaml").read_text(encoding="utf-8")
        return [EvalCase.model_validate(c) for c in yaml.safe_load(text)]
    except (OSError, yaml.YAMLError, ValidationError, TypeError) as exc:
        raise AegisError(
            f"Cannot read eval cases: {exc}", "Check the file format against golden.yaml."
        ) from exc


class _DifficultyDelta(Evaluator[str, Assessment, None]):
    def evaluate(self, ctx: EvaluatorContext[str, Assessment, None]) -> dict[str, float]:
        assert ctx.expected_output is not None
        return {
            "delta": float(ctx.output.difficulty - ctx.expected_output.difficulty),
            "task_ok": float(ctx.output.task is ctx.expected_output.task),
        }


async def eval_routing(assessor: Assessor, cases: list[EvalCase]) -> RouteReport:
    dataset = Dataset(
        name="routing",
        cases=[
            Case(
                name=c.name,
                inputs=c.prompt,
                expected_output=Assessment(task=c.task, difficulty=c.difficulty, reason="label"),
            )
            for c in cases
        ],
        evaluators=[_DifficultyDelta()],
    )

    async def task(prompt: str) -> Assessment:
        return await assessor.assess(RouteRequest(prompt=prompt))

    report = await dataset.evaluate(task, max_concurrency=1, progress=False)
    deltas = {c.name: c.scores["delta"].value for c in report.cases}
    if not deltas:
        raise AegisError("The assessor failed on every case.", "Check that its model is installed.")
    n = len(deltas)

    def share(count: int) -> float:
        return count / n

    return RouteReport(
        cases=len(cases),
        failed=len(report.failures),
        task_accuracy=share(sum(c.scores["task_ok"].value == 1 for c in report.cases)),
        exact=share(sum(d == 0 for d in deltas.values())),
        within_one=share(sum(abs(d) <= 1 for d in deltas.values())),
        under_routed=share(sum(d < 0 for d in deltas.values())),
        over_routed=share(sum(d > 0 for d in deltas.values())),
        misses=tuple(f"{name}: {delta:+.0f}" for name, delta in deltas.items() if delta),
    )


def answer_passes(case: EvalCase, attempt: Attempt) -> bool:
    if not attempt.ok or attempt.call is None:
        return False
    text = attempt.call.text.casefold()
    return all(any(option.casefold() in text for option in group) for group in case.must_contain)


def _answerable(cases: list[EvalCase]) -> list[EvalCase]:
    chosen = [c for c in cases if c.must_contain]
    if not chosen:
        raise AegisError("No case has must_contain.", "Add expected facts to the eval file.")
    return chosen


async def eval_fixed(pipeline: Pipeline, name: str, spec: ModelSpec, cases: list[EvalCase]) -> StrategyReport:
    passed, cost, latency = 0, 0.0, 0.0
    chosen = _answerable(cases)
    for case in chosen:
        attempt = await pipeline.answer_with(
            spec.id, RouteRequest(prompt=case.prompt, data_class=DataClass.PUBLIC)
        )
        passed += answer_passes(case, attempt)
        cost += attempt.cost_usd
        latency += attempt.latency_s
    return StrategyReport(strategy=name, cases=len(chosen), passed=passed, cost_usd=cost, latency_s=latency)


async def eval_router(pipeline: Pipeline, cases: list[EvalCase]) -> StrategyReport:
    passed, cost, latency = 0, 0.0, 0.0
    chosen = _answerable(cases)
    for case in chosen:
        try:
            result = await pipeline.run(RouteRequest(prompt=case.prompt, data_class=DataClass.PUBLIC))
        except AegisError:
            continue  # counts as not passed
        passed += answer_passes(case, result.final)
        cost += result.cost_usd
        latency += result.latency_s
    return StrategyReport(
        strategy="aegis", cases=len(chosen), passed=passed, cost_usd=cost, latency_s=latency
    )


async def qualify(pipeline: Pipeline, spec: ModelSpec, cases: list[EvalCase]) -> tuple[bool, StrategyReport]:
    """A model must pass most cases at or below its own tier before it gets traffic."""
    report = await eval_fixed(pipeline, spec.id, spec, [c for c in cases if c.difficulty <= spec.tier])
    return report.passed / report.cases >= PASS_MARK, report
