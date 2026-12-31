"""Hard rules and model selection. Pure functions: no I/O and no LLM."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from .config import Config
from .guard import estimate_tokens, render_prompt
from .types import (
    AegisError,
    Assessment,
    DataClass,
    ModelSpec,
    ModelStatus,
    Rejection,
    RouteDecision,
    RouteRequest,
)


def select_model(
    req: RouteRequest,
    assessment: Assessment,
    config: Config,
    status: Mapping[str, ModelStatus],
    cloud_ready: bool,
    *,
    exclude: Collection[str] = (),
    min_tier: int = 1,
    too_big: Collection[str] = (),
    slow: Collection[str] = (),
) -> RouteDecision:
    """Pick the cheapest allowed model whose tier covers the difficulty.

    Rules decide what is allowed; the assessment only ranks what is left.
    """
    tokens_in = estimate_tokens(render_prompt(req))
    reserve = config.limits.reserve_output_tokens
    allowed: list[ModelSpec] = []
    pullable: list[ModelSpec] = []
    rejected: list[Rejection] = []

    for m in config.models:
        reason = _hard_rule(m, req, tokens_in, reserve)
        if reason is None and m.id in exclude:
            reason = "already tried"
        if reason is None and m.tier < min_tier:
            reason = f"tier {m.tier} is below {min_tier}"
        if reason is None:
            state = status.get(m.id, ModelStatus.ALLOWED)
            if not m.is_local and not cloud_ready:
                reason = "no API key"
            elif m.is_local and state is not ModelStatus.ACTIVE:
                reason = "not installed" if state is ModelStatus.ALLOWED else f"status {state}"
                if state is ModelStatus.ALLOWED and m.id not in too_big:
                    pullable.append(m)
        if reason is None:
            allowed.append(m)
        else:
            rejected.append(Rejection(model=m.id, reason=reason))

    need = assessment.difficulty

    def cost(m: ModelSpec) -> float:
        return m.cost(tokens_in, reserve)

    # tag::choice[]
    def rank(m: ModelSpec) -> tuple:
        return (m.id in slow, cost(m), assessment.task not in m.strengths, m.tier, m.size_gb)

    # end::choice[]

    if not allowed:
        hint = "Check that Ollama is running."
        if pullable:
            hint = f"Pull {min(pullable, key=lambda m: (m.tier < need, m.size_gb)).id} (F8 or `aegis pull`)."
        elif req.data_class is DataClass.PUBLIC and not cloud_ready:
            hint += " Or set ANTHROPIC_API_KEY."
        details = "; ".join(f"{r.model}: {r.reason}" for r in rejected)
        raise AegisError(f"No model can take this {req.data_class} request ({details}).", hint)

    # tag::choice[]
    sufficient = [m for m in allowed if m.tier >= need]
    best = min(sufficient, key=rank) if sufficient else max(allowed, key=lambda m: (m.tier, -cost(m)))
    # end::choice[]
    better_pulls = [m for m in pullable if m.tier >= need or m.tier > best.tier]
    return RouteDecision(
        model=best.id,
        rule="cheapest-sufficient" if sufficient else "strongest-available",
        reason=(
            f"{assessment.task}, difficulty {need}: tier {best.tier} "
            + ("is enough" if sufficient else "is the best available, below what is needed")
        ),
        underpowered=not sufficient,
        est_cost_usd=cost(best),
        rejected=tuple(rejected),
        pull_suggestion=(
            min(better_pulls, key=lambda m: (m.tier < need, m.size_gb)).id
            if better_pulls and not sufficient
            else None
        ),
    )


# tag::hard-rule[]
def _hard_rule(m: ModelSpec, req: RouteRequest, tokens_in: int, reserve: int) -> str | None:
    if req.data_class is DataClass.CONFIDENTIAL and not m.is_local:
        return "confidential data stays local"
    if tokens_in + reserve > m.context:
        return f"context too small ({tokens_in + reserve:,} > {m.context:,})"
    if req.max_cost_usd is not None and m.cost(tokens_in, reserve) > req.max_cost_usd:
        return "over the cost limit"
    return None


# end::hard-rule[]
