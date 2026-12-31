"""Typed contracts shared by the router, the CLI and the TUI."""

from __future__ import annotations

from enum import IntEnum, StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DataClass(StrEnum):
    CONFIDENTIAL = "confidential"  # local models only
    PUBLIC = "public"  # any model


class TaskType(StrEnum):
    CHAT = "chat"
    CODE = "code"
    RAG = "rag"
    SUMMARIZE = "summarize"
    TRANSLATE = "translate"
    EXTRACT = "extract"
    REASONING = "reasoning"


class Difficulty(IntEnum):
    TRIVIAL = 1
    SIMPLE = 2
    MODERATE = 3
    HARD = 4


class Provider(StrEnum):
    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"


class ModelStatus(StrEnum):
    ALLOWED = "allowed"  # in the allowlist, not installed
    PULLING = "pulling"
    CANDIDATE = "candidate"  # installed, has not passed qualification
    ACTIVE = "active"


# tag::frozen[]
class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# end::frozen[]


class Attachment(Frozen):
    name: str
    text: str


# tag::request[]
class RouteRequest(Frozen):
    prompt: str
    attachments: tuple[Attachment, ...] = ()
    # An omitted class is treated as confidential: forgetting a flag must never leak data.
    data_class: DataClass = DataClass.CONFIDENTIAL
    max_cost_usd: float | None = Field(default=None, ge=0)
    expect_json: bool = False


# end::request[]


# tag::assessment[]
class Assessment(Frozen):
    """What the assessor model says about a request."""

    task: TaskType = Field(description="Kind of work the request asks for")
    difficulty: int = Field(ge=1, le=4, description="1 trivial, 2 simple, 3 moderate, 4 hard")
    reason: str = Field(max_length=400, description="One short sentence explaining the difficulty")


# end::assessment[]


class ModelSpec(Frozen):
    id: str
    provider: Provider
    tier: int = Field(ge=1, le=4, description="Highest difficulty this model is trusted with")
    context: int = Field(gt=0, description="Usable context window in tokens")
    strengths: frozenset[TaskType] = frozenset()
    price_in: float = Field(default=0, ge=0, description="USD per 1M input tokens")
    price_out: float = Field(default=0, ge=0, description="USD per 1M output tokens")
    size_gb: float = Field(default=0, ge=0, description="Download size of a local model")
    # None: the model's own default. `aegis test` finds good values.
    temperature: float | None = Field(default=None, ge=0, le=2)
    thinking: bool | None = Field(default=None, description="Local models only")

    @property
    def is_local(self) -> bool:
        return self.provider is Provider.OLLAMA

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.price_in + tokens_out * self.price_out) / 1_000_000


class Rejection(Frozen):
    model: str
    reason: str


# tag::decision[]
class RouteDecision(Frozen):
    model: str
    rule: str
    reason: str
    underpowered: bool = False
    est_cost_usd: float = 0
    rejected: tuple[Rejection, ...] = ()
    pull_suggestion: str | None = None


# end::decision[]


class Severity(StrEnum):
    FAIL = "fail"  # triggers escalation
    WARN = "warn"  # reported only


class CheckResult(Frozen):
    name: str
    passed: bool
    severity: Severity = Severity.FAIL
    detail: str = ""


class Machine(Frozen):
    """What this machine means for routing. Empty sets: nothing known, nothing limited."""

    too_big: frozenset[str] = frozenset()  # never suggested for a pull
    slow: frozenset[str] = frozenset()  # measured below the limit, used last


class CallResult(Frozen):
    text: str
    finish_reason: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0


class Attempt(Frozen):
    decision: RouteDecision
    call: CallResult | None = None
    checks: tuple[CheckResult, ...] = ()
    error: str | None = None
    cost_usd: float = 0
    latency_s: float = 0

    @property
    def ok(self) -> bool:
        return self.call is not None and not any(
            not c.passed and c.severity is Severity.FAIL for c in self.checks
        )


class RunResult(Frozen):
    assessment: Assessment
    assessor_failed: bool
    warnings: tuple[str, ...]
    attempts: tuple[Attempt, ...]

    @property
    def final(self) -> Attempt:
        """The last attempt that produced text, or the last one if none did."""
        answered = [a for a in self.attempts if a.call is not None]
        return (answered or list(self.attempts))[-1]

    @property
    def cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts)

    @property
    def latency_s(self) -> float:
        return sum(a.latency_s for a in self.attempts)


class AegisError(Exception):
    """An expected failure with a hint the user can act on."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint
