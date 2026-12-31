"""UI-free progress model. The TUI only draws what `rows` returns."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from .pipeline import Stage


class Mark(StrEnum):
    ACTIVE = "»"
    DONE = "√"
    FAILED = "×"


@dataclass
class Row:
    stage: Stage
    detail: str
    started: float
    ended: float | None = None
    mark: Mark = Mark.ACTIVE


class ProgressModel:
    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._rows: list[Row] = []
        self.pull: tuple[str, str, int] | None = None  # running pull or test: model, status, percent

    @property
    def active(self) -> bool:
        return bool(self._rows) and self._rows[-1].mark is Mark.ACTIVE

    def start(self) -> None:
        self._rows = []

    def advance(self, stage: Stage, detail: str = "") -> None:
        if self.active and self._rows[-1].stage is stage:
            self._rows[-1].detail = detail
            return
        self._close(Mark.DONE)
        self._rows.append(Row(stage, detail, self._clock()))

    def finish(self, ok: bool = True) -> None:
        self._close(Mark.DONE if ok else Mark.FAILED)

    def rows(self) -> list[tuple[Mark, str, str, float]]:
        now = self._clock()
        return [
            (r.mark, r.stage.value, r.detail, (now if r.ended is None else r.ended) - r.started)
            for r in self._rows
        ]

    def _close(self, mark: Mark) -> None:
        if self.active:
            self._rows[-1].mark = mark
            self._rows[-1].ended = self._clock()


def bar(percent: int, width: int) -> str:
    filled = max(0, min(100, percent)) * width // 100
    return "█" * filled + "░" * (width - filled)
