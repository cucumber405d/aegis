"""Small persistent state: qualification results and UI settings."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .scan import Bench


class Settings(BaseModel):
    escalate: bool = True
    offer_pull: bool = True


class State(BaseModel):
    candidates: set[str] = set()  # pulled by Aegis, not qualified yet
    settings: Settings = Settings()
    bench: Bench | None = None


class StateStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def folder(self) -> Path:
        return self._path.parent

    def load(self) -> State:
        try:
            return State.model_validate_json(self._path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, UnicodeDecodeError):
            return State()

    def save(self, state: State) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, self._path)
