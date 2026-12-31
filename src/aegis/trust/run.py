"""Ask the questions and keep every answer, so that a stopped run can continue."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

from pydantic import ValidationError

from ..heat import HeatWatch, ReadHeat
from ..ollama import OllamaClient
from ..types import AegisError, Frozen
from . import hard, logic, questions
from .grade import Label, grade
from .hard import HardQuestion, generate_hard
from .logic import LogicQuestion, generate_logic, grade_logic
from .questions import Question, generate
from .stats import Record, Settings

AnyQuestion = Question | LogicQuestion | HardQuestion


class Suite(NamedTuple):
    """What is asked and how it is graded."""

    version: int
    make: Callable[[int, int], Sequence[AnyQuestion]]  # size, seed
    grade: Callable[..., Label]
    quick: int
    full: int
    full_repeats: int  # above temperature 0


SUITES = {
    "trust": Suite(questions.VERSION, generate, grade, quick=60, full=200, full_repeats=3),
    "logic": Suite(logic.VERSION, generate_logic, grade_logic, quick=9, full=36, full_repeats=1),
    # Graded like logic: the last line holds the answer alone.
    "hard": Suite(hard.VERSION, generate_hard, grade_logic, quick=10, full=30, full_repeats=1),
}
MAX_ANSWER = 8000  # characters kept in the result file
MAX_FAILURES = 5  # in a row: then the server is the problem, not the model


# tag::header[]
class Header(Frozen):
    """Everything that has to be equal for answers to be comparable."""

    version: int
    model: str
    digest: str
    ollama: str | None
    questions: int
    seed: int
    max_tokens: int
    suite: str = "trust"  # files from before the logic suite do not have it


# end::header[]


class Progress(Frozen):
    done: int
    total: int
    settings: Settings
    label: Label
    left: str
    gpu_c: float | None = None
    gpu_w: float | None = None


class TestRun(Frozen):
    __test__ = False  # not a test class for pytest

    header: Header
    questions: tuple[AnyQuestion, ...]
    records: tuple[Record, ...]
    path: Path


OnAnswer = Callable[[Progress], None]


async def run_test(
    client: OllamaClient,
    model: str,
    digest: str,
    settings: Sequence[Settings],
    *,
    folder: Path,
    full: bool,
    seed: int,
    max_tokens: int,
    on_answer: OnAnswer,
    suite: str = "trust",
    heat: ReadHeat,
    max_gpu_temp_c: float,
    clock: Callable[[], float] = time.monotonic,
) -> TestRun:
    chosen = SUITES[suite]
    asked = chosen.make(chosen.full if full else chosen.quick, seed)
    header = Header(
        version=chosen.version, model=model, digest=digest, ollama=await client.version(),
        questions=len(asked), seed=seed, max_tokens=max_tokens, suite=suite,
    )  # fmt: skip
    path, known = _open(folder, header)
    # At temperature 0 a repeat shows almost nothing new.
    wanted = [
        (s, q, r)
        for s in settings
        for r in range(chosen.full_repeats if full and s.temperature > 0 else 1)
        for q in asked
    ]
    open_calls = [w for w in wanted if (w[0], w[1].id, w[2]) not in known]
    done, failures, started = len(wanted) - len(open_calls), 0, clock()
    async with HeatWatch(heat, max_gpu_temp_c) as watch:
        with path.open("a", encoding="utf-8", newline="\n") as file:
            for number, (s, question, repeat) in enumerate(open_calls, 1):
                try:
                    reply = await client.chat(
                        model, question.prompt, temperature=s.temperature, thinking=s.thinking,
                        seed=seed + repeat, max_tokens=max_tokens,
                        history=getattr(question, "history", ()),
                    )  # fmt: skip
                except AegisError as exc:
                    failures += 1
                    if failures >= MAX_FAILURES:
                        raise AegisError(
                            f"The test stopped after {failures} failures in a row. Last: {exc}",
                            "Check Ollama. The same command continues the test.",
                        ) from exc
                    continue  # not stored: the next run asks again
                failures = 0
                gpu = watch.take()
                warmth = {"gpu_c": gpu.celsius, "gpu_w": gpu.watts} if gpu else {}
                record = Record(
                    question=question.id, group=question.group, settings=s, repeat=repeat,
                    label=chosen.grade(question, reply.text, reply.finish), answer=reply.text.strip()[:MAX_ANSWER],
                    seconds=reply.seconds, tokens=reply.tokens, **warmth,
                )  # fmt: skip
                known[(s, question.id, repeat)] = record
                file.write(record.model_dump_json() + "\n")
                file.flush()
                rest = (clock() - started) / number * (len(open_calls) - number)
                on_answer(
                    Progress(
                        done=done + number,
                        total=len(wanted),
                        settings=s,
                        label=record.label,
                        left=_left(rest),
                        **warmth,
                    )
                )
                if watch.too_hot and number < len(open_calls):
                    raise AegisError(
                        f"The GPU reached {watch.peak.celsius:.0f} °C, the limit is {max_gpu_temp_c:.0f} °C. "
                        f"The test stopped after {done + number} of {len(wanted)} answers, they are kept.",
                        "Let the card cool down, clean the fans or cap the power as administrator "
                        "(nvidia-smi -pl <watts>). The same command continues the test.",
                    )
    records = tuple(known[key] for s, q, r in wanted if (key := (s, q.id, r)) in known)
    if not records:
        raise AegisError(f"{model} gave no answer.", "Check Ollama and try again.")
    return TestRun(header=header, questions=tuple(asked), records=records, path=path)


def _open(folder: Path, header: Header) -> tuple[Path, dict[tuple[Settings, str, int], Record]]:
    """The file of an equal earlier run, or a new one. Existing results are never overwritten."""
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w.-]+", "-", header.model)
    if header.suite != "trust":
        slug += f"-{header.suite}"
    for attempt in range(1, 1000):
        suffix = "" if attempt == 1 else f"-{attempt}"
        path = folder / f"{slug}-{header.questions}q-seed{header.seed}{suffix}.jsonl"
        if not path.exists():
            path.write_text(header.model_dump_json() + "\n", encoding="utf-8", newline="\n")
            return path, {}
        lines = path.read_text(encoding="utf-8").splitlines()
        try:
            if not lines or Header.model_validate_json(lines[0]) != header:
                continue
        except ValidationError:
            continue
        records = {}
        for line in lines[1:]:
            try:
                r = Record.model_validate_json(line)
            except ValidationError:
                continue  # half a line after a crash: that question is asked again
            records[(r.settings, r.question, r.repeat)] = r
        if not path.read_bytes().endswith(b"\n"):
            with path.open("a", encoding="utf-8", newline="\n") as file:
                file.write("\n")
        return path, records
    raise AegisError(f"Too many result files in {folder}.", "Move old ones away.")


def _left(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "under a minute left"
    return f"{minutes // 60} h {minutes % 60} min left" if minutes >= 60 else f"{minutes} min left"


def config_lines(run: TestRun, settings: Settings) -> str:
    """The recommendation as it goes into the model's line in config.yaml."""
    parts = [f"temperature: {settings.temperature:g}"]
    if settings.thinking is not None:
        parts.append(f"thinking: {json.dumps(settings.thinking)}")
    return ", ".join(parts)
