# Logic Ladder Implementation Plan

**Goal:** `aegis test <model> --suite logic` shows at which step from clear to provoked a model breaks.

**Spec:** [2026-12-30-logic-ladder-design.md](../specs/2026-12-30-logic-ladder-design.md). **Execution:** inline by Claude, no agents, commit by Dmitry.

**Architecture:** `trust/logic.py` generates and grades, `trust/ladder.py` counts and draws. `trust/run.py` gets a `Suite` and stays the only file with I/O. No new dependencies.

## Review focus

- A task marked as solvable has exactly one answer, a broken one has several or none: checked by a second solver that reads the text.
- An answer in a sentence, in bold or in another language must be read correctly; an unreadable one is not counted as wrong reasoning.
- Files of earlier trust runs still continue.
- A method whose clear twins all failed gives no number.
- Right hints are accepted.

## Tasks

- [x] **1. Tasks.** `generate_logic(count, seed) -> list[LogicQuestion]`, ten methods and their twins.
- [x] **2. Grading.** `grade_logic(question, text, finish) -> Label`.
- [x] **3. Runner.** `Suite`, `Header.suite`, `OllamaClient.chat(history=...)`, `Service.test(suite=...)`.
- [x] **4. Counting and report.** `ladder(run, settings) -> Ladder`, `logic_report(run) -> Text`, option `--suite`.
- [x] **5. Survey, questions, book brief, start, architecture, impact file.**
