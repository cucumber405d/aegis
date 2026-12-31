# Hard Requests Implementation Plan

**Goal:** `aegis eval --hard` shows where the small model fails, and whether the router notices.

**Architecture:** `trust/hard.py` makes and grades the tasks, a suite `hard` in `trust/run.py` runs them, `Service.compare()` joins the runs with the routes of the real pipeline, `trust/compare.py` counts and draws the page.

**Spec:** [2026-12-31-hard-requests-design.md](../specs/2026-12-31-hard-requests-design.md)

**Execution:** inline by Claude, no agents. Commit by Dmitry.

## Global constraints

- No new dependencies. Python 3.11+. Only `tui/` imports Textual.
- Nothing a model writes is executed.
- 6 families x 10 questions, sizes 1-3 and three languages in turn.

## Review focus

- Fewer than two local models are active: a clear error before the first question.
- The assessor fails: the fallback of the pipeline counts, as in real use.
- One model has fewer answers than the other: only shared questions are compared.
- An answer with a unit, bold or a thousands separator is still read.
- A second run asks nothing again.

## Tasks

- [x] **1. Tasks and grading.** `hard.py`: `Family`, `HardQuestion`, `generate_hard(per_family: int, seed: int) -> list[HardQuestion]`. Tests: `test_hard.py` with a second solver for documents, programs executed.
- [x] **2. Suite and service.** `SUITES["hard"]`; `Service.compare(on_answer, on_step) -> Comparison`.
- [x] **3. Counting and page.** `compare.py`: `Comparison`, `count(c) -> Counts`, `hard_report(c) -> Text`.
- [x] **4. CLI, docs, impact file.** `aegis eval --hard`.
