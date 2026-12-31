# Model Test Implementation Plan

**Goal:** `aegis test <model>` and a Test button in F8 tell how far a model can be trusted and which settings suit it.

**Spec:** [2026-12-30-model-test-design.md](../specs/2026-12-30-model-test-design.md). **Execution:** inline by Claude, no agents, commit by Dmitry.

**Architecture:** package `aegis/trust`: `questions.py` generates, `grade.py` labels, `stats.py` compares, `run.py` executes and stores, `report.py` draws. Only `run.py` does I/O. No new dependencies.

## Review focus

- A right answer in another format (1.240 / 1,240 / 1 240, dates in three languages) must count as right.
- A stopped run continues without asking a question twice; another model build under the same name starts a new file.
- A model without thinking is not asked to think.
- Equal results never produce a winner.
- One failed call does not end the run.

## Tasks

- [x] **1. Questions.** `generate(count, seed) -> list[Question]`, `facts.yaml`.
- [x] **2. Grading.** `grade(question, text, finish) -> Label`.
- [x] **3. Statistics.** `wilson(p, n)`, `paired(a, b, comparisons)`, `summarize(records)`, `recommend(summaries, records)`.
- [x] **4. Runner.** `OllamaClient.chat`, `.details`; `run_test(...)` with a JSONL file per model, size and seed.
- [x] **5. Report, CLI, TUI, config fields `temperature` and `thinking`.**
- [x] **6. Docs and impact file.**
