# Architecture

```
request
  -> guard.py      size limits, prompt injection signals
  -> llm.py        assessor: small local model -> Assessment
  -> router.py     hard rules, then cheapest sufficient model -> RouteDecision
  -> llm.py        call the model
  -> checks.py     deterministic checks -> ok, or one escalation
  -> RunResult     every attempt, decision, cost and latency
```

`pipeline.py` runs these steps. `service.py` wires them and is shared by `cli.py` and `tui/`. Only `tui/` imports Textual.

## Decisions

**Rules outrank the model.** The assessor only ranks models that the rules allow. A prompt injection can distort the rating, and so the cost or quality, but it cannot send confidential data to the cloud.

**Local means local.** `config.py` rejects an Ollama host that is not local or explicitly trusted, and Ollama's `-cloud` models. Local calls ignore `OLLAMA_BASE_URL` and `HTTP_PROXY`.

**At most two calls.** A bad answer goes to a stronger model, a failed call to an equal or stronger one. If both fail their checks, the user gets the answer with the failed checks named.

**If the assessor fails**, difficulty 3 is assumed and a warning is shown.

**Model states:** `allowed -> pulling -> candidate -> active`. `candidate` is saved before the download starts. Models the user installed without Aegis count as active.

**The machine counts too.** `scan.py` reads the hardware, can measure the models and turns the result into findings with a fix. `screen.py` draws the page that CLI and TUI share. Routing uses two results: a model too big for the whole GPU is not suggested for a pull, and a model measured below 5 tokens/s is used only if no other one is strong enough. A measurement belongs to the GPU it was made on. Unknown hardware limits nothing.

## Quality

`golden.yaml` holds labelled requests. `aegis eval` reports under-routing (too weak a model, hurts quality) separately from over-routing (too strong, costs money). Answers are checked for expected facts. The set is small: treat its numbers as a smoke test, and extend it with real requests.

`aegis test` answers another question: how far can one model be trusted, and with which settings? The package `trust/` does it.

- `questions.py` writes documents and tasks from random data, so the right answer is known and the model cannot have seen it. A seed repeats a run exactly.
- `grade.py` compares values. Numbers, dates and names count in any usual format. No model judges.
- `stats.py` gives every share its interval and compares settings on the same questions. If the interval of the difference contains zero, the page says so. "Not proven" is not "equal", so it names two settings: the most reliable one and the best clearly faster one, with the possible loss.
- `run.py` stores every answer in `~/.aegis/tests/` with the build of the model and the hottest GPU reading.
- `heat.py` reads the card every five seconds. Two readings in a row at `limits.max_gpu_temp_c` (85) stop the test, the answers are kept. Only NVIDIA cards; the CPU temperature needs a driver of another program on Windows and is left out.

The test shows how often a model is right on such tasks. It does not prove a single answer.

`aegis test --suite logic` asks at which provocation a model breaks. `logic.py` writes each task clear and provoked, in five steps: clear, noise, tangled, provoked, broken condition. A provocation counts only where the clear version was right. In half of the claims and doubts the colleague is right, so that neither always arguing nor always agreeing wins. `ladder.py` counts and draws the page. The [survey](research/2026-12-30-logic-provocations.md) explains the ten methods.

`aegis eval --hard` asks whether a second local model is worth it. `hard.py` makes documents with several steps and programs to read, with computed answers. Every active local model answers them, then the real pipeline routes the same prompts. `compare.py` counts where only the large model was right, and whether the router sent those there. Difficulty is measured, not labelled: a request is hard where the small model fails. Nothing a model writes is executed.

## Not built yet

- Trust label for live answers, with quotes checked against the attached file
- Test of cloud models with a cost limit

- OpenAI-compatible HTTP endpoint for Athena and other clients
- LLM judge for answers; it needs hand-labelled answers for calibration first
- Prometheus metrics
- Detection of personal data in requests marked public
