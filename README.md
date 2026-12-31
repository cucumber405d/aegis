# Aegis

LLM routing agent. Aegis assesses a prompt and its context, picks the cheapest model that is strong enough (local or frontier), checks the answer, and escalates once if a check fails. Part of the Appa platform.

![Aegis console UI, sample data](docs/screenshot.png)

![System page, sample data](docs/screenshot-scan.png)

## What it does

- **Keeps confidential data local.** Requests are confidential unless marked public, and hard rules, not a model, enforce that. A cloud model posing as local, or a remote Ollama host, is rejected at startup.
- **Explains every decision.** You see the chosen model, the rule, and why each other model was rejected.
- **Assesses with a small local model** that returns a typed Pydantic object: task, difficulty, reason.
- **Checks answers** for emptiness, truncation, repetition loops and invalid JSON.
- **Pulls better local models** from an allowlist. A new model gets traffic only after it passes the test cases.
- **Scans the machine**: which models fit the GPU, how fast they are, and what to change. Routing uses the result.
- **Tests a model**: questions with known answers, checked by code, under several temperatures and with thinking on and off. Every number has its margin of error, and no winner is named by chance.
- **Measures itself**: routing accuracy, and answers compared with "always local" and "always frontier".

## Quick start

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```
git clone https://github.com/cucumber405d/aegis.git
cd aegis
uv sync
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b
uv run aegis                      # console UI
uv run aegis run "Explain MVCC"   # command line
```

More in [docs/start.md](docs/start.md), [docs/architecture.md](docs/architecture.md) and [docs/design.md](docs/design.md) (Russian).

## Status

Version 0.1. The code is covered by tests with fake models. The tiers in the default config are starting values that still have to be confirmed with `aegis eval` on real models.

## License

[Apache License 2.0](LICENSE)
