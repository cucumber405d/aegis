# System Scan Implementation Plan

**Goal:** `aegis scan [--bench]` and F7 show what the machine can run and how fast, and routing uses the result.

**Architecture:** `hardware.py` reads the machine, `ollama.py` gets measuring calls, a new `scan.py` holds the pure logic (fit, verdict, advice, text) and the benchmark loop. `Service` joins them; CLI and TUI print the same text.

**Spec:** [2026-12-30-system-scan-design.md](../specs/2026-12-30-system-scan-design.md)

**Execution:** inline by Claude, no agents. Commit by Dmitry at the end.

## Global constraints

- No new dependencies. Python 3.11+. Only `tui/` imports Textual.
- Fit factor 1.2. Verdict: fast >= 30, ok >= 10, slow < 10. Avoided in routing < 5 tokens/s.

## Review focus

- Ollama down: the passport still works, `--bench` gives a clear error.
- No NVIDIA GPU: `unknown`, nothing is blocked.
- One model fails while measuring: the others are still measured.
- Prompt cache: a repeated prompt must not fake the reading speed.
- Esc during a measurement: stops it, keeps the last saved result.

## Tasks

- [x] **1. Hardware and Ollama calls.** `Hardware(free_disk_gb, vram_gb, vram_used_gb, gpu, ram_gb, ram_free_gb, cpu, cores, os)`; `parse_nvidia_smi(text) -> tuple[str, float, float] | None`. `OllamaClient.sizes() -> dict[str, float]`, `.loaded() -> dict[str, Loaded]`, `.version() -> str | None`, `.generate(model, prompt, max_tokens) -> Timing`, `.unload(model)`. Tests: `test_scan.py`.
- [x] **2. Scan logic.** `scan.py`: `fit(size_gb, hw, ollama_vram_gb) -> Fit`, `verdict(tps) -> str`, `advice(report, config) -> list[str]`, `render(report) -> str`, `benchmark(client, config, installed, on_step) -> Bench`.
- [x] **3. Routing.** `select_model(..., too_big=frozenset(), slow=frozenset())`; `Service.scan()`, `Service.bench(on_step)`; result stored in `State.bench`.
- [x] **4. CLI and TUI.** `aegis scan --bench`; F7 `ScanDialog` with Measure and Close; Esc stops a measurement first. Snapshot of the dialog.
- [x] **5. Docs and impact file.**
