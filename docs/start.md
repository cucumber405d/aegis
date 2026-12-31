# Build and run

## Set up

```
uv sync
```

Ollama must run with a context window that matches `context` in the config. Its default can be only 4k tokens on GPUs below 24 GB, and longer input is then cut silently. Aegis warns when it sees this.

Windows (PowerShell, then restart Ollama):

```
setx OLLAMA_CONTEXT_LENGTH 32768
```

If 32768 does not fit into VRAM, use a smaller value in both places.

```
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b
```

Cloud models are optional. Set `ANTHROPIC_API_KEY` in the environment, never in a file of this repository.

## GPU

Ollama brings its own CUDA libraries, the CUDA Toolkit is not needed. What counts is the NVIDIA driver: 551.61 or newer on Windows, 550 or newer on Linux. `uv run aegis scan` checks it.

## Run

```
uv run aegis                                    # console UI
uv run aegis models                             # what is installed
uv run aegis scan                               # what this machine can run, seconds
uv run aegis scan --bench                       # measure the installed models, minutes
uv run aegis route "..."                        # decision only
uv run aegis test qwen3.5:9b --think off        # can the model be trusted? minutes
uv run aegis test qwen3.5:9b                    # with thinking, about half an hour
uv run aegis test qwen3.5:9b --suite logic       # which provocation breaks it? 4 hours, --think off half an hour
uv run aegis test qwen3.5:9b --full             # 200 questions with repeats, hours
uv run aegis run "..." -f notes.md              # confidential: local models only
uv run aegis run "..." --public                 # cloud allowed
uv run aegis pull qwen3.5:27b                   # download, test, activate
```

Exit codes: 0 ok, 1 error, 2 answered but a check failed.

From WSL with Ollama on Windows, set `ollama.base_url` to the Windows host and add that host to `trusted_hosts`.

## Test

```
uv run pytest                                   # fast, no models needed
uv run pytest --snapshot-update                 # after an intended UI change
uv run ruff check . && uv run ruff format --check .
uv run aegis eval                               # routing accuracy, real assessor
uv run aegis eval --hard                        # is the larger local model needed? about 20 minutes
uv run aegis eval --answers                     # against baselines, uses paid models if a key is set
```

## Files

`~/.aegis/` (or `AEGIS_HOME`): `config.yaml` (optional, replaces the defaults in `src/aegis/default_config.yaml`), `state.json`, `aegis.log`, `tests/` (every answer of a model test). Your prompts and answers are not stored.

A stopped model test continues when the same command runs again.
