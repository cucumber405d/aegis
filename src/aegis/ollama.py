"""Minimal client for the Ollama management API (list, pull, measure)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import httpx

from .types import AegisError, Frozen

Progress = Callable[[str, int, int], None]  # status, completed bytes, total bytes


class Loaded(Frozen):
    size_gb: float
    vram_gb: float
    context: int | None = None


class Timing(Frozen):
    load_s: float
    prompt_tps: float
    gen_tps: float


class ChatAnswer(Frozen):
    text: str
    finish: str | None
    tokens: int  # reasoning included
    seconds: float


class ModelDetails(Frozen):
    digest: str  # changes with every new build under the same name
    thinks: bool


class OllamaClient:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http  # base_url is set by the caller

    async def installed(self) -> set[str]:
        return set(await self.sizes())

    async def sizes(self) -> dict[str, float]:
        """Installed models with their size in GB."""
        try:
            response = await self._http.get("/api/tags", timeout=5)
            response.raise_for_status()
            return {
                m["name"].removesuffix(":latest"): m.get("size", 0) / 1e9 for m in response.json()["models"]
            }
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise AegisError(
                f"Ollama does not answer at {self._http.base_url}.", "Start it with `ollama serve`."
            ) from exc

    async def loaded(self) -> dict[str, Loaded]:
        """Models in memory: where they are and which context window they really have."""
        try:
            response = await self._http.get("/api/ps", timeout=5)
            response.raise_for_status()
            return {
                m["name"].removesuffix(":latest"): Loaded(
                    size_gb=m.get("size", 0) / 1e9,
                    vram_gb=m.get("size_vram", 0) / 1e9,
                    context=m.get("context_length"),
                )
                for m in response.json()["models"]
            }
        except (httpx.HTTPError, ValueError, KeyError):
            return {}  # diagnostics only

    async def version(self) -> str | None:
        try:
            response = await self._http.get("/api/version", timeout=5)
            return response.raise_for_status().json()["version"]
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    async def generate(self, model: str, prompt: str, max_tokens: int) -> Timing:
        """Run a prompt for its timings; the text is dropped."""
        body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0},
        }
        try:
            response = await self._http.post("/api/generate", json=body, timeout=httpx.Timeout(10, read=600))
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AegisError(f"{model} did not answer: {type(exc).__name__}") from exc
        if response.status_code >= 400 or "error" in data:
            raise AegisError(f"{model} failed: {data.get('error', response.status_code)}")
        read = data.get("prompt_eval_count", 0) - data.get("prompt_eval_cached_count", 0)
        read_ns, gen_ns = data.get("prompt_eval_duration", 0), data.get("eval_duration", 0)
        if not (read > 0 and read_ns and data.get("eval_count") and gen_ns):
            raise AegisError(f"{model} returned no timings.")
        return Timing(
            load_s=data.get("load_duration", 0) / 1e9,
            prompt_tps=read / (read_ns / 1e9),
            gen_tps=data["eval_count"] / (gen_ns / 1e9),
        )

    async def details(self, model: str) -> ModelDetails:
        try:
            tags = await self._http.get("/api/tags", timeout=5)
            digests = {m["name"].removesuffix(":latest"): m["digest"] for m in tags.json()["models"]}
            show = await self._http.post("/api/show", json={"model": model}, timeout=30)
            capabilities = show.raise_for_status().json().get("capabilities", [])
            return ModelDetails(
                digest=digests[model.removesuffix(":latest")], thinks="thinking" in capabilities
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise AegisError(f"Cannot read the details of {model}.", "Check `ollama list`.") from exc

    async def chat(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float,
        thinking: bool | None,
        seed: int,
        max_tokens: int,
        history: Sequence[tuple[str, str]] = (),
    ) -> ChatAnswer:
        body = {
            "model": model,
            "messages": [{"role": role, "content": text} for role, text in (*history, ("user", prompt))],
            "stream": False,
            "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens},
        }
        if thinking is not None:
            body["think"] = thinking
        try:
            response = await self._http.post("/api/chat", json=body, timeout=httpx.Timeout(10, read=900))
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AegisError(f"{model} did not answer: {type(exc).__name__}") from exc
        if response.status_code >= 400 or "error" in data:
            raise AegisError(f"{model} failed: {data.get('error', response.status_code)}")
        return ChatAnswer(
            text=data.get("message", {}).get("content", ""),
            finish=data.get("done_reason"),
            tokens=data.get("eval_count", 0),
            # Loading is left out: it says nothing about the settings.
            seconds=(data.get("total_duration", 0) - data.get("load_duration", 0)) / 1e9,
        )

    async def unload(self, model: str) -> None:
        try:
            await self._http.post("/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
        except httpx.HTTPError:
            pass  # the measurement then starts warm, which its load time shows

    async def pull(self, model: str, on_progress: Progress) -> None:
        """Download a model. Ollama resumes a cancelled download on the next call."""
        timeout = httpx.Timeout(10, read=300)
        try:
            async with self._http.stream("POST", "/api/pull", json={"model": model}, timeout=timeout) as r:
                if r.status_code >= 400:
                    await r.aread()
                    raise AegisError(f"Pull of {model} failed: {r.text[:200]}", "Check the model name.")
                last = ""
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise AegisError(
                            f"Pull of {model} failed: {event['error']}", "Check name and network."
                        )
                    last = event.get("status", "")
                    on_progress(last, event.get("completed", 0), event.get("total", 0))
        except (httpx.HTTPError, ValueError) as exc:
            raise AegisError(f"Pull of {model} was interrupted: {exc}", "Run it again, it resumes.") from exc
        if last != "success":
            raise AegisError(f"Pull of {model} ended early.", "Run it again, it resumes.")
