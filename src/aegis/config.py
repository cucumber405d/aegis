"""Configuration, validated so that a bad file cannot weaken the privacy rule."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import Field, ValidationError, model_validator

from .types import AegisError, Frozen, ModelSpec

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class OllamaConfig(Frozen):
    base_url: str = "http://localhost:11434"
    trusted_hosts: tuple[str, ...] = ()

    # tag::local-host[]
    @model_validator(mode="after")
    def _must_be_local(self) -> OllamaConfig:
        host = urlparse(self.base_url).hostname or ""
        if host not in LOCAL_HOSTS | set(self.trusted_hosts):
            raise ValueError(f"Ollama host {host!r} is not local; add it to trusted_hosts if you control it")
        return self

    # end::local-host[]


class Limits(Frozen):
    max_input_chars: int = Field(default=400_000, gt=0)
    reserve_output_tokens: int = Field(default=8192, gt=0)
    call_timeout_s: float = Field(default=300, gt=0)
    max_gpu_temp_c: float = Field(default=85, gt=0, le=95)  # `aegis test` stops there


class Config(Frozen):
    ollama: OllamaConfig = OllamaConfig()
    assessor: str
    limits: Limits = Limits()
    models: tuple[ModelSpec, ...] = Field(min_length=1)

    # tag::consistent[]
    @model_validator(mode="after")
    def _consistent(self) -> Config:
        ids = [m.id for m in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate model ids")
        for m in self.models:
            # Ollama forwards "-cloud" models to ollama.com although the server itself is local.
            if m.is_local and m.id.endswith("-cloud"):
                raise ValueError(f"{m.id} runs in Ollama Cloud and cannot be listed as a local model")
            if not m.is_local and m.thinking is not None:
                raise ValueError(f"{m.id}: thinking can only be set for local models")
        assessor = next((m for m in self.models if m.id == self.assessor), None)
        if assessor is None:
            raise ValueError(f"assessor {self.assessor!r} is not in models")
        if not assessor.is_local:
            raise ValueError("the assessor sees every request, so it must be a local model")
        return self

    # end::consistent[]

    def spec(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise AegisError(f"Model {model_id} is not in the allowlist.", "Add it to models in config.yaml.")


def aegis_home(env: Mapping[str, str]) -> Path:
    return Path(env["AEGIS_HOME"]) if env.get("AEGIS_HOME") else Path.home() / ".aegis"


def default_config_text() -> str:
    return files("aegis").joinpath("default_config.yaml").read_text(encoding="utf-8")


def load_config(path: Path | None = None) -> Config:
    """Load `path` if it exists, the packaged defaults otherwise."""
    custom = path is not None and path.exists()
    try:
        text = path.read_text(encoding="utf-8") if custom else default_config_text()
        return Config.model_validate(yaml.safe_load(text))
    except (yaml.YAMLError, ValidationError, UnicodeDecodeError) as exc:
        raise AegisError(
            f"Invalid configuration {path}: {exc}", "Fix the file or delete it to use defaults."
        ) from exc
