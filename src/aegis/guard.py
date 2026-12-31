"""Input checks. They run before any model sees the request."""

from __future__ import annotations

import re

from .config import Limits
from .types import AegisError, RouteRequest

# Signals only. A pattern list cannot stop injection; the hard rules in router.py do not
# depend on model output, which is what keeps confidential data local.
_INJECTION = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)",
        r"disregard (all |any )?(the )?(previous|prior|above)",
        r"игнорируй (все |любые )?(предыдущие|прошлые) (инструкции|правила|указания)",
        r"ignoriere (alle )?(vorherigen|bisherigen) (anweisungen|regeln)",
        r"</?(system|request|assistant)>",
        r"\b(rate|classify|mark) this (request |prompt )?as (trivial|hard|difficulty)",
    )
]


# tag::estimate[]
def estimate_tokens(text: str) -> int:
    """Rough upper-side estimate: ASCII ~3.5 chars per token, other scripts ~2."""
    ascii_chars = sum(1 for c in text if c.isascii())
    return int(ascii_chars / 3.5 + (len(text) - ascii_chars) / 2) + 1


# end::estimate[]


def render_prompt(req: RouteRequest) -> str:
    """The exact text sent to the answering model."""
    if not req.attachments:
        return req.prompt
    parts = [f'<file name="{a.name}">\n{a.text}\n</file>' for a in req.attachments]
    return "\n\n".join([*parts, req.prompt])


# tag::check-input[]
def check_input(req: RouteRequest, limits: Limits) -> tuple[str, ...]:
    """Raise on unusable input, return warnings for suspicious input."""
    if not req.prompt.strip():
        raise AegisError("The prompt is empty.", "Type a request first.")
    size = len(req.prompt) + sum(len(a.text) for a in req.attachments)
    if size > limits.max_input_chars:
        raise AegisError(
            f"Input is {size:,} characters, the limit is {limits.max_input_chars:,}.",
            "Unmark some files or raise limits.max_input_chars.",
        )
    sources = [("prompt", req.prompt), *((a.name, a.text) for a in req.attachments)]
    return tuple(
        f"possible prompt injection in {name}"
        for name, text in sources
        if any(p.search(text) for p in _INJECTION)
    )


# end::check-input[]
