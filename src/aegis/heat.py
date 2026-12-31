"""Temperature and power of the graphics card, once or watched during a long run."""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Callable
from types import TracebackType

from .types import Frozen

EVERY = 5.0  # seconds between two readings
HOT = 2  # readings in a row, so that one odd value stops nothing


class Heat(Frozen):
    celsius: float
    watts: float | None = None
    limit_watts: float | None = None


ReadHeat = Callable[[], Heat | None]


def read_heat() -> Heat | None:
    """Blocking: call through asyncio.to_thread. None without an NVIDIA card or its driver."""
    fields = "--query-gpu=temperature.gpu,power.draw,power.limit"
    query = ["nvidia-smi", fields, "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return parse_heat(out)


def parse_heat(text: str) -> Heat | None:
    """The hottest card. Laptops often do not tell their power."""
    found = []
    for line in text.splitlines():
        values = [_number(part) for part in line.split(",")]
        if len(values) == 3 and values[0] is not None:
            found.append(Heat(celsius=values[0], watts=values[1], limit_watts=values[2]))
    return max(found, key=lambda h: h.celsius) if found else None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def heat_text(celsius: float | None, watts: float | None) -> str:
    if celsius is None:
        return ""
    return f"{celsius:.0f} °C" + ("" if watts is None else f", {watts:.0f} W")


class HeatWatch:
    """Reads the card in the background while the block runs."""

    def __init__(self, read: ReadHeat, limit: float) -> None:
        self._read, self._limit = read, limit
        self._task: asyncio.Task[None] | None = None
        self._in_a_row = 0
        self._recent: Heat | None = None  # the hottest since the last take()
        self.now: Heat | None = None
        self.peak: Heat | None = None
        self.too_hot = False

    async def __aenter__(self) -> HeatWatch:
        await self._look()
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def take(self) -> Heat | None:
        """The hottest reading since the last call."""
        hottest, self._recent = self._recent, self.now
        return hottest

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(EVERY)
            await self._look()

    async def _look(self) -> None:
        self.now = await asyncio.to_thread(self._read)
        if self.now is None:
            return
        self._recent = _hotter(self._recent, self.now)
        self.peak = _hotter(self.peak, self.now)
        self._in_a_row = self._in_a_row + 1 if self.now.celsius >= self._limit else 0
        self.too_hot = self.too_hot or self._in_a_row >= HOT


def _hotter(a: Heat | None, b: Heat) -> Heat:
    return b if a is None or b.celsius >= a.celsius else a
