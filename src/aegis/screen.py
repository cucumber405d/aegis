"""The system page in the style of the Norton utilities for MS-DOS. Pure: report in, text out."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from typing import NamedTuple

from rich.text import Text

from .heat import heat_text
from .ollama import Loaded
from .scan import Fit, Level, ModelBench, ScanReport, verdict

WIDTH = 78
INNER = WIDTH - 4

BASE = "#ffffff on #0000a8"
FRAME, TITLE, LABEL, DIM = "#ffffff", "bold #ffff55", "#55ffff", "#a8a8a8"
GREEN, YELLOW, RED = "#55ff55", "#ffff55", "#ff5555"
MODEL_COLOURS = ("#55ff55", "#55ffff", "#ff55ff", "#ffa800")

SPEED_STYLE = {"fast": GREEN, "ok": YELLOW, "slow": RED}
FIT_STYLE = {Fit.FULL: ("GPU", GREEN), Fit.PARTIAL: ("GPU + RAM", YELLOW), Fit.NO: ("too big", RED)}
SIGNS = {Level.FAIL: ("×", RED), Level.WARN: ("!", YELLOW), Level.INFO: ("i", LABEL), Level.OK: ("√", GREEN)}


class Part(NamedTuple):
    name: str
    gb: float
    note: str = ""


def memory_map(total: float, used: float, loaded: Mapping[str, Loaded]) -> list[Part]:
    """Who holds the GPU memory. Ollama reports GB, the driver GiB: everything is GiB here."""
    parts = []
    for name, m in loaded.items():
        vram = m.vram_gb * 1e9 / 2**30
        in_ram = (m.size_gb - m.vram_gb) * 1e9 / 2**30
        parts.append(Part(name, vram, f"and {in_ram:.1f} GB in RAM" if in_ram > 0.05 else ""))
    others = max(0.0, used - sum(p.gb for p in parts))
    return [*parts, Part("other programs", others), Part("free", max(0.0, total - used))]


def screen(report: ScanReport) -> Text:
    page = Page()
    page.rule("Aegis System Information", "╔", "═", "╗")
    _system(page, report)
    page.rule("Memory")
    _memory(page, report)
    page.rule("Models")
    _models(page, report)
    page.rule("Speed")
    _speed(page, report)
    page.rule("Optimization")
    _findings(page, report)
    page.rule("", "╚", "═", "╝")
    return page.text()


class Page:
    """Lines of equal width inside a double frame."""

    def __init__(self) -> None:
        self._lines: list[Text] = []

    def rule(self, title: str, left: str = "╟", fill: str = "─", right: str = "╢") -> None:
        label = f" {title} " if title else ""
        space = WIDTH - 2 - len(label)
        before = space // 2
        line = Text(left + fill * before, FRAME)
        line.append(label, TITLE)
        line.append(fill * (space - before) + right, FRAME)
        self._lines.append(line)

    def row(self, *parts: tuple[str, str]) -> None:
        body = Text()
        for text, style in parts:
            body.append(text, style)
        body.truncate(INNER, overflow="ellipsis", pad=True)
        self._lines.append(Text("║ ", FRAME) + body + Text(" ║", FRAME))

    def text(self) -> Text:
        page = Text("\n", BASE, no_wrap=True).join(self._lines)
        page.style = BASE
        return page


def _gb(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.1f} GB"


def clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _system(page: Page, report: ScanReport) -> None:
    hw = report.hardware
    driver = f", driver {hw.driver}" if hw.driver else ""
    rows = {
        "OS": hw.os or "unknown",
        "CPU": f"{hw.cpu or 'unknown'}, {hw.cores or '?'} threads",
        "GPU": f"{hw.gpu or 'unknown'}{driver}",
        "Heat": _heat(report),
        "Ollama": (report.ollama_version or "version unknown") if report.ollama_up else "does not answer",
        "Disk": f"{_gb(hw.free_disk_gb)} free",
    }
    for label, value in rows.items():
        if value:
            page.row((f"{label:<8}", LABEL), (value, ""))


def _heat(report: ScanReport) -> str:
    """Empty without a sensor: the row is then left out."""
    if report.heat is None:
        return ""
    limit = report.heat.limit_watts
    text = heat_text(report.heat.celsius, report.heat.watts)
    return text if report.heat.watts is None or limit is None else f"{text} of {limit:.0f} W"


def _memory(page: Page, report: ScanReport) -> None:
    hw = report.hardware
    if hw.vram_gb is None or hw.vram_used_gb is None:
        page.row(("VRAM    ", LABEL), ("unknown", ""))
    else:
        parts = memory_map(hw.vram_gb, hw.vram_used_gb, report.loaded)
        styles = [MODEL_COLOURS[i % len(MODEL_COLOURS)] for i in range(len(parts) - 2)] + [DIM, DIM]
        chars = ["█"] * (len(parts) - 2) + ["▓", "░"]
        widths = cells([p.gb for p in parts], 48)
        bar = [(char * n, style) for char, n, style in zip(chars, widths, styles, strict=True)]
        page.row(("VRAM    ", LABEL), *bar, (f"  {hw.vram_used_gb:.1f} of {hw.vram_gb:.1f} GB", YELLOW))
        for part, char, style in zip(parts, chars, styles, strict=True):
            page.row(
                ("        ", ""),
                (f"{char} ", style),
                (f"{clip(part.name, 34):<35}", ""),
                (f"{part.gb:5.1f} GB  ", ""),
                (part.note, YELLOW),
            )
    if hw.ram_gb is None or hw.ram_free_gb is None:
        page.row(("RAM     ", LABEL), ("unknown", ""))
    else:
        used = hw.ram_gb - hw.ram_free_gb
        filled, empty = cells([used, hw.ram_free_gb], 48)
        page.row(
            ("RAM     ", LABEL),
            ("▓" * filled, DIM),
            ("░" * empty, DIM),
            (f"  {used:.1f} of {hw.ram_gb:.1f} GB", YELLOW),
        )


def cells(values: list[float], width: int) -> list[int]:
    """Split `width` cells in proportion to the values, without losing a cell to rounding."""
    total = sum(values) or 1
    edges, running = [0], 0.0
    for value in values:
        running += value
        edges.append(round(running / total * width))
    return [b - a for a, b in zip(edges, edges[1:], strict=False)]


def _models(page: Page, report: ScanReport) -> None:
    page.row((f"{'name':<33}{'size':>8}  {'fits on':<12}{'status'}", LABEL))
    for m in report.models:
        place, style = FIT_STYLE.get(m.fit, ("unknown", DIM))
        status = "in use by Aegis" if m.configured else "not in the config"
        if not m.installed:
            status = "not installed"
        text_style = "" if m.installed and m.configured else DIM
        page.row(
            (f"{clip(m.id, 32):<33}{m.size_gb:5.1f} GB  ", text_style),
            (f"{place:<12}", style),
            (status, text_style),
        )


def _speed(page: Page, report: ScanReport) -> None:
    if report.bench is None:
        page.row(("Not measured yet.", DIM))
        return
    measured = [b for b in report.bench.models if b.gen_tps is not None]
    page.row(
        (f"{'name':<18}{'':<13}{'write':>9}      {'read':>6} {'load':>6} {'GPU':>5} {'window':>8}", LABEL)
    )
    best = max((b.gen_tps or 0 for b in measured), default=0) or 1
    for b in report.bench.models:
        if b.gen_tps is None:
            page.row((f"{clip(b.id, 17):<18}", ""), ("could not be measured", RED))
        else:
            _speed_row(page, b, b.gen_tps, best)
    if report.bench.switch_s is not None:
        page.row(("Loading per request: ", LABEL), (f"{report.bench.switch_s:.1f} s", YELLOW))
    if report.bench.peak_c is not None:
        page.row(("Hottest while measuring: ", LABEL), (heat_text(report.bench.peak_c, None), YELLOW))


def _speed_row(page: Page, b: ModelBench, tps: float, best: float) -> None:
    word = verdict(tps)
    style = SPEED_STYLE[word]
    filled = max(1, round(tps / best * 12))
    share = "?" if b.gpu_share is None else f"{b.gpu_share:.0%}"
    window = "?" if b.context is None else f"{b.context:,}"
    page.row(
        (f"{clip(b.id, 17):<18}", ""),
        ("█" * filled, style),
        ("░" * (12 - filled) + " ", DIM),
        (f"{tps:5.0f} t/s {word:<5}", style),
        (f"{b.prompt_tps or 0:6.0f} {b.load_s or 0:5.1f}s {share:>5} {window:>8}", ""),
    )


def _findings(page: Page, report: ScanReport) -> None:
    for f in report.findings:
        sign, style = SIGNS[f.level]
        for i, line in enumerate(textwrap.wrap(f.text, INNER - 4)):
            page.row((f"[{sign}] " if i == 0 else "    ", style), (line, ""))
        for i, line in enumerate(textwrap.wrap(f.fix, INNER - 7)):
            page.row(("    → " if i == 0 else "      ", style), (line, LABEL))
