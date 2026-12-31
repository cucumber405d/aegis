"""Command line. Without a subcommand it opens the TUI."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from rich.console import Console

from . import __version__
from .config import aegis_home
from .evals import eval_fixed, eval_router, eval_routing, load_cases
from .heat import heat_text
from .screen import WIDTH, screen
from .service import Service, build_service
from .trust.compare import hard_report
from .trust.ladder import logic_report
from .trust.report import report
from .trust.run import Progress
from .types import AegisError, Attachment, DataClass, ModelStatus, RouteRequest


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aegis", description="LLM routing agent")
    p.add_argument("--version", action="version", version=f"aegis {__version__}")
    p.add_argument("--config", type=Path, help="config file (default: ~/.aegis/config.yaml)")
    sub = p.add_subparsers(dest="command")
    for name, text in (("run", "route and answer"), ("route", "show the decision only")):
        c = sub.add_parser(name, help=text)
        c.add_argument("prompt", help="the request, or - to read stdin")
        c.add_argument("-f", "--file", type=Path, action="append", default=[], help="attach a text file")
        c.add_argument("--public", action="store_true", help="allow cloud models (default: confidential)")
        c.add_argument("--max-cost", type=float, help="USD limit for one call")
        c.add_argument("--json", action="store_true", help="the answer must be valid JSON")
        if name == "run":
            c.add_argument("--no-escalate", action="store_true")
    sub.add_parser("models", help="list models and their status")
    for name, text in (
        ("pull", "download an allowlisted model and qualify it"),
        ("qualify", "test one model"),
    ):
        sub.add_parser(name, help=text).add_argument("model")
    s = sub.add_parser("scan", help="what this machine can run, and how fast")
    s.add_argument("--bench", action="store_true", help="measure the installed models (minutes)")
    t = sub.add_parser("test", help="how far a model can be trusted, and with which settings")
    t.add_argument("model")
    t.add_argument(
        "--suite", choices=("trust", "logic"), default="trust",
        help="trust: does it keep to a document; logic: at which provocation does it break",
    )  # fmt: skip
    t.add_argument("--full", action="store_true", help="many more questions (hours)")
    t.add_argument("--seed", type=int, default=1, help="another number asks other questions")
    t.add_argument("--temp", type=_temperatures, default=(0.0, 0.7), help="temperatures, e.g. 0,0.4,1")
    t.add_argument("--think", choices=("on", "off", "both"), default="both")
    e = sub.add_parser("eval", help="measure routing quality")
    e.add_argument("--answers", action="store_true", help="also compare answers with baselines (costs money)")
    e.add_argument(
        "--hard", action="store_true", help="where does the small local model fail, and is it noticed?"
    )
    e.add_argument("--cases", type=Path, help="own case file")
    return p


def _temperatures(text: str) -> tuple[float, ...]:
    values = tuple(dict.fromkeys(float(part) for part in text.split(",")))
    if not all(0 <= v <= 2 for v in values):
        raise argparse.ArgumentTypeError("temperatures go from 0 to 2")
    return values


def _request(args: argparse.Namespace) -> RouteRequest:
    try:
        files = tuple(Attachment(name=f.name, text=f.read_text(encoding="utf-8")) for f in args.file)
    except (OSError, UnicodeDecodeError) as exc:
        raise AegisError(f"Cannot read attachment: {exc}", "Attach UTF-8 text files.") from exc
    return RouteRequest(
        prompt=sys.stdin.read() if args.prompt == "-" else args.prompt,
        attachments=files,
        data_class=DataClass.PUBLIC if args.public else DataClass.CONFIDENTIAL,
        max_cost_usd=args.max_cost,
        expect_json=args.json,
    )


def _note(text: str) -> None:
    print(text, file=sys.stderr)


async def _run(service: Service, args: argparse.Namespace) -> int:
    result = await service.pipeline.run(_request(args), escalate=not args.no_escalate)
    for w in (*result.warnings, *await service.context_warnings()):
        _note(f"warning: {w}")
    for a in result.attempts:
        failed = [f"{c.name} ({c.detail})" for c in a.checks if not c.passed]
        state = a.error or ("ok" if not failed else "failed: " + ", ".join(failed))
        _note(f"[{a.decision.model}] {a.decision.reason} | {state} | {a.latency_s:.1f}s ${a.cost_usd:.4f}")
    if result.final.decision.pull_suggestion:
        _note(f"hint: aegis pull {result.final.decision.pull_suggestion}")
    print(result.final.call.text if result.final.call else "")
    return 0 if result.final.ok else 2


async def _route(service: Service, args: argparse.Namespace) -> int:
    assessment, _, warnings, decision = await service.pipeline.route(_request(args))
    for w in warnings:
        _note(f"warning: {w}")
    print(f"model:    {decision.model} ({decision.rule})")
    print(f"reason:   {decision.reason}")
    print(f"assessor: {assessment.reason}")
    for r in decision.rejected:
        print(f"  - {r.model}: {r.reason}")
    return 0


async def _models(service: Service, _: argparse.Namespace) -> int:
    status = await service.statuses()
    for m in service.config.models:
        state = "no API key" if not m.is_local and not service.cloud_ready else status[m.id]
        print(f"{m.id:<22} {'local' if m.is_local else 'cloud':<6} tier {m.tier}  {state}")
    try:
        await service.check_ollama()
    except AegisError as exc:
        _note(f"{exc} {exc.hint}")
    return 0


async def _pull(service: Service, args: argparse.Namespace) -> int:
    last = -1

    def progress(status: str, done: int, total: int) -> None:
        nonlocal last
        percent = done * 100 // total if total else -1
        if total and percent != last:
            last = percent
            print(f"\r{status[:40]:<40} {percent:3d}%", end="", file=sys.stderr, flush=True)

    warning = await service.pull(args.model, progress)
    _note("")
    if warning:
        _note(f"warning: {warning}")
    return await _qualify(service, args)


async def _qualify(service: Service, args: argparse.Namespace) -> int:
    passed, report = await service.qualify(args.model)
    print(f"{args.model}: {report.passed}/{report.cases} cases, {'active' if passed else 'stays candidate'}")
    return 0 if passed else 2


async def _scan(service: Service, args: argparse.Namespace) -> int:
    result = await (service.bench(_note) if args.bench else service.scan())
    _console().print(screen(result))
    return 0


def _progress(step: Progress) -> None:
    line = f"{step.done}/{step.total}  {step.settings.name:<24} {step.label:<8} "
    line += f"{heat_text(step.gpu_c, step.gpu_w):<13} {step.left}"
    print(f"\r{line:<78}", end="", file=sys.stderr, flush=True)


async def _test(service: Service, args: argparse.Namespace) -> int:
    modes = {"on": (True,), "off": (False,), "both": (False, True)}[args.think]
    try:
        run = await service.test(
            args.model,
            _progress,
            full=args.full,
            seed=args.seed,
            temperatures=args.temp,
            thinking=modes,
            suite=args.suite,
        )
    except (asyncio.CancelledError, KeyboardInterrupt):
        _note("\nStopped. The same command continues where it ended.")
        raise
    _note("")
    _console().print((logic_report if args.suite == "logic" else report)(run))
    _note(f"Every answer: {run.path}")
    return 0


def _console() -> Console:
    # Colours only on a terminal; a file gets the same page as plain text.
    return Console(width=max(WIDTH, 80), legacy_windows=False)


async def _hard(service: Service) -> int:
    try:
        comparison = await service.compare(_progress, lambda text: _note(f"\n{text}"))
    except (asyncio.CancelledError, KeyboardInterrupt):
        _note("\nStopped. The same command continues where it ended.")
        raise
    _note("")
    _console().print(hard_report(comparison))
    for run in comparison.runs:
        _note(f"Every answer: {run.path}")
    path = comparison.runs[0].path.with_name("hard-routes.jsonl")  # computed anew by every run
    path.write_text("".join(r.model_dump_json() + "\n" for r in comparison.routes), encoding="utf-8")
    _note(f"Every route:  {path}")
    return 0


async def _eval(service: Service, args: argparse.Namespace) -> int:
    if args.hard:
        return await _hard(service)
    cases = load_cases(args.cases)
    r = await eval_routing(service.assessor, cases)
    print(f"routing on {r.cases} cases ({r.failed} assessor failures)")
    rows = {
        "task correct": r.task_accuracy,
        "difficulty exact": r.exact,
        "within one level": r.within_one,
        "under-routed": r.under_routed,
        "over-routed": r.over_routed,
    }
    for label, value in rows.items():
        print(f"  {label:<18}{value:6.0%}")
    if r.misses:
        print("  misses: " + ", ".join(r.misses))
    if not args.answers:
        return 0
    status = await service.statuses()
    local = [m for m in service.config.models if m.is_local and status[m.id] is ModelStatus.ACTIVE]
    cloud = [m for m in service.config.models if not m.is_local and service.cloud_ready]
    reports = [await eval_router(service.pipeline, cases)]
    for name, group in (("always-local", local), ("always-frontier", cloud)):
        if group:
            best = max(group, key=lambda m: m.tier)
            reports.append(await eval_fixed(service.pipeline, f"{name} ({best.id})", best, cases))
        else:
            print(f"{name}: skipped, no such model is available")
    for s in reports:
        print(f"{s.strategy:<38} {s.passed}/{s.cases} passed  ${s.cost_usd:.4f}  {s.latency_s:.0f}s")
    return 0


COMMANDS = {
    "run": _run,
    "route": _route,
    "models": _models,
    "pull": _pull,
    "qualify": _qualify,
    "scan": _scan,
    "test": _test,
    "eval": _eval,
}


async def _main(args: argparse.Namespace) -> int:
    service, http = build_service(os.environ, args.config)
    async with http:
        if args.command:
            return await COMMANDS[args.command](service, args)
        from .tui.app import AegisApp

        await AegisApp(service, start_dir=Path.cwd()).run_async()
        return 0


def main() -> None:
    args = parser().parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a legacy code page
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        home = aegis_home(os.environ)
        home.mkdir(parents=True, exist_ok=True)
        # File only: anything on stdout or stderr would corrupt the TUI. Prompts are never logged.
        logging.basicConfig(
            filename=home / "aegis.log",
            encoding="utf-8",
            level=logging.WARNING,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
        logging.getLogger("aegis").setLevel(logging.INFO)
        sys.exit(asyncio.run(_main(args)))
    except AegisError as exc:
        _note(f"error: {exc}" + (f"\nhint:  {exc.hint}" if exc.hint else ""))
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
