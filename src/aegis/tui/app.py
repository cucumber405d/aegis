"""The application: wires panels, F-keys and workers to the service."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from pathlib import Path

import pyperclip
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import ActiveBinding, Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import DirectoryTree, Footer, RichLog, Static, TextArea

from .. import __version__
from ..config import default_config_text
from ..heat import heat_text
from ..pipeline import Stage
from ..progress import ProgressModel
from ..screen import screen
from ..service import Service
from ..trust.report import report
from ..trust.run import Progress, TestRun
from ..types import AegisError, Attachment, DataClass, ModelStatus, RouteRequest, RunResult
from .dialogs import (
    Confirm,
    ErrorBox,
    FarDialog,
    ReportDialog,
    SaveDialog,
    ScanDialog,
    SettingsDialog,
    SetupDialog,
    Viewer,
)
from .widgets import FarTree, ProgressPanel

log = logging.getLogger("aegis.tui")

LINK = "https://github.com/cucumber405d/aegis"
PREVIEW_BYTES = 200_000

HELP = f"""\
F1  Help              F6  Save the answer
F2  Run (Ctrl+Enter)  F7  Scan: what this machine can run
F3  View last answer  F8  Models: pull, qualify, test
F4  Show config       F9  Settings
F5  Copy the answer   F10 Quit
Esc Cancel or close

File tree
  Space, Ins, click on [ ]    attach the file to the request
  Enter                       preview a file, open a folder
  .., Backspace, Ctrl+PgUp    parent folder
  Ctrl+R                      re-read

How a request is routed
  1. Rules decide which models are allowed. Confidential data
     (the default, see F9) goes to local models only.
  2. A small local model rates task and difficulty.
  3. The cheapest allowed model that is strong enough answers.
  4. The answer is checked. If a check fails, a stronger allowed
     model gets one more try.

About
  Aegis {__version__}, LLM routing agent of the Appa platform
  {LINK}
"""


class MainScreen(Screen):
    """Default screen with the footer in F-key order, whatever has the focus."""

    @property
    def active_bindings(self) -> dict[str, ActiveBinding]:
        def order(item: tuple[str, ActiveBinding]) -> int:
            key = item[0]
            return int(key[1:]) if key[0] == "f" and key[1:].isdigit() else 99

        return dict(sorted(super().active_bindings.items(), key=order))


def system_clipboard(text: str) -> None:
    pyperclip.copy(text)


class AegisApp(App[None]):
    CSS_PATH = "aegis.tcss"
    TITLE = "Aegis"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("f1", "help", "Help", key_display="F1", priority=True),
        Binding("f2", "run", "Run", key_display="F2", priority=True),
        Binding("f3", "view", "View", key_display="F3", priority=True),
        Binding("f4", "config", "Config", key_display="F4", priority=True),
        Binding("f5", "copy", "Copy", key_display="F5", priority=True),
        Binding("f6", "save", "Save", key_display="F6", priority=True),
        Binding("f7", "scan", "Scan", key_display="F7", priority=True),
        Binding("f8", "setup", "Setup", key_display="F8", priority=True),
        Binding("f9", "settings", "Settings", key_display="F9", priority=True),
        Binding("f10", "quit", "Quit", key_display="F10", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True, show=False),
        # Several terminals send Ctrl+J for Ctrl+Enter.
        Binding("ctrl+enter,ctrl+j", "run", "Run", priority=True, show=False),
    ]
    MAIN_ONLY = {"help", "run", "view", "config", "save", "scan", "setup", "settings"}

    def __init__(
        self,
        service: Service,
        start_dir: Path,
        clock: Callable[[], float] = time.monotonic,
        clipboard: Callable[[str], None] = system_clipboard,
    ) -> None:
        super().__init__()
        self.service = service
        self.start_dir = start_dir.resolve()
        self.data_class = DataClass.CONFIDENTIAL
        self.expect_json = False
        self.last: RunResult | None = None
        self.model_job = ""  # text of a running pull, qualification or measurement
        self.measuring = False
        self.testing = False
        self.progress_model = ProgressModel(clock)
        self._copy_text = clipboard  # App already has a _clipboard
        self._runs = 0

    # --- layout ---

    def get_default_screen(self) -> Screen:
        return MainScreen(id="_default")

    def compose(self) -> ComposeResult:
        with Horizontal(id="columns"):
            with Vertical(id="left"):
                yield FarTree(self.start_dir, id="tree")
                yield ProgressPanel(self.progress_model, id="progress")
            with Vertical(id="right"):
                yield TextArea(id="prompt", soft_wrap=True)
                yield VerticalScroll(id="feed")
                yield RichLog(id="log", markup=False, highlight=False, wrap=True, max_lines=1000)
        yield Static(id="status")
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        for selector, title in {
            "#tree": "Files", "#progress": "Progress", "#prompt": "Request", "#feed": "Answers", "#log": "Log",
        }.items():  # fmt: skip
            self.query_one(selector).border_title = title
        self.query_one("#prompt").focus()
        self._show_context()
        self._redraw_progress()
        self.set_interval(0.5, self._tick)
        self.refresh_status()

    def _tick(self) -> None:
        if self.progress_model.active:
            self._redraw_progress()

    def _redraw_progress(self) -> None:
        # Workers may report once more while the app shuts down.
        for panel in self.screen_stack[0].query(ProgressPanel) if self.screen_stack else ():
            panel.redraw()

    def main(self, selector: str, kind):
        """Query the main screen even while a dialog is open."""
        return self.screen_stack[0].query_one(selector, kind)

    def write_log(self, text: str, style: str = "") -> None:
        self.main("#log", RichLog).write(Text(text, style=style))

    @work(exclusive=True, group="status")
    async def refresh_status(self) -> None:
        status = await self.service.statuses()
        try:
            await self.service.check_ollama()
            ollama = ""
        except AegisError as exc:
            ollama = " (Ollama is down)"
            self.write_log(f"{exc} {exc.hint}", "#ffff00")
        local = [m for m in self.service.config.models if m.is_local]
        ready = sum(status[m.id] is ModelStatus.ACTIVE for m in local)
        public = self.data_class is DataClass.PUBLIC
        cloud = "key set" if self.service.cloud_ready else "no key"
        bar = Text(no_wrap=True, overflow="ellipsis")
        bar.append(" PUBLIC: cloud allowed " if public else " CONFIDENTIAL: local only ", "bold #ffff00")
        bar.append(
            f"│ assessor {self.service.config.assessor} │ local {ready}/{len(local)}{ollama} │ cloud {cloud} "
        )
        bar.append(f"│ escalate {'on' if self.service.state.settings.escalate else 'off'}")
        bar.append(" │ JSON" if self.expect_json else "")
        self.main("#status", Static).update(bar)
        if isinstance(self.screen, SetupDialog):
            await self.screen.refresh_status()

    # --- keys ---

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in self.MAIN_ONLY and isinstance(self.screen, FarDialog):
            return False
        return True

    def action_help(self) -> None:
        self.push_screen(Viewer("Help", HELP))

    def action_cancel(self) -> None:
        if isinstance(self.screen, FarDialog):
            self.screen.cancel()
        elif self.progress_model.active:
            self.workers.cancel_group(self, "run")

    def action_run(self) -> None:
        if self.progress_model.active:
            self.write_log("A request is already running, Esc cancels it.", "#ffff00")
            return
        if self.measuring or self.testing:
            self.write_log("A measurement is running, a request now would distort it.", "#ffff00")
            return
        prompt = self.main("#prompt", TextArea).text
        self.progress_model.start()
        self.progress_model.advance(Stage.INPUT)
        self.run_request(prompt, sorted(self.main("#tree", FarTree).marked))

    def action_view(self) -> None:
        if self.last is None:
            self.write_log("Nothing to view yet, run a request first.", "#ffff00")
        else:
            self.push_screen(Viewer("Answer", describe(self.last)))

    def action_config(self) -> None:
        path = self.service.config_path
        try:
            text = path.read_text(encoding="utf-8") if path else default_config_text()
        except OSError as exc:
            self.push_screen(ErrorBox(f"Cannot read {path}: {exc}", "Check the file permissions."))
            return
        self.push_screen(Viewer(f"Config: {path or 'built-in defaults'}", text))

    @work(exclusive=True, group="copy")
    async def action_copy(self) -> None:
        if isinstance(self.screen, Viewer):
            text = self.screen.content.plain
        elif self.last and self.last.final.call:
            text = self.last.final.call.text
        else:
            self.write_log("Nothing to copy yet.", "#ffff00")
            return
        self.copy_to_clipboard(text)  # OSC 52, ignored by some terminals
        try:
            await asyncio.to_thread(self._copy_text, text)
        except pyperclip.PyperclipException:
            log.info("no system clipboard, OSC 52 only")
        self.write_log(f"Copied {len(text):,} characters.")

    @work(exclusive=True, group="save")
    async def action_save(self) -> None:
        if self.last is None or self.last.final.call is None:
            self.write_log("Nothing to save yet.", "#ffff00")
            return
        name = await self.push_screen_wait(SaveDialog("answer.md"))
        if name:
            path = self.start_dir / name
            try:
                await asyncio.to_thread(write_new, path, self.last.final.call.text)
            except FileExistsError:
                self.push_screen(ErrorBox(f"{path.name} already exists.", "Choose another name."))
            except OSError as exc:
                self.push_screen(ErrorBox(f"Cannot write {path}: {exc}", "Choose another folder."))
            else:
                self.write_log(f"Saved {path}")

    @work(exclusive=True, group="settings")
    async def action_settings(self) -> None:
        dialog = SettingsDialog(self.data_class, self.expect_json, self.service.state.settings)
        if result := await self.push_screen_wait(dialog):
            self.data_class, self.expect_json, self.service.state.settings = result
            self.service.save_state()
            self.refresh_status()

    def action_setup(self) -> None:
        self.push_screen(SetupDialog())

    @work(exclusive=True, group="scan")
    async def action_scan(self) -> None:
        self.write_log("Scanning the system.", "#00ffff")
        self.push_screen(ScanDialog(screen(await self.service.scan())))

    # --- file tree ---

    def on_far_tree_marks_changed(self) -> None:
        self._show_context()

    def _show_context(self) -> None:
        tree = self.main("#tree", FarTree)
        size = sum(p.stat().st_size for p in tree.marked if p.exists())
        count = len(tree.marked)
        files = "1 file" if count == 1 else f"{count} files"
        tree.border_subtitle = f"Context: {files}, {size / 1000:.1f}k"

    @work(exclusive=True, group="preview")
    async def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        def read() -> str:
            with event.path.open("rb") as f:
                return f.read(PREVIEW_BYTES).decode("utf-8", errors="replace")

        try:
            text = await asyncio.to_thread(read)
        except OSError as exc:
            self.push_screen(ErrorBox(f"Cannot read {event.path.name}: {exc}", "Check the file."))
        else:
            self.push_screen(Viewer(event.path.name, text))

    # --- requests ---

    # tag::run-request[]
    @work(exclusive=True, group="run")
    async def run_request(self, prompt: str, paths: list[Path]) -> None:
        ok = False
        try:
            files = await asyncio.to_thread(read_attachments, paths)
            req = RouteRequest(
                prompt=prompt, attachments=files, data_class=self.data_class, expect_json=self.expect_json
            )
            result = await self.service.pipeline.run(
                req, escalate=self.service.state.settings.escalate, on_stage=self._on_stage
            )
            ok = result.final.ok
        except asyncio.CancelledError:
            self.write_log("Cancelled.", "#ffff00")
            raise
        except AegisError as exc:
            self.write_log(str(exc), "#ff5555")
            self.push_screen(ErrorBox(str(exc), exc.hint))
        else:
            self.last = result
            await self._show_result(prompt, result)
        finally:
            self.progress_model.finish(ok)
            self._redraw_progress()

    # end::run-request[]

    def _on_stage(self, stage: Stage, detail: str) -> None:
        self.progress_model.advance(stage, detail)
        self._redraw_progress()
        self.write_log(f"{stage}: {detail}" if detail else str(stage), "#00ffff")

    async def _show_result(self, prompt: str, result: RunResult) -> None:
        for warning in (*result.warnings, *await self.service.context_warnings()):
            self.write_log(f"Warning: {warning}", "#ffff00")
        for attempt in result.attempts:
            if attempt.error:
                self.write_log(f"{attempt.decision.model}: {attempt.error}", "#ff5555")
            for check in attempt.checks:
                if not check.passed:
                    self.write_log(
                        f"{attempt.decision.model}: {check.name} failed. {check.detail}", "#ffff00"
                    )
        final = result.final
        self._runs += 1
        text = Text()
        text.append(f"> {prompt.strip()}\n", "#00ffff")
        text.append((final.call.text.strip() if final.call else "") + "\n", "#ffffff")
        verdict = "checks passed" if final.ok else "CHECKS FAILED"
        text.append(
            f"{final.decision.model} │ {verdict} │ {result.latency_s:.1f}s │ ${result.cost_usd:.4f}\n"
            f"{final.decision.reason}\n",
            "#ffff00" if final.ok else "#ff5555",
        )
        feed = self.main("#feed", VerticalScroll)
        await feed.mount(Static(text))
        feed.border_subtitle = f"{self._runs} answered"
        feed.scroll_end(animate=False)
        suggestion = final.decision.pull_suggestion
        if suggestion and self.service.state.settings.offer_pull and not self.model_job:
            self.offer_pull(suggestion)

    # --- models ---

    @work(exclusive=True, group="offer")
    async def offer_pull(self, model_id: str) -> None:
        size = self.service.config.spec(model_id).size_gb
        message = (
            f"No installed model is strong enough for this request.\n"
            f"Pull {model_id} ({size:g} GB) in the background?\n"
            f"It gets traffic after it passes the test cases."
        )
        if await self.push_screen_wait(Confirm("Better model", message)):
            self.start_pull(model_id)

    def start_pull(self, model_id: str) -> None:
        self._start_job(model_id, pull=True)

    def start_qualify(self, model_id: str) -> None:
        self._start_job(model_id, pull=False)

    def start_bench(self) -> None:
        if self.model_job:
            self.push_screen(ErrorBox(f"Busy: {self.model_job}", "Wait for it, or stop it with Esc in F8."))
        elif self.progress_model.active:
            self.push_screen(ErrorBox("A request is running.", "Measure when it is done."))
        else:
            self.model_job, self.measuring = "Measuring", True
            self._bench_worker()

    def start_test(self, model_id: str) -> None:
        """The quick test. Longer ones run from the command line."""
        if self.model_job:
            self.push_screen(ErrorBox(f"Busy: {self.model_job}", "Wait for it, or stop it with Esc in F8."))
        elif self.progress_model.active:
            self.push_screen(ErrorBox("A request is running.", "Test when it is done."))
        else:
            self.model_job, self.testing = f"Testing {model_id}", True
            self._test_worker(model_id)

    @work(exclusive=True, group="models")
    async def _test_worker(self, model_id: str) -> None:
        def on_answer(step: Progress) -> None:
            gpu = heat_text(step.gpu_c, step.gpu_w)
            status = ", ".join(
                filter(None, (f"{step.done}/{step.total} {step.settings.name}", gpu, step.left))
            )
            self.progress_model.pull = (model_id, status, step.done * 100 // step.total)
            self._redraw_progress()

        run: TestRun | None = None
        try:
            self.write_log(f"Testing {model_id}. Esc in F8 stops it, the next test continues.", "#00ffff")
            self.refresh_status()
            run = await self.service.test(model_id, on_answer)
        except asyncio.CancelledError:
            self.write_log("Test stopped, the answers so far are kept.", "#ffff00")
            raise
        except AegisError as exc:
            self.push_screen(ErrorBox(str(exc), exc.hint))
        finally:
            self.model_job, self.testing = "", False
            self.progress_model.pull = None
            self._redraw_progress()
            self.refresh_status()
        if run:
            self.write_log(f"Test of {model_id} is done: {run.path}", "#00ff00")
            self.push_screen(ReportDialog("Model test", report(run)))

    def _on_bench_step(self, text: str) -> None:
        self.model_job = text
        self.write_log(text, "#00ffff")
        if isinstance(self.screen, ScanDialog):
            self.screen.show_status(f"{text}. Esc stops it.")

    @work(exclusive=True, group="models")
    async def _bench_worker(self) -> None:
        status = "Stopped, nothing was changed."
        try:
            report = screen(await self.service.bench(self._on_bench_step))
            status = "Done. F5 copies the report."
            if isinstance(self.screen, ScanDialog):
                self.screen.show(report)
        except AegisError as exc:
            status = "Failed."
            self.push_screen(ErrorBox(str(exc), exc.hint))
        finally:
            self.model_job, self.measuring = "", False
            self.write_log(f"Measurement: {status}", "#ffff00")
            if isinstance(self.screen, ScanDialog):
                self.screen.show_status(status)

    def cancel_model_job(self) -> bool:
        """Return True if there was something to cancel."""
        if not self.model_job:
            return False
        self.workers.cancel_group(self, "models")
        return True

    def _start_job(self, model_id: str, pull: bool) -> None:
        if self.model_job:
            self.push_screen(ErrorBox(f"Busy: {self.model_job}", "Wait for it, or stop it with Esc in F8."))
            return
        self.model_job = f"Pulling {model_id}" if pull else f"Qualifying {model_id}"
        self._model_worker(model_id, pull)

    @work(exclusive=True, group="models")
    async def _model_worker(self, model_id: str, pull: bool) -> None:
        def on_progress(status: str, done: int, total: int) -> None:
            percent = done * 100 // total if total else 0
            self.progress_model.pull = (model_id, status, percent)
            self._redraw_progress()

        try:
            self.write_log(self.model_job, "#00ffff")
            self.refresh_status()
            if pull:
                warning = await self.service.pull(model_id, on_progress)
                if warning:
                    self.write_log(f"Warning: {model_id} {warning}", "#ffff00")
                self.model_job = f"Qualifying {model_id}"
                self.refresh_status()
            self.progress_model.pull = (model_id, "running test cases", 100)
            self._redraw_progress()
            passed, report = await self.service.qualify(model_id)
            verdict = "active" if passed else "stays a candidate, no traffic"
            self.write_log(
                f"{model_id}: {report.passed}/{report.cases} cases, {verdict}",
                "#00ff00" if passed else "#ffff00",
            )
        except asyncio.CancelledError:
            self.write_log(f"Stopped: {self.model_job}", "#ffff00")
            raise
        except AegisError as exc:
            self.write_log(str(exc), "#ff5555")
            self.push_screen(ErrorBox(str(exc), exc.hint))
        finally:
            self.model_job = ""
            self.progress_model.pull = None
            self._redraw_progress()
            self.refresh_status()


def read_attachments(paths: list[Path]) -> tuple[Attachment, ...]:
    result = []
    for path in paths:
        try:
            result.append(Attachment(name=path.name, text=path.read_text(encoding="utf-8")))
        except UnicodeDecodeError as exc:
            raise AegisError(f"{path.name} is not a UTF-8 text file.", "Unmark it.") from exc
        except OSError as exc:
            raise AegisError(f"Cannot read {path.name}: {exc}", "Unmark it or press Ctrl+R.") from exc
    return tuple(result)


def write_new(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as f:
        f.write(text)


def describe(result: RunResult) -> Text:
    """Answer first, then how it was routed."""
    final = result.final
    text = Text(final.call.text.strip() if final.call else "", "#ffffff")
    text.append("\n\nRouting\n", "bold #ffff00")
    a = result.assessment
    text.append(f"Assessment: {a.task}, difficulty {a.difficulty}. {a.reason}\n")
    for attempt in result.attempts:
        d = attempt.decision
        text.append(f"\n{d.model} ({d.rule})\n", "#ffff00")
        text.append(f"  {d.reason}\n  {attempt.latency_s:.1f}s, ${attempt.cost_usd:.4f}\n")
        if attempt.error:
            text.append(f"  error: {attempt.error}\n", "#ff5555")
        for c in attempt.checks:
            state = "ok" if c.passed else f"{c.severity} {c.detail}"
            text.append(f"  check {c.name}: {state}\n", "" if c.passed else "#ff5555")
        for r in d.rejected:
            text.append(f"  not {r.model}: {r.reason}\n", "#aaaaaa")
    return text
