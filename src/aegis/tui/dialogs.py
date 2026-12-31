"""Modal boxes. Each one works without a mouse."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, DataTable, Input, Static

from ..store import Settings
from ..types import DataClass, ModelStatus

if TYPE_CHECKING:
    from .app import AegisApp


T = TypeVar("T")


class FarDialog(ModalScreen[T | None], Generic[T]):  # noqa: UP046, Python 3.11 is supported
    """Base: a titled box with a button row. The first button is primary and gets the focus."""

    BINDINGS = [
        Binding("left", "app.focus_previous", show=False),
        Binding("right", "app.focus_next", show=False),
    ]
    TITLE_TEXT: ClassVar[str] = ""
    BUTTONS: ClassVar[Sequence[tuple[str, str]]] = (("ok", "OK"),)
    KIND: ClassVar[str] = "teal"

    def body(self) -> ComposeResult:
        yield from ()

    def compose(self) -> ComposeResult:
        with Vertical(id="box", classes=self.KIND) as box:
            box.border_title = Text(f" {self.TITLE_TEXT} ")
            yield from self.body()
            with Horizontal(id="buttons"):
                for button_id, label in self.BUTTONS:
                    yield Button(label, id=button_id, compact=True)

    def on_mount(self) -> None:
        # If the app closes at this very moment, there is no button yet.
        for first in self.query(f"#{self.BUTTONS[0][0]}"):
            first.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.pressed(event.button.id or "")

    def pressed(self, button_id: str) -> None:
        self.dismiss(None)

    def cancel(self) -> None:
        """Esc. The app calls this, so a dialog can stop its own work before it closes."""
        self.dismiss(None)


class ErrorBox(FarDialog[None]):
    TITLE_TEXT = "Error"
    KIND = "red"

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__()
        self._message, self._hint = message, hint

    def body(self) -> ComposeResult:
        yield Static(Text(self._message), classes="message")
        if self._hint:
            yield Static(Text(self._hint, style="#ffff00"), classes="message")


class Confirm(FarDialog[bool]):
    BUTTONS = (("yes", "Yes"), ("no", "No"))

    def __init__(self, title: str, message: str) -> None:
        self.TITLE_TEXT = title
        super().__init__()
        self._message = message

    def body(self) -> ComposeResult:
        yield Static(Text(self._message), classes="message")

    def pressed(self, button_id: str) -> None:
        self.dismiss(button_id == "yes")


class Viewer(FarDialog[None]):
    KIND = "viewer"
    BUTTONS = (("close", "Close"),)
    BINDINGS = [
        Binding("up", "scroll(-1)", show=False, priority=True),
        Binding("down", "scroll(1)", show=False, priority=True),
        Binding("pageup", "scroll(-20)", show=False, priority=True),
        Binding("pagedown", "scroll(20)", show=False, priority=True),
        Binding("home", "scroll(-1000000)", show=False, priority=True),
        Binding("end", "scroll(1000000)", show=False, priority=True),
    ]

    def __init__(self, title: str, content: Text | str) -> None:
        self.TITLE_TEXT = title
        super().__init__()
        self.content = content if isinstance(content, Text) else Text(content)

    def body(self) -> ComposeResult:
        with VerticalScroll(id="page", can_focus=False):
            yield Static(self.content)

    def action_scroll(self, lines: int) -> None:
        self.query_one("#page").scroll_relative(y=lines, animate=False)


class ScanDialog(Viewer):
    """The scan report. Measuring runs in the app, so its result survives a closed dialog."""

    KIND = "norton"
    BUTTONS = (("bench", "Measure"), ("close", "Close"))
    app: AegisApp

    def __init__(self, content: Text) -> None:
        super().__init__("System scan", content)

    def body(self) -> ComposeResult:
        with VerticalScroll(id="page", can_focus=False):
            yield Static(self.content, id="report")
        yield Static("Measuring takes a few minutes and reloads the models.", id="scan-status")

    def show(self, report: Text) -> None:
        self.content = report
        self.query_one("#report", Static).update(self.content)

    def show_status(self, text: str) -> None:
        self.query_one("#scan-status", Static).update(Text(text))

    def pressed(self, button_id: str) -> None:
        if button_id == "bench":
            self.app.start_bench()
        else:
            self.dismiss(None)

    def cancel(self) -> None:
        # The first Esc stops a running measurement, the next one closes the dialog.
        if not (self.app.measuring and self.app.cancel_model_job()):
            self.dismiss(None)


class ReportDialog(Viewer):
    """A finished page that brings its own frame."""

    KIND = "norton"


class SettingsDialog(FarDialog[tuple[DataClass, bool, Settings]]):
    TITLE_TEXT = "Settings"
    BUTTONS = (("save", "Save"), ("cancel", "Cancel"))

    def __init__(self, data_class: DataClass, expect_json: bool, settings: Settings) -> None:
        super().__init__()
        self._data_class, self._json, self._settings = data_class, expect_json, settings

    def body(self) -> ComposeResult:
        public = self._data_class is DataClass.PUBLIC
        yield Checkbox("Data is public: cloud models are allowed", public, id="public", compact=True)
        yield Static("Not saved: every session starts confidential.", classes="note")
        yield Checkbox("Answer must be valid JSON", self._json, id="json", compact=True)
        yield Checkbox(
            "Escalate once if the answer fails a check", self._settings.escalate, id="escalate", compact=True
        )
        yield Checkbox(
            "Offer to pull a better local model", self._settings.offer_pull, id="offer", compact=True
        )

    def pressed(self, button_id: str) -> None:
        if button_id != "save":
            self.dismiss(None)
            return

        def on(name: str) -> bool:
            return self.query_one(f"#{name}", Checkbox).value

        data_class = DataClass.PUBLIC if on("public") else DataClass.CONFIDENTIAL
        self.dismiss((data_class, on("json"), Settings(escalate=on("escalate"), offer_pull=on("offer"))))


class SaveDialog(FarDialog[str]):
    TITLE_TEXT = "Save answer"
    BUTTONS = (("save", "Save"), ("cancel", "Cancel"))

    def __init__(self, default: str) -> None:
        super().__init__()
        self._default = default

    def body(self) -> ComposeResult:
        yield Static("File name:")
        yield Input(self._default, id="path", compact=True)

    def on_input_submitted(self) -> None:
        self.pressed("save")

    def pressed(self, button_id: str) -> None:
        self.dismiss(self.query_one(Input).value.strip() or None if button_id == "save" else None)


class SetupDialog(FarDialog[None]):
    """Models: status, pull, qualification and test."""

    TITLE_TEXT = "Models"
    BUTTONS = (("pull", "Pull"), ("qualify", "Qualify"), ("test", "Test"), ("close", "Close"))
    app: AegisApp

    def body(self) -> ComposeResult:
        yield DataTable(id="models", cursor_type="row")
        yield Static("", id="setup-status")

    async def on_mount(self) -> None:
        table = self.query_one(DataTable)
        for label in ("Model", "Where", "Tier", "Size", "Status"):
            table.add_column(label, key=label)
        for m in self.app.service.config.models:
            size = f"{m.size_gb:g} GB" if m.is_local else ""
            table.add_row(m.id, "local" if m.is_local else "cloud", str(m.tier), size, "", key=m.id)
        await self.refresh_status()

    async def refresh_status(self) -> None:
        service = self.app.service
        status = await service.statuses()
        if not self.is_attached:  # closed while waiting for Ollama
            return
        table = self.query_one(DataTable)
        for m in service.config.models:
            value = str(status[m.id])
            if not m.is_local and not service.cloud_ready:
                value = "no API key"
            elif status[m.id] is ModelStatus.ALLOWED:
                value = "not installed"
            table.update_cell(m.id, "Status", value, update_width=True)
        self.query_one("#setup-status", Static).update(
            Text(self.app.model_job or "Up/Down select, Tab to buttons")
        )

    def pressed(self, button_id: str) -> None:
        if button_id == "close":
            self.dismiss(None)
            return
        table = self.query_one(DataTable)
        model_id = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value or ""
        if button_id == "pull":
            self.app.start_pull(model_id)
        elif button_id == "test":
            self.app.start_test(model_id)
        else:
            self.app.start_qualify(model_id)

    def cancel(self) -> None:
        # The first Esc stops a running download, the next one closes the dialog.
        if not self.app.cancel_model_job():
            self.dismiss(None)
