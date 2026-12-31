"""Behaviour through Pilot. Waits only for the app's own workers: the tree loader never ends."""

from __future__ import annotations

import asyncio
import time

import pytest
from rich.text import Text
from textual.widgets import Button, Checkbox, RichLog, Static, TextArea

from aegis.hardware import Hardware
from aegis.heat import Heat
from aegis.pipeline import Stage
from aegis.progress import Mark, ProgressModel, bar
from aegis.tui.app import AegisApp
from aegis.tui.dialogs import (
    Confirm,
    ErrorBox,
    ReportDialog,
    SaveDialog,
    ScanDialog,
    SettingsDialog,
    SetupDialog,
    Viewer,
)
from aegis.tui.widgets import FarTree
from aegis.types import DataClass, ModelStatus
from conftest import FakeAssessor, FakeCaller, FakeOllama

SIZE = (130, 42)


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "parent" / "project"
    (root / "src").mkdir(parents=True)
    (root / "notes.md").write_text("# Notes\n[bold]not markup[/bold]\n", encoding="utf-8")
    (root / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    return root


@pytest.fixture
def make_app(make_service, folder):
    def make(**kw):
        copied: list[str] = []
        app = AegisApp(make_service(**kw), folder, clock=lambda: 0.0, clipboard=copied.append)
        app.copied = copied
        return app

    return make


async def until(pilot, condition, what="condition"):
    """Wait by the clock, not by counting pauses: on Windows a 10 ms pause can end at once."""
    deadline = time.perf_counter() + 10
    while time.perf_counter() < deadline:
        await pilot.pause(0.02)
        if condition():
            return
    raise AssertionError(f"timed out waiting for {what}")


def logged(app) -> str:
    return "\n".join(line.text for line in app.main("#log", RichLog).lines)


async def ask(app, pilot, text="hello", key="f2"):
    app.main("#prompt", TextArea).text = text
    await pilot.press(key)


# --- progress model ---


def test_progress_model_measures_each_stage():
    now = 0.0
    model = ProgressModel(lambda: now)
    model.advance(Stage.INPUT)
    now = 2.0
    model.advance(Stage.ASSESS, "tiny")
    now = 5.0
    assert model.rows() == [(Mark.DONE, "Check input", "", 2.0), (Mark.ACTIVE, "Assess", "tiny", 3.0)]
    model.finish(ok=False)
    now = 9.0
    assert model.rows()[-1] == (Mark.FAILED, "Assess", "tiny", 3.0)
    assert not model.active


def test_bar_is_clamped():
    assert (bar(50, 4), bar(-5, 2), bar(500, 2)) == ("██░░", "░░", "██")


# --- requests ---


@pytest.mark.parametrize("key", ["f2", "ctrl+enter", "ctrl+j"])
async def test_run_works_while_the_text_area_has_focus(make_app, key):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        await ask(app, pilot, key=key)
        await until(pilot, lambda: app.last, "an answer")
        assert app.last.final.decision.model == "tiny"
        await until(pilot, lambda: len(app.query("#feed Static")) == 1)


async def test_marked_file_is_sent_with_the_request(make_app):
    caller = FakeCaller()
    app = make_app(caller=caller)
    async with app.run_test(size=SIZE) as pilot:
        tree = app.query_one(FarTree)
        await until(pilot, lambda: len(tree.root.children) == 3, "the tree")
        tree.focus()
        await pilot.press("down", "down", "down", "space")
        assert [p.name for p in tree.marked] == ["notes.md"]
        assert "1 file" in str(tree.border_subtitle)
        await pilot.pause()
        assert "[x] notes.md" in "".join(seg.text for seg in tree.render_line(3))
        await ask(app, pilot)
        await until(pilot, lambda: caller.calls)
        assert '<file name="notes.md">' in caller.calls[0][1]


async def test_escape_cancels_a_running_request(make_app):
    caller = FakeCaller()
    caller.gate = asyncio.Event()
    app = make_app(caller=caller)
    async with app.run_test(size=SIZE) as pilot:
        await ask(app, pilot)
        await until(pilot, lambda: caller.calls)
        await pilot.press("escape")
        await until(pilot, lambda: not app.progress_model.active)
        assert app.last is None
        assert "Cancelled" in logged(app)


async def test_second_run_does_not_replace_the_first(make_app):
    caller = FakeCaller()
    caller.gate = asyncio.Event()
    app = make_app(caller=caller)
    async with app.run_test(size=SIZE) as pilot:
        await ask(app, pilot)
        await until(pilot, lambda: caller.calls)
        await pilot.press("f2")
        caller.gate.set()
        await until(pilot, lambda: app.last)
        assert len(caller.calls) == 1


async def test_errors_show_message_and_hint(make_app):
    app = make_app(ollama=FakeOllama(up=False))
    async with app.run_test(size=SIZE) as pilot:
        await ask(app, pilot)
        await until(pilot, lambda: isinstance(app.screen, ErrorBox))
        shown = " ".join(str(s.render()) for s in app.screen.query(".message"))
        assert "No model can take this" in shown and "Pull" in shown
        await pilot.press("enter")
        assert not isinstance(app.screen, ErrorBox)


async def test_empty_prompt_is_an_error(make_app):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("f2")
        await until(pilot, lambda: isinstance(app.screen, ErrorBox))


# --- tree ---


async def test_tree_navigation_and_reread(make_app, folder):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        tree = app.query_one(FarTree)
        await until(pilot, lambda: len(tree.root.children) == 3)
        tree.focus()
        (folder / "new.txt").write_text("x")
        await pilot.press("ctrl+r")
        await until(pilot, lambda: len(tree.root.children) == 4, "the re-read")
        await pilot.press("home", "down", "enter")  # the ".." entry
        await until(pilot, lambda: tree.path == folder.parent, "the parent folder")
        await until(pilot, lambda: len(tree.root.children) == 2)
        await pilot.press("backspace")
        await until(pilot, lambda: tree.path == folder.parent.parent)


async def test_reopened_folder_is_read_again(make_app, folder):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        tree = app.query_one(FarTree)
        await until(pilot, lambda: len(tree.root.children) == 3)
        tree.focus()
        src = tree.root.children[1]
        await pilot.press("down", "down", "enter")
        await until(pilot, lambda: len(src.children) == 1)
        await pilot.press("enter")
        await until(pilot, lambda: not src.is_expanded)
        (folder / "src" / "b.py").write_text("")
        await pilot.press("enter")
        await until(pilot, lambda: len(src.children) == 2, "fresh content")


async def test_click_on_the_box_marks_without_preview(make_app):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        tree = app.query_one(FarTree)
        await until(pilot, lambda: len(tree.root.children) == 3)
        await pilot.pause()
        row = tree.root.children[2].line
        line = "".join(s.text for s in tree.render_line(row))
        await pilot.click(tree, offset=(line.index("[ ]") + 3, row + 1))
        await until(pilot, lambda: tree.marked, "the mark")
        assert not isinstance(app.screen, Viewer)


async def test_preview_shows_markup_as_plain_text(make_app):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        tree = app.query_one(FarTree)
        await until(pilot, lambda: len(tree.root.children) == 3)
        tree.focus()
        await pilot.press("down", "down", "down", "enter")
        await until(pilot, lambda: isinstance(app.screen, Viewer))
        assert "[bold]not markup[/bold]" in app.screen.content.plain
        await pilot.press("escape")
        assert not isinstance(app.screen, Viewer)


# --- dialogs ---


async def test_settings_change_the_data_class_but_do_not_persist_it(make_app):
    app = make_app(cloud=True, assessor=FakeAssessor(difficulty=4))
    async with app.run_test(size=SIZE) as pilot:
        assert app.data_class is DataClass.CONFIDENTIAL
        await pilot.press("f9")
        await until(pilot, lambda: isinstance(app.screen, SettingsDialog))
        assert app.focused.id == "save"
        app.screen.query_one("#public", Checkbox).value = True
        app.screen.query_one("#escalate", Checkbox).value = False
        await pilot.press("enter")
        await until(pilot, lambda: app.data_class is DataClass.PUBLIC)
        await ask(app, pilot)
        await until(pilot, lambda: app.last)
        assert app.last.final.decision.model == "opus"
        saved = app.service.store.load()
        assert saved.settings.escalate is False
        assert "public" not in saved.model_dump_json()


async def test_arrows_move_between_buttons_and_fkeys_are_blocked(make_app):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("f9")
        await until(pilot, lambda: isinstance(app.screen, SettingsDialog))
        await pilot.press("right")
        assert app.focused.id == "cancel"
        await pilot.press("left")
        assert app.focused.id == "save"
        await pilot.press("f1")
        assert isinstance(app.screen, SettingsDialog)


async def test_pull_offer_leads_to_a_pull(make_app):
    app = make_app(assessor=FakeAssessor(difficulty=3))
    async with app.run_test(size=SIZE) as pilot:
        await ask(app, pilot)
        await until(pilot, lambda: isinstance(app.screen, Confirm))
        await pilot.press("enter")
        await until(pilot, lambda: "medium: " in logged(app), "the qualification")
        assert (await app.service.statuses())["medium"] is ModelStatus.CANDIDATE


async def test_escape_stops_the_download_before_it_closes_the_dialog(make_app):
    ollama = FakeOllama({"tiny"})
    ollama.gate = asyncio.Event()
    app = make_app(ollama=ollama)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("f8")
        await until(pilot, lambda: isinstance(app.screen, SetupDialog))
        assert app.focused.id == "pull"
        app.screen.query_one("#models").move_cursor(row=2)
        await pilot.press("enter")
        await until(pilot, lambda: app.progress_model.pull, "the download")
        await pilot.press("escape")
        await until(pilot, lambda: not app.model_job)
        assert isinstance(app.screen, SetupDialog)
        assert "medium" not in ollama.models
        await pilot.press("escape")
        assert not isinstance(app.screen, SetupDialog)


async def test_scan_measures_and_shows_the_result(make_app):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("f7")
        await until(pilot, lambda: isinstance(app.screen, ScanDialog))
        assert "not measured yet" in app.screen.content.plain
        assert app.focused.id == "bench"
        await pilot.press("enter")
        await until(pilot, lambda: "t/s" in app.screen.content.plain and not app.measuring, "the measurement")
        await until(pilot, lambda: not app.screen.query("Button.-active"), "the button to be released")
        assert app.service.store.load().bench
        await pilot.press("escape")
        assert not isinstance(app.screen, ScanDialog)


async def test_escape_stops_the_measurement_first_and_keeps_the_old_result(make_app):
    ollama = FakeOllama({"tiny", "small"})
    ollama.gate = asyncio.Event()
    app = make_app(ollama=ollama)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("f7")
        await until(pilot, lambda: isinstance(app.screen, ScanDialog))
        await pilot.press("enter")
        await until(pilot, lambda: ollama.prompts, "the first measurement")
        app.action_run()
        assert "would distort it" in logged(app)
        await pilot.press("escape")
        await until(pilot, lambda: not app.measuring)
        assert isinstance(app.screen, ScanDialog)
        assert app.service.store.load().bench is None
        await pilot.press("escape")
        assert not isinstance(app.screen, ScanDialog)


async def test_model_test_runs_from_the_models_dialog(make_app):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("f8")
        await until(pilot, lambda: isinstance(app.screen, SetupDialog))
        await pilot.press("right", "right", "enter")
        await until(pilot, lambda: isinstance(app.screen, ReportDialog), "the report")
        assert "Aegis Model Test" in app.screen.content.plain
        assert not app.testing


async def test_the_temperature_is_shown_while_a_model_is_tested(make_app, monkeypatch):
    app = make_app(heat=lambda: Heat(celsius=71, watts=180))
    seen = []
    async with app.run_test(size=SIZE) as pilot:
        redraw = app._redraw_progress
        monkeypatch.setattr(app, "_redraw_progress", lambda: (seen.append(app.progress_model.pull), redraw()))
        app.start_test("tiny")
        await until(pilot, lambda: isinstance(app.screen, ReportDialog), "the report")
        assert "hottest 71 °C" in app.screen.content.plain
    assert any("71 °C, 180 W" in step[1] for step in seen if step)


async def test_closing_the_app_while_a_dialog_opens(make_app):
    app = make_app()
    async with app.run_test(size=SIZE):
        app.push_screen(ReportDialog("Model test", Text("page")))  # leaves at once, before the buttons exist


async def test_escape_stops_a_model_test_and_keeps_the_answers(make_app):
    ollama = FakeOllama({"tiny"})
    ollama.gate = asyncio.Event()
    app = make_app(ollama=ollama)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("f8")
        await until(pilot, lambda: isinstance(app.screen, SetupDialog))
        app.start_test("tiny")
        await until(pilot, lambda: ollama.chats, "the first question")
        await pilot.press("escape")
        await until(pilot, lambda: not app.testing)
        assert isinstance(app.screen, SetupDialog)
        assert "answers so far are kept" in logged(app)


async def test_copy_and_save(make_app, folder):
    app = make_app()
    async with app.run_test(size=SIZE) as pilot:
        await ask(app, pilot)
        await until(pilot, lambda: app.last)
        await pilot.press("f5")
        await until(pilot, lambda: app.copied)
        assert app.copied == ["Answer from tiny."]
        await pilot.press("f6")
        await until(pilot, lambda: isinstance(app.screen, SaveDialog))
        await pilot.press("enter")
        await until(pilot, lambda: (folder / "answer.md").exists())
        assert (folder / "answer.md").read_text() == "Answer from tiny."
        await until(pilot, lambda: not isinstance(app.screen, SaveDialog))
        await pilot.press("f6")
        await until(pilot, lambda: isinstance(app.screen, SaveDialog))
        await pilot.press("enter")
        await until(pilot, lambda: isinstance(app.screen, ErrorBox), "no overwrite")


async def test_footer_is_in_fkey_order_with_text_area_focused(make_app):
    app = make_app()
    async with app.run_test(size=SIZE):
        shown = [k for k, b in app.screen.active_bindings.items() if b.binding.show]
        assert shown == ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10"]


# --- screenshots ---


def still(app):
    async def before(pilot):
        app.main("#prompt", TextArea).cursor_blink = False
        await until(pilot, lambda: len(app.main("#tree", FarTree).root.children) == 3)
        await until(pilot, lambda: "local" in str(app.main("#status", Static).render()))

    return before


def test_snapshot_main(snap_compare, make_app):
    app = make_app(cloud=True, caller=FakeCaller({"tiny": "Lisbon is the capital of Portugal."}))
    app.service.pipeline._clock = lambda: 0.0

    async def before(pilot):
        await still(app)(pilot)
        await ask(app, pilot, "What is the capital of Portugal?")
        await until(pilot, lambda: app.query("#feed Static"))

    assert snap_compare(app, terminal_size=SIZE, run_before=before)


@pytest.mark.parametrize(("name", "key"), [("help", "f1"), ("settings", "f9"), ("setup", "f8")])
def test_snapshot_dialog(snap_compare, make_app, name, key):
    app = make_app()

    async def before(pilot):
        await still(app)(pilot)
        await pilot.press(key)
        await until(pilot, lambda: app.screen.query(Button))
        if key == "f8":
            await until(
                pilot, lambda: "active" in str(app.screen.query_one("#models").get_cell("tiny", "Status"))
            )

    assert snap_compare(app, terminal_size=SIZE, run_before=before)


def test_snapshot_scan(snap_compare, make_app):
    hw = Hardware(
        gpu="NVIDIA GeForce RTX 4070", vram_gb=12, vram_used_gb=2.3, ram_gb=32, ram_free_gb=16,
        free_disk_gb=200, cpu="Test CPU", cores=16, os="Windows 11", driver="595.79", vendors=("Intel", "NVIDIA"),
    )  # fmt: skip
    ollama = FakeOllama({"tiny", "small", "stranger"})
    ollama.slots = 1
    app = make_app(hw=hw, ollama=ollama)

    async def before(pilot):
        await still(app)(pilot)
        await pilot.press("f7")
        await until(pilot, lambda: isinstance(app.screen, ScanDialog))
        for button in app.screen.query(Button):
            button.active_effect_duration = 0  # no 0.2 s tint in the picture
        await pilot.press("enter")
        await until(pilot, lambda: "evict" in app.screen.content.plain and not app.measuring)

    assert snap_compare(app, terminal_size=SIZE, run_before=before)


def test_snapshot_error(snap_compare, make_app):
    app = make_app()

    async def before(pilot):
        await still(app)(pilot)
        app.push_screen(
            ErrorBox("Ollama does not answer at http://localhost:11434.", "Start it with `ollama serve`.")
        )
        await until(pilot, lambda: app.screen.query(Button))

    assert snap_compare(app, terminal_size=SIZE, run_before=before)
