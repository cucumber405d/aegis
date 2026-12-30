"""Panels of the main screen."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from rich.style import Style
from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.message import Message
from textual.widgets import DirectoryTree, Static, Tree
from textual.widgets.directory_tree import DirEntry
from textual.widgets.tree import TreeNode

from ..progress import Mark, ProgressModel, bar


class FarTree(DirectoryTree):
    """File tree with `[x]` marks and a `..` entry."""

    BINDINGS = [
        Binding("space,insert", "mark", "Mark", show=False),
        Binding("backspace,ctrl+pageup", "go_up", "Parent folder", show=False),
        Binding("ctrl+r", "reread", "Re-read", show=False),
    ]

    class MarksChanged(Message):
        pass

    def __init__(self, path: Path, **kwargs) -> None:
        super().__init__(path, **kwargs)
        self.marked: set[Path] = set()

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        return [p for p in paths if p.name not in {".git", "__pycache__", "node_modules", ".venv"}]

    def _is_up(self, node: TreeNode[DirEntry]) -> bool:
        return node.parent is self.root and node.data is not None and str(node.label) == ".."

    def _populate_node(self, node: TreeNode[DirEntry], content: Iterable[Path]) -> None:
        super()._populate_node(node, content)
        if node is self.root and node.data is not None and node.data.path.parent != node.data.path:
            before = 0 if node.children else None
            node.add("..", data=DirEntry(node.data.path.parent), before=before, allow_expand=False)

    def render_label(self, node: TreeNode[DirEntry], base_style: Style, style: Style) -> Text:
        if node.data is None:
            return super().render_label(node, base_style, style)
        path = node.data.path
        if node is self.root:
            return Text(path.name or str(path), style=style + Style(bold=True))
        if self._is_up(node):
            return Text("..", style=style)
        if node.allow_expand:
            return Text(("- " if node.is_expanded else "+ ") + path.name, style=style + Style(bold=True))
        checked = path in self.marked
        box = Text("[x] " if checked else "[ ] ", style=style + Style(meta={"mark": True}))
        colour = Style(color="#ffff00") if checked and not style.bgcolor else Style()
        return box + Text(path.name, style=style + colour)

    # --- marks ---

    def _toggle_mark(self, node: TreeNode[DirEntry] | None) -> None:
        if node is None or node.data is None or node.allow_expand or self._is_up(node):
            return
        self.marked ^= {node.data.path}
        node.refresh()
        self.post_message(self.MarksChanged())

    def action_mark(self) -> None:
        self._toggle_mark(self.cursor_node)
        self.action_cursor_down()  # like Ins in Far

    def on_click(self, event: events.Click) -> None:
        meta = event.style.meta
        if meta.get("mark") and "line" in meta:
            event.prevent_default()  # a click on the box marks, it does not open the preview
            event.stop()
            self.cursor_line = meta["line"]
            self._toggle_mark(self.get_node_at_line(meta["line"]))

    # --- navigation ---

    def action_go_up(self) -> None:
        path = Path(self.path).resolve()
        if path.parent != path:
            self.path = path.parent

    async def action_reread(self) -> None:
        missing = {p for p in self.marked if not p.exists()}
        self.marked -= missing
        await self.reload()
        self.post_message(self.MarksChanged())

    def on_directory_tree_directory_selected(self, event: DirectoryTree.DirectorySelected) -> None:
        if self._is_up(event.node):
            event.stop()
            self.action_go_up()

    def on_tree_node_collapsed(self, event: Tree.NodeCollapsed[DirEntry]) -> None:
        """Forget the content, so that opening the folder again reads it from disk."""
        node = event.node
        if node is not self.root and node.data is not None:
            node.data.loaded = False
            node.remove_children()


class ProgressPanel(Static):
    """Thin view over ProgressModel."""

    STYLES = {Mark.ACTIVE: "#ffff00", Mark.DONE: "#00ff00", Mark.FAILED: "#ff5555"}

    def __init__(self, model: ProgressModel, **kwargs) -> None:
        super().__init__("", **kwargs)
        self.model = model

    def redraw(self) -> None:
        text = Text(no_wrap=True, overflow="ellipsis")
        rows = self.model.rows()
        if not rows and self.model.pull is None:
            text.append("Idle. Type a request and press F2.")
        for mark, stage, detail, seconds in rows:
            text.append(f"{mark} ", self.STYLES[mark])
            text.append(f"{stage:<12}{detail[:22]:<23}")
            text.append(f"{seconds:5.1f}s\n", "#ffff00")
        if self.model.pull:
            name, status, percent = self.model.pull
            text.append(f"\nPull {name}\n", "#00ffff")
            text.append(f"{bar(percent, 34)} {percent:3d}%\n", "#ffff00")
            text.append(status[:42])
        self.update(text)
