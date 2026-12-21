"""Command palette (Ctrl+K): fuzzy search over menu actions and modifiers."""
from __future__ import annotations

import json

import re
import sys

from PySide6 import QtCore, QtGui, QtWidgets


def native_keys(keys: str) -> str:
    """``keys`` as this platform writes them (Ctrl+K on Windows and Linux, ⌘K on macOS)."""
    return QtGui.QKeySequence(keys).toString(QtGui.QKeySequence.NativeText)


_KEYS = re.compile(r"\b(?:Ctrl|Alt|Shift|Meta)\+[^\s,;)]+")


def native_text(text: str) -> str:
    """``text`` with its shortcuts ("Run all (Ctrl+Shift+Enter)") written the platform's way: on
    macOS ⇧⌘↩ style, elsewhere unchanged. For tooltips and labels that name a shortcut."""
    if sys.platform != "darwin":
        return text
    return _KEYS.sub(lambda m: native_keys(m.group(0)) or m.group(0), text)


def fuzzy_score(query: str, text: str):
    """Subsequence match score (higher is better), None if no match."""
    q, t = query.lower(), text.lower()
    if not q:
        return 0
    if q in t:
        return 100 - t.index(q)  # contiguous match wins, earlier is better
    initials = "".join(word[0] for word in re.findall(r"[a-z0-9]+", t))
    if len(q) > 1 and q in initials:
        return 90 - initials.index(q)  # "msd": Mean squared displacement
    pos, score, last = 0, 0, -2
    for ch in q:
        found = t.find(ch, pos)
        if found < 0:
            return None
        score += 5 if found == last + 1 else 1
        last, pos = found, found + 1
    return score


def match_positions(query: str, text: str) -> list[int]:
    """The characters of ``text`` that :func:`fuzzy_score` matched to ``query``, to draw them
    highlighted: the contiguous run, the initials of the words, or the subsequence."""
    q, t = query.lower(), text.lower()
    if not q:
        return []
    if q in t:
        start = t.index(q)
        return list(range(start, start + len(q)))
    starts = [m.start() for m in re.finditer(r"[a-z0-9]+", t)]
    initials = "".join(t[i] for i in starts)
    if len(q) > 1 and q in initials:
        k = initials.index(q)
        return starts[k:k + len(q)]
    out, pos = [], 0
    for ch in q:
        found = t.find(ch, pos)
        if found < 0:
            return []
        out.append(found)
        pos = found + 1
    return out


STEP_PATHS = ("Insert › Step", "Insert › Quick analysis")   # what the palette lists under "Steps"
ROW_HEIGHT = 30
LABEL, WHERE, KEYS, HEADER, UNAVAILABLE = (QtCore.Qt.UserRole + k for k in range(1, 6))


class Unavailable:
    """The callable of a palette entry for a greyed-out step (:func:`menu_entries`): it is listed,
    greyed, with ``reason`` (why it cannot work on the current frame), and does nothing."""

    def __init__(self, reason: str):
        self.reason = reason

    def __call__(self):
        return None


def _unavailable(entry) -> str | None:
    fn = entry[2]
    return fn.reason if isinstance(fn, Unavailable) else None


def split_where(where: str) -> tuple[str, str]:
    """``'View   F5'`` (a menu path and the shortcut :func:`menu_entries` put after it) as
    ``('View', 'F5')``."""
    path, _, keys = where.partition("   ")
    return path.strip(), keys.strip()


class PaletteDelegate(QtWidgets.QStyledItemDelegate):
    """One palette row: the name with the typed letters in the accent color, the menu path in
    muted text at the right, the shortcut as a key cap; group headers in small capitals."""

    def __init__(self, palette, parent=None):
        super().__init__(parent)
        self.palette = palette

    def sizeHint(self, option, index):
        h = 26 if index.data(HEADER) else ROW_HEIGHT
        return QtCore.QSize(option.rect.width(), h)

    def paint(self, p, option, index):
        from .theme import TOKENS

        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = option.rect
        font = QtGui.QFont(option.font)
        if index.data(HEADER):
            if font.pointSizeF() > 0:
                font.setPointSizeF(font.pointSizeF() * 0.85)
            else:
                font.setPixelSize(max(8, int(font.pixelSize() * 0.85)))
            font.setLetterSpacing(QtGui.QFont.PercentageSpacing, 108)
            p.setFont(font)
            p.setPen(QtGui.QColor(TOKENS["muted"]))
            p.drawText(r.adjusted(10, 6, -10, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                       index.data(QtCore.Qt.DisplayRole).upper())
            p.restore()
            return
        if option.state & QtWidgets.QStyle.State_Selected and not index.data(UNAVAILABLE):
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(TOKENS["accent_soft"]))
            p.drawRoundedRect(QtCore.QRectF(r).adjusted(2, 1, -2, -1), 5, 5)
        elif option.state & QtWidgets.QStyle.State_MouseOver:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(TOKENS["hover"]))
            p.drawRoundedRect(QtCore.QRectF(r).adjusted(2, 1, -2, -1), 5, 5)
        fm = QtGui.QFontMetrics(font)
        right = r.right() - 10
        keys = index.data(KEYS) or ""
        if keys:   # the shortcut in a key cap
            w = fm.horizontalAdvance(keys) + 12
            cap = QtCore.QRectF(right - w, r.center().y() - fm.height() / 2 - 2, w, fm.height() + 4)
            p.setPen(QtGui.QPen(QtGui.QColor(TOKENS["border"]), 1))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawRoundedRect(cap, 4, 4)
            p.setFont(font)
            p.setPen(QtGui.QColor(TOKENS["muted"]))
            p.drawText(cap, QtCore.Qt.AlignCenter, keys)
            right = int(cap.left()) - 8
        label = index.data(LABEL) or ""
        hits = set(match_positions(self.palette.edit.text(), label))
        bold = QtGui.QFont(font)
        bold.setWeight(QtGui.QFont.DemiBold)
        fmb = QtGui.QFontMetrics(bold)
        widths = [(fmb if i in hits else fm).horizontalAdvance(ch) for i, ch in enumerate(label)]
        label_w = min(sum(widths), int((right - r.left() - 20) * 0.7))
        where = index.data(WHERE) or ""
        if where:
            p.setFont(font)
            p.setPen(QtGui.QColor(TOKENS["muted"]))
            room = right - (r.left() + 10 + label_w + 24)
            text = fm.elidedText(where, QtCore.Qt.ElideLeft, max(0, room))
            p.drawText(QtCore.QRect(right - fm.horizontalAdvance(text), r.top(), fm.horizontalAdvance(text), r.height()),
                       QtCore.Qt.AlignVCenter, text)
        x, limit = r.left() + 10, r.left() + 10 + label_w
        text_color, accent = QtGui.QColor(TOKENS["text"]), QtGui.QColor(TOKENS["accent"])
        if index.data(UNAVAILABLE):   # a step that cannot work on this frame: greyed, the reason as tooltip
            text_color = accent = QtGui.QColor(TOKENS["muted"])
        fits = sum(widths) <= label_w
        ell = fm.horizontalAdvance("…")
        for i, ch in enumerate(label):
            if not fits and x + widths[i] > limit - ell:   # no room left: an ellipsis ends the name
                p.setFont(font)
                p.setPen(text_color)
                p.drawText(QtCore.QRect(x, r.top(), ell + 2, r.height()), QtCore.Qt.AlignVCenter, "…")
                break
            hit = i in hits
            p.setFont(bold if hit else font)
            p.setPen(accent if hit else text_color)
            p.drawText(QtCore.QRect(x, r.top(), widths[i] + 2, r.height()), QtCore.Qt.AlignVCenter, ch)
            x += widths[i]
        p.restore()


RECENT: list[str] = []   # labels run from the palette, newest first (kept in recent_commands.json)
MAX_RECENT = 8
_RECENT_LOADED = False


def recent_commands_path():
    from .. import settings

    return settings.config_dir() / "recent_commands.json"


def load_recent_commands() -> list[str]:
    """The palette's recent commands (labels, newest first), read once per session from the
    config folder, so they outlast a restart as VS Code's do."""
    global _RECENT_LOADED
    if not _RECENT_LOADED:
        _RECENT_LOADED = True
        try:
            saved = json.loads(recent_commands_path().read_text(encoding="utf-8"))
            RECENT[:] = [str(x) for x in saved if isinstance(x, str)][:MAX_RECENT]
        except (OSError, ValueError, TypeError):
            pass
    return RECENT


def note_recent_command(label: str) -> None:
    """Put ``label`` first among the recent commands and save them (best effort)."""
    load_recent_commands()
    if label in RECENT:
        RECENT.remove(label)
    RECENT.insert(0, label)
    del RECENT[MAX_RECENT:]
    try:
        path = recent_commands_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(RECENT), encoding="utf-8", newline="\n")
    except OSError:
        pass


class CommandPalette(QtWidgets.QDialog):
    WIDTH = 560

    def __init__(self, entries, parent=None, placeholder="Search commands and steps…", remember: bool = True):
        """``entries``: list of (label, kind, callable). ``remember``: what is picked goes first
        next time (the recent commands; not for lists that are no commands, such as Find)."""
        super().__init__(parent, QtCore.Qt.Popup | QtCore.Qt.FramelessWindowHint)
        self.setObjectName("commandPalette")
        self.entries = entries
        self.remember = remember
        self.setMinimumWidth(self.WIDTH)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        self.edit = QtWidgets.QLineEdit(placeholderText=placeholder)
        self.list = QtWidgets.QListWidget(objectName="paletteList")
        self.list.setItemDelegate(PaletteDelegate(self, self.list))
        self.list.setMouseTracking(True)
        self.list.setUniformItemSizes(False)
        self.list.setMinimumHeight(10 * ROW_HEIGHT)
        lay.addWidget(self.edit)
        lay.addWidget(self.list)
        self.edit.textChanged.connect(self._filter)
        self.edit.returnPressed.connect(self._run)
        self.list.itemActivated.connect(lambda _: self._run())
        self.edit.installEventFilter(self)
        self._filter("")

    def place_under(self, anchor: QtWidgets.QWidget, width: int | None = None, centered=True):
        """Open right below ``anchor`` (the toolbar's search box, the notebook's + Step), centered
        on it or left-aligned, at least as wide as it, and kept inside ``anchor``'s window."""
        width = max(width or self.WIDTH, anchor.width())
        self.setFixedWidth(width)
        bottom = anchor.mapToGlobal(QtCore.QPoint(0, anchor.height() + 2))
        x = bottom.x() + (anchor.width() - width) // 2 if centered else bottom.x()
        win = anchor.window().geometry()
        x = max(win.left() + 4, min(x, win.right() - width - 4))
        self.move(x, bottom.y())

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Down, QtCore.Qt.Key_Up):
            step = 1 if event.key() == QtCore.Qt.Key_Down else -1
            row = self.list.currentRow() + step
            while 0 <= row < self.list.count() and self._skipped(row):   # headers and greyed steps are skipped
                row += step
            if 0 <= row < self.list.count():
                self.list.setCurrentRow(row)
            return True
        return super().eventFilter(obj, event)

    def _skipped(self, row: int) -> bool:
        item = self.list.item(row)
        return bool(item.data(HEADER) or item.data(UNAVAILABLE))

    def _filter(self, text):
        scored = [(fuzzy_score(text, label), i) for i, (label, kind, fn) in enumerate(self.entries)]
        if text:
            scored = sorted((s, i) for s, i in scored if s is not None)[::-1]
        else:   # the commands used last first (also from earlier sessions), then the menus in order
            rank = {label: n for n, label in enumerate(load_recent_commands())} if self.remember else {}
            order = sorted(range(len(self.entries)), key=lambda i: rank.get(self.entries[i][0], len(rank)))
            scored = [(0, i) for i in order]
        # steps that cannot work on this frame after those that can, greyed with the reason
        scored = [x for x in scored if _unavailable(self.entries[x[1]]) is None] + \
            [x for x in scored if _unavailable(self.entries[x[1]]) is not None]
        self.list.clear()
        shown = [i for _, i in scored[:40]]
        steps = [i for i in shown if split_where(self.entries[i][1])[0].startswith(STEP_PATHS)]
        groups = [("Steps", steps), ("Commands", [i for i in shown if i not in steps])]
        if not text or not all(g for _, g in groups):   # one kind, or nothing typed: one plain list
            groups = [("", shown)]
        for title, members in groups:
            if title:
                head = QtWidgets.QListWidgetItem(title)
                head.setData(HEADER, True)
                head.setFlags(QtCore.Qt.NoItemFlags)
                self.list.addItem(head)
            for i in members:
                label, kind, _fn = self.entries[i]
                where, keys = split_where(kind)
                it = QtWidgets.QListWidgetItem(label)
                why = _unavailable(self.entries[i])
                it.setToolTip(f"{label}  ·  {kind}" + (f"\n{why}" if why else ""))
                if why:
                    it.setData(UNAVAILABLE, why)
                    where = why   # the reason in place of the menu path
                it.setData(QtCore.Qt.UserRole, i)
                it.setData(LABEL, label)
                it.setData(WHERE, where)
                it.setData(KEYS, keys)
                self.list.addItem(it)
        first = next((k for k in range(self.list.count()) if not self._skipped(k)), -1)
        self.list.setCurrentRow(first)

    def _run(self):
        it = self.list.currentItem()
        if it is None or it.data(HEADER) or it.data(UNAVAILABLE):
            return
        self.accept()
        label, _kind, fn = self.entries[it.data(QtCore.Qt.UserRole)]
        if self.remember:
            note_recent_command(label)
        fn()


class CommandCenter(QtWidgets.QWidget):
    """The rest of the main toolbar, with the search box (``box``, opens the palette) in the middle
    of the window as in VS Code; when the buttons left of it leave too little room, it moves right."""
    WIDTH = 480

    def __init__(self, slot, parent=None):
        super().__init__(parent, objectName="toolbarSpacer")
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.box = QtWidgets.QPushButton(f"  Search commands and steps…      {native_keys('Ctrl+K')}", self,
                                         objectName="searchBox", toolTip=native_text("Command palette (Ctrl+K)"))
        self.box.clicked.connect(slot)
        self.setMinimumWidth(240)

    def sizeHint(self):
        return QtCore.QSize(self.WIDTH, self.box.sizeHint().height())

    def minimumSizeHint(self):
        return QtCore.QSize(240, self.box.sizeHint().height())

    def place(self):
        width = min(self.WIDTH, self.width() - 8)
        center = self.window().width() // 2 - self.mapTo(self.window(), QtCore.QPoint(0, 0)).x()
        x = max(0, min(center - width // 2, self.width() - width))
        self.box.setGeometry(x, (self.height() - self.box.sizeHint().height()) // 2, width, self.box.sizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place()

    def moveEvent(self, event):
        super().moveEvent(event)
        self.place()


def _label(text: str) -> str:
    """Menu text without mnemonics or a tab-separated key hint; a literal "&&" stays "&"."""
    return text.split("\t")[0].replace("&&", "\0").replace("&", "").replace("\0", "&")


def menu_entries(menubar: QtWidgets.QMenuBar | QtWidgets.QMenu):
    """All enabled actions under a menu bar (or one menu: its submenus are the paths) as (label,
    'File › ...' and the shortcut, callable). Steps the menus grey out with a reason (Insert ›
    Step, or every action of a single step menu) are listed too, with an :class:`Unavailable`
    callable, so the palette shows them greyed with the reason instead of leaving them out."""
    out = []
    steps_only = isinstance(menubar, QtWidgets.QMenu)

    def walk(menu, path):
        for act in menu.actions():
            if act.menu():
                walk(act.menu(), path + [_label(act.text())])
            elif act.text() and not act.isSeparator() and not act.isEnabled():
                reason = act.toolTip()
                where = " › ".join(path)
                if reason and reason != _label(act.text()) and (steps_only or where.startswith(STEP_PATHS)):
                    out.append((_label(act.text()), where, Unavailable(reason)))
            elif act.text() and not act.isSeparator() and act.isEnabled():
                where = " › ".join(path)
                if not act.shortcut().isEmpty():   # shown after the menu path, as the platform writes it
                    where += "   " + act.shortcut().toString(QtGui.QKeySequence.NativeText)
                out.append((_label(act.text()), where, act.trigger))

    if isinstance(menubar, QtWidgets.QMenu):
        walk(menubar, [])
        return out
    for act in menubar.actions():
        if act.menu():
            walk(act.menu(), [_label(act.text())])
    return out
