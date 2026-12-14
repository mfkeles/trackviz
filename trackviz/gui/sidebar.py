"""Sidebar widgets: the class palette and the annotation list."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from trackviz.gui import theme

_ROLE_ENTRY = QtCore.Qt.UserRole + 1


@dataclass
class ClassEntry:
    hotkey: str                       # "0".."9" or "–"
    name: str
    color: Optional[QtGui.QColor]     # None → class has no own color (default mode)
    count: int = 0


@dataclass
class AnnotationEntry:
    frame: int
    name: str
    color: Optional[QtGui.QColor]
    tag: str = ""                     # "✓" corrected · "□" predicted box · ""
    tag_color: Optional[QtGui.QColor] = None


def _paint_swatch(p: QtGui.QPainter, center: QtCore.QPointF, color: Optional[QtGui.QColor]) -> None:
    """Class-color chip; nothing when the entry isn't drawn in its own color."""
    if color is None:
        return
    r = QtCore.QRectF(0, 0, 10, 10)
    r.moveCenter(center)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(color)
    p.drawRoundedRect(r, 2.5, 2.5)


# ---------------------------------------------------------------------------
# Class palette
# ---------------------------------------------------------------------------

class _ClassDelegate(QtWidgets.QStyledItemDelegate):
    ROW_H = 28

    def sizeHint(self, option, index) -> QtCore.QSize:
        return QtCore.QSize(option.rect.width(), self.ROW_H)

    def paint(self, p: QtGui.QPainter, option, index) -> None:
        entry: ClassEntry = index.data(_ROLE_ENTRY)
        if entry is None:
            return
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(option.rect).adjusted(0, 1, 0, -1)
        selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.State_MouseOver)
        if selected or hovered:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(theme.HOVER if selected else theme.RAISED))
            p.drawRoundedRect(r, 5, 5)
        if selected:
            bar = QtGui.QColor(entry.color) if entry.color is not None else QtGui.QColor(theme.ACCENT)
            p.setBrush(bar)
            p.drawRoundedRect(QtCore.QRectF(r.left(), r.top() + 5, 3, r.height() - 10), 1.5, 1.5)

        # keycap
        cap = QtCore.QRectF(r.left() + 10, r.center().y() - 9, 18, 18)
        p.setPen(QtGui.QPen(QtGui.QColor(theme.BORDER_STRONG), 1))
        p.setBrush(QtGui.QColor(theme.CANVAS if selected else theme.PANEL))
        p.drawRoundedRect(cap, 4, 4)
        p.setFont(theme.mono_font(-2))
        p.setPen(QtGui.QColor(theme.TEXT if selected else theme.TEXT_2))
        p.drawText(cap, QtCore.Qt.AlignCenter, entry.hotkey)

        name_x = cap.right() + 10
        if entry.color is not None:
            _paint_swatch(p, QtCore.QPointF(cap.right() + 14, r.center().y()), entry.color)
            name_x = cap.right() + 26

        dim = entry.count == 0 and not selected
        count_w = 40.0
        name_r = QtCore.QRectF(name_x, r.top(), r.right() - name_x - count_w - 8, r.height())
        p.setFont(theme.ui_font(0, QtGui.QFont.DemiBold if selected else QtGui.QFont.Normal))
        p.setPen(QtGui.QColor(theme.TEXT_3 if dim else theme.TEXT))
        fm = QtGui.QFontMetricsF(p.font())
        p.drawText(name_r, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                   fm.elidedText(entry.name, QtCore.Qt.ElideRight, name_r.width()))

        p.setFont(theme.mono_font(-1))
        p.setPen(QtGui.QColor(theme.TEXT_DISABLED if entry.count == 0 else theme.TEXT_2))
        p.drawText(QtCore.QRectF(r.right() - count_w - 8, r.top(), count_w, r.height()),
                   QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight, str(entry.count))
        p.restore()


class ClassPalette(QtWidgets.QWidget):
    """Selectable list of classes with hotkey, color and label count.

    Exposes the subset of the QComboBox API the window relies on
    (``currentIndex``, ``setCurrentIndex``, ``count``, ``itemText``,
    ``currentIndexChanged``), so it is a drop-in for the old class dropdown.
    """

    currentIndexChanged = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._list = QtWidgets.QListWidget()
        self._list.setItemDelegate(_ClassDelegate(self._list))
        self._list.setFocusPolicy(QtCore.Qt.NoFocus)
        self._list.setMouseTracking(True)
        self._list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self._list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self._list.currentRowChanged.connect(self._on_row_changed)
        lay.addWidget(self._list)
        self._texts: List[str] = []
        self._entries: List[ClassEntry] = []

    # QComboBox-compatible surface -------------------------------------
    def count(self) -> int:
        return self._list.count()

    def currentIndex(self) -> int:
        return self._list.currentRow()

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < self._list.count():
            self._list.setCurrentRow(idx)

    def itemText(self, idx: int) -> str:
        return self._texts[idx] if 0 <= idx < len(self._texts) else ""

    def currentText(self) -> str:
        return self.itemText(self.currentIndex())

    # Palette API ------------------------------------------------------
    def set_classes(self, entries: List[ClassEntry], texts: List[str]) -> None:
        """Replace the classes; *texts* are the combobox-style item texts ("0: Name")."""
        self._entries = list(entries)
        self._texts = list(texts)
        self._list.blockSignals(True)
        self._list.clear()
        for e in self._entries:
            item = QtWidgets.QListWidgetItem()
            item.setData(_ROLE_ENTRY, e)
            item.setToolTip(f"{e.name} — press {e.hotkey}" if e.hotkey != "–" else e.name)
            self._list.addItem(item)
        if self._entries:
            self._list.setCurrentRow(0)   # like the old dropdown: a new class set starts at its first class
        self._list.blockSignals(False)
        self._fit_height()

    def set_counts(self, counts: List[int]) -> None:
        for i, n in enumerate(counts):
            item = self._list.item(i)
            if item is None:
                continue
            e: ClassEntry = item.data(_ROLE_ENTRY)
            if e.count != n:
                # A fresh object, so the model sees a change and repaints the row.
                self._entries[i] = replace(e, count=n)
                item.setData(_ROLE_ENTRY, self._entries[i])

    def color_at(self, idx: int) -> Optional[QtGui.QColor]:
        return self._entries[idx].color if 0 <= idx < len(self._entries) else None

    def _fit_height(self) -> None:
        # Show up to 10 rows without scrolling; longer lists scroll.
        rows = min(max(1, self._list.count()), 10)
        self._list.setFixedHeight(rows * _ClassDelegate.ROW_H + 4)

    def _on_row_changed(self, row: int) -> None:
        self.currentIndexChanged.emit(row)


# ---------------------------------------------------------------------------
# Annotation list
# ---------------------------------------------------------------------------

class _AnnotationDelegate(QtWidgets.QStyledItemDelegate):
    ROW_H = 26

    def sizeHint(self, option, index) -> QtCore.QSize:
        return QtCore.QSize(option.rect.width(), self.ROW_H)

    def paint(self, p: QtGui.QPainter, option, index) -> None:
        entry: AnnotationEntry = index.data(_ROLE_ENTRY)
        if entry is None:
            return
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(option.rect).adjusted(0, 1, 0, -1)
        selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.State_MouseOver)
        current = bool(index.data(QtCore.Qt.UserRole + 2))
        if selected or hovered or current:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(theme.HOVER if selected else theme.RAISED))
            p.drawRoundedRect(r, 5, 5)

        frame_w = 46.0
        p.setFont(theme.mono_font(-1))
        p.setPen(QtGui.QColor(theme.TEXT if current else theme.TEXT_2))
        p.drawText(QtCore.QRectF(r.left() + 6, r.top(), frame_w, r.height()),
                   QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight, str(entry.frame))

        _paint_swatch(p, QtCore.QPointF(r.left() + frame_w + 18, r.center().y()), entry.color)

        tag_w = 18.0 if entry.tag else 0.0
        name_r = QtCore.QRectF(r.left() + frame_w + 30, r.top(),
                               r.width() - frame_w - 30 - tag_w - 8, r.height())
        p.setFont(theme.ui_font(0))
        p.setPen(QtGui.QColor(theme.TEXT))
        fm = QtGui.QFontMetricsF(p.font())
        p.drawText(name_r, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                   fm.elidedText(entry.name, QtCore.Qt.ElideRight, name_r.width()))
        if entry.tag:
            p.setPen(entry.tag_color or QtGui.QColor(theme.TEXT_3))
            p.drawText(QtCore.QRectF(r.right() - tag_w - 6, r.top(), tag_w, r.height()),
                       QtCore.Qt.AlignVCenter | QtCore.Qt.AlignCenter, entry.tag)
        p.restore()


class AnnotationList(QtWidgets.QListWidget):
    """One row per annotated frame; the frame number is stored on each item."""

    frame_activated = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setItemDelegate(_AnnotationDelegate(self))
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setMouseTracking(True)
        self.setUniformItemSizes(True)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._rows: dict = {}
        self._current: Optional[int] = None
        self.itemClicked.connect(self._activate)
        self.itemDoubleClicked.connect(self._activate)

    def set_entries(self, entries: List[AnnotationEntry]) -> None:
        selected = self.selected_frame()
        self.blockSignals(True)
        self.clear()
        self._rows = {}
        for e in entries:
            item = QtWidgets.QListWidgetItem()
            item.setData(_ROLE_ENTRY, e)
            item.setData(QtCore.Qt.UserRole, e.frame)
            item.setToolTip(f"Frame {e.frame} — {e.name}")
            self.addItem(item)
            self._rows[e.frame] = item
        if selected in self._rows:
            self.setCurrentItem(self._rows[selected])
        self.blockSignals(False)
        self.set_current_frame(self._current, scroll=False)

    def set_current_frame(self, frame: Optional[int], scroll: bool = True) -> None:
        """Highlight the row of the frame being viewed (if annotated)."""
        if self._current in self._rows:
            self._rows[self._current].setData(QtCore.Qt.UserRole + 2, False)
        self._current = frame
        item = self._rows.get(frame)
        if item is not None:
            item.setData(QtCore.Qt.UserRole + 2, True)
            if scroll:
                self.scrollToItem(item, QtWidgets.QAbstractItemView.EnsureVisible)

    def selected_frame(self) -> Optional[int]:
        item = self.currentItem()
        return int(item.data(QtCore.Qt.UserRole)) if item is not None else None

    def _activate(self, item: QtWidgets.QListWidgetItem) -> None:
        self.frame_activated.emit(int(item.data(QtCore.Qt.UserRole)))
