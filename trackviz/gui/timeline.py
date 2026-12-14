"""Timeline scrubber: a QSlider that shows labeled frames as colored ticks."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from trackviz.gui import theme

_TRACK_H = 6
_TICK_H = 14


class TimelineSlider(QtWidgets.QSlider):
    """Horizontal frame slider with label markers and a playhead.

    Click or drag anywhere on the track to jump there.  Hovering shows the frame
    under the cursor (and its label, if any) as a tooltip.
    """

    def __init__(self, parent=None):
        super().__init__(QtCore.Qt.Horizontal, parent)
        self.setMinimumHeight(30)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self._markers: List[Tuple[int, QtGui.QColor]] = []
        self._marker_frames: Dict[int, QtGui.QColor] = {}
        self._describe: Optional[Callable[[int], str]] = None
        self._hover_x: Optional[float] = None
        self._dragging = False

    # ------------------------------------------------------------------
    def set_markers(self, markers: List[Tuple[int, QtGui.QColor]],
                    describe: Optional[Callable[[int], str]] = None) -> None:
        """*markers* are (frame, color); *describe* names a frame for the hover tooltip."""
        self._markers = sorted(markers, key=lambda m: m[0])
        self._marker_frames = dict(self._markers)
        self._describe = describe
        self.update()

    # ------------------------------------------------------------------
    def _track_rect(self) -> QtCore.QRectF:
        m = 8.0
        return QtCore.QRectF(m, (self.height() - _TRACK_H) / 2, max(1.0, self.width() - 2 * m), _TRACK_H)

    def _x_for(self, value: int) -> float:
        t = self._track_rect()
        span = max(1, self.maximum() - self.minimum())
        return t.left() + (value - self.minimum()) / span * t.width()

    def _value_at(self, x: float) -> int:
        t = self._track_rect()
        frac = 0.0 if t.width() <= 0 else (x - t.left()) / t.width()
        frac = max(0.0, min(1.0, frac))
        return int(round(self.minimum() + frac * (self.maximum() - self.minimum())))

    # ------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        t = self._track_rect()
        enabled = self.isEnabled() and self.maximum() > self.minimum()

        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(theme.RAISED))
        p.drawRoundedRect(t, _TRACK_H / 2, _TRACK_H / 2)
        if not enabled:
            p.end()
            return

        head_x = self._x_for(self.value())
        played = QtCore.QRectF(t.left(), t.top(), head_x - t.left(), t.height())
        p.setBrush(QtGui.QColor(theme.BORDER_STRONG))
        p.drawRoundedRect(played, _TRACK_H / 2, _TRACK_H / 2)

        # Label ticks.  Neighbors closer than 1px collapse into one, so very
        # long videos stay legible; the later label wins.
        tick_top = (self.height() - _TICK_H) / 2
        last_px = None
        for frame, color in self._markers:
            x = round(self._x_for(frame))
            if x == last_px:
                continue
            last_px = x
            p.fillRect(QtCore.QRectF(x - 1, tick_top, 2, _TICK_H), color)

        if self._hover_x is not None and not self._dragging:
            p.fillRect(QtCore.QRectF(self._hover_x - 0.5, t.top() - 4, 1, t.height() + 8),
                       QtGui.QColor(theme.TEXT_3))

        # Playhead: a thin bar with a knob, ringed in the panel color so it
        # separates from ticks underneath.
        ring = QtGui.QColor(theme.PANEL)
        p.setPen(QtGui.QPen(ring, 2))
        p.setBrush(QtGui.QColor(theme.PLAYHEAD))
        p.drawRoundedRect(QtCore.QRectF(head_x - 1.5, 3, 3, self.height() - 6), 1.5, 1.5)
        p.drawEllipse(QtCore.QPointF(head_x, self.height() / 2), 5.5, 5.5)
        p.end()

    # ------------------------------------------------------------------
    def _pos_x(self, event) -> float:
        return event.position().x() if hasattr(event, "position") else float(event.pos().x())

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.LeftButton or not self.isEnabled():
            return super().mousePressEvent(event)
        self._dragging = True
        self.setSliderDown(True)
        self.setValue(self._value_at(self._pos_x(event)))
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        x = self._pos_x(event)
        if self._dragging:
            self.setValue(self._value_at(x))
        else:
            self._hover_x = x
            self._show_hover_tip(event, self._value_at(x))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging:
            self._dragging = False
            self.setSliderDown(False)
        event.accept()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hover_x = None
        QtWidgets.QToolTip.hideText()
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        steps = event.angleDelta().y() // 120 or (1 if event.angleDelta().y() > 0 else -1)
        if event.angleDelta().y():
            self.setValue(self.value() - steps)
        event.accept()

    def _show_hover_tip(self, event, value: int) -> None:
        if self.maximum() <= self.minimum():
            return
        # Snap to a nearby label tick (within 3 px) so labels are easy to inspect.
        x = self._x_for(value)
        best = None
        for frame, _ in self._markers:
            d = abs(self._x_for(frame) - x)
            if d <= 3 and (best is None or d < best[0]):
                best = (d, frame)
        frame = best[1] if best else value
        text = f"Frame {frame}"
        if self._describe is not None and frame in self._marker_frames:
            desc = self._describe(frame)
            if desc:
                text += f"  ·  {desc}"
        gp = event.globalPosition().toPoint() if hasattr(event, "globalPosition") else event.globalPos()
        QtWidgets.QToolTip.showText(gp + QtCore.QPoint(0, -36), text, self)
