"""Video canvas: frame display, crisp overlays, and bbox editing."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from trackviz.gui import theme
from trackviz.io.predictions import Detection
from trackviz.render.overlay import LabelRect, OverlayStyle, label_text, place_label_top

_HANDLE_RADIUS = 7  # hit radius around a handle, px in widget space
_HANDLE_DRAW = 4    # half-size of the drawn square handle

_HANDLE_CURSORS = {
    "TL": QtCore.Qt.SizeFDiagCursor, "BR": QtCore.Qt.SizeFDiagCursor,
    "TR": QtCore.Qt.SizeBDiagCursor, "BL": QtCore.Qt.SizeBDiagCursor,
    "TC": QtCore.Qt.SizeVerCursor, "BC": QtCore.Qt.SizeVerCursor,
    "ML": QtCore.Qt.SizeHorCursor, "MR": QtCore.Qt.SizeHorCursor,
}


@dataclass
class OverlaySpec:
    """What to draw on top of the frame (all boxes in image coordinates)."""
    predictions: List[Detection] = field(default_factory=list)
    pred_style: OverlayStyle = field(default_factory=OverlayStyle)
    pred_color: Tuple[int, int, int] = (0, 255, 0)          # BGR
    annotation: Optional[Tuple[Detection, OverlayStyle, Tuple[int, int, int]]] = None


class InteractiveImageWidget(QtWidgets.QLabel):
    """QLabel that shows the current frame, draws overlays, and edits boxes.

    The frame is set as a (HiDPI-aware) scaled pixmap; prediction and
    annotation boxes, the pending selection and the rubber band are painted on
    top in widget space, so text stays sharp at any zoom.
    """

    # Emitted when the user finishes drawing a new box (image-space coords).
    box_drawn = QtCore.Signal(list)  # [x1, y1, x2, y2]

    # Emitted when the user selects an existing box.
    # kind = 'det' | 'corr', idx = index into the respective list
    box_selected = QtCore.Signal(str, int)

    # Emitted when edit mode changes
    edit_mode_changed = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(self.backgroundRole(), QtGui.QColor(theme.CANVAS))
        self.setPalette(pal)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMouseTracking(True)

        self._edit_mode = False
        self._placeholder: Optional[Tuple[str, str]] = None   # (title, subtitle)
        self._overlays = OverlaySpec()
        self._pending_color = QtGui.QColor(0, 200, 255)
        self._orig_qimage: Optional[QtGui.QImage] = None

        # Current-frame data (image-space coordinates)
        self._img_w: int = 1
        self._img_h: int = 1
        self._detections: List[Detection] = []
        self._corrections: List[dict] = []  # [{bbox:[x1,y1,x2,y2], cls:int}]

        # Selection / drag state
        self._selected: Optional[Tuple[str, int]] = None  # ('det'|'corr', idx)
        self._drag_op: Optional[str] = None  # 'move' | 'resize_TL' | ... | None
        self._drag_anchor_img: Optional[QtCore.QPointF] = None  # img-space mouse pos at drag start
        self._drag_bbox_start: Optional[List[float]] = None  # [x1,y1,x2,y2] at drag start

        # New-box drawing state
        self._drawing = False
        self._draw_start_img: Optional[QtCore.QPointF] = None
        self._draw_current_img: Optional[QtCore.QPointF] = None

        # The "pending" bbox that was drawn/selected but not yet saved
        self._pending_bbox: Optional[List[float]] = None  # image coords
        self._pending_kind: Optional[str] = None  # 'new' | 'det' | 'corr'
        self._pending_idx: Optional[int] = None   # only for 'corr'

    # ------------------------------------------------------------------
    # Public API called by TrackVizWindow
    # ------------------------------------------------------------------

    def set_edit_mode(self, enabled: bool) -> None:
        self._edit_mode = enabled
        if not enabled:
            self._reset_interaction()
        self.setCursor(QtCore.Qt.CrossCursor if enabled else QtCore.Qt.ArrowCursor)
        self.edit_mode_changed.emit(enabled)
        self.update()

    def set_placeholder(self, title: Optional[str], subtitle: str = "") -> None:
        """Show a centered message instead of a frame (``None`` clears it)."""
        self._placeholder = (title, subtitle) if title else None
        self.update()

    def set_pending_color(self, color: QtGui.QColor) -> None:
        """Color of the pending (unsaved) box — the color it will be saved with."""
        self._pending_color = QtGui.QColor(color)
        self.update()

    def set_frame_data(
        self,
        qimg: QtGui.QImage,
        img_w: int,
        img_h: int,
        detections: List[Detection],
        corrections: List[dict],
        overlays: Optional[OverlaySpec] = None,
    ) -> None:
        """Called each time the frame changes."""
        self._img_w = img_w
        self._img_h = img_h
        self._orig_qimage = qimg  # keep original for re-scaling on resize
        self._detections = detections
        self._corrections = corrections
        self._overlays = overlays or OverlaySpec()
        self._reset_interaction()
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        """Scale the stored image to fit the label (aspect-ratio preserved) and set it."""
        if self._orig_qimage is None:
            return
        lw, lh = self.width(), self.height()
        if lw <= 0 or lh <= 0:
            return
        dpr = self.devicePixelRatioF() or 1.0
        pix = QtGui.QPixmap.fromImage(self._orig_qimage).scaled(
            int(lw * dpr), int(lh * dpr), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        pix.setDevicePixelRatio(dpr)
        self.setPixmap(pix)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def get_pending(self) -> Tuple[Optional[List[float]], Optional[str], Optional[int]]:
        """Return (bbox_xyxy, kind, idx) of the pending (not-yet-saved) selection."""
        return self._pending_bbox, self._pending_kind, self._pending_idx

    def clear_pending(self) -> None:
        self._pending_bbox = None
        self._pending_kind = None
        self._pending_idx = None
        self._selected = None
        self.update()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key_Escape:
            self.clear_pending()
            event.accept()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _get_pixmap_rect(self) -> QtCore.QRect:
        """Return the rect occupied by the (already-scaled) pixmap inside the label."""
        pix = self.pixmap()
        if pix is None or pix.isNull():
            return QtCore.QRect(0, 0, self.width(), self.height())
        dpr = pix.devicePixelRatio() or 1.0
        pw, ph = int(round(pix.width() / dpr)), int(round(pix.height() / dpr))
        lw, lh = self.width(), self.height()
        ox = (lw - pw) // 2
        oy = (lh - ph) // 2
        return QtCore.QRect(ox, oy, pw, ph)

    def _to_img(self, pt: QtCore.QPointF) -> QtCore.QPointF:
        """Convert label-space point to image-space point."""
        r = self._get_pixmap_rect()
        if r.width() == 0 or r.height() == 0:
            return pt
        sx = self._img_w / r.width()
        sy = self._img_h / r.height()
        return QtCore.QPointF((pt.x() - r.x()) * sx, (pt.y() - r.y()) * sy)

    def _to_label(self, pt: QtCore.QPointF) -> QtCore.QPointF:
        """Convert image-space point to label-space point."""
        r = self._get_pixmap_rect()
        if self._img_w == 0 or self._img_h == 0:
            return pt
        sx = r.width() / self._img_w
        sy = r.height() / self._img_h
        return QtCore.QPointF(r.x() + pt.x() * sx, r.y() + pt.y() * sy)

    def _bbox_to_label(self, bbox: List[float]) -> QtCore.QRectF:
        tl = self._to_label(QtCore.QPointF(bbox[0], bbox[1]))
        br = self._to_label(QtCore.QPointF(bbox[2], bbox[3]))
        return QtCore.QRectF(tl, br)

    # ------------------------------------------------------------------
    # Handle positions (8 handles: 4 corners + 4 edge midpoints)
    # ------------------------------------------------------------------

    @staticmethod
    def _handle_positions(rect: QtCore.QRectF) -> Dict[str, QtCore.QPointF]:
        cx = (rect.left() + rect.right()) / 2
        cy = (rect.top() + rect.bottom()) / 2
        return {
            "TL": QtCore.QPointF(rect.left(), rect.top()),
            "TC": QtCore.QPointF(cx, rect.top()),
            "TR": QtCore.QPointF(rect.right(), rect.top()),
            "ML": QtCore.QPointF(rect.left(), cy),
            "MR": QtCore.QPointF(rect.right(), cy),
            "BL": QtCore.QPointF(rect.left(), rect.bottom()),
            "BC": QtCore.QPointF(cx, rect.bottom()),
            "BR": QtCore.QPointF(rect.right(), rect.bottom()),
        }

    def _hit_handle(self, pos: QtCore.QPointF, rect: QtCore.QRectF) -> Optional[str]:
        for name, hpt in self._handle_positions(rect).items():
            dx = pos.x() - hpt.x()
            dy = pos.y() - hpt.y()
            if dx * dx + dy * dy <= _HANDLE_RADIUS ** 2:
                return name
        return None

    # ------------------------------------------------------------------
    # Hit testing on detections
    # ------------------------------------------------------------------

    def _hit_test(self, pos_label: QtCore.QPointF):
        """Return (kind, idx, handle_name|None) of the topmost hit, or None.

        The pending box is checked first because it may have been dragged away
        from its original stored position — we must use its current visual location.
        """
        if self._pending_bbox and len(self._pending_bbox) == 4:
            b = self._pending_bbox
            rx1, ry1 = min(b[0], b[2]), min(b[1], b[3])
            rx2, ry2 = max(b[0], b[2]), max(b[1], b[3])
            r = self._bbox_to_label([rx1, ry1, rx2, ry2])
            h = self._hit_handle(pos_label, r)
            if h:
                return self._pending_kind, self._pending_idx, h
            if r.contains(pos_label):
                return self._pending_kind, self._pending_idx, None

        # Corrections visually sit on top of original detections
        for i, corr in reversed(list(enumerate(self._corrections))):
            r = self._bbox_to_label(corr["bbox"])
            h = self._hit_handle(pos_label, r)
            if h:
                return "corr", i, h
            if r.contains(pos_label):
                return "corr", i, None
        for i, det in reversed(list(enumerate(self._detections))):
            r = self._bbox_to_label(
                [det.bbox_xyxy[0], det.bbox_xyxy[1], det.bbox_xyxy[2], det.bbox_xyxy[3]]
            )
            h = self._hit_handle(pos_label, r)
            if h:
                return "det", i, h
            if r.contains(pos_label):
                return "det", i, None
        return None

    def _get_bbox(self, kind: str, idx: int) -> List[float]:
        if kind == "corr":
            return list(self._corrections[idx]["bbox"])
        det = self._detections[idx]
        return [det.bbox_xyxy[0], det.bbox_xyxy[1], det.bbox_xyxy[2], det.bbox_xyxy[3]]

    def _get_cls(self, kind: str, idx: int) -> Optional[int]:
        if kind == "corr":
            return self._corrections[idx].get("cls")
        return self._detections[idx].cls

    # ------------------------------------------------------------------
    # Mouse events
    # ------------------------------------------------------------------

    @staticmethod
    def _event_pos(event: QtGui.QMouseEvent) -> QtCore.QPointF:
        return event.position() if hasattr(event, "position") else QtCore.QPointF(event.pos())

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._edit_mode:
            super().mousePressEvent(event)
            return
        pos = self._event_pos(event)
        hit = self._hit_test(pos)
        if hit:
            kind, idx, handle = hit
            self._selected = (kind, idx)
            self._drag_anchor_img = self._to_img(pos)
            self._drag_op = f"resize_{handle}" if handle else "move"
            self._drawing = False

            # If the hit landed on the already-pending item, use its current
            # (possibly dragged) position as the drag start, not the stale
            # stored coords — this is what allows multiple adjustments in a row.
            if (
                self._pending_bbox is not None
                and kind == self._pending_kind
                and idx == self._pending_idx
            ):
                self._drag_bbox_start = list(self._pending_bbox)
            else:
                self._drag_bbox_start = self._get_bbox(kind, idx)
                self._pending_bbox = list(self._drag_bbox_start)
                self._pending_kind = kind
                self._pending_idx = idx if kind == "corr" else None
                # Only notify the parent for a genuinely new selection
                if kind in ("det", "corr"):
                    self.box_selected.emit(kind, idx)
        else:
            # Start drawing a new box
            self._selected = None
            self._pending_bbox = None
            self._pending_kind = None
            self._pending_idx = None
            self._drag_op = None
            self._drawing = True
            self._draw_start_img = self._to_img(pos)
            self._draw_current_img = self._draw_start_img
        self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._edit_mode:
            super().mouseMoveEvent(event)
            return
        pos = self._event_pos(event)
        img_pos = self._to_img(pos)

        if self._drawing and self._draw_start_img is not None:
            self._draw_current_img = img_pos
            self.update()
            return

        if self._drag_op and self._drag_anchor_img and self._drag_bbox_start:
            dx = img_pos.x() - self._drag_anchor_img.x()
            dy = img_pos.y() - self._drag_anchor_img.y()
            b = list(self._drag_bbox_start)
            op = self._drag_op

            if op == "move":
                w = b[2] - b[0]
                h = b[3] - b[1]
                nx1 = b[0] + dx
                ny1 = b[1] + dy
                b = [nx1, ny1, nx1 + w, ny1 + h]
            else:
                handle = op.replace("resize_", "")
                if "L" in handle:
                    b[0] = b[0] + dx
                if "R" in handle:
                    b[2] = b[2] + dx
                if "T" in handle:
                    b[1] = b[1] + dy
                if "B" in handle:
                    b[3] = b[3] + dy

            # Clamp to image bounds
            b[0] = max(0.0, min(float(self._img_w - 1), b[0]))
            b[1] = max(0.0, min(float(self._img_h - 1), b[1]))
            b[2] = max(0.0, min(float(self._img_w - 1), b[2]))
            b[3] = max(0.0, min(float(self._img_h - 1), b[3]))
            self._pending_bbox = b
            self.update()
            return

        # Hover: hint what a press would do.
        hit = self._hit_test(pos)
        if hit is None:
            self.setCursor(QtCore.Qt.CrossCursor)
        elif hit[2]:
            self.setCursor(_HANDLE_CURSORS.get(hit[2], QtCore.Qt.CrossCursor))
        else:
            self.setCursor(QtCore.Qt.SizeAllCursor)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._edit_mode:
            super().mouseReleaseEvent(event)
            return
        img_pos = self._to_img(self._event_pos(event))

        if self._drawing:
            self._drawing = False
            if self._draw_start_img:
                x1 = min(self._draw_start_img.x(), img_pos.x())
                y1 = min(self._draw_start_img.y(), img_pos.y())
                x2 = max(self._draw_start_img.x(), img_pos.x())
                y2 = max(self._draw_start_img.y(), img_pos.y())
                x1 = max(0.0, min(float(self._img_w - 1), x1))
                y1 = max(0.0, min(float(self._img_h - 1), y1))
                x2 = max(0.0, min(float(self._img_w - 1), x2))
                y2 = max(0.0, min(float(self._img_h - 1), y2))
                if x2 - x1 > 4 and y2 - y1 > 4:
                    self._pending_bbox = [x1, y1, x2, y2]
                    self._pending_kind = "new"
                    self._pending_idx = None
                    self.box_drawn.emit(self._pending_bbox)
            self._draw_start_img = None
            self._draw_current_img = None
            self.update()
            return

        self._drag_op = None
        self._drag_anchor_img = None
        self._drag_bbox_start = None
        self.update()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if self._placeholder is not None:
            self._paint_placeholder()
            return
        super().paintEvent(event)  # draws the pixmap

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._paint_overlays(painter)
        if self._edit_mode:
            self._paint_edit_layer(painter)
        painter.end()

    def _paint_placeholder(self) -> None:
        title, subtitle = self._placeholder
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor(theme.CANVAS))

        card = QtCore.QRectF(0, 0, min(420.0, self.width() - 48.0), 180.0)
        card.moveCenter(QtCore.QRectF(self.rect()).center())
        pen = QtGui.QPen(QtGui.QColor(theme.BORDER_STRONG), 1.2, QtCore.Qt.DashLine)
        pen.setDashPattern([4, 4])
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRoundedRect(card, 12, 12)

        ico = theme.icon("drop", theme.TEXT_3)
        ico.paint(painter, QtCore.QRect(int(card.center().x()) - 14, int(card.top()) + 34, 28, 28))

        painter.setPen(QtGui.QColor(theme.TEXT))
        painter.setFont(theme.ui_font(2, QtGui.QFont.DemiBold))
        painter.drawText(QtCore.QRectF(card.left(), card.top() + 76, card.width(), 26),
                         QtCore.Qt.AlignCenter, title)
        if subtitle:
            painter.setPen(QtGui.QColor(theme.TEXT_3))
            painter.setFont(theme.ui_font(-1))
            painter.drawText(QtCore.QRectF(card.left() + 16, card.top() + 104, card.width() - 32, 44),
                             QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap,
                             subtitle)
        painter.end()

    def _paint_overlays(self, painter: QtGui.QPainter) -> None:
        spec = self._overlays
        r = self._get_pixmap_rect()
        placed: List[LabelRect] = []
        font = theme.ui_font(-1, QtGui.QFont.DemiBold)
        painter.setFont(font)
        fm = QtGui.QFontMetricsF(font)
        if spec.predictions:
            color = theme.qcolor(spec.pred_color)
            for det in spec.predictions:
                self._paint_box(painter, det, spec.pred_style, color, r, placed, fm)
        if spec.annotation is not None:
            det, style, bgr = spec.annotation
            self._paint_box(painter, det, style, theme.qcolor(bgr), r, placed, fm)

    def _paint_box(self, painter: QtGui.QPainter, det: Detection, style: OverlayStyle,
                   color: QtGui.QColor, r: QtCore.QRect, placed: List[LabelRect],
                   fm: QtGui.QFontMetricsF) -> None:
        b = det.bbox_xyxy
        x1, x2 = sorted((float(b[0]), float(b[2])))
        y1, y2 = sorted((float(b[1]), float(b[3])))
        x1 = max(0.0, min(self._img_w - 1.0, x1)); x2 = max(0.0, min(self._img_w - 1.0, x2))
        y1 = max(0.0, min(self._img_h - 1.0, y1)); y2 = max(0.0, min(self._img_h - 1.0, y2))
        if x2 <= x1 or y2 <= y1:
            return
        rect = self._bbox_to_label([x1, y1, x2, y2])
        pen = QtGui.QPen(color, max(1.0, float(style.box_thickness)))
        pen.setJoinStyle(QtCore.Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(rect)

        text = label_text(det, style)
        if not text:
            return
        pad_x, pad_y = 5.0, 2.0
        w = fm.horizontalAdvance(text) + 2 * pad_x
        h = fm.height() + 2 * pad_y
        lx = rect.left() - pen.widthF() / 2
        # Work relative to the frame's top edge so the label stays on-screen.
        top = place_label_top(
            top_above=rect.top() - r.y() - h - 1, top_inside=rect.top() - r.y() + 2,
            height=h, x1=lx, x2=lx + w, placed=placed, img_h=r.height(),
        )
        placed.append((lx, top, lx + w, top + h))
        chip = QtCore.QRectF(lx, r.y() + top, w, h)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(chip, 3, 3)
        painter.setPen(theme.text_on(color))
        painter.drawText(chip, QtCore.Qt.AlignCenter, text)

    def _paint_edit_layer(self, painter: QtGui.QPainter) -> None:
        # Thin accent frame + badge so edit mode is unmistakable.
        r = QtCore.QRectF(self._get_pixmap_rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        accent = QtGui.QColor(theme.ACCENT)
        painter.setPen(QtGui.QPen(accent, 1))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(r)
        badge_font = theme.ui_font(-3, QtGui.QFont.Bold)
        badge_font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.0)
        painter.setFont(badge_font)
        fm = QtGui.QFontMetricsF(badge_font)
        bw = fm.horizontalAdvance("EDIT") + 14
        badge = QtCore.QRectF(r.right() - bw - 8, r.top() + 8, bw, fm.height() + 6)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(badge, 3, 3)
        painter.setPen(QtGui.QColor(theme.ON_ACCENT))
        painter.drawText(badge, QtCore.Qt.AlignCenter, "EDIT")

        color = self._pending_color
        if self._pending_bbox and len(self._pending_bbox) == 4:
            b = self._pending_bbox
            rx1, ry1 = min(b[0], b[2]), min(b[1], b[3])
            rx2, ry2 = max(b[0], b[2]), max(b[1], b[3])
            rect = self._bbox_to_label([rx1, ry1, rx2, ry2])
            fill = QtGui.QColor(color)
            fill.setAlpha(28)
            painter.setBrush(fill)
            pen = QtGui.QPen(color, 2, QtCore.Qt.DashLine)
            pen.setDashPattern([4, 3])
            painter.setPen(pen)
            painter.drawRect(rect)
            painter.setPen(QtGui.QPen(QtGui.QColor(theme.CANVAS), 1.5))
            painter.setBrush(QtGui.QColor("#FFFFFF"))
            for hpt in self._handle_positions(rect).values():
                painter.drawRect(QtCore.QRectF(hpt.x() - _HANDLE_DRAW, hpt.y() - _HANDLE_DRAW,
                                               2 * _HANDLE_DRAW, 2 * _HANDLE_DRAW))

        if self._drawing and self._draw_start_img and self._draw_current_img:
            tl = self._to_label(self._draw_start_img)
            br = self._to_label(self._draw_current_img)
            rect = QtCore.QRectF(tl, br).normalized()
            fill = QtGui.QColor(color)
            fill.setAlpha(20)
            painter.setBrush(fill)
            pen = QtGui.QPen(color, 1.2, QtCore.Qt.DashLine)
            pen.setDashPattern([3, 3])
            painter.setPen(pen)
            painter.drawRect(rect)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reset_interaction(self) -> None:
        self._selected = None
        self._drag_op = None
        self._drag_anchor_img = None
        self._drag_bbox_start = None
        self._drawing = False
        self._draw_start_img = None
        self._draw_current_img = None
        self._pending_bbox = None
        self._pending_kind = None
        self._pending_idx = None
