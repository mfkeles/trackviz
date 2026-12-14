from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from trackviz.io.auto import autoload_predictions
from trackviz.io.class_names import BEHAVIOR_NAMES, resolve_class_names
from trackviz.io.labels import (
    Label,
    LabelFile,
    LabelFileError,
    import_default_annotations,
    read_labels,
    write_labels,
)
from trackviz.io.predictions import Detection, Predictions
from trackviz.io.project import Project, ProjectError, load_project, write_project_template
from trackviz.render.overlay import OverlayStyle

from trackviz.gui import theme
from trackviz.gui.canvas import InteractiveImageWidget, OverlaySpec  # noqa: F401  (re-exported)
from trackviz.gui.sidebar import AnnotationEntry, AnnotationList, ClassEntry, ClassPalette
from trackviz.gui.timeline import TimelineSlider

# BGR colors
_COLOR_ORIGINAL = (0, 255, 0)    # green — model predictions
_COLOR_CORRECTION = (0, 200, 255)  # cyan  — user corrections

_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def _bgr_to_qimage(img_bgr: np.ndarray) -> QtGui.QImage:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    bytes_per_line = 3 * w
    return QtGui.QImage(img_rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888).copy()


# ---------------------------------------------------------------------------
# Video reader
# ---------------------------------------------------------------------------

class VideoReader:
    """Thin wrapper around cv2.VideoCapture with frame-count inference and caching."""

    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._last_idx = -1
        self._cache = {}

    def read_frame(self, idx: int) -> Optional[np.ndarray]:
        idx = int(idx)
        if idx < 0:
            return None
        if idx != self._last_idx + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if not ok:
            return None
        self._last_idx = idx
        return frame

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Viewer config
# ---------------------------------------------------------------------------

@dataclass
class ViewerConfig:
    start_paused: bool = True
    playback_fps: Optional[float] = None
    overlay_style: OverlayStyle = field(default_factory=OverlayStyle)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class TrackVizWindow(QtWidgets.QMainWindow):
    """Main application window.

    Two modes share one window:

    * Visualization / fine-tuning (default, ``project is None``): the built-in
      fly classes (:data:`BEHAVIOR_NAMES`); annotations saved to
      ``<video_stem>_annotations.json``.
    * Labeling (a :class:`Project` is open): the project's classes; labels
      saved by class key to ``<video_stem>_<project>_labels.json``.  Every
      label needs a box.

    Annotation model (single source of truth, both modes)
    -----------------------------------------------------
    _annotations: Dict[str, dict]
        key   = str(frame_index)
        value = {"cls": int, "bbox": [x1,y1,x2,y2], "corrected": bool}

    ``cls`` indexes the active class list (``self._class_names``).  In labeling
    mode it is translated to/from the project's stable class keys on load/save.

    * corrected=False  → bbox is the model's prediction (auto-filled)
    * corrected=True   → bbox was manually drawn/moved/resized by the user
    """

    def __init__(
        self,
        video_path: Optional[str] = None,
        preds: Optional[Predictions] = None,
        config: Optional[ViewerConfig] = None,
        project: Optional[Project] = None,
    ):
        super().__init__()
        self.setWindowTitle("trackviz")
        self.setWindowIcon(theme.app_icon())
        self.setAcceptDrops(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setStyleSheet(theme.STYLESHEET)
        self.setMinimumSize(980, 620)

        self.video: Optional[VideoReader] = None
        self.preds: Optional[Predictions] = None
        self.cfg = config or ViewerConfig()
        self.playback_fps = 30.0
        self.max_frames = 0

        # State used while building widgets
        self.project: Optional[Project] = None
        self._class_names: List[str] = []
        self.behavior_names: List[str] = []

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())

        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        root.addLayout(body, stretch=1)

        # ── Stage: canvas + timeline + transport ──────────────────────
        stage = QtWidgets.QWidget()
        stage.setObjectName("stage")
        stage_l = QtWidgets.QVBoxLayout(stage)
        stage_l.setContentsMargins(0, 0, 0, 0)
        stage_l.setSpacing(0)
        self.image_label = InteractiveImageWidget()
        stage_l.addWidget(self.image_label, stretch=1)
        stage_l.addWidget(self._build_transport())
        body.addWidget(stage, stretch=1)

        body.addWidget(self._build_sidebar())

        # ── Menu ──────────────────────────────────────────────────────
        file_menu = self.menuBar().addMenu("&File")
        act_open_video = file_menu.addAction("Open Video…")
        act_open_video.setShortcut(QtGui.QKeySequence.Open)
        act_open_video.triggered.connect(self._on_open_video)
        file_menu.addSeparator()
        act_open_project = file_menu.addAction("Open Project…")
        act_open_project.triggered.connect(self._on_open_project)
        act_new_project = file_menu.addAction("New Project…")
        act_new_project.triggered.connect(self._on_new_project)
        self.act_close_project = file_menu.addAction("Close Project")
        self.act_close_project.triggered.connect(lambda: self.set_project(None))
        file_menu.addSeparator()
        act_snapshot = file_menu.addAction("Save Frame Snapshot…")
        act_snapshot.triggered.connect(self._save_frame_snapshot)
        act_export = file_menu.addAction("Export Video…")
        act_export.triggered.connect(self._on_export_video)

        # ── State ─────────────────────────────────────────────────────
        self._playing = False
        self._current_frame = 0
        self._annotations: Dict[str, dict] = {}
        self._annotation_path: Optional[Path] = None
        self._label_file = LabelFile()  # labeling mode: on-disk labels (keeps class-name snapshot)
        self._current_raw_frame: Optional[np.ndarray] = None
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._on_tick)

        # ── Signals ───────────────────────────────────────────────────
        self.btn_toggle_play.clicked.connect(self.toggle_play)
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(+1))
        self.slider.valueChanged.connect(self.set_frame)
        self.chk_overlay.toggled.connect(lambda: self.set_frame(self._current_frame, force=True))
        self.chk_heatmap.toggled.connect(lambda: self.set_frame(self._current_frame, force=True))
        self.jump_box.editingFinished.connect(self._on_jump)
        self.btn_scramble.clicked.connect(self._scramble_to_unlabeled)
        self.btn_label.clicked.connect(self._save_annotation)
        self.btn_delete_anno.clicked.connect(self._delete_annotation)
        self.btn_snapshot.clicked.connect(self._save_frame_snapshot)
        self.btn_export_video.clicked.connect(self._on_export_video)
        self.list_annotations.frame_activated.connect(self.set_frame)
        self.list_annotations.itemSelectionChanged.connect(self._sync_delete_button)
        self.chk_edit.toggled.connect(self._on_edit_mode_changed)
        self.combo_classes.currentIndexChanged.connect(self._on_class_changed)
        self.image_label.box_drawn.connect(self._on_box_drawn)
        self.image_label.box_selected.connect(self._on_box_selected)

        # ── Status bar ────────────────────────────────────────────────
        self._status_bar = self.statusBar()
        self._status_bar.setSizeGripEnabled(False)
        self.lbl_meta = QtWidgets.QLabel("")
        self.lbl_meta.setObjectName("statusMeta")
        self._status_bar.addPermanentWidget(self.lbl_meta)
        self._status_bar.showMessage("Ready — drag a video file to load.")

        self._apply_class_set()
        if project is not None:
            self.set_project(project)

        self._show_blank()
        self._sync_video_controls()
        if video_path is not None and preds is not None:
            self.load_video_and_predictions(video_path, preds)
            if not self.cfg.start_paused:
                self.play()

    # ------------------------------------------------------------------
    # Layout builders
    # ------------------------------------------------------------------

    @staticmethod
    def _tool_button(icon_name: str, tip: str, *, text: str = "", checkable: bool = False,
                     object_name: str = "iconButton") -> QtWidgets.QToolButton:
        btn = QtWidgets.QToolButton()
        btn.setObjectName(object_name)
        btn.setIcon(theme.icon(icon_name, theme.TEXT_2, checked_color=theme.ACCENT if checkable else None))
        btn.setIconSize(QtCore.QSize(16, 16))
        btn.setToolTip(tip)
        btn.setCheckable(checkable)
        # Buttons never take keyboard focus, so Space/arrows/digits always
        # reach the window shortcuts instead of activating the last-clicked button.
        btn.setFocusPolicy(QtCore.Qt.NoFocus)
        btn.setCursor(QtCore.Qt.PointingHandCursor)
        if text:
            btn.setText(text)
            btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        return btn

    def _build_header(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QWidget()
        bar.setObjectName("headerBar")
        bar.setFixedHeight(48)
        h = QtWidgets.QHBoxLayout(bar)
        h.setContentsMargins(14, 0, 12, 0)
        h.setSpacing(10)

        logo = QtWidgets.QLabel()
        logo.setPixmap(theme.app_icon().pixmap(QtCore.QSize(22, 22)))
        h.addWidget(logo)
        name = QtWidgets.QLabel("trackviz")
        name.setObjectName("appName")
        h.addWidget(name)
        h.addWidget(theme.vsep())
        self.lbl_file = QtWidgets.QLabel("No video")
        self.lbl_file.setObjectName("fileName")
        self.lbl_file.setMinimumWidth(80)
        self.lbl_file.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        h.addWidget(self.lbl_file, stretch=1)
        self.lbl_mode = QtWidgets.QLabel("VISUALIZATION")
        self.lbl_mode.setObjectName("modeChip")
        h.addWidget(self.lbl_mode, 0, QtCore.Qt.AlignVCenter)
        h.addSpacing(6)

        self.chk_overlay = self._tool_button("overlay", "Show model predictions", text="Overlay",
                                             checkable=True, object_name="toggle")
        self.chk_overlay.setChecked(True)
        self.chk_heatmap = self._tool_button("heatmap", "Show a 6-frame motion heatmap", text="Heatmap",
                                             checkable=True, object_name="toggle")
        self.chk_edit = self._tool_button("edit", "Draw, select and adjust boxes", text="Edit",
                                          checkable=True, object_name="toggle")
        for b in (self.chk_overlay, self.chk_heatmap, self.chk_edit):
            h.addWidget(b)
        h.addWidget(theme.vsep())
        self.btn_snapshot = self._tool_button("camera", "Save this frame as SVG / PDF / PNG  (P)",
                                              text="Snapshot")
        self.btn_export_video = self._tool_button("export", "Render a video with overlays", text="Export…")
        h.addWidget(self.btn_snapshot)
        h.addWidget(self.btn_export_video)
        return bar

    def _build_transport(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QWidget()
        bar.setObjectName("transportBar")
        v = QtWidgets.QVBoxLayout(bar)
        v.setContentsMargins(12, 6, 12, 8)
        v.setSpacing(4)

        self.slider = TimelineSlider()
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(10)
        v.addWidget(self.slider)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.btn_prev = self._tool_button("step_back", "Previous frame  (←)")
        self.btn_toggle_play = self._tool_button("play", "Play / pause  (Space)", object_name="playButton")
        self.btn_toggle_play.setIcon(theme.icon("play", theme.CANVAS))
        self.btn_next = self._tool_button("step_fwd", "Next frame  (→)")
        row.addWidget(self.btn_prev)
        row.addWidget(self.btn_toggle_play)
        row.addWidget(self.btn_next)
        row.addSpacing(10)

        self.jump_box = QtWidgets.QSpinBox()
        self.jump_box.setObjectName("frameBox")
        self.jump_box.setRange(0, 0)
        self.jump_box.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.jump_box.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.jump_box.setFont(theme.mono_font(0, QtGui.QFont.DemiBold))
        self.jump_box.setFixedWidth(84)
        self.jump_box.setKeyboardTracking(False)
        self.jump_box.setToolTip("Current frame — type a number and press Enter to jump")
        row.addWidget(self.jump_box)
        self.lbl_frame = QtWidgets.QLabel("/ —")
        self.lbl_frame.setObjectName("frameTotal")
        self.lbl_frame.setFont(theme.mono_font(0))
        row.addWidget(self.lbl_frame)
        row.addSpacing(8)
        self.lbl_timecode = QtWidgets.QLabel("")
        self.lbl_timecode.setObjectName("timecode")
        self.lbl_timecode.setFont(theme.mono_font(-1))
        row.addWidget(self.lbl_timecode)
        row.addStretch(1)

        self.btn_scramble = self._tool_button("shuffle", "Jump to a random unlabeled frame  (R)",
                                              text="Random unlabeled")
        row.addWidget(self.btn_scramble)
        v.addLayout(row)
        return bar

    def _build_sidebar(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(304)
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(12, 14, 12, 12)
        v.setSpacing(8)

        hdr = QtWidgets.QHBoxLayout()
        self.lbl_classes_header = theme.section_header("Behavior")
        hdr.addWidget(self.lbl_classes_header)
        hdr.addStretch(1)
        v.addLayout(hdr)

        self.combo_classes = ClassPalette()
        v.addWidget(self.combo_classes)

        self.lbl_saved_info = QtWidgets.QLabel("")
        self.lbl_saved_info.setObjectName("frameState")
        self.lbl_saved_info.setTextFormat(QtCore.Qt.RichText)
        self.lbl_saved_info.setWordWrap(True)
        v.addWidget(self.lbl_saved_info)

        self.btn_label = QtWidgets.QPushButton("Save label")
        self.btn_label.setObjectName("primary")
        self.btn_label.setFocusPolicy(QtCore.Qt.NoFocus)
        self.btn_label.setCursor(QtCore.Qt.PointingHandCursor)
        self.btn_label.setToolTip("Save the selected class (and box) for this frame  (S)")
        v.addWidget(self.btn_label)

        v.addSpacing(6)
        v.addWidget(theme.hsep())
        v.addSpacing(2)

        hdr2 = QtWidgets.QHBoxLayout()
        hdr2.addWidget(theme.section_header("Annotations"))
        self.lbl_total_count = QtWidgets.QLabel("0")
        self.lbl_total_count.setObjectName("sectionCount")
        self.lbl_total_count.setFont(theme.mono_font(-1))
        hdr2.addWidget(self.lbl_total_count)
        hdr2.addStretch(1)
        self.btn_delete_anno = QtWidgets.QPushButton("Delete")
        self.btn_delete_anno.setObjectName("ghostDanger")
        self.btn_delete_anno.setIcon(theme.icon("trash", theme.TEXT_3))
        self.btn_delete_anno.setFocusPolicy(QtCore.Qt.NoFocus)
        self.btn_delete_anno.setToolTip("Delete the selected annotation  (Del deletes this frame's)")
        self.btn_delete_anno.setEnabled(False)
        hdr2.addWidget(self.btn_delete_anno)
        v.addLayout(hdr2)

        self.list_annotations = AnnotationList()
        v.addWidget(self.list_annotations, stretch=1)

        v.addWidget(theme.hsep())
        self._shortcuts_box = QtWidgets.QWidget()
        self._shortcuts_grid = QtWidgets.QGridLayout(self._shortcuts_box)
        self._shortcuts_grid.setContentsMargins(0, 6, 0, 0)
        self._shortcuts_grid.setHorizontalSpacing(6)
        self._shortcuts_grid.setVerticalSpacing(5)
        v.addWidget(self._shortcuts_box)
        return panel

    # ------------------------------------------------------------------
    # Mode / class set
    # ------------------------------------------------------------------

    def set_project(self, project: Optional[Project]) -> None:
        """Switch to labeling mode for *project*, or back to the default mode with ``None``."""
        previous = self.project
        self.project = project
        if self.video is not None:
            video_path = Path(self.video.video_path)
            self._annotation_path = self._annotation_path_for(video_path)
            if not self._load_annotations():
                # Reassignment cancelled — stay in the previous mode.
                self.project = previous
                self._annotation_path = self._annotation_path_for(video_path)
                self._load_annotations()
                return
        self._apply_class_set()
        if project is not None:
            self.chk_edit.setChecked(True)
        if self.video is not None:
            self.set_frame(self._current_frame, force=True)
        self._status_bar.showMessage(
            f"Labeling mode — project '{project.name}' ({len(project.classes)} classes)"
            if project is not None else "Visualization mode"
        )

    def _apply_class_set(self) -> None:
        """Rebuild the class palette, mode chip, shortcuts and title for the active mode."""
        if self.project is not None:
            self._class_names = self.project.names
            hotkeys = [c.hotkey for c in self.project.classes]
            self.setWindowTitle(f"trackviz — labeling: {self.project.name}")
            self.lbl_mode.setText(f"LABELING · {self.project.name.upper()}")
            self.lbl_mode.setToolTip(f"Labeling project '{self.project.name}' — labels are saved "
                                     "to <video>_<project>_labels.json")
            self.lbl_classes_header.setText(f"CLASSES · {len(self._class_names)}")
        else:
            self._class_names = list(BEHAVIOR_NAMES)
            hotkeys = [i if i <= 9 else None for i in range(len(self._class_names))]
            self.setWindowTitle("trackviz")
            self.lbl_mode.setText("VISUALIZATION")
            self.lbl_mode.setToolTip("Built-in behavior classes — annotations are saved to "
                                     "<video>_annotations.json")
            self.lbl_classes_header.setText("BEHAVIOR")
        self.lbl_mode.setProperty("labeling", self.project is not None)
        self.lbl_mode.style().unpolish(self.lbl_mode)
        self.lbl_mode.style().polish(self.lbl_mode)
        self.act_close_project.setEnabled(self.project is not None)

        self.behavior_names = [
            f"{h}: {n}" if h is not None else f"–: {n}" for h, n in zip(hotkeys, self._class_names)
        ]
        entries = []
        for i, (h, n) in enumerate(zip(hotkeys, self._class_names)):
            color = self._class_bgr(i)
            entries.append(ClassEntry(hotkey=str(h) if h is not None else "–", name=n,
                                      color=theme.qcolor(color) if color is not None else None))
        self.combo_classes.blockSignals(True)
        self.combo_classes.set_classes(entries, self.behavior_names)
        self.combo_classes.blockSignals(False)
        self._on_class_changed(self.combo_classes.currentIndex())

        digits = sorted(h for h in hotkeys if h is not None)
        key_range = f"{digits[0]}–{digits[-1]}" if len(digits) > 1 else (str(digits[0]) if digits else "—")
        self._build_shortcuts(key_range)
        self._update_annotation_list()

    def _build_shortcuts(self, key_range: str) -> None:
        grid = self._shortcuts_grid
        while grid.count():
            w = grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        rows = [
            (key_range, "class"), ("S", "save label"),
            ("Space", "play / pause"), ("← →", "step"),
            ("Del", "delete frame label"), ("Esc", "clear selection"),
            ("R", "random unlabeled"), ("P", "snapshot"),
        ]
        for i, (key, desc) in enumerate(rows):
            r, c = divmod(i, 2)
            cap = theme.keycap(key)
            lbl = QtWidgets.QLabel(desc)
            lbl.setObjectName("keyDesc")
            grid.addWidget(cap, r, c * 2, QtCore.Qt.AlignLeft)
            grid.addWidget(lbl, r, c * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        hint = QtWidgets.QLabel(
            "Every label needs a box: draw or select one, then S."
            if self.project is not None else "Edit mode: click or drag a box, then S."
        )
        hint.setObjectName("keyDesc")
        hint.setWordWrap(True)
        grid.addWidget(hint, len(rows) // 2 + 1, 0, 1, 4)

    def _on_class_changed(self, idx: int) -> None:
        """Pending boxes take the color they'll be saved with."""
        color = self._class_bgr(idx)
        self.image_label.set_pending_color(
            theme.qcolor(color) if color is not None else theme.qcolor(_COLOR_CORRECTION)
        )

    def _class_bgr(self, idx: Optional[int]) -> Optional[Tuple[int, int, int]]:
        """Per-class box color in labeling mode; ``None`` in the default mode."""
        if self.project is None or idx is None or not 0 <= idx < len(self.project.classes):
            return None
        return self.project.classes[idx].bgr

    def _class_index_for_digit(self, digit: int) -> Optional[int]:
        if self.project is not None:
            return self.project.index_for_hotkey(digit)
        return digit if digit < self.combo_classes.count() else None

    def _on_open_video(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Video", str(self._dialog_dir()),
            "Video (" + " ".join(f"*{s}" for s in sorted(_VIDEO_SUFFIXES)) + ")",
        )
        if not path:
            return
        try:
            self.load_from_video_path(Path(path))
        except Exception as e:
            self._status_bar.showMessage(f"Error: {e}")
            QtWidgets.QMessageBox.critical(self, "trackviz", f"Failed to load video/predictions:\n{e}")

    def _on_jump(self) -> None:
        self.set_frame(self.jump_box.value())
        self.setFocus()   # hand keys back to the window shortcuts

    def _sync_delete_button(self) -> None:
        self.btn_delete_anno.setEnabled(self.list_annotations.selected_frame() is not None)

    def _sync_video_controls(self) -> None:
        """Enable controls that need a loaded video; refresh header and status meta."""
        has_video = self.video is not None and self.max_frames > 0
        for w in (self.btn_prev, self.btn_next, self.btn_toggle_play, self.slider, self.jump_box,
                  self.btn_scramble, self.btn_snapshot, self.btn_export_video, self.btn_label):
            w.setEnabled(has_video)
        if has_video:
            path = Path(self.video.video_path)
            self.lbl_file.setText(path.name)
            self.lbl_file.setToolTip(str(path))
            h, w = (self._current_raw_frame.shape[:2] if self._current_raw_frame is not None else (0, 0))
            size = f"{w}×{h}  ·  " if w else ""
            tracking = "tracking" if self.preds is not None else "no tracking"
            self.lbl_meta.setText(f"{size}{self.video.fps:.2f} fps  ·  {self.max_frames} frames  ·  {tracking}")
        else:
            self.lbl_file.setText("No video")
            self.lbl_file.setToolTip("")
            self.lbl_meta.setText("")
            self.lbl_timecode.setText("")

    def _on_open_project(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Labeling Project", str(self._dialog_dir()), "Project (*.yaml *.yml)"
        )
        if not path:
            return
        try:
            project = load_project(path)
        except ProjectError as e:
            QtWidgets.QMessageBox.critical(self, "Invalid project", str(e))
            return
        self.set_project(project)

    def _on_new_project(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "New Labeling Project", str(self._dialog_dir() / "my_project.yaml"),
            "Project (*.yaml *.yml)",
        )
        if not path:
            return
        try:
            written = write_project_template(Path(path))
        except (ProjectError, OSError) as e:
            QtWidgets.QMessageBox.critical(self, "Could not create project", str(e))
            return
        QtWidgets.QMessageBox.information(
            self, "Project created",
            f"Created {written}.\n\nEdit the class list in a text editor, then open it "
            "with File → Open Project….",
        )

    def _dialog_dir(self) -> Path:
        if self.video is not None:
            return Path(self.video.video_path).parent
        return Path.home()

    # ------------------------------------------------------------------
    # Key / close events
    # ------------------------------------------------------------------

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        key = event.key()
        if key == QtCore.Qt.Key_Space:
            self.toggle_play()
            event.accept()
        elif key == QtCore.Qt.Key_Left:
            self.step(-1)
            event.accept()
        elif key == QtCore.Qt.Key_Right:
            self.step(1)
            event.accept()
        elif key == QtCore.Qt.Key_Escape:
            self.image_label.clear_pending()
            self._status_bar.showMessage("Selection cleared")
            event.accept()
        elif key in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):   # Backspace = Mac "delete"
            self._delete_current_annotation()
            event.accept()
        elif key == QtCore.Qt.Key_S:
            self._save_annotation()
            event.accept()
        elif key == QtCore.Qt.Key_P:
            self._save_frame_snapshot()
            event.accept()
        elif key == QtCore.Qt.Key_R:
            self._scramble_to_unlabeled()
            event.accept()
        elif QtCore.Qt.Key_0 <= key <= QtCore.Qt.Key_9:
            cls_idx = self._class_index_for_digit(key - QtCore.Qt.Key_0)
            if cls_idx is not None:
                self.combo_classes.setCurrentIndex(cls_idx)
                self._status_bar.showMessage(f"Class → {self.behavior_names[cls_idx]}")
            event.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.video is not None:
            self.video.release()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Drag & drop
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        for url in urls:
            p = Path(url.toLocalFile())
            if not p.exists() or p.is_dir():
                continue
            if p.suffix.lower() not in _VIDEO_SUFFIXES:
                continue
            try:
                self.load_from_video_path(p)
            except Exception as e:
                self._status_bar.showMessage(f"Error: {e}")
                QtWidgets.QMessageBox.critical(self, "trackviz", f"Failed to load video/predictions:\n{e}")
                event.ignore()
                return
            event.acceptProposedAction()
            return
        event.ignore()

    # ------------------------------------------------------------------
    # Blank / load
    # ------------------------------------------------------------------

    def _unload_video(self) -> None:
        if self.video is not None:
            self.video.release()
        self.video = None
        self.preds = None
        self.max_frames = 0
        self._annotation_path = None
        self._annotations = {}
        self._update_annotation_list()
        self._show_blank()
        self.set_frame(0)
        self._sync_video_controls()
        self._status_bar.showMessage("Video not loaded — labels need their classes reassigned first.")

    def _show_blank(self) -> None:
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        qimg = _bgr_to_qimage(blank)
        self.image_label.set_frame_data(qimg, 640, 360, [], [])
        if self.video is None:
            shortcut = QtGui.QKeySequence(QtGui.QKeySequence.Open).toString(
                QtGui.QKeySequence.NativeText)
            self.image_label.set_placeholder(
                "Drop a video to begin",
                "Tracking files next to the video load automatically.\n"
                f"Or choose File → Open Video…  {shortcut}".rstrip(),
            )
        else:
            self.image_label.set_placeholder("Frame could not be read", "Try another frame.")

    def load_video_and_predictions(self, video_path: str, preds: Predictions) -> None:
        self.pause()
        self._status_bar.showMessage(f"Loading {Path(video_path).name}…")
        QtWidgets.QApplication.processEvents()
        if self.video is not None:
            self.video.release()
        self.video = VideoReader(video_path)
        self.preds = preds
        self.playback_fps = self.cfg.playback_fps or self.video.fps
        self._annotation_path = self._annotation_path_for(Path(video_path))
        if not self._load_annotations():
            self._unload_video()
            return
        self.max_frames = min(self.video.frame_count or self.preds.total_frames, self.preds.total_frames)
        if self.max_frames <= 0:
            self.max_frames = self.preds.total_frames
        self.slider.blockSignals(True)
        self.slider.setMaximum(max(0, self.max_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.jump_box.setMaximum(max(0, self.max_frames - 1))
        self.set_frame(0, force=True)
        self._sync_video_controls()
        self._status_bar.showMessage(
            f"Loaded {Path(video_path).name} — {self.max_frames} frames @ {self.video.fps:.1f} fps"
        )

    def load_from_video_path(self, video_path: Path) -> None:
        self.pause()
        self._status_bar.showMessage(f"Loading {video_path.name}…")
        QtWidgets.QApplication.processEvents()
        if self.video is not None:
            self.video.release()
        self.video = VideoReader(str(video_path))
        self.playback_fps = self.cfg.playback_fps or self.video.fps
        self._annotation_path = self._annotation_path_for(video_path)
        if not self._load_annotations():
            self._unload_video()
            return

        self._status_bar.showMessage(f"Loading predictions for {video_path.name}…")
        QtWidgets.QApplication.processEvents()
        preds: Optional[Predictions] = None
        preds_error: Optional[str] = None
        try:
            preds = self._autoload_predictions_for_video(video_path)
        except SystemExit as e:
            preds_error = str(e)
        except Exception as e:
            preds_error = f"Failed to load predictions: {e}"
        self.preds = preds

        v_count = self.video.frame_count
        if preds is not None:
            p_count = preds.total_frames
            if v_count > 0 and p_count > 0 and abs(v_count - p_count) > max(10, int(0.01 * v_count)):
                print(
                    f"[trackviz] Warning: video has {v_count} frames but predictions cover "
                    f"{p_count} frames. Overlays may be misaligned."
                )
                QtWidgets.QMessageBox.warning(
                    self,
                    "Frame count mismatch",
                    f"Video: {v_count} frames\nPredictions: {p_count} frames\n\n"
                    "Overlays may be misaligned.",
                )
            self.max_frames = v_count if v_count > 0 else p_count
        else:
            self.max_frames = v_count

        self.slider.blockSignals(True)
        self.slider.setMaximum(max(0, self.max_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.jump_box.setMaximum(max(0, self.max_frames - 1))
        self.set_frame(0, force=True)
        self._sync_video_controls()

        if preds_error is not None and self.project is None:
            # Labeling mode doesn't need predictions, so only the status bar mentions it.
            QtWidgets.QMessageBox.warning(
                self,
                "No Tracking Found",
                f"{preds_error}\n\n"
                "The video has been loaded without tracking overlays. "
                "Export and snapshot still work on the raw video.",
            )
        if preds_error is not None:
            self._status_bar.showMessage(
                f"Loaded {video_path.name} — {self.max_frames} frames @ "
                f"{self.video.fps:.1f} fps  (no tracking)"
            )
        else:
            self._status_bar.showMessage(
                f"Loaded {video_path.name} — {self.max_frames} frames @ {self.video.fps:.1f} fps"
            )

    # ------------------------------------------------------------------
    # Annotations  (unified: class + bbox + corrected flag)
    # ------------------------------------------------------------------

    def _save_annotation(self) -> None:
        if self._annotation_path is None:
            return

        cls_idx = self.combo_classes.currentIndex()

        # bbox source priority: pending edit → [labeling: existing label] → first model prediction
        pending_bbox, _, _ = self.image_label.get_pending()
        corrected = pending_bbox is not None

        bbox = pending_bbox
        existing = self._annotations.get(str(self._current_frame))
        if bbox is None and self.project is not None and existing and "bbox" in existing:
            bbox = list(existing["bbox"])  # re-class a labeled frame without redrawing
            corrected = True
        if bbox is None and self.preds is not None:
            dets = self.preds.for_frame(self._current_frame)
            if dets:
                b = dets[0].bbox_xyxy
                bbox = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]

        if bbox is None and self.project is not None:
            self._status_bar.showMessage(
                "No box on this frame — draw one (Edit Mode) before saving the label."
            )
            if not self.chk_edit.isChecked():
                self.chk_edit.setChecked(True)
            return

        # In labeling mode every saved box is user-confirmed, including a
        # model prediction accepted as-is, so it renders like any other label.
        if self.project is not None:
            corrected = True

        entry: dict = {"cls": cls_idx, "corrected": corrected}
        if bbox is not None:
            # A box resized past its opposite edge has swapped corners; store
            # it normalized so downstream consumers see x1<=x2, y1<=y2.
            x1, y1, x2, y2 = (float(x) for x in bbox)
            entry["bbox"] = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

        self._annotations[str(self._current_frame)] = entry
        if corrected:
            self.image_label.clear_pending()

        if not self._write_annotations():
            return

        self._update_annotation_list()
        self.set_frame(self._current_frame, force=True)
        box_note = ""
        if self.project is None:
            box_note = "  [corrected box]" if corrected else "  [predicted box]"
        self._status_bar.showMessage(
            f"Saved frame {self._current_frame}: {self.behavior_names[cls_idx]}{box_note}"
        )

    def _annotation_path_for(self, video_path: Path) -> Path:
        if self.project is not None:
            return self.project.labels_path(video_path)
        return video_path.parent / f"{video_path.stem}_annotations.json"

    def _write_annotations(self) -> bool:
        """Persist ``self._annotations`` to the mode's file.  Returns False on failure."""
        if self._annotation_path is None:
            return False
        try:
            if self.project is not None:
                label_file = self._label_file
                label_file.labels = {
                    int(k): Label(self.project.classes[e["cls"]].key, list(e["bbox"]))
                    for k, e in self._annotations.items()
                }
                video_name = Path(self.video.video_path).name if self.video else None
                write_labels(self._annotation_path, label_file, self.project, video_name)
            else:
                with open(self._annotation_path, "w") as f:
                    json.dump(self._annotations, f, indent=2)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, "Save failed", f"Could not write labels:\n{e}")
            return False
        return True

    def _load_annotations(self) -> bool:
        """Load the active mode's annotation file into ``self._annotations``.

        Returns False only when labeling-mode labels reference classes missing
        from the project and the user cancels the reassignment.
        """
        if self.project is not None:
            return self._load_project_labels()
        self._load_default_annotations()
        return True

    def _load_project_labels(self) -> bool:
        self._annotations = {}
        try:
            label_file = read_labels(self._annotation_path)
        except LabelFileError as e:
            QtWidgets.QMessageBox.critical(self, "Could not read labels", str(e))
            return False

        imported: Optional[List[int]] = None  # skipped frames, when an import happened
        if not self._annotation_path.exists():
            offer = self._offer_default_import()
            if offer is not None:
                label_file, imported = offer

        unknown = label_file.unknown_classes(self.project)
        if unknown:
            mapping = self._ask_class_reassignment(unknown, label_file.class_names)
            if mapping is None:
                return False
            label_file.reassign(mapping)

        if unknown or imported is not None:
            backup = self._annotation_path.with_name(self._annotation_path.name + ".bak")
            try:
                if self._annotation_path.exists():
                    backup.write_bytes(self._annotation_path.read_bytes())
                video_name = Path(self.video.video_path).name if self.video else None
                write_labels(self._annotation_path, label_file, self.project, video_name)
            except OSError as e:
                QtWidgets.QMessageBox.critical(self, "Save failed", f"Could not update labels:\n{e}")
                return False
            if imported is not None:
                self._report_import(len(label_file.labels), imported)
            else:
                self._status_bar.showMessage(
                    f"Reassigned {sum(unknown.values())} labels — previous file kept as {backup.name}"
                )

        self._label_file = label_file
        for frame, lab in label_file.labels.items():
            self._annotations[str(frame)] = {
                "cls": self.project.index_of(lab.cls), "bbox": list(lab.bbox), "corrected": True,
            }
        self._update_annotation_list()
        return True

    def _offer_default_import(self) -> Optional[Tuple[LabelFile, List[int]]]:
        """Offer to copy this video's default-mode annotations into the project.

        Returns the converted labels and skipped (box-less) frames, or None if
        there is nothing to import or the user declines.
        """
        if self.video is None:
            return None
        video_path = Path(self.video.video_path)
        default_path = video_path.parent / f"{video_path.stem}_annotations.json"
        if not default_path.exists():
            return None
        try:
            label_file, skipped = import_default_annotations(
                default_path, list(BEHAVIOR_NAMES), self.project
            )
        except LabelFileError as e:
            QtWidgets.QMessageBox.warning(self, "Could not import annotations", str(e))
            return None
        if not label_file.labels and not skipped:
            return None
        answer = QtWidgets.QMessageBox.question(
            self,
            "Import existing annotations?",
            f"{default_path.name} has {len(label_file.labels) + len(skipped)} annotations from "
            f"visualization mode.\n\nImport them into project '{self.project.name}'? Classes are "
            "matched by name. The original file is not changed.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return None
        return label_file, skipped

    def _report_import(self, n_imported: int, skipped: List[int]) -> None:
        self._status_bar.showMessage(f"Imported {n_imported} annotations into '{self.project.name}'")
        if not skipped:
            return
        shown = ", ".join(str(f) for f in skipped[:30])
        more = f", … (+{len(skipped) - 30} more)" if len(skipped) > 30 else ""
        QtWidgets.QMessageBox.information(
            self,
            "Some annotations were not imported",
            f"Imported {n_imported} annotations. {len(skipped)} had no box and were skipped, "
            f"because every label in labeling mode needs one:\n\nFrames: {shown}{more}\n\n"
            "Draw a box on those frames and save them again to include them.",
        )

    def _ask_class_reassignment(
        self, unknown: Dict[str, int], old_names: Dict[str, str]
    ) -> Optional[Dict[str, str]]:
        """Force the user to map each class missing from the project onto an existing one."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Reassign labels")
        layout = QtWidgets.QVBoxLayout(dlg)
        msg = QtWidgets.QLabel(
            f"Some labels for {self._annotation_path.name} use classes that are not in "
            f"project '{self.project.name}'.\nChoose a class for each before continuing. "
            "An existing label file is backed up first (.bak)."
        )
        msg.setWordWrap(True)
        layout.addWidget(msg)
        form = QtWidgets.QFormLayout()
        combos: Dict[str, QtWidgets.QComboBox] = {}
        for key, count in sorted(unknown.items()):
            combo = QtWidgets.QComboBox()
            combo.addItems(self.project.names)
            form.addRow(f"{old_names.get(key, key)}  ({count} labels) →", combo)
            combos[key] = combo
        layout.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        return {key: self.project.classes[c.currentIndex()].key for key, c in combos.items()}

    def _load_default_annotations(self) -> None:
        """Load annotations from JSON, migrating old formats and box-corrections files."""
        self._annotations = {}
        if self._annotation_path and self._annotation_path.exists():
            try:
                with open(self._annotation_path, "r") as f:
                    raw = json.load(f)
                for k, v in raw.items():
                    if isinstance(v, int):
                        # Oldest format: {frame: class_int}
                        self._annotations[k] = {"cls": v, "corrected": False}
                    else:
                        # Ensure corrected key exists
                        if "corrected" not in v:
                            v["corrected"] = "bbox" in v
                        self._annotations[k] = v
            except Exception as e:
                print(f"[trackviz] Failed to load annotations: {e}")

        # Migrate legacy _box_corrections.json if present
        if self._annotation_path:
            corr_path = self._annotation_path.parent / (
                self._annotation_path.stem.replace("_annotations", "") + "_box_corrections.json"
            )
            if corr_path.exists():
                try:
                    with open(corr_path, "r") as f:
                        old_corr = json.load(f)
                    migrated = False
                    for frame_str, corr_list in old_corr.items():
                        if corr_list and frame_str not in self._annotations:
                            c = corr_list[0]
                            self._annotations[frame_str] = {
                                "cls": c.get("cls", 0),
                                "bbox": c["bbox"],
                                "corrected": True,
                            }
                            migrated = True
                    if migrated:
                        with open(self._annotation_path, "w") as f:
                            json.dump(self._annotations, f, indent=2)
                        print(f"[trackviz] Migrated box corrections from {corr_path.name}")
                except Exception as e:
                    print(f"[trackviz] Failed to migrate box corrections: {e}")

        self._update_annotation_list()

    @staticmethod
    def _anno_cls(entry) -> int:
        return entry["cls"] if isinstance(entry, dict) else int(entry)

    def _anno_name(self, cls: int) -> str:
        return self._class_names[cls] if 0 <= cls < len(self._class_names) else f"cls:{cls}"

    def _anno_color(self, entry) -> Optional[QtGui.QColor]:
        """Color an annotation is drawn with: class color (labeling) / cyan correction / none."""
        if self.project is not None:
            color = self._class_bgr(self._anno_cls(entry))
            return theme.qcolor(color) if color is not None else None
        if isinstance(entry, dict) and entry.get("corrected", False):
            return theme.qcolor(_COLOR_CORRECTION)
        return None

    def _update_annotation_list(self) -> None:
        """Rebuild the annotation list, class counts and timeline markers."""
        entries: List[AnnotationEntry] = []
        markers = []
        neutral = QtGui.QColor(theme.TEXT_2)
        cyan = theme.qcolor(_COLOR_CORRECTION)
        for k in sorted(self._annotations.keys(), key=lambda x: int(x)):
            entry = self._annotations[k]
            cls = self._anno_cls(entry)
            corrected = isinstance(entry, dict) and entry.get("corrected", False)
            has_bbox = isinstance(entry, dict) and "bbox" in entry
            tag, tag_color = "", None
            if self.project is None:   # labeling-mode labels always have a confirmed box
                if corrected:
                    tag, tag_color = "✓", cyan
                elif has_bbox:
                    tag = "□"
            color = self._anno_color(entry)
            entries.append(AnnotationEntry(int(k), self._anno_name(cls), color, tag, tag_color))
            markers.append((int(k), color or neutral))
        self.list_annotations.set_entries(entries)
        self.slider.set_markers(markers, self._describe_frame)
        self._sync_delete_button()
        self._update_class_counts()
        self._update_current_info()

    def _describe_frame(self, frame: int) -> str:
        entry = self._annotations.get(str(frame))
        if entry is None:
            return ""
        text = self._anno_name(self._anno_cls(entry))
        if self.project is None and isinstance(entry, dict) and entry.get("corrected", False):
            text += " (corrected box)"
        return text

    def _update_current_info(self) -> None:
        """Cheap per-frame refresh: the frame's label state and list highlight."""
        curr = self._annotations.get(str(self._current_frame))
        self.list_annotations.set_current_frame(self._current_frame if self.video is not None else None)
        if self.video is None:
            self.lbl_saved_info.setText("")
            return
        if curr is not None:
            name = self._anno_name(self._anno_cls(curr))
            corrected = isinstance(curr, dict) and curr.get("corrected", False)
            tag = " · corrected box" if corrected and self.project is None else ""
            color = self._anno_color(curr)
            dot = (f'<span style="color:{color.name()}">■</span>&nbsp;' if color is not None else "")
            self.lbl_saved_info.setText(f"Frame {self._current_frame}: {dot}<b>{name}</b>{tag}")
        else:
            self.lbl_saved_info.setText(
                f'Frame {self._current_frame}: <span style="color:{theme.TEXT_3}">unlabeled</span>'
            )

    def _update_class_counts(self) -> None:
        counts = [0] * len(self._class_names)
        for entry in self._annotations.values():
            cls = self._anno_cls(entry)
            if 0 <= cls < len(counts):
                counts[cls] += 1
        self.combo_classes.set_counts(counts)
        self.lbl_total_count.setText(str(len(self._annotations)))

    def _delete_annotation(self) -> None:
        frame = self.list_annotations.selected_frame()
        if frame is None:
            return
        f_str = str(frame)
        if f_str in self._annotations:
            del self._annotations[f_str]
            self._write_annotations()
            self._update_annotation_list()
            self.set_frame(self._current_frame, force=True)
            self._status_bar.showMessage(f"Annotation deleted — frame {frame}")

    def _delete_current_annotation(self) -> None:
        f_str = str(self._current_frame)
        if f_str not in self._annotations:
            self._status_bar.showMessage("No annotation on this frame")
            return
        del self._annotations[f_str]
        self._write_annotations()
        self._update_annotation_list()
        self.set_frame(self._current_frame, force=True)
        self._status_bar.showMessage(f"Annotation deleted — frame {self._current_frame}")

    # ------------------------------------------------------------------
    # Edit mode callbacks
    # ------------------------------------------------------------------

    def _on_edit_mode_changed(self, state: int) -> None:
        enabled = bool(state)
        if enabled:
            self.pause()
        self.image_label.set_edit_mode(enabled)
        if enabled:
            self._presselect_class_for_frame()
            self._status_bar.showMessage("Edit Mode on — click/drag a box, then press S to save.")
        else:
            self._status_bar.showMessage("Edit Mode off.")

    def _presselect_class_for_frame(self) -> None:
        """Set the class dropdown to match the current frame's annotation or prediction."""
        # Existing annotation takes priority
        anno = self._annotations.get(str(self._current_frame))
        if anno is not None:
            cls = anno.get("cls")
            if cls is not None and 0 <= cls < self.combo_classes.count():
                self.combo_classes.setCurrentIndex(cls)
                return
        # Fall back to first predicted detection
        if self.preds is not None:
            dets = self.preds.for_frame(self._current_frame)
            if dets and dets[0].cls is not None:
                cls: Optional[int] = int(dets[0].cls)
                if self.project is not None:
                    # Model outputs map onto project classes via `model_class`.
                    cls = self.project.index_for_model_class(cls)
                if cls is not None and 0 <= cls < self.combo_classes.count():
                    self.combo_classes.setCurrentIndex(cls)

    def _on_box_drawn(self, bbox: list) -> None:
        self._status_bar.showMessage("New box drawn — pick a class and press S to save.")

    def _on_box_selected(self, kind: str, idx: int) -> None:
        source = "corrected" if kind == "corr" else "predicted"
        self._status_bar.showMessage(
            f"Selected {source} box — drag to adjust, then press S to save."
        )
        # Pre-select the class from the existing annotation for this frame
        anno = self._annotations.get(str(self._current_frame))
        if anno:
            cls = self._anno_cls(anno)
            if 0 <= cls < self.combo_classes.count():
                self.combo_classes.setCurrentIndex(cls)

    # ------------------------------------------------------------------
    # Playback controls
    # ------------------------------------------------------------------

    def toggle_play(self) -> None:
        if self._playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._playing:
            return
        self._playing = True
        self.btn_toggle_play.setIcon(theme.icon("pause", theme.CANVAS))
        interval_ms = int(round(1000.0 / max(1e-3, self.playback_fps)))
        self._timer.start(interval_ms)

    def pause(self) -> None:
        self._playing = False
        self.btn_toggle_play.setIcon(theme.icon("play", theme.CANVAS))
        self._timer.stop()

    def step(self, delta: int) -> None:
        self.pause()
        self.set_frame(self._current_frame + int(delta))

    def _scramble_to_unlabeled(self) -> None:
        if self.video is None or self.max_frames <= 0:
            return
        if len(self._annotations) >= self.max_frames:
            self._status_bar.showMessage("All frames are labeled — nothing to scramble to.")
            return
        self.pause()
        start = random.randrange(self.max_frames)
        for offset in range(self.max_frames):
            idx = (start + offset) % self.max_frames
            if str(idx) not in self._annotations:
                self.set_frame(idx)
                self._status_bar.showMessage(f"Scrambled → frame {idx} (unlabeled)")
                return

    # ------------------------------------------------------------------
    # Heatmap
    # ------------------------------------------------------------------

    def _generate_heatmap(self, idx: int) -> Optional[np.ndarray]:
        if self.video is None:
            return None
        window_size = 6
        frames = []
        for i in range(max(0, idx - window_size + 1), idx + 1):
            if i in self.video._cache:
                frames.append(self.video._cache[i])
            else:
                f = self.video.read_frame(i)
                if f is not None:
                    if f.ndim == 3:
                        f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                    self.video._cache[i] = f
                    frames.append(f)
        if len(self.video._cache) > 20:
            oldest = min(self.video._cache.keys())
            if oldest < idx - window_size - 10:
                del self.video._cache[oldest]
        if not frames:
            return None
        # Use the current frame (newest) as reference so that past positions
        # accumulate motion color, giving a history trail rather than lighting
        # up the current position.
        ref_gray = frames[-1]
        h, w = ref_gray.shape
        accumulator = np.zeros((h, w), dtype=np.float32)
        threshold = 10
        for i in range(len(frames) - 1):
            diff = cv2.absdiff(ref_gray, frames[i])
            _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
            accumulator += mask
        mx = accumulator.max()
        acc_u8 = (accumulator * (255.0 / mx)).astype(np.uint8) if mx > 0 else np.zeros_like(ref_gray, dtype=np.uint8)
        heatmap = cv2.applyColorMap(acc_u8, cv2.COLORMAP_HOT)
        ref_bgr = cv2.cvtColor(ref_gray, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(ref_bgr, 0.6, heatmap, 0.4, 0)

    # ------------------------------------------------------------------
    # set_frame
    # ------------------------------------------------------------------

    def set_frame(self, idx: int, force: bool = False) -> None:
        idx = int(idx)
        if self.video is None or self.max_frames <= 0:
            self._current_frame = 0
            self.lbl_frame.setText("/ —")
            self._update_current_info()
            return

        idx = max(0, min(self.max_frames - 1, idx))
        if not force and idx == self._current_frame and self.image_label.pixmap() is not None:
            self._update_current_info()
            return

        self._current_frame = idx
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.jump_box.blockSignals(True)
        self.jump_box.setValue(idx)
        self.jump_box.blockSignals(False)
        self.lbl_frame.setText(f"/ {self.max_frames - 1}")
        self.lbl_timecode.setText(self._timecode(idx))

        if self.chk_edit.isChecked():
            self._presselect_class_for_frame()

        if self.chk_heatmap.isChecked():
            frame = self._generate_heatmap(idx)
        else:
            frame = self.video.read_frame(idx)

        if frame is None:
            self._show_blank()
            return
        self.image_label.set_placeholder(None)

        # Store the raw frame (heatmap or plain) before any viewer overlays.
        # Used by _save_frame_snapshot() to produce export-quality output.
        self._current_raw_frame = frame.copy()

        # Always fetch dets (needed for widget hit-testing even when overlay is off)
        style = self.cfg.overlay_style
        if self.preds is not None:
            dets = self.preds.for_frame(idx)
            style.class_names = resolve_class_names(self.preds.meta.get("class_names"))
        else:
            dets = []

        # Overlays are painted by the canvas (crisp at any size): predictions
        # in green when Overlay is on; the annotation box always — cyan for
        # corrections (default mode), the class color for labels (labeling mode).
        anno = self._render_annotation(idx)
        widget_corrections: List[dict] = []
        if anno is not None:
            corr_det = anno[0]
            widget_corrections = [{"bbox": list(corr_det.bbox_xyxy), "cls": corr_det.cls}]
        overlays = OverlaySpec(
            predictions=list(dets) if self.chk_overlay.isChecked() else [],
            pred_style=style,
            pred_color=_COLOR_ORIGINAL,
            annotation=anno,
        )

        img_h, img_w = frame.shape[:2]
        qimg = _bgr_to_qimage(frame)
        self.image_label.set_frame_data(qimg, img_w, img_h, dets, widget_corrections, overlays)
        self._update_current_info()

    def _timecode(self, idx: int) -> str:
        fps = self.video.fps if self.video is not None and self.video.fps > 0 else 30.0
        secs = idx / fps
        m, s = divmod(secs, 60.0)
        return f"{int(m):02d}:{s:06.3f}"

    def _render_annotation(
        self, idx: int
    ) -> Optional[Tuple[Detection, OverlayStyle, Tuple[int, int, int]]]:
        """Detection, style and color for drawing frame *idx*'s annotation, if it has a box."""
        anno = self._annotations.get(str(idx))
        if not (anno and isinstance(anno, dict) and anno.get("corrected") and "bbox" in anno):
            return None
        det = Detection(frame=idx, bbox_xyxy=tuple(anno["bbox"]), cls=anno.get("cls"))
        style = self.cfg.overlay_style
        color = self._class_bgr(anno.get("cls"))
        if color is None:
            return det, style, _COLOR_CORRECTION
        # Labels are named by the project, predictions by the model.
        return det, replace(style, class_names=self._class_names), color

    def _annotations_for_render(self) -> dict:
        """Annotations for the exporters; labeling-mode entries carry their name and color."""
        if self.project is None:
            return self._annotations
        out = {}
        for k, e in self._annotations.items():
            cls = e["cls"]
            out[k] = {**e, "name": self._class_names[cls], "color": self._class_bgr(cls)}
        return out

    def _on_tick(self) -> None:
        if self.video is None:
            self.pause()
            return
        nxt = self._current_frame + 1
        if nxt >= self.max_frames:
            self.pause()
            return
        self.set_frame(nxt)

    # ------------------------------------------------------------------
    # Frame snapshot export
    # ------------------------------------------------------------------

    def _save_frame_snapshot(self) -> None:
        """Export the current frame (with polished overlays) as PNG, SVG, or PDF."""
        if self._current_raw_frame is None:
            self._status_bar.showMessage("No frame loaded — cannot save snapshot.")
            return

        # Derive a sensible default filename from the video stem
        if self.video is not None:
            stem = Path(self.video.video_path).stem
            default_dir = Path(self.video.video_path).parent
        else:
            stem = "frame"
            default_dir = Path.home()

        heatmap_suffix = "_heatmap" if self.chk_heatmap.isChecked() else ""
        default_name = f"{stem}_frame{self._current_frame:06d}{heatmap_suffix}.svg"

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Frame Snapshot",
            str(default_dir / default_name),
            "SVG Vector (*.svg);;PDF Vector (*.pdf);;PNG Image (*.png)",
        )
        if not path:
            return

        out_path = Path(path)
        style = self.cfg.overlay_style
        if self.preds is not None:
            dets = self.preds.for_frame(self._current_frame)
            style.class_names = resolve_class_names(self.preds.meta.get("class_names"))
        else:
            dets = []
        anno = self._annotations_for_render().get(str(self._current_frame))

        try:
            from trackviz.render.snapshot import save_snapshot
            save_snapshot(
                self._current_raw_frame,
                dets,
                anno,
                self._current_frame,
                style,
                out_path,
            )
            self._status_bar.showMessage(f"Snapshot saved: {out_path.name}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, "Save Failed", f"Failed to save snapshot:\n{exc}"
            )

    # ------------------------------------------------------------------
    # Video export
    # ------------------------------------------------------------------

    def _on_export_video(self) -> None:
        if self.video is None:
            self._status_bar.showMessage("Load a video before exporting.")
            return
        self.pause()
        from trackviz.gui.export_dialog import ExportDialog
        dlg = ExportDialog(
            video_path=Path(self.video.video_path),
            preds=self.preds,
            annotations=self._annotations_for_render(),
            max_frames=self.max_frames,
            style=self.cfg.overlay_style,
            fps=self.video.fps,
            parent=self,
        )
        dlg.exec()

    # ------------------------------------------------------------------
    # Auto-load predictions
    # ------------------------------------------------------------------

    def _autoload_predictions_for_video(self, video_path: Path) -> Predictions:
        return autoload_predictions(
            video_path,
            total_frames=self.video.frame_count if self.video else None,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_viewer(
    video_path: Optional[str] = None,
    preds: Optional[Predictions] = None,
    config: Optional[ViewerConfig] = None,
    project: Optional[Project] = None,
) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setStyle("Fusion")          # consistent widget metrics so the stylesheet renders the same everywhere
    theme.apply_app_palette(app)
    app.setWindowIcon(theme.app_icon())
    win = TrackVizWindow(video_path=video_path, preds=preds, config=config, project=project)
    win.resize(1360, 860)
    win.show()
    app.exec()
