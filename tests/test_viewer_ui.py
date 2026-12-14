"""Offscreen tests that drive the redesigned viewer through real input events."""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from trackviz.gui.viewer import TrackVizWindow
from trackviz.io.predictions import Predictions
from trackviz.io.project import project_from_dict


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def no_modal_dialogs(monkeypatch):
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "fly01.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for i in range(30):
        writer.write(np.full((120, 160, 3), 40 + i, dtype=np.uint8))
    writer.release()
    return path


def _preds(n=30):
    return Predictions(total_frames=n, dense_bbox_xyxy=np.tile([20.0, 20.0, 60.0, 60.0], (n, 1)),
                       dense_conf=np.full(n, 0.9), dense_cls=np.full(n, 1.0))


def _shown(win):
    win.resize(1200, 800)
    win.show()
    QtWidgets.QApplication.processEvents()
    return win


def test_empty_window_disables_video_controls(app):
    win = _shown(TrackVizWindow())
    assert win.image_label._placeholder is not None
    for w in (win.btn_toggle_play, win.slider, win.btn_snapshot, win.btn_export_video, win.btn_label):
        assert not w.isEnabled()
    win.close()


def test_keyboard_shortcuts_reach_window_after_clicking_buttons(app, video):
    win = _shown(TrackVizWindow(str(video), _preds()))
    assert win.btn_toggle_play.isEnabled() and win.image_label._placeholder is None
    # Clicking a button must not steal Space / arrows (buttons take no focus).
    QTest.mouseClick(win.btn_next, QtCore.Qt.LeftButton)
    assert win._current_frame == 1
    QTest.keyClick(win, QtCore.Qt.Key_Right)
    QTest.keyClick(win, QtCore.Qt.Key_Right)
    assert win._current_frame == 3
    QTest.keyClick(win, QtCore.Qt.Key_Left)
    assert win._current_frame == 2
    QTest.keyClick(win, QtCore.Qt.Key_Space)
    assert win._playing
    QTest.keyClick(win, QtCore.Qt.Key_Space)
    assert not win._playing
    QTest.keyClick(win, QtCore.Qt.Key_3)
    assert win.combo_classes.currentIndex() == 3
    win.close()


def test_save_delete_and_list_navigation_default_mode(app, video):
    win = _shown(TrackVizWindow(str(video), _preds()))
    win.set_frame(5)
    QTest.keyClick(win, QtCore.Qt.Key_2)
    QTest.keyClick(win, QtCore.Qt.Key_S)          # saves the predicted box
    saved = json.loads((video.parent / "fly01_annotations.json").read_text())
    assert saved == {"5": {"cls": 2, "corrected": False, "bbox": [20.0, 20.0, 60.0, 60.0]}}
    assert win.lbl_total_count.text() == "1"
    assert win.list_annotations.count() == 1

    # Clicking the row jumps to its frame; Delete removes the selected row.
    win.set_frame(10)
    item = win.list_annotations.item(0)
    rect = win.list_annotations.visualItemRect(item)
    QTest.mouseClick(win.list_annotations.viewport(), QtCore.Qt.LeftButton, pos=rect.center())
    assert win._current_frame == 5
    assert win.btn_delete_anno.isEnabled()
    QTest.mouseClick(win.btn_delete_anno, QtCore.Qt.LeftButton)
    assert json.loads((video.parent / "fly01_annotations.json").read_text()) == {}
    win.close()


def test_backspace_deletes_like_delete(app, video):
    win = _shown(TrackVizWindow(str(video), _preds()))
    win.set_frame(4)
    QTest.keyClick(win, QtCore.Qt.Key_S)
    assert "4" in win._annotations
    QTest.keyClick(win, QtCore.Qt.Key_Backspace)
    assert "4" not in win._annotations
    win.close()


def test_timeline_click_seeks_and_shows_markers(app, video):
    win = _shown(TrackVizWindow(str(video), _preds()))
    win.set_frame(7)
    QTest.keyClick(win, QtCore.Qt.Key_S)
    assert [f for f, _ in win.slider._markers] == [7]
    t = win.slider._track_rect()
    QTest.mouseClick(win.slider, QtCore.Qt.LeftButton, pos=QtCore.QPoint(int(t.right()) - 1, win.slider.height() // 2))
    assert win._current_frame == win.max_frames - 1
    win.close()


def test_jump_box_enter_seeks(app, video):
    win = _shown(TrackVizWindow(str(video), _preds()))
    win.jump_box.setFocus()
    win.jump_box.lineEdit().selectAll()
    QTest.keyClicks(win.jump_box, "17")
    QTest.keyClick(win.jump_box, QtCore.Qt.Key_Return)
    assert win._current_frame == 17
    win.close()


def test_drawing_a_box_in_labeling_mode(app, video):
    project = project_from_dict({"name": "mice", "classes": ["Rearing", "Grooming"]})
    win = _shown(TrackVizWindow(project=project))
    win.load_from_video_path(video)
    assert win.chk_edit.isChecked()                # labeling mode turns edit mode on
    assert "LABELING" in win.lbl_mode.text()
    win.set_frame(3)
    canvas = win.image_label
    a = canvas._to_label(QtCore.QPointF(30, 30)).toPoint()
    b = canvas._to_label(QtCore.QPointF(90, 80)).toPoint()
    QTest.mousePress(canvas, QtCore.Qt.LeftButton, pos=a)
    QTest.mouseMove(canvas, b)
    QTest.mouseRelease(canvas, QtCore.Qt.LeftButton, pos=b)
    pending, kind, _ = canvas.get_pending()
    assert kind == "new" and pending is not None
    QTest.keyClick(win, QtCore.Qt.Key_1)
    QTest.keyClick(win, QtCore.Qt.Key_S)
    labels = json.loads((video.parent / "fly01_mice_labels.json").read_text())["labels"]
    assert labels["3"]["class"] == "grooming"
    x1, y1, x2, y2 = labels["3"]["bbox"]
    assert abs(x1 - 30) < 3 and abs(y1 - 30) < 3 and abs(x2 - 90) < 3 and abs(y2 - 80) < 3
    # The saved label is painted by the canvas in the class color.
    assert canvas._overlays.annotation is not None
    assert canvas._overlays.annotation[2] == project.classes[1].bgr
    win.close()


def test_overlay_toggle_hides_predictions_only(app, video):
    win = _shown(TrackVizWindow(str(video), _preds()))
    win.set_frame(2)
    assert len(win.image_label._overlays.predictions) == 1
    QTest.mouseClick(win.chk_overlay, QtCore.Qt.LeftButton)
    assert not win.chk_overlay.isChecked()
    assert win.image_label._overlays.predictions == []
    assert len(win.image_label._detections) == 1      # still hit-testable in edit mode
    win.close()
