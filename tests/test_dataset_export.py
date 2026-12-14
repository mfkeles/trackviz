import csv

import cv2
import numpy as np
import pytest

from trackviz.io.labels import Label, LabelFile, write_labels
from trackviz.io.project import project_from_dict
from trackviz.render.dataset import (
    ExistingDataset,
    assign_splits,
    export_dataset,
    find_labeled_videos,
    motion_heatmap,
    yolo_line,
)

W, H = 64, 48


def _project(extra=()):
    return project_from_dict({"name": "flies", "classes": ["Grooming", "Feeding", *extra]})


def _video(path, n=20):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
    for i in range(n):
        frame = np.full((H, W, 3), 40, np.uint8)
        cv2.rectangle(frame, (2 + 2 * i, 10), (12 + 2 * i, 20), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def _labeled(tmp_path, project, labels, name="fly01"):
    video = _video(tmp_path / f"{name}.avi")
    write_labels(project.labels_path(video), LabelFile(labels=labels), project)
    return video


def _dataset(root, entries, names=("Grooming", "Feeding")):
    """entries: (split, image stem) pairs."""
    (root).mkdir(parents=True)
    (root / "data.yaml").write_text(
        "nc: %d\nnames:\n" % len(names) + "".join(f"  {i}: '{n}'\n" for i, n in enumerate(names))
    )
    for split, stem in entries:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "images" / f"{stem}.jpg").write_bytes(b"")
    return ExistingDataset.load(root)


def test_yolo_line_matches_flyolo_format():
    assert yolo_line([10, 20, 30, 60], 3, 100, 100) == "3 0.200000 0.400000 0.200000 0.400000\n"
    assert yolo_line([10, 20, 10, 60], 0, 100, 100) is None      # zero width
    assert yolo_line([150, 20, 170, 60], 0, 100, 100) is None    # center outside


def test_heatmap_marks_past_positions_on_current_frame():
    frames = []
    for x in range(6):
        f = np.zeros((10, 20, 3), np.uint8)
        f[4:6, 2 * x:2 * x + 2] = 200
        frames.append(f)
    heat = motion_heatmap(frames)
    assert heat.shape == frames[-1].shape
    assert heat[5, 0].sum() > 0          # oldest position lights up
    assert heat[5, 19].sum() == 0        # untouched background stays black


def test_flat_export_writes_images_labels_yaml_manifest(tmp_path):
    project = _project()
    video = _labeled(tmp_path, project, {
        0: Label("grooming", [1, 1, 5, 5]),      # no earlier frames → skipped for heatmaps
        8: Label("feeding", [16, 10, 28, 20]),
        12: Label("grooming", [20, 10, 32, 20]),
    })
    videos, problems = find_labeled_videos(project, [tmp_path])
    assert problems == [] and [lv.video for lv in videos] == [video]

    out = tmp_path / "out"
    res = export_dataset(project, videos, out)
    assert res.total_exported == 2
    assert res.skipped == {"skipped: no earlier frames for heatmap": 1}
    assert sorted(p.name for p in (out / "images").iterdir()) == [
        "fly01_Feeding_8_heatmap.jpg", "fly01_Grooming_12_heatmap.jpg"]
    assert (out / "labels" / "fly01_Feeding_8_heatmap.txt").read_text().startswith("1 ")
    assert cv2.imread(str(out / "images" / "fly01_Feeding_8_heatmap.jpg")).shape == (H, W, 3)
    assert "  1: 'Feeding'" in (out / "data.yaml").read_text()
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    assert [r["status"] for r in rows] == [
        "skipped: no earlier frames for heatmap", "exported", "exported"]

    raw = export_dataset(project, videos, tmp_path / "raw", heatmap=False)
    assert raw.total_exported == 3
    assert (tmp_path / "raw" / "images" / "fly01_Grooming_0.jpg").exists()


def test_class_filter_and_unknown_class(tmp_path):
    project = _project(["Regurgitation"])
    _labeled(tmp_path, project, {5: Label("grooming", [1, 1, 5, 5]),
                                 6: Label("regurgitation", [1, 1, 5, 5])})
    videos, _ = find_labeled_videos(project, [tmp_path])
    res = export_dataset(project, videos, tmp_path / "out", classes=["Regurgitation"])
    assert res.exported == {("", "Regurgitation"): 1}
    assert res.skipped == {"skipped: class not selected": 1}
    with pytest.raises(ValueError, match="Unknown class 'Nope'"):
        export_dataset(project, videos, tmp_path / "out2", classes=["Nope"])


def test_match_dataset_inherits_splits_and_skips_existing(tmp_path):
    project = _project(["Regurgitation"])
    labels = {
        5: Label("grooming", [1, 1, 5, 5]),        # already in dataset, same class
        6: Label("regurgitation", [1, 1, 5, 5]),   # in dataset as Feeding → conflict
        7: Label("regurgitation", [1, 1, 5, 5]),   # new
    }
    _labeled(tmp_path, project, labels, name="fly01")
    _labeled(tmp_path, project, {9: Label("regurgitation", [1, 1, 5, 5])}, name="fly02")
    ds = _dataset(tmp_path / "ds", [
        ("val", "fly01_Grooming_5_heatmap"),
        ("val", "fly01_Feeding_6_heatmap"),
        ("train", "other_Grooming_3_heatmap"),
    ])
    assert ds.video_splits == {"fly01": "val", "other": "train"}

    videos, _ = find_labeled_videos(project, [tmp_path])
    out = tmp_path / "out"
    res = export_dataset(project, videos, out, match_dataset=ds)
    assert res.exported == {("val", "Regurgitation"): 1, ("unassigned", "Regurgitation"): 1}
    assert res.skipped == {"skipped: already in dataset": 1, "skipped: in dataset as Feeding": 1}
    assert (out / "val" / "labels" / "fly01_Regurgitation_7_heatmap.txt").read_text().startswith("2 ")
    assert (out / "unassigned" / "images" / "fly02_Regurgitation_9_heatmap.jpg").exists()
    assert "train: train/images" in (out / "data.yaml").read_text()
    # The existing dataset is untouched.
    assert sorted(p.name for p in (tmp_path / "ds" / "val" / "images").iterdir()) == [
        "fly01_Feeding_6_heatmap.jpg", "fly01_Grooming_5_heatmap.jpg"]


def test_match_dataset_safety_checks(tmp_path):
    project = _project()
    _labeled(tmp_path, project, {5: Label("grooming", [1, 1, 5, 5])})
    videos, _ = find_labeled_videos(project, [tmp_path])

    swapped = _dataset(tmp_path / "swapped", [("train", "x_Feeding_1_heatmap")],
                       names=("Feeding", "Grooming"))
    with pytest.raises(ValueError, match="don't line up"):
        export_dataset(project, videos, tmp_path / "o1", match_dataset=swapped)

    ds = _dataset(tmp_path / "ds", [("train", "x_Grooming_1_heatmap")])
    with pytest.raises(ValueError, match="heatmap dataset"):
        export_dataset(project, videos, tmp_path / "o2", match_dataset=ds, heatmap=False)
    with pytest.raises(ValueError, match="never modified"):
        export_dataset(project, videos, tmp_path / "ds", match_dataset=ds)

    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("")
    with pytest.raises(ValueError, match="not empty"):
        export_dataset(project, videos, tmp_path / "full")


def test_video_in_two_splits_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="more than one split"):
        _dataset(tmp_path / "ds", [("train", "v_Grooming_1_heatmap"), ("val", "v_Grooming_2_heatmap")])


# ---------------------------------------------------------------------------
# --split
# ---------------------------------------------------------------------------

def _box():
    return [1, 1, 5, 5]


def test_split_keeps_each_video_in_one_split(tmp_path):
    project = _project(["Regurgitation"])
    sizes = {"fly01": 6, "fly02": 4, "fly03": 3, "fly04": 2, "fly05": 2}
    for name, n in sizes.items():
        _labeled(tmp_path, project,
                 {f: Label("regurgitation" if f % 2 else "grooming", _box()) for f in range(1, n + 1)},
                 name=name)
    videos, _ = find_labeled_videos(project, [tmp_path])
    out = tmp_path / "out"
    res = export_dataset(project, videos, out, split=[0.8, 0.2])

    assert set(res.video_splits) == set(sizes)
    assert set(res.video_splits.values()) == {"train", "val"}
    for split in ("train", "val"):
        stems = {p.name.split("_")[0] for p in (out / split / "images").iterdir()}
        assert stems == {v for v, s in res.video_splits.items() if s == split}
    assert not (out / "images").exists() and not (out / "test").exists()
    text = (out / "data.yaml").read_text()
    assert "train: train/images" in text and "val: val/images" in text
    assert "test:" not in text and "path:" not in text
    assert res.total_exported == sum(sizes.values())
    # Deterministic for a seed.
    again = export_dataset(project, videos, tmp_path / "again", split=[0.8, 0.2], dry_run=True)
    assert again.video_splits == res.video_splits


def test_split_with_test_and_validation(tmp_path):
    project = _project()
    for i in range(3):
        _labeled(tmp_path, project, {1: Label("grooming", _box())}, name=f"fly0{i}")
    videos, _ = find_labeled_videos(project, [tmp_path])
    res = export_dataset(project, videos, tmp_path / "out", split=[0.7, 0.15, 0.15])
    assert sorted(res.video_splits.values()) == ["test", "train", "val"]
    assert "test: test/images" in (tmp_path / "out" / "data.yaml").read_text()

    with pytest.raises(ValueError, match="add up to 1"):
        export_dataset(project, videos, tmp_path / "bad", split=[0.8, 0.1])
    with pytest.raises(ValueError, match="positive train and val"):
        export_dataset(project, videos, tmp_path / "bad", split=[1.0])
    ds = _dataset(tmp_path / "ds", [("train", "x_Grooming_1_heatmap")])
    with pytest.raises(ValueError, match="not both"):
        export_dataset(project, videos, tmp_path / "bad", split=[0.8, 0.2], match_dataset=ds)


def test_split_needs_a_video_per_split(tmp_path):
    project = _project()
    _labeled(tmp_path, project, {1: Label("grooming", _box()), 2: Label("feeding", _box())})
    videos, _ = find_labeled_videos(project, [tmp_path])
    with pytest.raises(ValueError, match="at least 2 labeled videos"):
        export_dataset(project, videos, tmp_path / "out", split=[0.8, 0.2])


def test_assign_splits_fills_every_split():
    assert assign_splits({"a": 500, "b": 10}, {"train": 0.8, "val": 0.2}) == {"a": "train", "b": "val"}
    got = assign_splits({"a": 100, "b": 90, "c": 80}, {"train": 0.7, "val": 0.15, "test": 0.15})
    assert sorted(got.values()) == ["test", "train", "val"]


def test_same_video_names_get_folder_prefix(tmp_path):
    project = _project()
    for session in ("20260317", "20260402"):
        (tmp_path / session).mkdir()
        _labeled(tmp_path / session, project, {3: Label("grooming", _box())}, name="raw")
    videos, _ = find_labeled_videos(project, [tmp_path])
    out = tmp_path / "out"
    res = export_dataset(project, videos, out, split=[0.5, 0.5])
    assert sorted(res.video_splits) == ["20260317_raw", "20260402_raw"]
    names = sorted(p.name for s in ("train", "val") for p in (out / s / "images").iterdir())
    assert names == ["20260317_raw_Grooming_3_heatmap.jpg", "20260402_raw_Grooming_3_heatmap.jpg"]


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------

def test_yolo_line_normalizes_swapped_corners():
    # A box dragged past its opposite edge in the viewer stores x1 > x2 / y1 > y2.
    assert yolo_line([30, 60, 10, 20], 3, 100, 100) == yolo_line([10, 20, 30, 60], 3, 100, 100)


def test_match_dataset_reads_sanitized_class_names(tmp_path):
    # trackviz writes "Behavior A" as "BehaviorA" in image names; re-matching
    # its own export must recognize those images.
    names = ("Behavior A", "Feeding")
    project = project_from_dict({"name": "flies", "classes": list(names)})
    ds = _dataset(tmp_path / "ds", [("val", "fly01_BehaviorA_5_heatmap"),
                                    ("train", "fly02_Behavior A_3_heatmap")], names=names)
    assert ds.frames == {("fly01", 5): "Behavior A", ("fly02", 3): "Behavior A"}
    assert ds.video_splits == {"fly01": "val", "fly02": "train"}

    _labeled(tmp_path, project, {5: Label("behavior_a", [1, 1, 5, 5]),
                                 6: Label("behavior_a", [1, 1, 5, 5])}, name="fly01")
    videos, _ = find_labeled_videos(project, [tmp_path])
    res = export_dataset(project, videos, tmp_path / "out", match_dataset=ds)
    assert res.skipped == {"skipped: already in dataset": 1}
    assert res.exported == {("val", "Behavior A"): 1}


def test_folder_discovery_ignores_other_projects_with_suffix_slug(tmp_path):
    ours = project_from_dict({"name": "regurgitation", "classes": ["Grooming"]})
    theirs = project_from_dict({"name": "fly_regurgitation", "classes": ["Grooming"]})
    video = _video(tmp_path / "fly01.avi")
    write_labels(theirs.labels_path(video), LabelFile(labels={3: Label("grooming", _box())}), theirs)
    _video(tmp_path / "fly01_fly.avi")   # would wrongly pair with the other project's labels
    videos, problems = find_labeled_videos(ours, [tmp_path])
    assert videos == [] and problems == []


def test_folder_discovery_accepts_uppercase_video_suffix(tmp_path):
    project = _project()
    video = _video(tmp_path / "fly01.avi").rename(tmp_path / "fly01.AVI")
    write_labels(project.labels_path(video), LabelFile(labels={3: Label("grooming", _box())}), project)
    videos, problems = find_labeled_videos(project, [tmp_path])
    assert problems == [] and [lv.video.name for lv in videos] == ["fly01.AVI"]


def test_unreadable_video_is_skipped_not_fatal(tmp_path):
    project = _project()
    good = _labeled(tmp_path, project, {3: Label("grooming", _box())}, name="fly01")
    bad = tmp_path / "fly02.avi"
    bad.write_bytes(b"not a video")
    write_labels(project.labels_path(bad), LabelFile(labels={3: Label("grooming", _box())}), project)
    videos, _ = find_labeled_videos(project, [tmp_path])
    assert {lv.video for lv in videos} == {good, bad}
    out = tmp_path / "out"
    res = export_dataset(project, videos, out)
    assert res.total_exported == 1
    assert res.skipped == {"skipped: video could not be opened": 1}
    assert (out / "manifest.csv").exists() and (out / "data.yaml").exists()


def test_match_dataset_finds_video_under_earlier_prefixed_name(tmp_path):
    # Exported together with another raw.mp4 → named "sessA_raw" in the dataset.
    # Re-exporting sessA alone (bare name "raw") must still find its split.
    project = _project()
    (tmp_path / "sessA").mkdir()
    _labeled(tmp_path / "sessA", project, {3: Label("grooming", _box()),
                                           4: Label("grooming", _box())}, name="raw")
    ds = _dataset(tmp_path / "ds", [("train", "sessA_raw_Grooming_3_heatmap")])
    videos, _ = find_labeled_videos(project, [tmp_path / "sessA"])
    out = tmp_path / "out"
    res = export_dataset(project, videos, out, match_dataset=ds)
    assert res.skipped == {"skipped: already in dataset": 1}
    assert res.exported == {("train", "Grooming"): 1}
    assert (out / "train" / "images" / "sessA_raw_Grooming_4_heatmap.jpg").exists()


def test_match_dataset_rejects_ambiguous_bare_name(tmp_path):
    project = _project()
    for session in ("sessA", "sessB"):
        (tmp_path / session).mkdir()
        _labeled(tmp_path / session, project, {3: Label("grooming", _box())}, name="raw")
    ds = _dataset(tmp_path / "ds", [("train", "raw_Grooming_3_heatmap")])
    videos, _ = find_labeled_videos(project, [tmp_path])
    with pytest.raises(ValueError, match="unclear which one"):
        export_dataset(project, videos, tmp_path / "out", match_dataset=ds)


def test_cli_reports_os_errors_cleanly(tmp_path, monkeypatch):
    import sys
    from trackviz.cli.main import main
    project_yaml = tmp_path / "flies.yaml"
    project_yaml.write_text("name: flies\nclasses: [Grooming, Feeding]\n")
    _labeled(tmp_path, _project(), {3: Label("grooming", _box())})
    out_file = tmp_path / "out.txt"
    out_file.write_text("")   # --out pointing at a file → OSError from iterdir()
    monkeypatch.setattr(sys, "argv", ["trackviz", "export-dataset", "--project", str(project_yaml),
                                      "--out", str(out_file), str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert str(exc.value).startswith("[trackviz]")
