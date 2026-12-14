"""Export labeling-project labels as a YOLO detection dataset.

For every label file of a project (``<video_stem>_<project>_labels.json``)
this writes one full-resolution image plus one YOLO ``.txt`` per labeled
frame::

    <out>/images/<video_stem>_<ClassName>_<frame>_heatmap.jpg
    <out>/labels/<video_stem>_<ClassName>_<frame>_heatmap.txt   # "<cls> cx cy w h" (normalized)
    <out>/data.yaml                                              # class index → name, project order
    <out>/manifest.csv                                           # one row per exported / skipped frame

Images are 6-frame motion heatmaps by default (``heatmap=False`` → raw frames,
named without ``_heatmap``).  Class indices follow the project's class order.

Adding to an existing dataset
-----------------------------
With ``match_dataset`` pointing at an existing split YOLO dataset
(``train/``, ``val/``, ``test/`` each with ``images/`` + ``labels/``, and a
``data.yaml``), the export instead writes ``<out>/<split>/images|labels``:

* frames from a video already in the dataset go to **that video's split**, so
  no video ends up in two splits;
* frames from videos the dataset has never seen go to ``<out>/unassigned/``
  for you to place;
* frames already in the dataset are skipped — including under a different
  class, which is reported so the conflict can be fixed in the dataset;
* the dataset's class names must match the project's classes index for index
  (the project may add classes after them).

The existing dataset is only read, never modified.

Splitting a new dataset
-----------------------
With ``split=(train, val, test)`` fractions the export writes
``<out>/train|val|test/images|labels`` and assigns **whole videos** to splits
(frames from one fly never end up in both train and val), aiming for the
requested fraction of frames in each split.  Assignment is deterministic for a
given ``seed``.

Videos that share a file name (e.g. every session saved as ``raw.mp4``) get
their parent folder's name as a prefix in image names, so files never collide.

The heatmap is computed exactly like the flyolo dataset builder
(``step2_build_datasets.py``): the newest frame of the window ending at the
labeled frame is the reference, earlier frames are thresholded absolute
differences, and the normalized accumulator is blended 60/40 over the color
reference.
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from trackviz.io.labels import LabelFileError, read_labels
from trackviz.io.project import Project, slugify

HEATMAP_FRAMES = 6
HEATMAP_THRESHOLD = 10
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
SPLITS = ("train", "val", "test")
UNASSIGNED = "unassigned"

# Frames further apart than this are reached by seeking instead of decoding forward.
_MAX_READ_GAP = 30


# ---------------------------------------------------------------------------
# Image + label primitives
# ---------------------------------------------------------------------------

def motion_heatmap(window_bgr: Sequence[np.ndarray], threshold: int = HEATMAP_THRESHOLD) -> np.ndarray:
    """Heatmap for a window of BGR frames ending at the labeled frame (flyolo-identical)."""
    ref_bgr = window_bgr[-1]
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    acc = np.zeros(ref_gray.shape, dtype=np.float32)
    for frame in window_bgr[:-1]:
        diff = cv2.absdiff(ref_gray, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        acc += mask.astype(np.float32)
    if acc.max() > 0:
        acc = (acc / acc.max() * 255).astype(np.uint8)
    else:
        acc = acc.astype(np.uint8)
    overlay = cv2.applyColorMap(acc, cv2.COLORMAP_HOT)
    return cv2.addWeighted(ref_bgr, 0.6, overlay, 0.4, 0)


def yolo_line(bbox_xyxy: Sequence[float], class_id: int, img_w: int, img_h: int) -> Optional[str]:
    """``"<cls> cx cy w h"`` normalized to the image, or None if the box is unusable."""
    ax, ay, bx, by = (float(v) for v in bbox_xyxy)
    # Boxes resized past their opposite edge in the viewer have swapped corners.
    x1, x2 = min(ax, bx), max(ax, bx)
    y1, y2 = min(ay, by), max(ay, by)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    xn, yn, wn, hn = cx / img_w, cy / img_h, w / img_w, h / img_h
    if not (0.0 <= xn <= 1.0 and 0.0 <= yn <= 1.0) or wn <= 0 or hn <= 0:
        return None
    return f"{class_id} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}\n"


def safe_class_name(class_name: str) -> str:
    """Class name as it appears in image file names (alphanumerics only)."""
    return re.sub(r"[^0-9A-Za-z]+", "", class_name) or "class"


def image_stem(video_stem: str, class_name: str, frame: int, heatmap: bool) -> str:
    return f"{video_stem}_{safe_class_name(class_name)}_{frame}" + ("_heatmap" if heatmap else "")


class _WindowReader:
    """Reads frame windows in increasing order, decoding forward instead of seeking where possible."""

    def __init__(self, video_path: Path) -> None:
        self.cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise OSError(f"Could not open video: {video_path}")
        self._buffer: Dict[int, np.ndarray] = {}
        self._pos = -1  # index of the next frame cap.read() returns

    def window(self, start: int, end: int) -> List[np.ndarray]:
        needed = [i for i in range(start, end + 1) if i not in self._buffer]
        if needed:
            first = needed[0]
            if self._pos < 0 or first < self._pos or first - self._pos > _MAX_READ_GAP:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            else:
                for _ in range(first - self._pos):
                    self.cap.read()
            self._pos = first
            for i in range(first, end + 1):
                ok, frame = self.cap.read()
                self._pos = i + 1
                if ok and frame is not None:
                    self._buffer[i] = frame
        for old in [k for k in self._buffer if k < start]:
            del self._buffer[old]
        return [self._buffer[i] for i in range(start, end + 1) if i in self._buffer]

    def close(self) -> None:
        self.cap.release()


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LabeledVideo:
    video: Path
    labels: Path


def find_labeled_videos(project: Project, paths: Iterable[Path]) -> Tuple[List[LabeledVideo], List[str]]:
    """Resolve videos / folders to (video, label file) pairs for *project*.

    Folders are searched recursively for the project's label files.  Returns
    the pairs plus human-readable problems (e.g. a label file without video).
    """
    suffix = f"_{slugify(project.name)}_labels.json"
    found: Dict[Path, LabeledVideo] = {}
    problems: List[str] = []
    for p in paths:
        p = Path(p).expanduser()
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES:
            lab = project.labels_path(p)
            if lab.exists():
                found[lab.resolve()] = LabeledVideo(p, lab)
            else:
                problems.append(f"{p.name}: no labels for project '{project.name}' ({lab.name})")
        elif p.is_dir():
            for lab in sorted(p.rglob(f"*{suffix}")):
                # A project whose slug ends with ours (``fly_regurgitation`` vs
                # ``regurgitation``) matches the glob too; skip its files.
                try:
                    owner = read_labels(lab).project
                except LabelFileError as e:
                    problems.append(f"{lab}: {e}")
                    continue
                if owner is not None and slugify(owner) != slugify(project.name):
                    continue
                stem = lab.name[: -len(suffix)]
                videos = _videos_with_stem(lab.parent, stem)
                if videos:
                    found[lab.resolve()] = LabeledVideo(videos[0], lab)
                else:
                    problems.append(f"{lab}: no matching video next to it")
        else:
            problems.append(f"{p}: not a video file or folder")
    return sorted(found.values(), key=lambda lv: str(lv.video)), problems


def _videos_with_stem(folder: Path, stem: str) -> List[Path]:
    """Videos in *folder* named *stem* with any-case video suffix, in VIDEO_SUFFIXES order."""
    by_suffix = {f.suffix.lower(): f for f in folder.iterdir()
                 if f.stem == stem and f.suffix.lower() in VIDEO_SUFFIXES and f.is_file()}
    return [by_suffix[s] for s in VIDEO_SUFFIXES if s in by_suffix]


def unique_stems(videos: Sequence[LabeledVideo]) -> Dict[Path, str]:
    """Name used for each video in image files: its stem, prefixed with the parent
    folder's name when several videos share a stem (e.g. ``20260317_raw``)."""
    counts = Counter(lv.video.stem for lv in videos)
    names: Dict[Path, str] = {}
    for lv in videos:
        stem = lv.video.stem
        names[lv.video] = f"{lv.video.parent.name}_{stem}" if counts[stem] > 1 else stem
    taken = Counter(names.values())
    clashes = sorted(n for n, c in taken.items() if c > 1)
    if clashes:
        raise ValueError(f"Videos still share a name after adding their folder name: {', '.join(clashes)}. "
                         "Rename them so each video name is unique.")
    return names


def _align_names_to_dataset(videos: Sequence[LabeledVideo], names: Dict[Path, str],
                            dataset: "ExistingDataset") -> Dict[Path, str]:
    """Reuse the name a video already has in *dataset*.

    :func:`unique_stems` only adds the folder prefix when stems collide within
    one export, so the same video can be ``raw`` in one run and ``sessA_raw`` in
    the next.  Without this, a known video would look new and its frames could
    land in a second split.
    """
    known = dataset.video_splits
    aligned = dict(names)
    ambiguous: List[str] = []
    for lv in videos:
        name, stem = names[lv.video], lv.video.stem
        prefixed = f"{lv.video.parent.name}_{stem}"
        if name in known:
            continue
        if name == stem and prefixed in known:
            aligned[lv.video] = prefixed          # dataset saw it alongside a same-named video
        elif name == prefixed and stem in known:
            ambiguous.append(str(lv.video))       # several videos now share the bare name
    if ambiguous:
        raise ValueError(
            f"{dataset.root.name} already has frames from a video with the same file name as "
            f"several videos in this export, so it's unclear which one it was: "
            f"{', '.join(ambiguous)}. Export the matching video on its own (or rename the videos)."
        )
    taken = Counter(aligned.values())
    clashes = sorted(n for n, c in taken.items() if c > 1)
    if clashes:
        raise ValueError(f"Videos would share a name in {dataset.root.name}: {', '.join(clashes)}. "
                         "Rename them so each video name is unique.")
    return aligned


def assign_splits(frame_counts: Dict[str, int], fractions: Dict[str, float],
                  seed: int = 0) -> Dict[str, str]:
    """Assign whole videos to splits so each split gets about its fraction of frames.

    *frame_counts* maps video name → number of frames to export; *fractions*
    maps split name → fraction (splits with fraction 0 are left out).  Every
    split with a positive fraction gets at least one video.
    """
    splits = [s for s in SPLITS if fractions.get(s, 0) > 0]
    videos = [v for v, n in frame_counts.items() if n > 0]
    if len(videos) < len(splits):
        raise ValueError(
            f"Need at least {len(splits)} labeled videos to split into {'/'.join(splits)} "
            f"(found {len(videos)}). Splits are by video, so frames from one fly never "
            "land in both train and val — label frames from more videos."
        )
    total = sum(frame_counts[v] for v in videos)
    targets = {s: fractions[s] / sum(fractions[s2] for s2 in splits) * total for s in splits}
    rng = random.Random(seed)
    order = sorted(videos)
    rng.shuffle(order)
    order.sort(key=lambda v: -frame_counts[v])   # stable: ties keep the shuffled order

    assigned: Dict[str, str] = {}
    filled = {s: 0 for s in splits}
    for v in order:
        best = max(splits, key=lambda s: (targets[s] - filled[s]) / targets[s])
        assigned[v] = best
        filled[best] += frame_counts[v]

    # Guarantee every split has a video: move the smallest video out of the
    # split that holds the most videos.
    for s in splits:
        if s in assigned.values():
            continue
        donor = max((d for d in splits if d != s),
                    key=lambda d: sum(1 for x in assigned.values() if x == d))
        smallest = min((v for v, sp in assigned.items() if sp == donor), key=lambda v: frame_counts[v])
        assigned[smallest] = s
    return assigned


# ---------------------------------------------------------------------------
# Existing dataset
# ---------------------------------------------------------------------------

@dataclass
class ExistingDataset:
    root: Path
    names: List[str]
    video_splits: Dict[str, str] = field(default_factory=dict)   # video stem → split
    frames: Dict[Tuple[str, int], str] = field(default_factory=dict)  # (video stem, frame) → class
    heatmap: bool = True   # images are named *_heatmap.jpg

    @classmethod
    def load(cls, root: Path) -> "ExistingDataset":
        root = Path(root)
        data_yaml = root / "data.yaml"
        if not data_yaml.exists():
            raise ValueError(f"No data.yaml in {root}")
        with open(data_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        raw_names = data.get("names")
        if isinstance(raw_names, dict):
            names = [str(raw_names[k]) for k in sorted(raw_names, key=int)]
        elif isinstance(raw_names, list):
            names = [str(n) for n in raw_names]
        else:
            raise ValueError(f"{data_yaml}: missing 'names'")

        ds = cls(root=root, names=names)
        # Image names look like <video_stem>_<Class>_<frame>[_heatmap].jpg.
        # trackviz writes <Class> with non-alphanumerics stripped ("Behavior A"
        # → "BehaviorA"); other tools may keep the raw name. Accept both forms
        # and map either back to the data.yaml name.
        form_to_name: Dict[str, str] = {}
        for n in names:
            form_to_name.setdefault(n, n)
            form_to_name.setdefault(safe_class_name(n), n)
        forms = sorted(form_to_name, key=len, reverse=True)
        name_re = re.compile(
            r"^(?P<video>.+)_(?P<cls>" + "|".join(re.escape(f) for f in forms)
            + r")_(?P<frame>\d+)(?P<heat>_heatmap)?$"
        )
        n_heat = n_images = 0
        conflicts: Dict[str, set] = {}
        for split in SPLITS:
            img_dir = root / split / "images"
            if not img_dir.is_dir():
                continue
            for img in img_dir.iterdir():
                m = name_re.match(img.stem)
                if m is None:
                    continue
                n_images += 1
                n_heat += bool(m["heat"])
                video = m["video"]
                ds.frames[(video, int(m["frame"]))] = form_to_name[m["cls"]]
                ds.video_splits.setdefault(video, split)
                if ds.video_splits[video] != split:
                    conflicts.setdefault(video, {ds.video_splits[video]}).add(split)
        if conflicts:
            detail = "; ".join(f"{v}: {sorted(s)}" for v, s in sorted(conflicts.items()))
            raise ValueError(f"Videos appear in more than one split of {root}: {detail}")
        if not n_images:
            raise ValueError(f"No images named <video>_<Class>_<frame>[_heatmap].jpg under "
                             f"{root}/<train|val|test>/images")
        ds.heatmap = n_heat * 2 > n_images
        return ds

    def check_classes(self, project: Project) -> None:
        """The dataset's classes must be a prefix of the project's, index for index."""
        mismatched = [
            (i, ds_name, project.names[i] if i < len(project.names) else None)
            for i, ds_name in enumerate(self.names)
            if i >= len(project.names) or project.names[i] != ds_name
        ]
        if mismatched:
            lines = "\n".join(f"  {i}: dataset '{d}' vs project '{p}'" for i, d, p in mismatched)
            raise ValueError(
                "Project classes don't line up with the dataset's data.yaml — class indices "
                f"would be wrong:\n{lines}\nReorder the project's classes to match."
            )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

@dataclass
class ExportResult:
    exported: Counter = field(default_factory=Counter)   # (split, class name) → count
    skipped: Counter = field(default_factory=Counter)    # reason → count
    out_dir: Optional[Path] = None
    video_splits: Dict[str, str] = field(default_factory=dict)  # video name → split (new splits)

    @property
    def total_exported(self) -> int:
        return sum(self.exported.values())


def export_dataset(
    project: Project,
    videos: Sequence[LabeledVideo],
    out_dir: Path,
    *,
    heatmap: Optional[bool] = None,
    classes: Optional[Sequence[str]] = None,
    match_dataset: Optional[ExistingDataset] = None,
    split: Optional[Sequence[float]] = None,
    seed: int = 0,
    dry_run: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> ExportResult:
    """Write images + YOLO labels for *videos* into *out_dir* (see module docstring).

    *classes* limits the export to those class names or keys.  *heatmap*
    defaults to the project's ``export.heatmap`` setting.  *split* is
    ``(train, val, test)`` fractions for a new video-grouped split (see the
    module docstring); it can't be combined with *match_dataset*.
    """
    heatmap = project.export_heatmap if heatmap is None else heatmap
    out_dir = Path(out_dir)
    say = progress or (lambda msg: None)

    wanted: Optional[set] = None
    if classes:
        wanted = set()
        for c in classes:
            idx = project.index_of(c)
            if idx is None:
                idx = next((i for i, n in enumerate(project.names) if n.lower() == c.lower()), None)
            if idx is None:
                raise ValueError(f"Unknown class '{c}'. Project classes: {', '.join(project.names)}")
            wanted.add(project.classes[idx].key)

    fractions: Optional[Dict[str, float]] = None
    if split is not None:
        if match_dataset is not None:
            raise ValueError("Use either a new split or --match-dataset, not both.")
        vals = list(split) + [0.0] * (3 - len(split))
        if len(vals) != 3 or any(f < 0 for f in vals) or vals[0] <= 0 or vals[1] <= 0:
            raise ValueError("Split needs positive train and val fractions (test is optional).")
        if abs(sum(vals) - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must add up to 1 (got {sum(vals):g}).")
        fractions = dict(zip(SPLITS, vals))

    if match_dataset is not None:
        match_dataset.check_classes(project)
        if match_dataset.heatmap != heatmap:
            kind = "heatmap" if match_dataset.heatmap else "raw-frame"
            raise ValueError(f"{match_dataset.root.name} is a {kind} dataset; export with "
                             f"{'--heatmap' if match_dataset.heatmap else '--raw'} to match it.")
        if out_dir.resolve() == match_dataset.root.resolve():
            raise ValueError("Output folder must differ from the existing dataset (it is never modified).")

    if not dry_run:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError(f"Output folder {out_dir} is not empty.")
        out_dir.mkdir(parents=True, exist_ok=True)

    result = ExportResult(out_dir=out_dir)
    manifest_rows: List[dict] = []
    names = unique_stems(videos)
    if match_dataset is not None:
        names = _align_names_to_dataset(videos, names, match_dataset)
    label_files = {lv.video: read_labels(lv.labels) for lv in videos}

    video_splits: Dict[str, str] = {}
    if fractions is not None:
        counts = {
            names[lv.video]: sum(
                1 for frame, lab in label_files[lv.video].labels.items()
                if project.index_of(lab.cls) is not None
                and (wanted is None or lab.cls in wanted)
                and not (heatmap and frame < 1)
            )
            for lv in videos
        }
        video_splits = assign_splits(counts, fractions, seed)
    result.video_splits = video_splits

    for lv in videos:
        label_file = label_files[lv.video]
        name = names[lv.video]
        split = ""
        if match_dataset is not None:
            split = match_dataset.video_splits.get(name, UNASSIGNED)
        elif fractions is not None:
            split = video_splits.get(name, "")   # "" only if nothing is exportable

        jobs = []
        for frame, lab in sorted(label_file.labels.items()):
            idx = project.index_of(lab.cls)
            row = {"video": str(lv.video), "frame": frame, "class": lab.cls, "split": split,
                   "image": "", "status": ""}
            manifest_rows.append(row)
            if idx is None:
                row["status"] = "skipped: class not in project"
            elif wanted is not None and lab.cls not in wanted:
                row["status"] = "skipped: class not selected"
            elif heatmap and frame < 1:
                row["status"] = "skipped: no earlier frames for heatmap"
            else:
                stem = image_stem(name, project.classes[idx].name, frame, heatmap)
                row["image"] = f"{stem}.jpg"
                in_dataset = (match_dataset.frames.get((name, frame))
                              if match_dataset is not None else None)
                if in_dataset is None:
                    jobs.append((frame, idx, lab.bbox, stem, row))
                elif in_dataset == project.classes[idx].name:
                    row["status"] = "skipped: already in dataset"
                else:
                    row["status"] = f"skipped: in dataset as {in_dataset}"
            if row["status"]:
                result.skipped[row["status"]] += 1

        if not jobs:
            continue
        say(f"{lv.video.name}: {len(jobs)} frames" + (f" → {split}" if split else ""))
        if dry_run:
            for _, idx, _, _, row in jobs:
                row["status"] = "would export"
                result.exported[(split, project.classes[idx].name)] += 1
            continue

        try:
            reader = _WindowReader(lv.video)
        except OSError:
            # One unreadable video shouldn't abort the export halfway through.
            say(f"{lv.video.name}: could not open video — skipped")
            for _, _, _, _, row in jobs:
                _skip(row, result, "skipped: video could not be opened")
            continue
        base = out_dir / split if split else out_dir
        try:
            (base / "images").mkdir(parents=True, exist_ok=True)
            (base / "labels").mkdir(parents=True, exist_ok=True)
            for frame, idx, bbox, stem, row in jobs:
                start = max(0, frame - HEATMAP_FRAMES + 1) if heatmap else frame
                window = reader.window(start, frame)
                if not window or len(window) != frame - start + 1:
                    _skip(row, result, "skipped: frame read failed")
                    continue
                image = motion_heatmap(window) if heatmap else window[-1]
                h, w = image.shape[:2]
                line = yolo_line(bbox, idx, w, h)
                if line is None:
                    _skip(row, result, "skipped: box outside image")
                    continue
                if not cv2.imwrite(str(base / "images" / f"{stem}.jpg"), image):
                    _skip(row, result, "skipped: image write failed")
                    continue
                (base / "labels" / f"{stem}.txt").write_text(line, encoding="utf-8")
                row["status"] = "exported"
                result.exported[(split, project.classes[idx].name)] += 1
        finally:
            reader.close()

    if not dry_run:
        if match_dataset is not None:
            layout = list(SPLITS)
        elif fractions is not None:
            layout = [s for s in SPLITS if fractions[s] > 0]
        else:
            layout = []
        _write_data_yaml(out_dir / "data.yaml", project, layout)
        with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["video", "frame", "class", "split", "image", "status"])
            writer.writeheader()
            writer.writerows(manifest_rows)
    return result


def _skip(row: dict, result: ExportResult, reason: str) -> None:
    row["status"] = reason
    result.skipped[reason] += 1


def _write_data_yaml(path: Path, project: Project, splits: Sequence[str]) -> None:
    # No ``path:`` key: ultralytics then resolves the image folders relative to
    # this file, so training works from any working directory.
    lines = ["# Written by trackviz export-dataset"]
    if splits:
        lines += [f"{s}: {s}/images" for s in splits]
    else:
        lines += ["train: images", "val: images"]
    lines += [f"nc: {len(project.classes)}", "names:"]
    lines += [f"  {i}: '{c.name}'" for i, c in enumerate(project.classes)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
