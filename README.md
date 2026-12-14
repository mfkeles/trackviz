# trackviz

A Python package for **scrubbing, playing, and annotating** videos with model predictions (bboxes + track IDs + confidences) frame-by-frame.

## Install

trackviz is installed with [uv](https://docs.astral.sh/uv/), which handles Python versions, venvs, and dependencies for you.

**Install uv first:** 

`curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS / Linux) or 

`powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows).

**As a CLI tool (recommended for end users):**

```bash
uv tool install git+https://github.com/mfkeles/trackviz.git
```

This installs `trackviz` into an isolated environment and puts the `trackviz` command on your PATH. Launch the viewer with:

```bash
trackviz gui
```

**From source (for development):**

```bash
git clone https://github.com/mfkeles/trackviz.git
cd trackviz
uv sync
uv run trackviz gui
```

### Updating

To pull in new changes from the repo:

```bash
uv tool upgrade trackviz
```

To remove: `uv tool uninstall trackviz`.

(If you installed from source instead, run `git pull && uv sync` in your clone.)

### Optional: FFmpeg for video export

The "Export Video" feature uses `ffmpeg` if it's on your PATH (H.264 with tunable CRF). Without it, export falls back to OpenCV's encoder, which works but produces larger files and has fewer codec options.

```bash
brew install ffmpeg      # macOS
sudo apt install ffmpeg  # Debian/Ubuntu
```

## Quick start

```bash
trackviz view path/to/video.mp4 --preds path/to/preds.npz
```

## GUI (drag & drop)

Open the viewer with no arguments, then drag a video file into the window (or use **File → Open Video…**):

```bash
trackviz gui
```

The window has a toolbar (**Overlay**, **Heatmap**, **Edit**, **Snapshot**, **Export…**), the video with a timeline underneath, and a sidebar with the class list, the annotations and a shortcut reference. Labeled frames show up as colored ticks on the timeline; hover a tick to see its label, click anywhere on the timeline to jump there, and type a frame number into the frame box (Enter) to go straight to it.

When you drop `my_video.mp4`, trackviz will look in the same folder for matching files. It supports several workflows:

### 1. Flyloop YOLO Workflow (Single File)
Optimized for behavioral neuroscience experiments using the `flyloop` system.
- Looks for `<run_id>_yolo_fast.pkl` (even if timestamps differ slightly).
- Overlays behavioral class names (e.g., "ProbPumping", "Grooming").
- Supports **Heatmap Mode**: Toggling this shows the real-time 6-frame motion heatmap used by the model during inference.

### 2. Standard NPZ Workflow
- `my_video.npz` or `my_video_preds.npz` containing bboxes, confidences, and track_ids.

### 3. Triplet Workflow (npy/csv)
- `my_video_bboxes.npy` or `my_video_bboxes.csv` (required)
- `my_video_confidences.npy` or `my_video_confidences.csv` (optional)
- `my_video_track_ids.npy` or `my_video_track_ids.csv` (optional)
- `my_video_metadata.npz` (optional)

It also supports the generic fallback names `bboxes.*`, `confidences.*`, `track_ids.*`, `metadata.npz`.

## Annotation System

trackviz includes a full frame-by-frame annotation workflow, including bounding box correction.

### Labeling frames

Each frame can have one annotation: a behavior class plus a bounding box. To label the current frame:

1. Click a behavior class in the sidebar's **Behavior** list (or press a number key `0`–`7`). Each row shows how many frames already carry that label.
2. Click **Save label** or press `S`.

When saved, the predicted bounding box for that frame is automatically stored alongside the class label.

Annotations are saved to `<video_stem>_annotations.json` next to the video file and reload automatically on the next session.

### Bounding box correction (Edit Mode)

Turn on **Edit** in the toolbar to interactively correct bounding boxes (the video gets an `EDIT` badge):

- **Select** an existing predicted or corrected box by clicking inside it.
- **Move** a selected box by dragging.
- **Resize** a selected box by dragging any of the 8 handles (corners + edge midpoints).
- **Draw** a new box by clicking and dragging on empty space.

After editing, press **Save label** (`S`) to save the annotation. The corrected box renders in **amber**; predicted boxes render in **green**. Corrected entries appear with a `✓` in the annotation list.

### Annotation list (sidebar)

All annotations are shown in the persistent sidebar list:
- **Click** any entry to jump to that frame; the frame you're on is highlighted.
- Select an entry and click **Delete** to remove it, or press `Del` / `Backspace` to delete the current frame's annotation.
- Deleting an annotation immediately updates the frame display.

### Hotkeys

| Key | Action |
|-----|--------|
| `0`–`7` | Select behavior class |
| `S` | Save annotation for current frame |
| `Space` | Play / Pause |
| `←` / `→` | Step one frame back / forward |
| `Del` / `Backspace` | Delete the current frame's annotation |
| `Esc` | Clear the box selection |
| `R` | Jump to a random unlabeled frame |
| `P` | Save a frame snapshot (SVG / PDF / PNG) |

## Labeling mode (custom behavior classes)

By default trackviz runs in **visualization / fine-tuning mode** with the built-in fly classes described above. **Labeling mode** lets you define your own behavior classes in a small YAML *project* file. This works for any animal and any set of behaviors, and model predictions are optional.

Create a starter project, edit its class list, then open it:

```bash
trackviz new-project regurgitation.yaml        # writes a commented template here
trackviz new-project mouse_study               # bare name → ~/.config/trackviz/projects/mouse_study.yaml
trackviz gui --project regurgitation.yaml      # a path…
trackviz gui --project mouse_study             # …or a name from your projects folder
```

In the GUI you can also use **File → New Project… / Open Project… / Close Project**.

```yaml
name: mouse_study
classes:
  - name: Rearing                 # only `name` is required
  - name: Grooming
    key: grooming                 # stable id saved in label files (default: name in snake_case)
    color: "#009E73"              # box color (default: colorblind-safe palette)
    hotkey: 2                     # number key 0–9 (default: next free digit; null for none)
    model_class: 2                # the model's class index for this behavior (optional)
export:
  heatmap: true                   # training export uses motion heatmaps (false = raw frames)
```

See [`examples/fly_regurgitation.yaml`](examples/fly_regurgitation.yaml) for the fly classes plus a new *Regurgitation* class.

How labeling mode differs:

- **Every label needs a box.** Draw one in Edit Mode (on by default here), or select a predicted box. If you re-class a frame that's already labeled, its existing box is kept.
- **Boxes use each class's color**, and the label shows the project's class name. Predictions still show the model's names in green.
- **`model_class` links your classes to the model.** A frame the model predicts as class 2 pre-selects whichever class has `model_class: 2`. Classes without it, like Regurgitation, are picked by hand. Without predictions, nothing is pre-selected.
- **Labels are saved separately** to `<video_stem>_<project>_labels.json`, keyed by class `key`. Renaming, recoloring or reordering classes is always safe. If you remove a class that still has labels, trackviz asks you to move those labels to another class before it opens the video, and keeps a `.bak` copy of the previous file.
- The fine-tuning file `<video_stem>_annotations.json` is never touched in labeling mode.
- **Importing existing annotations:** the first time you open a video in a project, if it has a `<video_stem>_annotations.json` from visualization mode, trackviz offers to copy those annotations into the project. Classes are matched by name, and any class the project doesn't have goes through the same reassignment prompt. Entries without a box are listed so you can redo them. The original file is not changed.

### Exporting training data (YOLO)

`trackviz export-dataset` turns a project's labels into a YOLO detection dataset. It writes one full-resolution image per labeled frame and one `.txt` file with its box (`<class> cx cy w h`, normalized), plus `data.yaml` and a `manifest.csv` that records what happened to every frame. Images are 6-frame motion heatmaps by default; use `--raw` for plain frames, or set `export: {heatmap: false}` in the project. Class numbers follow the order of the project's classes.

```bash
# New dataset from every labeled video under a folder
trackviz export-dataset --project fly_regurgitation.yaml --out ./regurg_dataset /path/to/Data

# Add only the new Regurgitation frames to an existing split dataset
trackviz export-dataset --project fly_regurgitation.yaml --classes Regurgitation \
    --match-dataset /path/to/sorted_data_heatmaps_fullres_with_twitching_defecation \
    --out ./regurg_additions --dry-run /path/to/Data
```

**New dataset with a train/val split** — add `--split` and whole videos are assigned to `train/`, `val/` (and `test/` if you give three fractions), so frames from one fly never end up in both. Fractions are of frames and must add up to 1; `--seed` changes the assignment. You need at least one labeled video per split.

```bash
trackviz export-dataset --project fly_regurgitation.yaml --split 0.8 0.2 --out ./regurg_dataset /path/to/videos
```

Videos that share a file name (e.g. every session saved as `raw.mp4`) get their folder name as a prefix in image names.

With `--match-dataset`, the existing dataset is only read, never modified. The output is laid out so you can copy it in:

- Frames from a video already in the dataset go to that video's `train/`, `val/` or `test/`, so no video ends up in two splits.
- Frames from new videos go to `unassigned/`; you decide their split.
- Frames already in the dataset are skipped. If a frame is in the dataset under a different class, it's reported in the manifest instead of being added a second time.
- The dataset's `data.yaml` classes must match the project's classes index for index. The project may add classes after them (e.g. Regurgitation as class 8), and the output `data.yaml` lists the full set.

Images and labels are generated the same way as in the flyolo dataset builder: same window, threshold, blend, JPEG quality and file names. On the same machine the output is byte-identical to flyolo's.

### Training a model

`trackviz train` trains a YOLO detector on a `--split` dataset with the flyolo paper settings (YOLO11-l, 800 px, rectangular batches, no hue/saturation augmentation so heatmap colors are preserved). It picks a CUDA GPU, Apple Silicon (MPS) or CPU automatically and prints the path to `best.pt` when done, which you can load in the tracking GUI.

```bash
pip install "trackviz[train]"        # or: uv sync --extra train
trackviz train ./regurg_dataset
```

Useful options: `--model` to start from other weights (e.g. an existing fly model to fine-tune), `--epochs` (default 200, stops early after `--patience` 100 epochs without improvement), `--batch` (default 16; lower it if the GPU runs out of memory), `--device`, `--out`. Runs are written to `<dataset>/runs/`. On a CUDA machine, install the CUDA build of PyTorch first (https://pytorch.org/get-started/locally/).

## Export video

Click **Export…** in the toolbar (or **File → Export Video…**) to render a segment of the current video to `.mp4` with overlays baked in.

Options in the dialog:
- **Output file** — auto-named from your settings (e.g. `myvideo_f0-36000_q8_s100_pa.mp4`). Edit freely or click **Browse…** to pick a path.
- **Quality** — 1 (small file) to 10 (high quality). Maps to H.264 CRF 32–15 when FFmpeg is available.
- **Output scale** — 0.1–1.0 multiplier of the source resolution.
- **Frame range** — export a segment instead of the whole file.
- **Include predictions** / **Include annotations** — toggle the green (model) and amber (user-corrected) boxes independently; in labeling mode, labels use their class colors. Uncheck both for a clean export.
- **Render as motion heatmap** — bakes the same 6-frame motion heatmap used in the viewer into the output.

Encoding runs in a background thread so the main viewer stays responsive; a progress bar shows frame-by-frame progress. Full-video exports longer than 20 minutes prompt for confirmation.

## Features for Long Videos

`trackviz` is optimized for ultra-long recordings (e.g., 16-hour experiments):
- **Sequential Decoding**: Uses sequential frame reading during playback to avoid high-latency seeks.
- **Sliding Window Cache**: Heatmap generation uses a frame cache to reduce decoding overhead by ~80%.
- **Smart Seek**: Intelligent frame management to maintain responsiveness during scrubbing.

## Supported prediction formats

1) **Dense per-frame arrays** (common when you have <=1 object per frame):

- `bboxes`: (T, 4) float32 in **xyxy** pixel coords
- `confidences`: (T,) float32
- `track_ids`: (T,) int/float
- Missing frames can be `NaN` bboxes/conf/ids.

2) **Ragged detections** (multiple objects per frame):

- `frame_idx`: (N,) int
- `bboxes`: (N, 4)
- `confidences`: (N,)
- `track_ids`: (N,)

## Notes

- Uses OpenCV to read frames and draw overlays; UI is PySide6.
- Random access is implemented via `cv2.CAP_PROP_POS_FRAMES` (fast on many codecs, but not all).


### CSV support

Custom exports can be loaded from CSV as well (bbox CSV with `Frame,x,y,w,h` or `Frame,x1,y1,x2,y2`; optional confidences and track ids).

If your bbox CSV uses YOLO-style `x,y,w,h` with `x/y` as the box center, pass `--yolo`:

```bash
trackviz view path/to/video.mp4 --preds path/to/folder --bboxes path/to/video_bboxes.csv --conf path/to/video_confidences.csv --yolo
```

For `.npy` bboxes, the drag-and-drop GUI auto-detects `xyxy` vs YOLO-style `xywh` and converts as needed.
