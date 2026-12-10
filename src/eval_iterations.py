"""
Quantitative comparison of the baseline and each development iteration on the same KITTI frames.

Runs every configuration on the identical frame range, saves the raw per-frame output, and
computes detection and tracking metrics that need no ground-truth labels:

  Detection   detections / frame, small (far) detections / frame, frames with >= 1 detection
  Tracking    unique IDs, track length, track continuity, fragmented tracks, short tracks,
              estimated ID switches (track breaks re-born at the same place), class flips

Usage (from the project root, with the venv that has ultralytics):
    python src/eval_iterations.py                 # all configs, all frames
    python src/eval_iterations.py --start 100     # same frame range as kitti_bev_demo.py
    python src/eval_iterations.py --only iter3    # one config
    python src/eval_iterations.py --metrics-only  # recompute metrics from saved CSVs

Outputs (outputs/eval/):
    <config>_raw.csv        one row per box: frame, track_id, class, conf, x1, y1, x2, y2
    metrics.csv / metrics.md  one row per config  (paste metrics.md into the report)
    track_lengths.png       track-length distribution per config (if matplotlib is installed)
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
IMAGE_DIR = ROOT / "data" / "kitti" / "image_00" / "data"
OUT = ROOT / "outputs" / "eval"

CLASSES = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck
CLASS_GROUP = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle",
               "bicycle": "bike", "motorcycle": "bike", "person": "person"}

# Iteration-3 ByteTrack overrides (same as kitti_bev_demo.py)
ITER3_TRACKER = {
    "track_high_thresh": 0.2, "new_track_thresh": 0.2, "track_low_thresh": 0.1,
    "fuse_score": False, "match_thresh": 0.85, "track_buffer": 45,
}

# name -> settings. tracker=None means detection only (no IDs).
CONFIGS = {
    "baseline": dict(label="Baseline: YOLO detection only", model="yolo11n.pt",
                     conf=0.3, imgsz=640, tracker=None),
    "iter1":    dict(label="Iter 1: + ByteTrack (defaults)", model="yolo11n.pt",
                     conf=0.3, imgsz=640, tracker="bytetrack.yaml"),
    "iter2":    dict(label="Iter 2: conf 0.1, imgsz 1280, YOLO11s", model="yolo11s.pt",
                     conf=0.1, imgsz=1280, tracker="bytetrack.yaml"),
    "iter3":    dict(label="Iter 3: tuned ByteTrack, YOLO11m", model="yolo11m.pt",
                     conf=0.1, imgsz=1280, tracker=ITER3_TRACKER),
}

# Metric settings
REPORT_CONF = 0.25      # detections counted at this confidence so configs are comparable
SMALL_BOX_PX = 25       # box height below this = small / far object
SHORT_TRACK = 5         # tracks shorter than this many frames count as "short"
SWITCH_GAP = 30         # a track born <= this many frames after another died ...
SWITCH_IOU = 0.2        # ... overlapping its last box by this IoU ...
SWITCH_DIST = 1.0       # ... or with centers closer than this x box size, same class group
                        #     -> counted as one estimated ID switch


# ------------------------------------------------------------------ running
def make_tracker_yaml(overrides, path):
    import ultralytics
    import yaml
    default = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    cfg = yaml.safe_load(open(default))
    cfg.update(overrides)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return str(path)


def run_config(name, cfg, images):
    import cv2
    from ultralytics import YOLO

    model_path = SRC / cfg["model"]
    model = YOLO(str(model_path) if model_path.exists() else cfg["model"])  # fresh tracker state
    tracker = cfg["tracker"]
    if isinstance(tracker, dict):
        tracker = make_tracker_yaml(tracker, OUT / f"{name}_bytetrack.yaml")

    rows = []
    for k, path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        kw = dict(classes=CLASSES, conf=cfg["conf"], imgsz=cfg["imgsz"], verbose=False)
        res = (model.track(frame, persist=True, tracker=tracker, **kw) if tracker
               else model.predict(frame, **kw))[0]
        b = res.boxes
        if b is None or len(b) == 0:
            continue
        ids = b.id.int().tolist() if (tracker and b.id is not None) else [-1] * len(b)
        for tid, c, p, (x1, y1, x2, y2) in zip(ids, b.cls.int().tolist(), b.conf.tolist(),
                                               b.xyxy.tolist()):
            rows.append([k, tid, model.names[c], round(p, 4),
                         round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
        if k % 50 == 0:
            print(f"  [{name}] frame {k}")

    with open(OUT / f"{name}_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "class", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(rows)


# ------------------------------------------------------------------ metrics
def load_raw(name):
    with open(OUT / f"{name}_raw.csv") as f:
        return [dict(frame=int(r["frame"]), tid=int(r["track_id"]), cls=r["class"],
                     conf=float(r["conf"]), box=tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")))
                for r in csv.DictReader(f)]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def close(a, b):
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5 < SWITCH_DIST * size


def compute_metrics(rows, n_frames):
    m = {}
    det = [r for r in rows if r["conf"] >= REPORT_CONF]
    per_frame = defaultdict(int)
    for r in det:
        per_frame[r["frame"]] += 1
    m["det_per_frame"] = len(det) / n_frames
    m["small_det_per_frame"] = sum(1 for r in det if r["box"][3] - r["box"][1] < SMALL_BOX_PX) / n_frames
    m["frames_with_det_pct"] = 100 * len(per_frame) / n_frames

    tracks = defaultdict(list)
    for r in rows:
        if r["tid"] >= 0:
            tracks[r["tid"]].append(r)
    if not tracks:
        return m
    for t in tracks.values():
        t.sort(key=lambda r: r["frame"])

    spans = {tid: t[-1]["frame"] - t[0]["frame"] + 1 for tid, t in tracks.items()}
    seen = {tid: len({r["frame"] for r in t}) for tid, t in tracks.items()}
    m["unique_ids"] = len(tracks)
    m["mean_track_len"] = mean(spans.values())
    m["median_track_len"] = median(spans.values())
    m["continuity_pct"] = 100 * sum(seen.values()) / sum(spans.values())  # frames seen / frames alive
    m["fragmented_tracks"] = sum(1 for tid in tracks if seen[tid] < spans[tid])
    m["short_tracks_pct"] = 100 * sum(1 for s in spans.values() if s < SHORT_TRACK) / len(tracks)
    m["class_flips"] = sum(sum(1 for a, b in zip(t, t[1:]) if a["cls"] != b["cls"])
                           for t in tracks.values())

    # Estimated ID switches: a new track appears where a recently ended track was last seen.
    ends = sorted(((t[-1]["frame"], tid) for tid, t in tracks.items()))
    used, switches = set(), 0
    for tid, t in sorted(tracks.items(), key=lambda kv: kv[1][0]["frame"]):
        start, first = t[0]["frame"], t[0]
        for end, old in ends:
            if old == tid or old in used or not 0 < start - end <= SWITCH_GAP:
                continue
            last = tracks[old][-1]
            if CLASS_GROUP.get(last["cls"]) != CLASS_GROUP.get(first["cls"]):
                continue
            if iou(last["box"], first["box"]) >= SWITCH_IOU or close(last["box"], first["box"]):
                switches += 1
                used.add(old)
                break
    m["est_id_switches"] = switches
    m["tracked_boxes"] = sum(len(t) for t in tracks.values())
    m["switches_per_1k"] = 1000 * switches / m["tracked_boxes"]
    return m


COLUMNS = [
    ("det_per_frame", "Detections / frame (conf >= 0.25)", "{:.2f}"),
    ("small_det_per_frame", f"Small (< {SMALL_BOX_PX} px) detections / frame", "{:.2f}"),
    ("frames_with_det_pct", "Frames with >= 1 detection (%)", "{:.1f}"),
    ("unique_ids", "Unique track IDs", "{:d}"),
    ("mean_track_len", "Mean track length (frames)", "{:.1f}"),
    ("median_track_len", "Median track length (frames)", "{:.0f}"),
    ("continuity_pct", "Track continuity (%)", "{:.1f}"),
    ("fragmented_tracks", "Fragmented tracks", "{:d}"),
    ("short_tracks_pct", f"Short tracks (< {SHORT_TRACK} frames, %)", "{:.1f}"),
    ("tracked_boxes", "Tracked boxes (total)", "{:d}"),
    ("est_id_switches", "Estimated ID switches", "{:d}"),
    ("switches_per_1k", "Est. ID switches per 1000 tracked boxes", "{:.1f}"),
    ("class_flips", "Class flips within tracks", "{:d}"),
]


def fmt(v, f):
    if v is None:
        return "n/a"
    return f.format(int(v)) if "d" in f else f.format(v)


def write_reports(results, n_frames, frame_range):
    names = list(results)
    with open(OUT / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "label"] + [k for k, _, _ in COLUMNS])
        for n in names:
            w.writerow([n, CONFIGS[n]["label"]] + [results[n].get(k, "") for k, _, _ in COLUMNS])

    lines = [f"Frames {frame_range[0]}-{frame_range[1]} ({n_frames} frames), KITTI image_00.", "",
             "| Metric | " + " | ".join(CONFIGS[n]["label"] for n in names) + " |",
             "| --- |" + " --- |" * len(names)]
    for k, label, f in COLUMNS:
        lines.append(f"| {label} | " + " | ".join(fmt(results[n].get(k), f) for n in names) + " |")
    (OUT / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # LaTeX table body for the report: copy to report/tables/tracking_metrics.tex
    short = {"baseline": "Baseline", "iter1": "Iter.~1", "iter2": "Iter.~2", "iter3": "Iter.~3"}
    tex = ["% generated by src/eval_iterations.py",
           f"% frames {frame_range[0]}-{frame_range[1]} ({n_frames} frames)",
           "\\begin{tabular}{l" + "r" * len(names) + "}", "\\toprule",
           "Metric & " + " & ".join(short.get(n, n) for n in names) + " \\\\", "\\midrule"]
    for k, label, f in COLUMNS:
        label = label.replace(">=", "$\\geq$").replace("<", "$<$").replace("%", "\\%")
        vals = [fmt(results[n].get(k), f).replace("n/a", "--") for n in names]
        tex.append(f"{label} & " + " & ".join(vals) + " \\\\")
        if k == "frames_with_det_pct":
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tracking_metrics.tex").write_text("\n".join(tex) + "\n")


def plot_lengths(names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    data, labels = [], []
    for n in names:
        tracks = defaultdict(list)
        for r in load_raw(n):
            if r["tid"] >= 0:
                tracks[r["tid"]].append(r["frame"])
        if tracks:
            data.append([max(f) - min(f) + 1 for f in tracks.values()])
            labels.append(CONFIGS[n]["label"].split(":")[0])
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.boxplot(data, showfliers=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Track length (frames)")
    ax.set_title("Track length per iteration (longer = more continuous)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "track_lengths.png", dpi=200)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--only", nargs="*", choices=list(CONFIGS))
    ap.add_argument("--metrics-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    all_images = sorted(IMAGE_DIR.glob("*.png"))
    if not all_images:
        raise FileNotFoundError(f"No PNG images in {IMAGE_DIR}")
    images = list(enumerate(all_images))[args.start:args.end]
    frame_range = (images[0][0], images[-1][0])
    names = args.only or list(CONFIGS)

    if not args.metrics_only:
        for n in names:
            print(f"Running {n}: {CONFIGS[n]['label']}")
            run_config(n, CONFIGS[n], images)

    results = {n: compute_metrics(load_raw(n), len(images)) for n in names}
    write_reports(results, len(images), frame_range)
    try:
        plot_lengths(names)
    except Exception as e:  # the plot is optional; never lose the metrics over it
        print(f"(plot skipped: {e})")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
