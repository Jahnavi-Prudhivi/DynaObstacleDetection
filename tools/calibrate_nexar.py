"""Estimate a Nexar clip's horizon row and hood line, and save them to data/nexar/cameras.json.

    .venv1/bin/python tools/calibrate_nexar.py 00046 [00068 ...]
(run_pipeline.py calls it for a Nexar clip that has no entry yet)

Nexar clips have no calibration. Two things matter for the flat-ground BEV:
  * horizon row (camera pitch). From cars seen from behind near the image centre: a car of
    width W_CAR at depth Z is w = f W_CAR / Z pixels wide, and its road contact row is
    v = v_h + f h / Z, so  v_h = v - (h / W_CAR) w  -- independent of the focal length.
    Median over all such boxes in frames sampled across the clip.
  * hood line. The dashcam sees the ego car's hood at the bottom; those rows do not change
    over time. Boxes whose bottom reaches the hood line are cut off (no road contact point).
    A glossy hood reflects the moving scene and is missed; set "hood_row" by hand and
    "hood_manual": true in cameras.json, and recalibration keeps it.
Focal length and camera height stay assumed (cameras.json 'default'). They scale every
distance and speed by the same factor, so TTC (distance / closing speed) is unaffected.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from sources import NEXAR, get_source  # noqa: E402

W_CAR = 1.8           # m, typical car width (rear view)
SAMPLE_EVERY_S = 0.5
CAMERAS = NEXAR / 'cameras.json'
DEFAULT_CAMERA = {'hfov_deg': 95.0, 'camera_height': 1.3,
                  '_note': 'assumed for all Nexar clips; per-clip horizon_row / hood_row from '
                           'tools/calibrate_nexar.py (rows at 720 px image height)'}


def hood_row(frames):
    """Top of the static band at the bottom of the image (rows that barely change over time)."""
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])
    row_std = np.median(gray.std(axis=0), axis=1)          # temporal std, median over each row
    h = len(row_std)
    moving = np.median(row_std[h // 3: 2 * h // 3])        # typical value for the road/scene
    static = row_std < 0.35 * moving
    r = h - 1
    while r > h // 2 and static[r]:
        r -= 1
    # require a band of at least 2% of the image, else assume no visible hood
    return int(r + 1) if h - 1 - r >= 0.02 * h else h


def main(clips):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / 'src' / 'yolo11m.pt'))
    cams = json.loads(CAMERAS.read_text()) if CAMERAS.exists() else {}
    cams.setdefault('default', DEFAULT_CAMERA)
    for clip in clips:
        clip = clip.zfill(5)
        src = get_source(f'nexar/{clip}')
        W, H = src.size
        step = max(1, int(SAMPLE_EVERY_S * 10))
        frames = [img for k, img in src.frames(src.start, src.end) if (k - src.start) % step == 0]
        hood = hood_row(frames)
        h_cam = cams['default']['camera_height']
        estimates = []
        for img in frames:
            res = model.predict(img, classes=[2], conf=0.4, imgsz=1280, verbose=False)[0]
            for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy():
                w, hh = x2 - x1, y2 - y1
                if abs((x1 + x2) / 2 - W / 2) > 0.2 * W or y2 > hood - 5 or hh < 30:
                    continue                    # off-centre (side view), cut off, or too small
                if not 0.9 <= w / hh <= 1.8:
                    continue                    # not a rear view
                estimates.append(y2 - (h_cam / W_CAR) * w)
        if len(estimates) < 5:
            print(f'{clip}: only {len(estimates)} usable car boxes; keeping the default horizon')
            horizon = cams.get(clip, {}).get('horizon_row', 360.0 * H / 720)
        else:
            horizon = float(np.median(estimates))
        scale = 720.0 / H
        entry = {**cams.get(clip, {}), 'horizon_row': round(horizon * scale, 1),
                 'horizon_from_boxes': len(estimates)}
        if entry.get('hood_manual'):
            hood = entry['hood_row'] / scale
        else:
            entry['hood_row'] = round(hood * scale, 1)
        cams[clip] = entry
        print(f'{clip}: horizon row {horizon:.0f} px (from {len(estimates)} car boxes, '
              f'IQR {np.subtract(*np.percentile(estimates, [75, 25])) if estimates else 0:.0f} px), '
              f'hood line {hood} px')
    CAMERAS.write_text(json.dumps(cams, indent=2) + '\n')
    print(f'Saved {CAMERAS}')


if __name__ == '__main__':
    main(sys.argv[1:])
