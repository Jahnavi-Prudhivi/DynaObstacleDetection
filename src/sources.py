"""Input sources for the pipeline: the KITTI raw drive (default) or a dashcam video (Nexar).

Every pipeline script calls get_source(), so one environment variable switches all of them:
    DOD_SOURCE=kitti            (default) data/kitti/..., outputs in outputs/
    DOD_SOURCE=nexar/<id>       data/nexar/videos/<id>.mp4, outputs in outputs/nexar/<id>/
run_pipeline.py sets it for you.

Frames are indexed at PIPELINE_FPS (10 Hz, KITTI's rate, which the Kalman noise settings
were tuned for): Nexar videos are 30 fps, so frame k is the video frame at time k / 10 s.
Timing is therefore frame / 10 s for both sources (KITTI's timestamps.txt is used if present).

Nexar clips have no calibration. The camera model comes from data/nexar/cameras.json:
  hfov_deg       horizontal field of view (pinhole model; lens distortion is ignored)
  horizon_row    image row of the horizon at 720 px height: gives the camera pitch
  hood_row       first image row of the ego car's hood (boxes reaching it are cut off)
  (tools/calibrate_nexar.py estimates horizon_row and hood_row per clip)
  camera_height  metres above the road
  start_s/end_s  part of the video to process (default: 8 s before the event to 1.5 s after)
'default' applies to every clip, a clip id key overrides it. BEV distances on Nexar are
therefore approximate: wrong FOV scales all distances, wrong horizon bends them with Z^2.
"""
import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PIPELINE_FPS = 10.0
KITTI = ROOT / 'data' / 'kitti'
NEXAR = ROOT / 'data' / 'nexar'


@dataclass
class Source:
    name: str                       # 'kitti' or 'nexar/<id>'
    out_dir: Path
    P: np.ndarray                   # 3x4 projection matrix
    static_pitch: float             # rad, + = nose down
    camera_height: float
    start: int                      # first frame index processed (inclusive)
    end: int                        # last frame index (inclusive)
    size: tuple                     # (width, height)
    bottom_row: int | None = None   # boxes reaching this row are cut off (image bottom, or the hood)
    timestamps: Path | None = None
    oxts_dir: Path | None = None
    event_frame: int | None = None  # ground truth (Nexar positives): collision / near miss
    alert_frame: int | None = None  # earliest time annotators say an alert was possible
    label: int | None = None        # 1 positive, 0 negative (Nexar)
    snapshot_frames: tuple = ()
    _images: list = field(default_factory=list, repr=False)
    _video: Path | None = None

    def frames(self, start=None, end=None):
        """Yield (k, BGR image) for k in [start, end] at PIPELINE_FPS."""
        start = self.start if start is None else start
        end = self.end if end is None else end
        if self._images:
            for k in range(start, end + 1):
                yield k, cv2.imread(str(self._images[k]))
            return
        cap = cv2.VideoCapture(str(self._video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        pos, img = -1, None
        for k in range(start, end + 1):
            target = int(round(k / PIPELINE_FPS * fps))
            if pos > target:  # never happens when called in order, but stay correct
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                pos = target - 1
            while pos < target:
                ok = cap.grab()
                if not ok:
                    cap.release()
                    return
                pos += 1
            ok, img = cap.retrieve()
            if not ok:
                break
            yield k, img
        cap.release()

    def time_of(self, k):
        return k / PIPELINE_FPS


def _kitti():
    from bev import camera_pitch_from_calib, load_p2
    calib = KITTI / '2011_09_26 3' / 'calib_cam_to_cam.txt'
    images = sorted((KITTI / 'image_00' / 'data').glob('*.png'))
    if not images:
        raise FileNotFoundError(f'No PNG images in {KITTI / "image_00" / "data"}')
    h, w = cv2.imread(str(images[0])).shape[:2]
    return Source(name='kitti', out_dir=ROOT / 'outputs', P=load_p2(calib),
                  static_pitch=camera_pitch_from_calib(calib.parent), camera_height=1.65,
                  start=100, end=len(images) - 1, size=(w, h),
                  timestamps=KITTI / 'image_00' / 'timestamps.txt', oxts_dir=KITTI / 'oxts',
                  snapshot_frames=(161, 225), _images=images)


def nexar_metadata():
    """id -> metadata row (time_of_event, time_of_alert, label, ...) from the dataset's CSVs."""
    meta = {}
    for path in sorted(NEXAR.glob('metadata*.csv')):
        with path.open(newline='', encoding='utf-8-sig') as f:
            split = 'negative' if 'negative' in path.name else 'positive' if 'positive' in path.name else ''
            for row in csv.DictReader(f):
                vid = Path(row.get('file_name') or row.get('id') or '').stem
                if vid:
                    meta[vid.zfill(5)] = {**row, '_split': split}
    return meta


def _float(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _nexar(clip):
    video = NEXAR / 'videos' / f'{clip}.mp4'
    if not video.exists():
        raise FileNotFoundError(f'{video} not found; download it with tools/get_nexar.py')
    cams = json.loads((NEXAR / 'cameras.json').read_text()) if (NEXAR / 'cameras.json').exists() else {}
    cam = {**cams.get('default', {}), **cams.get(clip, {})}
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    fx = (w / 2) / math.tan(math.radians(cam.get('hfov_deg', 95.0)) / 2)
    cx, cy = w / 2, h / 2
    P = np.array([[fx, 0, cx, 0], [0, fx, cy, 0], [0, 0, 1, 0]], float)
    horizon = cam.get('horizon_row', 360.0) * h / 720.0
    static_pitch = math.atan((cy - horizon) / fx)     # horizon above centre -> nose down

    m = nexar_metadata().get(clip, {})
    t_event, t_alert = _float(m.get('time_of_event')), _float(m.get('time_of_alert'))
    label = {'positive': 1, 'negative': 0}.get(m.get('_split'), 1 if t_event is not None else None)
    last = int(duration * PIPELINE_FPS) - 1
    if t_event is not None:
        start_s, end_s = t_event - 8.0, t_event + 1.5
    else:
        start_s, end_s = duration / 2 - 5.0, duration / 2 + 5.0
    start_s, end_s = cam.get('start_s', start_s), cam.get('end_s', end_s)
    start = max(0, int(round(start_s * PIPELINE_FPS)))
    end = min(last, int(round(end_s * PIPELINE_FPS)))
    ev = None if t_event is None else int(round(t_event * PIPELINE_FPS))
    al = None if t_alert is None else int(round(t_alert * PIPELINE_FPS))
    snaps = tuple(f for f in (al, ev - 5 if ev else None, ev) if f is not None and start <= f <= end)
    return Source(name=f'nexar/{clip}', out_dir=ROOT / 'outputs' / 'nexar' / clip, P=P,
                  static_pitch=static_pitch, camera_height=cam.get('camera_height', 1.3),
                  start=start, end=end, size=(w, h), event_frame=ev,
                  bottom_row=int(cam.get('hood_row', 720.0) * h / 720.0), alert_frame=al, label=label,
                  snapshot_frames=snaps or (start + (end - start) // 2,), _video=video)


def get_source(name=None):
    name = name or os.environ.get('DOD_SOURCE', 'kitti')
    if name == 'kitti':
        src = _kitti()
        src.bottom_row = src.size[1]
        return src
    if name.startswith('nexar/'):
        return _nexar(name.split('/', 1)[1].zfill(5))
    raise ValueError(f"Unknown DOD_SOURCE '{name}' (use 'kitti' or 'nexar/<id>')")
