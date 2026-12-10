"""Visualization and alerts: tracked objects, predicted trajectories and path-conflict risk.

Run after ttc_conflict.py (from anywhere, needs numpy + opencv, no YOLO):
    python src/render_alerts.py
Input source: KITTI by default, DOD_SOURCE=nexar/<id> for a Nexar clip (see sources.py);
the paths below are then inside that source's output folder.
For clips with a ground-truth event (Nexar positives) the table header counts down to it.

Inputs (all from earlier steps, nothing is recomputed here):
    data/kitti/image_00/data/*.png          KITTI frames
    outputs/tracks_bev.csv                  boxes, classes, smoothed BEV positions (kitti_bev_demo.py)
    outputs/iteration4_robust_kalman.csv    Kalman states (iteration4_robust_kalman.py)
    outputs/trajectory_predictions.csv      CV prediction uncertainty (trajectory_prediction.py)
    outputs/ttc_conflicts.csv               velocity used, TTC, risk (ttc_conflict.py)
Outputs:
    outputs/kitti_alerts.mp4                one frame per KITTI frame
    outputs/alerts_frame_<n>.png            stills of SNAPSHOT_FRAMES, for the report

Layout: camera image (top left), track table (bottom left), BEV map (right).
BEV map, per object with a valid Kalman velocity:
  * footprint coloured by CONFIRMED risk (green safe, orange warning, red critical)
  * trail of past positions, relative-velocity arrow (1 s long)
  * ONLY for objects on a collision course (warning/critical this frame, confirmed or not):
    predicted constant-velocity path for HORIZON_S, dots at 1, 2, 3 s, 1-sigma ellipse at 1 s;
    velocities are camera-relative, so parked cars 'move' towards us at our own speed and
    drawing a path for every object cluttered the map with paths for stationary obstacles;
    the path uses the same velocity as the TTC check (lateral velocity zeroed when not
    significant), so the drawing and the risk label always agree
  * a cross where the path enters the ego corridor (TTC)
Evasive advice (ttc_conflict.py 'evade'): for the most urgent confirmed alert in the frame,
STEER LEFT / STEER RIGHT / BRAKE is shown large on the camera image with an arrow, and as an
escape arrow from the ego car on the BEV map.
Objects without a valid velocity are drawn grey, with no prediction.
A risk raised in one frame only (not confirmed, see ttc_conflict.CONFIRM_FRAMES) is shown
as a dashed outline in its colour plus '?' in the labels.
Velocities and predictions are camera-relative (no ego-motion compensation).
"""
import csv
import math
from collections import defaultdict, deque

import cv2
import numpy as np

from bev import GroundPlaneBEV
from iteration4_robust_kalman import OUT, SOURCE, to_float
from ttc_conflict import EGO_FRONT_M, EGO_HALF_WIDTH, HORIZON_S, LATERAL_MARGIN, RISK_LEVEL

TRACKS_CSV = OUT / 'tracks_bev.csv'
KALMAN_CSV = OUT / 'iteration4_robust_kalman.csv'
PRED_CSV = OUT / 'trajectory_predictions.csv'
TTC_CSV = OUT / 'ttc_conflicts.csv'
VIDEO = OUT / 'kitti_alerts.mp4'

SHOW_ALL_PATHS = True   # False: draw predicted paths and trails only for objects at warning/critical risk
VIDEO_FPS = 3                  # KITTI is 10 Hz, so 3 fps = 0.3x speed (readable labels and table)
SNAPSHOT_FRAMES = SOURCE.snapshot_frames  # stills for the report (KITTI: 161 truck alert, 225 oncoming car;
                                          # Nexar: annotated alert time and the event)
LEFT_W, TABLE_H = 1242, 375    # camera image is scaled to this width (KITTI's), table below it
LATERAL_LIMIT = 6.0            # m, same side cut-off as kitti_bev_demo.py
DRAW_CONF, MIN_HITS = 0.25, 2  # same "confirmed track" rule as kitti_bev_demo.py
TRAIL_FRAMES = 15
PRED_DOTS_S = (1.0, 2.0, 3.0)  # dots on the predicted path
ELLIPSE_AT_S = (1.0,)          # 1-sigma ellipse; at 2-3 s sigma reaches ~13 m and hides the map
BEV_PPM = 12.5                 # BEV pixels per metre: 30 m x 60 m -> 375 x 750 px
# text sizes (OpenCV font scale)
IMG_LABEL_SCALE, BANNER_SCALE, TABLE_SCALE, LEGEND_SCALE, BEV_LABEL_SCALE = 0.85, 1.1, 0.8, 0.6, 0.6

# BGR colours
COLOR = {'safe': (90, 200, 90), 'warning': (0, 165, 255), 'critical': (50, 50, 235), None: (150, 150, 150)}
WHITE, TEXT_DIM = (255, 255, 255), (180, 180, 180)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}; run the earlier pipeline steps first.')
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def check_inputs_fresh(last_track_frame, last_frame):
    """Refuse to render a silently shortened or mismatched video.

    kitti_bev_demo.py rewrites tracks_bev.csv on every run, so quitting its window early ('q')
    leaves a CSV that stops mid-drive; and every later step must be rerun after it.
    """
    if last_track_frame < last_frame:
        raise SystemExit(f'{TRACKS_CSV.name} stops at frame {last_track_frame} but the input runs to '
                         f'frame {last_frame}: kitti_bev_demo.py was quit early. Rerun it to the end '
                         f'(do not press q), then iteration4_robust_kalman.py, trajectory_prediction.py '
                         f'and ttc_conflict.py.')
    chain = [TRACKS_CSV, KALMAN_CSV, PRED_CSV, TTC_CSV]
    for older, newer in zip(chain, chain[1:]):
        if older.stat().st_mtime > newer.stat().st_mtime:
            raise SystemExit(f'{newer.name} is older than {older.name}: rerun the steps after '
                             f'{older.name} (iteration4_robust_kalman.py, trajectory_prediction.py, '
                             f'ttc_conflict.py) before rendering.')


def load_inputs():
    boxes = defaultdict(list)  # frame -> tracks_bev rows
    for r in load_csv(TRACKS_CSV):
        boxes[int(r['frame'])].append(r)
    kalman = {}                # (frame, tid) -> Kalman row
    for r in load_csv(KALMAN_CSV):
        kalman[(int(r['frame']), int(r['track_id']))] = r
    std = {}                   # (frame, tid, horizon) -> (std_X, std_Z) of the CV prediction
    for r in load_csv(PRED_CSV):
        if r['model'] == 'cv' and float(r['horizon_s']) in ELLIPSE_AT_S:
            std[(int(r['frame']), int(r['track_id']), float(r['horizon_s']))] = (float(r['std_X']), float(r['std_Z']))
    ttc = {}                   # (frame, tid) -> TTC row
    for r in load_csv(TTC_CSV):
        ttc[(int(r['frame']), int(r['track_id']))] = r
    return boxes, kalman, std, ttc


def dashed_poly(img, pts, color, thickness=1, dash=6):
    pts = np.asarray(pts, float)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(int(np.linalg.norm(b - a) / dash), 1)
        for i in range(0, n, 2):
            p = a + (b - a) * i / n
            q = a + (b - a) * min(i + 1, n) / n
            cv2.line(img, tuple(np.int32(p)), tuple(np.int32(q)), color, thickness, cv2.LINE_AA)


def text(img, s, org, scale, color, thick=1):
    # dark outline from offset copies: a thicker stroke would also widen the text (OpenCV 5 fonts)
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, s, (x + dx, y + dy), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def place_labels(img, jobs):
    """Draw image labels without overlaps. jobs: (priority, text, x, y_box_top, colour, required).

    Lower priority first (in-view objects, nearest first). A label that would overlap one
    already placed moves up a line at a time; an ID-only label that still collides is dropped.
    """
    placed = []
    (_, line_h), base = cv2.getTextSize('Ag', FONT, IMG_LABEL_SCALE, 2)
    line_h += base + 4
    top = 48 + line_h                                  # stay below the risk banner
    for _, s, x, y_top, color, required in sorted(jobs, key=lambda j: j[0]):
        (w, _), _ = cv2.getTextSize(s, FONT, IMG_LABEL_SCALE, 2)
        x = int(min(max(x, 2), img.shape[1] - w - 2))
        y = max(int(y_top) - 8, top)
        for _ in range(6):
            rect = (x, y - line_h, x + w, y)
            if not any(rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3] for r in placed):
                break
            y -= line_h
        else:
            if not required:
                continue
        if y < top and not required:
            continue
        placed.append((x, y - line_h, x + w, y))
        text(img, s, (x, max(y, top)), IMG_LABEL_SCALE, color, 2)


def draw_corridor(bev, canvas):
    """Ego path: straight corridor ahead (ego half width + margin; the object's half width is
    added per object in ttc_conflict.py, so this strip is the narrowest conflict zone)."""
    hw = EGO_HALF_WIDTH + LATERAL_MARGIN
    poly = bev.ground_to_bev([[-hw, EGO_FRONT_M], [hw, EGO_FRONT_M], [hw, bev.z_max], [-hw, bev.z_max]])
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [poly.astype(np.int32)], (120, 90, 40))
    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, dst=canvas)
    for x in (-hw, hw):
        cv2.line(canvas, *[tuple(np.int32(p)) for p in bev.ground_to_bev([[x, EGO_FRONT_M], [x, bev.z_max]])],
                 (200, 160, 80), 1, cv2.LINE_AA)


def draw_prediction(bev, canvas, p0, v, color, stds, ttc_s):
    ts = np.linspace(0, HORIZON_S, 31)
    path = p0 + np.outer(ts, v)
    cv2.polylines(canvas, [bev.ground_to_bev(path).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    for t in PRED_DOTS_S:
        c = bev.ground_to_bev(p0 + v * t)[0]
        s = stds.get(t)
        cv2.circle(canvas, tuple(np.int32(c)), 3, color, -1, cv2.LINE_AA)
        if s and t in ELLIPSE_AT_S:
            axes = (max(int(s[0] * bev.ppm), 1), max(int(s[1] * bev.ppm), 1))
            cv2.ellipse(canvas, tuple(np.int32(c)), axes, 0, 0, 360, color, 1, cv2.LINE_AA)
    if math.isfinite(ttc_s):
        c = tuple(np.int32(bev.ground_to_bev(p0 + v * ttc_s)[0]))
        cv2.drawMarker(canvas, c, WHITE, cv2.MARKER_TILTED_CROSS, 18, 3, cv2.LINE_AA)


def draw_footprint(bev, canvas, tid, cls, trail, color, dashed_color=None):
    bev.draw_object(canvas, tid, cls, trail, color)
    if dashed_color is not None:   # unconfirmed risk: dashed ring around the object
        c = bev.ground_to_bev(trail[-1])[0]
        dashed_poly(canvas, c + 16 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]), dashed_color, 2)


ADVICE_TEXT = {'steer_left': 'STEER LEFT', 'steer_right': 'STEER RIGHT', 'brake': 'BRAKE - NO ROOM TO SWERVE'}
ADVICE_SHORT = {'steer_left': 'steer left', 'steer_right': 'steer right', 'brake': 'brake'}


def draw_advice(img, canvas, bev, advice, level):
    """Large evasive-action sign on the camera image, escape arrow on the BEV map."""
    color = COLOR[level]
    label = ADVICE_TEXT[advice]
    if level == 'critical' and advice != 'brake':
        label = 'BRAKE + ' + label
    scale, thick = 1.6, 4
    (tw, th), _ = cv2.getTextSize(label, FONT, scale, thick)
    arrow_w = 0 if advice == 'brake' else 110
    box_w, box_h = tw + arrow_w + 50, th + 44
    x0, y0 = (img.shape[1] - box_w) // 2, 62
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, dst=img)
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), color, 4)
    cy = y0 + box_h // 2
    if advice == 'steer_left':
        cv2.arrowedLine(img, (x0 + 115, cy), (x0 + 20, cy), color, 12, cv2.LINE_AA, tipLength=0.45)
        tx = x0 + 25 + arrow_w
    elif advice == 'steer_right':
        cv2.arrowedLine(img, (x0 + box_w - 115, cy), (x0 + box_w - 20, cy), color, 12, cv2.LINE_AA, tipLength=0.45)
        tx = x0 + 25
    else:
        tx = x0 + 25
    text(img, label, (tx, cy + th // 2), scale, color, thick)
    # BEV: escape arrow from the ego car
    if advice != 'brake':
        side = -1 if advice == 'steer_left' else 1
        pts = bev.ground_to_bev([[0.0, 1.0], [side * 1.2, 4.0], [side * 3.0, 7.5]]).astype(np.int32)
        cv2.polylines(canvas, [pts[:2]], False, color, 5, cv2.LINE_AA)
        cv2.arrowedLine(canvas, tuple(pts[1]), tuple(pts[2]), color, 5, cv2.LINE_AA, tipLength=0.5)
    else:
        c = tuple(np.int32(bev.ground_to_bev([[0.0, 4.0]])[0]))
        cv2.rectangle(canvas, (c[0] - 40, c[1] - 6), (c[0] + 40, c[1] + 6), color, -1)


def risk_banner(img, level, unconfirmed):
    color = COLOR[level]
    cv2.rectangle(img, (0, 0), (img.shape[1], 48), (25, 25, 25), -1)
    cv2.rectangle(img, (0, 0), (14, 48), color, -1)
    text(img, f'PATH RISK: {level.upper()}', (26, 36), BANNER_SCALE, color, 2)
    if unconfirmed:
        text(img, f'(unconfirmed {unconfirmed} this frame)', (440, 34), 0.8, COLOR[unconfirmed], 2)


def ground_truth_note(frame):
    """(text, colour) about the annotated event, or None for clips without one."""
    ev = SOURCE.event_frame
    if ev is None:
        return None
    dt = (ev - frame) / 10.0
    if dt > 0:
        return f'ground truth: event in {dt:.1f} s', (0, 220, 255)
    if dt > -1.0:
        return 'ground truth: COLLISION / NEAR MISS', (60, 60, 255)
    return 'ground truth: after the event', TEXT_DIM


def track_table(objs, width, height, frame):
    """Text panel: objects in the BEV, riskiest and closest first."""
    panel = np.full((height, width, 3), 25, np.uint8)
    y = 34
    text(panel, f'Frame {frame}  t {SOURCE.time_of(frame):.1f} s  objects: {len(objs)}', (14, y), 0.9, WHITE, 2)
    note = ground_truth_note(frame)
    if note:
        (w, _), _ = cv2.getTextSize(note[0], FONT, 0.85, 2)
        text(panel, note[0], (width - w - 14, y), 0.85, note[1], 2)
    y += 40
    cols = [('ID', 14), ('class', 74), ('Z (m)', 184), ('X (m)', 284), ('closing m/s', 384),
            ('TTC (s)', 564), ('min dist', 684), ('risk', 824), ('advice', 1074)]
    for name, x in cols:
        text(panel, name, (x, y), TABLE_SCALE, TEXT_DIM)
    y += 12
    cv2.line(panel, (10, y), (width - 10, y), (80, 80, 80), 1)
    for o in sorted(objs, key=lambda o: (-RISK_LEVEL.get(o['risk'] or 'safe', 0), o['xz'][1])):
        y += 36
        if y > height - 80:
            text(panel, '...', (14, y), TABLE_SCALE, TEXT_DIM)
            break
        r = o['ttc_row']
        risk = o['risk'] or 'no velocity'
        if r is not None and r['risk'] != r['risk_confirmed']:
            risk += f" ({r['risk']}?)"
        vals = [str(o['tid']), o['cls'], f"{o['xz'][1]:.1f}", f"{o['xz'][0]:+.1f}",
                f"{float(r['closing_speed']):.1f}" if r else '-',
                r['ttc_s'] or '-' if r else '-',
                f"{float(r['min_dist_m']):.1f}" if r and r['min_dist_m'] else '-', risk,
                ADVICE_SHORT.get(r.get('evade', ''), '-') if r else '-']
        if r and r['ttc_s']:
            vals[5] = f"{float(r['ttc_s']):.2f}"
        for (name, x), v in zip(cols, vals):
            text(panel, v, (x, y), TABLE_SCALE, COLOR[o['risk']], 2)
    # legend
    y = height - 16
    x = 14
    for label, key in (('safe', 'safe'), ('warning', 'warning'), ('critical', 'critical'), ('no velocity yet', None)):
        cv2.rectangle(panel, (x, y - 16), (x + 18, y + 2), COLOR[key], -1)
        text(panel, label, (x + 26, y), LEGEND_SCALE, TEXT_DIM)
        x += 60 + 14 * len(label)
    text(panel, ('Map: line = predicted path 0-3 s (dots at 1, 2, 3 s), ellipse = uncertainty at 1 s,' if SHOW_ALL_PATHS else
          'Map: line = predicted path 0-3 s of objects on a collision course, ellipse = uncertainty at 1 s,'),
         (14, y - 56), LEGEND_SCALE, TEXT_DIM)
    text(panel, 'x = predicted collision point (TTC), arrow = relative velocity over 1 s',
         (14, y - 30), LEGEND_SCALE, TEXT_DIM)
    return panel


def main():
    boxes, kalman, std, ttc = load_inputs()
    check_inputs_fresh(max(boxes, default=-1), SOURCE.end)
    bev = GroundPlaneBEV(SOURCE.P, cam_height=SOURCE.camera_height, static_pitch=SOURCE.static_pitch,
                         px_per_m=BEV_PPM)
    bev.label_scale = BEV_LABEL_SCALE
    W, H = SOURCE.size
    img_h = int(round(H * LEFT_W / W))
    out_h = img_h + TABLE_H
    bev_scale = max(1.0, out_h / bev.bev_h)            # taller camera images: enlarge the map to match
    right_w = int(round(bev.bev_w * bev_scale))
    out_w = LEFT_W + right_w
    video = cv2.VideoWriter(str(VIDEO), cv2.VideoWriter_fourcc(*'mp4v'), VIDEO_FPS, (out_w, out_h))

    hits, best_conf = defaultdict(int), defaultdict(float)
    trails = defaultdict(lambda: deque(maxlen=TRAIL_FRAMES))
    counts = defaultdict(int)
    n_frames = 0
    for k, img in SOURCE.frames():
        n_frames += 1
        canvas = bev.make_canvas()
        draw_corridor(bev, canvas)
        objs, frame_risk, frame_unconfirmed = [], 'safe', None
        label_jobs = []
        frame_advice = None            # (sort key, advice, risk) of the most urgent confirmed alert

        for r in boxes.get(k, []):
            tid, cls = int(r['track_id']), r['class']
            hits[tid] += 1
            best_conf[tid] = max(best_conf[tid], float(r['conf']))
            if hits[tid] < MIN_HITS or best_conf[tid] < DRAW_CONF:
                continue
            kr = kalman.get((k, tid))
            tr = ttc.get((k, tid))
            valid = kr is not None and kr['velocity_valid'] == '1'
            if valid:
                xz = np.array([float(kr['kf_X']), float(kr['kf_Z'])])
            elif r['X']:
                xz = np.array([float(r['X']), float(r['Z'])])
            else:
                xz = None
            if xz is not None:
                trails[tid].append(xz)

            risk = tr['risk_confirmed'] if tr else None
            raw_risk = tr['risk'] if tr else None
            unconfirmed = raw_risk if tr and raw_risk != risk else None
            color = COLOR[risk]

            # camera image
            x1, y1, x2, y2 = (int(float(r[c])) for c in ('x1', 'y1', 'x2', 'y2'))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if risk in ('warning', 'critical') else 2)
            if unconfirmed:
                dashed_poly(img, [[x1 - 4, y1 - 4], [x2 + 4, y1 - 4], [x2 + 4, y2 + 4], [x1 - 4, y2 + 4]],
                            COLOR[unconfirmed], 2)
            in_view = xz is not None and abs(xz[0]) <= LATERAL_LIMIT and bev.in_map(xz)
            label = str(tid)
            if in_view:   # full label only for objects in the path view (distant clusters overlap)
                label += f' {cls} {xz[1]:.0f}m'
                if tr and tr['ttc_s']:
                    label += f" TTC {float(tr['ttc_s']):.1f}s" + ('?' if unconfirmed else '')
            prio = (0, xz[1]) if in_view else (1, xz[1] if xz is not None else 1e9)
            label_jobs.append((prio, label, x1, y1, color, in_view))

            # BEV map
            if not in_view:
                continue
            objs.append({'tid': tid, 'cls': cls, 'xz': xz, 'risk': risk, 'ttc_row': tr})
            at_risk = bool(tr and tr['risk'] in ('warning', 'critical'))
            if tr and (SHOW_ALL_PATHS or at_risk):
                v = np.array([float(tr['vx_used']), float(tr['kf_vz'])])
                stds = {t: std[(k, tid, t)] for t in PRED_DOTS_S if (k, tid, t) in std}
                ttc_key = 'ttc_bev_s' if 'ttc_bev_s' in tr else 'ttc_s'   # where the BEV path enters the corridor
                ttc_s = float(tr[ttc_key]) if tr[ttc_key] and tr['ttc_s'] else math.inf
                draw_prediction(bev, canvas, xz, v, COLOR[unconfirmed or risk], stds, ttc_s)
                a, b = bev.ground_to_bev([xz, xz + np.array([float(tr['kf_vx']), float(tr['kf_vz'])])])
                cv2.arrowedLine(canvas, tuple(np.int32(a)), tuple(np.int32(b)), WHITE, 1, cv2.LINE_AA, tipLength=0.2)
            draw_footprint(bev, canvas, tid, cls, list(trails[tid]) if SHOW_ALL_PATHS or at_risk else list(trails[tid])[-1:], color,
                           COLOR[unconfirmed] if unconfirmed else None)
            if risk and RISK_LEVEL[risk] > RISK_LEVEL[frame_risk]:
                frame_risk = risk
            if unconfirmed and (frame_unconfirmed is None or RISK_LEVEL[unconfirmed] > RISK_LEVEL[frame_unconfirmed]):
                frame_unconfirmed = unconfirmed
            if tr and tr.get('evade') and risk in ('warning', 'critical'):
                key = (-RISK_LEVEL[risk], float(tr['ttc_s']) if tr['ttc_s'] else math.inf)
                if frame_advice is None or key < frame_advice[0]:
                    frame_advice = (key, tr['evade'], risk)

        place_labels(img, label_jobs)
        counts[frame_risk] += 1
        risk_banner(img, frame_risk, frame_unconfirmed if frame_unconfirmed != 'safe' else None)
        if frame_advice:
            draw_advice(img, canvas, bev, frame_advice[1], frame_advice[2])
        text(canvas, 'BEV (camera-relative)', (8, 24), BEV_LABEL_SCALE, WHITE)

        if img.shape[1] != LEFT_W:
            img = cv2.resize(img, (LEFT_W, img_h), interpolation=cv2.INTER_AREA)
        left = np.vstack([img, track_table(objs, LEFT_W, TABLE_H, k)])
        right = np.zeros((out_h, right_w, 3), np.uint8)
        if bev_scale > 1.0:
            canvas = cv2.resize(canvas, (right_w, int(round(bev.bev_h * bev_scale))), interpolation=cv2.INTER_LINEAR)
        right[:canvas.shape[0]] = canvas[:out_h]
        combined = np.hstack([left, right])
        video.write(combined)
        if k in SNAPSHOT_FRAMES:
            path = OUT / f'alerts_frame_{k}.png'
            cv2.imwrite(str(path), combined)
            print(f'Saved {path}')

    video.release()
    print(f'Saved {VIDEO} ({n_frames} frames, {out_w}x{out_h})')
    print('Frames by confirmed path risk: ' + ', '.join(f'{k}: {v}' for k, v in sorted(counts.items())))


if __name__ == '__main__':
    main()
