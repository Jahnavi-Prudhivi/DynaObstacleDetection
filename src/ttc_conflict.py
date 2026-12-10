"""Path-conflict analysis and time-to-collision (TTC) from iteration-4 Kalman states.

Run after iteration4_robust_kalman.py (from anywhere):
    python src/ttc_conflict.py

Input:   outputs/iteration4_robust_kalman.csv   (rows with velocity_valid == 1)
Outputs: outputs/ttc_conflicts.csv              one row per valid (frame, track)
         outputs/ttc_events.csv                 one row per track that ever raised a warning
         outputs/ttc_metrics.csv                summary counts

Model: constant velocity (the best predictor in trajectory_metrics.csv), camera-relative
BEV coordinates (X = right, Z = forward, metres). Relative motion is exactly what TTC
needs, so no ego-motion compensation is required here.

Ego path: a straight corridor ahead of the car. An object conflicts if, within
HORIZON_S, its predicted position enters the corridor in front of the ego bumper:
    |X(t)| <= EGO_HALF_WIDTH + object half width + LATERAL_MARGIN   and   Z(t) <= EGO_FRONT_M
TTC = first such t. The box bottom-centre is the object's nearest point, so Z is
already the gap to its rear (or front, if oncoming).

Risk labels:
    critical   TTC <= TTC_CRITICAL_S
    warning    TTC <= TTC_WARNING_S, or closest approach to the ego front < CLOSE_PASS_M
    safe       otherwise
An alert is 'confirmed' only when the same track has warning-or-worse in
CONFIRM_FRAMES consecutive valid frames, which suppresses one-frame flickers.

Robustness rules (from the first KITTI run, drive 2011_09_26, frames 100-296):
  * Only states whose measurement the filter ACCEPTED are used. After a rejected
    measurement the state is a pure prediction; on that drive some predictions placed
    cars behind the camera (Z < 0).
  * Lateral velocity is used only when it is statistically significant,
    |vx| > LATERAL_SIGMAS * sigma_vx; otherwise vx = 0. Flat-ground depth reads ~16 %
    long at 30 m, and X scales with Z, so an oncoming car's X drifts toward our lane as
    it approaches (~1 m/s). That fake lateral motion produced a false warning (track 58).

Iteration 7, box-growth cross-check (from the Nexar dashcam clips): with an uncalibrated wide-angle
camera, flat-ground distances can be off by 2x (lens distortion, pitch), and the ego driver's normal
braking behind a car looks like a collision course to a constant-velocity model. A second,
calibration-free TTC comes from how fast the object's box grows: an object closing at constant
speed has image size s ~ 1/Z, so d(ln s)/dt = 1/TTC. Fit ln(box width) over the last SCALE_WINDOW
frames; TTC_scale = 1/slope is the time until the object reaches the CAMERA, so it is scaled by
(Z - EGO_FRONT_M) / Z to the bumper, like TTC_bev (at 4 m: 1.3 s vs 0.8 s). (Width, not area: once the hood hides the bottom of a close car its box
height stops growing, which made the collision car look safe just before impact.) With SCALE_CHECK the TTC used is max(TTC_bev, TTC_scale): BOTH cues
must say 'closing fast'. A close-pass warning also needs TTC_scale <= HORIZON_S (visibly approaching).

Evasive advice (per confirmed alert, column 'evade'): steer away from the side where the object
will be when it reaches us (X at the TTC, or at closest approach): object ending up right of our
centre line -> 'steer_left', left -> 'steer_right'. The target side is checked first: if any object
(tracked or not) sits in the neighbouring lane there (centre +-LANE_WIDTH_M) between our bumper and
EVADE_LOOKAHEAD_M beyond the threat, try the other side; if both are blocked -> 'brake'.
The renderer shows the advice of the most urgent alert (lowest TTC) in the frame.

Limitations: straight ego path (no turning; OXTS yaw rate could curve it), flat-ground
depth (error grows with Z^2), camera-relative velocities from a monocular camera.
"""
import csv
import math
from collections import Counter, defaultdict

import numpy as np

from iteration4_robust_kalman import OUT, SOURCE, to_float

INPUT_CSV = OUT / 'iteration4_robust_kalman.csv'
TRACKS_CSV = OUT / 'tracks_bev.csv'            # every detection (box sizes, close cut-off objects)
CONFLICT_CSV = OUT / 'ttc_conflicts.csv'
EVENTS_CSV = OUT / 'ttc_events.csv'
METRICS_CSV = OUT / 'ttc_metrics.csv'

HORIZON_S = 3.0          # look this far ahead
EGO_HALF_WIDTH = 0.9     # m, KITTI VW Passat is ~1.8 m wide
EGO_FRONT_M = 1.5        # m, camera -> front bumper along Z (approximate; adjust if known)
LATERAL_MARGIN = 0.3     # m, safety margin added on each side of the corridor
TTC_CRITICAL_S = 1.5
TTC_WARNING_S = 3.0
CLOSE_PASS_M = 0.0       # closest approach below this within the horizon -> warning (0 = off;
                         # tools/tune_alerts.py: it only added false alarms on passing cars)
CONFIRM_FRAMES = 4       # 0.4 s; tools/tune_alerts.py: 3 -> 4 halves false alarms, all 4 crashes still caught
SCALE_CHECK = True       # iteration 7: also require the box-growth TTC (set False for iteration-6 behaviour)
SCALE_WINDOW = 6         # frames (0.6 s) of box sizes for the growth-rate fit
SCALE_MIN_SAMPLES = 4
LATERAL_SIGMAS = 2.0    # use vx only if |vx| > this many sigma_vx
MAX_OUTSIDE_M = 1.0     # objects whose current |X| is more than this beyond the corridor edge cannot alert
                          # (their only route into our path is a lateral velocity, which ego turns and
                          # flat-ground drift fake; a real cut-in is already near the corridor edge)
OBJECT_HALF_WIDTH = {'car': 0.9, 'truck': 1.25, 'bus': 1.3, 'person': 0.3,
                     'bicycle': 0.3, 'motorcycle': 0.4}
RISK_LEVEL = {'safe': 0, 'warning': 1, 'critical': 2}
LANE_WIDTH_M = 3.5       # escape lane centre is this far to the left / right
EVADE_LOOKAHEAD_M = 8.0  # escape lane must be clear up to this far beyond the threat


def time_to_collision(x, z, vx, vz, half_width):
    """First t in [0, HORIZON_S] with |x + vx t| <= half_width and z + vz t <= EGO_FRONT_M."""
    gap = z - EGO_FRONT_M
    if gap <= 0:  # already level with / beside the ego front
        return 0.0 if abs(x) <= half_width else math.inf
    if vz >= 0:   # not closing in depth
        return math.inf
    t = gap / -vz
    if t > HORIZON_S:
        return math.inf
    if abs(x + vx * t) <= half_width:
        return t
    return math.inf


def closest_approach(x, z, vx, vz):
    """(time, distance) of the minimum distance to the ego front point within the horizon."""
    d = np.array([x, z - EGO_FRONT_M])
    v = np.array([vx, vz])
    vv = float(v @ v)
    t = 0.0 if vv < 1e-9 else float(np.clip(-(d @ v) / vv, 0.0, HORIZON_S))
    return t, float(np.linalg.norm(d + v * t))


def box_sizes_and_positions():
    """track -> sorted [(frame, ln box width)], and frame -> [(track, class, X, Z)] of every object.

    Box sizes come from tracks_bev.csv (every detection, also those without a BEV position);
    positions from the Kalman output, plus close objects cut off by the hood and the image edge
    (no position), which block the neighbouring lane on their side of the image.
    """
    sizes, positions = defaultdict(list), defaultdict(list)
    placed = set()
    with INPUT_CSV.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            x, z = to_float(row.get('kf_X')), to_float(row.get('kf_Z'))
            if not (math.isfinite(x) and math.isfinite(z)):
                x, z = to_float(row.get('raw_X')), to_float(row.get('raw_Z'))
            if math.isfinite(x) and math.isfinite(z) and z > 0:
                frame, tid = int(row['frame']), int(row['track_id'])
                positions[frame].append((tid, row.get('class', ''), x, z))
                placed.add((frame, tid))
    with TRACKS_CSV.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            frame, tid = int(row['frame']), int(row['track_id'])
            w = to_float(row.get('x2')) - to_float(row.get('x1'))
            if math.isfinite(w) and w > 1:
                sizes[tid].append((frame, math.log(w)))
            if (frame, tid) not in placed and to_float(row.get('y2')) >= SOURCE.bottom_row - 3:
                u = 0.5 * (to_float(row.get('x1')) + to_float(row.get('x2')))
                side = 1.0 if u > SOURCE.size[0] / 2 else -1.0
                positions[frame].append((tid, row.get('class', ''), side * LANE_WIDTH_M, EGO_FRONT_M + 1.0))
    for v in sizes.values():
        v.sort()
    return sizes, positions


def evasive_advice(threat, others):
    """'steer_left' / 'steer_right' / 'brake' for one confirmed alert (see module docstring)."""
    t = threat['ttc_bev'] if math.isfinite(threat['ttc_bev']) else threat['t_min']
    x_hit = threat['x'] + threat['vx_used'] * t       # where the object will be relative to our centre line
    z_limit = threat['z'] + EVADE_LOOKAHEAD_M

    def blocked(side):                               # side: -1 left, +1 right
        lane_x = side * LANE_WIDTH_M
        for tid, cls, x, z in others:
            if tid == threat['tid'] or not EGO_FRONT_M - 1.0 < z < z_limit:
                continue
            if abs(x - lane_x) < EGO_HALF_WIDTH + OBJECT_HALF_WIDTH.get(cls, 0.75) + LATERAL_MARGIN:
                return True
        return False

    first = -1 if x_hit >= 0 else 1                  # away from the object
    for side in (first, -first):
        if not blocked(side):
            return 'steer_left' if side < 0 else 'steer_right'
    return 'brake'


def scale_ttc(samples, frame, fps=10.0):
    """TTC from the growth rate of the box size over the last SCALE_WINDOW frames (inf if not growing)."""
    pts = [(f, ls) for f, ls in samples if frame - SCALE_WINDOW < f <= frame]
    if len(pts) < SCALE_MIN_SAMPLES:
        return math.inf
    t = np.array([f for f, _ in pts]) / fps
    slope = np.polyfit(t - t.mean(), [ls for _, ls in pts], 1)[0]
    return 1.0 / slope if slope > 1e-3 else math.inf


def classify(ttc, min_dist):
    if ttc <= TTC_CRITICAL_S:
        return 'critical'
    if ttc <= TTC_WARNING_S or min_dist < CLOSE_PASS_M:
        return 'warning'
    return 'safe'


def fmt(v):
    return f'{v:.3f}' if math.isfinite(v) else ''


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f'Missing {INPUT_CSV}; run iteration4_robust_kalman.py first.')
    states = []
    skipped_predictions = 0
    with INPUT_CSV.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('velocity_valid') != '1':
                continue
            if row.get('kf_status') != 'accepted':
                skipped_predictions += 1   # pure prediction after a rejected measurement
                continue
            states.append({'frame': int(row['frame']), 'tid': int(row['track_id']),
                           'cls': row.get('class', ''),
                           'x': float(row['kf_X']), 'z': float(row['kf_Z']),
                           'vx': float(row['kf_vx']), 'vz': float(row['kf_vz']),
                           'svx': to_float(row.get('sigma_vx'))})
    states.sort(key=lambda s: (s['frame'], s['tid']))
    sizes, positions = box_sizes_and_positions()

    streak = defaultdict(int)       # track -> consecutive warning-or-worse valid frames
    last_frame = {}                 # track -> last valid frame seen
    events = {}                     # track -> summary of its alerts
    counts = Counter()
    fields = ['frame', 'track_id', 'class', 'kf_X', 'kf_Z', 'kf_vx', 'vx_used', 'kf_vz', 'closing_speed',
              'corridor_half_width', 'in_corridor_now', 'ttc_s', 'ttc_bev_s', 'ttc_scale_s',
              't_closest_s', 'min_dist_m',
              'risk', 'risk_confirmed', 'evade']
    with CONFLICT_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in states:
            hw = EGO_HALF_WIDTH + OBJECT_HALF_WIDTH.get(s['cls'], 0.75) + LATERAL_MARGIN
            significant = math.isfinite(s['svx']) and abs(s['vx']) > LATERAL_SIGMAS * s['svx']
            vx = s['vx'] if significant else 0.0
            counts['lateral_velocity_zeroed'] += not significant
            ttc_bev = time_to_collision(s['x'], s['z'], vx, s['vz'], hw)
            t_min, d_min = closest_approach(s['x'], s['z'], vx, s['vz'])
            ttc_sc = scale_ttc(sizes.get(s['tid'], []), s['frame'])
            if math.isfinite(ttc_sc) and s['z'] > 0:
                ttc_sc *= max(s['z'] - EGO_FRONT_M, 0.0) / s['z']        # camera -> front bumper
            if abs(s['x']) - hw > MAX_OUTSIDE_M:
                ttc_bev, d_min = math.inf, math.inf                     # too far to the side to matter
            if SCALE_CHECK:
                ttc = max(ttc_bev, ttc_sc)
                risk = classify(ttc, d_min if ttc_sc <= HORIZON_S else math.inf)
            else:
                ttc = ttc_bev
                risk = classify(ttc, d_min)
            counts['scale_check_downgraded'] += SCALE_CHECK and risk == 'safe' and classify(ttc_bev, d_min) != 'safe'

            tid = s['tid']
            consecutive = last_frame.get(tid) is not None and s['frame'] - last_frame[tid] <= 2
            streak[tid] = (streak[tid] + 1 if consecutive else 1) if risk != 'safe' else 0
            last_frame[tid] = s['frame']
            confirmed = risk if streak[tid] >= CONFIRM_FRAMES else 'safe'

            counts[f'risk_{risk}'] += 1
            counts[f'confirmed_{confirmed}'] += 1
            if confirmed != 'safe':
                e = events.setdefault(tid, {'class': s['cls'], 'first_frame': s['frame'],
                                            'last_frame': s['frame'], 'frames': 0, 'worst': 'safe',
                                            'min_ttc': math.inf, 'min_dist': math.inf})
                e['last_frame'] = s['frame']
                e['frames'] += 1
                e['min_ttc'] = min(e['min_ttc'], ttc)
                e['min_dist'] = min(e['min_dist'], d_min)
                if RISK_LEVEL[confirmed] > RISK_LEVEL[e['worst']]:
                    e['worst'] = confirmed

            evade = ''
            if confirmed != 'safe':
                evade = evasive_advice({'tid': tid, 'x': s['x'], 'z': s['z'], 'vx_used': vx,
                                        'ttc_bev': ttc_bev, 't_min': t_min}, positions[s['frame']])
                counts[f'evade_{evade}'] += 1
            w.writerow({'frame': s['frame'], 'track_id': tid, 'class': s['cls'],
                        'kf_X': fmt(s['x']), 'kf_Z': fmt(s['z']), 'kf_vx': fmt(s['vx']),
                        'vx_used': fmt(vx), 'kf_vz': fmt(s['vz']), 'closing_speed': fmt(max(0.0, -s['vz'])),
                        'corridor_half_width': fmt(hw), 'in_corridor_now': int(abs(s['x']) <= hw),
                        'ttc_s': fmt(ttc), 'ttc_bev_s': fmt(ttc_bev), 'ttc_scale_s': fmt(ttc_sc),
                        't_closest_s': fmt(t_min), 'min_dist_m': fmt(d_min),
                        'risk': risk, 'risk_confirmed': confirmed, 'evade': evade})

    with EVENTS_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['track_id', 'class', 'worst_risk', 'first_frame', 'last_frame',
                    'alert_frames', 'min_ttc_s', 'min_dist_m'])
        for tid, e in sorted(events.items(), key=lambda kv: kv[1]['first_frame']):
            w.writerow([tid, e['class'], e['worst'], e['first_frame'], e['last_frame'],
                        e['frames'], fmt(e['min_ttc']), fmt(e['min_dist'])])

    metrics = {'states_used': len(states),
               'skipped_rejected_predictions': skipped_predictions,
               'lateral_velocity_zeroed': counts['lateral_velocity_zeroed'],
               'scale_check': int(SCALE_CHECK),
               'scale_check_downgraded': counts['scale_check_downgraded'],
               'tracks': len({s['tid'] for s in states}),
               **{k: counts[k] for k in ('risk_safe', 'risk_warning', 'risk_critical',
                                         'confirmed_safe', 'confirmed_warning', 'confirmed_critical')},
               **{f'evade_{k}': counts[f'evade_{k}'] for k in ('steer_left', 'steer_right', 'brake')},
               'tracks_with_confirmed_alert': len(events),
               'tracks_with_confirmed_critical': sum(e['worst'] == 'critical' for e in events.values())}
    with METRICS_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'value'])
        w.writerows(metrics.items())

    print(f'Per-frame results: {CONFLICT_CSV}')
    print(f'Alert events:      {EVENTS_CSV}')
    print(f'Metrics:           {METRICS_CSV}\n')
    for k, v in metrics.items():
        print(f'{k}: {v}')
    if events:
        print('\nConfirmed alerts (per track):')
        print(f'{"track":>6} {"class":<10}{"worst":<10}{"frames":>13}{"min TTC":>9}{"min dist":>10}')
        for tid, e in sorted(events.items(), key=lambda kv: kv[1]['first_frame']):
            ttc = f'{e["min_ttc"]:.2f}s' if math.isfinite(e['min_ttc']) else '-'
            print(f'{tid:>6} {e["class"]:<10}{e["worst"]:<10}{e["first_frame"]:>6}-{e["last_frame"]:<6}'
                  f'{ttc:>9}{e["min_dist"]:>9.1f}m')
    print('\nCheck each alert against the video (outputs/kitti_bev.mp4) before reporting it.')


if __name__ == '__main__':
    main()