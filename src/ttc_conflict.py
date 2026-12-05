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

Limitations: straight ego path (no turning; OXTS yaw rate could curve it), flat-ground
depth (error grows with Z^2), camera-relative velocities from a monocular camera.
"""
import csv
import math
from collections import Counter, defaultdict

import numpy as np

from iteration4_robust_kalman import OUT, to_float

INPUT_CSV = OUT / 'iteration4_robust_kalman.csv'
CONFLICT_CSV = OUT / 'ttc_conflicts.csv'
EVENTS_CSV = OUT / 'ttc_events.csv'
METRICS_CSV = OUT / 'ttc_metrics.csv'

HORIZON_S = 3.0          # look this far ahead
EGO_HALF_WIDTH = 0.9     # m, KITTI VW Passat is ~1.8 m wide
EGO_FRONT_M = 1.5        # m, camera -> front bumper along Z (approximate; adjust if known)
LATERAL_MARGIN = 0.3     # m, safety margin added on each side of the corridor
TTC_CRITICAL_S = 1.5
TTC_WARNING_S = 3.0
CLOSE_PASS_M = 2.0       # closest approach below this within the horizon -> warning
CONFIRM_FRAMES = 2
LATERAL_SIGMAS = 2.0    # use vx only if |vx| > this many sigma_vx
OBJECT_HALF_WIDTH = {'car': 0.9, 'truck': 1.25, 'bus': 1.3, 'person': 0.3,
                     'bicycle': 0.3, 'motorcycle': 0.4}
RISK_LEVEL = {'safe': 0, 'warning': 1, 'critical': 2}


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

    streak = defaultdict(int)       # track -> consecutive warning-or-worse valid frames
    last_frame = {}                 # track -> last valid frame seen
    events = {}                     # track -> summary of its alerts
    counts = Counter()
    fields = ['frame', 'track_id', 'class', 'kf_X', 'kf_Z', 'kf_vx', 'vx_used', 'kf_vz', 'closing_speed',
              'corridor_half_width', 'in_corridor_now', 'ttc_s', 't_closest_s', 'min_dist_m',
              'risk', 'risk_confirmed']
    with CONFLICT_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in states:
            hw = EGO_HALF_WIDTH + OBJECT_HALF_WIDTH.get(s['cls'], 0.75) + LATERAL_MARGIN
            significant = math.isfinite(s['svx']) and abs(s['vx']) > LATERAL_SIGMAS * s['svx']
            vx = s['vx'] if significant else 0.0
            counts['lateral_velocity_zeroed'] += not significant
            ttc = time_to_collision(s['x'], s['z'], vx, s['vz'], hw)
            t_min, d_min = closest_approach(s['x'], s['z'], vx, s['vz'])
            risk = classify(ttc, d_min)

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

            w.writerow({'frame': s['frame'], 'track_id': tid, 'class': s['cls'],
                        'kf_X': fmt(s['x']), 'kf_Z': fmt(s['z']), 'kf_vx': fmt(s['vx']),
                        'vx_used': fmt(vx), 'kf_vz': fmt(s['vz']), 'closing_speed': fmt(max(0.0, -s['vz'])),
                        'corridor_half_width': fmt(hw), 'in_corridor_now': int(abs(s['x']) <= hw),
                        'ttc_s': fmt(ttc), 't_closest_s': fmt(t_min), 'min_dist_m': fmt(d_min),
                        'risk': risk, 'risk_confirmed': confirmed})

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
               'tracks': len({s['tid'] for s in states}),
               **{k: counts[k] for k in ('risk_safe', 'risk_warning', 'risk_critical',
                                         'confirmed_safe', 'confirmed_warning', 'confirmed_critical')},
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