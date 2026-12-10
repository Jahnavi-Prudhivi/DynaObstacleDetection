"""Iteration 4: robust constant-velocity Kalman filter (motion estimation).

Run from anywhere (the script finds the project root itself):
    python src/iteration4_robust_kalman.py

Requires numpy. Input: outputs/tracks_bev.csv (from kitti_bev_demo.py).
Outputs: outputs/iteration4_robust_kalman.csv, outputs/iteration4_metrics.csv

Changes from iteration 3 (each targets a failure found there):
  1. Raw BEV positions (raw_X, raw_Z) as measurements. X/Z are already EMA-smoothed
     in kitti_bev_demo.py, so iterations 1-3 filtered twice, and the EMA's 5 m jump
     reset still let large depth jumps through.
  2. The 60 m cutoff applies to the OUTPUT, not the filter: measurements up to 100 m
     still update it (the distance-dependent noise gives them little weight), so a car
     approaching from far away enters 60 m with a converged velocity instead of
     starting again from 0 m/s.
  3. One row per (frame, track_id), keeping the highest confidence. BEV re-linking can
     give two boxes the same ID in a frame (dt = 0).
  4. Restart a track after a gap > MAX_GAP_SECONDS instead of predicting across it.
  5. Initial position uncertainty taken from the depth noise model (iteration 3 used a
     fixed 2 m, which is overconfident at 50 m where depth std is ~6.6 m).
  6. velocity_valid = 1 only once the filter's own velocity std < RELIABLE_VEL_STD.
     Iterations 2-3 counted the 2nd frame of a track (velocity still ~ the initial 0)
     as valid.
  7. Real KITTI timestamps (image_00/timestamps.txt) when available, else frame / FPS.
  8. Fair comparison: speed statistics of iterations 1-4 on exactly the same
     (frame, track_id) rows that every iteration marked valid.

Velocities are camera-relative (not ego-motion compensated): right for TTC, but a
parked car shows roughly the ego vehicle's speed.
Use rows with velocity_valid == 1 for trajectory prediction and TTC.
"""
import csv
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from sources import get_source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == 'src' else HERE
SOURCE = get_source()          # DOD_SOURCE: KITTI (default) or a Nexar clip, see sources.py
OUT = SOURCE.out_dir           # trajectory_prediction.py and ttc_conflict.py use this too
INPUT_CSV = OUT / 'tracks_bev.csv'
OUTPUT_CSV = OUT / 'iteration4_robust_kalman.csv'
METRICS_CSV = OUT / 'iteration4_metrics.csv'
TIMESTAMPS = SOURCE.timestamps or OUT / 'no_timestamps'   # Nexar: frame / FPS
PREVIOUS = {  # earlier iterations, for the matched-row comparison (optional)
    'iteration1': OUT / 'iteration1_constant_velocity.csv',
    'iteration2': OUT / 'iteration2_kalman.csv',
    'iteration3': OUT / 'iteration3_range_gated_kalman.csv',
}

FPS = 10.0
# Measurement noise grows with distance: depth error ~ Z^2 (pitch error), lateral ~ Z.
LATERAL_STD_BASE = 0.15       # m
LATERAL_STD_PER_M = 0.01      # m per m of depth
DEPTH_STD_BASE = 0.4          # m
DEPTH_STD_PER_M2 = 0.0025     # m per m^2 of depth (~2.6 m at 30 m)
ACCELERATION_STD = 3.0        # m/s^2, white-acceleration process noise
INITIAL_VELOCITY_STD = 15.0   # m/s
GATE_CHI2 = 13.8155           # chi-square(2 dof) 99.9% innovation gate
MAX_CONSECUTIVE_REJECTS = 3   # filter drifted: restart on the current measurement
MAX_GAP_SECONDS = 1.0         # longer gaps restart the track
MAX_DEPTH_M = 60.0            # velocities are reported (velocity_valid) only within this depth
FILTER_MAX_DEPTH_M = 100.0    # measurements up to here still update the filter (heavily down-weighted
                              # by the noise model), so tracks arrive at 60 m with a converged velocity
RELIABLE_VEL_STD = 3.0        # m/s: velocity trusted once its std is below this
THRESHOLDS = (30, 50, 100)    # m/s, implausibility diagnostics (not accuracy)

H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])


def measurement_cov(Z):
    z = max(Z, 0.0)
    sx = LATERAL_STD_BASE + LATERAL_STD_PER_M * z
    sz = DEPTH_STD_BASE + DEPTH_STD_PER_M2 * z * z
    return np.diag([sx * sx, sz * sz])


class CVKalman:
    def __init__(self, X, Z):
        R = measurement_cov(Z)
        self.x = np.array([X, Z, 0.0, 0.0])
        self.P = np.diag([R[0, 0], R[1, 1], INITIAL_VELOCITY_STD ** 2, INITIAL_VELOCITY_STD ** 2])
        self.rejects = 0

    @property
    def vel_std(self):
        return math.sqrt(max(self.P[2, 2], self.P[3, 3], 0.0))

    @property
    def reliable(self):
        return self.vel_std < RELIABLE_VEL_STD

    def step(self, X, Z, dt):
        """Predict over dt, then update with (X, Z) unless the gate rejects it."""
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0.], [0., 0.5 * dt * dt], [dt, 0.], [0., dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + ACCELERATION_STD ** 2 * (G @ G.T)
        R = measurement_cov(Z)
        y = np.array([X, Z]) - H @ self.x
        S = H @ self.P @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > GATE_CHI2:
            self.rejects += 1
            return 'rejected', d2
        self.rejects = 0
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T  # Joseph form
        return 'accepted', d2


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def load_timestamps():
    """Seconds since the first frame, per frame index; None if unavailable/unusable."""
    if not TIMESTAMPS.exists():
        return None
    times = []
    for line in TIMESTAMPS.read_text().split('\n'):
        line = line.strip()
        if not line:
            continue
        date, _, clock = line.partition(' ')
        hms, _, frac = clock.partition('.')
        t = datetime.strptime(f'{date} {hms}', '%Y-%m-%d %H:%M:%S').timestamp()
        times.append(t + float('0.' + (frac or '0')))
    times = np.array(times) - times[0] if times else np.array([])
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        return None
    return times


def fmt(v, nd=3):
    return f'{v:.{nd}f}' if isinstance(v, (int, float)) and math.isfinite(v) else ''


def stats(speeds):
    a = np.asarray(list(speeds), float)
    if not len(a):
        return {}
    out = {'mean_speed_mps': a.mean(), 'median_speed_mps': np.median(a),
           'p95_speed_mps': np.percentile(a, 95), 'max_speed_mps': a.max()}
    for t in THRESHOLDS:
        out[f'above_{t}_count'] = int((a > t).sum())
        out[f'above_{t}_pct'] = 100 * (a > t).mean()
    return out


def median_speed_change(keyed):
    """Median |speed change| between consecutive valid rows of the same track."""
    by_track = defaultdict(list)
    for (frame, tid), s in keyed.items():
        by_track[tid].append((frame, s))
    changes = [abs(b[1] - a[1]) for rows in by_track.values()
               for a, b in zip(sorted(rows), sorted(rows)[1:])]
    return float(np.median(changes)) if changes else math.nan


def load_valid_speeds(path):
    """(frame, track_id) -> speed for rows marked velocity_valid=1; ambiguous keys dropped."""
    speeds, seen = {}, Counter()
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                key = (int(row['frame']), int(row['track_id']))
            except (KeyError, ValueError, TypeError):
                continue
            seen[key] += 1
            if row.get('velocity_valid') == '1':
                s = to_float(row.get('speed'))
                if math.isfinite(s):
                    speeds[key] = s
    return {k: v for k, v in speeds.items() if seen[k] == 1}


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f'Missing {INPUT_CSV}; run kitti_bev_demo.py first.')
    with INPUT_CSV.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        need = {'frame', 'track_id', 'raw_X', 'raw_Z'}
        if not need.issubset(fields):
            raise ValueError(f'Missing columns: {sorted(need - set(fields))}')
        rows = list(reader)

    counts = Counter(input_rows=len(rows))
    best = {}  # keep one row per (frame, track_id): highest confidence
    for row in rows:
        key = (int(row['frame']), int(row['track_id']))
        conf = to_float(row.get('conf'))
        conf = conf if math.isfinite(conf) else -1.0
        if key not in best or conf > best[key][0]:
            best[key] = (conf, row)
    counts['duplicate_rows_dropped'] = len(rows) - len(best)
    rows = [best[k][1] for k in sorted(best)]

    times = load_timestamps()
    timing = 'timestamps.txt' if times is not None else f'frame/{FPS:g} FPS'

    def t_of(frame):
        return times[frame] if times is not None and frame < len(times) else frame / FPS

    extra = ['kf_X', 'kf_Z', 'kf_vx', 'kf_vz', 'kf_speed', 'vx', 'vz', 'speed', 'dt',
             'sigma_vx', 'sigma_vz', 'innovation_d2', 'kf_status', 'kf_reliable',
             'velocity_valid', 'range_eligible']
    out_fields = fields + [c for c in extra if c not in fields]
    filters = {}  # track_id -> (CVKalman, time of last measurement)
    mine = {}     # (frame, track_id) -> speed, valid rows only
    tracks = set()
    OUT.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for row in rows:
            frame, tid = int(row['frame']), int(row['track_id'])
            X, Z = to_float(row['raw_X']), to_float(row['raw_Z'])
            if not (math.isfinite(X) and math.isfinite(Z)):
                counts['missing_position_rows'] += 1
                continue
            tracks.add(tid)
            blank = {c: '' for c in extra}
            if not 0 < Z <= FILTER_MAX_DEPTH_M:
                counts['excluded_depth_rows'] += 1
                blank.update(kf_status='excluded_depth', kf_reliable=0, velocity_valid=0, range_eligible=0)
                row.update(blank)
                writer.writerow(row)
                counts['written_rows'] += 1
                continue
            counts['eligible_rows'] += Z <= MAX_DEPTH_M
            t = t_of(frame)
            dt, d2 = math.nan, math.nan
            prev = filters.get(tid)
            if prev is None:
                kf, status = CVKalman(X, Z), 'initialized'
            else:
                kf, t_prev = prev
                dt = t - t_prev
                if dt <= 0 or dt > MAX_GAP_SECONDS:
                    kf, status = CVKalman(X, Z), 'gap_restart'
                else:
                    status, d2 = kf.step(X, Z, dt)
                    if kf.rejects >= MAX_CONSECUTIVE_REJECTS:
                        kf, status = CVKalman(X, Z), 'reinitialized'
            filters[tid] = (kf, t)
            counts[status] += 1

            x, z, vx, vz = kf.x
            speed = math.hypot(vx, vz)
            in_range = Z <= MAX_DEPTH_M
            valid = int(kf.reliable and in_range and status in ('accepted', 'rejected'))
            if valid:
                mine[(frame, tid)] = speed
            row.update(kf_X=fmt(x), kf_Z=fmt(z), kf_vx=fmt(vx), kf_vz=fmt(vz), kf_speed=fmt(speed),
                       vx=fmt(vx), vz=fmt(vz), speed=fmt(speed), dt=fmt(dt), innovation_d2=fmt(d2),
                       sigma_vx=fmt(math.sqrt(max(kf.P[2, 2], 0))), sigma_vz=fmt(math.sqrt(max(kf.P[3, 3], 0))),
                       kf_status=status, kf_reliable=int(kf.reliable), velocity_valid=valid,
                       range_eligible=int(in_range))
            writer.writerow(row)
            counts['written_rows'] += 1

    metrics = {
        'timing_source': timing,
        'max_depth_m': MAX_DEPTH_M,
        'filter_max_depth_m': FILTER_MAX_DEPTH_M,
        'input_rows': counts['input_rows'],
        'duplicate_rows_dropped': counts['duplicate_rows_dropped'],
        'missing_position_rows': counts['missing_position_rows'],
        'written_rows': counts['written_rows'],
        'unique_tracks': len(tracks),
        'excluded_depth_rows': counts['excluded_depth_rows'],
        'eligible_rows': counts['eligible_rows'],
        'initializations': counts['initialized'],
        'gap_restarts': counts['gap_restart'],
        'accepted_updates': counts['accepted'],
        'rejected_updates': counts['rejected'],
        'reinitializations': counts['reinitialized'],
        'valid_velocity_estimates': len(mine),
        'valid_pct_of_eligible': 100 * len(mine) / counts['eligible_rows'] if counts['eligible_rows'] else math.nan,
    }
    metrics.update(stats(mine.values()))
    metrics['median_abs_speed_change_mps'] = median_speed_change(mine)

    # Fair comparison: only rows that EVERY available iteration marked valid.
    others = {name: load_valid_speeds(p) for name, p in PREVIOUS.items() if p.exists()}
    if others:
        common = set(mine).intersection(*(set(d) for d in others.values()))
        metrics['matched_rows_all_iterations'] = len(common)
        metrics['matched_iterations'] = ' '.join(list(others) + ['iteration4'])
        for name, d in list(others.items()) + [('iteration4', mine)]:
            sub = {k: d[k] for k in common}
            s = stats(sub.values())
            for key in ('mean_speed_mps', 'median_speed_mps', 'p95_speed_mps', 'max_speed_mps',
                        'above_30_pct', 'above_50_pct', 'above_100_pct'):
                metrics[f'matched_{name}_{key}'] = s.get(key, math.nan)
            metrics[f'matched_{name}_median_abs_speed_change_mps'] = median_speed_change(sub)

    with METRICS_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'value'])
        for k, v in metrics.items():
            w.writerow([k, round(v, 3) if isinstance(v, float) else v])

    print(f'Output CSV:  {OUTPUT_CSV}')
    print(f'Metrics CSV: {METRICS_CSV}')
    print('\nITERATION 4: ROBUST KALMAN (raw input, dedup, gap restart, reliability flag)')
    for k, v in metrics.items():
        print(f'{k}: {v:.3f}' if isinstance(v, float) else f'{k}: {v}')
    if not others:
        print('\nTip: run iterations 1-3 first to get the matched-row comparison.')
    print('\nCamera-relative velocities; use velocity_valid == 1 rows for prediction/TTC.')


if __name__ == '__main__':
    main()