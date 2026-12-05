"""Iteration 3: Kalman filtering with a 60 m BEV depth reliability cutoff.

Place next to iteration2_kalman.py in src/ and run from project root:
    python src/iteration3_range_gated_kalman.py

Requires numpy and the unchanged outputs/tracks_bev.csv. Also reads
outputs/iteration2_kalman.csv for an optional matched-row comparison.
"""
import csv
import math
from collections import Counter
from pathlib import Path
import numpy as np

from iteration2_kalman import (FPS, transition, process_covariance,
    measurement_covariance, initialize, GATE_CHI2,
    MAX_CONSECUTIVE_REJECTIONS, fmt)

INPUT = Path('outputs/tracks_bev.csv')
PREVIOUS = Path('outputs/iteration2_kalman.csv')
OUTPUT = Path('outputs/iteration3_range_gated_kalman.csv')
METRICS = Path('outputs/iteration3_metrics.csv')
MAX_DEPTH_M = 60.0


def stats(speeds):
    a = np.asarray(speeds, dtype=float)
    result = {'count': len(a)}
    for label, val in [('mean_speed_mps', np.mean(a) if len(a) else float('nan')),
                       ('median_speed_mps', np.median(a) if len(a) else float('nan')),
                       ('p95_speed_mps', np.percentile(a, 95) if len(a) else float('nan')),
                       ('max_speed_mps', np.max(a) if len(a) else float('nan'))]:
        result[label] = fmt(val)
    for t in (30, 50, 100):
        n = int(np.sum(a > t))
        result[f'above_{t}_count'] = n
        result[f'above_{t}_pct'] = fmt(100 * n / len(a)) if len(a) else ''
    return result


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f'Missing {INPUT}; run the BEV pipeline first')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    I = np.eye(4)
    filters = {}
    counts = Counter()
    speeds = []
    speed_changes = []
    previous_speed = {}
    matched = {}
    tracks_seen = set()

    # We compare ONLY exactly matching (frame, track_id) rows that both
    # iterations marked velocity_valid=1. No misleading comparison of
    # different row populations.
    prior = {}
    if PREVIOUS.exists():
        with PREVIOUS.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                try:
                    key = (int(row['frame']), int(row['track_id']))
                    if row.get('velocity_valid') == '1':
                        prior.setdefault(key, []).append(float(row['speed']))
                except (ValueError, KeyError, TypeError):
                    pass

    with INPUT.open(newline='', encoding='utf-8-sig') as source, OUTPUT.open('w', newline='', encoding='utf-8') as dest:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {'frame','track_id','X','Z'}.issubset(reader.fieldnames):
            raise ValueError('Input needs frame, track_id, X, Z columns')
        extra = ['kf_X','kf_Z','vx','vz','speed','dt','velocity_valid',
                 'kf_status','innovation_d2','sigma_vx','sigma_vz','range_eligible']
        fields = list(reader.fieldnames) + [c for c in extra if c not in reader.fieldnames]
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        for row in reader:
            counts['input_rows'] += 1
            if not row['X'] or not row['Z']:
                counts['missing_position_rows'] += 1
                continue
            try:
                frame, tid = int(row['frame']), int(row['track_id'])
                X, Z = float(row['X']), float(row['Z'])
                if not all(map(math.isfinite, (X, Z))):
                    raise ValueError('nonfinite')
            except (ValueError, TypeError):
                counts['invalid_input_rows'] += 1
                continue
            tracks_seen.add(tid)
            dt = 0.0
            d2 = ''
            valid = 0
            eligible = 0 <= Z <= MAX_DEPTH_M
            if not eligible:
                counts['excluded_depth_rows'] += 1
                # Excluded rows do not alter the filter state or its timestamp.
                # If an object later returns to range, the filter predicts
                # across the entire elapsed interval.
                row.update({'kf_X':'','kf_Z':'','vx':'','vz':'','speed':'',
                            'dt':'','velocity_valid':0,'kf_status':'excluded_depth',
                            'innovation_d2':'','sigma_vx':'','sigma_vz':'',
                            'range_eligible':0})
                writer.writerow(row)
                counts['written_rows'] += 1
                continue
            counts['eligible_rows'] += 1
            if tid not in filters:
                x, P = initialize(X, Z)
                filters[tid] = (frame, x, P, 0)
                status = 'initialized'
                counts['initializations'] += 1
            else:
                prev_frame, x, P, rejects = filters[tid]
                dt = (frame - prev_frame) / FPS
                if dt <= 0:
                    status = 'nonpositive_dt'
                    counts['nonpositive_dt_rows'] += 1
                else:
                    F = transition(dt)
                    xp = F @ x
                    Pp = F @ P @ F.T + process_covariance(dt)
                    R = measurement_covariance(Z)
                    innovation = np.array([X, Z]) - H @ xp
                    S = H @ Pp @ H.T + R
                    d2 = float(innovation @ np.linalg.solve(S, innovation))
                    if d2 <= GATE_CHI2:
                        K = np.linalg.solve(S, H @ Pp).T
                        x = xp + K @ innovation
                        A = I - K @ H
                        P = A @ Pp @ A.T + K @ R @ K.T
                        rejects = 0
                        status = 'accepted'
                        counts['accepted_updates'] += 1
                    else:
                        x, P = xp, Pp
                        rejects += 1
                        status = 'rejected'
                        counts['rejected_updates'] += 1
                        if rejects >= MAX_CONSECUTIVE_REJECTIONS:
                            x, P = initialize(X, Z)
                            rejects = 0
                            status = 'reinitialized'
                            counts['reinitializations'] += 1
                            previous_speed.pop(tid, None)
                    filters[tid] = (frame, x, P, rejects)
                    if status in ('accepted','rejected'):
                        valid = 1
                        speed = float(math.hypot(x[2], x[3]))
                        speeds.append(speed)
                        counts['valid_velocity_estimates'] += 1
                        if tid in previous_speed:
                            speed_changes.append(abs(speed - previous_speed[tid]))
                        previous_speed[tid] = speed
                        key = (frame, tid)
                        if key in prior and prior[key]:
                            matched.setdefault(key, [prior[key].pop(0), speed])
            _, x, P, _ = filters[tid]
            row.update({'kf_X':fmt(x[0]), 'kf_Z':fmt(x[1]),
                        'vx':fmt(x[2]),'vz':fmt(x[3]),
                        'speed':fmt(math.hypot(x[2], x[3])), 'dt':fmt(dt),
                        'velocity_valid':valid,'kf_status':status,
                        'innovation_d2':fmt(d2) if d2 != '' else '',
                        'sigma_vx':fmt(math.sqrt(max(0, P[2,2]))),
                        'sigma_vz':fmt(math.sqrt(max(0, P[3,3]))),
                        'range_eligible':1})
            writer.writerow(row)
            counts['written_rows'] += 1

    metrics = {'max_depth_m': MAX_DEPTH_M,
               'input_rows': counts['input_rows'],
               'written_rows': counts['written_rows'],
               'unique_tracks_all':len(tracks_seen),
               'unique_tracks_eligible':len(filters),
               'missing_position_rows':counts['missing_position_rows'],
               'invalid_input_rows':counts['invalid_input_rows'],
               'excluded_depth_rows':counts['excluded_depth_rows'],
               'eligible_rows':counts['eligible_rows'],
               'initializations':counts['initializations'],
               'nonpositive_dt_rows':counts['nonpositive_dt_rows'],
               'accepted_updates':counts['accepted_updates'],
               'rejected_updates':counts['rejected_updates'],
               'reinitializations':counts['reinitializations'],
               'valid_velocity_estimates':counts['valid_velocity_estimates']}
    metrics.update({k:v for k,v in stats(speeds).items() if k != 'count'})
    metrics['median_abs_speed_change_mps'] = fmt(np.median(speed_changes)) if speed_changes else ''
    metrics['matched_valid_rows_with_iteration2'] = len(matched)
    if matched:
        old = stats([p[0] for p in matched.values()])
        new = stats([p[1] for p in matched.values()])
        for name in ('mean_speed_mps','median_speed_mps','p95_speed_mps','max_speed_mps',
                     'above_30_pct','above_50_pct','above_100_pct'):
            metrics['matched_iteration2_' + name] = old[name]
            metrics['matched_iteration3_' + name] = new[name]
    with METRICS.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['metric','value'])
        w.writerows(metrics.items())
    print(f'Output CSV: {OUTPUT.resolve()}')
    print(f'Metrics CSV: {METRICS.resolve()}')
    print('\nITERATION 3: KALMAN + 60 m RANGE CUTOFF')
    for k,v in metrics.items():
        print(f'{k}: {v}')
    if not prior:
        print('\nTip: run iteration2_kalman.py first to enable matched-row comparison.')
    print('\nCamera-relative velocities; thresholds are diagnostics, not ground-truth accuracy.')
    print('Depth cutoff deliberately removes distant observations; report coverage alongside outliers.')


if __name__ == '__main__':
    main()
