"""Iteration 2: constant-velocity Kalman motion estimation from the SAME BEV CSV as iteration 1.

Run from the DynaObstacleDetection project root:
    python src/iteration2_kalman.py

Requires: numpy (pip install numpy)
Input: outputs/tracks_bev.csv
Outputs: outputs/iteration2_kalman.csv, outputs/iteration2_metrics.csv

All velocities are camera-relative; no ego-motion compensation is applied.
"""
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

FPS = 10.0
INPUT_CSV = Path('outputs/tracks_bev.csv')
OUTPUT_CSV = Path('outputs/iteration2_kalman.csv')
METRICS_CSV = Path('outputs/iteration2_metrics.csv')

# Tunable model assumptions (not learned from ground truth).
ACCEL_STD_MPS2 = 3.0
INITIAL_POSITION_STD_M = 2.0
INITIAL_VELOCITY_STD_MPS = 20.0
# Position measurement noise grows with distance (monocular depth uncertainty).
LATERAL_STD_BASE_M = 0.15
LATERAL_STD_PER_M = 0.01
DEPTH_STD_BASE_M = 0.4
DEPTH_STD_QUADRATIC = 0.0025
# 99.9% chi-square threshold for 2D innovation (2 degrees of freedom).
GATE_CHI2 = 13.8155
MAX_CONSECUTIVE_REJECTIONS = 3


def transition(dt):
    F = np.eye(4)
    F[0, 2] = dt
    F[1, 3] = dt
    return F


def process_covariance(dt):
    # White acceleration noise applied to both axes.
    G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
    return (ACCEL_STD_MPS2 ** 2) * (G @ G.T)


def measurement_covariance(z):
    depth = max(0.0, float(z))
    sx = LATERAL_STD_BASE_M + LATERAL_STD_PER_M * depth
    sz = DEPTH_STD_BASE_M + DEPTH_STD_QUADRATIC * depth * depth
    return np.diag([sx * sx, sz * sz])


def initialize(X, Z):
    state = np.array([X, Z, 0.0, 0.0], dtype=float)
    P = np.diag([INITIAL_POSITION_STD_M ** 2] * 2 + [INITIAL_VELOCITY_STD_MPS ** 2] * 2)
    return state, P


def percentile(values, q):
    return float(np.percentile(values, q)) if values else float('nan')


def fmt(v):
    return round(float(v), 3) if math.isfinite(float(v)) else ''


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f'Input not found: {INPUT_CSV}. Run the BEV pipeline first.')
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    I = np.eye(4)
    tracks = {}  # ID -> (frame, state, covariance, consecutive rejections)
    counts = Counter()
    speeds = []
    innovations = []
    speed_changes = []
    last_valid_speed = {}
    unique_tracks = set()

    with INPUT_CSV.open('r', newline='', encoding='utf-8-sig') as source, OUTPUT_CSV.open('w', newline='', encoding='utf-8') as dest:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError('Input CSV is empty or missing headers')
        required = {'frame', 'track_id', 'X', 'Z'}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f'Missing columns: {sorted(required - set(reader.fieldnames))}')
        extras = ['kf_X', 'kf_Z', 'vx', 'vz', 'speed', 'dt', 'velocity_valid', 'kf_status', 'innovation_d2', 'sigma_vx', 'sigma_vz']
        fields = list(reader.fieldnames) + [name for name in extras if name not in reader.fieldnames]
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()

        for row in reader:
            counts['input_rows'] += 1
            if not row['X'] or not row['Z']:
                counts['missing_position_rows'] += 1
                continue
            try:
                frame = int(row['frame'])
                track_id = int(row['track_id'])
                X, Z = float(row['X']), float(row['Z'])
            except (ValueError, TypeError):
                counts['invalid_input_rows'] += 1
                continue
            if not all(map(math.isfinite, [X, Z])):
                counts['invalid_input_rows'] += 1
                continue
            unique_tracks.add(track_id)
            dt = 0.0
            d2 = ''
            valid = 0

            if track_id not in tracks:
                x, P = initialize(X, Z)
                tracks[track_id] = (frame, x, P, 0)
                status = 'initialized'
                counts['initializations'] += 1
            else:
                prev_frame, x, P, rejects = tracks[track_id]
                dt = (frame - prev_frame) / FPS
                if dt <= 0:
                    counts['nonpositive_dt_rows'] += 1
                    status = 'nonpositive_dt'
                    # Do not update filter or overwrite last valid state.
                else:
                    F = transition(dt)
                    x_pred = F @ x
                    P_pred = F @ P @ F.T + process_covariance(dt)
                    R = measurement_covariance(Z)
                    y = np.array([X, Z]) - H @ x_pred
                    S = H @ P_pred @ H.T + R
                    d2 = float(y @ np.linalg.solve(S, y))
                    innovations.append(d2)
                    if d2 <= GATE_CHI2:
                        K = np.linalg.solve(S, H @ P_pred).T
                        x = x_pred + K @ y
                        A = I - K @ H
                        P = A @ P_pred @ A.T + K @ R @ K.T  # Joseph form
                        rejects = 0
                        status = 'accepted'
                        counts['accepted_updates'] += 1
                    else:
                        x, P = x_pred, P_pred
                        rejects += 1
                        status = 'rejected'
                        counts['rejected_updates'] += 1
                        if rejects >= MAX_CONSECUTIVE_REJECTIONS:
                            x, P = initialize(X, Z)
                            rejects = 0
                            status = 'reinitialized'
                            counts['reinitializations'] += 1
                            last_valid_speed.pop(track_id, None)
                    tracks[track_id] = (frame, x, P, rejects)
                    if status in ('accepted', 'rejected'):
                        valid = 1
                        speed = float(math.hypot(x[2], x[3]))
                        speeds.append(speed)
                        counts['valid_velocity_estimates'] += 1
                        if track_id in last_valid_speed:
                            speed_changes.append(abs(speed - last_valid_speed[track_id]))
                        last_valid_speed[track_id] = speed

            # Read state from cache (also handles duplicate/out-of-order rows).
            _, x, P, _ = tracks[track_id]
            row.update({
                'kf_X': fmt(x[0]), 'kf_Z': fmt(x[1]),
                'vx': fmt(x[2]), 'vz': fmt(x[3]),
                'speed': fmt(math.hypot(x[2], x[3])), 'dt': fmt(dt),
                'velocity_valid': valid, 'kf_status': status,
                'innovation_d2': fmt(d2) if d2 != '' else '',
                'sigma_vx': fmt(math.sqrt(max(0., P[2, 2]))),
                'sigma_vz': fmt(math.sqrt(max(0., P[3, 3])))
            })
            writer.writerow(row)
            counts['written_rows'] += 1

    metrics = {
        'input_rows': counts['input_rows'],
        'written_rows': counts['written_rows'],
        'unique_tracks': len(unique_tracks),
        'missing_position_rows': counts['missing_position_rows'],
        'invalid_input_rows': counts['invalid_input_rows'],
        'initializations': counts['initializations'],
        'nonpositive_dt_rows': counts['nonpositive_dt_rows'],
        'accepted_updates': counts['accepted_updates'],
        'rejected_updates': counts['rejected_updates'],
        'reinitializations': counts['reinitializations'],
        'valid_velocity_estimates': counts['valid_velocity_estimates'],
        'mean_speed_mps': fmt(np.mean(speeds)) if speeds else '',
        'median_speed_mps': fmt(np.median(speeds)) if speeds else '',
        'p95_speed_mps': fmt(percentile(speeds, 95)) if speeds else '',
        'max_speed_mps': fmt(max(speeds)) if speeds else '',
        'median_abs_speed_change_mps': fmt(np.median(speed_changes)) if speed_changes else '',
    }
    for threshold in (30, 50, 100):
        n = sum(s > threshold for s in speeds)
        metrics[f'speed_above_{threshold}_mps_count'] = n
        metrics[f'speed_above_{threshold}_mps_pct'] = fmt(100 * n / len(speeds)) if speeds else ''
    with METRICS_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        writer.writerows(metrics.items())
    print(f'Motion CSV saved to: {OUTPUT_CSV.resolve()}')
    print(f'Metrics saved to: {METRICS_CSV.resolve()}')
    print('\nITERATION 2 KALMAN METRICS (valid velocities only)')
    for k, v in metrics.items():
        print(f'{k}: {v}')
    print('\nNote: camera-relative velocities, not ego-motion compensated.')
    print('Threshold exceedances measure implausibility, not ground-truth error.')


if __name__ == '__main__':
    main()
