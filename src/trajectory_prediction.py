"""Short-term trajectory prediction from the iteration-4 Kalman states.

Run after iteration4_robust_kalman.py (from anywhere):
    python src/trajectory_prediction.py

Input:   outputs/iteration4_robust_kalman.csv  (rows with velocity_valid == 1)
Outputs: outputs/trajectory_predictions.csv    one row per (frame, track, model, horizon)
         outputs/trajectory_metrics.csv        ADE / FDE per model and horizon

Models (camera-relative BEV, X = right, Z = forward, metres):
  cv      constant velocity:      p(t) = p0 + v t
  ca      constant acceleration:  p(t) = p0 + v t + a t^2 / 2, with a estimated from the
          change in filtered velocity over the last ~0.5 s (clipped to +-MAX_ACCEL)
  static  object stays where it is (reference baseline, not a real predictor)

Uncertainty (cv model): std(t)^2 = std_pos^2 + (std_v t)^2 + (accel_std t^2 / 2)^2,
from the filter's own velocity std and the iteration-4 noise model.

Evaluation: a prediction made at frame f for horizon h is compared with the track's
own RAW BEV measurement at the frame closest to time t_f + h (within half a frame),
only if that measurement is within 60 m. Raw measurements are noisy (depth std
~0.4 m up close, ~2.6 m at 30 m), so errors include that noise floor; compare models
with each other rather than reading the numbers as absolute accuracy.
ADE = mean error over all steps up to h; FDE = error at h.
Two subsets: 'all' (every prediction with a measurement at h; the set of objects shrinks
as h grows, favouring long-lived, easy tracks) and 'fixed' (only predictions measured at
1, 2 AND 3 s, so all horizons compare the same objects).
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from iteration4_robust_kalman import (ACCELERATION_STD, FPS, MAX_DEPTH_M, OUT,
                                      load_timestamps, measurement_cov, to_float)

INPUT_CSV = OUT / 'iteration4_robust_kalman.csv'
PRED_CSV = OUT / 'trajectory_predictions.csv'
METRICS_CSV = OUT / 'trajectory_metrics.csv'

HORIZON_S = 3.0               # predict this far ahead
STEP_S = 0.1                  # output resolution (one KITTI frame)
EVAL_HORIZONS_S = (1.0, 2.0, 3.0)
ACCEL_WINDOW_S = 0.5          # velocity change over this window gives the CA acceleration
MAX_ACCEL = 4.0               # m/s^2, clip for the CA model (noisy velocity differences)
MODELS = ('cv', 'ca', 'static')


def predict(model, p0, v, a, t):
    if model == 'static':
        return p0.copy()
    if model == 'cv':
        return p0 + v * t
    return p0 + v * t + 0.5 * a * t * t


def load_states():
    """Per track, time-ordered list of dicts for every written row (valid or not)."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f'Missing {INPUT_CSV}; run iteration4_robust_kalman.py first.')
    times = load_timestamps()

    def t_of(frame):
        return times[frame] if times is not None and frame < len(times) else frame / FPS

    tracks = defaultdict(list)
    with INPUT_CSV.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            frame, tid = int(row['frame']), int(row['track_id'])
            rec = {'frame': frame, 'tid': tid, 't': t_of(frame), 'cls': row.get('class', ''),
                   'raw': np.array([to_float(row['raw_X']), to_float(row['raw_Z'])]),
                   'valid': row.get('velocity_valid') == '1', 'status': row.get('kf_status', '')}
            if rec['valid']:
                rec['p'] = np.array([float(row['kf_X']), float(row['kf_Z'])])
                rec['v'] = np.array([float(row['kf_vx']), float(row['kf_vz'])])
                rec['sv'] = np.array([float(row['sigma_vx']), float(row['sigma_vz'])])
            tracks[tid].append(rec)
    for recs in tracks.values():
        recs.sort(key=lambda r: r['t'])
    return tracks, ('timestamps.txt' if times is not None else f'frame/{FPS:g} FPS')


def acceleration(recs, i):
    """CA acceleration at recs[i] from the valid state ~ACCEL_WINDOW_S earlier, else 0.

    Stops at a filter restart, since velocities before it belong to a different estimate.
    """
    cur = recs[i]
    for j in range(i - 1, -1, -1):
        prev = recs[j]
        if prev['status'] in ('initialized', 'gap_restart', 'reinitialized'):
            break
        dt = cur['t'] - prev['t']
        if prev['valid'] and dt >= ACCEL_WINDOW_S - 0.05:
            return np.clip((cur['v'] - prev['v']) / dt, -MAX_ACCEL, MAX_ACCEL)
    return np.zeros(2)


def future_measurement(recs, i, h):
    """Raw (X, Z) of the same track at ~t_i + h, or None (missing, too far, or after a restart)."""
    target = recs[i]['t'] + h
    for rec in recs[i + 1:]:
        if rec['status'] in ('gap_restart', 'reinitialized'):
            return None            # the track was restarted: may no longer be the same object
        if abs(rec['t'] - target) <= 0.5 / FPS:
            ok = np.all(np.isfinite(rec['raw'])) and 0 < rec['raw'][1] <= MAX_DEPTH_M
            return rec['raw'] if ok else None
        if rec['t'] > target:
            return None
    return None


def main():
    tracks, timing = load_states()
    steps = np.round(np.arange(STEP_S, HORIZON_S + 1e-9, STEP_S), 3)
    errors = {(sub, m, h): {'ade': [], 'fde': []}
              for sub in ('all', 'fixed') for m in MODELS for h in EVAL_HORIZONS_S}
    n_states = 0

    with PRED_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'track_id', 'class', 'model', 'horizon_s', 'pred_X', 'pred_Z',
                    'std_X', 'std_Z', 'kf_X', 'kf_Z', 'kf_vx', 'kf_vz', 'acc_x', 'acc_z'])
        for recs in tracks.values():
            for i, r in enumerate(recs):
                if not r['valid']:
                    continue
                n_states += 1
                a = acceleration(recs, i)
                pos_std = np.sqrt(np.diag(measurement_cov(r['p'][1])))  # conservative position std
                for model in MODELS:
                    for t in steps:
                        p = predict(model, r['p'], r['v'], a, t)
                        std = np.sqrt(pos_std ** 2 + (r['sv'] * t) ** 2 + (0.5 * ACCELERATION_STD * t * t) ** 2)
                        w.writerow([r['frame'], r['tid'], r['cls'], model, f'{t:.1f}',
                                    f'{p[0]:.3f}', f'{p[1]:.3f}', f'{std[0]:.3f}', f'{std[1]:.3f}',
                                    f'{r["p"][0]:.3f}', f'{r["p"][1]:.3f}', f'{r["v"][0]:.3f}',
                                    f'{r["v"][1]:.3f}', f'{a[0]:.3f}', f'{a[1]:.3f}'])

                # evaluation against the track's later raw measurements
                per_h = {}
                for h in EVAL_HORIZONS_S:
                    final = future_measurement(recs, i, h)
                    if final is None:
                        continue
                    per_h[h] = {}
                    for model in MODELS:
                        errs = []
                        for t in steps[steps <= h + 1e-9]:
                            m = future_measurement(recs, i, t)
                            if m is not None:
                                errs.append(np.linalg.norm(predict(model, r['p'], r['v'], a, t) - m))
                        fde = np.linalg.norm(predict(model, r['p'], r['v'], a, h) - final)
                        per_h[h][model] = (float(np.mean(errs)), float(fde))
                fixed = len(per_h) == len(EVAL_HORIZONS_S)  # measured at every horizon
                for h, by_model in per_h.items():
                    for model, (ade, fde) in by_model.items():
                        for subset in (('all', 'fixed') if fixed else ('all',)):
                            errors[(subset, model, h)]['ade'].append(ade)
                            errors[(subset, model, h)]['fde'].append(fde)

    rows = []
    for subset in ('all', 'fixed'):
        for h in EVAL_HORIZONS_S:
            for model in MODELS:
                e = errors[(subset, model, h)]
                n = len(e['fde'])
                rows.append([subset, model, h, n,
                             *(round(float(np.mean(e[k])), 3) if n else '' for k in ('ade', 'fde')),
                             round(float(np.median(e['fde'])), 3) if n else ''])
    with METRICS_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['subset', 'model', 'horizon_s', 'n_predictions', 'ADE_m', 'FDE_m', 'median_FDE_m'])
        w.writerows(rows)

    print(f'Predictions: {PRED_CSV}')
    print(f'Metrics:     {METRICS_CSV}')
    print(f'Timing: {timing}; valid Kalman states used: {n_states}; '
          f'{len(steps)} steps of {STEP_S}s up to {HORIZON_S}s per model\n')
    for subset, title in (('all', 'ALL predictions (each horizon has its own set of objects)'),
                          ('fixed', 'FIXED set (only predictions measured at every horizon: fair across horizons)')):
        print(title)
        print(f'{"model":<8}{"horizon":>8}{"n":>7}{"ADE (m)":>10}{"FDE (m)":>10}{"med FDE":>10}')
        for sub, model, h, n, ade, fde, med in rows:
            if sub == subset:
                print(f'{model:<8}{h:>7.1f}s{n:>7}{ade:>10}{fde:>10}{med:>10}')
        print()
    print('\nErrors are vs. noisy raw BEV measurements (camera-relative); compare models, '
          'not absolute values. "static" is a reference baseline.')


if __name__ == '__main__':
    main()