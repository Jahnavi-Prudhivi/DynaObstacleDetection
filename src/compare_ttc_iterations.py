"""Compare Iteration 9 (basic TTC) and Iteration 10 (robust TTC).

Place this file in src/ alongside ttc_conflict.py, sources.py and
iteration4_robust_kalman.py. First run the existing robust Kalman stage.
Run: python src/compare_ttc_iterations.py

Uses the SAME Kalman states and track detections for both variants.
Creates separate CSVs so neither run overwrites the other.
"""
import csv
import os
from pathlib import Path
from collections import defaultdict
import ttc_conflict as ttc

OUT = ttc.OUT
CONFIGS = {
    'iteration9': dict(CONFIRM_FRAMES=1, SCALE_CHECK=False,
                       LATERAL_SIGMAS=0.0, MAX_OUTSIDE_M=float('inf')),
    'iteration10': dict(CONFIRM_FRAMES=4, SCALE_CHECK=True,
                        LATERAL_SIGMAS=2.0, MAX_OUTSIDE_M=1.0),
}

def read_metrics(path):
    with path.open(newline='', encoding='utf-8') as f:
        return {r['metric']: r['value'] for r in csv.DictReader(f)}

def alert_frames(path):
    frames = set()
    with path.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['risk_confirmed'] in ('warning', 'critical'):
                frames.add(int(r['frame']))
    return frames

def main():
    if not ttc.INPUT_CSV.exists():
        raise SystemExit(f'Missing {ttc.INPUT_CSV}. Run iteration4_robust_kalman.py first.')
    if not ttc.TRACKS_CSV.exists():
        raise SystemExit(f'Missing {ttc.TRACKS_CSV}. Run the BEV tracking stage first.')
    original = {name: getattr(ttc, name) for name in next(iter(CONFIGS.values()))}
    original_paths = (ttc.CONFLICT_CSV, ttc.EVENTS_CSV, ttc.METRICS_CSV)
    rows = []
    try:
        for name, settings in CONFIGS.items():
            for key, value in settings.items():
                setattr(ttc, key, value)
            ttc.CONFLICT_CSV = OUT / f'{name}_ttc_conflicts.csv'
            ttc.EVENTS_CSV = OUT / f'{name}_ttc_events.csv'
            ttc.METRICS_CSV = OUT / f'{name}_ttc_metrics.csv'
            print(f'\n=== Running {name} ===')
            ttc.main()
            m = read_metrics(ttc.METRICS_CSV)
            af = alert_frames(ttc.CONFLICT_CSV)
            rows.append({'iteration': name, 'source': os.environ.get('DOD_SOURCE', 'default'),
                         'states_used': m['states_used'],
                         'tracks': m['tracks'],
                         'confirmed_alert_frames': len(af),
                         'confirmed_warning_rows': m['confirmed_warning'],
                         'confirmed_critical_rows': m['confirmed_critical'],
                         'tracks_with_confirmed_alert': m['tracks_with_confirmed_alert'],
                         'scale_check_downgraded': m['scale_check_downgraded'],
                         'lateral_velocity_zeroed': m['lateral_velocity_zeroed']})
    finally:
        for k, v in original.items():
            setattr(ttc, k, v)
        ttc.CONFLICT_CSV, ttc.EVENTS_CSV, ttc.METRICS_CSV = original_paths
    dest = OUT / 'iteration9_10_ttc_comparison.csv'
    with dest.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f'\nComparison saved: {dest}')
    print('NOTE: Alert counts are NOT false-positive rates without event annotations.')
    print('For Nexar event detection, evaluate the per-iteration conflict CSVs against')
    print('the event metadata using the same logic as nexar_eval.py.')

if __name__ == '__main__':
    main()
