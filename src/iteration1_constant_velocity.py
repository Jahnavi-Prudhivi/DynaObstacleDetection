import csv
import math
import statistics
from collections import Counter
from pathlib import Path

# Run from any working directory; script is expected in src/.
ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == 'src' else Path(__file__).resolve().parent
FPS = 10.0  # KITTI raw camera rate; verify for your sequence
INPUT_CSV = ROOT / 'outputs' / 'tracks_bev.csv'
OUTPUT_CSV = ROOT / 'outputs' / 'iteration1_constant_velocity.csv'
METRICS_CSV = ROOT / 'outputs' / 'iteration1_metrics.csv'
THRESHOLDS = (30.0, 50.0, 100.0)  # diagnostic thresholds, not ground truth


def percentile(values, p):
    """Linear-interpolated percentile, without third-party packages."""
    vals = sorted(values)
    if not vals:
        return math.nan
    index = (len(vals) - 1) * p / 100
    lo, hi = math.floor(index), math.ceil(index)
    return vals[lo] + (vals[hi] - vals[lo]) * (index - lo)


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f'Missing {INPUT_CSV}; run kitti_bev_demo.py first.')
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with INPUT_CSV.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        original_fields = list(reader.fieldnames or [])
        required = {'frame', 'track_id', 'X', 'Z'}
        if not required.issubset(original_fields):
            raise ValueError(f'Missing columns: {sorted(required - set(original_fields))}')
        rows = list(reader)

    # Sort chronologically, so per-track differences use preceding observations.
    rows.sort(key=lambda r: (int(r['frame']), int(r['track_id'])))
    previous = {}
    all_speeds = []
    valid_speeds = []  # excludes first observations, where velocity is unknown
    valid_rows = 0
    missing_position = 0
    duplicate_or_nonpositive_dt = 0
    first_observations = 0
    track_ids = set()
    output_fields = original_fields + [c for c in ('vx', 'vz', 'speed', 'dt', 'velocity_valid') if c not in original_fields]

    with OUTPUT_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        for row in rows:
            track_id, frame = int(row['track_id']), int(row['frame'])
            try:
                X, Z = float(row['X']), float(row['Z'])
            except (ValueError, TypeError):
                missing_position += 1
                continue
            if not (math.isfinite(X) and math.isfinite(Z)):
                missing_position += 1
                continue
            track_ids.add(track_id)
            vx = vz = speed = 0.0
            dt = 0.0
            valid = 0
            if track_id in previous:
                old_frame, old_X, old_Z = previous[track_id]
                dt = (frame - old_frame) / FPS
                if dt > 0:
                    vx = (X - old_X) / dt
                    vz = (Z - old_Z) / dt
                    speed = math.hypot(vx, vz)
                    valid = 1
                    valid_speeds.append(speed)
                else:
                    duplicate_or_nonpositive_dt += 1
            else:
                first_observations += 1
            # Retain original behavior: initialize at zero, but flag it as invalid
            # because a single measurement cannot establish velocity.
            previous[track_id] = (frame, X, Z)
            row.update(vx=f'{vx:.3f}', vz=f'{vz:.3f}', speed=f'{speed:.3f}',
                       dt=f'{dt:.3f}', velocity_valid=str(valid))
            writer.writerow(row)
            valid_rows += 1
            all_speeds.append(speed)

    metrics = {
        'input_rows': len(rows),
        'written_rows': valid_rows,
        'unique_tracks': len(track_ids),
        'missing_position_rows': missing_position,
        'initial_observations_no_velocity': first_observations,
        'nonpositive_dt_rows': duplicate_or_nonpositive_dt,
        'valid_velocity_estimates': len(valid_speeds),
        'mean_speed_mps': statistics.mean(valid_speeds) if valid_speeds else math.nan,
        'median_speed_mps': statistics.median(valid_speeds) if valid_speeds else math.nan,
        'p95_speed_mps': percentile(valid_speeds, 95),
        'max_speed_mps': max(valid_speeds, default=math.nan),
    }
    for threshold in THRESHOLDS:
        n = sum(s > threshold for s in valid_speeds)
        metrics[f'speed_above_{int(threshold)}_mps_count'] = n
        metrics[f'speed_above_{int(threshold)}_mps_pct'] = 100 * n / len(valid_speeds) if valid_speeds else math.nan

    with METRICS_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        for key, value in metrics.items():
            writer.writerow([key, round(value, 3) if isinstance(value, float) else value])

    print(f'Velocities saved to: {OUTPUT_CSV}')
    print(f'Metrics saved to: {METRICS_CSV}')
    print('\nBASELINE METRICS (valid velocities only)')
    for key, value in metrics.items():
        print(f'{key}: {value:.3f}' if isinstance(value, float) else f'{key}: {value}')
    print('\nNote: velocities are camera-relative, not ego-motion compensated.')
    print('Speed thresholds are diagnostics, not accuracy measurements.')


if __name__ == '__main__':
    main()
