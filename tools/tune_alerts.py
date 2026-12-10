"""Grid-search the alert thresholds of ttc_conflict.py over all processed sources.

    .venv/bin/python tools/tune_alerts.py            (after run_pipeline.py on KITTI and the Nexar clips)

Score per parameter set:
  hits         collision clips where the vehicle actually hit (COLLISION_TRACK, identified by eye
               in the rendered videos) has a confirmed alert in the last WINDOW_S before the event
  lead_s       mean time from that first in-window alert to the event (larger = earlier warning)
  false        confirmed-alert frames on every other object, on every clip (KITTI included),
               plus alerts on the collision vehicle more than WINDOW_S before the event
Ranking: most hits, then fewest false frames, then longest lead.
Writes outputs/nexar/tuning.csv. Leaves the per-clip CSVs at the LAST combination; rerun
run_pipeline.py --skip-detection afterwards.
"""
import contextlib
import csv
import io
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
WINDOW_S = 3.0
SOURCES = ['kitti', 'nexar/00046', 'nexar/00068', 'nexar/00061', 'nexar/00042',
           'nexar/01486', 'nexar/01205', 'nexar/01579']
COLLISION_TRACK = {'nexar/00046': 90, 'nexar/00068': 6, 'nexar/00061': 28, 'nexar/00042': 65}
GRID = {
    'TTC_WARNING_S': [3.0, 2.5, 2.0],
    'TTC_CRITICAL_S': [1.5, 1.2, 1.0],
    'CONFIRM_FRAMES': [3, 4, 5],
    'LATERAL_SIGMAS': [2.0, 3.0],
    'MAX_OUTSIDE_M': [float('inf'), 1.0, 0.5],
    'CLOSE_PASS_M': [2.0, 1.0, 0.0],
}


def worker(source):
    """Runs inside a subprocess with DOD_SOURCE set: every grid point for one source."""
    sys.path.insert(0, str(SRC))
    import ttc_conflict as t
    from sources import get_source
    src = get_source(source)
    ev, target = src.event_frame, COLLISION_TRACK.get(source)
    results = []
    for values in itertools.product(*GRID.values()):
        for k, v in zip(GRID, values):
            setattr(t, k, v)
        with contextlib.redirect_stdout(io.StringIO()):
            t.main()
        first_hit, false = None, 0
        with t.CONFLICT_CSV.open(newline='') as f:
            for r in csv.DictReader(f):
                if r['risk_confirmed'] == 'safe':
                    continue
                frame, tid = int(r['frame']), int(r['track_id'])
                if tid == target and ev - WINDOW_S * 10 <= frame <= ev:
                    first_hit = frame if first_hit is None else min(first_hit, frame)
                elif not (tid == target and frame > ev):
                    false += 1
        results.append({'params': values, 'hit': first_hit is not None,
                        'lead_s': (ev - first_hit) / 10 if first_hit is not None else 0.0,
                        'false': false, 'positive': target is not None})
    print(json.dumps(results))


def main():
    per_source = {}
    for source in SOURCES:
        out = subprocess.run([sys.executable, __file__, '--worker', source], cwd=SRC, capture_output=True,
                             text=True, env={**os.environ, 'DOD_SOURCE': source})
        if out.returncode:
            sys.exit(out.stderr)
        per_source[source] = json.loads(out.stdout.strip().splitlines()[-1])
        print(f'{source}: done', flush=True)
    rows = []
    for i, values in enumerate(itertools.product(*GRID.values())):
        res = [per_source[s][i] for s in SOURCES]
        hits = [r for r in res if r['positive'] and r['hit']]
        rows.append({**dict(zip(GRID, values)),
                     'hits': len(hits), 'false': sum(r['false'] for r in res),
                     'false_negative_clips': sum(r['false'] for s, r in zip(SOURCES, res)
                                                 if not r['positive']),
                     'lead_s': round(sum(r['lead_s'] for r in hits) / max(len(hits), 1), 2),
                     **{f'lead_{s.split("/")[-1]}': r['lead_s'] for s, r in zip(SOURCES, res) if r['positive']}})
    rows.sort(key=lambda r: (-r['hits'], r['false'], -r['lead_s']))
    out = ROOT / 'outputs' / 'nexar' / 'tuning.csv'
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    current = next(r for r in rows if r['TTC_WARNING_S'] == 3.0 and r['TTC_CRITICAL_S'] == 1.5
                   and r['CONFIRM_FRAMES'] == 3 and r['LATERAL_SIGMAS'] == 2.0
                   and r['MAX_OUTSIDE_M'] == float('inf') and r['CLOSE_PASS_M'] == 2.0)
    print('\ncurrent settings:', current)
    print('\nbest 12:')
    for r in rows[:12]:
        print(r)
    print(f'\nSaved {out} ({len(rows)} combinations)')


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--worker':
        worker(sys.argv[2])
    else:
        main()
