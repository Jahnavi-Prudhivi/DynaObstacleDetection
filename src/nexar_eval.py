"""Score path-conflict alerts on Nexar clips against the annotated collision / near-miss time.

Run after run_pipeline.py has processed some Nexar clips:
    python src/nexar_eval.py
Reads outputs/nexar/<id>/ttc_conflicts.csv and the clip metadata; writes outputs/nexar/summary.csv.

Per clip (times relative to the annotated event; negative = before it):
  first_alert_s      first confirmed warning-or-critical
  first_critical_s   first confirmed critical
  alert_in_window    a confirmed alert in [-WINDOW_S, 0]: the warning a driver could act on
  early_alerts       confirmed-alert frames before -WINDOW_S (unrelated alarms or very early warnings)
  annotated_alert_s  Nexar's time_of_alert (earliest point annotators judged a warning possible)
Negative clips (no event) report false_alarm_frames: any confirmed alert there is a false alarm.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import ROOT, get_source  # noqa: E402

NEXAR_OUT = ROOT / 'outputs' / 'nexar'
WINDOW_S = 3.0
FPS = 10.0


def main():
    rows = []
    for ttc_csv in sorted(NEXAR_OUT.glob('*/ttc_conflicts.csv')):
        clip = ttc_csv.parent.name
        src = get_source(f'nexar/{clip}')
        alerts = defaultdict(set)   # level -> frames with a confirmed alert at that level or worse
        with ttc_csv.open(newline='') as f:
            for r in csv.DictReader(f):
                if r['risk_confirmed'] in ('warning', 'critical'):
                    alerts['warning'].add(int(r['frame']))
                if r['risk_confirmed'] == 'critical':
                    alerts['critical'].add(int(r['frame']))
        row = {'clip': clip, 'label': src.label, 'frames': f'{src.start}-{src.end}',
               'alert_frames': len(alerts['warning'])}
        ev = src.event_frame
        if ev is None:
            row['false_alarm_frames'] = len(alerts['warning'])
        else:
            def rel(frames):
                before = [f for f in frames if f <= ev]
                return f'{(min(before) - ev) / FPS:+.1f}' if before else ''
            row['first_alert_s'] = rel(alerts['warning'])
            row['first_critical_s'] = rel(alerts['critical'])
            row['alert_in_window'] = int(any(-WINDOW_S <= (f - ev) / FPS <= 0 for f in alerts['warning']))
            row['early_alerts'] = sum((f - ev) / FPS < -WINDOW_S for f in alerts['warning'])
            if src.alert_frame is not None:
                row['annotated_alert_s'] = f'{(src.alert_frame - ev) / FPS:+.1f}'
        rows.append(row)

    if not rows:
        raise SystemExit(f'No processed clips in {NEXAR_OUT}; run run_pipeline.py --source nexar/<id> first.')
    fields = ['clip', 'label', 'frames', 'annotated_alert_s', 'first_alert_s', 'first_critical_s',
              'alert_in_window', 'early_alerts', 'false_alarm_frames', 'alert_frames']
    with (NEXAR_OUT / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'{"clip":<7}{"label":>6}{"annotated":>11}{"1st alert":>11}{"1st crit":>10}{"in 3s":>7}'
          f'{"early":>7}{"false":>7}')
    for r in rows:
        print(f'{r["clip"]:<7}{str(r["label"]):>6}{r.get("annotated_alert_s", ""):>11}'
              f'{r.get("first_alert_s", ""):>11}{r.get("first_critical_s", ""):>10}'
              f'{str(r.get("alert_in_window", "")):>7}{str(r.get("early_alerts", "")):>7}'
              f'{str(r.get("false_alarm_frames", "")):>7}')
    print(f'\nTimes in seconds relative to the annotated event. Saved {NEXAR_OUT / "summary.csv"}')


if __name__ == '__main__':
    main()
