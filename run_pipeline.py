"""Run the whole pipeline for one input source, in order.

    .venv1/bin/python run_pipeline.py                        # KITTI drive -> outputs/
    .venv1/bin/python run_pipeline.py --source nexar/00822   # Nexar clip  -> outputs/nexar/00822/
    .venv1/bin/python run_pipeline.py --source nexar/00822 --skip-detection   # reuse tracks_bev.csv

Steps: (Nexar clip without calibration: tools/calibrate_nexar.py) -> YOLO + ByteTrack + BEV (kitti_bev_demo.py, headless) -> robust Kalman -> trajectory
prediction -> TTC / path conflict -> alerts video; for Nexar clips also nexar_eval.py.
Needs the environment with ultralytics (.venv1) for the detection step.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
STEPS = ['kitti_bev_demo.py', 'iteration4_robust_kalman.py', 'trajectory_prediction.py',
         'ttc_conflict.py', 'render_alerts.py']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='kitti', help="'kitti' or 'nexar/<id>'")
    ap.add_argument('--skip-detection', action='store_true', help='reuse the existing tracks_bev.csv')
    args = ap.parse_args()
    env = {**os.environ, 'DOD_SOURCE': args.source, 'DOD_HEADLESS': '1'}
    steps = STEPS[1:] if args.skip_detection else STEPS
    if args.source.startswith('nexar/'):
        steps = steps + ['nexar_eval.py']
    if args.source.startswith('nexar/'):
        clip = args.source.split('/', 1)[1].zfill(5)
        cams_file = ROOT / 'data' / 'nexar' / 'cameras.json'
        cams = json.loads(cams_file.read_text()) if cams_file.exists() else {}
        if clip not in cams:
            print(f'\n=== calibrate_nexar.py {clip}', flush=True)
            if subprocess.run([sys.executable, str(ROOT / 'tools' / 'calibrate_nexar.py'), clip]).returncode:
                sys.exit('calibration failed')
    for step in steps:
        t0 = time.time()
        print(f'\n=== {step} ({args.source})', flush=True)
        res = subprocess.run([sys.executable, str(SRC / step)], cwd=SRC, env=env)
        if res.returncode:
            sys.exit(f'{step} failed (exit {res.returncode})')
        print(f'--- {step} done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
