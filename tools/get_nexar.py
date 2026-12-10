"""Download Nexar collision-prediction clips into data/nexar/ (gated dataset: needs a login).

One-time setup (in your own terminal):
  1. Accept the Nexar Open Data License on
     https://huggingface.co/datasets/empiricearth/nexar_collision_prediction
  2. .venv1/bin/hf auth login           (a read token)

Usage:
  .venv1/bin/python tools/get_nexar.py --list            # metadata only, print candidate clips
  .venv1/bin/python tools/get_nexar.py 00822 01234       # download these clips (positive or negative)

Files: data/nexar/LICENSE, README.md, metadata_<split>.csv, videos/<id>.mp4
The license allows redistribution with attribution; keep LICENSE and README.md next to the videos.
"""
import argparse
import csv
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = 'empiricearth/nexar_collision_prediction'
ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / 'data' / 'nexar'
SPLITS = ('positive', 'negative')


def fetch(remote, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        shutil.copyfile(hf_hub_download(REPO, remote, repo_type='dataset'), local)
    return local


def metadata():
    rows = {}
    for split in SPLITS:
        path = fetch(f'train/{split}/metadata.csv', DEST / f'metadata_{split}.csv')
        with path.open(newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                rows[Path(r['file_name']).stem] = {**r, 'split': split}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='*', help='clip ids, e.g. 00822')
    ap.add_argument('--list', action='store_true', help='print candidate clips and exit')
    args = ap.parse_args()
    fetch('LICENSE', DEST / 'LICENSE')
    fetch('README.md', DEST / 'README.md')
    meta = metadata()
    if args.list or not args.ids:
        cols = [c for c in next(iter(meta.values())) if c not in ('file_name',)]
        print('id     ' + '  '.join(cols))
        for vid, r in sorted(meta.items())[:60]:
            print(vid, '  '.join(str(r.get(c, '')) for c in cols))
        print(f'... {len(meta)} clips in total; metadata in {DEST}')
        return
    for vid in args.ids:
        vid = vid.zfill(5)
        if vid not in meta:
            raise SystemExit(f'{vid} is not in the training metadata')
        split = meta[vid]['split']
        path = fetch(f'train/{split}/{vid}.mp4', DEST / 'videos' / f'{vid}.mp4')
        print(f'{vid} ({split}): {path} ({path.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
