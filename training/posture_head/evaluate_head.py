"""Evaluate a head on annotated boxes; same report as training/posture/evaluate.py."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head')]
from evaluate import build_report, write_report
from posture_head import load_head
from train_head import probabilities


def main():
    p = argparse.ArgumentParser(); p.add_argument('--features', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rows = [r for r in json.loads((a.data/'manifest.json').read_text())['samples'] if r['split'] == a.split]
    rois = np.load(a.features/f'{a.split}.npy', mmap_mode='r')
    output = probabilities(load_head(a.checkpoint), rois, np.load(a.features/f'{a.split}-geometry.npy'))
    report = build_report(rows, output, a.split, a.checkpoint)
    write_report(report, output, np.array([r['class_id'] for r in rows]), a.out)


if __name__ == '__main__': main()
