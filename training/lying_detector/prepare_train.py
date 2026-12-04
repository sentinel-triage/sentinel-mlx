"""Index the people used to fine-tune the detector: POLAR train and E-FPDS train."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture')]
from posture_head import SinglePassPosture, box_iou
from prepare import CLASSES, MAP, validate_person
from yolo26mlx import YOLO

PSEUDO_THRESHOLD = .40
# Train split 2 appears to be filmed in the same home as validation split 13.
EXCLUDED_FPDS_SPLITS = {'split2'}


def share_inside(box, rows):
    """Fraction of each detection that lies within box."""
    x1, y1 = np.maximum(box[0], rows[:, 0]), np.maximum(box[1], rows[:, 1])
    x2, y2 = np.minimum(box[2], rows[:, 2]), np.minimum(box[3], rows[:, 3])
    overlap = np.maximum(x2-x1, 0)*np.maximum(y2-y1, 0)
    return overlap/np.maximum((rows[:, 2]-rows[:, 0])*(rows[:, 3]-rows[:, 1]), 1e-6)


def other_people(box, detections):
    """Detections that are not the annotated person: POLAR labels one person per image."""
    if len(detections) == 0:
        return detections[:, :4]
    distinct = (box_iou(box, detections[:, :4]) < .5) & (share_inside(box, detections[:, :4]) < .5)
    return detections[distinct, :4]


def read_fpds_label(text):
    rows = np.array([line.split() for line in text.strip().splitlines()], dtype=np.float32).reshape(-1, 5)
    return rows[:, [1, 3, 2, 4]], rows[:, 0] == 1


def polar_records(archive, removed, runner):
    names = sorted(n for n in archive.namelist() if n.startswith('Annotations/train/') and n.endswith('.json'))
    records, pseudo = [], 0
    for name in names:
        record = json.loads(archive.read(name))
        source = f'images/train/{record["filename"]}'
        if source in removed or len(record['persons']) != 1:
            continue
        valid = validate_person(record['persons'][0], record['width'], record['height'])
        if valid is None:
            continue
        action, box = valid
        with Image.open(io.BytesIO(archive.read(source))) as opened:
            image = opened.convert('RGB')
        prepared, original, info = runner.preprocess(image)
        output, _ = runner.forward(prepared)
        extra = other_people(np.array(box, dtype=np.float32), runner.persons(output, original, info, PSEUDO_THRESHOLD))
        pseudo += len(extra)
        records.append({'source': 'polar', 'path': source, 'group': CLASSES[MAP[action]],
                        'boxes': [[float(v) for v in box], *extra.tolist()]})
        if len(records) % 2000 == 0:
            print(len(records), flush=True)
    return records, pseudo


def fpds_records(folder):
    records = []
    for label in sorted(folder.glob('split*/*.txt')):
        image = label.with_suffix('.png')
        if not image.exists() or label.parent.name in EXCLUDED_FPDS_SPLITS:
            continue
        boxes, fallen = read_fpds_label(label.read_text())
        group = 'fallen' if fallen.any() else 'not_fallen' if len(fallen) else 'nobody'
        records.append({'source': 'fpds', 'path': str(image.resolve()), 'group': group, 'boxes': boxes.tolist()})
    return records


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True); p.add_argument('--data', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--fpds', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    removed = set(json.loads((a.data/'removed_duplicates.json').read_text()))
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    polar, pseudo = polar_records(zipfile.ZipFile(a.zip), removed, runner)
    fpds = fpds_records(a.fpds)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({'polar_zip': str(a.zip.resolve()), 'pseudo_labels': pseudo, 'records': polar+fpds}))
    from collections import Counter
    print('polar', Counter(r['group'] for r in polar), 'pseudo labels', pseudo, 'fpds', Counter(r['group'] for r in fpds), flush=True)


if __name__ == '__main__': main()
