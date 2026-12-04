"""Added after the C2A result: how much of the low recall is annotation boxes spanning several people?

Inspecting overlays showed many C2A boxes covering two or three pasted people while the detector
marks them one by one, which fails IoU 0.5 without being a detection error.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'), str(ROOT/'training'/'external_validation')]
from evaluate_c2a import ROOT_DIR, SIZE_BINS, greedy_match, read_labels
from posture_head import SinglePassPosture
from yolo26mlx import YOLO


def share_inside(truth, detections):
    """(T, D) fraction of each detection's area that lies inside each truth box."""
    x1 = np.maximum(truth[:, None, 0], detections[None, :, 0]); y1 = np.maximum(truth[:, None, 1], detections[None, :, 1])
    x2 = np.minimum(truth[:, None, 2], detections[None, :, 2]); y2 = np.minimum(truth[:, None, 3], detections[None, :, 3])
    overlap = np.maximum(x2-x1, 0)*np.maximum(y2-y1, 0)
    return overlap/np.maximum((detections[:, 2]-detections[:, 0])*(detections[:, 3]-detections[:, 1]), 1e-6)[None, :]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    archive = zipfile.ZipFile(a.zip)
    names = sorted(n for n in archive.namelist() if n.startswith(f'{ROOT_DIR}/test/images/') and not n.endswith('/'))
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    strict, touched, sizes = [], [], []
    detections_total = inside_a_box = 0
    for name in names:
        with Image.open(io.BytesIO(archive.read(name))) as opened:
            image = opened.convert('RGB')
        boxes, _ = read_labels(archive.read(f'{ROOT_DIR}/All labels with Pose information/labels/{Path(name).stem}.txt').decode(), image.width, image.height)
        if len(boxes) == 0:
            continue
        boxes = boxes.astype(np.float32)
        prepared, original, info = runner.preprocess(image)
        output, _ = runner.forward(prepared)
        rows = runner.persons(output, original, info, .40)[:, :4]
        strict.append(greedy_match(boxes, rows) >= 0)
        sizes.append(np.maximum(boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1])*info['ratio'])
        if len(rows):
            inside = share_inside(boxes, rows) >= .5
            touched.append(inside.any(axis=1))
            detections_total += len(rows); inside_a_box += int(inside.any(axis=0).sum())
        else:
            touched.append(np.zeros(len(boxes), dtype=bool))
    strict, touched, sizes = np.concatenate(strict), np.concatenate(touched), np.concatenate(sizes)
    report = {'option': 'U40', 'annotated_boxes': int(len(strict)), 'recall_iou_0_5': float(strict.mean()),
              'annotated_box_holding_a_detection': float(touched.mean()), 'detections': detections_total,
              'detections_mostly_inside_an_annotated_box': inside_a_box/max(detections_total, 1),
              'by_box_size_in_input_pixels': {f'{low}-{high}': {
                  'boxes': int(((sizes >= low) & (sizes < high)).sum()),
                  'recall_iou_0_5': float(strict[(sizes >= low) & (sizes < high)].mean()),
                  'holding_a_detection': float(touched[(sizes >= low) & (sizes < high)].mean())} for low, high in SIZE_BINS},
              'note': 'Holding a detection means at least half of some detection lies inside the annotated box: a lenient upper bound, not a recall.'}
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
