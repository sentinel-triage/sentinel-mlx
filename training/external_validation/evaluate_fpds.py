"""Frozen detector options and posture models on the E-FPDS test split. Nothing here is tuned."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'), str(ROOT/'training'/'external_validation')]
from evaluate_c2a import Models, greedy_match, recall_gain
from model import aspect_prediction
from posture_head import SinglePassPosture
from yolo26mlx import YOLO

LYING = 0
OPTIONS = ['U40', 'R30']


def read_labels(text):
    """E-FPDS lines are 'fall left right top bottom', with fall 1 for fallen and -1 for not fallen."""
    rows = np.array([line.split() for line in text.strip().splitlines()], dtype=np.float32).reshape(-1, 5)
    return rows[:, [1, 3, 2, 4]], rows[:, 0] == 1


def fallen_scores(fallen, predicted):
    """predicted holds class ids, with -1 for a person the detector missed."""
    found = predicted >= 0
    called = predicted == LYING
    hits = int((fallen & called).sum())
    precision, recall = hits/max(int(called.sum()), 1), hits/max(int(fallen.sum()), 1)
    not_fallen_found = ~fallen & found
    return {'fallen_recall': recall, 'lying_precision': precision, 'f1': 2*precision*recall/max(precision+recall, 1e-12),
            'not_fallen_called_lying': float(called[not_fallen_found].mean()) if not_fallen_found.any() else None}


def summarize(fallen, rows):
    each = [fallen_scores(fallen, row) for row in rows]
    return {k: float(np.mean([e[k] for e in each])) for k in each[0]} | {
        'f1_sd': float(np.std([e['f1'] for e in each], ddof=1)) if len(each) > 1 else 0.0}


def paired_f1_difference(fallen, first, second, images, resamples=2000):
    """Mean F1 difference across seeds, with an image bootstrap."""
    def f1(rows, index):
        return np.mean([fallen_scores(fallen[index], row[index])['f1'] for row in rows])
    groups = [np.flatnonzero(images == i) for i in np.unique(images)]
    rng = np.random.default_rng(2026)
    differences = []
    for _ in range(resamples):
        index = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        differences.append(f1(first, index)-f1(second, index))
    everyone = np.arange(len(fallen))
    return {'difference': float(f1(first, everyone)-f1(second, everyone)), 'interval_95': np.quantile(differences, [.025, .975]).tolist()}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--heads', type=Path, nargs='+', required=True); p.add_argument('--crops', type=Path, nargs='+', required=True)
    p.add_argument('--device', default='mps'); a = p.parse_args()
    labels = sorted(a.data.glob('split*/*.txt'))
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    models = Models(runner, a.heads, a.crops, a.device)
    images, fallen, splits = [], [], []
    annotated = {'head': [], 'crop': [], 'aspect': []}
    detected = {o: {'head': [], 'crop': [], 'aspect': [], 'found': []} for o in OPTIONS}
    unmatched = {o: [] for o in OPTIONS}
    empty_images = {o: [] for o in OPTIONS}
    for index, path in enumerate(labels):
        boxes, is_fallen = read_labels(path.read_text())
        with Image.open(path.with_suffix('.png')) as opened:
            image = opened.convert('RGB')
        boxes = np.clip(boxes, 0, [image.width, image.height, image.width, image.height]).astype(np.float32)
        prepared, original, info = runner.preprocess(image)
        output, features = runner.forward(prepared)
        upright = runner.persons(output, original, info, .30)
        options = {'U40': upright[upright[:, 4] >= .40], 'R30': runner.with_rotated(image, upright, .30)}
        count = len(boxes)
        for option, rows in options.items():
            matched = greedy_match(boxes, rows[:, :4])
            unmatched[option].append(len(rows)-int((matched >= 0).sum()))
            if count == 0:
                empty_images[option].append(len(rows))
                continue
            found = matched >= 0
            heads, crops = np.full((len(a.heads), count), -1), np.full((len(a.crops), count), -1)
            aspect = np.full(count, -1)
            if found.any():
                chosen = rows[matched[found], :4]
                heads[:, found], crops[:, found] = models.predict(image, chosen, features, original, info)
                aspect[found] = [aspect_prediction(b[2]-b[0], b[3]-b[1]) for b in chosen]
            for name, value in [('found', found), ('head', heads), ('crop', crops), ('aspect', aspect)]:
                detected[option][name].append(value)
        if count == 0:
            continue
        images.append(np.full(count, index)); fallen.append(is_fallen); splits.append(np.full(count, path.parent.name))
        heads, crops = models.predict(image, boxes, features, original, info)
        annotated['head'].append(heads); annotated['crop'].append(crops)
        annotated['aspect'].append(np.array([aspect_prediction(b[2]-b[0], b[3]-b[1]) for b in boxes]))
    images, fallen, splits = np.concatenate(images), np.concatenate(fallen), np.concatenate(splits)
    report = {'images': len(labels), 'images_without_people': len(labels)-len(np.unique(images)),
              'fallen': int(fallen.sum()), 'not_fallen': int((~fallen).sum()), 'detection': {}, 'posture': {}}
    found = {o: np.concatenate(detected[o]['found']) for o in OPTIONS}
    for option in OPTIONS:
        hit = found[option]
        report['detection'][option] = {
            'fallen_recall': float(hit[fallen].mean()), 'not_fallen_recall': float(hit[~fallen].mean()),
            'unmatched_boxes_per_image': float(np.mean(unmatched[option])),
            'boxes_on_images_without_people': int(sum(empty_images[option])),
            'fallen_recall_by_split': {s: float(hit[fallen & (splits == s)].mean()) for s in sorted(set(splits[fallen]))}}
    report['detection']['r30_minus_u40_fallen_recall'] = recall_gain(found['U40'].astype(float), found['R30'].astype(float), images, fallen)
    head_row, crop_row = np.concatenate(annotated['head'], axis=1), np.concatenate(annotated['crop'], axis=1)
    aspect_row = np.concatenate(annotated['aspect'])[None]
    report['posture']['annotated_boxes'] = {'head': summarize(fallen, head_row), 'crop': summarize(fallen, crop_row), 'aspect_rule': summarize(fallen, aspect_row),
                                            'head_minus_crop_f1': paired_f1_difference(fallen, head_row, crop_row, images),
                                            'head_minus_aspect_f1': paired_f1_difference(fallen, head_row, aspect_row, images)}
    for option in OPTIONS:
        heads, crops = np.concatenate(detected[option]['head'], axis=1), np.concatenate(detected[option]['crop'], axis=1)
        aspect = np.concatenate(detected[option]['aspect'])[None]
        report['posture'][f'detector_boxes_{option}'] = {'head': summarize(fallen, heads), 'crop': summarize(fallen, crops), 'aspect_rule': summarize(fallen, aspect),
                                                         'head_minus_crop_f1': paired_f1_difference(fallen, heads, crops, images),
                                                         'head_minus_aspect_f1': paired_f1_difference(fallen, heads, aspect, images)}
    report['note'] = ('Real people, mostly indoors, camera at about 76 cm. Frames come from short sequences with few actors, so the image bootstrap understates uncertainty. '
                      'Not fallen includes people lying on a sofa or bed. Not a disaster setting and not clinical validation.')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
