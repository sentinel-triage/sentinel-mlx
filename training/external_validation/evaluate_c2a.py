"""Frozen detector options and posture models on C2A's test split. Nothing here is tuned."""
import argparse
import io
import json
import math
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head')]
from evaluate_detected import summarize
from model import PostureNet, aspect_prediction, tensor_image
from posture_head import CLASSES, SinglePassPosture, box_geometry, box_iou, load_head
import mlx.core as mx
from yolo26mlx import YOLO

ROOT_DIR = 'new_dataset3'
POSES = ['bent', 'kneeling', 'lying', 'sitting', 'upright']
# Same mapping as POLAR: bending and kneeling people are in the other class.
POSE_TO_CLASS = np.array([3, 3, 0, 1, 2])
SIZE_BINS = [(0, 16), (16, 32), (32, 64), (64, math.inf)]
OPTIONS = ['U40', 'R30']


def read_labels(text, width, height):
    """YOLO labels with a sixth pose column -> xyxy boxes in pixels and pose ids."""
    values = np.array([line.split() for line in text.strip().splitlines()], dtype=np.float32).reshape(-1, 6)
    cx, cy, w, h = values[:, 1]*width, values[:, 2]*height, values[:, 3]*width, values[:, 4]*height
    boxes = np.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], axis=1)
    return boxes, values[:, 5].astype(int)


def greedy_match(truth, detections, threshold=.5):
    """One-to-one matching in descending IoU. Returns the detection index per truth box, or -1."""
    matched = np.full(len(truth), -1)
    if len(truth) == 0 or len(detections) == 0:
        return matched
    overlaps = np.stack([box_iou(box, detections) for box in truth])
    used = np.zeros(len(detections), dtype=bool)
    for row, column in zip(*np.unravel_index(np.argsort(-overlaps, axis=None), overlaps.shape)):
        if overlaps[row, column] < threshold:
            break
        if matched[row] < 0 and not used[column]:
            matched[row], used[column] = column, True
    return matched


def f1_from_confusion(matrix):
    diagonal = np.diag(matrix)
    precision, recall = diagonal/np.maximum(matrix.sum(0), 1), diagonal/np.maximum(matrix.sum(1), 1)
    return 2*precision*recall/np.maximum(precision+recall, 1e-12)


class Models:
    def __init__(self, runner, heads, crops, device):
        self.runner, self.device = runner, device
        self.heads = [load_head(folder/'best.safetensors') for folder in heads]
        self.crops = []
        for folder in crops:
            model = PostureNet()
            model.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True)['state_dict'])
            self.crops.append(model.eval().to(device))

    def predict(self, image, boxes, features, original, info):
        """Class predictions per seed: heads (S, N) and crop models (S, N)."""
        rois = self.runner.roi(features, boxes, info)
        geometry = mx.array(box_geometry(boxes, image.width, image.height))
        heads = np.stack([np.array(mx.argmax(h(rois, geometry), axis=1)) for h in self.heads])
        batch = torch.stack([tensor_image(image.crop((math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3])))) for b in boxes]).to(self.device)
        with torch.inference_mode():
            crops = np.stack([m(batch).argmax(1).cpu().numpy() for m in self.crops])
        return heads, crops


def posture_summary(target, predicted):
    each = [summarize(target, row) for row in predicted]
    macro = [e['macro_f1_missed_as_errors'] for e in each]
    return {'macro_f1_mean': float(np.mean(macro)), 'macro_f1_sd': float(np.std(macro, ddof=1)),
            'per_class_f1_mean': {c: float(np.mean([e['per_class'][c]['f1'] for e in each])) for c in CLASSES},
            'per_class_recall_mean': {c: float(np.mean([e['per_class'][c]['recall'] for e in each])) for c in CLASSES}}


def paired_head_minus_crop(target, heads, crops, images, resamples=1000):
    """Macro F1 difference with an image bootstrap, from per-image confusion matrices."""
    count = images.max()+1

    def confusions(predicted):
        keep = predicted >= 0
        cube = np.zeros((count, 4, 4))
        np.add.at(cube, (images[keep], target[keep], predicted[keep]), 1)
        return cube
    # Misses stay in the row total: they lower recall without adding a predicted class.
    support = np.zeros((count, 4))
    np.add.at(support, (images, target), 1)

    def macro(cube, weights):
        matrix = (weights[:, None, None]*cube).sum(0)
        totals = (weights[:, None]*support).sum(0)
        diagonal = np.diag(matrix)
        precision, recall = diagonal/np.maximum(matrix.sum(0), 1), diagonal/np.maximum(totals, 1)
        return (2*precision*recall/np.maximum(precision+recall, 1e-12)).mean()
    head_cubes, crop_cubes = [confusions(r) for r in heads], [confusions(r) for r in crops]
    rng = np.random.default_rng(2026)
    differences = []
    for _ in range(resamples):
        weights = np.bincount(rng.integers(0, count, count), minlength=count).astype(float)
        differences.append(np.mean([macro(c, weights) for c in head_cubes])-np.mean([macro(c, weights) for c in crop_cubes]))
    observed = np.ones(count)
    return {'difference': float(np.mean([macro(c, observed) for c in head_cubes])-np.mean([macro(c, observed) for c in crop_cubes])),
            'interval_95': np.quantile(differences, [.025, .975]).tolist()}


def recall_gain(found_base, found_new, images, mask, resamples=2000):
    """R30 minus U40 recall on the masked people, with an image bootstrap."""
    count = images.max()+1
    base = np.bincount(images[mask], weights=found_base[mask], minlength=count)
    new = np.bincount(images[mask], weights=found_new[mask], minlength=count)
    total = np.bincount(images[mask], minlength=count).astype(float)
    rng = np.random.default_rng(2026)
    gains = []
    for _ in range(resamples):
        index = rng.integers(0, count, count)
        gains.append(new[index].sum()/max(total[index].sum(), 1)-base[index].sum()/max(total[index].sum(), 1))
    return {'gain': float(new.sum()/total.sum()-base.sum()/total.sum()), 'interval_95': np.quantile(gains, [.025, .975]).tolist()}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--heads', type=Path, nargs='+', required=True); p.add_argument('--crops', type=Path, nargs='+', required=True)
    p.add_argument('--device', default='mps'); p.add_argument('--limit', type=int); a = p.parse_args()
    archive = zipfile.ZipFile(a.zip)
    names = sorted(n for n in archive.namelist() if n.startswith(f'{ROOT_DIR}/test/images/') and not n.endswith('/'))[:a.limit]
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    models = Models(runner, a.heads, a.crops, a.device)
    images, poses, sizes, aspect = [], [], [], []
    annotated = {'head': [], 'crop': []}
    detected = {o: {'head': [], 'crop': [], 'found': []} for o in OPTIONS}
    unmatched = {o: 0 for o in OPTIONS}
    for index, name in enumerate(names):
        with Image.open(io.BytesIO(archive.read(name))) as opened:
            image = opened.convert('RGB')
        stem = Path(name).stem
        boxes, pose = read_labels(archive.read(f'{ROOT_DIR}/All labels with Pose information/labels/{stem}.txt').decode(), image.width, image.height)
        if len(boxes) == 0:
            continue
        clipped = np.clip(boxes, 0, [image.width, image.height, image.width, image.height]).astype(np.float32)
        prepared, original, info = runner.preprocess(image)
        output, features = runner.forward(prepared)
        upright = runner.persons(output, original, info, .30)
        options = {'U40': upright[upright[:, 4] >= .40], 'R30': runner.with_rotated(image, upright, .30)}
        count = len(boxes)
        images.append(np.full(count, index)); poses.append(pose)
        sizes.append(np.maximum(boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1])*info['ratio'])
        aspect.append(np.array([aspect_prediction(b[2]-b[0], b[3]-b[1]) for b in clipped]))
        heads, crops = models.predict(image, clipped, features, original, info)
        annotated['head'].append(heads); annotated['crop'].append(crops)
        for option, rows in options.items():
            matched = greedy_match(clipped, rows[:, :4])
            found = matched >= 0
            unmatched[option] += len(rows)-int(found.sum())
            head_row = np.full((len(a.heads), count), -1); crop_row = np.full((len(a.crops), count), -1)
            if found.any():
                head_row[:, found], crop_row[:, found] = models.predict(image, rows[matched[found], :4], features, original, info)
            detected[option]['found'].append(found)
            detected[option]['head'].append(head_row); detected[option]['crop'].append(crop_row)
        if (index+1) % 250 == 0:
            print(index+1, flush=True)
    images = np.concatenate(images); poses = np.concatenate(poses); sizes = np.concatenate(sizes); aspect = np.concatenate(aspect)
    target = POSE_TO_CLASS[poses]
    head_annotated, crop_annotated = np.concatenate(annotated['head'], axis=1), np.concatenate(annotated['crop'], axis=1)
    report = {'images': len(names), 'people': int(len(target)), 'people_per_pose': {p: int((poses == i).sum()) for i, p in enumerate(POSES)},
              'box_longest_side_in_input_pixels_percentiles_10_50_90': np.percentile(sizes, [10, 50, 90]).tolist(), 'detection': {}, 'posture': {}}
    found = {o: np.concatenate(detected[o]['found']) for o in OPTIONS}
    for option in OPTIONS:
        hit = found[option]
        report['detection'][option] = {
            'recall_overall': float(hit.mean()), 'recall_per_pose': {p: float(hit[poses == i].mean()) for i, p in enumerate(POSES)},
            'unmatched_boxes_per_image': unmatched[option]/len(names),
            'recall_lying_and_upright_by_size': {f'{low}-{high}': {
                'people_lying': int(((poses == 2) & (sizes >= low) & (sizes < high)).sum()),
                'lying': float(hit[(poses == 2) & (sizes >= low) & (sizes < high)].mean()) if ((poses == 2) & (sizes >= low) & (sizes < high)).any() else None,
                'upright': float(hit[(poses == 4) & (sizes >= low) & (sizes < high)].mean()) if ((poses == 4) & (sizes >= low) & (sizes < high)).any() else None}
                for low, high in SIZE_BINS}}
    report['detection']['r30_minus_u40_lying_recall'] = recall_gain(found['U40'].astype(float), found['R30'].astype(float), images, poses == 2)
    report['posture']['annotated_boxes'] = {
        'head': posture_summary(target, head_annotated), 'crop': posture_summary(target, crop_annotated),
        'aspect_rule': summarize(target, aspect)['macro_f1_missed_as_errors'],
        'head_minus_crop': paired_head_minus_crop(target, head_annotated, crop_annotated, images)}
    for option in OPTIONS:
        heads, crops = np.concatenate(detected[option]['head'], axis=1), np.concatenate(detected[option]['crop'], axis=1)
        report['posture'][f'detector_boxes_{option}'] = {'head': posture_summary(target, heads), 'crop': posture_summary(target, crops),
                                                         'head_minus_crop': paired_head_minus_crop(target, heads, crops, images)}
    report['note'] = ('Synthetic: people from LSP and MPII pasted on UAV disaster scenes. Frozen models, no tuning. Bootstrap unit is the image. '
                      'Aerial views with very small people; not a handheld camera.')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
