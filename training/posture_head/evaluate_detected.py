"""Posture on detector boxes for the head, crop model and aspect rule. Misses count as errors."""
import argparse
import json
import math
from pathlib import Path
import sys
import zipfile
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head')]
from extract_features import load_image
from model import IMAGE_SIZE, PostureNet, aspect_prediction, classification_metrics, tensor_image
from posture_head import CLASSES, ROI_CHANNELS, ROI_SIZE, SinglePassPosture, box_geometry, load_head
from train_head import probabilities
from yolo26mlx import YOLO


def box_iou(box, boxes):
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    overlap = np.maximum(x2-x1, 0)*np.maximum(y2-y1, 0)
    area = (box[2]-box[0])*(box[3]-box[1])+(boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
    return overlap/np.maximum(area-overlap, 1e-6)


def summarize(target, predicted):
    """predicted -1 marks a person the detector missed: an error for that person's class."""
    found, per_class = predicted >= 0, {}
    for i, name in enumerate(CLASSES):
        correct = int(((target == i) & (predicted == i)).sum())
        claimed, support = int((predicted == i).sum()), int((target == i).sum())
        precision, recall = correct/max(claimed, 1), correct/max(support, 1)
        per_class[name] = {'precision': precision, 'recall': recall, 'support': support,
                           'f1': 2*precision*recall/max(precision+recall, 1e-12)}
    return {'macro_f1_missed_as_errors': float(np.mean([v['f1'] for v in per_class.values()])),
            'accuracy_missed_as_errors': float((target == predicted).mean()), 'per_class': per_class,
            'matched_only': classification_metrics(target[found], predicted[found])}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--heads', type=Path, nargs='+', required=True); p.add_argument('--crops', type=Path, nargs='+', required=True)
    p.add_argument('--conf', type=float, default=.40); p.add_argument('--iou', type=float, default=.5)
    a = p.parse_args()
    rows = [r for r in json.loads((a.data/'manifest.json').read_text())['samples'] if r['split'] == a.split]
    target = np.array([r['class_id'] for r in rows])
    archive = zipfile.ZipFile(a.zip)
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    rois = np.zeros((len(rows), ROI_SIZE, ROI_SIZE, ROI_CHANNELS), dtype=np.float32)
    geometry = np.zeros((len(rows), 2), dtype=np.float32)
    crops = np.zeros((len(rows), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    aspect, found, ious = np.full(len(rows), -1), np.zeros(len(rows), dtype=bool), np.zeros(len(rows))
    for i, row in enumerate(rows):
        image = load_image(archive, row)
        prepared, original, info = runner.preprocess(image)
        output, features = runner.forward(prepared)
        detections = runner.persons(output, original, info, a.conf)
        if len(detections) == 0:
            continue
        overlaps = box_iou(np.array(row['box']), detections[:, :4])
        best = int(overlaps.argmax())
        ious[i] = overlaps[best]
        if overlaps[best] < a.iou:
            continue
        box = detections[best, :4]
        found[i] = True
        rois[i] = np.array(runner.roi(features, box, info))[0]
        geometry[i] = box_geometry(box, image.width, image.height)[0]
        crops[i] = tensor_image(image.crop((math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])))).numpy()
        aspect[i] = aspect_prediction(box[2]-box[0], box[3]-box[1])
        if (i+1) % 200 == 0:
            print(i+1, flush=True)
    detection = {'threshold': a.conf, 'iou': a.iou, 'recall': float(found.mean()), 'mean_iou_when_found': float(ious[found].mean()),
                 'recall_per_class': {name: float(found[target == c].mean()) for c, name in enumerate(CLASSES)}}
    report = {'split': a.split, 'detection': detection, 'heads': {}, 'crops': {}, 'aspect_rule': summarize(target, aspect),
              'note': 'Boxes from YOLO26n at the demo threshold, matched to the annotated person by IoU. Same images and labels as the annotated-box evaluation; not disaster validation.'}
    for folder in a.heads:
        predicted = np.full(len(rows), -1)
        predicted[found] = probabilities(load_head(folder/'best.safetensors'), rois[found], geometry[found]).argmax(1)
        report['heads'][folder.name] = summarize(target, predicted)
    torch.set_num_threads(4)
    found_crops = crops[found]
    for folder in a.crops:
        model = PostureNet()
        model.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True)['state_dict'])
        model.eval()
        predicted, chosen = np.full(len(rows), -1), []
        with torch.inference_mode():
            for start in range(0, len(found_crops), 64):
                chosen.append(model(torch.from_numpy(found_crops[start:start+64])).argmax(1).numpy())
        predicted[found] = np.concatenate(chosen)
        report['crops'][folder.name] = summarize(target, predicted)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(detection, indent=2), flush=True)


if __name__ == '__main__': main()
