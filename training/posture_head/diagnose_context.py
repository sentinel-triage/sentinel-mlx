"""How much of the head's score comes from the person, and how much from the scene around them?

Neck features have large receptive fields, so a head can read the background. POLAR images
came from action-keyword photo searches, so scene and label correlate here in a way they
would not at a disaster site. Heads stay as trained; only the evaluation image changes.
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head')]
from compare_seeds import CLASSES, f1_per_class
from extract_features import load_image
from posture_head import ROI_CHANNELS, ROI_SIZE, SinglePassPosture, box_geometry, load_head
from train_head import probabilities
from yolo26mlx import YOLO

GRAY = (114, 114, 114)


def person_only(image, box):
    canvas = Image.new('RGB', image.size, GRAY)
    region = tuple(int(round(v)) for v in box)
    canvas.paste(image.crop(region), region[:2])
    return canvas


def scene_only(image, box):
    canvas = image.copy()
    ImageDraw.Draw(canvas).rectangle([int(round(v)) for v in box], fill=GRAY)
    return canvas


CONDITIONS = {'unchanged': lambda image, box: image, 'person_only': person_only, 'scene_only': scene_only}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--heads', type=Path, nargs='+', required=True); a = p.parse_args()
    rows = [r for r in json.loads((a.data/'manifest.json').read_text())['samples'] if r['split'] == a.split]
    target = np.array([r['class_id'] for r in rows])
    archive = zipfile.ZipFile(a.zip)
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    geometry = np.zeros((len(rows), 2), dtype=np.float32)
    report = {'split': a.split, 'conditions': {}, 'note': 'Annotated boxes. Heads trained on unchanged images. Chance macro F1 is about 25%.'}
    for name, change in CONDITIONS.items():
        rois = np.zeros((len(rows), ROI_SIZE, ROI_SIZE, ROI_CHANNELS), dtype=np.float32)
        for i, row in enumerate(rows):
            image = load_image(archive, row)
            box = np.array(row['box'], dtype=np.float32)
            geometry[i] = box_geometry(box, image.width, image.height)[0]
            prepared, _, info = runner.preprocess(change(image, box))
            _, features = runner.forward(prepared)
            rois[i] = np.array(runner.roi(features, box, info))[0]
        scores = {}
        for folder in a.heads:
            f1 = f1_per_class(target, probabilities(load_head(folder/'best.safetensors'), rois, geometry).argmax(1))
            scores[folder.name] = {'macro_f1': float(f1.mean()), 'per_class_f1': dict(zip(CLASSES, f1.tolist()))}
        report['conditions'][name] = scores
        print(name, {k: round(100*v['macro_f1'], 2) for k, v in scores.items()}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__': main()
