"""Run YOLO26n-pose once per image at confidence 0.25 and cache boxes, scores and keypoints."""
import argparse
import io
import json
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'training'/'keypoints'), str(ROOT/'training'/'external_validation')]
from evaluate_fpds import labelled_frames
from pose_features import COLUMNS, polar_test_people
from ultralytics import YOLO

CONFIDENCE, IMAGE_SIZE = .25, 640


def detect(model, image):
    result = model.predict(image, conf=CONFIDENCE, imgsz=IMAGE_SIZE, device='cpu', verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return np.empty((0, COLUMNS), dtype=np.float32)
    boxes = result.boxes
    return np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), result.keypoints.data.cpu().numpy().reshape(len(boxes), -1)]).astype(np.float32)


def run(model, names, opener, out):
    rows, sizes, started = [], [], time.monotonic()
    for index, name in enumerate(names):
        with opener(name) as opened:
            image = opened.convert('RGB')
        found = detect(model, image)
        sizes.append(image.size)
        if len(found):
            rows.append(np.column_stack((np.full(len(found), index), found)))
        if (index+1) % 1000 == 0:
            print(index+1, f'{time.monotonic()-started:.0f}s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    detections = np.concatenate(rows) if rows else np.empty((0, COLUMNS+1), dtype=np.float32)
    np.savez_compressed(out, names=np.asarray(names), sizes=np.asarray(sizes), detections=detections.astype(np.float32), confidence=CONFIDENCE)
    print(f'{len(names)} images, {len(detections)} detections, {time.monotonic()-started:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--polar-zip', type=Path); p.add_argument('--polar-data', type=Path); p.add_argument('--fpds', type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if bool(a.fpds) == bool(a.polar_zip and a.polar_data):
        p.error('give --fpds or both --polar-zip and --polar-data')
    model = YOLO(str(a.weights))
    if a.fpds:
        frames = labelled_frames(a.fpds)
        by_name = {str(path.relative_to(a.fpds)): path.with_suffix('.png') for path in frames}
        run(model, list(by_name), lambda name: Image.open(by_name[name]), a.out)
        return
    archive = zipfile.ZipFile(a.polar_zip)
    samples = json.loads((a.polar_data/'manifest.json').read_text())['samples']
    names = sorted({s['source_image'] for s in samples} | {p['source_image'] for p in polar_test_people(archive, a.polar_data)})
    run(model, names, lambda name: Image.open(io.BytesIO(archive.read(name))), a.out)


if __name__ == '__main__': main()
