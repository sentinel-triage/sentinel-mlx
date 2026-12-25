"""Cache low-threshold YOLO26n detections on upright and rotated views of every POLAR image."""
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
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture')]
from posture_head import ROTATIONS, SinglePassPosture, rotate_view, unrotate_boxes
from prepare import CLASSES, MAP, validate_person
from yolo26mlx import YOLO

COLLECT_THRESHOLD = .05


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--upright-only', action='store_true', help='skip the rotated passes')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    removed = set(json.loads((a.data/'removed_duplicates.json').read_text()))
    archive = zipfile.ZipFile(a.zip)
    names = sorted(n for n in archive.namelist() if n.startswith(f'Annotations/{a.split}/') and n.endswith('.json'))
    # Rotated views change the input shape, so stay uncompiled to avoid retracing.
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    truth, images, rows, started = [], [], [], time.monotonic()
    for name in names:
        record = json.loads(archive.read(name))
        source = f'images/{a.split}/{record["filename"]}'
        if source in removed or len(record['persons']) != 1:
            continue
        valid = validate_person(record['persons'][0], record['width'], record['height'])
        if valid is None:
            continue
        action, box = valid
        with Image.open(io.BytesIO(archive.read(source))) as opened:
            image = opened.convert('RGB')
        index = len(truth)
        for degrees in ((0,) if a.upright_only else (0, *ROTATIONS)):
            view = image if degrees == 0 else rotate_view(image, degrees)
            prepared, original, info = runner.preprocess(view)
            output, _ = runner.forward(prepared)
            found = runner.detections(output, original, info, COLLECT_THRESHOLD)
            if len(found):
                mapped = unrotate_boxes(found[:, :4], degrees, image.width, image.height)
                rows.append(np.column_stack((np.full(len(found), index), np.full(len(found), degrees), mapped, found[:, 4:])))
        truth.append([*box, MAP[action], image.width, image.height])
        images.append(source)
        if len(truth) % 1000 == 0:
            print(len(truth), f'{time.monotonic()-started:.0f}s', flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, split=a.split, classes=np.array(CLASSES), images=np.array(images),
                        truth=np.array(truth, dtype=np.float32), detections=np.concatenate(rows).astype(np.float32),
                        collect_threshold=COLLECT_THRESHOLD)
    print(f'{len(truth)} images, {sum(len(r) for r in rows)} detections, {time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__': main()
