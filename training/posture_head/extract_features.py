"""Cache frozen YOLO26n RoI features for the audited POLAR manifest. Features stay local."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from posture_head import ROI_CHANNELS, ROI_SIZE, SinglePassPosture, box_geometry
from yolo26mlx import YOLO


def load_image(archive, row):
    # PIL, as prepare.py: annotation boxes refer to pixels with EXIF orientation not applied.
    with Image.open(io.BytesIO(archive.read(row['source_image']))) as opened:
        return opened.convert('RGB')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    manifest_path = a.data/'manifest.json'
    samples = json.loads(manifest_path.read_text())['samples']
    archive = zipfile.ZipFile(a.zip)
    # Image shapes vary, so an uncompiled forward avoids retracing for each new shape.
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    started = time.monotonic()
    for split in ['train', 'val', 'test']:
        rows = [r for r in samples if r['split'] == split]
        geometry = np.zeros((len(rows), 2), dtype=np.float32)
        for flip in ([False, True] if split == 'train' else [False]):
            name = f'{split}-flip.npy' if flip else f'{split}.npy'
            rois = np.lib.format.open_memmap(a.out/name, 'w+', np.float32, (len(rows), ROI_SIZE, ROI_SIZE, ROI_CHANNELS))
            for i, row in enumerate(rows):
                image = load_image(archive, row)
                box = np.array(row['box'], dtype=np.float32)
                if flip:
                    image = ImageOps.mirror(image)
                    box = np.array([image.width-box[2], box[1], image.width-box[0], box[3]], dtype=np.float32)
                else:
                    geometry[i] = box_geometry(box, image.width, image.height)[0]
                prepared, _, info = runner.preprocess(image)
                _, features = runner.forward(prepared)
                rois[i] = np.array(runner.roi(features, box, info))[0]
                if (i+1) % 500 == 0:
                    print(name, i+1, f'{time.monotonic()-started:.0f}s', flush=True)
            rois.flush()
        np.save(a.out/f'{split}-geometry.npy', geometry)
        np.save(a.out/f'{split}-labels.npy', np.array([r['class_id'] for r in rows], dtype=np.int64))
    (a.out/'meta.json').write_text(json.dumps({
        'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'weights_sha256': hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        'roi_size': ROI_SIZE, 'roi_channels': ROI_CHANNELS, 'seconds': time.monotonic()-started}, indent=2))


if __name__ == '__main__': main()
