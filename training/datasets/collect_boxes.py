"""Collect raw person boxes on E-FPDS or AIDER for the SENTINEL-Bench baselines.

Rows are (image index, view degrees, x1, y1, x2, y2, confidence, class) in upright image
pixels, persons only, kept at a low threshold so every option can be re-thresholded
offline, as in training/lying_detection/collect_detections.py. POLAR boxes already exist
from that script.
"""
import argparse
import io
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'external_validation')]
from posture_head import SinglePassPosture  # noqa: E402
from yolo26mlx import YOLO  # noqa: E402

COLLECT_THRESHOLD = .05


def efpds_frames(data):
    """Labelled E-FPDS frames: a label file with its image, as in evaluate_fpds.labelled_frames."""
    return [p for p in sorted(Path(data).glob('split*/*.txt')) if p.with_suffix('.png').exists()]


def efpds_images(data):
    for path in efpds_frames(data):
        name = str(path.relative_to(data).with_suffix(''))
        with Image.open(path.with_suffix('.png')) as opened:
            yield name, opened.convert('RGB')


def aider_images(archive_path):
    archive = zipfile.ZipFile(archive_path)
    for name in sorted(n for n in archive.namelist() if n.lower().endswith(('.jpg', '.jpeg', '.png'))):
        with Image.open(io.BytesIO(archive.read(name))) as opened:
            yield name, opened.convert('RGB')


def collect(runner, images, rotated):
    names, sizes, rows, started = [], [], [], time.monotonic()
    for index, (name, image) in enumerate(images):
        prepared, original, info = runner.preprocess(image)
        output, _ = runner.forward(prepared)
        views = {0: runner.persons(output, original, info, COLLECT_THRESHOLD)}
        if rotated:
            views |= runner.rotated_views(image, COLLECT_THRESHOLD)
        for degrees, found in views.items():
            if len(found):
                rows.append(np.column_stack((np.full(len(found), index), np.full(len(found), degrees), found[:, :6])))
        names.append(name)
        sizes.append((image.width, image.height))
        if (index+1) % 500 == 0:
            print(index+1, f'{time.monotonic()-started:.0f}s', flush=True)
    detections = np.concatenate(rows).astype(np.float32) if rows else np.empty((0, 8), np.float32)
    return names, np.asarray(sizes), detections


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['efpds', 'aider'], required=True)
    p.add_argument('--source', type=Path, required=True, help='E-FPDS test folder or AIDER.zip')
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--rotated', action='store_true', help='also run the 90 and 270 degree views')
    p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    # Rotated views change the input shape, so stay uncompiled to avoid retracing.
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    images = efpds_images(a.source) if a.dataset == 'efpds' else aider_images(a.source)
    names, sizes, detections = collect(runner, images, a.rotated)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, dataset=a.dataset, names=np.array(names), sizes=sizes, detections=detections,
                        views=np.array([0, 90, 270] if a.rotated else [0]), collect_threshold=COLLECT_THRESHOLD,
                        weights=str(a.weights))
    print(f'{len(names)} images, {len(detections)} person boxes', flush=True)


if __name__ == '__main__':
    main()
