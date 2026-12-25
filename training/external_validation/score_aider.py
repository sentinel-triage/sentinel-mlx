"""Person boxes on AIDER scenes, which have no person annotations: an upper bound on false positives."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'lying_detection')]
from posture_head import SinglePassPosture
from score_options import OPTIONS, option_boxes
from yolo26mlx import YOLO


def count_rates(counts):
    counts = np.asarray(counts)
    return {'boxes_per_image': float(counts.mean()), 'images_with_a_box': float((counts > 0).mean())}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--boxes', type=Path, required=True, help='saves the boxes of the last option')
    p.add_argument('--options', nargs='+', default=['U40', 'R30'], choices=list(OPTIONS)); a = p.parse_args()
    low = min(OPTIONS[o][0] for o in a.options)
    rotated = any(OPTIONS[o][1] for o in a.options)
    archive = zipfile.ZipFile(a.zip)
    names = sorted(n for n in archive.namelist() if n.lower().endswith(('.jpg', '.jpeg', '.png')))
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    counts = {}
    rows = []
    for index, name in enumerate(names):
        with Image.open(io.BytesIO(archive.read(name))) as opened:
            image = opened.convert('RGB')
        prepared, original, info = runner.preprocess(image)
        output, _ = runner.forward(prepared)
        views = {0: runner.persons(output, original, info, low)}
        if rotated:
            views |= runner.rotated_views(image, low)
        scene = name.split('/')[-2]
        counts.setdefault(scene, {o: [] for o in a.options})
        for option in a.options:
            found = option_boxes(views, *OPTIONS[option])
            counts[scene][option].append(len(found))
        if len(found):
            rows.append(np.column_stack((np.full(len(found), index), found[:, :5])))
        if (index+1) % 1000 == 0:
            print(index+1, flush=True)
    everything = {o: sum((v[o] for v in counts.values()), []) for o in a.options}
    report = {'images': len(names), 'all_scenes': {o: count_rates(c) for o, c in everything.items()},
              'by_scene': {scene: {'images': len(v[a.options[0]]), **{o: count_rates(v[o]) for o in a.options}} for scene, v in sorted(counts.items())},
              'note': 'AIDER has no person annotations and scenes can contain real people, so these are upper bounds on false positives. Aerial views; not a handheld camera.'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    a.boxes.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.boxes, names=np.array(names), boxes=np.concatenate(rows) if rows else np.empty((0, 6)))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
