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
sys.path.insert(0, str(ROOT))
from posture_head import SinglePassPosture
from yolo26mlx import YOLO


def count_rates(counts):
    counts = np.asarray(counts)
    return {'boxes_per_image': float(counts.mean()), 'images_with_a_box': float((counts > 0).mean())}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--boxes', type=Path, required=True); a = p.parse_args()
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
        upright = runner.persons(output, original, info, .30)
        merged = runner.with_rotated(image, upright, .30)
        scene = name.split('/')[-2]
        counts.setdefault(scene, {'U40': [], 'R30': []})
        counts[scene]['U40'].append(int((upright[:, 4] >= .40).sum()))
        counts[scene]['R30'].append(len(merged))
        if len(merged):
            rows.append(np.column_stack((np.full(len(merged), index), merged[:, :5])))
        if (index+1) % 1000 == 0:
            print(index+1, flush=True)
    everything = {o: sum((v[o] for v in counts.values()), []) for o in ['U40', 'R30']}
    report = {'images': len(names), 'all_scenes': {o: count_rates(c) for o, c in everything.items()},
              'by_scene': {scene: {'images': len(v['U40']), **{o: count_rates(v[o]) for o in ['U40', 'R30']}} for scene, v in sorted(counts.items())},
              'note': 'AIDER has no person annotations and scenes can contain real people, so these are upper bounds on false positives. Aerial views; not a handheld camera.'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    a.boxes.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.boxes, names=np.array(names), boxes=np.concatenate(rows) if rows else np.empty((0, 6)))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
