"""Mac latency: head on shared features vs a crop model per person. Not an iPhone benchmark."""
import argparse
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import coremltools as ct
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture')]
from model import letterbox
from posture_head import SinglePassPosture, load_head
from yolo26mlx import YOLO

PEOPLE = [1, 2, 5, 10, 20]


def timed(function, repeats, warmup):
    times = []
    for i in range(repeats+warmup):
        started = time.perf_counter()
        function()
        if i >= warmup:
            times.append((time.perf_counter()-started)*1000)
    return {'p50': float(np.percentile(times, 50)), 'p95': float(np.percentile(times, 95)), 'samples': repeats}


def grid_boxes(count, width, height):
    columns = math.ceil(math.sqrt(count))
    w, h = width/columns, height/columns
    return np.array([[(i % columns)*w, (i//columns)*h, (i % columns+1)*w, (i//columns+1)*h] for i in range(count)], dtype=np.float32)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--head', type=Path, required=True)
    p.add_argument('--crop-model', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=200); p.add_argument('--warmup', type=int, default=20)
    a = p.parse_args()
    # A real picture at webcam size; person boxes are placed on a grid to control the count.
    sample = next(r for r in json.loads((a.data/'manifest.json').read_text())['samples'] if r['split'] == 'val')
    with Image.open(a.data/sample['crop']) as opened:
        picture = opened.convert('RGB').resize((1280, 720))
    frame = np.asarray(picture)[:, :, ::-1].copy()
    yolo = YOLO(str(a.weights), verbose=False)
    runner = SinglePassPosture(yolo, load_head(a.head))
    image, original, info = runner.preprocess(frame)

    def shared_pass():
        output, _ = runner.forward(image)
        runner.persons(output, original, info, .4)
    report = {'detector_predict_ms': timed(lambda: yolo.predict(frame, conf=.4), a.repeats, a.warmup),
              'single_pass_forward_and_boxes_ms': timed(shared_pass, a.repeats, a.warmup),
              'predict_with_head_ms': timed(lambda: runner.predict(frame, conf=.4), a.repeats, a.warmup),
              'predict_with_head_rotated_ms': timed(lambda: runner.predict(frame, conf=.3, rotated=True), a.repeats, a.warmup),
              'head_ms': {}, 'crop_coreml_cpu_ms': {}, 'crop_coreml_all_ms': {}}
    _, features = runner.forward(image)
    models = {'crop_coreml_cpu_ms': ct.models.MLModel(str(a.crop_model), compute_units=ct.ComputeUnit.CPU_ONLY),
              'crop_coreml_all_ms': ct.models.MLModel(str(a.crop_model), compute_units=ct.ComputeUnit.ALL)}
    for count in PEOPLE:
        boxes = grid_boxes(count, 1280, 720)
        report['head_ms'][count] = timed(lambda: runner.classify(features, boxes, original, info), a.repeats, a.warmup)
        for name, model in models.items():
            def per_person():
                for box in boxes:
                    crop = picture.crop((math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])))
                    model.predict({'image': letterbox(crop)})
            report[name][count] = timed(per_person, max(a.repeats//4, 20), 5)
    report['scope'] = ('Wall time on this Mac; MLX runs on the GPU. Head and crop figures exclude capture, '
                       'detection and drawing. Crop figures include crop and letterbox. Not iPhone, not sustained load.')
    report['machine'] = {'chip': subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip(),
                         'macos': platform.mac_ver()[0]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
