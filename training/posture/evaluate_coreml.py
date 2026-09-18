"""Evaluate actual Core ML runtime, same crops/preprocessing as PyTorch."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import coremltools as ct
from model import letterbox, classification_metrics


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True); a = p.parse_args()
    rows = [r for r in json.loads((a.data/'manifest.json').read_text())['samples'] if r['split'] == a.split]
    model = ct.models.MLModel(str(a.model), compute_units=ct.ComputeUnit.CPU_ONLY)
    probabilities = []; times = []
    for i, row in enumerate(rows):
        with Image.open(a.data/row['crop']) as image: prepared = letterbox(image)
        start = time.perf_counter(); output = model.predict({'image': prepared})
        elapsed = (time.perf_counter()-start)*1000
        probabilities.append(np.asarray(output['probabilities']).reshape(-1))
        if i >= 20: times.append(elapsed)
    probabilities = np.array(probabilities); target = np.array([r['class_id'] for r in rows])
    report = {'split': a.split, 'model': a.model.name, 'metrics': classification_metrics(target, probabilities.argmax(1)),
              'bytes': sum(f.stat().st_size for f in a.model.rglob('*') if f.is_file()),
              'mac_cpu_predict_ms': {'p50': float(np.percentile(times, 50)), 'p95': float(np.percentile(times, 95))},
              'latency_scope': 'Mac CPU Core ML predict only; first 20 excluded, no capture/detection/crop/preprocess/UI. Not iPhone.'}
    a.out.write_text(json.dumps(report, indent=2)); np.savez_compressed(a.out.with_suffix('.npz'), probabilities=probabilities, target=target)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__': main()
