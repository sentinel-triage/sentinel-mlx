"""Deposit package for the re-run of the first POLAR study: per-person predictions, boxes, keypoints and metrics, with no POLAR image or label."""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import sys
import zipfile
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'training'/'keypoints')]
from fit_keypoints import CV_SEED
from pose_features import LYING, SITTING, STANDING, THRESHOLDS, first_study_people
from supplementary_tables import BASELINE, CLASSES, RESAMPLES, SCORES, heuristic_on_detector, metric_matrix, predictions

FOLDER = 'sentinel-polar-rerun'
TITLE = 'Real-Time On-Device Posture Attention Mapping for Triage Assistance under Zero Network Egress: Detection Limits for People on the Floor and Cross-Dataset Evaluation'
OUTCOMES = {STANDING: 'standing', SITTING: 'sitting', LYING: 'lying', -1: 'missed'}
CODES = {name: code for code, name in OUTCOMES.items()}
METHOD_OF_COLUMN = {'heuristic_gt_box': 'heuristic_gt', 'heuristic_ultralytics_box': BASELINE, 'learned_alpha': 'learned_alpha', 'keypoint_rule': 'rule', 'keypoint_lr': 'lr', 'keypoint_mlp': 'mlp'}
MLX_COLUMN = 'heuristic_mlx_box'
FORBIDDEN = ('target', 'label', 'truth', 'annotation', 'action', 'class')
JOINTS = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
BOX_COLUMNS = ['x1', 'y1', 'x2', 'y2', 'score']
POSE_COLUMNS = BOX_COLUMNS+[f'{joint}_{part}' for joint in JOINTS for part in ('x', 'y', 'confidence')]
PREDICTIONS = 'per_instance_predictions.csv'
METRICS = 'aggregate_metrics.json'
DETECTIONS = {'person_boxes_ultralytics.csv': ('ultralytics', 'detector', BOX_COLUMNS), 'person_boxes_mlx.csv': ('mlx', 'detector', BOX_COLUMNS), 'pose_detections.csv': ('ultralytics', 'pose', POSE_COLUMNS)}
MANIFEST = 'MANIFEST.sha256'
FILES = ('README.md', 'TERMS_OF_USE.md', PREDICTIONS, *DETECTIONS, METRICS, 'environment.json', MANIFEST)
PACKAGES = ('ultralytics', 'torch', 'scikit-learn', 'numpy', 'scipy', 'yolo-mlx', 'mlx', 'pillow')
TERMS = """# Terms of use

These files are shared for non-commercial research and for peer review of the associated article.

1. You may use, analyse and adapt them for non-commercial research.
2. You may not use them commercially or redistribute them, in whole or in part, without written permission from the author. Results and figures derived from them may be published.
3. Cite the associated article and POLAR: Ma, W., Liang, S. POLAR: Posture-level Action Recognition Dataset. Mendeley Data V1 (2021). doi:10.17632/hvnsh7rwz7.1. POLAR is licensed under CC BY 4.0. These files contain no POLAR images or annotations and refer to POLAR images by file name.
4. The outputs were produced with YOLO26 models from Ultralytics, whose code and weights are under AGPL-3.0. These terms cover only the files in this package and do not change the license of that software.
5. The files are provided as is, without warranty. They describe research models on everyday photographs and are not suitable for clinical or emergency decisions.
6. The images are not included and belong to their rights holders. POLAR states CC BY 4.0, but the original file names of all its images refer to Getty Images photographs, and the author has not verified the rights to them or the consent of the people shown. Obtain the images from POLAR and check that your use is allowed by their owners and by the law that applies to you.
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def assert_no_labels(header):
    bad = [column for column in header if any(word in column.lower() for word in FORBIDDEN)]
    if bad:
        raise ValueError(f'Columns that look like POLAR labels: {bad}')


def csv_bytes(header, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode()


def prediction_table(ultralytics, mlx):
    """One row per person and threshold. Every column after image and tau is a model's output."""
    names, rows = [str(n) for n in ultralytics['names']], []
    for tau, threshold in THRESHOLDS.items():
        predicted, _ = predictions(ultralytics, threshold)
        columns = [predicted[method] for method in METHOD_OF_COLUMN.values()]+[heuristic_on_detector(mlx, threshold)[0]]
        rows += [[name, tau, *(OUTCOMES[int(column[i])] for column in columns)] for i, name in enumerate(names)]
    return ['image', 'tau', *METHOD_OF_COLUMN, MLX_COLUMN], rows


def detection_table(names, detections, columns):
    """Cache rows of index and values as rows of image and values. Nine significant digits keep a float32 exactly."""
    return ['image', *columns], [[str(names[int(row[0])]), *(f'{float(v):.9g}' for v in row[1:])] for row in detections]


def columns_at(header, rows, tau):
    """The images at one threshold and each prediction column as class codes, with missed as -1."""
    subset = [row for row in rows if row[1] == tau]
    return [row[0] for row in subset], {column: np.array([CODES[row[i+2]] for row in subset]) for i, column in enumerate(header[2:])}


def readme(report, environment, rows):
    people, count = report['per_class_people'], report['people']
    return f"""# Sentinel: outputs of the POLAR re-run

Data for the article "{TITLE}" (Igor Eduardo). Contact: studentcnnbd@gmail.com.

## What this is

Per-person outputs of the re-run behind Supplementary Tables S1 and S2 and the MLX comparison in limitation (iii) of the article, made on 9 November 2026. It covers {count:,} people, one per image, from the POLAR test split: {people['standing']} standing, {people['sitting']:,} sitting and {people['lying']} lying.

The per-instance outputs of the original run behind Tables 2 to 4 of the article are no longer available and are not included. These files do not reproduce those tables cell by cell. The supplement compares the two runs.

The package contains no POLAR images, annotations or labels. Images are named by their path inside POLAR's archive. To score the predictions you need POLAR itself (doi:10.17632/hvnsh7rwz7.1).

## Files

| File | Contents |
|---|---|
| `{PREDICTIONS}` | Each method's output for each person, at both thresholds |
| `person_boxes_ultralytics.csv` | YOLO26n person boxes under Ultralytics |
| `person_boxes_mlx.csv` | YOLO26n person boxes under MLX |
| `pose_detections.csv` | YOLO26n-pose boxes and keypoints under Ultralytics |
| `{METRICS}` | Every metric with its interval, the paired comparisons, the comparison with the article and `runtime_comparison` for MLX |
| `environment.json` | Software versions and SHA-256 of the weights |
| `TERMS_OF_USE.md` | Terms of use |
| `{MANIFEST}` | SHA-256 of every other file |

## {PREDICTIONS}

One row per person and threshold, {rows:,} rows. `image` is the path inside POLAR's archive and `tau` is the detection threshold. Every other column holds `standing`, `sitting`, `lying` or `missed`. A person is `missed` when no box with score at or above `tau` reached IoU 0.5 with the annotated person, and that counts as an error.

| Column | Method |
|---|---|
| `heuristic_gt_box` | Aspect rule on POLAR's annotated box. It reveals the height-to-width bin of that box, but neither the box nor the posture label. |
| `heuristic_ultralytics_box` | Aspect rule on the matched YOLO26n box under Ultralytics. This is the deployed heuristic of the supplement. |
| `heuristic_mlx_box` | Aspect rule on the matched YOLO26n box under MLX |
| `learned_alpha` | Logistic regression on log(height/width) of the matched pose box, out of fold |
| `keypoint_rule` | Hand-set rule on the pose keypoints of the matched pose box, with low-confidence knees used as given |
| `keypoint_lr` | Logistic regression on 52 keypoint features, out of fold |
| `keypoint_mlp` | MLP with layers of 64 and 32 units on the same features, out of fold |

The aspect rule uses ratio = height/width: standing above 1.6, sitting from 1 to 1.6, lying below 1. Out of fold means five-fold stratified cross-validation over the matched people, seed {CV_SEED}, with the predictions pooled.

## Detection files

One row per detection with score at or above 0.25, for all images: `image`, the box corners in original image pixels (`x1`, `y1`, `x2`, `y2`) and `score`. `pose_detections.csv` adds x, y and confidence for the 17 COCO keypoints. An image with no detection has no row. Values are 32-bit floats written with nine significant digits.

## How it was produced

- YOLO26n and YOLO26n-pose (Ultralytics assets release v8.4.0) ran once per image at input size 640 on CPU under Ultralytics {environment['packages']['ultralytics']} and PyTorch {environment['packages']['torch']}.
- YOLO26n in MLX ran once per image at input size 640 under yolo-mlx {environment['packages']['yolo-mlx']}, the runtime of the article's demonstrator.
- Intervals in `{METRICS}` are 95% percentile bootstrap intervals from {RESAMPLES:,} resamples of images.

## Scoring with POLAR

Take the true class from `Annotations/test/<image stem>.json` in POLAR. Its `persons` list has one entry, and that entry's `actions` has one active action among `stand`, `sit` and `lying`. A prediction is correct when it equals that class. Macro-F1 is the mean F1 over the three classes. These steps reproduce the point estimates in `{METRICS}`.

The code is available from the author on reasonable request, as the article states. See `TERMS_OF_USE.md` for the terms.
"""


def build_package(path, ultralytics, mlx, report_bytes, weights):
    report = json.loads(report_bytes)
    header, rows = prediction_table(ultralytics, mlx)
    assert_no_labels(header)
    names = ultralytics['names']
    environment = {'python': platform.python_version(), 'machine': platform.machine(), 'system': platform.platform(), 'packages': {name: importlib.metadata.version(name) for name in PACKAGES},
                   'weights': {role: {'file': weight.name, 'sha256': sha256(weight.read_bytes())} for role, weight in weights.items()}, 'detection_confidence': float(ultralytics['confidence']), 'input_size': 640, 'cross_validation_seed': CV_SEED}
    files = {PREDICTIONS: csv_bytes(header, rows), METRICS: report_bytes, 'environment.json': json.dumps(environment, indent=2).encode(), 'TERMS_OF_USE.md': TERMS.encode(), 'README.md': readme(report, environment, len(rows)).encode()}
    for name, (cache, key, columns) in DETECTIONS.items():
        table_header, table_rows = detection_table(names, {'ultralytics': ultralytics, 'mlx': mlx}[cache][key], columns)
        assert_no_labels(table_header)
        files[name] = csv_bytes(table_header, table_rows)
    files[MANIFEST] = ''.join(f'{sha256(files[name])}  {name}\n' for name in sorted(files)).encode()
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.writestr(f'{FOLDER}/{name}', files[name])


def read_table(archive, name):
    with archive.open(f'{FOLDER}/{name}') as handle:
        rows = list(csv.reader(io.TextIOWrapper(handle, 'utf-8')))
    return rows[0], rows[1:]


def check_package(path, polar_zip, report, caches):
    """Read the finished zip as a recipient would, join POLAR's labels by image name and recompute the report."""
    archive = zipfile.ZipFile(path)
    if sorted(n.split('/', 1)[1] for n in archive.namelist()) != sorted(FILES):
        raise ValueError(f'Unexpected files: {archive.namelist()}')
    contents = {name: archive.read(f'{FOLDER}/{name}') for name in FILES}
    if any(b'/Users/' in data for data in contents.values()):
        raise ValueError('A local path reached the package')
    listed = dict(reversed(line.split('  ')) for line in contents[MANIFEST].decode().splitlines())
    if listed != {name: sha256(data) for name, data in contents.items() if name != MANIFEST}:
        raise ValueError('Manifest disagrees with the files')
    if json.loads(contents[METRICS]) != report:
        raise ValueError('Metrics differ from the report')
    index = {str(n): i for i, n in enumerate(caches['ultralytics']['names'])}
    for name, (cache, key, columns) in DETECTIONS.items():
        header, rows = read_table(archive, name)
        assert_no_labels(header)
        if header != ['image', *columns] or not np.array_equal(np.array([[index[r[0]], *map(float, r[1:])] for r in rows], dtype=np.float32), caches[cache][key]):
            raise ValueError(f'{name} does not rebuild its cache')
    header, rows = read_table(archive, PREDICTIONS)
    assert_no_labels(header)
    truth = {p['source_image']: p['class_id'] for p in first_study_people(zipfile.ZipFile(polar_zip))}
    cells = 0

    def compare(target, predicted, entry, unmatched):
        nonlocal cells
        expected = [entry['per_class'][name][score]['value'] for name in CLASSES for score in SCORES]+[entry['macro_f1']['value'], entry['accuracy']['value']]
        if not np.allclose(metric_matrix(target, predicted, np.ones(len(target)))[0], expected, rtol=0, atol=1e-12) or int((predicted == -1).sum()) != unmatched:
            raise ValueError('A metric cannot be reproduced from the package')
        cells += len(expected)
    for tau in THRESHOLDS:
        images, columns = columns_at(header, rows, tau)
        target = np.array([truth[image] for image in images])
        for column, method in METHOD_OF_COLUMN.items():
            compare(target, columns[column], report['thresholds'][tau]['methods'][method], report['thresholds'][tau]['methods'][method]['unmatched'])
        compare(target, columns[MLX_COLUMN], report['runtime_comparison'][tau]['mlx'], report['runtime_comparison'][tau]['mlx']['unmatched'])
    return {'people': len(images), 'prediction_rows': len(rows), 'cells_reproduced': cells, 'files': len(FILES)}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--ultralytics-cache', type=Path, required=True); p.add_argument('--mlx-cache', type=Path, required=True); p.add_argument('--report', type=Path, required=True)
    p.add_argument('--polar-zip', type=Path, required=True); p.add_argument('--detector', type=Path, required=True); p.add_argument('--mlx-detector', type=Path, required=True); p.add_argument('--pose-weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    caches = {'ultralytics': dict(np.load(a.ultralytics_cache)), 'mlx': dict(np.load(a.mlx_cache))}
    for key in ('names', 'boxes', 'target'):
        if not np.array_equal(caches['ultralytics'][key], caches['mlx'][key]):
            raise ValueError(f'Caches disagree on {key}')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    report_bytes = a.report.read_bytes()
    build_package(a.out, caches['ultralytics'], caches['mlx'], report_bytes, {'person_ultralytics': a.detector, 'person_mlx': a.mlx_detector, 'pose': a.pose_weights})
    print(json.dumps({**check_package(a.out, a.polar_zip, json.loads(report_bytes), caches), 'zip_bytes': a.out.stat().st_size}, indent=1))


if __name__ == '__main__': main()
