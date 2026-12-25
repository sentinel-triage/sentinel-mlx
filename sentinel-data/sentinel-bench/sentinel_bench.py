"""SENTINEL-Bench evaluator: how many people on the floor a person detector finds, and at what cost in false boxes.

Standalone: Python 3.10+ and numpy. Ground truth is read from your own copies of E-FPDS and POLAR,
which this benchmark does not redistribute. AIDER has no person labels, so its track counts boxes.

    python sentinel_bench.py score --track efpds_test --data PATH/E-FPDS/test --submission boxes.jsonl
    python sentinel_bench.py score --track polar_test --data PATH/POLAR.zip --submission boxes.jsonl
    python sentinel_bench.py score --track aider --submission boxes.jsonl
    python sentinel_bench.py compare --track efpds_test --data PATH --first a.jsonl --second b1.jsonl b2.jsonl
    python sentinel_bench.py verify --efpds PATH/E-FPDS/test --polar PATH/POLAR.zip

A submission is JSON Lines, one line per image: {"image": "<id from splits/>", "boxes": [[x1, y1, x2, y2, score], ...]},
person boxes only, in original image pixels, already thresholded. Images without a line count as having no boxes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile
import numpy as np

VERSION = '0.1.0'
HERE = Path(__file__).resolve().parent
TRACKS = ('efpds_test', 'polar_test', 'aider')
IOU = .5
POLAR_CLASSES = ['lying', 'sitting', 'standing', 'other']
POLAR_MAP = {'lying': 0, 'sit': 1, 'stand': 2, 'squat': 3, 'run': 3, 'stretch': 3, 'walk': 3, 'jump': 3, 'bendover': 3}
RESAMPLES, SEED = 2000, 2026


# Geometry. Same arithmetic as the study code, in float32, so baseline results reproduce exactly.

def box_iou(box, boxes):
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    overlap = np.maximum(x2-x1, 0)*np.maximum(y2-y1, 0)
    area = (box[2]-box[0])*(box[3]-box[1])+(boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
    return overlap/np.maximum(area-overlap, 1e-6)


def greedy_match(truth, detections, threshold=IOU):
    """One-to-one matching in descending IoU. Returns the detection index per truth box, or -1."""
    matched = np.full(len(truth), -1)
    if len(truth) == 0 or len(detections) == 0:
        return matched
    overlaps = np.stack([box_iou(box, detections) for box in truth])
    used = np.zeros(len(detections), dtype=bool)
    for row, column in zip(*np.unravel_index(np.argsort(-overlaps, axis=None), overlaps.shape)):
        if overlaps[row, column] < threshold:
            break
        if matched[row] < 0 and not used[column]:
            matched[row], used[column] = column, True
    return matched


# Benchmark files.

def read_jsonl(path):
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def track_images(track, root=HERE):
    return read_jsonl(root/'splits'/f'{track}.jsonl')


def manifest(root=HERE):
    return json.loads((root/'manifest.json').read_text())


def read_submission(path, images, threshold=None):
    """Boxes per image as float32 (N, 5). Unknown images are an error; missing images have no boxes."""
    known = {row['image'] for row in images}
    boxes, unknown = {}, []
    for row in read_jsonl(path):
        if row['image'] not in known:
            unknown.append(row['image'])
            continue
        if row['image'] in boxes:
            raise ValueError(f'image listed twice: {row["image"]}')
        values = np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 5)
        if not np.isfinite(values).all() or (values[:, 2] < values[:, 0]).any() or (values[:, 3] < values[:, 1]).any():
            raise ValueError(f'invalid box in {row["image"]}')
        boxes[row['image']] = values if threshold is None else values[values[:, 4] >= threshold]
    if unknown:
        raise ValueError(f'{len(unknown)} images are not in this track, e.g. {unknown[0]}')
    empty = np.empty((0, 5), np.float32)
    return {row['image']: boxes.get(row['image'], empty) for row in images}, len(known)-len(boxes)


# Ground truth from the user's own copies.

def png_size(path):
    with open(path, 'rb') as handle:
        head = handle.read(24)
    if head[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'not a PNG: {path}')
    return struct.unpack('>II', head[16:24])


def efpds_truth(folder, images):
    """E-FPDS label lines are 'fall left right top bottom', fall 1 for fallen. Boxes are clipped to the image."""
    folder, truth = Path(folder), {}
    for row in images:
        label = folder/f'{row["image"]}.txt'
        values = np.array([line.split() for line in label.read_text().strip().splitlines()], dtype=np.float32).reshape(-1, 5)
        width, height = png_size(label.with_suffix('.png'))
        boxes = np.clip(values[:, [1, 3, 2, 4]], 0, [width, height, width, height]).astype(np.float32)
        truth[row['image']] = (boxes, values[:, 0] == 1)
    return truth


def polar_person(person, width, height):
    """The one annotated person with a single mapped action and a valid box, as in the study's data preparation."""
    active = [k for k, v in person['actions'].items() if v]
    if len(active) != 1 or active[0] not in POLAR_MAP:
        return None
    b = person['bndbox']
    box = [float(b[k]) for k in ['xmin', 'ymin', 'xmax', 'ymax']]
    if not all(math.isfinite(v) for v in box) or box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
        return None
    if box[2]-box[0] < 16 or box[3]-box[1] < 16:
        return None
    return POLAR_MAP[active[0]], box


def polar_truth(archive_path, images):
    wanted = {row['image'] for row in images}
    truth = {}
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not (name.startswith('Annotations/test/') and name.endswith('.json')):
                continue
            record = json.loads(archive.read(name))
            image = f'images/test/{record["filename"]}'
            if image not in wanted:
                continue
            if len(record['persons']) != 1:
                raise ValueError(f'{image}: expected one annotated person')
            valid = polar_person(record['persons'][0], record['width'], record['height'])
            if valid is None:
                raise ValueError(f'{image}: annotated person does not pass the selection')
            truth[image] = (np.asarray([valid[1]], dtype=np.float32), np.asarray([valid[0]]))
    missing = wanted-truth.keys()
    if missing:
        raise ValueError(f'{len(missing)} benchmark images not found in {archive_path}, e.g. {sorted(missing)[0]}')
    return truth


def truth_digest(truth, images):
    """SHA-256 over the boxes and labels in benchmark order, to check a local copy matches the one scored here."""
    digest = hashlib.sha256()
    for row in images:
        boxes, labels = truth[row['image']]
        digest.update(row['image'].encode())
        digest.update(np.ascontiguousarray(boxes, dtype='<f4').tobytes())
        digest.update(np.ascontiguousarray(labels, dtype='<i8').tobytes())
    return digest.hexdigest()


def load_truth(track, data, images):
    return efpds_truth(data, images) if track == 'efpds_test' else polar_truth(data, images)


# Scores.

def rate(values):
    """Mean of a boolean or count array, or None when there is nothing to average."""
    return float(values.mean()) if len(values) else None


def efpds_outcomes(truth, images, boxes):
    """Per person: found, fallen, frame index, split. Per frame: unmatched boxes."""
    found, fallen, frame, group, unmatched, empty = [], [], [], [], [], []
    for index, row in enumerate(images):
        people, is_fallen = truth[row['image']]
        rows = boxes[row['image']]
        matched = greedy_match(people, rows[:, :4])
        unmatched.append(len(rows)-int((matched >= 0).sum()))
        if len(people) == 0:
            empty.append(len(rows))
            continue
        found.append(matched >= 0); fallen.append(is_fallen)
        frame.append(np.full(len(people), index)); group.append(np.full(len(people), row['split_group']))
    return (np.concatenate(found), np.concatenate(fallen), np.concatenate(frame), np.concatenate(group),
            np.asarray(unmatched), np.asarray(empty))


def score_efpds(truth, images, boxes):
    found, fallen, _, group, unmatched, empty = efpds_outcomes(truth, images, boxes)
    groups = np.asarray([row['split_group'] for row in images])
    return {'fallen_recall': rate(found[fallen]), 'not_fallen_recall': rate(found[~fallen]),
            'unmatched_boxes_per_image': rate(unmatched),
            'boxes_on_images_without_people': int(empty.sum()), 'images_without_people': int(len(empty)),
            'fallen_recall_by_split': {s: rate(found[fallen & (group == s)]) for s in sorted(set(group[fallen]))},
            'unmatched_boxes_per_image_by_split': {s: rate(unmatched[groups == s]) for s in sorted(set(groups))},
            'people': {'fallen': int(fallen.sum()), 'not_fallen': int((~fallen).sum())}, 'images': len(images)}


def polar_outcomes(truth, images, boxes):
    """POLAR annotates one person per image: found if any box reaches IoU 0.5; every other box is unmatched."""
    found, target, unmatched = [], [], []
    for row in images:
        person, label = truth[row['image']]
        rows = boxes[row['image']]
        overlaps = box_iou(person[0], rows[:, :4]) if len(rows) else np.empty(0)
        found.append(bool((overlaps >= IOU).any())); unmatched.append(int((overlaps < IOU).sum()))
        target.append(int(label[0]))
    return np.asarray(found), np.asarray(target), np.asarray(unmatched)


def score_polar(truth, images, boxes):
    found, target, unmatched = polar_outcomes(truth, images, boxes)
    return {'recall': {c: rate(found[target == k]) for k, c in enumerate(POLAR_CLASSES)},
            'recall_overall': rate(found), 'unmatched_boxes_per_image': rate(unmatched),
            'people': {c: int((target == k).sum()) for k, c in enumerate(POLAR_CLASSES)}, 'images': len(images),
            'note': 'POLAR annotates one person per image, so unmatched boxes include real people.'}


def score_aider(images, boxes):
    counts = np.asarray([len(boxes[row['image']]) for row in images])
    scenes = np.asarray([row['scene'] for row in images])
    rates = lambda c: {'boxes_per_image': rate(c), 'images_with_a_box': rate(c > 0), 'images': int(len(c))}
    return {'all_scenes': rates(counts), 'by_scene': {s: rates(counts[scenes == s]) for s in sorted(set(scenes))},
            'note': 'AIDER has no person labels and scenes can contain real people: an upper bound on false boxes.'}


def score(track, images, boxes, truth=None):
    if track == 'efpds_test':
        return score_efpds(truth, images, boxes)
    if track == 'polar_test':
        return score_polar(truth, images, boxes)
    return score_aider(images, boxes)


def recall_gain(found_first, found_second, images, mask, resamples=RESAMPLES, seed=SEED):
    """Recall of second minus first on the masked people, with a bootstrap over images.

    images holds each person's image index. Images are resampled with replacement and recall is the
    ratio of found to total people in the resample, as in the study."""
    count = images.max()+1
    first = np.bincount(images[mask], weights=found_first[mask], minlength=count)
    second = np.bincount(images[mask], weights=found_second[mask], minlength=count)
    total = np.bincount(images[mask], minlength=count).astype(float)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(resamples):
        index = rng.integers(0, count, count)
        gains.append(second[index].sum()/max(total[index].sum(), 1)-first[index].sum()/max(total[index].sum(), 1))
    return {'gain': float(second.sum()/total.sum()-first.sum()/total.sum()), 'interval_95': np.quantile(gains, [.025, .975]).tolist()}


def found_people(track, images, submissions, truth):
    """Per-person found rate, averaged over several submissions (for instance detector seeds)."""
    if track == 'efpds_test':
        rows = [efpds_outcomes(truth, images, s) for s in submissions]
        found, fallen, frame = np.mean([r[0] for r in rows], axis=0), rows[0][1], rows[0][2]
        return found, frame, {'fallen': fallen, 'not_fallen': ~fallen}
    rows = [polar_outcomes(truth, images, s) for s in submissions]
    found, target = np.mean([r[0] for r in rows], axis=0), rows[0][1]
    return found, np.arange(len(target)), {c: target == k for k, c in enumerate(POLAR_CLASSES)}


def compare(track, images, first, second, truth):
    """Recall of second minus first per group. Each side is a list of submissions whose per-person results are averaged."""
    a, people_images, groups = found_people(track, images, first, truth)
    b = found_people(track, images, second, truth)[0]
    return {group: recall_gain(a, b, people_images, mask) for group, mask in groups.items()}


# Shipped baselines.

def baseline_files(track, root=HERE):
    return sorted((root/'baselines'/track).glob('*.jsonl'))


def score_baselines(data, root=HERE):
    """data maps a track to its local source; AIDER needs none."""
    expected = manifest(root)['truth_sha256']
    results = {}
    for track in TRACKS:
        images = track_images(track, root)
        truth = None
        if track != 'aider':
            if track not in data:
                continue
            truth = load_truth(track, data[track], images)
            if truth_digest(truth, images) != expected[track]:
                raise ValueError(f'{track}: your local ground truth differs from the one this benchmark was scored on')
        results[track] = {path.stem: score(track, images, read_submission(path, images)[0], truth) for path in baseline_files(track, root)}
    return results


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    return a == b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('score'); s.add_argument('--track', choices=TRACKS, required=True); s.add_argument('--data', type=Path)
    s.add_argument('--submission', type=Path, required=True); s.add_argument('--threshold', type=float)
    c = sub.add_parser('compare'); c.add_argument('--track', choices=TRACKS[:2], required=True); c.add_argument('--data', type=Path, required=True)
    c.add_argument('--first', type=Path, nargs='+', required=True, help='one submission, or several to average (seeds)')
    c.add_argument('--second', type=Path, nargs='+', required=True)
    v = sub.add_parser('verify', help='check your data and reproduce results/baselines.json')
    v.add_argument('--efpds', type=Path); v.add_argument('--polar', type=Path)
    a = p.parse_args()
    if a.command == 'verify':
        data = {k: v for k, v in [('efpds_test', a.efpds), ('polar_test', a.polar)] if v}
        mine, shipped = score_baselines(data), json.loads((HERE/'results'/'baselines.json').read_text())
        for track, result in mine.items():
            print(track, 'reproduced' if same(result, shipped[track]) else 'DIFFERS')
        return
    images = track_images(a.track)
    truth = None
    if a.track != 'aider':
        if a.data is None:
            p.error('--data is required for this track')
        truth = load_truth(a.track, a.data, images)
        if truth_digest(truth, images) != manifest()['truth_sha256'][a.track]:
            print('warning: your local ground truth differs from the one this benchmark was scored on')
    if a.command == 'compare':
        first, second = ([read_submission(x, images)[0] for x in side] for side in (a.first, a.second))
        print(json.dumps(compare(a.track, images, first, second, truth), indent=2))
        return
    boxes, missing = read_submission(a.submission, images, a.threshold)
    report = score(a.track, images, boxes, truth) | {'images_without_a_line': missing, 'benchmark_version': VERSION}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
