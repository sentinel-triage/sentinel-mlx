"""Build the SENTINEL-Bench release folder and check it reproduces the study's numbers.

The release holds image identifiers, baseline boxes, the evaluator and scores. It holds no image and
no label from E-FPDS, POLAR or AIDER: users score against their own copies.

    python training/datasets/build_bench.py --out runs/datasets/sentinel-bench --report research/sentinel-bench/reproduction.json
"""
import argparse
from datetime import date
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'lying_detection')]
from score_options import option_boxes, split_views  # noqa: E402

SOURCE = ROOT/'sentinel-data'/'sentinel-bench'
CURRENT = {'U40': (.40, False), 'U15': (.15, False), 'R30': (.30, True), 'R25': (.25, True)}
TUNED, TUNED_OPTION, SEEDS = (.10, False), 'U10', (42, 43, 44)
ALLOWED_KEYS = {'splits': {'image', 'split_group', 'scene'}, 'baselines': {'image', 'boxes'}}
PAPER = 'Eduardo, I. Real-time on-device posture attention mapping for triage assistance under zero network egress (manuscript, 2026)'


def evaluator():
    spec = importlib.util.spec_from_file_location('sentinel_bench', SOURCE/'sentinel_bench.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def person_views(detections, count, rotated):
    """Raw rows (image, degrees, xyxy, confidence, class) to per-image {degrees: person rows}."""
    views, _ = split_views(detections, count)
    if not rotated:
        views = [{0: v[0], 90: np.empty((0, 6)), 270: np.empty((0, 6))} for v in views]
    return views


def baselines(views, options):
    """Final boxes (x1, y1, x2, y2, score) per image for each option."""
    return {name: [option_boxes(v, threshold, rotated)[:, :5] for v in views] for name, (threshold, rotated) in options.items()}


def raw(path):
    data = np.load(path)
    return [str(n) for n in data['names']], data['detections']


def tracks(paths):
    """Image lists and baseline boxes for the three tracks, from the cached detector outputs."""
    out = {}
    polar = np.load(paths['polar_current'])
    images = [str(n) for n in polar['images']]
    boxes = baselines(person_views(polar['detections'], len(images), True), CURRENT)
    for seed in SEEDS:
        tuned = np.load(paths['polar_tuned'].format(seed=seed))
        if [str(n) for n in tuned['images']] != images:
            raise ValueError('POLAR image order differs between detectors')
        boxes |= {f'FT10_seed{seed}': baselines(person_views(tuned['detections'], len(images), False), {'x': TUNED})['x']}
    out['polar_test'] = ([{'image': n} for n in images], boxes)
    for track, name in (('efpds_test', 'efpds'), ('aider', 'aider')):
        images, detections = raw(paths['raw']/f'{name}-current.npz')
        boxes = baselines(person_views(detections, len(images), True), CURRENT)
        for seed in SEEDS:
            names, detections = raw(paths['raw']/f'{name}-ft-seed{seed}.npz')
            if names != images:
                raise ValueError(f'{track}: image order differs between detectors')
            boxes |= {f'FT10_seed{seed}': baselines(person_views(detections, len(images), False), {'x': TUNED})['x']}
        rows = [{'image': n, 'split_group': n.split('/')[0]} if track == 'efpds_test' else {'image': n, 'scene': n.split('/')[-2]} for n in images]
        out[track] = (rows, boxes)
    return out


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(',', ':'))+'\n')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_no_third_party(folder):
    """Only identifiers and our own boxes: no label field, no image file."""
    for path in folder.rglob('*'):
        if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.txt', '.zip'}:
            raise ValueError(f'third-party file type in release: {path}')
        kind = path.parent.parent.name if path.parent.parent.name == 'baselines' else path.parent.name
        if path.suffix == '.jsonl' and kind in ALLOWED_KEYS:
            for line in path.read_text().splitlines():
                extra = set(json.loads(line))-ALLOWED_KEYS[kind]
                if extra:
                    raise ValueError(f'{path}: unexpected fields {extra}')


def close(a, b, tolerance=1e-12):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k], tolerance) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a)-float(b)) <= tolerance
    return a == b


def check(name, expected, got, checks):
    checks.append({'check': name, 'study': expected, 'benchmark': got, 'equal': bool(close(expected, got))})


def reproduce(results, bench, images, boxes, truth):
    """Compare every baseline score with the value the study reported."""
    checks = []
    study = json.loads((ROOT/'research'/'external-validation'/'fpds-test-options.json').read_text())['detection']
    measures = ['fallen_recall', 'not_fallen_recall', 'unmatched_boxes_per_image', 'boxes_on_images_without_people', 'fallen_recall_by_split']
    for option in CURRENT:
        for m in measures:
            check(f'efpds_test {option} {m}', study[option][m], results['efpds_test'][option][m], checks)
    folder = ROOT/'research'/'lying-detector'/'test'
    for seed in SEEDS:
        seeded = json.loads((folder/f'seed{seed}-fpds.json').read_text())['detection'][TUNED_OPTION]
        for m in measures:
            check(f'efpds_test FT10_seed{seed} {m}', seeded[m], results['efpds_test'][f'FT10_seed{seed}'][m], checks)
        polar = json.loads((folder/f'seed{seed}-polar.json').read_text())['options'][TUNED_OPTION]
        check(f'polar_test FT10_seed{seed} recall', polar['recall'], results['polar_test'][f'FT10_seed{seed}']['recall'], checks)
        check(f'polar_test FT10_seed{seed} unmatched', polar['unmatched_per_image'], results['polar_test'][f'FT10_seed{seed}']['unmatched_boxes_per_image'], checks)
        aider = json.loads((folder/f'seed{seed}-aider.json').read_text())
        check(f'aider FT10_seed{seed} all_scenes', aider['all_scenes'][TUNED_OPTION],
              {k: v for k, v in results['aider'][f'FT10_seed{seed}']['all_scenes'].items() if k != 'images'}, checks)
    polar = json.loads((folder/'current-polar.json').read_text())['options']
    aider = json.loads((folder/'current-aider.json').read_text())
    for option in ('U40', 'R30'):
        check(f'polar_test {option} recall', polar[option]['recall'], results['polar_test'][option]['recall'], checks)
        check(f'polar_test {option} unmatched', polar[option]['unmatched_per_image'], results['polar_test'][option]['unmatched_boxes_per_image'], checks)
        check(f'aider {option} all_scenes', aider['all_scenes'][option], {k: v for k, v in results['aider'][option]['all_scenes'].items() if k != 'images'}, checks)
        for scene, values in aider['by_scene'].items():
            check(f'aider {option} {scene}', values[option], {k: v for k, v in results['aider'][option]['by_scene'][scene].items() if k != 'images'}, checks)
    comparison = json.loads((folder/'comparison.json').read_text())['recall']
    tuned = [f'FT10_seed{s}' for s in SEEDS]
    for track, key in (('efpds_test', 'fpds'), ('polar_test', 'polar')):
        for base in ('U40', 'R30'):
            got = bench.compare(track, images[track], [boxes[track][base]], [boxes[track][t] for t in tuned], truth[track])
            for group, value in got.items():
                check(f'{track} FT10 - {base} {group}', comparison[key][group][f'fine_tuned - {base}'], value, checks)
    return checks


def card_values(results):
    """The baseline table that goes into the dataset card."""
    def mean(track, path):
        values = []
        for s in SEEDS:
            value = results[track][f'FT10_seed{s}']
            for k in path:
                value = value[k]
            values.append(value)
        return float(np.mean(values))
    rows = {}
    for name in ['U40', 'U15', 'R30', 'R25', 'FT10']:
        get = (lambda t, *p: mean(t, p)) if name == 'FT10' else (lambda t, *p, n=name: _dig(results[t][n], p))
        rows[name] = {'efpds_fallen_recall': get('efpds_test', 'fallen_recall'), 'efpds_not_fallen_recall': get('efpds_test', 'not_fallen_recall'),
                      'efpds_unmatched_per_image': get('efpds_test', 'unmatched_boxes_per_image'),
                      'polar_lying_recall': get('polar_test', 'recall', 'lying'), 'polar_unmatched_per_image': get('polar_test', 'unmatched_boxes_per_image'),
                      'aider_boxes_per_image': get('aider', 'all_scenes', 'boxes_per_image'),
                      'aider_fire_boxes_per_image': get('aider', 'by_scene', 'fire', 'boxes_per_image')}
    return rows


def _dig(value, path):
    for k in path:
        value = value[k]
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--polar-current', type=Path, default=ROOT/'runs'/'detection'/'test.npz')
    p.add_argument('--polar-tuned', default=str(ROOT/'runs'/'detector'/'head-polar-fpds-seed{seed}'/'test.npz'))
    p.add_argument('--raw', type=Path, default=ROOT/'runs'/'bench-raw')
    p.add_argument('--efpds', type=Path, default=ROOT/'public-data'/'fpds'/'test')
    p.add_argument('--polar', type=Path, default=ROOT/'public-data'/'polar'/'POLAR.zip')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    bench = evaluator()
    built = tracks({'polar_current': a.polar_current, 'polar_tuned': a.polar_tuned, 'raw': a.raw})
    for track, (rows, boxes) in built.items():
        write_jsonl(a.out/'splits'/f'{track}.jsonl', rows)
        for name, per_image in boxes.items():
            write_jsonl(a.out/'baselines'/track/f'{name}.jsonl',
                        [{'image': r['image'], 'boxes': b.astype(np.float32).tolist()} for r, b in zip(rows, per_image)])
    images = {t: bench.track_images(t, a.out) for t in bench.TRACKS}
    truth = {'efpds_test': bench.efpds_truth(a.efpds, images['efpds_test']), 'polar_test': bench.polar_truth(a.polar, images['polar_test'])}
    reference = np.load(a.polar_current)['truth']
    mine = np.stack([np.r_[truth['polar_test'][r['image']][0][0], truth['polar_test'][r['image']][1][0]] for r in images['polar_test']])
    if not np.array_equal(mine, reference[:, :5]):
        raise ValueError('POLAR ground truth read by the evaluator differs from the study')
    for name in ('README.md', 'sentinel_bench.py'):
        shutil.copy2(SOURCE/name, a.out/name)
    shutil.copy2(SOURCE.parent/'LICENSE-DATA.md', a.out/'LICENSE.md')
    versions = {k: metadata.version(k) for k in ('yolo-mlx', 'mlx', 'numpy')}
    (a.out/'manifest.json').write_text(json.dumps({
        'name': 'SENTINEL-Bench', 'version': bench.VERSION, 'built': date.today().isoformat(),
        'tracks': {t: {'images': len(images[t]), 'baselines': sorted(built[t][1])} for t in bench.TRACKS},
        'truth_sha256': {t: bench.truth_digest(truth[t], images[t]) for t in truth},
        'baselines': {**{n: {'detector': 'YOLO26n, COCO weights', 'threshold': th, 'views': [0, 90, 270] if rot else [0],
                             'merge': 'NMS at IoU 0.5' if rot else None} for n, (th, rot) in CURRENT.items()},
                      **{f'FT10_seed{s}': {'detector': 'YOLO26n with the Detect module fine-tuned on POLAR and E-FPDS train', 'seed': s,
                                           'threshold': TUNED[0], 'views': [0], 'merge': None} for s in SEEDS}},
        'software': versions, 'paper': PAPER,
        'sources': {'efpds_test': 'E-FPDS test split, https://gram.web.uah.es/data/datasets/fpds/index.html (no license stated; not redistributed)',
                    'polar_test': 'POLAR test annotations, doi:10.17632/hvnsh7rwz7.1 (CC BY 4.0; not redistributed)',
                    'aider': 'AIDER, doi:10.5281/zenodo.3888300 (CC BY 4.0; not redistributed)'}}, indent=2))
    results = bench.score_baselines({'efpds_test': a.efpds, 'polar_test': a.polar}, a.out)
    (a.out/'results').mkdir()
    (a.out/'results'/'baselines.json').write_text(json.dumps(results, indent=2))
    (a.out/'results'/'card-table.json').write_text(json.dumps(card_values(results), indent=2))
    assert_no_third_party(a.out)
    files = sorted(p for p in a.out.rglob('*') if p.is_file() and p.name != 'checksums.sha256')
    (a.out/'checksums.sha256').write_text(''.join(f'{sha256(f)}  {f.relative_to(a.out)}\n' for f in files))
    boxes = {t: {n: dict(zip([r['image'] for r in images[t]], v)) for n, v in built[t][1].items()} for t in built}
    boxes = {t: {n: {k: np.asarray(b, np.float32).reshape(-1, 5) for k, b in v.items()} for n, v in boxes[t].items()} for t in boxes}
    checks = reproduce(results, bench, images, boxes, truth)
    failed = [c for c in checks if not c['equal']]
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps({'benchmark_version': bench.VERSION, 'checks': len(checks), 'failed': len(failed),
                                    'note': 'Each baseline score recomputed by the shipped evaluator, against the value the study reported.',
                                    'details': checks}, indent=2))
    print(f'{len(checks)} checks, {len(failed)} failed')
    for c in failed:
        print('FAILED', c['check'], c['study'], c['benchmark'])
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
