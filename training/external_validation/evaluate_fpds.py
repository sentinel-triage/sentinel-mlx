"""Frozen detector options and posture models on E-FPDS. Choices are frozen on validation only."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'),
                str(ROOT/'training'/'external_validation'), str(ROOT/'training'/'lying_detection')]
from evaluate_c2a import Models, greedy_match, recall_gain
from model import aspect_prediction
from posture_head import SinglePassPosture
from score_options import OPTIONS as ALL_OPTIONS, option_boxes, save_outcomes, select
from yolo26mlx import YOLO

LYING = 0
BASELINE = 'U40'
DEFAULT_OPTIONS = ['U40', 'R30']
GROUPS = ['fallen', 'not_fallen']


def labelled_frames(data):
    return [path for path in sorted(Path(data).glob('split*/*.txt')) if path.with_suffix('.png').exists()]


def read_labels(text):
    """E-FPDS lines are 'fall left right top bottom', with fall 1 for fallen and -1 for not fallen."""
    rows = np.array([line.split() for line in text.strip().splitlines()], dtype=np.float32).reshape(-1, 5)
    return rows[:, [1, 3, 2, 4]], rows[:, 0] == 1


def fallen_scores(fallen, predicted):
    """predicted holds class ids, with -1 for a person the detector missed."""
    found = predicted >= 0
    called = predicted == LYING
    hits = int((fallen & called).sum())
    precision, recall = hits/max(int(called.sum()), 1), hits/max(int(fallen.sum()), 1)
    not_fallen_found = ~fallen & found
    return {'fallen_recall': recall, 'lying_precision': precision, 'f1': 2*precision*recall/max(precision+recall, 1e-12),
            'not_fallen_called_lying': float(called[not_fallen_found].mean()) if not_fallen_found.any() else None}


def summarize(fallen, rows):
    each = [fallen_scores(fallen, row) for row in rows]
    return {k: float(np.mean([e[k] for e in each])) for k in each[0]} | {
        'f1_sd': float(np.std([e['f1'] for e in each], ddof=1)) if len(each) > 1 else 0.0}


def paired_f1_difference(fallen, first, second, images, resamples=2000):
    """Mean F1 difference across seeds, with an image bootstrap."""
    def f1(rows, index):
        return np.mean([fallen_scores(fallen[index], row[index])['f1'] for row in rows])
    groups = [np.flatnonzero(images == i) for i in np.unique(images)]
    rng = np.random.default_rng(2026)
    differences = []
    for _ in range(resamples):
        index = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        differences.append(f1(first, index)-f1(second, index))
    everyone = np.arange(len(fallen))
    return {'difference': float(f1(first, everyone)-f1(second, everyone)), 'interval_95': np.quantile(differences, [.025, .975]).tolist()}


def recall_differences(found, images, fallen, options):
    """Every option minus U40 and, when R30 is scored, R30 minus every other option."""
    pairs = [(o, BASELINE) for o in options if o != BASELINE]
    if 'R30' in options:
        pairs += [('R30', o) for o in options if o not in ('R30', BASELINE)]
    return {f'{new} - {base}': {group: recall_gain(found[base].astype(float), found[new].astype(float), images, mask)
                                for group, mask in zip(GROUPS, (fallen, ~fallen))} for new, base in pairs}


def freeze_selection(detection, options):
    """The lying-detection rule, with fallen for lying and not fallen as the other class."""
    scores = {o: {'threshold': ALL_OPTIONS[o][0], 'passes': 3 if ALL_OPTIONS[o][1] else 1,
                  'unmatched_per_image': detection[o]['unmatched_boxes_per_image'],
                  'recall': {'fallen': detection[o]['fallen_recall'], 'not_fallen': detection[o]['not_fallen_recall']}} for o in options}
    chosen, passing = select(scores, GROUPS, BASELINE)
    one_pass, one_pass_passing = select({o: s for o, s in scores.items() if s['passes'] == 1}, GROUPS, BASELINE)
    return {'status': 'frozen on E-FPDS validation before these options were scored on test',
            'selected': chosen, 'passing_gates': passing, 'selected_one_pass': one_pass, 'one_pass_passing_gates': one_pass_passing,
            'test_options': list(dict.fromkeys([*DEFAULT_OPTIONS, chosen, one_pass])),
            'rule': 'highest fallen recall with at most 0.20 added unmatched boxes per image and at most 0.5 points recall loss on not fallen people, '
                    'against U40; within 1 point prefer fewer passes, then the higher threshold. Applied to all options, then to one-pass options only.'}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--heads', type=Path, nargs='+'); p.add_argument('--crops', type=Path, nargs='+')
    p.add_argument('--options', nargs='+', default=DEFAULT_OPTIONS, choices=list(ALL_OPTIONS))
    p.add_argument('--no-posture', action='store_true', help='detection only')
    p.add_argument('--select', type=Path, help='freeze the option choice; validation only')
    p.add_argument('--dump', type=Path, help='save per-person outcomes')
    p.add_argument('--dump-posture', type=Path, help='save per-person class predictions of every model and option')
    p.add_argument('--device', default='mps'); a = p.parse_args()
    if not a.no_posture and not (a.heads and a.crops):
        p.error('--heads and --crops are required unless --no-posture')
    if a.select and (a.data.name != 'valid' or set(a.options) != set(ALL_OPTIONS)):
        p.error('--select needs the validation split and every option')
    options = list(dict.fromkeys([BASELINE, *a.options]))
    low = min(ALL_OPTIONS[o][0] for o in options)
    rotated = any(ALL_OPTIONS[o][1] for o in options)
    everything = sorted(a.data.glob('split*/*.txt'))
    labels = labelled_frames(a.data)
    runner = SinglePassPosture(YOLO(str(a.weights), verbose=False), compiled=False)
    models = None if a.no_posture else Models(runner, a.heads, a.crops, a.device)
    images, fallen, splits, image_splits = [], [], [], []
    annotated = {'head': [], 'crop': [], 'aspect': []}
    detected = {o: {'head': [], 'crop': [], 'aspect': [], 'found': []} for o in options}
    unmatched = {o: [] for o in options}
    empty_images = {o: [] for o in options}
    for index, path in enumerate(labels):
        boxes, is_fallen = read_labels(path.read_text())
        with Image.open(path.with_suffix('.png')) as opened:
            image = opened.convert('RGB')
        boxes = np.clip(boxes, 0, [image.width, image.height, image.width, image.height]).astype(np.float32)
        prepared, original, info = runner.preprocess(image)
        output, features = runner.forward(prepared)
        views = {0: runner.persons(output, original, info, low)}
        if rotated:
            views |= runner.rotated_views(image, low)
        count = len(boxes)
        image_splits.append(path.parent.name)
        for option in options:
            rows = option_boxes(views, *ALL_OPTIONS[option])
            matched = greedy_match(boxes, rows[:, :4])
            unmatched[option].append(len(rows)-int((matched >= 0).sum()))
            if count == 0:
                empty_images[option].append(len(rows))
                continue
            found = matched >= 0
            detected[option]['found'].append(found)
            if models is None:
                continue
            heads, crops = np.full((len(a.heads), count), -1), np.full((len(a.crops), count), -1)
            aspect = np.full(count, -1)
            if found.any():
                chosen = rows[matched[found], :4]
                heads[:, found], crops[:, found] = models.predict(image, chosen, features, original, info)
                aspect[found] = [aspect_prediction(b[2]-b[0], b[3]-b[1]) for b in chosen]
            for name, value in [('head', heads), ('crop', crops), ('aspect', aspect)]:
                detected[option][name].append(value)
        if count == 0:
            continue
        images.append(np.full(count, index)); fallen.append(is_fallen); splits.append(np.full(count, path.parent.name))
        if models is None:
            continue
        heads, crops = models.predict(image, boxes, features, original, info)
        annotated['head'].append(heads); annotated['crop'].append(crops)
        annotated['aspect'].append(np.array([aspect_prediction(b[2]-b[0], b[3]-b[1]) for b in boxes]))
    images, fallen, splits, image_splits = np.concatenate(images), np.concatenate(fallen), np.concatenate(splits), np.array(image_splits)
    report = {'images': len(labels), 'images_without_people': len(labels)-len(np.unique(images)),
              'fallen': int(fallen.sum()), 'not_fallen': int((~fallen).sum()), 'detection': {}, 'posture': {}}
    if len(everything) > len(labels):
        report['labels_without_image'] = len(everything)-len(labels)
    found = {o: np.concatenate(detected[o]['found']) for o in options}
    if a.dump:
        save_outcomes(a.dump, [str(labels[i].relative_to(a.data)) for i in images], images, np.where(fallen, 'fallen', 'not_fallen'), found)
    for option in options:
        hit = found[option]
        report['detection'][option] = {
            'fallen_recall': float(hit[fallen].mean()), 'not_fallen_recall': float(hit[~fallen].mean()),
            'unmatched_boxes_per_image': float(np.mean(unmatched[option])),
            'boxes_on_images_without_people': int(sum(empty_images[option])),
            'fallen_recall_by_split': {s: float(hit[fallen & (splits == s)].mean()) for s in sorted(set(splits[fallen]))},
            'not_fallen_recall_by_split': {s: float(hit[~fallen & (splits == s)].mean()) for s in sorted(set(splits[~fallen]))},
            'unmatched_boxes_per_image_by_split': {s: float(np.mean(np.array(unmatched[option])[image_splits == s])) for s in sorted(set(image_splits))}}
    report['detection']['recall_differences'] = recall_differences(found, images, fallen, options)
    if a.select:
        selection = freeze_selection(report['detection'], options) | {'validation': report['detection']}
        a.select.parent.mkdir(parents=True, exist_ok=True)
        a.select.write_text(json.dumps(selection, indent=2))
    if models is None:
        del report['posture']
        report['note'] = 'Detection only. Frames come from short sequences with few actors, so the image bootstrap understates uncertainty.'
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    head_row, crop_row = np.concatenate(annotated['head'], axis=1), np.concatenate(annotated['crop'], axis=1)
    aspect_row = np.concatenate(annotated['aspect'])[None]
    report['posture']['annotated_boxes'] = {'head': summarize(fallen, head_row), 'crop': summarize(fallen, crop_row), 'aspect_rule': summarize(fallen, aspect_row),
                                            'head_minus_crop_f1': paired_f1_difference(fallen, head_row, crop_row, images),
                                            'head_minus_aspect_f1': paired_f1_difference(fallen, head_row, aspect_row, images)}
    for option in options:
        heads, crops = np.concatenate(detected[option]['head'], axis=1), np.concatenate(detected[option]['crop'], axis=1)
        aspect = np.concatenate(detected[option]['aspect'])[None]
        report['posture'][f'detector_boxes_{option}'] = {'head': summarize(fallen, heads), 'crop': summarize(fallen, crops), 'aspect_rule': summarize(fallen, aspect),
                                                         'head_minus_crop_f1': paired_f1_difference(fallen, heads, crops, images),
                                                         'head_minus_aspect_f1': paired_f1_difference(fallen, heads, aspect, images)}
    if a.dump_posture:
        a.dump_posture.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.dump_posture, names=np.array([str(labels[i].relative_to(a.data)) for i in images]), images=images, fallen=fallen,
                            **{f'found_{o}': found[o] for o in options}, head_annotated=head_row, crop_annotated=crop_row, aspect_annotated=aspect_row,
                            **{f'{m}_{o}': np.concatenate(detected[o][m], axis=-1) for o in options for m in ('head', 'crop', 'aspect')})
    report['note'] = ('Real people, mostly indoors, camera at about 76 cm. Frames come from short sequences with few actors, so the image bootstrap understates uncertainty. '
                      'Not fallen includes people lying on a sofa or bed. Not a disaster setting and not clinical validation.')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
