"""Score detection options on cached detections; on validation, freeze the choice."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from posture_head import box_iou, nms

PERSON_CLASS = 0
LYING = 0
OPTIONS = {'U40': (.40, False), 'U30': (.30, False), 'U25': (.25, False), 'U20': (.20, False), 'U15': (.15, False),
           'U10': (.10, False), 'R40': (.40, True), 'R30': (.30, True), 'R25': (.25, True)}
BASELINE = 'U40'
MAX_ADDED_UNMATCHED = .20
MAX_OTHER_RECALL_LOSS = .005
TIE = .01


def option_boxes(views, threshold, rotated):
    """views maps a rotation to its person rows (N, 6) in upright coordinates."""
    rows = [r[r[:, 4] >= threshold] for degrees, r in views.items() if rotated or degrees == 0]
    rows = np.concatenate(rows) if rows else np.empty((0, 6))
    return nms(rows) if rotated and len(rows) else rows


def outcome(box, rows):
    overlaps = box_iou(box, rows[:, :4]) if len(rows) else np.empty(0)
    return bool((overlaps >= .5).any()), int((overlaps < .5).sum())


def extra_boxes(box, rows):
    """Whether a found person also has a second box, and how many unmatched boxes lie elsewhere."""
    if len(rows) == 0:
        return False, 0
    overlaps = box_iou(box, rows[:, :4])
    x1, y1 = np.maximum(box[0], rows[:, 0]), np.maximum(box[1], rows[:, 1])
    x2, y2 = np.minimum(box[2], rows[:, 2]), np.minimum(box[3], rows[:, 3])
    inside = np.maximum(x2-x1, 0)*np.maximum(y2-y1, 0)/np.maximum((rows[:, 2]-rows[:, 0])*(rows[:, 3]-rows[:, 1]), 1e-6)
    on_person = (overlaps >= .5) | (inside >= .5)
    return bool((overlaps >= .5).any() and on_person.sum() >= 2), int((~on_person).sum())


def split_views(detections, count):
    """Per image: {rotation: person rows} and upright rows of every class."""
    views = [{0: np.empty((0, 6)), 90: np.empty((0, 6)), 270: np.empty((0, 6))} for _ in range(count)]
    upright = [np.empty((0, 6)) for _ in range(count)]
    order = np.argsort(detections[:, 0], kind='stable')
    detections = detections[order]
    for image in np.unique(detections[:, 0]).astype(int):
        low, high = np.searchsorted(detections[:, 0], [image, image+1])
        rows = detections[low:high]
        for degrees in views[image]:
            chosen = rows[rows[:, 1] == degrees][:, 2:]
            views[image][degrees] = chosen[chosen[:, 5] == PERSON_CLASS]
            if degrees == 0:
                upright[image] = chosen
    return views, upright


def miss_reason(box, upright, threshold):
    """Why the current demo misses a person, using the upright view only."""
    person = upright[upright[:, 5] == PERSON_CLASS]
    overlaps = box_iou(box, person[:, :4]) if len(person) else np.empty(0)
    if ((overlaps >= .5) & (person[:, 4] >= threshold)).any():
        return 'found', None
    if (overlaps >= .5).any():
        return 'low_confidence', None
    other = upright[upright[:, 5] != PERSON_CLASS]
    others = box_iou(box, other[:, :4]) if len(other) else np.empty(0)
    if (others >= .5).any():
        return 'other_class_box', int(other[others.argmax(), 5])
    if (overlaps >= .1).any():
        return 'poor_box', None
    return 'nothing', None


def select(options, classes, baseline=BASELINE):
    """The frozen rule from the README. options maps a name to its scores."""
    reference, passing = options[baseline], {}
    for name, scores in options.items():
        added = scores['unmatched_per_image']-reference['unmatched_per_image']
        loss = max(reference['recall'][c]-scores['recall'][c] for c in classes if c != classes[LYING])
        if added <= MAX_ADDED_UNMATCHED and loss <= MAX_OTHER_RECALL_LOSS:
            passing[name] = scores
    best = max(s['recall'][classes[LYING]] for s in passing.values())
    tied = [n for n, s in passing.items() if best-s['recall'][classes[LYING]] <= TIE]
    return min(tied, key=lambda n: (options[n]['passes'], -options[n]['threshold'])), sorted(passing)


def save_outcomes(path, names, images, groups, found):
    """Per-person found flags for each option, so two detectors can be compared person by person."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, names=np.asarray(names), images=np.asarray(images), groups=np.asarray(groups),
                        **{f'found_{option}': np.asarray(hit, dtype=bool) for option, hit in found.items()})


def main():
    p = argparse.ArgumentParser(); p.add_argument('--detections', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--select', type=Path)
    p.add_argument('--dump', type=Path, help='save per-person outcomes')
    p.add_argument('--options', nargs='+', default=list(OPTIONS)); a = p.parse_args()
    data = np.load(a.detections)
    truth, classes = data['truth'], [str(c) for c in data['classes']]
    target = truth[:, 4].astype(int)
    views, upright = split_views(data['detections'], len(truth))
    reasons = {c: Counter() for c in classes}; other_classes = Counter()
    for i, row in enumerate(truth):
        reason, category = miss_reason(row[:4], upright[i], OPTIONS[BASELINE][0])
        reasons[classes[target[i]]][reason] += 1
        if category is not None and target[i] == LYING:
            other_classes[category] += 1
    found, unmatched, options = {}, {}, {}
    for name in dict.fromkeys([BASELINE, *a.options]):
        threshold, rotated = OPTIONS[name]
        kept = [option_boxes(views[i], threshold, rotated) for i in range(len(truth))]
        results = [outcome(row[:4], kept[i]) for i, row in enumerate(truth)]
        extras = [extra_boxes(row[:4], kept[i]) for i, row in enumerate(truth)]
        found[name] = np.array([r[0] for r in results]); unmatched[name] = np.array([r[1] for r in results])
        doubled = np.array([e[0] for e in extras])
        options[name] = {'threshold': threshold, 'passes': 3 if rotated else 1, 'recall_overall': float(found[name].mean()),
                         'recall': {c: float(found[name][target == k].mean()) for k, c in enumerate(classes)},
                         'unmatched_per_image': float(unmatched[name].mean()),
                         'boxes_per_image': float(np.mean([len(k) for k in kept])),
                         'unmatched_elsewhere_per_image': float(np.mean([e[1] for e in extras])),
                         'annotated_person_with_second_box': float(doubled.mean()),
                         'annotated_person_with_second_box_by_class': {c: float(doubled[target == k].mean()) for k, c in enumerate(classes)}}
    if a.dump:
        save_outcomes(a.dump, data['images'], np.arange(len(target)), np.array(classes)[target], found)
    rng = np.random.default_rng(2026)
    lying = np.flatnonzero(target == LYING)
    samples = [rng.choice(lying, len(lying)) for _ in range(2000)]
    for name, scores in options.items():
        gains = [found[name][s].mean()-found[BASELINE][s].mean() for s in samples]
        scores['lying_recall_gain'] = scores['recall'][classes[LYING]]-options[BASELINE]['recall'][classes[LYING]]
        scores['lying_recall_gain_95_interval'] = np.quantile(gains, [.025, .975]).tolist()
    report = {'split': str(data['split']), 'images': len(truth), 'people': {c: int((target == k).sum()) for k, c in enumerate(classes)},
              'miss_reason_at_demo_threshold': {c: dict(v) for c, v in reasons.items()},
              'lying_other_class_coco_ids': other_classes.most_common(8), 'options': options,
              'note': 'POLAR annotates one person per image, so unmatched boxes include real people: an upper bound on false positives. Stock photographs; no person-free scenes.'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    if a.select:
        chosen, passing = select(options, classes)
        a.select.parent.mkdir(parents=True, exist_ok=True)
        a.select.write_text(json.dumps({'status': 'frozen before test', 'selected': chosen, 'passing_gates': passing,
            'rule': 'highest lying recall with at most 0.20 added unmatched boxes per image and at most 0.5 points recall loss in any other class, against U40; within 1 point prefer fewer passes, then the higher threshold',
            'validation': report}, indent=2))
        print('selected', chosen, 'passing', passing)
    for name, s in options.items():
        print(f"{name} passes={s['passes']} overall={100*s['recall_overall']:.1f} " + ' '.join(f"{c}={100*v:.1f}" for c, v in s['recall'].items())
              + f" unmatched/img={s['unmatched_per_image']:.3f} gain={100*s['lying_recall_gain']:.1f} {[round(100*v, 1) for v in s['lying_recall_gain_95_interval']]}")
    print(json.dumps(report['miss_reason_at_demo_threshold']))
    print('lying other-class boxes, COCO ids:', report['lying_other_class_coco_ids'])


if __name__ == '__main__': main()
