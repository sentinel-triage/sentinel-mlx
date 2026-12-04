"""The keypoint classifiers on E-FPDS. Lying counts as fallen. Nothing here is tuned."""
import argparse
import json
from pathlib import Path
import sys
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'training'/'keypoints'), str(ROOT/'training'/'external_validation')]
from evaluate_c2a import greedy_match, recall_gain
from evaluate_fpds import labelled_frames, paired_f1_difference, read_labels, summarize
from pose_features import THRESHOLDS, aspect_predictions, features, group_rows, rule_predictions


def load_people(cache, data):
    """Per-person truth in the order evaluate_fpds.py uses, with the pose rows of each frame."""
    frames = labelled_frames(data)
    if [str(path.relative_to(data)) for path in frames] != [str(n) for n in cache['names']]:
        raise ValueError('Cache and frames disagree')
    rows = group_rows(cache['detections'], len(frames))
    people = {'boxes': [], 'names': [], 'images': [], 'fallen': [], 'splits': []}
    labels = []
    for index, (path, size) in enumerate(zip(frames, cache['sizes'])):
        boxes, fallen = read_labels(path.read_text())
        boxes = np.clip(boxes, 0, [*size, *size]).astype(np.float32)
        labels.append(boxes)
        people['names'] += [str(path.relative_to(data))]*len(boxes)
        people['images'] += [index]*len(boxes)
        people['fallen'] += fallen.tolist()
        people['splits'] += [path.parent.name]*len(boxes)
    return frames, rows, labels, {k: np.array(v) for k, v in people.items() if k != 'boxes'}


def match_frames(rows, labels, threshold):
    """Found flag, detection row per person, unmatched boxes per frame, boxes on frames with nobody."""
    found, chosen, unmatched, empty = [], [], [], 0
    for boxes, frame in zip(labels, rows):
        kept = frame[frame[:, 4] >= threshold]
        matched = greedy_match(boxes, kept[:, :4])
        unmatched.append(len(kept)-int((matched >= 0).sum()))
        if len(boxes) == 0:
            empty += len(kept)
            continue
        found.append(matched >= 0)
        chosen.append(kept[matched[matched >= 0]])
    return np.concatenate(found), np.concatenate(chosen), np.array(unmatched, dtype=float), empty


def predictions(models, found, chosen):
    """One row per model seed, -1 for a person the pose model missed."""
    def spread(values):
        out = np.full(len(found), -1)
        out[found] = values
        return out
    x = features(chosen)
    return {'mlp': np.stack([spread(m.predict(x)) for m in models['mlp']]), 'lr': spread(models['lr'].predict(x))[None],
            'rule': spread(rule_predictions(chosen))[None], 'aspect_rule': spread(aspect_predictions(chosen))[None]}


def score_threshold(models, rows, labels, people, threshold, reference):
    found, chosen, unmatched, empty = match_frames(rows, labels, threshold)
    fallen, images, splits = people['fallen'], people['images'], people['splits']
    predicted = predictions(models, found, chosen)
    result = {'detection': {'fallen_recall': float(found[fallen].mean()), 'not_fallen_recall': float(found[~fallen].mean()),
                            'unmatched_boxes_per_image': float(unmatched.mean()), 'boxes_on_images_without_people': empty,
                            'fallen_recall_by_split': {s: float(found[fallen & (splits == s)].mean()) for s in sorted(set(splits[fallen]))}},
              'missed_as_errors': {k: summarize(fallen, v) for k, v in predicted.items()},
              'found_people_only': {k: summarize(fallen[found], v[:, found]) for k, v in predicted.items()},
              'mlp_minus_aspect_f1': paired_f1_difference(fallen, predicted['mlp'], predicted['aspect_rule'], images),
              'mlp_minus_aspect_f1_found_only': paired_f1_difference(fallen[found], predicted['mlp'][:, found], predicted['aspect_rule'][:, found], images[found])}
    if reference is not None:
        result['against_U40'] = {'mlp_minus_head_f1': paired_f1_difference(fallen, predicted['mlp'], reference['head_U40'], images),
                                 'mlp_minus_aspect_f1': paired_f1_difference(fallen, predicted['mlp'], reference['aspect_U40'][None], images),
                                 'pose_minus_U40_recall': {group: recall_gain(reference['found_U40'].astype(float), found.astype(float), images, mask)
                                                           for group, mask in (('fallen', fallen), ('not_fallen', ~fallen))}}
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument('--cache', type=Path, required=True); p.add_argument('--fpds', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, help="evaluate_fpds.py --dump-posture, for paired comparisons with the head")
    a = p.parse_args()
    frames, rows, labels, people = load_people(np.load(a.cache), a.fpds)
    reference = None
    if a.reference:
        reference = dict(np.load(a.reference))
        if not (np.array_equal(reference['names'], people['names']) and np.array_equal(reference['fallen'], people['fallen'])):
            raise ValueError('Reference and frames disagree')
    models = joblib.load(a.models)
    report = {'images': len(frames), 'images_without_people': len(frames)-len(set(people['images'].tolist())), 'fallen': int(people['fallen'].sum()),
              'not_fallen': int((~people['fallen']).sum()),
              'thresholds': {name: score_threshold(models[name], rows, labels, people, value, reference) for name, value in THRESHOLDS.items()},
              'note': 'Fallen means the classifier said lying. Frames come from short sequences with few actors, so the image bootstrap understates uncertainty. '
                      'Not fallen includes people lying on a sofa or bed. Not a disaster setting and not clinical validation.'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
