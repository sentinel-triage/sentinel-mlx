"""Why the pose model misses people the default detector finds on E-FPDS. Post hoc: it selects nothing."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'keypoints'), str(ROOT/'training'/'external_validation')]
from evaluate_keypoints_fpds import load_people, match_frames
from posture_head import box_iou

THRESHOLD, LOW = .40, .25


def miss_reason(box, frame):
    """Why one missed person has no box at 0.40 reaching IoU 0.5."""
    if len(frame) == 0:
        return 'no_box_in_frame'
    overlaps = box_iou(box, frame[:, :4])
    strong = frame[:, 4] >= THRESHOLD
    if strong.any() and overlaps[strong].max() >= .5:
        return 'best_box_taken_by_another_person'
    if overlaps.max() >= .5:
        return 'box_scored_below_0.40'
    return 'box_overlaps_0.1_to_0.5' if overlaps.max() >= .1 else 'nothing_near'


def main():
    p = argparse.ArgumentParser(); p.add_argument('--cache', type=Path, required=True); p.add_argument('--fpds', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    cache = np.load(a.cache)
    frames, rows, labels, people = load_people(cache, a.fpds)
    reference = np.load(a.reference)
    found, *_ = match_frames(rows, labels, THRESHOLD)
    u40, fallen, splits, images = reference['found_U40'], people['fallen'], people['splits'], people['images']
    boxes = np.concatenate([b for b in labels if len(b)])
    heights = (boxes[:, 3]-boxes[:, 1])/cache['sizes'][images, 1]
    frame_of = [rows[i] for i in images]
    report = {'threshold': THRESHOLD, 'groups': {}}
    for group, mask in (('fallen', fallen), ('not_fallen', ~fallen)):
        lost, gained = mask & u40 & ~found, mask & ~u40 & found
        reasons = {}
        for index in np.flatnonzero(mask & ~found):
            reason = miss_reason(boxes[index], frame_of[index])
            reasons[reason] = reasons.get(reason, 0)+1
        report['groups'][group] = {
            'people': int(mask.sum()), 'pose_recall': float(found[mask].mean()), 'U40_recall': float(u40[mask].mean()),
            'found_by_U40_only': int(lost.sum()), 'found_by_pose_only': int(gained.sum()), 'pose_miss_reasons': reasons,
            'median_relative_height': {'pose_found': float(np.median(heights[mask & found])), 'pose_missed': float(np.median(heights[mask & ~found])),
                                       'found_by_U40_only': float(np.median(heights[lost])) if lost.any() else None},
            'by_split': {s: {'people': int((mask & (splits == s)).sum()), 'pose': float(found[mask & (splits == s)].mean()), 'U40': float(u40[mask & (splits == s)].mean())}
                         for s in sorted(set(splits[mask]))}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    lost_people = np.flatnonzero(~fallen & u40 & ~found)
    picks = lost_people[np.linspace(0, len(lost_people)-1, 12).astype(int)]
    print('SAMPLE', [(str(people['names'][i]), np.round(boxes[i]).astype(int).tolist()) for i in picks])


if __name__ == '__main__': main()
