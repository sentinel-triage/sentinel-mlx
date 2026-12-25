# Finding lying people

YOLO26n at the demo threshold finds 80.0% of annotated lying people against 97.7% of
standing people ([posture head report](../../docs/POSTURE_HEAD_RESULT_EN.md)). A posture
head cannot classify a person who was never detected. This work asks why they are missed,
and whether options that need no training recover them.

## Protocol, fixed before any result of this work was seen

**Data.** Every deduplicated POLAR image in the split, not only the capped crop manifest:
about 7,000 images and 690 lying people in each of validation and test. POLAR annotates one
person per image. Train is untouched.

**Found** means a person-class box at the option's threshold with IoU ≥ 0.5 to the annotated
person. **Unmatched** means any other person-class box. Since other people in an image are not
annotated, unmatched counts real people too, so it is an upper bound on false positives.

**Options:**

| Name | Detection passes | Boxes |
|---|---:|---|
| `U40` (current demo) | 1 | upright, threshold 0.40 |
| `U30`, `U25`, `U20`, `U15`, `U10` | 1 | upright, lower threshold |
| `R40`, `R30`, `R25` | 3 | upright plus the frame rotated 90° and 270°, same threshold, merged with NMS at IoU 0.5 |

Rotation is tested because a lying person, turned 90°, looks like the upright people that
dominate COCO. Heads keep reading upright neck features, so posture stays on one pass.

**Selection, on validation only.** Highest lying recall among options that pass both gates:

1. At most 0.20 added unmatched boxes per image, compared with `U40`.
2. No other class loses more than 0.5 points of recall, compared with `U40`.

Options within 1 point of the best are tied: prefer fewer passes, then the higher threshold.
These are engineering gates, not clinical thresholds. The choice is recorded in
`research/lying-detection/selection.json` before test is opened, and only the selected option
and `U40` are scored on test.

**Afterwards.** The selected option is judged end to end: does the posture head label the
recovered people correctly? Recall alone does not settle that.

**After the freeze.** Inspecting sampled boxes showed many were partial boxes on the same
person, which the unmatched count cannot separate. Second-box and boxes-elsewhere figures were
added to the report. They select nothing.

Results: [`docs/LYING_DETECTION_RESULT_EN.md`](../../docs/LYING_DETECTION_RESULT_EN.md).

## Reproduce

Run from the repository root, after `training/posture/prepare.py`. Train heads and crop models
as described in [`training/posture_head/README.md`](../posture_head/README.md) first.

```bash
python training/lying_detection/collect_detections.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --split val --out runs/detection/val.npz
python training/lying_detection/score_options.py --detections runs/detection/val.npz --out runs/detection/val.json --select runs/detection/selection.json
python training/lying_detection/collect_detections.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --split test --out runs/detection/test.npz
python training/lying_detection/score_options.py --detections runs/detection/test.npz --out runs/detection/test.json --options U40 R30
python training/posture_head/evaluate_detected.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --split test --conf .30 --rotated --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out runs/detection/detected-test-R30.json
```

Live demo with the selected option:

```bash
python webcam_demo.py --posture-head runs/head/multiscale_geometry-seed42/best.safetensors --rotated-detection
```
