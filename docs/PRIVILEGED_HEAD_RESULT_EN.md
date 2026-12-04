# A keypoint teacher for the posture head — results

Date: 12 November 2026. Research baseline, not deployment approval and not clinical triage.

## Summary

The paper blueprint proposes "privileged learning": a model that sees body keypoints
gives the single-pass posture head soft targets during training, and is removed at
deployment. This tests that with the teacher this repository already has, the
four-class keypoint MLP on YOLO26n-pose keypoints. The [protocol](../training/privileged_head/README.md)
was fixed before any result, the variant was frozen on validation, and test was opened once.

- **With this teacher, the head does not improve.** On the primary measure, POLAR test
  with annotated boxes, macro F1 went from 82.67% to 82.92%: +0.25 points, 95% interval
  −0.66 to 1.15.
- **More teacher was worse on validation.** The lightest variant (α = 0.5, T = 1) came
  closest to the existing head (85.24% against 85.45%). The heaviest (α = 1, T = 3)
  reached 83.90%.
- **The teacher is weaker than the student.** It reached 79.5% macro F1 on validation,
  counting the 42 people the pose model missed as errors, and 81.4% on the others. The
  head reaches 85.5%. A teacher that knows less has little to teach.
- **One secondary measure moved.** On POLAR test with boxes from YOLO26n at 0.40, macro F1
  rose from 79.20% to 80.22%: +1.01, interval 0.08 to 1.97. Four test comparisons were
  made without correction, and this interval barely excludes zero, so this is weak
  evidence.
- **Nothing changed on people on the floor.** On E-FPDS test, fallen F1 moved by −0.53
  on annotated boxes (−1.33 to 0.22) and −0.15 on detector boxes (−0.81 to 0.49). On
  E-FPDS validation, used only to rehearse the code, it was 1.4 to 2.0 points lower.

The demo keeps the existing head. The blueprint's HRNet-W32 teacher was not tried. A
stronger pose model might teach more, but this one does not.

## Teacher

| | |
|---|---|
| Model | Four-class MLP on 52 keypoint features from YOLO26n-pose, mean of seeds 42–46 |
| Boxes | Pose boxes at τ = 0.25, matched to the annotated person at IoU ≥ 0.5 |
| Training people with a target | 4,603 of 4,800 (lying 1,089, sitting 1,162, standing 1,180, other 1,172) |
| Out-of-fold macro F1 on those people | 80.1% |
| Mean probability it gives the true class | 0.715 |
| Validation, reference only | 958 of 1,000 found; 79.5% macro F1 with misses as errors |

Targets for training people are out of fold, so each person's target comes from models
that never saw them. People the pose model missed were trained on their label only.

## Validation and the frozen choice

Loss: the existing cross-entropy plus α·T²·KL(teacher ‖ student) at temperature T.
Five seeds each, best epoch by validation macro F1.

| Variant | Validation macro F1 |
|---|---:|
| Existing head, α = 0 | 85.45% ± 0.32 |
| **α = 0.5, T = 1, selected** | **85.24% ± 0.55** |
| α = 0.5, T = 3 | 84.76% ± 0.35 |
| α = 1, T = 1 | 84.96% ± 0.63 |
| α = 1, T = 3 | 83.90% ± 0.64 |

Retrained with α = 0 through the new code, all five seeds reproduced the existing
head's weights bit for bit. The choice is frozen in `research/privileged-head/selection.json`
with the SHA-256 of the protocol, whose text at that moment is kept in
`research/privileged-head/protocol-at-freeze.md`.

## Test

Mean of five seeds per model. Differences use a paired bootstrap over images, 2,000
resamples, seeds held fixed.

| Measure | Existing head | With teacher | Difference |
|---|---:|---:|---:|
| POLAR, annotated boxes, macro F1 (primary) | 82.67% | 82.92% | +0.25 (−0.66 to 1.15) |
| POLAR, boxes at 0.40, macro F1, misses as errors | 79.20% | 80.22% | +1.01 (0.08 to 1.97) |
| E-FPDS, annotated boxes, fallen F1 | 89.58% | 89.05% | −0.53 (−1.33 to 0.22) |
| E-FPDS, boxes at 0.40, fallen F1 | 66.97% | 66.82% | −0.15 (−0.81 to 0.49) |

POLAR has 1,200 test people, and YOLO26n found 92.9% of them at 0.40. E-FPDS has 1,221
people in 973 frames, 391 of them fallen.

F1 per class on POLAR, existing head → with teacher:

| Boxes | Lying | Sitting | Standing | Other |
|---|---:|---:|---:|---:|
| Annotated | 90.4 → 89.7 | 81.0 → 82.4 | 83.3 → 84.3 | 76.0 → 75.3 |
| Detector at 0.40 | 78.1 → 79.2 | 79.7 → 81.6 | 83.2 → 84.2 | 75.9 → 75.9 |

Lying, the class that matters most for triage, did not improve on annotated boxes.
Why the detector-box gain is larger than the annotated-box gain was not investigated.

## Verification

- `tests/test_privileged_head.py` covers the temperature, the KL term with and without a
  target, out-of-fold teacher targets and the paired comparison.
- α = 0 reproduced the existing head bit for bit on all five seeds.
- The existing head's test scores were recomputed in this work and matched the earlier
  reports exactly: annotated POLAR (82.67%), detector boxes on POLAR, and both E-FPDS
  measures. On E-FPDS detector boxes, the per-person predictions matched too.
- The comparison was rehearsed on POLAR and E-FPDS validation before test was opened.

## Limits

- **One teacher, and a weak one.** The blueprint names HRNet-W32, which was not tried.
  A keypoint rule as teacher was not tried either.
- **Proxy labels.** POLAR's four action classes, not the blueprint's seven classes or
  real casualties.
- **Four test comparisons, no correction**, and E-FPDS frames are correlated, so the
  bootstrap understates uncertainty there.
- **Frozen backbone.** Distillation into a fine-tuned backbone was not tested.

## Reproduction

See [`training/privileged_head/README.md`](../training/privileged_head/README.md).
Evidence is in `research/privileged-head/`.
