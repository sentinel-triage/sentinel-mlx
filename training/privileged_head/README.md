# Keypoint teacher for the posture head

The paper blueprint proposes "privileged learning": a pose model that sees keypoints
gives the single-pass posture head soft targets during training, and is removed at
deployment. This tests that idea with a teacher this repository already has, the
four-class keypoint MLP of [`training/keypoints/`](../keypoints/README.md). The
blueprint names HRNet-W32 and a keypoint rule as the teacher; neither is used here. It
is research on POLAR's proxy labels, not clinical triage.

## Protocol, fixed before any result of this work

**Question.** Does training the posture head with soft targets from a keypoint
classifier improve it, on POLAR and on people on the floor in E-FPDS?

**Student.** The selected head, `multiscale_geometry`, with the recipe of
[`training/posture_head/`](../posture_head/README.md) unchanged: same cached features,
optimizer, label smoothing, 30 epochs, seeds 42–46, and best epoch by validation macro F1.
The teacher is not used after training, so the head's size and speed do not change.

**Teacher.** The four-class keypoint MLP on YOLO26n-pose keypoints, 52 features, the
mean probability of five MLP seeds (42–46). Pose boxes at τ = 0.25 are matched to the
annotated person at IoU ≥ 0.5. Soft targets for training people are out of fold: five
stratified folds over the training people the pose model found (seed 20261016), each
fold predicted by MLPs fitted on the other four. People the pose model missed get no
soft target. Horizontally flipped copies use the same target. For reference only, the
teacher fitted on all found training people is scored on validation. Nothing is
chosen from that score.

**Loss.** The existing cross-entropy, plus α·T²·KL(teacher ‖ student), both at
temperature T, averaged over the batch with zero for people without a target. The
teacher at temperature T is its probabilities raised to 1/T and renormalised.

**Variants, validation only.** α ∈ {0.5, 1} and T ∈ {1, 3}, four variants, each with
seeds 42–46. α = 0 is the existing head. It is retrained through the same code and
must reproduce the existing validation scores, to show nothing else changed.

**Selection.** The variant with the highest mean validation macro F1 over the five
seeds. It is frozen in `research/privileged-head/selection.json`, with the SHA-256 of
this file, before test is opened.

**Test, opened once, whatever the validation result.** The selected variant against
the existing head, seeds 42–46 each:

1. POLAR test, annotated boxes, 1,200 people, four classes: macro F1, the primary
   measure, and F1 per class.
2. POLAR test, boxes from YOLO26n at 0.40 matched at IoU ≥ 0.5, misses as errors.
3. E-FPDS test, fallen versus not fallen with lying counted as fallen: F1 on annotated
   boxes and on boxes from YOLO26n at 0.40.

Differences are the mean over seeds of the selected variant minus the mean of the
existing head, with a paired bootstrap over images: 2,000 resamples, seed 2026, the
same resamples for both, seeds held fixed. E-FPDS test has been used before, so no
choice is made from it. E-FPDS validation only rehearses the code.

**What this changes.** No default. The demo keeps the existing head.

## Reproduce

This section was added after the choice was frozen. The protocol as it stood then is
`research/privileged-head/protocol-at-freeze.md`, whose SHA-256 is in `selection.json`.

Run from the repository root, after the steps in `training/posture_head/` and
`training/keypoints/` that produce the cached features (`public-data/polar-v1-head`),
the existing heads (`runs/head/multiscale_geometry-seed*`) and the pose cache.

```bash
python training/privileged_head/teacher_targets.py --pose-cache runs/keypoints/pose-polar.npz --polar-data public-data/polar-v1 --out runs/privileged-head/teacher-targets.npz --report research/privileged-head/teacher.json
for s in 42 43 44 45 46; do python training/posture_head/train_head.py --features public-data/polar-v1-head --variant multiscale_geometry --seed $s --out runs/privileged-head/a0-seed$s; done
# then, for each variant (a0.5-t1 0.5 1, a0.5-t3 0.5 3, a1-t1 1 1, a1-t3 1 3) and seed:
python training/posture_head/train_head.py --features public-data/polar-v1-head --variant multiscale_geometry --seed 42 --teacher runs/privileged-head/teacher-targets.npz --alpha 0.5 --temperature 1 --out runs/privileged-head/a0.5-t1-seed42
python training/privileged_head/select_variant.py --runs runs/privileged-head --existing runs/head --protocol training/privileged_head/README.md --out research/privileged-head/selection.json
```

Then, for the selected variant (`a0.5-t1`), `TEACHER` its five run folders, `EXISTING`
the five existing heads and `CROPS` the five crop runs (`runs/posture-v1`, `runs/posture-v1-seed43` to `46`):

```bash
python training/posture_head/evaluate_head.py --features public-data/polar-v1-head --data public-data/polar-v1 --checkpoint runs/privileged-head/a0.5-t1-seed42/best.safetensors --split test --out runs/privileged-head/a0.5-t1-seed42/test.json
python training/posture_head/evaluate_detected.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --split test --heads $TEACHER --crops $CROPS --dump runs/privileged-head/polar-detected-teacher.npz --out runs/privileged-head/polar-detected-teacher.json
python training/external_validation/evaluate_fpds.py --data public-data/fpds/test --weights models/yolo26n.npz --options U40 --heads $TEACHER --crops $CROPS --dump-posture runs/privileged-head/fpds-test-teacher.npz --out runs/privileged-head/fpds-test-teacher.json
python training/privileged_head/compare.py --split test --teacher-runs $TEACHER --existing-runs $EXISTING --polar-detected runs/privileged-head/polar-detected-teacher.npz runs/privileged-head/polar-detected-existing.npz --fpds runs/privileged-head/fpds-test-teacher.npz runs/privileged-head/fpds-test-existing.npz --selection research/privileged-head/selection.json --out research/privileged-head/test.json
```

The `existing` dumps come from the same two evaluation commands with `--heads $EXISTING`.
The validation rehearsal used `--split val` and E-FPDS `valid`.

Results: [`docs/PRIVILEGED_HEAD_RESULT_EN.md`](../../docs/PRIVILEGED_HEAD_RESULT_EN.md).
