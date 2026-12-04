# Keypoint classifiers on E-FPDS

In the manuscript's first study, classifiers on YOLO26n-pose keypoints beat the aspect-ratio
rule on POLAR. They were cross-validated inside POLAR's test split and ran nowhere else. This
work runs them on E-FPDS, whose people on the floor are a different kind of image.

## Protocol, fixed before any keypoint result on E-FPDS was seen

Known beforehand: the E-FPDS scores of the head, crop model, aspect rule and fine-tuned
detector, and the POLAR cross-validated scores in the manuscript.

**The original models no longer exist.** They were fitted in cross-validation folds on a cloud
machine and never saved, so they are refitted from the manuscript's recipe, and step 1 checks
that the refit behaves like them.

**Pose model.** `yolo26n-pose.pt`, Ultralytics assets release v8.4.0, SHA-256 `eb3bb826…22a9`.
One pass per image, input 640, CPU, confidence 0.25. All boxes are cached and thresholded
offline at τ ∈ {0.25, 0.40}. The manuscript used Ultralytics 8.4.178 and PyTorch 2.14.1; this
environment has 8.4.153 and 2.14.0. A person is found if a box at τ or above reaches IoU 0.5.

**Features, 52 per person.** The 17 keypoints' x and y offsets from the box centre divided by
the longer box side, the 17 keypoint confidences, and log(height/width).

**Classifiers, no tuning.**

- `mlp`: standardized features, hidden layers 64 and 32, ReLU, alpha 0.001, early stopping, other
  scikit-learn settings at their defaults. Primary model.
- `lr`: standardized features, multinomial logistic regression, L2, C = 1.
- `rule`: torso angle from vertical above 60° is lying, otherwise mean thigh angle (hip to knee,
  both legs) above 50° is sitting, otherwise standing. If any shoulder or hip confidence is
  below 0.3 it falls back to the aspect rule. The manuscript does not say what to do with
  low-confidence knees, so they are used as given. This can only affect sitting and standing.

**Step 1, does the refit behave like the original?** The manuscript's own design: POLAR test,
one-person images labeled lying, sitting or standing, three classes, 5-fold stratified
cross-validation over matched people, seed 20261016, misses counted as errors. Passes if the
MLP's macro F1 at τ = 0.40 falls inside the manuscript's interval, 0.838 to 0.867. If it fails,
stop and report, and do not open E-FPDS test.

**Step 2, fit for use outside POLAR.** The `polar-v1` training manifest, the same 4,800 people
and four classes as the head and crop model (lying, sitting, standing, other). Fitted on the
people the pose model finds at each τ. `mlp` has seeds 42 to 46, as the head and crop model do.
The 1,200 people of the manifest's test set give a held-out POLAR score, misses as errors, which
the first study did not have.

**Step 3, E-FPDS.** Lying counts as fallen. The code is rehearsed on E-FPDS validation and nothing
is chosen from it. E-FPDS test is then scored once.

**Primary measure.** Fallen F1 of the MLP with misses counted as errors at τ = 0.40, the demo's
threshold. τ = 0.25 is reported as the manuscript's permissive setting and is not a selection.

**Comparisons.**

- Against the aspect rule on the same pose boxes: paired image bootstrap, with misses as errors
  and on found people only. This asks whether the first study's claim transfers.
- Against the head on the default detector at 0.40 (`U40`): paired image bootstrap. This needs
  the head's per-person predictions, so `evaluate_fpds.py` is rerun for `U40` and must reproduce
  the earlier report.
- Against rotated views and the fine-tuned detector: quoted from their reports, without intervals.

**Not done.** Pose on rotated views, and any fine-tuning of the pose model. Keypoints do not come
from the fine-tuned detector, which has no pose head.

Results: [`docs/KEYPOINT_FPDS_RESULT_EN.md`](../../docs/KEYPOINT_FPDS_RESULT_EN.md). After the test, `diagnose_misses.py` was added to explain who the pose model misses. It selects nothing.

## Run

From the repository root, Python 3.12 environment of the earlier studies.

```bash
python training/keypoints/collect_pose.py --weights public-data/yolo26n-pose/yolo26n-pose.pt --polar-zip public-data/polar/POLAR.zip --polar-data public-data/polar-v1 --out runs/keypoints/pose-polar.npz
python training/keypoints/fit_keypoints.py --cache runs/keypoints/pose-polar.npz --polar-zip public-data/polar/POLAR.zip --polar-data public-data/polar-v1 --models runs/keypoints/models.joblib --out research/keypoints/polar.json
python training/keypoints/collect_pose.py --weights public-data/yolo26n-pose/yolo26n-pose.pt --fpds public-data/fpds/valid --out runs/keypoints/pose-fpds-valid.npz
python training/keypoints/evaluate_keypoints_fpds.py --cache runs/keypoints/pose-fpds-valid.npz --fpds public-data/fpds/valid --models runs/keypoints/models.joblib --out research/keypoints/fpds-valid.json
python training/external_validation/evaluate_fpds.py --data public-data/fpds/test --weights models/yolo26n.npz --options U40 --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --dump-posture runs/keypoints/reference-fpds-test.npz --out runs/keypoints/reference-fpds-test.json
python training/keypoints/collect_pose.py --weights public-data/yolo26n-pose/yolo26n-pose.pt --fpds public-data/fpds/test --out runs/keypoints/pose-fpds-test.npz
python training/keypoints/evaluate_keypoints_fpds.py --cache runs/keypoints/pose-fpds-test.npz --fpds public-data/fpds/test --models runs/keypoints/models.joblib --reference runs/keypoints/reference-fpds-test.npz --out research/keypoints/fpds-test.json
python training/keypoints/diagnose_misses.py --cache runs/keypoints/pose-fpds-test.npz --fpds public-data/fpds/test --reference runs/keypoints/reference-fpds-test.npz --out research/keypoints/fpds-test-misses.json
```

## Supplementary Tables S1 and S2

The manuscript's first study reports overall scores and per-class recall, and refers to supplementary tables for precision, F1 and the threshold 0.25. The per-class outputs of that run were not available when the tables were prepared, so `collect_first_study.py` and `supplementary_tables.py` repeat its design in one new run: the same 2,655 people, no duplicate filter and no minimum box size, YOLO26n under Ultralytics for person boxes (`yolo26n.pt`, assets release v8.4.0, SHA-256 `9b09cc8b…4fef`), the same pose model, the same folds and 2,000 bootstrap resamples. The report compares the new run with the manuscript's point estimates for the original. With `--mlx-cache` it also scores the deployed heuristic on person boxes from YOLO26n in MLX, under `runtime_comparison`; the manuscript's limitation (iii) quotes those values.

`build_deposit.py` packs the outputs of that run for Harvard Dataverse: per-person predictions, boxes, keypoints and metrics, with no POLAR image or label. The outputs of the original run no longer exist. After writing the zip, the script reads it back, joins POLAR's labels by image name and recomputes the report, and it fails if any value differs.

```bash
python training/keypoints/collect_first_study.py --polar-zip public-data/polar/POLAR.zip --detector public-data/yolo26n/yolo26n.pt --pose-weights public-data/yolo26n-pose/yolo26n-pose.pt --pose-cache runs/keypoints/pose-polar.npz --out runs/keypoints/first-study-ultralytics.npz
python training/keypoints/collect_first_study.py --runtime mlx --polar-zip public-data/polar/POLAR.zip --detector models/yolo26n.npz --pose-weights public-data/yolo26n-pose/yolo26n-pose.pt --pose-cache runs/keypoints/pose-polar.npz --out runs/keypoints/first-study-mlx.npz
python training/keypoints/supplementary_tables.py --cache runs/keypoints/first-study-ultralytics.npz --mlx-cache runs/keypoints/first-study-mlx.npz --out research/keypoints/supplementary-tables.json --tex paper/jrtip-v6/sentinel_jrtip_v6_supplementary.tex
python training/keypoints/build_deposit.py --ultralytics-cache runs/keypoints/first-study-ultralytics.npz --mlx-cache runs/keypoints/first-study-mlx.npz --report research/keypoints/supplementary-tables.json --polar-zip public-data/polar/POLAR.zip --detector public-data/yolo26n/yolo26n.pt --mlx-detector models/yolo26n.npz --pose-weights public-data/yolo26n-pose/yolo26n-pose.pt --out runs/deposit/sentinel-polar-rerun.zip
```
