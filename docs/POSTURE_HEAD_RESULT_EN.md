# SENTINEL single-pass posture head — results

Date: 6 November 2026. Research baseline, not deployment approval and not clinical triage.

## Summary

A 215,972-parameter MLX head reads RoI features from the frozen YOLO26n neck, so one
forward pass yields person boxes and four posture classes. On 1,200 held-out POLAR
crops it reached **82.67% ± 0.62 macro F1** over five seeds, against **77.16% ± 0.64**
for the MobileNet crop classifier retrained on the same seeds: a difference of
**+5.51 points** (paired image bootstrap 95% interval 3.35–7.63).

Two results limit that gain:

- **The detector misses one in five lying people.** YOLO26n at the demo threshold found
  80.0% of annotated lying people, against 97.7% of standing people. Both models inherit
  these misses, and the head cannot recover them.
- **The head does not improve lying once boxes come from the detector.** Lying F1 was
  78.1% against 78.4%, and lying recall was 69.5% against 71.7%. The overall gain on
  detected boxes comes from sitting, standing and other.

This compares one baseline on proxy labels. It does not establish H1 from the paper
blueprint, which needs six baselines, seven classes and a triage dataset.

## Protocol

Variants, hyperparameters, seeds and the selection rule were written in
[`training/posture_head/README.md`](../training/posture_head/README.md) before any
head result was seen. The data is the audited `polar-v1` manifest used by the crop pilot:
4,800 train, 1,000 validation, 1,200 test, balanced by class. There was no hyperparameter
search. The choice was frozen in `research/posture-head/selection.json` before test
was opened for any head, and only the selected variant was evaluated on test.

## Selection, validation only

| Variant | Trainable parameters | Validation macro F1, 5 seeds |
|---|---:|---:|
| `blueprint`: P5 RoI, average pooled, as drawn in the blueprint | 99,204 | 82.13% ± 0.58 |
| `multiscale`: P3+P4+P5 RoI, spatial layout kept | 215,716 | 84.88% ± 0.68 |
| `multiscale_geometry`: same, plus box shape and size | 215,972 | **85.45% ± 0.32** (selected) |
| Crop classifier, for reference | 1,001,380 | 78.02% ± 0.32 |

Keeping spatial layout across three levels gained about 3 points over the blueprint's
pooled P5 design. Box geometry added 0.6, which is within seed-to-seed noise: the rule
selected it, but this does not show geometry helps.

## Held-out test, annotated boxes

| Measure | Head, 5 seeds | Crop classifier, 5 seeds |
|---|---:|---:|
| Macro F1 | **82.67% ± 0.62** | 77.16% ± 0.64 |
| Accuracy | 82.63% | 77.37% |
| Lying F1 | 90.4% | 87.8% |
| Sitting F1 | 81.0% | 74.3% |
| Standing F1 | 83.3% | 78.2% |
| Other F1 | 76.0% | 68.4% |
| Lying recall | 90.3% | 90.1% |
| Lying precision | 90.5% | 85.6% |
| Expected calibration error, 10 bins | 3.44% | 4.43% |

On the 900 crops with a target posture, three-class macro F1 was 88.15% for the head,
84.83% for the crop classifier and 68.53% for the aspect-ratio rule.

The original pilot's single seed (76.18%) sits at the low end of the crop classifier's
range. Seeds 43–46 reached 77.26–77.60%, so the five-seed mean is the fairer reference.

The bootstrap resamples source images with seeds held fixed. It does not cover labeling
errors, subject overlap, domain shift or training randomness.

## Held-out test, detected boxes

Boxes come from YOLO26n at the demo threshold (0.40), matched to the annotated person
at IoU ≥ 0.5. A missed person counts as an error for their class.

| Detection recall | Overall | Lying | Sitting | Standing | Other |
|---|---:|---:|---:|---:|---:|
| YOLO26n, COCO weights | 92.9% | **80.0%** | 95.7% | 97.7% | 98.3% |

| Measure | Head | Crop classifier | Aspect rule |
|---|---:|---:|---:|
| Macro F1, misses as errors | **79.20% ± 0.82** | 75.02% ± 0.74 | 41.16% |
| Macro F1, matched people only | 82.54% | 78.23% | 43.34% |
| Lying F1 | 78.1% | 78.4% | 60.0% |
| Lying recall | 69.5% | 71.7% | 55.3% |
| Sitting F1 | 79.7% | 72.6% | 42.6% |
| Standing F1 | 83.2% | 78.3% | 62.0% |
| Other F1 | 75.9% | 70.8% | 0.0% |

The aspect rule cannot output `other`, so its four-class score is a floor, not a fair
comparison. It is what the demo uses without `--posture-head`.

## Is the gain scene context?

Neck features have large receptive fields, and POLAR images came from action-keyword
photo searches, so a head could read the background and score well for reasons that
would fail at a disaster site. This was tested after the selection was frozen, by
masking evaluation images. Heads were not retrained.

| Evaluation image, test | Macro F1, 5 seeds |
|---|---:|
| Unchanged | 82.67% ± 0.62 |
| Person only, everything outside the box gray | 80.61% ± 0.44 |
| Scene only, the box itself gray | 29.46% ± 3.44 (chance is about 25%) |

Most of the signal comes from the person, and person-only still exceeds the crop
classifier. Scene context accounts for about 2 points on this data. Masked images are
outside the training distribution, so these numbers are indicative, and the scene-only
image still reveals the box shape. This does not rule out subject or photo-series
overlap between splits, which POLAR cannot exclude and which would help both models.

Why the head beats the crop classifier was not tested. The head sees people at higher
resolution (640-pixel input against 160-pixel crops) and uses features trained on COCO
persons. A crop model with larger input could close the gap.

## Latency

Apple M4, macOS 26, wall time, p50. MLX runs on the GPU. The figures exclude capture and
drawing. Boxes are placed on a grid over one 1280×720 picture to control the count.

| People in frame | Head on shared features | Crop model, Core ML CPU | Crop model, Core ML all units |
|---:|---:|---:|---:|
| 1 | 0.72 ms | 1.91 ms | 2.42 ms |
| 2 | 0.79 ms | 2.14 ms | 2.58 ms |
| 5 | 1.14 ms | 4.58 ms | 5.82 ms |
| 10 | 1.88 ms | 8.41 ms | 10.67 ms |
| 20 | 3.41 ms | 16.17 ms | 20.80 ms |

`YOLO.predict` took 5.33 ms on this frame (p95 5.71). The blueprint's estimate of about
40 ms for this step does not match this machine. These numbers are not a claim for H3:
there is no iPhone, Vision Pro or Jetson measurement, no sustained-load or thermal
measurement, and no full camera-to-display pipeline figure.

Whole model: 2,591,854 YOLO26n parameters plus 215,972 in the head, about 2.81M.

## Verification

- Frozen backbone: `tests/test_posture_head.py` checks that the shared forward matches
  the detector's own output exactly, and that boxes match `YOLO.predict`.
- Feature caching: re-extracting test features live reproduced each seed's cached score
  (the "Unchanged" row above).
- Reloaded checkpoints reproduced each run's training-time validation score.
- Repeatability: retraining seed 42 produced a byte-identical checkpoint.
- Refactoring `training/posture/evaluate.py` left the recorded pilot report unchanged:
  it reproduces `research/posture-pilot/test.json` exactly.
- Demo: the real `webcam_demo.main` loop ran with real weights and the real head, with
  and without `--track`, using still images as camera frames. No physical camera was used.

## Limits and next work

- **Proxy data.** Stock photographs with noisy action labels, no subject or session
  identifiers, and underlying image rights not independently verified. No disaster,
  smoke, low-light, casualty or clinical validation. Posture is not a triage category.
- **Four classes.** POLAR has no labels for the blueprint's seven classes. Those need the
  MCI-Posture dataset, which does not exist yet.
- **Detection of lying people is the largest gap measured here**, and fine-tuning the
  detector on such people is likely worth more than a better posture head. An earlier
  fine-tune attempt collapsed for undiagnosed reasons (ADR-003).
- **Not on iPhone.** The app still uses Apple's person detector plus the crop model.
  Single-pass on iPhone needs a Core ML YOLO26n that exposes its neck features.
- **`--track` has no temporal smoothing.** Observed duration resets whenever the predicted
  label changes, so a flickering head shortens it. The blueprint's per-track smoothing
  is not implemented.
- **Not implemented:** backbone fine-tuning, HRNet privileged learning, the other baselines.
  A keypoint teacher was tested later and did not improve the head; see the
  [results](PRIVILEGED_HEAD_RESULT_EN.md).
- **License.** `yolo-mlx` and the YOLO26 weights are AGPL-3.0, and the head trains on and runs
  with them. The repository follows that license; see ADR-006b in the
  [architecture decisions](ARCHITECTURE_DECISIONS.md).

## Reproduction

See [`training/posture_head/README.md`](../training/posture_head/README.md). Metrics,
selection and package versions are in `research/posture-head/`. Weights and cached
features stay local: features derive from POLAR images, which are not redistributed.
