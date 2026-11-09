# Finding lying people — results

Date: 6 November 2026. Research baseline, not deployment approval and not clinical triage.

## Summary

Adding detection passes on the frame rotated 90° and 270°, at threshold 0.30, raised
detection recall for lying people from **80.1% to 89.5%** on 674 held-out people (+9.3
points, 95% interval 6.8–12.0). No other class lost recall, and no training was needed.
With the posture head, lying F1 on detector boxes rose from 78.1% to 83.9%.

It has two costs:

- **More boxes per person.** The annotated person has a second box in 5.3% of images,
  up from 1.8%, and in 12.2% of lying people. Person counts in the demo will run high.
- **Three detection passes instead of one**, about 3.3 times the frame time. Posture still
  reads one pass, but the system is no longer single-pass overall, which affects the
  positioning claim in the paper blueprint.

10.5% of lying people are still missed. These are stock photographs, mostly of people
resting. This does not show what happens with casualties, rubble or smoke.

## Protocol

Options, gates and the selection rule were written in
[`training/lying_detection/README.md`](../training/lying_detection/README.md) before any
result of this work was seen. They use every deduplicated POLAR image in each split, not
only the capped crop manifest. The choice was frozen in
`research/lying-detection/selection.json` before test was opened, and only `U40` and the
selected option were scored on test. The earlier 80.0% on the crop manifest's test subset
was known beforehand; no choice was made from it.

## Why the demo misses them

Lying people missed at the demo threshold, upright view:

| Reason | Validation (147 missed of 691) | Test (134 missed of 674) |
|---|---:|---:|
| Person box exists, confidence below 0.40 | 67 | 74 |
| Box from another class covers them, mostly `bed` | 36 | 26 |
| Person box covers only part of them | 41 | 28 |
| Nothing near them | 3 | 6 |

## Selection, validation only

Recall at IoU ≥ 0.5. Unmatched boxes include real people, because POLAR annotates one person
per image, so they are an upper bound on false positives.

| Option | Passes | Lying | Sitting | Standing | Other | Unmatched per image |
|---|---:|---:|---:|---:|---:|---:|
| `U40` (current demo) | 1 | 78.7% | 96.6% | 98.1% | 96.0% | 0.058 |
| `U30` | 1 | 81.8% | 97.2% | 98.5% | 96.5% | 0.077 |
| `U25` | 1 | 83.5% | 97.5% | 98.7% | 96.8% | 0.092 |
| `U20` | 1 | 84.5% | 97.6% | 98.7% | 97.1% | 0.115 |
| `U15` | 1 | 85.8% | 98.0% | 98.9% | 97.4% | 0.149 |
| `U10` | 1 | 86.8% | 98.1% | 99.0% | 97.8% | 0.212 |
| `R40` | 3 | 88.1% | 97.4% | 98.6% | 96.6% | 0.102 |
| **`R30` (selected)** | 3 | **89.6%** | 97.7% | 98.8% | 97.0% | 0.144 |
| `R25` | 3 | 90.2% | 97.8% | 99.1% | 97.2% | 0.174 |

All options passed both gates. `R25` had the highest lying recall, and `R30` was within one
point of it with the same passes and a higher threshold, so the rule chose `R30`.

If three passes are too costly, `U15` is the strongest one-pass option on validation
(85.8%), though it gives the annotated lying person a second box more often (14.5%). It
was not evaluated on test. On E-FPDS, where the frozen rule picked `U15` among one-pass
options, it kept about a third of the rotated gain for people on the floor; see the
[validation outside POLAR](EXTERNAL_VALIDATION_RESULT_EN.md).

## Held-out test

| Detection, all test images | `U40` | `R30` |
|---|---:|---:|
| Lying recall | 80.1% | **89.5%** |
| Sitting recall | 95.9% | 96.5% |
| Standing recall | 97.7% | 98.0% |
| Other recall | 96.4% | 97.6% |
| Boxes per image | 1.022 | 1.130 |
| Unmatched boxes per image | 0.062 | 0.153 |
| Unmatched boxes away from the annotated person, per image | 0.039 | 0.091 |
| Annotated person has a second box | 1.8% | 5.3% |
| Annotated lying person has a second box | 4.7% | 12.2% |

The posture models, five seeds each, on the crop manifest's 1,200 test people. A missed
person counts as an error:

| With detector boxes | Head, `U40` | Head, `R30` | Crop model, `U40` | Crop model, `R30` |
|---|---:|---:|---:|---:|
| Macro F1 | 79.20% ± 0.82 | **80.84% ± 0.95** | 75.02% ± 0.74 | 76.71% ± 0.69 |
| Lying F1 | 78.1% | **83.9%** | 78.4% | 83.5% |
| Lying recall | 69.5% | 78.6% | 71.7% | 80.5% |
| Lying precision, annotated people only | 89.2% | 90.1% | 86.6% | 86.6% |

Most recovered people were labeled correctly, since lying recall rose by 9.1 points and
detection recall on this subset by 9.3. The precision row ignores second boxes and boxes
on unannotated people. The head's lying recall remains below the crop model's.

## Extra boxes

An inspection of 48 randomly sampled boxes that `R30` adds on validation found about 6 to 8
not on any person, including blurred objects and dark regions. The rest were partial boxes
on the annotated person or boxes on other people. This is the AI assistant's rough count, which no person checked.

Boxes from different views can overlap too little for NMS at IoU 0.5 to merge them. Running
the real demo on lying people that `U40` misses, 2 of 10 frames showed three `LYING` boxes
on one person, and the sidebar count read 3. A rule that removes a box mostly contained in
another could help. It was not tested.

## Latency

Apple M4, p50, full `predict` with the head on a 1280×720 frame. Other work was running on
the machine (load average about 10), so the ratio is more reliable than the absolute values.

| Measurement | One pass | With rotated passes | Ratio |
|---|---:|---:|---:|
| Interleaved, 150 frames each | 9.02 ms | 30.00 ms | 3.33× |
| Sequential, 200 frames each | 14.48 ms | 44.97 ms | 3.11× |

This is not an iPhone, sustained-load or full camera-to-display figure.

## Verification

- `tests/test_lying_detection.py` covers rotation mapping, NMS, options, miss reasons, extra
  boxes and the selection rule. `tests/test_posture_head.py` covers the demo flag.
- The real `webcam_demo.main` loop ran with real weights and the head on 10 test images that
  `U40` misses. Without the flag, 9 frames showed no box; with it, all 10 showed `LYING`.
  Still images stood in for the camera.
- Moving helpers into `posture_head.py` left `selection.json` byte-identical when re-scored.

## Limits and next work

- **No person-free scenes in POLAR.** Measured later on AIDER: `R30` nearly doubles person
  boxes on aerial disaster scenes, and about half of those it adds are not people. See the
  [validation outside POLAR](EXTERNAL_VALIDATION_RESULT_EN.md).
- **Proxy data.** Mostly posed or resting people in stock photographs. Rotation helps people
  lying across the frame, and casualties seen end-on or under debris may not benefit.
- **`--rotated-detection` is off by default** and rejected with `--track`, whose tracker only
  starts tracks at 0.40 and was not evaluated with these boxes.
- **Not on iPhone.** The app uses Apple's person detector, which this work did not evaluate.
- **Next options, untested:** suppressing contained boxes; spreading rotated views across
  video frames, to keep one pass per frame for people who are not moving.
- **Fine-tuning the detector was tested later.** Training only its head left the posture head
  valid and brought back one pass, at a cost in false boxes. See the
  [results](LYING_DETECTOR_RESULT_EN.md).
