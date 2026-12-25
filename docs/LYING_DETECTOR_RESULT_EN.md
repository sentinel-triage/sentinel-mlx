# Teaching the detector to see people lying down — results

Date: 8 November 2026. Research baseline, not deployment approval and not clinical triage.

## Summary

Rotated views found almost all people on the floor, at three detection passes per frame. This
work asks whether fine-tuning YOLO26n brings back one pass. Only the detection head was trained,
and the [protocol](../training/lying_detector/README.md) was fixed before any training result.
Test numbers are the mean of three detector seeds, each scored once at the threshold frozen on
validation. "Current" is the untouched COCO detector at 0.40 (`U40`) or with rotated views at
0.30 (`R30`).

- **One pass now finds most people on the floor.** E-FPDS fallen recall rose from 55.0% to
  **84.8%** (+29.8 points, 95% interval 25.3 to 34.4). POLAR lying recall rose from 80.1% to
  **92.5%** (+12.4, 10.0 to 14.9).
- **It comes close to the rotated views at a third of the time.** Against `R30`, it is 6.7 points
  lower on E-FPDS fallen people (−10.5 to −3.0) and 3.1 points higher on POLAR lying people (1.2
  to 5.0). A frame took 8.3 ms against 25.4 ms on an Apple M4.
- **Validation flattered it on E-FPDS.** There it beat `R30` by 3.3 to 6.1 points on fallen
  people, depending on the seed. On test it lost by 6.7, and that whole gap comes from one split.
- **It pays in false boxes, worst around fire.** Boxes that match nobody doubled on E-FPDS against
  `R30` (0.160 against 0.080 per image). On AIDER's aerial scenes it drew 0.346 person boxes per
  image against 0.198 for `R30` and 0.102 for `U40`. In fire scenes that is 0.479 against 0.094
  and 0.015, and in a small sample most of those boxes were flames.
- **Posture on its boxes holds up.** The head's lying F1 on POLAR was 86.2% against 83.9% with
  `R30`. Its fallen F1 on E-FPDS was 87.6% against 86.3%. The aspect rule, at 89.0%, is still a
  little higher there. No interval was computed for these posture differences.
- **This is not an external result on E-FPDS.** The chosen detector was trained on E-FPDS's train
  split, and rooms and possibly actors repeat across that dataset's splits. The version trained
  on POLAR alone found 70.8% of fallen people on E-FPDS validation against 86.7%, and it was not
  run on test.

The fine-tuned detector is off by default. The demo uses it only with `--detector-weights`.

## What was trained

| | |
|---|---|
| Starting weights | YOLO26n COCO, 80 classes kept, only the person class labeled |
| Trained | Detection head only, so neck features and the frozen posture heads stay valid |
| Data | POLAR train and E-FPDS train, E-FPDS split 2 excluded |
| Augmentation | Turned 90° or 270° with probability 0.5, mirrored with probability 0.5 |
| Recipe | 8 epochs, batch 16, about 75 minutes per seed on an Apple M4 |
| Operating point | One pass at threshold 0.10 |

After every training run, the neck weights and BatchNorm statistics were checked to be unchanged.

## Validation and the frozen choice

Candidates were scored at six thresholds on POLAR validation and E-FPDS validation. The score is
the mean of E-FPDS fallen recall and POLAR lying recall. A candidate had to add at most 0.20
unmatched boxes per image and lose at most 0.5 points on every other group, against `U40`.

| Detector | Passes | E-FPDS fallen % | E-FPDS not fallen % | POLAR lying % | Score | Unmatched per image, E-FPDS / POLAR |
|---|---:|---:|---:|---:|---:|---:|
| Current, `U40` | 1 | 44.4 | 56.0 | 78.7 | 61.6 | 0.036 / 0.058 |
| Current, `R30` | 3 | 83.4 | 84.8 | 89.6 | 86.5 | 0.144 / 0.144 |
| Head on POLAR, 0.10 | 1 | 70.8 | 67.9 | 92.3 | 81.6 | 0.151 / 0.097 |
| **Head on POLAR and E-FPDS, 0.10, chosen** | **1** | **86.7** | **65.5** | **91.6** | **89.1** | **0.156 / 0.102** |

The choice is frozen in `research/lying-detector/selection.json`. It passed both gates and went
past the halfway point between `U40` and `R30` (74.0), so whole-network training did not run.
Seeds 43 and 44 of the same recipe scored 90.3 and 90.7, reported only and choosing nothing.

## Test

Each seed was scored once. Reruns of the current detector for per-person outcomes reproduced the
earlier E-FPDS, POLAR and AIDER reports exactly.

### E-FPDS: 973 frames, 391 fallen and 830 not fallen people

| Measure | `U40` | `R30` | Fine-tuned, 0.10 |
|---|---:|---:|---:|
| Passes | 1 | 3 | 1 |
| Fallen recall % | 55.0 | 91.6 | 84.8 ± 0.1 |
| Not fallen recall % | 89.0 | 95.2 | 91.2 ± 1.6 |
| Unmatched boxes per image | 0.050 | 0.080 | 0.160 ± 0.034 |
| Boxes on the 14 frames with nobody | 0 | 1 | 2 (1, 2 and 3 per seed) |
| Fallen F1 on detector boxes, head % | 67.0 | 86.3 | 87.6 |
| Fallen F1, crop model % | 64.8 | 86.1 | 85.5 |
| Fallen F1, aspect rule % | 68.0 | 89.2 | 89.0 |

Paired differences of the fine-tuned detector, image bootstrap, points:

| Group | Against `U40` | Against `R30` |
|---|---:|---:|
| Fallen | +29.8 (25.3 to 34.4) | −6.7 (−10.5 to −3.0) |
| Not fallen | +2.2 (0.9 to 3.6) | −3.9 (−5.5 to −2.4) |

Frames come from short sequences with few actors, so the bootstrap understates uncertainty. The
splits are the better guide:

| Split | Fallen people | `U40` % | `R30` % | Fine-tuned % |
|---|---:|---:|---:|---:|
| 4 | 104 | 52.9 | 100.0 | 65.7 |
| 5 | 49 | 44.9 | 85.7 | 82.3 |
| 6 | 42 | 69.0 | 100.0 | 100.0 |
| 7 | 15 | 60.0 | 86.7 | 95.6 |
| 8 | 181 | 55.2 | 86.7 | 92.1 |

Split 4 alone accounts for the shortfall against `R30`: 36 people fewer there, about 9 more
across the others. The fine-tuned detector beats `R30` in splits 7 and 8, the second by 5.4
points on 181 people. Why split 4 is hard for one pass was not investigated.

Not fallen people are where it loses most to `R30`, in split 8 (63.9% against 91.7%, 84 people)
and split 7 (84.6% against 100%, 39 people).

### POLAR: 7,049 people

| Measure | `U40` | `R30` | Fine-tuned, 0.10 |
|---|---:|---:|---:|
| Lying recall %, 674 people | 80.1 | 89.5 | 92.5 ± 0.4 |
| Sitting recall %, 1,037 | 95.9 | 96.5 | 98.1 ± 0.1 |
| Standing recall %, 932 | 97.7 | 98.0 | 99.1 ± 0.1 |
| Other recall %, 4,406 | 96.4 | 97.6 | 98.6 ± 0.0 |
| Unmatched boxes per image | 0.062 | 0.153 | 0.114 ± 0.004 |
| Head macro F1 %, misses as errors | 79.2 | 80.8 | 81.5 |
| Head lying F1 %, misses as errors | 78.1 | 83.9 | 86.2 |

The two F1 rows use the balanced set of 1,200 people from the earlier reports. Against `U40`,
every class gained: lying +12.4 (10.0 to 14.9), sitting +2.2, standing +1.3, other +2.2. Against
`R30`, lying +3.1 (1.2 to 5.0), sitting +1.5, standing +1.1, other +1.0. POLAR annotates one
person per image, so unmatched boxes include real people.

### AIDER: 6,433 aerial images with no person annotations

Person boxes per image, an upper bound on false positives.

| Scene | Images | `U40` | `R30` | Fine-tuned, 0.10 |
|---|---:|---:|---:|---:|
| Collapsed building | 511 | 0.117 | 0.233 | 0.479 |
| Fire | 521 | 0.015 | 0.094 | 0.479 |
| Flooded area | 526 | 0.019 | 0.086 | 0.094 |
| Normal | 4,390 | 0.069 | 0.139 | 0.246 |
| Traffic incident | 485 | 0.565 | 0.932 | 1.236 |
| **All** | **6,433** | **0.102** | **0.198** | **0.346 ± 0.030** |

Images with at least one box went from 5.5% (`U40`) and 10.9% (`R30`) to 20.0%.

A random sample of 48 of seed 42's 2,239 boxes was counted by the author, without seeing the AI
assistant's labels: 20 were people, 11 were flames and 17 were something else. Of the 7 boxes
sampled in fire scenes, 5 were flames. This is a rough count. The assistant's earlier count (17
people, 21 not, 10 unclear) agreed on 36 of the 38 boxes it classified. Those it classed as not
people included cars, rubble, buildings, map-like aerial views, a shadow and a lion. The sample counts all boxes, not only those added over `R30`. AIDER
is aerial, while the intended camera is handheld or head-worn, so this may not carry over.

## Speed

Detection and posture head per frame, 200 E-FPDS test frames, Apple M4, compiled as in the demo.

| | `U40` | `R30` | Fine-tuned, 0.10 |
|---|---:|---:|---:|
| Median ms | 8.2 | 25.4 | 8.3 |
| 95th percentile ms | 8.4 | 25.7 | 8.5 |

This is not an iPhone, sustained-load or camera-to-display figure.

## Verification

- `tests/test_lying_detector.py` covers box mapping, the training data and freeze logic, the gates
  and the selection rule, and the paired comparison. `tests/test_posture_head.py` covers the demo
  flag and that the default detector and threshold do not change.
- Every test command was first rehearsed on validation and small samples. On a 24-image sample,
  the generalized AIDER script gave a report and boxes identical to the old script, and the full
  AIDER rerun reproduced the earlier report exactly.
- The real `webcam_demo.main` loop ran with real weights and head on 10 E-FPDS test frames, evenly
  spaced among those where `U40` misses a fallen person and chosen without the fine-tuned detector.
  With the default detector no frame had a box. With `--detector-weights`, 6 showed `LYING` and 4
  had no box. Still images stood in for the camera.

## Limits and next work

- **E-FPDS test is not independent of training in style.** See the summary. A dataset of people
  on the floor from another source would settle whether the gain transfers.
- **No real casualties, and no disaster scenes at ground level.** E-FPDS is mostly actors indoors.
  AIDER has no person labels. SARD could not be obtained.
- **Fire is a known failure.** Do not read the recall figures as safe for scenes with flames.
- **Rotated training images have gravity pointing sideways**, which real frames do not.
- **Three seeds, one selection seed.** Seed spread is small for recall and larger for E-FPDS
  unmatched boxes (0.137 to 0.199).
- **Not evaluated with `--track`**, so the demo rejects that combination.
- **Not on iPhone.** No Core ML conversion of these weights was made.
- **The weights stay local.** They derive from AGPL-3.0 weights and from E-FPDS, whose page states
  no license. SHA-256 of the three seeds: `6445c3e4…d5d1` (42), `8dac7c6d…d664` (43),
  `718845fd…9182` (44).
