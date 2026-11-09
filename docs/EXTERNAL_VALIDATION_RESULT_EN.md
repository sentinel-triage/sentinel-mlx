# Validation outside POLAR — results

Date: 6 November 2026, decomposition of the E-FPDS gain added 8 November 2026. Research baseline,
not deployment approval and not clinical triage.

## Summary

Frozen models were run on three datasets they had never seen, with nothing tuned.
[The protocol](../training/external_validation/README.md) was fixed before each result.

- **The current demo misses almost half of people on the floor.** On E-FPDS, the closest test
  to the intended camera, YOLO26n at threshold 0.40 found **55.0%** of fallen people against
  89.0% of others. POLAR's 80.1% understated this gap.
- **The rotated option recovers them.** `R30` reached **91.6%** (+36.6 points, 95% interval
  32.1–41.5, though frames are not independent), higher in all five test splits.
- **Rotation does the work, not the lower threshold.** On E-FPDS validation, lowering the
  threshold from 0.40 to 0.30 added 5.5 points of fallen recall and the rotated views added
  33.5 more. The best one-pass option chosen there, `U15`, reached **66.2%** on test. That is
  about a third of `R30`'s gain, with more unmatched boxes than `R30` (0.18 against 0.08 per
  image). No one-pass threshold tested comes close to the rotated views. A
  [fine-tuned detector](LYING_DETECTOR_RESULT_EN.md) later did, at more false boxes.
- **Its false boxes depend on the scene.** They stayed low indoors on E-FPDS (0.05 to 0.08
  unmatched boxes per image). On AIDER's aerial disaster scenes `R30` nearly doubled person
  boxes, and about half of a sample of those it adds were not people: fire, wrecked cars, a
  river, an elephant. So `R30` stays off by default until this is measured at ground level.
- **The posture head does not beat the aspect rule on fallen versus not fallen.** F1 on
  annotated boxes was 89.6% for the head and 92.5% for the rule (−2.9 points, interval −4.6 to
  −1.3). The rule cannot separate sitting from other postures, but this test does not reward that.
- **The system does not work on C2A's small pasted people.** Detection recall was 5.4% and
  posture on annotated boxes was near chance. The median person is 21 pixels at detector input.

E-FPDS is indoors with few actors, and AIDER and C2A are aerial, so none of these measures a
disaster seen from a responder's camera. SARD's file is limited to IEEE DataPort subscribers
and was not run. HERIDAL was downloaded but has no pose labels, so it was not used.

## The four questions

| Question | E-FPDS | C2A | AIDER |
|---|---|---|---|
| Is there a gap between lying and upright people? | Yes, and larger than POLAR's: 55.0% against 89.0% | No: 5.4% and 5.5% | No person labels |
| Does `R30` raise lying recall? | Yes: +36.6 points | Barely: +2.6, and every pose rose alike | No person labels |
| How many extra boxes does `R30` add? | About 0.03 per image | About 1.0 per image, but C2A's labels span groups | About 0.10 per image, roughly half not people |
| Does the head beat the crop model? | Slightly on annotated boxes (+1.8), level with `R30` (+0.2) | Not usefully: both near chance | No person labels |
| Does the gain come from rotation or the lower threshold? | Rotation: 33.5 of 39.0 points on validation | Not measured | Not measured |

## E-FPDS: test split

973 frames, 391 fallen and 830 not fallen people, 14 frames with nobody. Real people, mostly
indoors, camera at about 76 cm. Column order and labels were checked by drawing them on samples.

| Detection | `U40` | `R30` |
|---|---:|---:|
| Fallen recall | **55.0%** | **91.6%** |
| Not fallen recall | 89.0% | 95.2% |
| Unmatched boxes per image | 0.05 | 0.08 |
| Boxes on the 14 frames with nobody | 0 | 1 |

| Fallen recall by test split | split 4 | split 5 | split 6 | split 7 | split 8 |
|---|---:|---:|---:|---:|---:|
| `U40` | 52.9% | 44.9% | 69.0% | 60.0% | 55.2% |
| `R30` | 100.0% | 85.7% | 100.0% | 86.7% | 86.7% |

The `lying` class against the fallen label. Head and crop model are five seeds; a missed person
counts as an error:

| Boxes | Model | F1 | Fallen recall | Lying precision | Not fallen called `lying` |
|---|---|---:|---:|---:|---:|
| Annotated | Head | 89.6% ± 2.0 | 90.6% | 88.6% | 5.5% |
| Annotated | Crop model | 87.8% ± 1.3 | 90.2% | 85.5% | 7.3% |
| Annotated | Aspect rule | **92.5%** | 96.2% | 89.1% | 5.5% |
| Detector, `U40` | Head | 67.0% ± 1.2 | 51.3% | 96.5% | 1.0% |
| Detector, `U40` | Crop model | 64.8% ± 0.7 | 49.9% | 92.5% | 2.2% |
| Detector, `U40` | Aspect rule | 68.0% | 52.4% | 96.7% | 0.9% |
| Detector, `R30` | Head | 86.3% ± 2.1 | 83.8% | 89.1% | 5.1% |
| Detector, `R30` | Crop model | 86.1% ± 0.6 | 85.2% | 87.1% | 6.3% |
| Detector, `R30` | Aspect rule | **89.2%** | 88.7% | 89.7% | 5.1% |

| F1 difference, 95% interval | Annotated | Detector, `U40` | Detector, `R30` |
|---|---:|---:|---:|
| Head minus crop model | +1.8 (0.2 to 3.4) | +2.2 (0.8 to 3.7) | +0.2 (−1.2 to 1.7) |
| Head minus aspect rule | −2.9 (−4.6 to −1.3) | −1.0 (−2.8 to 0.6) | −2.9 (−4.4 to −1.5) |

Frames come from short sequences with few actors, so these intervals understate uncertainty; the
per-split table is a better guide to consistency. "Not fallen" includes people lying on a sofa or
bed, so some `lying` calls on them are correct. Why the head trails the rule was not tested. In
this set fallen people are mostly wide boxes and others mostly tall ones, which suits the rule.

## E-FPDS: where `R30`'s gain comes from

`R30` lowers the threshold and adds rotated views at once. To separate the two, every option
of the lying-detection protocol was scored on E-FPDS validation, and the frozen rule picked
which options test would see. [The addendum](../training/external_validation/README.md) was
written before any validation result.

Validation is 1,175 frames from two indoor splits. Split 12 is a public building with 614
fallen and 4 not fallen people. Split 13 is a home with 151 fallen and 410 not fallen people,
including people lying on a sofa or bed. 26 labels in split 13 have no image file and were skipped.

| Validation option | Passes | Fallen recall | Not fallen recall | Unmatched boxes per image |
|---|---:|---:|---:|---:|
| `U40` (current demo) | 1 | 44.4% | 56.0% | 0.036 |
| `U30` | 1 | 49.9% | 60.1% | 0.071 |
| `U25` | 1 | 53.7% | 61.6% | 0.090 |
| `U20` | 1 | 55.7% | 63.3% | 0.127 |
| `U15` | 1 | 59.5% | 65.0% | 0.176 |
| `U10` | 1 | 63.3% | 69.3% | 0.256 |
| `R40` | 3 | 78.3% | 80.0% | 0.077 |
| `R30` | 3 | 83.4% | 84.8% | 0.144 |
| `R25` | 3 | 85.1% | 86.7% | 0.183 |

| Fallen recall gain on validation | Points | 95% interval |
|---|---:|---:|
| Lower threshold alone, `U30` minus `U40` | +5.5 | 3.9 to 7.2 |
| Rotated views at 0.30, `R30` minus `U30` | +33.5 | 30.1 to 36.9 |
| Rotated views at 0.40, `R40` minus `U40` | +33.9 | 30.5 to 37.3 |
| Both, `R30` minus `U40` | +39.0 | 35.4 to 42.4 |

Both splits agree. Fallen recall in split 12 went from 45.8% (`U40`) to 50.5% (`U30`), 81.9%
(`R40`) and 85.8% (`R30`); in split 13 from 39.1% to 47.7%, 63.6% and 73.5%. `R30` also raised
not fallen recall in split 13 from 55.6% to 84.6%. That split's not fallen people include some
lying on furniture, so the views probably help anyone lying down rather than falls in
particular; this was not checked person by person.

The frozen rule selected `R25` overall. It was 1.7 points above `R30`, beyond the 1-point tie
margin. Among one-pass options it selected `U15`; `U10` failed the false-box gate. Test then
scored `U40`, `R30`, `R25` and `U15`, once:

| Test option | Fallen recall | Not fallen recall | Unmatched boxes per image | Boxes on the 14 frames with nobody | Head F1, detector boxes | Aspect rule F1, detector boxes |
|---|---:|---:|---:|---:|---:|---:|
| `U40` | 55.0% | 89.0% | 0.050 | 0 | 67.0% ± 1.2 | 68.0% |
| `U15` | 66.2% | 94.1% | 0.180 | 1 | 75.4% ± 1.0 | 76.5% |
| `R30` | 91.6% | 95.2% | 0.080 | 1 | 86.3% ± 2.1 | 89.2% |
| `R25` | **93.1%** | 95.9% | 0.095 | 2 | 87.0% ± 2.1 | **89.9%** |

| Fallen recall difference on test | Points | 95% interval |
|---|---:|---:|
| `U15` minus `U40` | +11.3 | 8.3 to 14.4 |
| `R30` minus `U15` | +25.3 | 20.8 to 30.1 |
| `R25` minus `R30` | +1.5 | 0.5 to 2.8 |

`U40` and `R30` reproduced every value of the earlier test report, although boxes were now
collected at 0.15 and filtered afterwards.

The one-pass option kept 11.3 of `R30`'s 36.6 points and drew more unmatched boxes than
`R30` in three of five test splits. `R25` adds 1.5 points over `R30` for 0.015 more unmatched
boxes per image. Its false boxes on aerial scenes were not measured, and POLAR selected `R30`,
so this does not change the demo, where rotated detection stays off by default. The aspect rule
still leads the head by 2.9 points under `R25`.

## AIDER: person boxes on scenes without person annotations

6,433 real aerial images. Scenes can contain real people, so these are upper bounds on false
positives.

| Scene | Images | `U40` boxes per image | `R30` boxes per image | Images with a box, `U40` | Images with a box, `R30` |
|---|---:|---:|---:|---:|---:|
| Collapsed building | 511 | 0.117 | 0.233 | 5.1% | 11.2% |
| Fire | 521 | 0.015 | 0.094 | 1.0% | 7.9% |
| Flood | 526 | 0.019 | 0.086 | 1.0% | 5.9% |
| Traffic incident | 485 | 0.565 | 0.932 | 23.3% | 37.9% |
| Normal | 4,390 | 0.069 | 0.139 | 4.6% | 8.9% |
| All | 6,433 | 0.102 | 0.198 | 5.5% | 10.9% |

Random samples of 48 boxes each were inspected by the AI assistant. This is a rough count that no person checked, and
some blurred figures are hard to judge:

| Sample | Not a person | Person or plausibly one |
|---|---:|---:|
| Boxes `R30` adds (629 in total) | about 22 | about 26 |
| Boxes matching what `U40` already draws (645 in total) | about 3 (two billboard faces and one dark blob) | about 45 |

Taken together, `R30` adds roughly 0.045 false boxes per image on these scenes. This was not
measured on video, where false boxes could flicker from frame to frame.

## C2A: test split

2,043 synthetic images with 72,523 annotated people, about 21 pixels on the longest side at
detector input (10th percentile 6, 90th percentile 52).

| Detection recall, IoU ≥ 0.5 | Bent | Kneeling | Lying | Sitting | Upright | All |
|---|---:|---:|---:|---:|---:|---:|
| `U40` | 5.4% | 5.3% | 5.4% | 5.3% | 5.5% | 5.4% |
| `R30` | 7.9% | 7.7% | 8.0% | 7.8% | 8.0% | 7.9% |

| Macro F1, 5 seeds | Head | Crop model |
|---|---:|---:|
| Annotated boxes | 23.02% ± 0.76 | 20.28% ± 0.63 |
| Detector boxes, `U40`, misses as errors | 2.57% ± 0.11 | 2.54% ± 0.03 |
| Detector boxes, `R30`, misses as errors | 3.63% ± 0.16 | 3.52% ± 0.05 |

### Why recall is so low

Overlays showed annotations aligned with the images, but many boxes span two or three pasted
people while the detector marks them one by one. That fails IoU 0.5 without being a detection
error, so this was measured after seeing the result. It explains part of the gap, and size
explains more:

| Box size at detector input | Boxes | Recall at IoU ≥ 0.5 | Box holds a detection (lenient upper bound) |
|---:|---:|---:|---:|
| Under 16 px | 28,198 | 0.2% | 0.2% |
| 16–32 px | 22,293 | 4.4% | 5.5% |
| 32–64 px | 18,415 | 11.8% | 19.8% |
| 64 px or more | 3,617 | 19.5% | 34.6% |
| All | 72,523 | 5.4% | 8.5% |

Of 6,922 detections, 99.0% lay mostly inside an annotated box, so at threshold 0.40 the
detector rarely fires here and is usually right when it does. That agrees with the AIDER
inspection of `U40` boxes.

## What this changes

- **The detection gap is the main result.** A person-detector threshold that looks fine on
  upright people misses almost half of people on the floor. This is measured, needs no model of
  ours to demonstrate, and matters for any system built on such a detector.
- **`R30` is worth pursuing but not yet safe by default.** The gain at ground level is large.
  Its false boxes land on fire and wreckage in aerial scenes, so it needs a false-box measurement
  on ground-level disaster video.
- **Finding people on the floor in one pass needs a different detector, not a lower
  threshold.** Almost all of the gain comes from rotated views. Keeping one pass per frame would
  need a detector trained to see people lying down, or rotated views spread across video frames.
  Neither was tested. Until then, the system is single-pass for posture but not for detection.
- **The head's claim must be narrowed.** It beats the crop model on POLAR, but a one-line rule
  beats it on fallen versus not fallen. A paper cannot claim the head dominates simple rules.
- **POLAR numbers need a stated scope.** They do not transfer to drone views, and they understate
  the gap for people on the floor.
- **Disaster data from a responder's camera is still missing,** which supports collecting it in
  authorized exercises.

## Limits

- E-FPDS is mostly indoors, with few actors simulating falls and correlated frames. Its page
  states no license and asks for citation of Maldonado-Bascón et al., Electronics 2019. Images
  were used for evaluation only and are not redistributed. It was added to the protocol after
  the AIDER and C2A results, before any E-FPDS result.
- C2A people are pasted cut-outs, so results may reflect compositing artifacts. C2A has no
  license file; images were used for evaluation only and are not redistributed.
- AIDER has no person annotations, and its sample inspection is the AI assistant's rough count.
- AIDER and C2A are aerial views. The diagnostic on box sizes was added after the result; every
  other measure follows the protocol.
- The decomposition was planned after the E-FPDS test result, which motivated it. Its choices
  were made on validation, which has only two splits and correlated frames. Test results for
  `U40` and `R30` were already known when the addendum was written; those for `U15` and `R25`
  were not.

## Reproduction

```bash
python training/external_validation/score_aider.py --zip public-data/aider/AIDER.zip --weights models/yolo26n.npz --out research/external-validation/aider.json --boxes runs/external/aider-boxes.npz
python training/external_validation/evaluate_c2a.py --zip public-data/c2a/c2a.zip --weights models/yolo26n.npz --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out research/external-validation/c2a-test.json
python training/external_validation/diagnose_c2a_boxes.py --zip public-data/c2a/c2a.zip --weights models/yolo26n.npz --out research/external-validation/c2a-box-diagnostic.json
python training/external_validation/evaluate_fpds.py --data public-data/fpds/test --weights models/yolo26n.npz --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out research/external-validation/fpds-test.json
python training/external_validation/evaluate_fpds.py --data public-data/fpds/valid --weights models/yolo26n.npz --options U40 U30 U25 U20 U15 U10 R40 R30 R25 --no-posture --select research/external-validation/fpds-option-selection.json --out research/external-validation/fpds-valid-options.json
python training/external_validation/evaluate_fpds.py --data public-data/fpds/test --weights models/yolo26n.npz --options U40 R30 R25 U15 --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out research/external-validation/fpds-test-options.json
```

The first E-FPDS command now also writes per-split and difference fields; the values in
`fpds-test.json` are unchanged.

E-FPDS: test set from the [authors' page](https://gram.web.uah.es/data/datasets/fpds/index.html),
extracted to `public-data/fpds/test` and `public-data/fpds/valid`. SHA-256 of `test.tar.gz` as
downloaded on 6 November 2026: `4ed08e7f89d5870261624d4192b3205c40d139291dcc4314683f611ba19c4006`;
of the validation archive as downloaded on 8 November 2026:
`7f77f2e97c9e8ef313ef3a294dafeddf4ea9aa49e4a772e30f140d96b6621a80`.

AIDER: [Zenodo 3888300](https://zenodo.org/records/3888300), CC BY 4.0. C2A:
[authors' repository](https://github.com/Ragib-Amin-Nihal/C2A). Package versions are in
`research/lying-detection/environment.txt`.
