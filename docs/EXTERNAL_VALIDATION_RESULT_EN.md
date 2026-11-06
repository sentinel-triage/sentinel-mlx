# Validation outside POLAR — results

Date: 6 November 2026. Research baseline, not deployment approval and not clinical triage.

## Summary

Frozen models were run on three datasets they had never seen, with nothing tuned.
[The protocol](../training/external_validation/README.md) was fixed before each result.

- **The current demo misses almost half of people on the floor.** On E-FPDS, the closest test
  to the intended camera, YOLO26n at threshold 0.40 found **55.0%** of fallen people against
  89.0% of others. POLAR's 80.1% understated this gap.
- **The rotated option recovers them.** `R30` reached **91.6%** (+36.6 points, 95% interval
  32.1–41.5, though frames are not independent), higher in all five test splits.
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

Random samples of 48 boxes each were inspected by eye. This is one reader's rough count, and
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
  on ground-level disaster video, and which part of the gain comes from rotation rather than the
  lower threshold is unknown.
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
- AIDER has no person annotations, and its sample inspection is one reader's rough count.
- AIDER and C2A are aerial views. The diagnostic on box sizes was added after the result; every
  other measure follows the protocol.

## Reproduction

```bash
python training/external_validation/score_aider.py --zip public-data/aider/AIDER.zip --weights models/yolo26n.npz --out research/external-validation/aider.json --boxes runs/external/aider-boxes.npz
python training/external_validation/evaluate_c2a.py --zip public-data/c2a/c2a.zip --weights models/yolo26n.npz --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out research/external-validation/c2a-test.json
python training/external_validation/diagnose_c2a_boxes.py --zip public-data/c2a/c2a.zip --weights models/yolo26n.npz --out research/external-validation/c2a-box-diagnostic.json
python training/external_validation/evaluate_fpds.py --data public-data/fpds/test --weights models/yolo26n.npz --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out research/external-validation/fpds-test.json
```

E-FPDS: test set from the [authors' page](https://gram.web.uah.es/data/datasets/fpds/index.html),
extracted to `public-data/fpds/test`. SHA-256 of `test.tar.gz` as downloaded on 6 November 2026:
`4ed08e7f89d5870261624d4192b3205c40d139291dcc4314683f611ba19c4006`.

AIDER: [Zenodo 3888300](https://zenodo.org/records/3888300), CC BY 4.0. C2A:
[authors' repository](https://github.com/Ragib-Amin-Nihal/C2A). Package versions are in
`research/lying-detection/environment.txt`.
