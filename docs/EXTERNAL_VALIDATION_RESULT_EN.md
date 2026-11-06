# Validation outside POLAR — results

Date: 6 November 2026. Research baseline, not deployment approval and not clinical triage.

## Summary

Frozen models were run on two datasets they had never seen, with nothing tuned.
[The protocol](../training/external_validation/README.md) was fixed before any result.

- **The rotated option's false boxes are a real problem on disaster scenes.** On AIDER,
  `R30` nearly doubled person boxes per image (0.102 to 0.198). In a sample of the boxes it
  adds, about half were not people: fire, wrecked cars, vehicles, a river, an elephant. Of
  the boxes the current demo already draws, about 45 of 48 were real people.
- **The system does not work on C2A's small pasted people.** Detection recall was 5.4%, and
  posture on annotated boxes was near chance (head 23.0%, crop model 20.3%, aspect rule 21.2%).
  When the detector did fire, 99% of its boxes were on annotated people. The main cause
  measured is size, since the median person is 21 pixels at detector input.

Neither dataset matches SENTINEL's intended use, a responder's handheld or head-worn camera.
Together they show the POLAR scores do not transfer to drone-scale views, and that `R30`
should stay off by default. They do not measure performance at ground level. SARD, the
closest available test, needs an IEEE DataPort login and has not been run.

## The four questions

| Question | Answer |
|---|---|
| Is the gap between lying and upright people present? | Not on C2A: 5.4% and 5.5% with `U40`. POLAR's 80.1% and 97.7% do not carry over. |
| Does `R30` still raise lying recall? | Barely: +2.6 points (95% interval 2.3–2.9), and every pose rose alike, so it is not specific to lying people here. |
| How many extra boxes does `R30` add on disaster scenes? | About 0.10 per image on AIDER, of which about half are not people. |
| Does the head still beat the crop model? | Not usefully. On annotated boxes it leads by 2.7 points (2.4–3.2) with both near chance. On detector boxes they are level: +0.03 points (−0.12 to 0.17). |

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

- **`R30` stays off by default.** Its false boxes land on fire and wreckage, which define a
  disaster scene. Any later use needs a false-box measurement on ground-level disaster video.
- **POLAR numbers need a stated scope.** They describe large people in stock photographs, not
  drone views. A paper must say so and should not imply transfer.
- **Ground-level disaster data is the missing piece.** Neither public set tests the intended
  camera position, which supports collecting data in authorized exercises.

## Limits

- C2A people are pasted cut-outs, so results may reflect compositing artifacts. C2A has no
  license file; images were used for evaluation only and are not redistributed.
- AIDER has no person annotations, and its sample inspection is one reader's rough count.
- Both are aerial views. The diagnostic on box sizes was added after the result; everything
  else follows the protocol.

## Reproduction

```bash
python training/external_validation/score_aider.py --zip public-data/aider/AIDER.zip --weights models/yolo26n.npz --out research/external-validation/aider.json --boxes runs/external/aider-boxes.npz
python training/external_validation/evaluate_c2a.py --zip public-data/c2a/c2a.zip --weights models/yolo26n.npz --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out research/external-validation/c2a-test.json
python training/external_validation/diagnose_c2a_boxes.py --zip public-data/c2a/c2a.zip --weights models/yolo26n.npz --out research/external-validation/c2a-box-diagnostic.json
```

AIDER: [Zenodo 3888300](https://zenodo.org/records/3888300), CC BY 4.0. C2A:
[authors' repository](https://github.com/Ragib-Amin-Nihal/C2A). Package versions are in
`research/lying-detection/environment.txt`.
