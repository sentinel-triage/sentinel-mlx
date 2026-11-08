# Teaching the detector to see people lying down

Rotated views found almost all people on the floor, at three detection passes per frame. A
lower threshold in one pass did not come close
([results](../../docs/EXTERNAL_VALIDATION_RESULT_EN.md)). This work asks whether fine-tuning
YOLO26n brings back one pass.

## Protocol, fixed before any training result was seen

A short smoke test measured speed and checked the code. Its detections were not scored.

**Starting point.** The YOLO26n COCO weights, 80 classes kept. Only the person class gets
labels, because only that class is used downstream.

**Training data.**

- POLAR train, deduplicated: 20,942 images, 2,190 of them lying. Each epoch uses all lying
  images and a new sample of 1,500 from each of sitting, standing and other. POLAR labels one
  person per image, so other people the untouched detector finds at 0.40 or above are added as
  labels (753 in all), unless they mostly lie inside the annotated person.
- E-FPDS train, where a candidate names it: 4,162 frames, every frame each epoch. Train split 2
  is excluded because it appears to be filmed in the same home as validation split 13. No frame
  is byte-identical across E-FPDS splits, but rooms and possibly actors repeat, so only
  POLAR-only candidates are external to E-FPDS.

Every image is turned 90° or 270° with probability 0.5, with exact box mapping, then mirrored
with probability 0.5, then letterboxed to 640. There is no other augmentation.

**Recipe, the same for every candidate.** The library's end-to-end loss and AdamW, learning
rate 0.000119 falling linearly to 1% over 8 epochs, 100 warmup steps, batch 16, weight decay
0.000125, gradient clipping at 10, BatchNorm statistics frozen, an exponential average of the
trainable weights. The final average is the candidate, and no epoch is chosen from a score.
Seed 42.

**Candidates, in two stages.**

| Candidate | Trained weights | Data |
|---|---|---|
| `head-polar` | Detection head only | POLAR |
| `head-polar-fpds` | Detection head only | POLAR and E-FPDS |
| `all-polar` | Whole network | POLAR |
| `all-polar-fpds` | Whole network | POLAR and E-FPDS |

Head-only candidates leave the neck features identical, so the frozen posture heads stay valid.
Stage 1 trains those two. Stage 2 trains the whole-network candidates only if no head-only
candidate passes the gates with a score at least halfway from `U40` to `R30`, as defined below.

**Validation.** Each candidate is scored in one pass at thresholds 0.40, 0.30, 0.25, 0.20, 0.15
and 0.10 on POLAR validation and E-FPDS validation. Measures are as in the earlier reports.

**Gates, against the current detector at 0.40, on each dataset.**

1. At most 0.20 added unmatched boxes per image.
2. No other group loses more than 0.5 points of recall: POLAR sitting, standing and other, and
   E-FPDS not fallen.

**Selection.** The score is the mean of E-FPDS fallen recall and POLAR lying recall. Take the
highest score that passes both gates. Within 1 point, prefer head-only, then POLAR-only data,
then the higher threshold. The choice is frozen in `research/lying-detector/selection.json`
before test is read. If nothing passes, test is not opened for this work.

**Test, once.** After selection, the chosen recipe is also trained with seeds 43 and 44. All
three seeds are scored at the frozen threshold, against `U40` and `R30` from the current detector:

- E-FPDS test: fallen and not fallen recall, unmatched boxes, boxes on frames with nobody, and
  fallen F1 for the head, crop model and aspect rule on detector boxes.
- POLAR test: recall per class, unmatched boxes, and the head's macro and lying F1 on detector
  boxes.
- AIDER: person boxes per image by scene, as an upper bound on false positives.
- Paired image-bootstrap differences against `U40` and `R30` for fallen and lying recall.

If a whole-network candidate is chosen, its features differ, so the posture heads are retrained
with their frozen recipe and five seeds before posture is scored on test.

**Questions, answered either way:**

1. Does one fine-tuned pass recover lying people on POLAR and E-FPDS?
2. How close does it come to `R30`?
3. What does it cost in false boxes, including on AIDER's disaster scenes?
4. Does posture on its boxes hold up?

**Written after selection and before test.** Stage 1 chose `head-polar-fpds` at 0.10, so stage 2
did not run. Seeds 43 and 44 are also scored on validation at every threshold; that is for
reporting only and changes no choice. `U40` and `R30` of the current detector are run again on
test only to save per-person outcomes for the paired differences, and must reproduce the earlier
reports. The fine-tuned detector's own files also hold its 0.40 row, because the evaluator always
scores it. That row is not the frozen option and is not compared with anything.

Results: [`docs/LYING_DETECTOR_RESULT_EN.md`](../../docs/LYING_DETECTOR_RESULT_EN.md).

## Limits fixed in advance

E-FPDS test motivated this work, and its `U40` and `R30` results were known, though no result
of a fine-tuned detector was. Results for candidates trained on E-FPDS are within one dataset's
style of camera and room. Rotated training images have gravity pointing sideways, which real
frames do not. POLAR's pseudo-labels come from the detector being retrained. Selection uses one
seed. The fine-tuned weights derive from AGPL-3.0 weights and from E-FPDS, whose page states no
license, so they stay local and are not distributed.

## Run

Weights, training data and per-person outcomes stay local. `train-index.json` lists the images.

```bash
python training/lying_detector/prepare_train.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --fpds public-data/fpds-train/train --out runs/detector/train-index.json
python training/lying_detector/train_detector.py --index runs/detector/train-index.json --weights models/yolo26n.npz --sources polar fpds --scope head --out runs/detector/head-polar-fpds-seed42 --seed 42
python training/lying_detection/collect_detections.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights runs/detector/head-polar-fpds-seed42/yolo26n.npz --split val --out runs/detector/head-polar-fpds-seed42/val.npz --upright-only
python training/lying_detection/score_options.py --detections runs/detector/head-polar-fpds-seed42/val.npz --options U40 U30 U25 U20 U15 U10 --out research/lying-detector/validation/head-polar-fpds-polar.json
python training/external_validation/evaluate_fpds.py --data public-data/fpds/valid --weights runs/detector/head-polar-fpds-seed42/yolo26n.npz --options U40 U30 U25 U20 U15 U10 --no-posture --out research/lying-detector/validation/head-polar-fpds-fpds.json
python training/lying_detector/select_detector.py --candidates head-polar head-polar-fpds --folder research/lying-detector/validation --baseline-polar research/lying-detection/selection.json --baseline-fpds research/external-validation/fpds-valid-options.json --out research/lying-detector/selection.json
```

On test, `evaluate_fpds.py` and `score_options.py` take `--dump` to save per-person outcomes,
`score_aider.py` takes `--options U10`, and `compare_detectors.py` builds
`research/lying-detector/test/comparison.json` from those files. Seed outputs are named
`seed<N>-fpds`, `seed<N>-polar`, `seed<N>-polar-posture` and `seed<N>-aider`.

Try it on a camera with the local weights:

```bash
python webcam_demo.py --posture-head runs/head/multiscale_geometry-seed42/best.safetensors --detector-weights runs/detector/head-polar-fpds-seed42/yolo26n.npz
```
