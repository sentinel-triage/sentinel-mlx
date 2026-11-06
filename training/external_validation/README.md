# Validation outside POLAR

Everything so far was measured on POLAR's stock photographs. This work asks whether the
results survive on disaster-like imagery, with no training and no change to any model,
threshold or option.

## Protocol, fixed before any result of this work was seen

**Frozen models.** YOLO26n COCO weights, options `U40` and `R30`, the five
`multiscale_geometry` posture heads, the five crop classifiers. Nothing here selects or
tunes anything, so every score is reported whether or not it flatters the models.

**C2A, test split.** Synthetic: people from LSP and MPII pasted on UAV disaster scenes. Its
pose labels map to the POLAR classes used so far: `lying`, `sitting`, `upright` to `standing`,
and `bent` and `kneeling` to `other`.

- Detection recall per class, greedy one-to-one matching at IoU ≥ 0.5, for `U40` and `R30`.
- Macro F1 for head and crop model, on annotated boxes and on detector boxes with misses as
  errors, five seeds.
- The same detection recall split by annotated box size in input pixels, since C2A people are
  far smaller than POLAR's.

**AIDER, all classes.** Real aerial disaster and normal scenes with no person annotations.
Person boxes per image for `U40` and `R30`, by scene type. Scenes can contain real people, so
this is an upper bound on false positives, and a random sample of boxes is inspected by eye.

**SARD** is real drone footage of actors simulating injured people. Its file is limited to
IEEE DataPort subscribers, so it joins this protocol unchanged only if the authors provide it.

**FPDS (E-FPDS, University of Alcalá), test split.** Added after the AIDER and C2A results and
before any FPDS result, because SARD turned out to need a paid subscription. It is the first
test near the intended camera: real people on the floor, filmed from about 76 cm, mostly
indoors, labeled fallen or not fallen. Same frozen models, and its authors' rule that test is
for reporting only is met, since nothing is tuned.

- Detection recall for fallen and not fallen people, one-to-one at IoU ≥ 0.5, `U40` and `R30`.
- Boxes per image that match no annotated person, for both options.
- The `lying` class against the fallen label: recall, precision and F1 on annotated boxes and
  on detector boxes with misses as errors, for head, crop model and aspect rule, five seeds.
- How often not-fallen people are called `lying`. That label includes people lying on a sofa
  or bed, so some of these are not errors.

**Questions, answered in the report either way:**

1. Is the recall gap between lying and upright people also present here?
2. Does `R30` still raise lying recall, and by how much?
3. How many extra person boxes does `R30` add on disaster scenes?
4. Does the head still beat the crop model?

FPDS frames come from short sequences with few actors, so frames are not independent and the
image bootstrap understates uncertainty.

**After the C2A result.** Overlays showed annotation boxes spanning several people, so
`diagnose_c2a_boxes.py` was added to separate that from detection errors. It selects nothing.

Results: [`docs/EXTERNAL_VALIDATION_RESULT_EN.md`](../../docs/EXTERNAL_VALIDATION_RESULT_EN.md).

## Limits fixed in advance

These are drone views, while SENTINEL targets a responder's handheld or head-worn camera. C2A
people are pasted onto backgrounds, so results may reflect compositing artifacts. C2A has no
license file; images are used for evaluation only and not redistributed. AIDER is CC BY 4.0.
