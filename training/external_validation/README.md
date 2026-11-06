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

**SARD** is the closest to real use: drone footage of actors simulating injured people. It
needs an IEEE DataPort login, so it joins this protocol unchanged once it is available.

**Questions, answered in the report either way:**

1. Is the recall gap between lying and upright people also present here?
2. Does `R30` still raise lying recall, and by how much?
3. How many extra person boxes does `R30` add on disaster scenes?
4. Does the head still beat the crop model?

**After the C2A result.** Overlays showed annotation boxes spanning several people, so
`diagnose_c2a_boxes.py` was added to separate that from detection errors. It selects nothing.

Results: [`docs/EXTERNAL_VALIDATION_RESULT_EN.md`](../../docs/EXTERNAL_VALIDATION_RESULT_EN.md).

## Limits fixed in advance

These are drone views, while SENTINEL targets a responder's handheld or head-worn camera. C2A
people are pasted onto backgrounds, so results may reflect compositing artifacts. C2A has no
license file; images are used for evaluation only and not redistributed. AIDER is CC BY 4.0.
