# Single-pass posture head

A small MLX head reads RoI features from the YOLO26n neck, so one forward pass
yields person boxes and the posture of each box. This is the first step toward the
proposed SENTINEL-Net. It is a research proxy, not clinical triage: classes are
POLAR action annotations (`lying`, `sitting`, `standing`, `other`), and `other` is
not an unknown-state detector.

Not implemented here: the seven-class taxonomy (POLAR has no such labels), backbone
fine-tuning, HRNet privileged learning, temporal smoothing, Core ML export. A keypoint
teacher was tested later in [`training/privileged_head/`](../privileged_head/README.md).

## Protocol, fixed before any head result was seen

**Data.** The audited `polar-v1` manifest used by the crop pilot: 4,800 train,
1,000 validation, 1,200 test, balanced by class. Same boxes, same labels.

**Backbone.** `yolo26n.npz` (COCO) frozen, so detection output is unchanged.

**Variants compared on validation only:**

| Name | Input | Layers |
|---|---|---|
| `blueprint` | P5 RoI, global average | MLP 256→128→4, as drawn in the paper blueprint |
| `multiscale` | P3+P4+P5 RoI, 7×7 | 1×1 conv to 32, flatten, 128→4 |
| `multiscale_geometry` | as above, plus box log aspect ratio and log relative area | same |

**Training, identical for all:** AdamW lr 0.002, weight decay 0.01, label smoothing
0.05, batch 128, 30 epochs, dropout 0.3, per-channel feature standardization from
the training split, horizontal flip as the only augmentation. Each run keeps its
best epoch by validation macro F1. Seeds 42–46.

**Selection.** Highest mean validation macro F1 across the five seeds. The choice is
recorded in `selection.json` before the test split is opened for any head, and only
the selected variant is evaluated on test. No hyperparameter search.

**Comparison.** The crop classifier in `training/posture/`, also retrained with
seeds 42–46, on the same test crops. Two conditions: annotated boxes, and boxes
from the detector at the demo's threshold (0.40) with misses counted as errors.

**After the freeze.** Masking evaluation images to separate person from scene
(`diagnose_context.py`) was added once validation scores looked high. It selects nothing.

Results: [`docs/POSTURE_HEAD_RESULT_EN.md`](../../docs/POSTURE_HEAD_RESULT_EN.md).

## Reproduce

Use the Python 3.12 environment in `research/posture-head/environment.txt`. Run from the
repository root, after `training/posture/prepare.py`, and repeat training and evaluation
for each variant and each of seeds 42–46. Crop runs come from `training/posture/train.py`
with `--seed`, evaluated on the same split.

```bash
python training/posture_head/extract_features.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --out public-data/polar-v1-head
python training/posture_head/train_head.py --features public-data/polar-v1-head --variant multiscale_geometry --seed 42 --out runs/head/multiscale_geometry-seed42
python training/posture_head/evaluate_head.py --features public-data/polar-v1-head --data public-data/polar-v1 --checkpoint runs/head/multiscale_geometry-seed42/best.safetensors --split val --out runs/head/multiscale_geometry-seed42/val.json
python training/posture_head/evaluate_detected.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --split test --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out runs/head/detected-test.json
python training/posture_head/compare_seeds.py --split test --heads runs/head/multiscale_geometry-seed* --crops runs/posture-v1 runs/posture-v1-seed* --out runs/head/comparison-test.json
python training/posture_head/diagnose_context.py --zip public-data/polar/POLAR.zip --data public-data/polar-v1 --weights models/yolo26n.npz --split test --heads runs/head/multiscale_geometry-seed* --out runs/head/context-test.json
python benchmarks/benchmark_posture_head.py --data public-data/polar-v1 --weights models/yolo26n.npz --head runs/head/multiscale_geometry-seed42/best.safetensors --crop-model exports/posture-v1/posture-fp32.mlpackage --out runs/head/latency.json
```

Live demo with the learned head instead of the aspect-ratio rule:

```bash
python webcam_demo.py --posture-head runs/head/multiscale_geometry-seed42/best.safetensors
```

## Input contract

Same letterbox as the detector: RGB, longest side 640, padded with 114 to a multiple
of 32, scaled to [0, 1], NHWC. Boxes are mapped from image pixels to input pixels with
the detector's ratio and padding. RoIAlign samples a 14×14 bilinear grid on each neck
level and averages it to 7×7.
