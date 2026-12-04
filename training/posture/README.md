# Posture proxy pilot

This separate research pipeline trains a small RGB person-crop classifier using
POLAR's original action annotations. It does not replace the webcam heuristic,
implement a shared YOLO posture head, or infer clinical urgency. Classes in output
order: `lying`, `sitting`, `standing`, `other`. The six remaining source actions
(including walking/running) map to `other`, which is not an out-of-distribution
or uncertainty detector.

## Environment

Use a separate Python 3.12 environment; measured package versions are recorded in
`research/posture-pilot/environment.txt`. Core ML conversion/runtime needs macOS.
Do not mix these dependencies with the MLX webcam environment without testing.

## Data and reproducibility

Original: Ma, Wentao; Liang, Shuang (2021), POLAR: Posture-level Action Recognition
Dataset, Mendeley Data V1, https://doi.org/10.17632/hvnsh7rwz7.1 (declared CC BY 4.0).
Mirror: https://huggingface.co/datasets/sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset
revision `19442e2dc5771c362f97074002bc3b7d4a694b55`, `POLAR.zip`.
Expected SHA256: `62daf3a8c6adc2959deddba077500221e1a8607d5328862950dd8ea7737c03ab`.

The mirror's README class order is wrong. The archive YAML and original JSON
agree; this pipeline uses the JSON action names directly. Source asset IDs,
pixel/file hashes and perceptual hashes group duplicate images before selecting
crops. It retains one image per cluster, prioritizing test, validation, then train.
Existing splits are preserved. Subject/session separation cannot be established.

The source includes stock-image filenames/watermarks and visibly ambiguous labels.
The stated dataset license is not an independent audit of underlying image rights.
We publish no source images. This pilot does not establish commercial deployment
rights or clinical/field accuracy. See the results report for the visual spot-check.

```bash
python training/posture/prepare.py --zip /data/POLAR.zip --out /data/polar-v1
python training/posture/train.py --data /data/polar-v1 --out /runs/posture-v1 --device mps
python training/posture/evaluate.py --data /data/polar-v1 --checkpoint /runs/posture-v1/best.pt --split val --out /runs/posture-v1/val.json
python training/posture/export_coreml.py --checkpoint /runs/posture-v1/best.pt --out /exports/posture-v1
python training/posture/evaluate_coreml.py --data /data/polar-v1 --model /exports/posture-v1/posture-fp32.mlpackage --split val --out /runs/posture-v1/w8-val.json
```

Select checkpoint and compression using validation only. Initial engineering gate:
no more than 1 percentage point loss in macro F1 or any class recall versus the original PyTorch/FP32 reference.
Prefer the smallest passing export. Freeze the choice before running `--split test`.
This gate is not a clinical threshold. A single seed and noisy proxy labels limit
conclusions. The held-out test is reserved for final reporting, not tuning.

## Architecture and input contract

MobileNetV3-Small ImageNet features (927,008 parameters), global average pooling,
576→128→4 head, 1,001,380 total parameters. Train the head for 15 epochs on frozen
features, then fine-tune the last four feature blocks for 8 epochs. Choose highest
validation macro F1 across all epochs. Seed 42. Brightness/contrast and horizontal
flips only; no vertical flips or rotations that could alter posture meaning.

Crop the supplied person box using floor(min)/ceil(max); RGB. Resize proportionally
with bilinear interpolation to fit 160×160, centered, padding RGB(114,114,114).
PyTorch input: float NCHW in [0,1]. Core ML input: RGB image160×160, with 1/255
scaling embedded. ImageNet normalization is embedded in both models. Do not add
it twice. Core ML `probabilities` output is [1,4], in the class order above.

A person detector is required separately. Reported classification accuracy uses
annotated boxes, not predicted boxes, and excludes missed people. Runtime cost
scales with the number of person crops. This is a lightweight crop baseline,
not the single-pass SENTINEL-Net architecture proposed in the roadmap.

## Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

Covers letterboxing, metric calculation, model/checkpoint roundtrip, source asset
grouping, ambiguous/invalid annotations, and transitive duplicate clusters.
