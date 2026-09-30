# Tiny wound localization pilot

Updated 2026-09-30. Scope: chronic foot-ulcer image segmentation for research.
This model does not classify acute wound mechanisms, scars, internal bleeding or
medical urgency. It is not connected to the live triage-assistance interface.

## Data and provenance

Source: the authors' [FUSeg public research challenge](https://github.com/uwm-bigdata/wound-segmentation/tree/42a272dfe0679f20675e826385925cb7562934b6/data/Foot%20Ulcer%20Segmentation%20Challenge).
Revision `42a272dfe0679f20675e826385925cb7562934b6`. The downloader verifies each
image/mask against its Git blob hash and records SHA-256. Only original training
and validation files were downloaded; no test labels were obtained.

The audit retains 786 training and 199 validation images after 25 exact/pixel
duplicates are excluded, with validation taking precedence. Patient identifiers
are unavailable; patient/scene independence is not established. Near-duplicate
and clinical label review remain pending. No source images are published here.

The source explicitly invites participation in its open research challenge.
An explicit commercial redistribution license was not established from the
source documentation. This is a local research pilot; do not treat its existence
as permission to ship the dataset or derived artifacts commercially.

## Model and results

The model uses the first four MobileNetV3-Small feature blocks, initialized from
ImageNet, plus a small spatial segmentation head. It has **13,977 parameters**.
Input is RGB resized directly to 256×256; ImageNet normalization is internal.
The output is a wound probability map, thresholded at 0.5.

| Experiment | Selection set | Mean Dice | Mean IoU |
|---|---|---:|---:|
| Frozen features, 12 head epochs | 199 validation images | 0.58654 | 0.45611 |
| Full fine-tuning, 12 epochs, BatchNorm statistics fixed | Same validation images | 0.64697 | 0.51831 |

Fine-tuned validation pixel precision is 0.74457 and recall 0.64822. These are
pixel metrics, not patient-level sensitivity. Validation selected the checkpoint;
there is **no independent test estimate**. Small size alone does not justify
field use. The model is only a baseline for subsequent data and architecture
experiments, not evidence that 14k parameters are sufficient for deployment.

Training uses seed 42. The baseline learns its head at AdamW 0.001; fine-tuning
uses AdamW 0.0001, synchronized horizontal image/mask flips, modest brightness
augmentation and BCE + Dice loss. Both preserve the original split boundaries.

## Reproduction

```sh
python training/wounds/download_fuseg.py --tree /path/source-tree.json --out /path/fuseg
TORCH_HOME=/path/torch-cache python training/wounds/pilot.py \
  --data /path/fuseg --out /path/wound-head --epochs 12
python training/wounds/finetune.py --data /path/fuseg \
  --run /path/wound-head --out /path/wound-finetune --epochs 12
python training/wounds/export.py --data /path/fuseg \
  --run /path/wound-finetune --out /path/wound-coreml
```

Obtain `source-tree.json` from the GitHub tree API for the pinned revision with
`recursive=1`. The downloader refuses a different revision.

Core ML FP32/FP16 results are recorded separately after actual evaluation. Mac
prediction timings exclude preprocessing/camera and must not be called iPhone
latency. The app retains only the previously selected posture and blood models.


## Core ML verification

| Candidate | Package bytes | Validation Dice | Binary pixel agreement vs PyTorch |
|---|---:|---:|---:|
| FP32 | 77,474 | 0.64697 | 100% |
| FP16 | 52,559 | 0.64673 | 99.979% |

FP16's maximum single-pixel probability drift was 0.25081 despite the small
aggregate Dice change; both artifacts are retained for research. FP32 is the
numerical reference. These results cover the 199 validation images on Mac CPU,
not field images or device measurements. Neither candidate is enabled in the app.
