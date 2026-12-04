# SENTINEL posture pilot — results

Date: 18 September 2026. Research baseline, not deployment approval.

## Summary

A MobileNetV3-Small crop classifier was trained on public POLAR action annotations.
It has **1,001,380 parameters** and predicts lying, sitting, standing, or other.
The selected Core ML FP32 export is **4,084,749 bytes (4.08 MB)**. It matched the
PyTorch model's predictions on the held-out test. Smaller tested exports failed
the precision-retention gate and were not selected.

This is a crop baseline, not the proposed single-pass YOLO posture head. It has
not been connected to the live webcam demo or measured on iPhone 16/17 Pro.

## Data and training

- POLAR: Ma & Liang (2021), https://doi.org/10.17632/hvnsh7rwz7.1.
- 35,324 source images audited; 304 duplicate/near-duplicate images removed.
- 4,800 training crops, 1,000 validation crops, 1,200 held-out test crops.
- Balanced selection: four classes, 1,200/250/300 crops per class by split.
- Original action names are used; the mirror README has an incorrect class order.
- Original source splits retained; duplicate groups never cross selected splits.
- ImageNet-pretrained MobileNet features; head trained for 15 epochs, then last
  four feature blocks fine-tuned for 8 epochs. Seed 42, 160×160 RGB letterbox.
- Best checkpoint: fine-tuning epoch 4, validation macro F1 **78.04%**.
- Checkpoint and export selected using validation only, before opening test.
- One training seed. No claim of statistical robustness across training runs.

The visual spot-check found ambiguous labels, partial bodies, an illustration
and stock-image watermarks. No systematic human relabeling was performed. Results
measure agreement with the source annotations, not verified physical posture.
See [data audit and rights limitations](POSTURE_DATA_REVIEW_PT.md).

## Held-out results

Four-class test: 1,200 annotated person crops, 300 per class.

| Measure | Result |
|---|---:|
| Accuracy | 76.42% |
| Macro F1 | 76.18% |
| Approximate image-bootstrap 95% interval for macro F1 | 73.93–78.43% |
| Expected calibration error, 10 bins | 5.31% |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Lying | 86.08% | 88.67% | 87.36% |
| Sitting | 75.89% | 71.33% | 73.54% |
| Standing | 72.25% | 83.33% | 77.40% |
| Other | 71.10% | 62.33% | 66.43% |

The bootstrap resamples source images, not known independent people or scenes.
Its interval does not cover labeling errors, subject overlap or domain shift.
Class confidence is not calibrated clinical confidence. Other includes six source
actions, including walking/running; it is not a general unknown-state detector.

### Comparison with the existing geometry rule

For a comparable three-posture subset, exclude ground-truth other: **900 crops**.
The model still predicts all four classes; predicting other counts as an error.

| Method | Accuracy | Macro F1 over three target classes |
|---|---:|---:|
| Bounding-box aspect-ratio heuristic | 68.89% | 68.53% |
| Trained crop model | 81.11% | 84.55% |

These use identical annotated boxes. This excludes person-detection misses and
box errors, so it is not an end-to-end system comparison. Standing recall alone
was slightly lower than the heuristic (83.33% vs 85.00%); the aggregate improvement
does not mean every class improved.

## Compression experiment

Engineering gate: at most 1 percentage point loss in macro F1 and in each class
recall versus the original PyTorch/FP32 reference, using validation only. After
observing FP16 arithmetic loss, the original model was retained as the reference;
we did not relax the threshold. Select the smallest passing export.

| Export | Size, decimal MB | Validation macro F1 | Largest class recall loss | Outcome |
|---|---:|---:|---:|---|
| Core ML FP32 | 4.085 | 78.04% | 0.0 pp | Selected |
| Core ML FP16 | 2.105 | 76.88% | 3.2 pp | Rejected |
| Palette8 / FP16 | 1.155 | 75.79% | 5.6 pp | Rejected |
| Palette4 / FP16 | 0.641 | 27.39% | 71.2 pp | Rejected |
| Per-channel linear8 weights / FP32 | 1.186 | 77.23% | 1.2 pp | Rejected |

Weight compression is not equivalent to integer-only computation. No smaller
export is presented as equivalent. FP32 and PyTorch test confusion matrices
match; probability differences were also checked. The pinned PyTorch version is
newer than coremltools' declared tested range, so actual runtime parity was used
rather than treating successful conversion as sufficient evidence.

## Runtime and verification

Selected Core ML model, Mac CPU predict-only after 20 warmup samples: median
**1.28 ms**, p95 **1.57 ms** per crop. This excludes detection, crop preparation,
camera capture and UI. Cost increases with the number of people. It is not an
iPhone, Apple Neural Engine, sustained-load, battery or full-pipeline benchmark.

Fourteen automated tests passed (six posture/preparation plus eight existing
tracking/integration tests). The selected 7,000 crops were also checked for
cross-split source-image, group, source/pixel hash and crop-hash overlap: none.

## Scope and next work

- Public dataset labels are noisy, and source subjects/sessions are not reliably
  identified. The dataset declares CC BY 4.0, but underlying stock-image rights
  have not been independently verified. Images are not redistributed.
- No disaster, smoke, low-light, casualty, hidden-injury or clinical validation.
- No automatic clinical priority from posture or duration.
- Review posture labels and acquire verifiable scene-separated rescue data.
- Compare HRNet/ViTPose and the shared YOLO head as separate experiments.
- Improve compression with quantization-aware training, then validate the full
  camera pipeline physically on iPhone 16 Pro and 17 Pro.

## Reproduction

See [training instructions](../training/posture/README.md). Exact split metadata,
source hashes, training history, package versions, validation comparisons, frozen
selection and test metrics are in `research/posture-pilot/`. The model package
contains the selected FP32 export, PyTorch checkpoint, preprocessing contract,
attribution and checksums. Experimental release:
https://github.com/sentinel-triage/sentinel-mlx/releases/tag/posture-pilot-2026-09-18
