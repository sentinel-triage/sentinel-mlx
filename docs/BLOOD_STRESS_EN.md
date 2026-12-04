# Blood image-corruption check

2026-09-30. Model: selected public Blood-W8 Core ML reference. This is a paired
software stress check, not a war/disaster, night-camera or clinical validation.

The same first 100 sorted validation images are processed at confidence 0.25,
NMS IoU 0.7 and match IoU 0.5. There are 77 unique annotated boxes and 65 negative
images. The small subset is not representative of the whole validation set.
Coordinates are unchanged by the photometric transformations. No test set or
training data is altered, and no threshold is selected from these results.

| Input | TP / FP / FN | Recall | Precision | Negative images with alarms |
|---|---|---:|---:|---:|
| Original | 62 / 30 / 15 | 80.52% | 67.39% | 4 / 65 |
| Brightness × 0.3 | 61 / 29 / 16 | 79.22% | 67.78% | 5 / 65 |
| Gaussian blur, radius 2 px | 47 / 6 / 30 | 61.04% | 88.68% | 2 / 65 |
| JPEG quality 35 | 64 / 27 / 13 | 83.12% | 70.33% | 3 / 65 |

Blur reduced recall by 19.48 percentage points on these images. Higher precision
under blur reflects fewer detections and does not offset the additional misses.
The result motivates future blur-aware training and device focus/motion checks.
Artificial darkness does not reproduce sensor noise or prove night performance;
this RGB app also has no thermal imaging capability. Compression improving this
small sample is not evidence that compression generally improves detection.

Reproduce with `training/evaluate_stress.py`; machine-readable results and image
hashes are in `research/blood-expanded/validation-stress.json`. Timings are Mac
prediction-loop times, not end-to-end iPhone latency.
