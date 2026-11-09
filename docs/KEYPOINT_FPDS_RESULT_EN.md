# Keypoint classifiers on E-FPDS — results

Date: 8 November 2026. Research baseline, not deployment approval and not clinical triage.

## Summary

In the manuscript's first study, classifiers on YOLO26n-pose keypoints were well ahead of the
aspect-ratio rule on POLAR. They had been cross-validated inside POLAR's test split and had run
nowhere else. Here they ran on E-FPDS, trained on POLAR alone. The
[protocol](../training/keypoints/README.md) was fixed before any keypoint result on E-FPDS, and
test was scored once. "Fallen F1" counts a person the detector missed as an error.

- **The advantage over the aspect rule does not carry over.** On the same pose boxes at threshold
  0.40, the rule's fallen F1 was 79.5% and the MLP's
  74.9%, a difference of −4.6 (−6.5 to −2.9) points for
  the MLP. Among people the pose model found it was 94.0% against
  89.2%. Logistic regression and the hand-set keypoint rule were lower still.
- **The pose model finds more people on the floor than the default detector, and many fewer others.**
  At 0.40 it found 72.9% of fallen people against 55.0%, +17.9 (12.7 to 23.1)
  points. It found 60.0% of not fallen people against 89.0%, −29.0 (−32.9 to −25.1).
  The loss is mostly distant standing people in one split.
- **The MLP beats the posture head on `U40`, because of the boxes.** Fallen F1 was
  74.9% against 67.0%, +8.0 (3.0 to 12.8) points. Since the aspect
  rule does better than the MLP on those same boxes, the gain comes from the pose model's detections and
  not from the keypoints. The missed not fallen people also flatter this F1, as they cannot be called lying.
- **It stays behind the rotated views and the fine-tuned detector.** The MLP reached
  74.9% at 0.40 and 80.1% at 0.25. The head reached 86.3% on `R30` and
  87.6% on the fine-tuned detector, which also find far more not fallen people.
- **The original models were not saved, so these are refits.** The refit reproduced the manuscript's
  cross-validated MLP: macro F1 0.851 against 0.853 (0.838 to 0.867), with the same 133 people unmatched.

## Is the refit the same classifier?

The manuscript's design: POLAR test, three classes, 5-fold cross-validation, threshold 0.40, misses
counted as errors. The pre-declared check was the MLP's macro F1 inside the manuscript's interval.

| | Manuscript | Refit |
|---|---:|---:|
| People | 2,655 | 2,643 (duplicates removed) |
| Unmatched by the pose model | 133 | 133 |
| MLP macro F1 | 0.853 (0.838–0.867) | **0.851** |
| MLP recall, standing / sitting / lying | 0.923 / 0.855 / 0.704 | 0.918 / 0.847 / 0.711 |
| MLP lying precision | 0.893 | 0.897 |
| LR macro F1 | 0.847 (0.834–0.861) | 0.849 |
| Keypoint rule macro F1 | 0.683 (0.664–0.702) | 0.707 |

The hand-set rule came out above its interval, with sitting recall 0.616 against 0.550, and its
lying recall 0.542 against 0.522 (0.484–0.560). The manuscript does not say how low-confidence knees were handled.
Knees only separate sitting from standing, so this cannot change a lying call on E-FPDS.

## Held-out POLAR

This is the score the first study did not have. The classifiers were fitted on the 4,800 training
people of the crop manifest and scored on its 1,200 test people, in four classes, misses as errors.
Different classes and data from the manuscript's 0.853, so the two should not be subtracted.

| | Macro F1 % | Lying F1 % |
|---|---:|---:|
| MLP, pose at 0.40 | 77.2 ± 0.4 | 78.3 |
| MLP, pose at 0.25 | 77.8 ± 1.2 | 80.2 |
| LR, pose at 0.40 | 72.4 | 76.8 |
| Aspect rule, pose boxes at 0.40 (cannot say `other`) | 42.5 | 63.7 |
| Head on `U40` | 79.2 | 78.1 |
| Crop model on `U40` | 75.0 | 78.4 |
| Head on `R30` | 80.8 | 83.9 |

No interval was computed for these differences.

## E-FPDS test: 973 frames, 391 fallen and 830 not fallen people

The classifiers never saw E-FPDS. Lying counts as fallen.

| Detector | Passes | Fallen recall % | Not fallen recall % | Unmatched boxes per image |
|---|---:|---:|---:|---:|
| Pose, 0.40 | 1 | 72.9 | 60.0 | 0.023 |
| Pose, 0.25 | 1 | 79.8 | 64.0 | 0.048 |
| Default, `U40` | 1 | 55.0 | 89.0 | 0.050 |
| Rotated views, `R30` | 3 | 91.6 | 95.2 | 0.080 |
| Fine-tuned, 0.10 | 1 | 84.8 | 91.2 | 0.160 |

Fallen F1 %, misses as errors:

| Boxes | MLP | LR | Keypoint rule | Aspect rule | Head | Crop model |
|---|---:|---:|---:|---:|---:|---:|
| Pose, 0.40 | **74.9** | 73.9 | 73.8 | 79.5 | – | – |
| Pose, 0.25 | 80.1 | 79.0 | 78.1 | 83.7 | – | – |
| `U40` | – | – | – | 68.0 | 67.0 | 64.8 |
| `R30` | – | – | – | 89.2 | 86.3 | 86.1 |
| Fine-tuned, 0.10 | – | – | – | 89.0 | 87.6 | 85.5 |

MLP seed spread was ±1.3 at 0.40 and ±1.1 at 0.25.

Among people the pose model found:

| Fallen vs not fallen | MLP, 0.40 | Aspect rule, 0.40 | MLP, 0.25 | Aspect rule, 0.25 |
|---|---:|---:|---:|---:|
| Fallen F1 % | 89.2 | 94.0 | 90.4 | 94.0 |
| Fallen recall % | 87.3 | 96.1 | 89.5 | 96.2 |
| Lying precision % | 91.1 | 91.9 | 91.3 | 92.0 |

Paired differences, image bootstrap, points. Frames come from short sequences with few actors, so
these intervals are too narrow.

| Comparison | At 0.40 | At 0.25 |
|---|---:|---:|
| MLP − aspect rule, same pose boxes, misses as errors | −4.6 (−6.5 to −2.9) | −3.6 (−5.2 to −2.1) |
| MLP − aspect rule, same pose boxes, found people only | −4.8 (−6.8 to −3.0) | −3.7 (−5.4 to −2.1) |
| MLP − head on `U40` | +8.0 (3.0 to 12.8) | +13.2 (8.5 to 17.8) |
| MLP − aspect rule on `U40` | +6.9 (2.2 to 11.7) | +12.1 (7.5 to 16.8) |
| Pose − `U40`, fallen recall | +17.9 (12.7 to 23.1) | +24.8 (19.8 to 29.8) |
| Pose − `U40`, not fallen recall | −29.0 (−32.9 to −25.1) | −25.1 (−29.1 to −21.2) |

## Who the pose model misses

Post hoc, at 0.40, selecting nothing. Recall %, pose against `U40`:

| Split | Fallen people | Pose | `U40` | Not fallen people | Pose | `U40` |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 104 | 81.7 | 52.9 | 3 | 100.0 | 100.0 |
| 5 | 49 | 53.1 | 44.9 | 704 | 57.0 | 92.8 |
| 6 | 42 | 54.8 | 69.0 | 0 | – | – |
| 7 | 15 | 93.3 | 60.0 | 39 | 97.4 | 84.6 |
| 8 | 181 | 75.7 | 55.2 | 84 | 66.7 | 59.5 |

Split 5 holds 704 of the 830 not fallen people. 266 not fallen people were found by `U40` and not by the pose
model, and 25 the other way round. Those the pose model missed have a median height of 14.2% of the frame, against
37.5% for those it found. 251 of the 332 misses had no box at all in the frame. The nine sampled misses from split 5
that the author checked against the AI assistant's description all showed people upright at the far end of a corridor. In the AI assistant's look, the one from split 8 showed a person in a dark doorway. On E-FPDS validation, the same model at 0.40 found
87.9% of not fallen people, so this depends on the scenes.

For fallen people, the pose model found 97 that `U40` missed and missed 27 that `U40` found.

## Verification

- `tests/test_keypoints.py` covers the features, the hand-set rule, matching at each threshold, frames
  without detections, miss accounting and the classifier recipes.
- The pose weights match the SHA-256 published with Ultralytics assets v8.4.0, and their pickle
  references only `torch`, `ultralytics`, `collections` and the built-in `set`.
- The rerun of the head, crop model and aspect rule on `U40`, for per-person predictions, reproduced the
  earlier E-FPDS report exactly.
- People were aligned with that run by frame name and fallen label.
- The code was rehearsed on E-FPDS validation. Nothing was chosen from it.

## Limits

- **These are refits of models that were not saved.** Whether they match the originals weight for weight
  cannot be checked, only that the scores match. Ultralytics was 8.4.153 here and 8.4.178 in the manuscript, PyTorch 2.14.0 and 2.14.1.
- **F1 flatters the pose model.** Not fallen people it misses cannot become false alarms. Read F1 with the
  not fallen recall beside it.
- **Split 5 dominates the not fallen group.** The drop in recall comes largely from people far down a corridor in that split.
- **E-FPDS is mostly actors indoors, with a low camera.** No real casualties and no disaster scenes.
- **Pose on rotated views and a fine-tuned pose model were not tried.** The fine-tuned detector has no keypoints.
- **Not in MLX and not on iPhone.** The pose model ran in PyTorch on CPU. Speed was not measured here.
