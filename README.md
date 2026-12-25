# SENTINEL

**On-device visual triage AI. Zero network egress.**

Submission for the [webAI YOLO26 MLX Build Challenge — May 2026](https://community.webai.com/t/the-yolo26-mlx-build-challenge-may-2026/16).

> **Watch the 55-second demo:** https://youtu.be/c2v5Mdg5fpw

---

## TL;DR

SENTINEL is a research prototype for on-device person detection and coarse
posture estimation. It estimates **lying, sitting, or standing** from bounding-box
geometry. These estimates do not establish walking ability, injury severity,
or a clinical triage category. Detection confidence is not posture confidence.

Designed for mass-casualty scenarios where network connectivity is unavailable,
compromised, or not allowed: disaster zones, austere medical settings, and
facilities where data must stay on the device.

**Zero network egress, by design.** The entire pipeline runs locally on the
device. The demo video was recorded with WiFi disabled.

---

## Submission details

| | |
|---|---|
| **Track** | Enterprise |
| **Team size** | 2 |
| **Hardware** | MacBook Pro 14-inch (Nov 2024), Apple M4, 32 GB RAM |
| **OS** | macOS 26.3 |
| **Model variant** | `yolo26n` |
| **Measured FPS** | ~16 at 720p |

---

## Why on-device matters

| | Cloud-based vision AI | SENTINEL (on-device) |
|---|---|---|
| Network dependency | Required | None |
| Works in faraday-shielded environments | No | Yes |
| End-to-end latency | 100–500 ms round-trip | < 70 ms local |
| PHI / PII exposure to third parties | Yes | Zero |
| Operates in denied-comms scenarios | No | Yes |
| Subject to cloud-vendor terms / outages | Yes | No |

---

## Posture estimation

YOLO26 detects people (COCO class 0). A geometric heuristic estimates posture:

| Estimate | Aspect ratio (h/w) |
|---|---|
| Standing | > 1.6 |
| Sitting | 1.0–1.6 |
| Lying | < 1.0 |

Partial bodies, perspective and occlusion can make these estimates wrong.
Standing does not establish that someone can walk or has minor injuries.
No medical urgency or triage color is assigned by this demo.

See [the next-phase plan](docs/NEXT_PHASE_PT.md) for data collection, training,
and iPhone deployment. Historical architecture decisions describe the original demo.

---

## Run locally

Requires Python 3.10+, Apple Silicon Mac (M1 or newer), macOS 14+.

```bash
git clone https://github.com/sentinel-triage/sentinel-mlx.git
cd sentinel-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p models
hf download webAI-Official/yolo26n-mlx yolo26n.npz --local-dir models
python webcam_demo.py
```

Press `Q` in the window to quit.

**To verify zero network egress:** disable WiFi before running. The pipeline
continues uninterrupted.

---

## Architecture

Local Python application with an optional temporal tracking module. No services, no servers, no async, no IPC.

| Component | Implementation |
|---|---|
| Detection model | YOLO26-nano (MLX format, `webAI-Official/yolo26n-mlx`) |
| Inference engine | `mlx` 0.30.6 + `mlx-metal` (Apple Silicon GPU/ANE) |
| Camera capture | `opencv-python` 4.13 (AVFoundation backend) |
| Posture classifier | Heuristic (bbox aspect ratio) |
| UI / dashboard | OpenCV overlay rendering |
| Concurrency model | Single-thread synchronous loop |

The complete rationale for these choices is in
[docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md).

---

## Roadmap (post-hackathon)

| | |
|---|---|
| **Fine-tuned posture model** | Replace the aspect-ratio heuristic with a posture classifier trained on triage-specific data (prone, supine, recovery position, seated-slumped, etc.) |
| **Multi-camera fusion** | Aggregate triage state across devices on a local mesh — still zero internet egress |
| **Vital-sign overlay** | Research only; no clinical severity confirmation from video |
| **Spatial audio cueing** | Evaluate alerts for newly detected people with responders |
| **iOS / iPadOS port** | Native camera and UI with a validated Core ML export; requires device testing |
| **Clinical validation pathway** | Engage with relevant regulatory bodies for any production deployment in medical settings |

---

## Team

**[@igoreduardoai](https://github.com/igoreduardoai)** — Engineering and
implementation. Background in healthtech and AI infrastructure.

**[Alexis (Lexi) Armstrong](https://github.com/domainhaus)** — Co-author and
Chief Security Officer (SENTINEL project role): concept and structure, product
and demo direction, security-policy coordination, and advocacy for the project's
open-source release.
Alexis Armstrong — Co-creator, product strategy and operational requirements.
See the [contribution record](docs/LEXI_CONTRIBUTIONS.md) for linked evidence and
research scope.

---

## Disclaimer

> SENTINEL is a research demonstration of on-device computer vision. **It is
> not a medical device.** It is not cleared by the FDA, ANVISA, CE-MDR, or
> any regulatory authority and must not be used for clinical triage decisions.
> Any production deployment in a medical or emergency-response setting would
> require regulatory clearance, clinical validation by qualified medical
> professionals, and integration with appropriate human-in-the-loop safety
> protocols.

---

## License

[GNU AGPL-3.0-only](LICENSE). Copyright (C) 2026 Igor Eduardo.

The demo depends on [`yolo-mlx`](https://github.com/thewebAI/yolo-mlx) (AGPL-3.0-only)
and uses YOLO26 MLX weights from
[`webAI-Official/yolo26n-mlx`](https://huggingface.co/webAI-Official/yolo26n-mlx)
(AGPL-3.0), which derive from [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(AGPL-3.0). The evaluation code also uses Ultralytics. The work as a whole is therefore licensed
under AGPL-3.0-only. Datasets and third-party weights keep their own terms. Copies obtained
under earlier commits keep the Apache 2.0 license they came with.

### License & Commercial Inquiries

- The source code is released under **AGPL-3.0**. **Research software. NOT a medical device.**
- The trained posture weights on Hugging Face require **gated access**: request access with your
  name, organization, and intended use.
- For **commercial licensing** outside AGPL-3.0, or for evaluation inquiries, email
  **studentcnnbd@gmail.com** with your name, organization, and intended use.

Datasets are released separately under controlled access and the SENTINEL Research Data License;
see [`sentinel-data/`](sentinel-data/README.md) and ADR-007.
Third-party material is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and the steps
to open the repository and publish the datasets are in [`docs/RELEASE_CHECKLIST_PT.md`](docs/RELEASE_CHECKLIST_PT.md).

---

## Acknowledgments

- [**webAI**](https://webai.com) and [`yolo-mlx`](https://github.com/thewebAI/yolo-mlx) — for YOLO26-MLX, the AGPL-3.0 MLX-format weights (`webAI-Official/yolo26n-mlx`), the `yolo-mlx` runtime, and the build challenge.
- [**Ultralytics**](https://github.com/ultralytics/ultralytics) — for the YOLO architecture lineage and the AGPL-3.0 YOLO26 weights this project builds on.
- [**Apple MLX team**](https://github.com/ml-explore/mlx) — for making on-device inference this performant on consumer hardware.

---

*Built for the [webAI YOLO26 MLX Build Challenge — May 2026](https://community.webai.com/t/the-yolo26-mlx-build-challenge-may-2026/16). Enterprise track. Co-hosted by webAI, HackAI, and AITX + Antler.*

## Public-data training pilot (September 2026)

See [the measured results](docs/TRAINING_RESULT_PT.md). A local blood-detector fine-tune did not outperform its public source model; a separate compact Core ML prototype preserves the better baseline. This is not an injury-severity classifier.


## Stepwise research deliveries

- [Execution status and next stages (Portuguese)](docs/ROADMAP_EXECUTION_PT.md)
- [Optional ByteTrack IDs and observed posture duration](docs/TEMPORAL_TRACKING_PT.md): install `requirements-tracking.txt`, then run `python webcam_demo.py --track`.
- [Blood pilot weights and evidence](https://github.com/sentinel-triage/sentinel-mlx/releases/tag/blood-pilot-2026-09-16): experimental Core ML W8 export, approximately 2.7 MB. Physical iPhone validation is pending.

Tracking has automated and simulated integration coverage; the live MLX camera
pipeline still needs hardware verification. Posture duration does not determine
clinical urgency. The optional Ultralytics dependency and blood model carry
separate AGPL-3.0 licensing terms; see their documentation before redistribution.

## Posture training pilot (September 2026)

[Measured results](docs/POSTURE_RESULT_EN.md): a 1.00M-parameter MobileNet crop baseline achieved 76.18% macro F1 on 1,200 held-out POLAR crops. The selected Core ML FP32 export is 4.08 MB; smaller tested exports lost too much accuracy. This proxy experiment is not integrated into the live demo and does not establish disaster or iPhone performance.

## Single-pass posture head (November 2026)

[Measured results](docs/POSTURE_HEAD_RESULT_EN.md): a 216K-parameter MLX head on the frozen YOLO26n neck reached 82.67% ± 0.62 macro F1 over five seeds on the same held-out crops, against 77.16% ± 0.64 for the crop baseline. With boxes from the detector the scores were 79.20% and 75.02%. YOLO26n found only 80.0% of lying people, and the head did not improve lying F1 on detected boxes. Run it with `python webcam_demo.py --posture-head <checkpoint>`. This uses four proxy classes from stock photographs and does not establish disaster or iPhone performance.

[Finding lying people](docs/LYING_DETECTION_RESULT_EN.md): detection passes on rotated views at threshold 0.30 raised lying recall from 80.1% to 89.5% on 674 held-out people, at the cost of three detection passes and more duplicate boxes. Enable it with `--rotated-detection`.

[Validation outside POLAR](docs/EXTERNAL_VALIDATION_RESULT_EN.md): on real people on the floor (E-FPDS, camera at about 76 cm) the default detector found 55.0% of fallen people against 89.0% of others, and the rotated passes reached 91.6%. Almost all of that gain comes from the rotated views: the best one-pass threshold chosen on validation reached 66.2%, with more unmatched boxes. On aerial disaster scenes those passes nearly double person boxes, and about half of those they add are not people, so the option stays off by default. On fallen versus not fallen, the aspect-ratio rule beat the posture head. None of this measures a disaster seen from a responder's camera.

[A detector fine-tuned for people on the floor](docs/LYING_DETECTOR_RESULT_EN.md): training only YOLO26n's detection head on POLAR and E-FPDS brought one pass, at threshold 0.10, to 84.8% of fallen people on E-FPDS test, against 55.0% for the default and 91.6% for the rotated passes, and 92.5% of lying people on POLAR against 89.5%. It took 8.3 ms against 25.4 ms on an Apple M4, drew twice as many unmatched boxes as the rotated passes on E-FPDS and fired on flames in aerial fire scenes. It trained on the same dataset family it was tested on, so this is not an independent result, and the weights stay local. Off by default.

[A keypoint teacher for the head](docs/PRIVILEGED_HEAD_RESULT_EN.md): training the head with soft targets from the keypoint MLP, the blueprint's privileged learning, did not improve it. On POLAR test macro F1 moved from 82.67% to 82.92% (+0.25, interval −0.66 to 1.15), and fallen F1 on E-FPDS did not change. The teacher reached 79.5% on validation against the head's 85.5%. The demo keeps the existing head.

[Keypoint classifiers on E-FPDS](docs/KEYPOINT_FPDS_RESULT_EN.md): the keypoint MLP from the first study, refitted on POLAR because the original was not saved, reproduced its POLAR score (macro F1 0.851 against 0.853). On E-FPDS it did not beat the aspect-ratio rule on the same boxes: fallen F1 74.9% against 79.5% at threshold 0.40. The pose model found 72.9% of fallen people against 55.0% for the default detector, and 60.0% of others against 89.0%, mostly losing distant people. Both stayed behind the rotated views and the fine-tuned detector.

## Datasets (December 2026)

[SENTINEL-Bench](sentinel-data/sentinel-bench/README.md) measures how many people on the floor a
person detector finds on E-FPDS, POLAR and AIDER, and how many false boxes it adds, without
redistributing their images or labels. It ships eight baselines (U40, U15, R30, R25, FT10 with three
seeds) and an evaluator that needs only numpy. All 72 of the study's reported values for these
baselines were recomputed from the shipped boxes and matched exactly
(`research/sentinel-bench/reproduction.json`).
[SENTINEL-MCI](sentinel-data/sentinel-mci/README.md) is the planned dataset of simulated
mass-casualty exercises: protocol, consent template, schema and tools are ready, and nothing has
been collected. Both are to be published on Hugging Face with reviewed access requests; neither has
been uploaded.

