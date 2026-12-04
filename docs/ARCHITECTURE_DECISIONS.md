# Architecture Decision Records

Major architectural decisions made during the 7-day build window of the webAI
YOLO26 MLX Build Challenge. ADR format: context, options considered, decision,
rationale, tradeoff.

---

## ADR-001 · Single-file Python deliverable

**Context.** 7-day build window for a hackathon demo, not a maintained product.

**Options considered.** Multi-module package (`app/inference`, `app/ui`, `app/triage`); single-file script.

**Decision.** Single file (`webcam_demo.py`).

**Rationale.** A one-file deliverable is auditable end-to-end in under five minutes. Module boundaries impose cognitive cost without proportional value at this scale.

**Tradeoff.** Won't scale past ~500 lines. Acceptable for a demo; the roadmap notes a refactor as the first step toward productisation.

---

## ADR-002 · Synchronous single-thread capture loop

**Context.** Camera capture and inference on macOS 26 with OpenCV's AVFoundation backend.

**Options considered.** Async pipeline (FastAPI + WebSocket + ThreadPoolExecutor for camera); synchronous loop (`while True: cap.read() -> model.predict()`).

**Decision.** Synchronous loop.

**Rationale.** An async pipeline with camera capture in an executor thread surfaced intermittent SIGTRAP crashes on macOS 26, caused by OpenCV's `CaptureDelegate` releasing CoreFoundation objects from a non-main thread. The crash trace consistently bottomed out at `CFRelease` from `cv2.abi3.so -[CaptureDelegate captureOutput:...]`. The synchronous loop sidesteps the issue entirely while sustaining 16 FPS at 720p on an M4.

**Tradeoff.** No backend/frontend separation, no remote control surface. Acceptable: the demo is a single end-user application, not a deployed service.

---

## ADR-003 · Heuristic posture classifier

**Context.** Triage classification logic with a 7-day timeline and uncertain dataset availability.

**Options considered.** Fine-tune YOLO26 head on a triage-specific posture dataset; bounding-box aspect-ratio heuristic with three thresholds.

**Decision.** Heuristic (`height / width` against {1.6, 1.0}).

**Rationale.** An attempted fine-tune on a 5,688-image Roboflow posture dataset collapsed early in training (loss to zero by epoch 2, mAP 0.0 throughout 8 epochs); without time to diagnose dataset/loss-function issues, the heuristic is explainable, deterministic, and good enough to validate the user experience. The classification logic is one function (`classify_posture`) that any reviewer can audit in five seconds.

**Tradeoff.** The heuristic fails when the detected bounding box does not cover the full body — e.g., webcam close-ups where only the upper body is visible. Documented in the README and addressed in the roadmap.

---

## ADR-004 · `yolo26n` model variant

**Context.** Trading model quality vs inference latency on Apple M4.

**Options considered.** `yolo26n` (nano, 3.3M params); `yolo26s/m/l/x` (larger); a fine-tuned custom model.

**Decision.** `yolo26n` pretrained.

**Rationale.** Person detection is COCO class 0 — pretrained YOLO26 handles it well without domain-specific fine-tuning. The nano variant sustains the demo's primary UX constraint (real-time framerate) at about 16 FPS on 720p input on an Apple M4 (single session).

**Tradeoff.** Lower recall on partially-occluded or distant subjects vs `yolo26s/m`. Acceptable for the demo scenario.

---

## ADR-005 · OpenCV overlay rendering for the dashboard UI

**Context.** A dark dashboard look within a single-file deliverable.

**Options considered.** PySide6 / Tkinter native window with proper layout; HTML+JS browser UI driven via WebSocket; OpenCV `imshow` with overlay-rendered UI.

**Decision.** OpenCV `imshow` with overlay rendering.

**Rationale.** Keeps the entire pipeline in one file with one dependency stack. A native UI toolkit would add ~50 MB and rendering complexity for marginal demo benefit. The browser UI option was independently ruled out by ADR-002.

**Tradeoff.** OpenCV graphics primitives are limited — no rounded corners, no antialiased fills beyond what is computed manually. Acceptable for the intentionally angular "ops dashboard" aesthetic.

---

## ADR-006 · Apache 2.0 license (superseded by ADR-006b, 2026-11-09)

**Context.** Code licensing for public release.

**Options considered.** MIT, Apache 2.0, GPL-3.0.

**Decision.** Apache 2.0.

**Rationale.** Apache 2.0 provides explicit patent grant in addition to MIT's permissive terms, which matters for any downstream commercial use. GPL-3.0 ruled out as too restrictive for the intended use case.

**Tradeoff.** Slightly longer license header than MIT. Negligible.

## ADR-006b · AGPL-3.0, shared on request (2026-11-09)

**Context.** The restricted license proposed on 2026-10-18 and described in the manuscript conflicts with the project's dependencies. The demo and evaluation code import `yolo-mlx` (AGPL-3.0-only) and Ultralytics (AGPL-3.0). AGPL section 5(c) requires the whole work to be licensed under the AGPL to anyone who comes into possession of a copy, and section 10 forbids further restrictions.

**Options considered.** AGPL-3.0, a restricted license backed by commercial terms from webAI and Ultralytics, Apache 2.0.

**Decision.** AGPL-3.0-only. The repository stays private and the code is shared on reasonable request, including for peer review.

**Rationale.** Owner decision. It is the only option consistent with the dependencies that needs no agreement with third parties, and it still rules out closed-source reuse of the whole work.

**Tradeoff.** Anyone who receives a copy may redistribute it under the AGPL, so access is no longer controlled once the code is shared. Copies obtained under earlier commits keep Apache 2.0. Datasets and third-party weights keep their own terms. This decision has not been reviewed by a lawyer.

---

## ADR-007 · Datasets under controlled access and a research license (2026-12-01)

**Context.** The project will release two datasets: SENTINEL-Bench, built from the study's own
outputs on public data, and SENTINEL-MCI, footage of consenting volunteers to be collected. The
owner wants use restricted to licensees for now, and evidence of who uses the data.

**Options considered.** Private repository; public under CC BY 4.0; public page with access requests
reviewed by the author, under a custom research license.

**Decision.** Public page on Hugging Face with manually reviewed access requests, under the SENTINEL
Research Data License 1.0 (`sentinel-data/LICENSE-DATA.md`): non-commercial research and education,
no redistribution, attribution, no re-identification, no clinical use, no surveillance or targeting.
Commercial use needs a separate written license. The code repository stays private under
AGPL-3.0-only (ADR-006b).

**Rationale.** A private repository leaves no trace of use by others. CC BY would give up control of
commercial use and of footage of people. Reviewed requests keep control and record each user.

**Scope of the license.** It covers only the owner's own work: identifiers, baseline boxes, scores,
annotations, the evaluators and, later, the footage. E-FPDS, POLAR and AIDER images and labels are
never distributed; users score against their own copies. The evaluators (`sentinel_bench.py`,
`sentinel_mci.py`) are original code by the owner that imports neither `yolo-mlx` nor Ultralytics,
so they can be licensed with the data. This reading has not been reviewed by a lawyer.

**Tradeoff.** A custom license is less familiar than CC BY, and some institutions take longer to
approve it. Commercial licensing of SENTINEL-MCI is possible only for frames whose participants all
consented to it (consent item E).

---

## What is NOT an ADR

Decisions not material enough to warrant their own ADR, documented here for completeness:

- **No tracking / no IDs across frames.** Each frame is classified independently. Acceptable for the demo; documented in the roadmap as a follow-up.
- **Hardcoded confidence threshold of 0.40.** Conservative default; would be parameterised in a production version.
- **No telemetry, no analytics, no remote logging.** Aligns with the zero-network-egress claim.
