# Deferred field validation — draft collection protocol

> Superseded on 2026-12-01 by [`sentinel-data/sentinel-mci/PROTOCOL_PT.md`](../../sentinel-data/sentinel-mci/PROTOCOL_PT.md), which keeps these rules and adds the schema, consent template and tools.

Status: preparatory protocol, 2026-09-29. The user explicitly deferred real tests.
No exercise, clinical review, ethics approval or participant study has occurred.

## Separate observable labels

Annotate person boxes and posture (lying, sitting, standing, other/uncertain).
Annotate visible blood, visible wound region and healed cutaneous scar only when
supported by the image and reviewer definitions. Wound appearance and wound
mechanism are separate fields. Never derive internal hemorrhage, injury severity,
triage category or blast mechanism from posture or a blood-colored region.
Simulated blood and moulage must be marked as simulated, never mixed silently
with real injury labels. Uncertain or occluded observations remain uncertain.

## Future acquisition

Use authorized rescue exercises with consenting volunteers and harmless props.
Include upright participants with simulated urgent conditions and lying
participants without injury; visible posture must not encode severity in the
collection design. Include ordinary red objects and clothing as hard negatives.
Record device, resolution, distance, lighting, partial occlusion, motion, scene,
session and pseudonymous subject identifiers. No live fire, explosives, unsafe
smoke or real injury is needed to build a simulation dataset.

Clinical collection and any human study need an applicable institutional review
and a separately agreed protocol. This document does not determine exemption.
No contact or access application has been sent on behalf of the project.

## Annotation and splitting

1. Two qualified reviewers independently annotate the same calibration subset.
2. Record disagreements and adjudication separately; keep original labels.
3. Report agreement for discrete labels and box/mask overlap separately.
4. Assign connected groups of scene/session/subject to one split. No adjacent
   video frames from the same group across train/validation/test.
5. Check exact and perceptual duplicates before frozen split assignment.
6. Select thresholds, architecture and compression on validation only.
7. Lock the independent test before candidate comparison. Retain its failures.

Use `training/pipeline.py audit` for rights-reference, split-group and box checks.
That checker does not replace image/label review or clinical expertise.

## Outcomes to report later

Detection recall/precision and negative-frame false alarm rate by condition;
posture macro-F1 and per-class recall; confidence calibration and uncertainty;
tracking ID switches and recovery after occlusion; device latency distribution,
memory, battery and thermal behavior. Bootstrap uncertainty by independent
scene/session, not individual correlated video frames.

A professional user study needs prespecified tasks, independent reference
assessments, a justified sample size and analysis before enrollment. The draft
roadmap's sample sizes and publication claims are hypotheses, not evidence.
