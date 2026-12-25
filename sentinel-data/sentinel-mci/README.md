---
pretty_name: SENTINEL-MCI
license: other
license_name: sentinel-research-data-license-1.0
license_link: LICENSE.md
task_categories:
- object-detection
- image-classification
tags:
- mass-casualty-incident
- triage
- posture
- fallen-person-detection
- simulation
extra_gated_heading: Request access to SENTINEL-MCI
extra_gated_prompt: >-
  SENTINEL-MCI shows consenting volunteers in simulated mass-casualty exercises. Access is granted
  for non-commercial research and education under the SENTINEL Research Data License 1.0. You may
  not try to identify anyone in the data, redistribute it, or use it for clinical decisions,
  surveillance or targeting. Requests are reviewed by the author.
extra_gated_fields:
  Full name: text
  Affiliation: text
  Country: country
  Intended use: text
  I will not try to identify any person in the data and will delete withdrawn items when asked: checkbox
  I will use this dataset only for non-commercial research and education: checkbox
  I will not redistribute it and will cite it in any publication: checkbox
extra_gated_button_content: Request access
---

# SENTINEL-MCI

> **Status: planned. No data has been collected yet.** This card describes the dataset the
> collection protocol will produce. Do not publish it until a release exists.

Frames from simulated mass-casualty exercises, filmed with handheld, body-worn, low and high
cameras. Every visible person has a box, a posture in seven classes and a track. Each simulated
casualty also has a START category assigned on site by a certified professional.

## Why

Public data has no casualties seen from the ground. In the study behind
[SENTINEL-Bench](../sentinel-bench/README.md), a COCO person detector at its deployed threshold
found 55% of fallen people filmed from a low camera, against 89% of other people. No dataset showed
disaster-like scenes from a handheld camera, so neither the miss nor the false boxes a fix adds
could be measured where the system is meant to be used.

## Contents (planned, per release)

| Field | Per | Description |
|---|---|---|
| `box_xyxy` | person | Tight box around the visible body, pixels |
| `posture` | person | `standing`, `sitting`, `slumped`, `kneeling_crouching`, `lying_supine`, `lying_prone`, `lying_side` |
| `posture_polar`, `down` | person | Mapping to the four POLAR classes, and whether the person is on the floor |
| `posture_uncertain`, `occlusion`, `truncated` | person | Annotation quality flags |
| `track_id`, `participant_id`, `role` | person | Track within a camera, pseudonym, casualty, responder or bystander |
| `camera_mount`, `camera_height_m` | frame | Handheld, chest, helmet, tripod or drone, and measured height |
| `environment`, `lighting`, `obscurant`, `debris_props` | frame | Scene conditions |
| `start_category` | casualty and session | `minor`, `delayed`, `immediate` or `expectant`, by a certified assessor, never derived from posture |

Frames with nobody are included, to measure false boxes. Faces are blurred unless the person
consented otherwise. A frame is left out of a release if anyone in it is unregistered, withdrew,
or did not consent to release.

## Splits

Sessions that share a location or a participant are always in the same split, so no place and no
person appears in two splits. The test split is frozen before any model comparison.

## Collection

See [`PROTOCOL_PT.md`](PROTOCOL_PT.md) for the protocol (in Portuguese) and
[`CONSENT_PT.md`](CONSENT_PT.md) for the consent template. Both need ethics committee approval
before use. The planned pilot has three locations, seven sessions, four cameras and about 34,000
annotated frames.

The scripts cast standing people with urgent conditions and lying people without injury, so
posture does not encode severity.

## Tools

`sentinel_mci.py` validates a collection against [`schema.json`](schema.json), assigns splits,
measures inter-annotator agreement and packages a release:

```bash
python sentinel_mci.py validate ROOT --hash
python sentinel_mci.py split ROOT --out splits.json
python sentinel_mci.py agreement ROOT --first A01 --second A02
python sentinel_mci.py package ROOT --splits splits.json --out RELEASE
```

## Out of scope

- Clinical decisions or triage of real casualties.
- Identifying, tracking or profiling the people shown.
- Surveillance, or selecting people as targets of force.

The data shows simulated injuries on volunteers, so it says nothing about real wounds.

## License and access

Controlled access under the [SENTINEL Research Data License 1.0](LICENSE.md). Commercial licenses
are possible only for frames where everyone shown consented to it: studentcnnbd@gmail.com.

## Citation

```bibtex
@misc{eduardo2027sentinelmci,
  author = {Eduardo, Igor},
  title  = {{SENTINEL-MCI}: simulated mass-casualty scenes for on-device triage assistance},
  note   = {Planned}
}
```
