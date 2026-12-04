# SENTINEL datasets

Two datasets, both released under controlled access: the page is public, downloads need an
approved request and acceptance of the [SENTINEL Research Data License 1.0](LICENSE-DATA.md)
(draft, not yet reviewed by a lawyer).

| Dataset | What it is | Status |
|---|---|---|
| [SENTINEL-Bench](sentinel-bench/README.md) | Benchmark for detecting people on the floor: image identifiers from E-FPDS, POLAR and AIDER, an evaluator, and eight baselines whose scores reproduce the study exactly. No third-party images or labels. | Built and verified locally; not uploaded |
| [SENTINEL-MCI](sentinel-mci/README.md) | Original dataset of simulated mass-casualty exercises: boxes, seven postures, tracks and START references. | Protocol, consent template, schema and tools ready; nothing collected |

## Why controlled access

Controlled access keeps three things:
- **Use is restricted** to non-commercial research, with commercial use by separate license.
- **The people filmed for SENTINEL-MCI are protected.**
- **There is a record of who uses the data and for what.**

A private repository would protect the data but leave no such record.

## Building and publishing

- [`training/datasets/`](../training/datasets/README.md) builds the SENTINEL-Bench release from the
  study's cached detector outputs and checks it against the study's reported values.
- `push_to_hub.py` uploads a built release to a private Hugging Face repository. A second, explicit
  step makes it public with access requests turned on.

Publishing needs the author's Hugging Face account.
