# Third-party material

This repository is licensed under AGPL-3.0-only (see `LICENSE`). Material from others that it
contains, refers to or was built from keeps its own terms, listed here.

## Software dependencies (not included, installed separately)

| Project | License | Use |
|---|---|---|
| yolo-mlx 0.3.1 (webAI) | AGPL-3.0-only | YOLO26 inference in MLX, demo and evaluation |
| Ultralytics 8.4.153 | AGPL-3.0 | YOLO26 and YOLO26-pose inference in PyTorch, evaluation |
| MLX, NumPy, scikit-learn, PyTorch, OpenCV, Pillow, Core ML Tools | Their own permissive licenses | Runtime and training |

YOLO26 weights are downloaded at run time (`models/` is not tracked). Fine-tuned detector weights
are not distributed.

## Data included in this repository

| File | Source | Terms | What is included |
|---|---|---|---|
| `research/posture-pilot/data-manifest.json.gz` | POLAR, Ma and Liang (2021), Mendeley Data, doi:10.17632/hvnsh7rwz7.1 | CC BY 4.0 | Image names, hashes, person boxes and action labels for 7,000 people. No images. Original file names refer to Getty assets whose rights were not verified. |
| `research/wound-pilot/manifest.json.gz` | FUSeg challenge data | Redistribution terms not established | Image and mask paths and hashes. No images or masks. |
| `research/blood-pilot/ATRIBUICAO-DATASET.md`, `MODELO-PUBLICO-ORIGEM.md` | BloodshotNet dataset and model card (petre-bit) | Dataset CC BY 4.0; model AGPL-3.0 | Attribution copies |
| `sentinel-data/sentinel-bench/` builds | E-FPDS, POLAR, AIDER | See the dataset card | Image identifiers only, with boxes produced by this project |

## Release assets (GitHub pre-releases)

| Release | Contains | Built from |
|---|---|---|
| `blood-pilot-2026-09-16` | Weights, scripts, metrics, attributions | BloodshotNet (CC BY 4.0 data, AGPL-3.0 model) |
| `posture-pilot-2026-09-18` | MobileNetV3-Small weights and Core ML package | POLAR (CC BY 4.0), ImageNet-pretrained torchvision weights |
| `wound-pilot-2026-09-30` | Small segmentation weights | FUSeg data, whose redistribution terms were not established |

## Datasets used but not distributed

- **E-FPDS:** <https://gram.web.uah.es/data/datasets/fpds/index.html>. Its page states no license.
- **AIDER:** doi:10.5281/zenodo.3888300, CC BY 4.0.
- **C2A:** <https://github.com/Ragib-Amin-Nihal/C2A>, no license file.

They were used for training and evaluation, as described in the reports under `docs/`.
