# Building and publishing the SENTINEL datasets

The dataset cards, license, evaluators and collection tools live in [`sentinel-data/`](../../sentinel-data/README.md).
This folder builds releases from the study's outputs and uploads them.

## SENTINEL-Bench

Run from the repository root, in the environment of `research/sentinel-bench/environment.txt`.

**1. Collect raw boxes.** POLAR boxes come from `training/lying_detection/collect_detections.py`
(`runs/detection/test.npz`) and the fine-tuned detectors (`runs/detector/head-polar-fpds-seed*/test.npz`).
E-FPDS and AIDER boxes come from this folder's collector:

```bash
python training/datasets/collect_boxes.py --dataset efpds --source public-data/fpds/test --weights models/yolo26n.npz --rotated --out runs/bench-raw/efpds-current.npz
python training/datasets/collect_boxes.py --dataset efpds --source public-data/fpds/test --weights runs/detector/head-polar-fpds-seed42/yolo26n.npz --out runs/bench-raw/efpds-ft-seed42.npz
python training/datasets/collect_boxes.py --dataset aider --source public-data/aider/AIDER.zip --weights models/yolo26n.npz --rotated --out runs/bench-raw/aider-current.npz
python training/datasets/collect_boxes.py --dataset aider --source public-data/aider/AIDER.zip --weights runs/detector/head-polar-fpds-seed42/yolo26n.npz --out runs/bench-raw/aider-ft-seed42.npz
```

Repeat the fine-tuned runs for seeds 43 and 44. On an Apple M4 the eight runs take about 20 minutes.

**2. Build and check.**

```bash
python training/datasets/build_bench.py --out runs/datasets/sentinel-bench --report research/sentinel-bench/reproduction.json
```

The build does four things:
- It writes the splits, the baseline boxes, the manifest with ground-truth checksums, the scores and the SHA-256 of every file.
- It refuses any image file, label file or label field in the release.
- It recomputes every value the study reported for these baselines and stops if any differs. On 1 December 2026, all 72 matched.
- It confirms the shipped evaluator reads POLAR's ground truth exactly as the study did.

**3. Check as a user would.** From any folder, with plain Python and numpy:

```bash
python runs/datasets/sentinel-bench/sentinel_bench.py verify --efpds public-data/fpds/test --polar public-data/polar/POLAR.zip
```

## SENTINEL-MCI

Nothing to build until data is collected. See [`PROTOCOL_PT.md`](../../sentinel-data/sentinel-mci/PROTOCOL_PT.md).
`sentinel_mci.py package` produces the release folder.

## Publishing on Hugging Face

Publishing happens in two steps, and nothing is sent without `--confirm`.

1. Log in with your own token: `hf auth login`.
2. Upload to a private repository and look at the page:

   ```bash
   python training/datasets/push_to_hub.py upload --folder runs/datasets/sentinel-bench --repo USER/sentinel-bench --confirm
   ```

3. Publish it with access requests that you approve:

   ```bash
   python training/datasets/push_to_hub.py publish --repo USER/sentinel-bench --confirm
   ```

The script refuses a folder without the access form and license header, and refuses a card still
marked as planned.
