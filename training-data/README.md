# Training-data reproduction kit (September 2026)

This is the **published index of the exact public-data subsets used in Lexi's
SENTINEL training experiments**. It contains 15,729 selected records across
four experiment sets: two blood selections (the second extends the first), one
posture selection and one chronic-wound selection. The index is about 2.3 MB.
It does **not** contain photographs, wound masks, source archives or patient data.
These experiments used third-party datasets; the index records our selection,
validation and transformation work, not ownership of the source images.

| Set | Train | Validation | Test | Included annotation |
| --- | ---: | ---: | ---: | --- |
| Blood pilot | 2,048 | 400 | 400 | YOLO boxes, negative-image empty labels |
| Expanded blood | 4,096 | 400 | 400 | YOLO boxes, same reserved holdouts |
| POLAR posture crop pilot | 4,800 | 1,000 | 1,200 | Action-to-posture class, source box and crop hash |
| FUSeg chronic-wound pilot | 786 | 199 | Not obtained | Original mask SHA-256; masks at source |

`index/*.json.gz` lists each selected source filename, split and SHA-256; blood
records also include the exact derived box labels. `inventory.json` summarizes
counts and checks that the blood holdouts are identical. `SHA256.json` lets a
reader verify every included index file. A filename is an identifier, not a
claim of rights in the underlying photograph.

## Obtain the source data

- BloodshotNet: [dataset card](https://huggingface.co/datasets/petre-bit/BloodshotNet-Dataset),
  pinned revision `509fc2c32e3d36dd4c2d66c0719dfc28a1b9b819`, original
  archive SHA-256 `ca31b4c9eba745d6b319326a822a6e3ef876e12ca443351ce2d1a7a46987f279`.
  The publisher declares CC BY 4.0 for an aggregation of 16 sources. It includes
  graphic real and simulated injury content; individual image rights have not
  been independently cleared. See `docs/PUBLIC_DATA_REVIEW_PT.md` in PR #2.
- POLAR: [original data and license statement](https://data.mendeley.com/datasets/hvnsh7rwz7/1),
  DOI `10.17632/hvnsh7rwz7.1`. The experiment used a
  [mirror](https://huggingface.co/datasets/sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset/tree/19442e2dc5771c362f97074002bc3b7d4a694b55)
  at revision `19442e2dc5771c362f97074002bc3b7d4a694b55`.
  The original declares CC BY 4.0; stock-photo rights inside it have not been
  independently cleared. See `docs/POSTURE_DATA_REVIEW_PT.md` in PR #2.
- FUSeg: [authors' research challenge](https://github.com/uwm-bigdata/wound-segmentation/tree/42a272dfe0679f20675e826385925cb7562934b6/data/Foot%20Ulcer%20Segmentation%20Challenge)
  at revision `42a272dfe0679f20675e826385925cb7562934b6`.
  No explicit commercial redistribution license was established. This is a
  chronic foot-ulcer dataset, not acute trauma or healed scars. See
  `docs/WOUND_PILOT_EN.md` in PR #2.

The selection and training scripts are in
[PR #2](https://github.com/sentinel-triage/sentinel-mlx/pull/2):
`training/prepare_public_blood.py`, `training/posture/prepare.py`, and
`training/wounds/download_fuseg.py` plus `pilot.py`/`finetune.py`.
That PR must be merged or checked out to replay the full training workflow.
The separate [SENTINEL-Bench PR #9](https://github.com/sentinel-triage/sentinel-mlx/pull/9)
is Igor's later benchmark and is not replaced by this index.

## Verify the index locally

With this repository checked out:

```sh
python3 training-data/verify_kit.py training-data/index
```

To rebuild it from the exact local September research subsets, use Python 3.9+:

```sh
python3 training-data/build_kit.py --work /path/to/work --out /path/to/new-index
```

The `work` directory needs `public-data/blood-pilot-v2`,
`public-data/blood-expanded-v3`, `posture/polar-v1`, `wounds/finetune-v1`, and
`public-data/fuseg`, as produced by the training scripts. The builder re-hashes
every selected image and wound mask; it stops on a mismatch or a changed blood
holdout. Rebuilding writes a fresh directory; it does not overwrite the index.

## Interpretation

The counts describe selected images/crops, not independent patients or scenes.
Original source splits are retained and exact duplicate checks were applied;
near-duplicate and participant independence are not established. The prior
blood test has already been reported, so it cannot be treated as a fresh blind
test for future tuning. FUSeg had no independently evaluated test. The data
support research reproduction, not a claim of military or clinical validity.
