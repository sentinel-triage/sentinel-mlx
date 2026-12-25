---
pretty_name: SENTINEL-Bench
license: other
license_name: sentinel-research-data-license-1.0
license_link: LICENSE.md
language:
- en
task_categories:
- object-detection
tags:
- fallen-person-detection
- person-detection
- benchmark
- mass-casualty-incident
- edge-ai
size_categories:
- 10K<n<100K
configs:
- config_name: efpds_test
  data_files:
  - split: test
    path: splits/efpds_test.jsonl
- config_name: polar_test
  data_files:
  - split: test
    path: splits/polar_test.jsonl
- config_name: aider
  data_files:
  - split: test
    path: splits/aider.jsonl
extra_gated_heading: Request access to SENTINEL-Bench
extra_gated_prompt: >-
  Access is granted for non-commercial research and education under the SENTINEL Research Data
  License 1.0: no redistribution, cite the dataset, no clinical use, no surveillance or targeting.
  The source images are not included and belong to their rights holders. Requests are reviewed by
  the author.
extra_gated_fields:
  Full name: text
  Affiliation: text
  Country: country
  Role:
    type: select
    options:
    - Student
    - Researcher
    - Engineer
    - Clinician or emergency responder
    - Other
  Intended use: text
  I will use this dataset only for non-commercial research and education: checkbox
  I will not redistribute it and will cite it in any publication: checkbox
  I will obtain the source images from their owners and check that my use is allowed: checkbox
extra_gated_button_content: Request access
---

# SENTINEL-Bench

**How many people on the floor does a person detector find, and at what cost in false boxes?**

A person detector trained on COCO can miss people who are lying down, and the miss is worst from a
low camera: in the study behind this benchmark, YOLO26n at its deployed threshold found 55% of
fallen people in E-FPDS, against 89% of other people. No posture model can recover a person who
has no box. SENTINEL-Bench measures that first step, the detection itself, on three public
datasets, and the false boxes any fix adds.

It is a benchmark, not an image dataset: it holds the image identifiers, the evaluator and the
boxes of eight baselines. **It holds no image and no label from the source datasets.** You score
against your own copies of them, and a checksum tells you whether your copy matches.

Version 0.1.0. Research use only. Not a medical device and not validated for triage of real casualties.

## Tracks

| Track | Source | Images | People | What is measured |
|---|---|---:|---|---|
| `efpds_test` | E-FPDS test, camera at about 76 cm, mostly indoors | 973 | 391 fallen, 830 not fallen | Recall of fallen and not fallen people (IoU ≥ 0.5, greedy one-to-one), unmatched boxes per image, boxes on the 14 frames with nobody |
| `polar_test` | POLAR test, official annotations, images with one annotated person | 7,049 | 674 lying, 1,037 sitting, 932 standing, 4,406 other | Recall per class (IoU ≥ 0.5), unmatched boxes per image |
| `aider` | AIDER aerial disaster and normal scenes, no person labels | 6,433 | — | Person boxes per image by scene, an upper bound on false boxes |

On POLAR only one person is annotated per image, so unmatched boxes include real people. AIDER has
no person labels at all. Both false-box measures are upper bounds.

## Getting the source data

| Dataset | Where | Terms stated by the owners |
|---|---|---|
| E-FPDS | <https://gram.web.uah.es/data/datasets/fpds/index.html>, test split | No license stated on the page. Ask the owners if in doubt. |
| POLAR | Mendeley Data, doi:10.17632/hvnsh7rwz7.1 (`POLAR.zip`) | CC BY 4.0 |
| AIDER | Zenodo, doi:10.5281/zenodo.3888300 | CC BY 4.0 |

The evaluator reads the E-FPDS test folder (`split4/` to `split8/`, label `.txt` and `.png` per
frame) and `POLAR.zip` as distributed. AIDER is not needed to score, only to produce your boxes.

### Rights in the source images

The images belong to their rights holders, not to this project. The terms in the table are the
ones each dataset's owners state; this project has not verified that the owners hold the rights to
every image or the consent of every person shown.
- **POLAR:** the original file names of all its images refer to Getty Images photographs.
- **E-FPDS:** it shows actors and its page states no license.
- **AIDER:** it is a collection of aerial photographs.

Before you use the images, check that your use is allowed by their owners and by the law that
applies to you. SENTINEL-Bench itself contains only image identifiers, boxes produced by this
project, scores and code, and its license covers only those.

## Submitting

Run your detector on every image of a track and write JSON Lines, one line per image:

```json
{"image": "split4/split4_011", "boxes": [[x1, y1, x2, y2, score], ...]}
```

Image identifiers are those in `splits/<track>.jsonl`. Boxes are person boxes in original image
pixels, already thresholded. An image without a line counts as having no boxes.

```bash
python sentinel_bench.py score --track efpds_test --data PATH/E-FPDS/test --submission mine.jsonl
python sentinel_bench.py score --track polar_test --data PATH/POLAR.zip --submission mine.jsonl
python sentinel_bench.py score --track aider --submission mine.jsonl
python sentinel_bench.py compare --track efpds_test --data PATH/E-FPDS/test \
    --first baselines/efpds_test/U40.jsonl --second mine.jsonl
```

`compare` gives the recall difference per group with a 95% bootstrap interval over images
(2,000 resamples, seed 2026). Give several files to one side to average them, for instance seeds.

Python 3.10 or later and numpy are the only requirements.

## Baselines

All use YOLO26n in MLX (yolo-mlx 0.3.1) on an Apple M4.

| Name | Detector | Passes per frame | Threshold |
|---|---|---:|---:|
| `U40` | COCO weights, as deployed | 1 | 0.40 |
| `U15` | COCO weights | 1 | 0.15 |
| `R30` | COCO weights, frame also rotated 90° and 270°, boxes merged by NMS at IoU 0.5 | 3 | 0.30 |
| `R25` | as R30 | 3 | 0.25 |
| `FT10_seed42`, `43`, `44` | Detect module fine-tuned on POLAR and E-FPDS train, three seeds | 1 | 0.10 |

| Baseline | Passes | E-FPDS fallen recall | E-FPDS not fallen recall | E-FPDS unmatched per image | POLAR lying recall | POLAR unmatched per image | AIDER boxes per image | AIDER fire, boxes per image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U40 | 1 | 0.550 | 0.890 | 0.050 | 0.801 | 0.062 | 0.102 | 0.015 |
| U15 | 1 | 0.662 | 0.941 | 0.180 | 0.883 | 0.153 | 0.360 | 0.088 |
| R30 | 3 | 0.916 | 0.952 | 0.080 | 0.895 | 0.153 | 0.198 | 0.094 |
| R25 | 3 | 0.931 | 0.959 | 0.095 | 0.901 | 0.185 | 0.257 | 0.121 |
| FT10, mean of 3 seeds | 1 | 0.848 | 0.912 | 0.160 | 0.925 | 0.114 | 0.346 | 0.479 |

U15 and R25 on POLAR and AIDER were not reported in the study. They come from the same detector
outputs, scored here for the first time.

**The FT10 rows on `efpds_test` are not independent of training:** FT10 was trained on E-FPDS
train, and rooms and possibly actors repeat across its splits. U40, U15, R30 and R25 never saw
E-FPDS or AIDER.

`results/baselines.json` holds every score, by split and by scene. `python sentinel_bench.py verify
--efpds PATH --polar PATH` recomputes them from your copies and says whether they reproduce.

## How the baselines were checked

Every baseline score the study reported was recomputed with this evaluator from the shipped boxes
and compared with the study's value: 72 checks, including the bootstrap intervals of the paired
comparisons of FT10 with U40 and R30. All matched exactly. The U15 and R25 rows on POLAR and AIDER
have no study value to compare with.

## Limitations

- **No real casualties and no ground-level disaster scenes.** E-FPDS shows actors simulating falls,
  mostly indoors, in short sequences. POLAR shows stock photographs. AIDER is aerial.
- **Correlated frames.** E-FPDS frames come from short sequences with few actors, so image-level
  bootstrap intervals understate uncertainty. Report results by split as well.
- **Test sets already used.** These test splits were used in the study that produced the
  baselines. Choose thresholds and models on other data.
- **Detection only.** Posture is not scored in this version.

## License and access

Access is reviewed by the author and granted under the [SENTINEL Research Data License 1.0](LICENSE.md):
non-commercial research and education, no redistribution, attribution, no clinical use, no
surveillance or targeting. Commercial licenses: studentcnnbd@gmail.com. The source datasets keep their
own terms and are not distributed here.

## Citation

```bibtex
@misc{eduardo2026sentinelbench,
  author = {Eduardo, Igor},
  title  = {{SENTINEL-Bench}: detection of people on the floor for on-device triage assistance},
  year   = {2026},
  note   = {Version 0.1.0}
}
```

Please also cite E-FPDS (Maldonado-Bascón et al., Electronics 8(9):915, 2019), POLAR (Ma and Liang,
Mendeley Data, 2021) and AIDER (Kyrkou and Theocharides, IEEE J-STARS 13:1687–1699, 2020).

## Files

| Path | Content |
|---|---|
| `splits/` | Image identifiers per track; E-FPDS split group and AIDER scene |
| `baselines/<track>/` | Boxes of each baseline, in the submission format |
| `results/baselines.json` | Scores of every baseline |
| `manifest.json` | Baseline definitions, software versions, ground-truth checksums |
| `sentinel_bench.py` | The evaluator |
| `checksums.sha256` | SHA-256 of every file |
