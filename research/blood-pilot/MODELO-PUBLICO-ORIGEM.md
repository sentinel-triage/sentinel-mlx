---
language: en
license: agpl-3.0
tags:
- object-detection
- vision
- yolo
- yolo26
- blood-detection
- forensics
- nsfw
datasets:
- petre-bit/BloodshotNet-Dataset
pipeline_tag: object-detection
---

> ⚠️ **NSFW & GRAPHIC CONTENT WARNING:**
> This model is trained to detect highly graphic and sensitive imagery, including simulated and real blood, serious injury, surgical scenes, and gore. Discretion is strongly advised before downloading, testing, or deploying this model.

<div align="center">
  <img src="figures/bit-studio-logo-yellow.svg" alt="Bit Studio" height="120">
  <h1>BloodshotNet (YOLO26)</h1>

  <a href="https://wearebit.com/"><img src="https://img.shields.io/badge/Website-Bit_Studio-yellow.svg" alt="Bit Studio Homepage"></a>
  &nbsp;
  <a href="https://github.com/wearebit/BloodshotNet"><img src="https://img.shields.io/badge/GitHub-CLI_&_Training_Code-black.svg" alt="GitHub Repo"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/petre-bit/BloodshotNet-Dataset"><img src="https://img.shields.io/badge/🤗_Dataset-BloodshotNet_Data-ff9d00.svg" alt="Dataset"></a>
  &nbsp;
  <a href="https://www.gnu.org/licenses/agpl-3.0"><img src="https://img.shields.io/badge/License-AGPL_3.0-blue.svg" alt="License: AGPL 3.0"></a>
</div>

## Model Summary
**BloodshotNet** is a fine-tuned YOLO26 object detection model designed specifically for the localization and classification of blood in images and video streams. It is robust against visually confusing "hard negatives" (e.g., red clothing, neon lights, red vehicles) and generalizes well across cinematic/simulated blood, forensic scenes, and real-world medical environments.

### Available Weights & Formats
To support diverse deployment needs, we provide two model sizes, each available in two formats:
* **YOLO26s (Small):** The primary model balancing high accuracy with speed.
* **YOLO26n (Nano):** A lightweight, highly optimized version for edge devices and real-time processing constraints.
* **Formats:** Both sizes are available as native PyTorch `.pt` files (ideal for resuming training, Apple MPS, and CUDA acceleration) and exported `.onnx` graphs (highly optimized for CPU execution and secure cross-platform production).

### Hardware (Inference)
Thanks to the underlying YOLO26 architecture, BloodshotNet is highly resource-efficient for inference:
* **CPU / GPU:** Minimum 4GB RAM (8GB+ recommended for concurrent video stream decoding and OS overhead). 
* **GPU:** 4GB VRAM required for standard 640x640 frame processing.

## Training Data Overview
The model was trained on the highly diverse [BloodshotNet-Dataset](https://huggingface.co/datasets/petre-bit/BloodshotNet-Dataset). 
* **Composition:** 23,514 curated images aggregated from 16 public sources.
* **Balance:** 60% positive blood samples (forensics, movies, medical) and 40% hard negative samples (red clothing, flowers, brake lights) to strictly penalize false positives.
* **License:** The dataset is released separately under the permissive **CC BY 4.0** license.

## Quickstart (Python API)
You can easily load this model using the standard `ultralytics` package and the `huggingface_hub` library. Based on test evaluations, we recommend setting the confidence threshold to **0.25** for the optimal F1 score.

```python
# pip install ultralytics huggingface_hub
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# 1. Download the weights from Hugging Face (Choose your size and format)
model_path = hf_hub_download(
    repo_id="your-username/BloodshotNet", 
    filename="yolo26s.onnx" # Options: yolo26s.pt, yolo26s.onnx, yolo26n.pt, yolo26n.onnx
)

# 2. Initialize the YOLO model
model = YOLO(model_path)

# 3. Run inference on an image or video
results = model("test_video.mp4", conf=0.25)
results[0].show()
```

*(Note: For users utilizing our dedicated CLI tool for inference and video processing, please refer to our [GitHub Repository](https://github.com/wearebit/BloodshotNet) for setup instructions).*


## Performance Metrics (Test Set)
Models were evaluated on a strictly held-out 5% test split (1,177 images) containing unseen forensic, cinematic, and hard-negative samples.


| Metric       | Description                                                 | YOLO26s (small) | YOLO26n (nano) |
|--------------|-------------------------------------------------------------|-----------------|----------------|
| mAP@0.5      | Mean Average Precision at IoU 0.5                           | 0.678           | 0.643          |
| mAP@0.5:0.95 | Mean Average Precision across varying IoU thresholds        | 0.534           | 0.488          |
| Precision    | Percentage of predicted blood boxes that are actually blood | 0.793           | 0.737          |
| Recall       | Percentage of actual blood instances successfully found     | 0.605           | 0.561          |

(Training progression curves, F1-Confidence graphs, and validation batch visual results are available in the `yolo26s_results/` and `yolo26n_results/` directories of this repository).

## Intended Use, Limitations & Recommendations
- **Intended Use**: Automated content moderation for Trust & Safety teams, flagging violent media, forensic video analysis, and safety monitoring systems.
- **Limitations**: The model may still occasionally trigger false positives on heavily saturated red liquids (e.g., spilled wine, bright red paint) under poor lighting conditions. Recall may drop on microscopic or heavily degraded blood stains.
- **Recommendations**: For general video moderation pipelines, use the YOLO26s ONNX model with a confidence threshold of **0.25**.

## Roadmap & Next Steps
- Expand the core dataset with more densely annotated, movie-like simulated imagery.
- Train and evaluate the **YOLO26m (Medium)** variant to offer a higher-accuracy tier for applications not bounded by strict latency limits.
- **OpenVINO INT8 Export**: Optimize the model into OpenVINO INT8 format for maximum inference speed on edge devices.

## Attribution & License
- **Model Weights & Code**: Licensed under AGPL-3.0, in accordance with the Ultralytics YOLO licensing terms.
- **Training Data**: The model was trained on the BloodshotNet-Dataset, which is licensed under CC BY 4.0. See the dataset card for original creator attributions.
- **Developed by**: [Bit](https://wearebit.com/).