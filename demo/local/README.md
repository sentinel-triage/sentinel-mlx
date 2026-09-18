# Local posture demo

Use the Python environment from `training/posture/README.md` and the trained
PyTorch checkpoint from the posture research release. No weights or source
images are included in Git.

```bash
python demo/local/server.py --checkpoint /path/to/SENTINEL-posture-pytorch.pt --detector /path/to/yolo26n.pt --port 8765
```

Open http://localhost:8765 for continuous camera inference. Start the camera to detect people and classify each crop with the trained posture model. Interface and labels are English: lying red, sitting yellow, standing green, other gray. Colors represent posture only.

Open http://localhost:8765/photos for the still-image demo. Optionally add `--data /path/to/polar-v1` to show local
test examples prepared by `training/posture/prepare.py`.

Upload an image or explicitly enable the browser camera and capture a still.
Drag a rectangle to select one person, then choose **Analisar postura**. This
uses actual PyTorch CPU inference with the trained checkpoint. It is not the Core ML runtime. Live mode uses a separate YOLO26n person detector (Ultralytics AGPL-3.0/commercial dependency). Each live frame is processed sequentially to avoid a request backlog; it does not assign persistent track IDs. Stop ends camera capture.

The server binds only to 127.0.0.1. Inputs stay in memory and are not saved or sent
to external services. Upload limit: 12 MB / 24 megapixels. Only this loopback page
may make browser inference requests. Do not expose this development server to a
public network. Stop it with Ctrl+C in its terminal.

Verification: loaded a local test example in the browser, submitted it and
observed real class probabilities and measured CPU inference time. Live camera inference was also verified through the browser after user authorization.

## Visible blood overlay

Add `--blood /path/to/bloodshotnet-nano.pt` to load the public BloodshotNet
reference used in the blood pilot (not the lower-performing local fine-tune).
Live frames are analyzed in full at 640px, square letterbox, confidence 0.25,
IoU 0.7, max 300 boxes, on CPU. Blood inference is independent of person boxes.
Dashed pink boxes labeled **Blood** distinguish findings from posture colors.
The current live demo uses PyTorch source weights, not the W8 Core ML package.
No detection does not establish absence of blood. Scars are not a model class.
Source license/limitations: `docs/TRAINING_RESULT_PT.md` and the blood release.

Integration smoke check: `/health` reported blood enabled; held-out local fixtures
022406, 022423 and 022426 each returned one blood box with zero person boxes,
confirming detection is independent of people. A blank white frame returned zero
blood/person boxes. These four checks verify integration, not general accuracy.
