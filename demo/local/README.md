# Local posture demo

Use the Python environment from `training/posture/README.md` and the trained
PyTorch checkpoint from the posture research release. No weights or source
images are included in Git.

```bash
python demo/local/server.py --checkpoint /path/to/SENTINEL-posture-pytorch.pt --port 8765
```

Open http://localhost:8765. Optionally add `--data /path/to/polar-v1` to show local
test examples prepared by `training/posture/prepare.py`.

Upload an image or explicitly enable the browser camera and capture a still.
Drag a rectangle to select one person, then choose **Analisar postura**. This
uses actual PyTorch CPU inference with the trained checkpoint. It is not the
Core ML runtime or an automatic person detector. The camera stops after capture;
this demo does not provide continuous video tracking.

The server binds only to 127.0.0.1. Inputs stay in memory and are not saved or sent
to external services. Upload limit: 12 MB / 24 megapixels. Only this loopback page
may make browser inference requests. Do not expose this development server to a
public network. Stop it with Ctrl+C in its terminal.

Verification: loaded a local test example in the browser, submitted it and
observed real class probabilities and measured CPU inference time. Physical camera
permissions and capture remain user-triggered and were not exercised by the agent.
