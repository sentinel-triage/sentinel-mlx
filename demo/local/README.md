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

## iPhone-first field UI

The live route uses a phone-width app layout (up to 480 CSS px), a flexible camera
viewport, safe-area insets, 50px primary touch controls anchored at the bottom,
and a modal bottom sheet for display layers. People/posture counts show current
frame observations; blood uses a separate card. Colors continue to mean posture,
not clinical triage. Desktop previews retain the phone layout.

Settings control posture boxes, blood boxes and score visibility without stopping
inference. Full screen expands the feed and includes a Return to app control.
Stop clears images and metrics. A failed/timed-out inference clears stale results
and visibly reconnects; requests have an 8-second timeout. Camera opening can be
cancelled using Stop, and streams that finish opening after cancellation close.

Browser verification: portrait 393×852 and 375×667; the smaller viewport has no
horizontal/vertical page overflow and all main controls remain visible, 50px tall.
Checked bottom-sheet open/close and score toggle, camera start/stop with metric
reset, and live inference. This is a web UI preview running on the Mac; it is not
a native iOS build or a physical iPhone performance/accessibility validation.

### Minimal camera revision

The default view now shows only the camera, live/off status, person count and
one Start/Stop control. Options holds overlay settings, color key, detailed
counts, timing, full screen and operating notes. Model scores default to hidden;
posture labels and colors remain. The blood chip appears only when the current
frame has detections, and clears on stop/error; absence of the chip does not
establish absence of blood. Verified at 393×852, with live inference, options
open/close and Start→Stop→Start state transitions.

### Portrait and landscape

Portrait keeps the camera control below the feed. Phone landscape uses a compact
header and a right-hand control rail, leaving the remaining area for the camera.
Options becomes a side sheet in landscape. Safe-area insets accommodate device
edges; camera images retain their aspect ratio without clipping detections.
Browser checks passed at 393×852, 852×393 and 667×375 with no page overflow.
Live analysis continued across portrait/landscape viewport changes; Options
opened/closed in landscape. This is browser layout verification, not physical
rotation testing on iPhone hardware.
