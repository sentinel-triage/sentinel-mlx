# SENTINEL iPhone research preview

Native SwiftUI + AVFoundation + Core ML source for iPhone 16 Pro / 17 Pro.
The app performs local inference and does not record or upload camera frames.
This is an implementation candidate, not a device-validated release.

## Build (Igor / a Mac with full Xcode)

1. Install full Xcode with the iOS SDK and XcodeGen.
2. From the repository root, run `python3 ios/scripts/setup_models.py` (Python 3.11+).
   This downloads the two pinned research releases, verifies SHA-256, and stages
   `ios/Models/Blood.mlpackage` and `Posture.mlpackage`. For already downloaded
   releases, use `--archives /path/to/release-zips`.
3. Run `xcodegen generate --spec ios/project.yml --project ios`.
4. Open `ios/Sentinel.xcodeproj`, select your signing team and iPhone, and Run.
   Use your team's bundle identifier if the default is unavailable.
5. Allow camera access and tap **Start**. **Stop** clears the frame and results.

CLI simulator build (does not verify a camera):

```sh
xcodebuild -project ios/Sentinel.xcodeproj -scheme Sentinel \
  -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build
```

The current development Mac has Command Line Tools but no full Xcode/iOS SDK.
Consequently the SwiftUI app is **not yet compiled or tested on iOS**. Shared
inference/geometry tests on macOS are separate evidence and do not change that.

## Model contract

- Blood: public reference W8 package, 2,677,075 bytes before compilation.
  RGB 640 square letterbox, pad 114; embedded normalization; output `var_1400`
  [1,5,8400], external class-agnostic NMS at 0.7, confidence 0.25, max 300.
- Posture: FP32 MobileNetV3 Small package, 4,084,749 bytes. Crop 160 square
  letterbox, pad 114; embedded ImageNet normalization; four probabilities in
  order lying / sitting / standing / other.
- CPU-only is deliberate: the published posture selection used FP32 CPU parity.
  GPU/Neural Engine acceleration is a candidate requiring device parity checks.
- Person proposals use Apple's full-body Vision request, capped at 12 people.
  **This differs from the web demo's YOLO detector**. Existing crop-classifier
  accuracy is not an end-to-end accuracy claim for this native combination.
- No wound/scar model, clinical severity, patient identity, persistent tracking,
  or hidden/internal injury inference is provided by this app.

The camera delivers a bounded stream. Analysis uses one serial worker and drops
late frames. The displayed image is the actual analyzed frame, so results do not
float over a newer camera preview. This means refresh rate equals analysis rate,
not camera frame rate. Both portrait and landscape preserve image aspect ratio.

## Checks

```sh
swift test --package-path ios/SentinelCore
swift run --package-path ios/SentinelCore CoreChecks
swift run --package-path ios/SentinelCore ParityRunner \
  ios/Models/Posture.mlpackage ios/Models/Blood.mlpackage /absolute/sample.jpg
```

The shared code tests RGB row order, letterbox restoration, invalid boxes, NMS,
and Vision's coordinate origin. The parity runner exercises actual Core ML
models on macOS. The native triangle-filter resizer approximates Python's Pillow/OpenCV;
measure score/box drift on a representative validation set before release.

## Deferred physical acceptance

As requested, physical tests come later. Record, without invented values:

- device model, iOS version, app commit and model SHA;
- portrait ↔ landscape during a running session, edge/occluded people;
- permission denied/re-enabled, background, interruptions, repeated start/stop;
- sensitivity and false alarms on independently reviewed examples;
- end-to-end p50/p95/p99 latency and camera-to-display age;
- ten- and thirty-minute memory, battery and thermal behavior;
- comparison of CPU-only and accelerated compute with identical frames.

Posture colors are red lying, yellow sitting and green standing. Blood has a pink
dashed box. These colors describe observations, not medical urgency.

## Attribution

Model setup preserves the selected research artifacts. Blood weights/code are
AGPL-3.0; source/license details and dataset attribution are included in the
pinned blood release. Posture release includes torchvision and dataset notices.
See those notices before distributing a binary; downloading does not alter
upstream terms. No patient/source images are bundled with the app.

The GitHub `iPhone research preview` workflow runs shared XCTest checks and an
unsigned simulator compilation using full Xcode. A green build is not a physical
device test or evidence of detection accuracy.

Mac smoke check: class argmax agreed for 20/20 balanced POLAR validation crops
and 20/20 blood images passed through the posture input path. Maximum probability
drift was 0.02356 and 0.02720 respectively; this is not full-set numerical parity.

CI attempt on 2026-09-30 did not start: GitHub reported recent account payment
failure or spending-limit restriction. No source compilation failure or success
can be inferred from that run. See `research/ios-preview/verification.json`.
