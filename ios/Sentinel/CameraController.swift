import AVFoundation
import CoreImage
import CoreML
import SwiftUI
import SentinelCore

final class CameraController: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published private(set) var frame: CGImage?
    @Published private(set) var detections: [Detection] = []
    @Published private(set) var running = false
    @Published private(set) var busy = false
    @Published private(set) var message = "Ready"
    @Published private(set) var elapsedMS = 0
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "sentinel.camera", qos: .userInitiated)
    private let context = CIContext()
    private var engine: InferenceEngine?
    private var configured = false
    private var lastFrame: Double = 0
    private var activeGeneration = 0
    private var generation = 0 // accessed only on main queue; invalidates late callbacks
    private let orientationLock = NSLock()
    private var exif: Int32 = 6

    func updateOrientation(_ orientation: UIDeviceOrientation) {
        orientationLock.lock(); defer { orientationLock.unlock() }
        switch orientation {
        case .portrait: exif = 6
        case .portraitUpsideDown: exif = 8
        case .landscapeLeft: exif = 1
        case .landscapeRight: exif = 3
        default: break
        }
    }
    func start() {
        guard !busy && !running else { return }
        generation += 1; let token = generation
        busy = true; message = "Opening camera…"
        AVCaptureDevice.requestAccess(for: .video) { granted in
            DispatchQueue.main.async {
                guard self.generation == token else { return }
                guard granted else { self.busy = false; self.message = "Allow camera access in Settings"; return }
                self.queue.async {
                    do {
                        if self.engine == nil {
                            guard let p = Bundle.main.url(forResource: "Posture", withExtension: "mlmodelc"),
                                  let b = Bundle.main.url(forResource: "Blood", withExtension: "mlmodelc") else {
                                throw CameraError.modelsMissing
                            }
                            // Preserve the validated FP32 CPU posture path until device parity is established.
                            self.engine = try InferenceEngine(postureURL: p, bloodURL: b)
                        }
                        try self.configure()
                        self.activeGeneration = token
                        self.session.startRunning()
                        DispatchQueue.main.async {
                            guard self.generation == token else {
                                self.queue.async {
                                    if self.activeGeneration == token { self.session.stopRunning() }
                                }; return
                            }
                            self.busy = false; self.running = true; self.message = "Analyzing"
                        }
                    } catch {
                        DispatchQueue.main.async {
                            guard self.generation == token else { return }
                            self.busy = false; self.message = "Camera unavailable: \(error.localizedDescription)"
                        }
                    }
                }
            }
        }
    }
    func stop() {
        generation += 1; running = false; busy = false
        frame = nil; detections = []; elapsedMS = 0; message = "Stopped"
        queue.async { self.session.stopRunning() }
    }
    private func configure() throws {
        guard !configured else { return }
        session.beginConfiguration(); defer { session.commitConfiguration() }
        session.sessionPreset = .vga640x480
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else { throw CameraError.noCamera }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw CameraError.noCamera }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { session.removeInput(input); throw CameraError.noCamera }
        session.addOutput(output)
        // Keep sensor pixels unrotated; rotate once before both inference and rendering.
        if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(0) {
            connection.videoRotationAngle = 0
        }
        configured = true
    }
    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard session.isRunning, let engine, let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
        let token = activeGeneration
        let start = CACurrentMediaTime()
        guard start - lastFrame >= 0.25 else { return }
        lastFrame = start
        orientationLock.lock(); let orientation = exif; orientationLock.unlock()
        let image = CIImage(cvPixelBuffer: buffer).oriented(forExifOrientation: orientation)
        guard let cg = context.createCGImage(image, from: image.extent) else { return }
        // Serial queue + discarded late frames bounds work to one inference at a time.
        do {
            let boxes = try engine.analyze(cg)
            let latency = Int((CACurrentMediaTime()-start)*1000)
            DispatchQueue.main.async {
                guard self.running && self.generation == token else { return }
                self.frame = cg; self.detections = boxes; self.elapsedMS = latency; self.message = "Live"
            }
        } catch {
            DispatchQueue.main.async {
                guard self.running && self.generation == token else { return }
                self.frame = nil; self.detections = []; self.message = "Analysis unavailable"
            }
        }
    }
}
private enum CameraError: LocalizedError {
    case modelsMissing, noCamera
    var errorDescription: String? {
        switch self {
        case .modelsMissing: return "Bundled models are missing. Run the model setup script before building."
        case .noCamera: return "Rear camera is unavailable."
        }
    }
}
