import Foundation
import CoreML
import CoreVideo
import CoreGraphics
import Vision

public enum InferenceError: Error { case imageBuffer, missingOutput, invalidContract }

/// Native image conversion, kept shared with the macOS parity runner.
public func letterboxedBuffer(_ image: CGImage, side: Int) throws -> CVPixelBuffer {
    var optional: CVPixelBuffer?
    let attrs = [kCVPixelBufferCGImageCompatibilityKey: true,
                 kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
    guard CVPixelBufferCreate(kCFAllocatorDefault, side, side, kCVPixelFormatType_32BGRA,
                              attrs, &optional) == kCVReturnSuccess, let buffer = optional else {
        throw InferenceError.imageBuffer
    }
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let lb = Letterbox(width: image.width, height: image.height, side: side)
    // Decode without resizing or applying an embedded color-profile conversion.
    // Pillow's RGB conversion in the training pipeline likewise ignores ICC profiles.
    guard let raster = image.copy(colorSpace: CGColorSpaceCreateDeviceRGB()) else { throw InferenceError.imageBuffer }
    var source = [UInt8](repeating: 0, count: image.width * image.height * 4)
    try source.withUnsafeMutableBytes { bytes in
        guard let decoder = CGContext(data: bytes.baseAddress, width: image.width, height: image.height,
            bitsPerComponent: 8, bytesPerRow: image.width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue) else { throw InferenceError.imageBuffer }
        decoder.draw(raster, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
    }
    let resized = resizeBGRA(source, width: image.width, height: image.height,
                             targetWidth: lb.resizedWidth, targetHeight: lb.resizedHeight,
                             antialias: side == 160)
    let destination = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    for y in 0..<side {
        for x in 0..<side {
            let offset = y * stride + x * 4
            destination[offset] = 114; destination[offset+1] = 114
            destination[offset+2] = 114; destination[offset+3] = 255
        }
    }
    for y in 0..<lb.resizedHeight {
        for x in 0..<lb.resizedWidth {
            let src = (y * lb.resizedWidth + x) * 4
            let dst = (y + lb.top) * stride + (x + lb.left) * 4
            for channel in 0..<4 { destination[dst+channel] = resized[src+channel] }
        }
    }
    return buffer
}

public final class InferenceEngine {
    let posture: MLModel
    let blood: MLModel
    public init(postureURL: URL, bloodURL: URL, computeUnits: MLComputeUnits = .cpuOnly) throws {
        let config = MLModelConfiguration(); config.computeUnits = computeUnits
        posture = try MLModel(contentsOf: postureURL, configuration: config)
        blood = try MLModel(contentsOf: bloodURL, configuration: config)
        guard posture.modelDescription.inputDescriptionsByName["image"]?.imageConstraint?.pixelsWide == 160,
              blood.modelDescription.inputDescriptionsByName["image"]?.imageConstraint?.pixelsWide == 640 else {
            throw InferenceError.invalidContract
        }
    }
    public func postureScores(_ image: CGImage) throws -> [Double] {
        let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: letterboxedBuffer(image, side: 160))])
        guard let array = try posture.prediction(from: input).featureValue(for: "probabilities")?.multiArrayValue,
              array.count == 4 else { throw InferenceError.missingOutput }
        return (0..<4).map { array[$0].doubleValue }
    }
    public func bloodDetections(_ image: CGImage) throws -> [Detection] {
        let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: letterboxedBuffer(image, side: 640))])
        guard let array = try blood.prediction(from: input).featureValue(for: "var_1400")?.multiArrayValue,
              array.shape.map(\.intValue) == [1,5,8400] else { throw InferenceError.missingOutput }
        let lb = Letterbox(width: image.width, height: image.height, side: 640)
        var candidates: [Detection] = []
        for i in 0..<8400 {
            func value(_ channel: Int) -> Double { array[[0, NSNumber(value: channel), NSNumber(value: i)]].doubleValue }
            let confidence = value(4)
            if confidence >= 0.25, confidence.isFinite,
               let box = lb.restore(cx: value(0), cy: value(1), w: value(2), h: value(3)) {
                candidates.append(Detection(id: i, box: box, label: "Blood", score: confidence))
            }
        }
        return suppress(candidates)
    }
    public func analyze(_ image: CGImage) throws -> [Detection] {
        let request = VNDetectHumanRectanglesRequest()
        request.upperBodyOnly = false
        try VNImageRequestHandler(cgImage: image, orientation: .up).perform([request])
        let names = ["Lying", "Sitting", "Standing", "Other"]
        var result: [Detection] = []
        for (i, person) in (request.results ?? []).filter({ $0.confidence >= 0.35 }).prefix(12).enumerated() {
            let box = visionBox(person.boundingBox).intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
            let pixels = CGRect(x: box.minX * Double(image.width), y: box.minY * Double(image.height),
                                width: box.width * Double(image.width), height: box.height * Double(image.height)).integral
            guard let crop = image.cropping(to: pixels) else { continue }
            let scores = try postureScores(crop)
            guard let index = scores.indices.max(by: { scores[$0] < scores[$1] }) else { continue }
            result.append(Detection(id: 10000+i, box: box, label: names[index], score: scores[index]))
        }
        result.append(contentsOf: try bloodDetections(image))
        return result
    }
}
