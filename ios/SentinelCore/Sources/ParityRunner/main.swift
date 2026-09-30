import Foundation
import CoreML
import CoreGraphics
import ImageIO
import SentinelCore

// Same native inference code as iOS. A macOS smoke/parity check, not a device benchmark.
let args = CommandLine.arguments
if args.count != 4 {
    fputs("Usage: swift run ParityRunner POSTURE.mlpackage BLOOD.mlpackage IMAGE_OR_DIRECTORY\n", stderr)
    exit(2)
}
let p = try MLModel.compileModel(at: URL(fileURLWithPath: args[1]))
let b = try MLModel.compileModel(at: URL(fileURLWithPath: args[2]))
let engine = try InferenceEngine(postureURL: p, bloodURL: b)
let input = URL(fileURLWithPath: args[3])
var isDirectory: ObjCBool = false
FileManager.default.fileExists(atPath: input.path, isDirectory: &isDirectory)
let images: [URL] = isDirectory.boolValue ? Array(try FileManager.default.contentsOfDirectory(at: input, includingPropertiesForKeys: nil)
    .filter { ["jpg", "jpeg", "png"].contains($0.pathExtension.lowercased()) }.sorted { $0.lastPathComponent < $1.lastPathComponent }.prefix(20)) : [input]
var results: [[String: Any]] = []
for url in images {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw InferenceError.imageBuffer }
    let scores = try engine.postureScores(image)
    let boxes = try engine.bloodDetections(image)
    results.append(["image": url.lastPathComponent, "posture": scores, "blood": boxes.map {
        ["box": [$0.box.minX, $0.box.minY, $0.box.width, $0.box.height], "confidence": $0.score] as [String: Any]
    }])
}
let json = try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
print(String(data: json, encoding: .utf8)!)
