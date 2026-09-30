import Foundation
import CoreGraphics
import CoreVideo
import SentinelCore

// Standalone checks for Command Line Tools installations that do not include XCTest.
let landscape = Letterbox(width: 1280, height: 720, side: 640)
precondition(landscape.top == 140)
precondition(landscape.restore(cx: 320, cy: 320, w: 640, h: 360) == CGRect(x: 0, y: 0, width: 1, height: 1))
let portrait = Letterbox(width: 720, height: 1280, side: 640)
precondition(portrait.restore(cx: 20, cy: 100, w: 20, h: 40) == nil)
precondition(portrait.restore(cx: .nan, cy: 2, w: 1, h: 1) == nil)
let box = CGRect(x: 0, y: 0, width: 0.2, height: 0.2)
let items = [Detection(id: 0, box: box, label: "Blood", score: 0.8),
             Detection(id: 1, box: box, label: "Blood", score: 0.9),
             Detection(id: 2, box: box.offsetBy(dx: 0.6, dy: 0), label: "Blood", score: 0.7),
             Detection(id: 3, box: box, label: "Lying", score: 0.6)]
precondition(suppress(items).map(\.id) == [1,2,3])
precondition(suppress(items, limit: 1).map(\.id) == [1])
precondition(abs(visionBox(CGRect(x: 0.1,y: 0.6,width: 0.2,height: 0.3)).minY-0.1) < 1e-9)
let bytes: [UInt8] = [255,0,0,255, 255,0,0,255, 0,0,255,255, 0,0,255,255]
let provider = CGDataProvider(data: Data(bytes) as CFData)!
let image = CGImage(width: 2, height: 2, bitsPerComponent: 8, bitsPerPixel: 32,
    bytesPerRow: 8, space: CGColorSpaceCreateDeviceRGB(),
    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
    provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
let buffer = try letterboxedBuffer(image, side: 2)
CVPixelBufferLockBaseAddress(buffer, .readOnly)
let data = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
let row = CVPixelBufferGetBytesPerRow(buffer)
precondition(data[0] == 0 && data[2] == 255, "Top row must be red in BGRA")
precondition(data[row] == 255 && data[row+2] == 0, "Bottom row must be blue in BGRA")
CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
print("PASS: landscape restoration, padding rejection, NaN rejection, NMS, Vision origin, RGB order and pixel row orientation")
