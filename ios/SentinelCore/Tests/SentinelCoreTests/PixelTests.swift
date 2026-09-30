import XCTest
import CoreGraphics
import CoreVideo
@testable import SentinelCore
final class PixelTests: XCTestCase {
    func testRGBAndTopRowArePreserved() throws {
        // CGImage raster: red top row, blue bottom row. No resize ambiguity.
        let bytes: [UInt8] = [255,0,0,255, 255,0,0,255, 0,0,255,255, 0,0,255,255]
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let image = CGImage(width: 2, height: 2, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: 8, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let buffer = try letterboxedBuffer(image, side: 2)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let data = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        // BGRA model input: top red, bottom blue.
        XCTAssertEqual(data[0], 0); XCTAssertEqual(data[2], 255)
        let row = CVPixelBufferGetBytesPerRow(buffer)
        XCTAssertEqual(data[row], 255); XCTAssertEqual(data[row+2], 0)
    }
}
