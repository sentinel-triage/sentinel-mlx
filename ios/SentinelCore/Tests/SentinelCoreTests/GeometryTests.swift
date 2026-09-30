import XCTest
@testable import SentinelCore
final class GeometryTests: XCTestCase {
    func testLandscapeRestoresWholeFrame() throws {
        let lb = Letterbox(width: 1280, height: 720, side: 640)
        XCTAssertEqual(lb.top, 140)
        XCTAssertEqual(lb.restore(cx: 320, cy: 320, w: 640, h: 360), CGRect(x: 0, y: 0, width: 1, height: 1))
    }
    func testPortraitClipsPaddingAndRejectsPaddingOnly() {
        let lb = Letterbox(width: 720, height: 1280, side: 640)
        XCTAssertEqual(lb.left, 140)
        XCTAssertNil(lb.restore(cx: 20, cy: 100, w: 20, h: 40))
        XCTAssertEqual(lb.restore(cx: 320, cy: 320, w: 640, h: 640), CGRect(x: 0, y: 0, width: 1, height: 1))
        XCTAssertNil(lb.restore(cx: .nan, cy: 2, w: 1, h: 1))
    }
    func testNMSRetainsSeparateObjectsAndClasses() {
        let box = CGRect(x: 0, y: 0, width: 0.2, height: 0.2)
        let items = [Detection(id: 0, box: box, label: "blood", score: 0.8),
                     Detection(id: 1, box: box, label: "blood", score: 0.9),
                     Detection(id: 2, box: box.offsetBy(dx: 0.6, dy: 0), label: "blood", score: 0.7),
                     Detection(id: 3, box: box, label: "lying", score: 0.6)]
        XCTAssertEqual(suppress(items).map(\.id), [1, 2, 3])
        XCTAssertEqual(suppress(items, limit: 1).map(\.id), [1])
        XCTAssertEqual(suppress(items, limit: 0).count, 0)
    }
    func testVisionUsesBottomLeftOrigin() {
        let box = visionBox(CGRect(x: 0.1, y: 0.6, width: 0.2, height: 0.3))
        XCTAssertEqual(box.minY, 0.1, accuracy: 1e-9)
    }
}
