import Foundation

/// All boxes are normalized, origin top-left, in the displayed analysis frame.
public struct Detection: Identifiable {
    public let id: Int
    public let box: CGRect
    public let label: String
    public let score: Double
    public init(id: Int, box: CGRect, label: String, score: Double) {
        self.id = id; self.box = box; self.label = label; self.score = score
    }
}

public struct Letterbox {
    public let width: Int, height: Int, side: Int
    public let resizedWidth: Int, resizedHeight: Int, left: Int, top: Int
    public init(width: Int, height: Int, side: Int) {
        precondition(width > 0 && height > 0 && side > 0)
        self.width = width; self.height = height; self.side = side
        let scale = Double(side) / Double(max(width, height))
        resizedWidth = max(1, Int((Double(width) * scale).rounded(.toNearestOrEven)))
        resizedHeight = max(1, Int((Double(height) * scale).rounded(.toNearestOrEven)))
        left = (side - resizedWidth) / 2; top = (side - resizedHeight) / 2
    }
    public func restore(cx: Double, cy: Double, w: Double, h: Double) -> CGRect? {
        guard [cx, cy, w, h].allSatisfy(\.isFinite), w > 0, h > 0 else { return nil }
        let x1 = max(0, (cx - w/2 - Double(left)) / Double(resizedWidth))
        let y1 = max(0, (cy - h/2 - Double(top)) / Double(resizedHeight))
        let x2 = min(1, (cx + w/2 - Double(left)) / Double(resizedWidth))
        let y2 = min(1, (cy + h/2 - Double(top)) / Double(resizedHeight))
        guard x2 > x1, y2 > y1 else { return nil }
        return CGRect(x: x1, y: y1, width: x2-x1, height: y2-y1)
    }
}

public func intersectionOverUnion(_ a: CGRect, _ b: CGRect) -> Double {
    let i = a.intersection(b)
    let intersection = i.isNull ? 0 : i.width * i.height
    let union = a.width * a.height + b.width * b.height - intersection
    return union > 0 ? Double(intersection / union) : 0
}

public func suppress(_ detections: [Detection], iou: Double = 0.7, limit: Int = 300) -> [Detection] {
    guard limit > 0 else { return [] }
    let sorted = detections.filter { $0.score.isFinite }.sorted {
        $0.score == $1.score ? $0.id < $1.id : $0.score > $1.score
    }
    var kept: [Detection] = []
    for item in sorted {
        if !kept.contains(where: { $0.label == item.label && intersectionOverUnion($0.box, item.box) > iou }) {
            kept.append(item)
            if kept.count == limit { break }
        }
    }
    return kept
}

public func visionBox(_ box: CGRect) -> CGRect {
    CGRect(x: box.minX, y: 1-box.maxY, width: box.width, height: box.height)
}
