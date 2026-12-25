import Foundation

/// Separable triangle filter: Pillow-style antialias for posture; ordinary bilinear
/// for blood's OpenCV path. Quantization may differ by one level across runtimes.
func resizeBGRA(_ input: [UInt8], width: Int, height: Int, targetWidth: Int,
                targetHeight: Int, antialias: Bool) -> [UInt8] {
    func weights(_ source: Int, _ target: Int) -> [[(Int, Double)]] {
        let scale = Double(source) / Double(target)
        let support = antialias ? max(1, scale) : 1
        return (0..<target).map { coordinate in
            let center = (Double(coordinate) + 0.5) * scale
            let lower = max(0, Int(floor(center - support + 0.5)))
            let upper = min(source-1, Int(ceil(center + support - 0.5)))
            var values: [(Int, Double)] = []
            for index in lower...max(lower, upper) {
                let weight = max(0, 1 - abs((Double(index)+0.5-center)/support))
                if weight > 0 { values.append((index, weight)) }
            }
            let sum = values.reduce(0) { $0 + $1.1 }
            return values.map { ($0.0, $0.1/sum) }
        }
    }
    let horizontalWeights = weights(width, targetWidth)
    let verticalWeights = weights(height, targetHeight)
    var horizontal = [UInt8](repeating: 0, count: targetWidth * height * 4)
    for y in 0..<height {
        for x in 0..<targetWidth {
            for c in 0..<4 {
                let value = horizontalWeights[x].reduce(0.0) { $0 + Double(input[(y*width+$1.0)*4+c])*$1.1 }
                horizontal[(y*targetWidth+x)*4+c] = UInt8(clamping: Int(value.rounded()))
            }
        }
    }
    var output = [UInt8](repeating: 0, count: targetWidth * targetHeight * 4)
    for y in 0..<targetHeight {
        for x in 0..<targetWidth {
            for c in 0..<4 {
                let value = verticalWeights[y].reduce(0.0) { $0 + Double(horizontal[($1.0*targetWidth+x)*4+c])*$1.1 }
                output[(y*targetWidth+x)*4+c] = UInt8(clamping: Int(value.rounded()))
            }
        }
    }
    return output
}
