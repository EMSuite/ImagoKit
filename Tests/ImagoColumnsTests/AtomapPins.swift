//
//  AtomapPins.swift (ImagoColumnsTests)
//  Reads what tools/columns/pins.py wrote: Atomap 0.4.2's answers and the images they belong to.
//

import Foundation
import ImagoColumns
import ImagoCore
import ImagoKitTestSupport
import Testing

struct Positions: Decodable {
    let x: [Double], y: [Double]
    var columns: [AtomColumn] { zip(x, y).map { AtomColumn(x: $0, y: $1) } }
}

struct FittedPins: Decodable {
    let x: [Double], y: [Double], sigmaX: [Double], sigmaY: [Double], rotation: [Double], volume: [Double]
}

struct RefinementPins: Decodable { let start: Positions, centred: Positions, fitted: FittedPins }

struct ImagePin: Decodable {
    let file: String, width: Int, height: Int

    func micrograph() throws -> Micrograph {
        let data = try Data(contentsOf: FixtureDirs.fixtures(of: "ImagoColumnsTests").appendingPathComponent(file))
        let bytes = [UInt8](data), n = width * height
        let pixels: [Float]
        switch bytes.count / n {
        case 1: pixels = bytes.map { Float($0) }
        case 2: pixels = (0..<n).map { Float(UInt16(bytes[2 * $0]) | UInt16(bytes[2 * $0 + 1]) << 8) }
        default: pixels = (0..<n).map { i in
                Float(bitPattern: (0..<4).reduce(UInt32(0)) { $0 | UInt32(bytes[4 * i + $1]) << UInt32(8 * $1) })
            }
        }
        return try Micrograph(width: width, height: height, pixels: pixels)
    }
}

func pins<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
    let url = FixtureDirs.fixtures(of: "ImagoColumnsTests").appendingPathComponent("\(name)-pins.json")
    return try JSONDecoder().decode(type, from: Data(contentsOf: url))
}

/// The largest distance between our positions and the pinned ones.
func farthest(_ columns: [AtomColumn], _ x: [Double], _ y: [Double]) -> Double {
    guard columns.count == x.count else { return .infinity }
    return columns.indices.map { hypot(columns[$0].x - x[$0], columns[$0].y - y[$0]) }.max() ?? 0
}

/// Compares fits with Atomap's. The positions are held to `position` pixels, the widths and the volume to a thousandth, the tolerance of
/// Atomap's own accuracy tests for a width. A round column has no axis, so the angle counts from an ellipticity of 1.05.
func expectSame(_ columns: [AtomColumn], _ pins: FittedPins, position: Double = 1e-4, _ name: String,
                sourceLocation: SourceLocation = #_sourceLocation) {
    let far = farthest(columns, pins.x, pins.y)
    #expect(far <= position, "\(name): position \(far)", sourceLocation: sourceLocation)
    guard columns.count == pins.x.count else { return }
    for (i, c) in columns.enumerated() {
        let given = pins.volume[i] == 0
        #expect((c.origin == .failedFit) == given, "\(name) \(i): given up", sourceLocation: sourceLocation)
        guard !given, c.origin == .gaussian else { continue }
        let major = max(pins.sigmaX[i], pins.sigmaY[i]), minor = min(pins.sigmaX[i], pins.sigmaY[i])
        #expect(abs(c.majorSigma / major - 1) <= 1e-3 && abs(c.minorSigma / minor - 1) <= 1e-3, "\(name) \(i): widths", sourceLocation: sourceLocation)
        #expect(abs(c.volume / pins.volume[i] - 1) <= 1e-3, "\(name) \(i): volume", sourceLocation: sourceLocation)
        if major / minor > 1.05 {
            let angle = pins.sigmaX[i] > pins.sigmaY[i] ? pins.rotation[i] : pins.rotation[i] + .pi / 2
            #expect(abs(sin(c.majorAxisAngle - angle)) <= 1e-3, "\(name) \(i): axis", sourceLocation: sourceLocation)
        }
    }
}
