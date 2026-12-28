//
//  ColumnReadingsTests.swift (ImagoColumnsTests)
//  The separation read from the image, the scatter of the positions and the means along planes, against planted lattices and Atomap's images.
//

import Foundation
@testable import ImagoColumns
import ImagoCore
import ImagoKitTestSupport
import Testing

/// Normal deviates from a fixed seed (Box and Muller).
private struct Noise {
    private var state: UInt64
    init(seed: UInt64) { state = seed }

    private mutating func uniform() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return (Double((z ^ (z >> 31)) >> 11) + 0.5) / 9_007_199_254_740_992
    }

    mutating func next() -> Double {
        let radius = (-2 * log(uniform())).squareRoot(), angle = 2 * Double.pi * uniform()
        return radius * cos(angle)
    }
}

/// A turned square lattice of round columns of height 1 on a background of 0.3. `second` is the height of a second sublattice in the cells' middles.
private func image(step: Double, sigma: Double, noise: Double, second: Double = 0, size: Int = 300) throws -> Micrograph {
    var columns: [AtomColumn] = []
    let ax = step * cos(0.2), ay = step * sin(0.2)
    let n = Int(Double(size) / step) + 2
    for i in -2 * n...2 * n {
        for j in -2 * n...2 * n {
            for (height, offset) in [(1.0, 0.0), (second, 0.5)] where height > 0 {
                let u = Double(i) + offset, v = Double(j) + offset
                let x = Double(size) / 2 + u * ax - v * ay, y = Double(size) / 2 + u * ay + v * ax
                guard x > -10, y > -10, x < Double(size) + 10, y < Double(size) + 10 else { continue }
                columns.append(AtomColumn(x: x, y: y, sigmaX: sigma, sigmaY: sigma, volume: height * 2 * .pi * sigma * sigma))
            }
        }
    }
    let drawn = try ColumnModel.image(of: columns, width: size, height: size, reach: 6)
    var random = Noise(seed: 7)
    let pixels = drawn.pixels.map { (value: Float) -> Float in value + 0.3 + Float(noise * random.next()) }
    return try Micrograph(width: size, height: size, pixels: pixels)
}

@Suite struct ColumnReadingsTests {
    /// Spacing 24: a separation from a third of it to nearly all of it finds each column once, with noise up to half a column's height.
    @Test(arguments: [0.02, 0.1, 0.3, 0.5]) func suggestsASeparationThatFindsEachColumnOnce(noise: Double) throws {
        let image = try image(step: 24, sigma: 4, noise: noise)
        let found = try #require(try ColumnFinder.suggestedSeparation(for: image))
        #expect(found.separation >= 8 && found.separation <= 21)
        #expect(found.range.contains(found.separation))
        // Between them it depends on the noise's draw whether a blur is needed.
        if noise != 0.1 { #expect((found.blur > 0) == (noise > 0.1)) }
        let source = found.blur > 0 ? try ColumnFinder.blurred(image, by: found.blur) : image
        let columns = try ColumnFinder.find(in: source, separation: found.separation)
        let inside = Double(300 - 2 * found.separation)
        #expect(abs(Double(columns.count) - inside * inside / (24 * 24)) < 0.12 * inside * inside / (24 * 24))
    }

    /// A clear second sublattice is found with the first; one a fifth as high is left out.
    @Test func suggestsForTwoSublattices() throws {
        let both = try #require(try ColumnFinder.suggestedSeparation(for: image(step: 26, sigma: 4, noise: 0.03, second: 0.6)))
        #expect(both.separation < 13)
        let first = try #require(try ColumnFinder.suggestedSeparation(for: image(step: 26, sigma: 4, noise: 0.03, second: 0.2)))
        #expect(first.separation > 13)
    }

    @Test func suggestsNothingWithoutColumns() throws {
        var random = Noise(seed: 3)
        let noise = try Micrograph(width: 200, height: 200, pixels: (0..<40000).map { _ in Float(10 + random.next()) })
        #expect(try ColumnFinder.suggestedSeparation(for: noise) == nil)
        let flat = try Micrograph(width: 100, height: 100, pixels: [Float](repeating: 1, count: 10000))
        #expect(try ColumnFinder.suggestedSeparation(for: flat) == nil)
        let ramp = try Micrograph(width: 100, height: 100, pixels: (0..<10000).map { Float($0 % 100 + $0 / 100) })
        #expect(try ColumnFinder.suggestedSeparation(for: ramp) == nil)
        let small = try Micrograph(width: 20, height: 20, pixels: (0..<400).map { Float($0 % 7) })
        #expect(try ColumnFinder.suggestedSeparation(for: small) == nil)
        #expect(throws: ColumnError.nonFinitePixel) {
            try ColumnFinder.suggestedSeparation(for: Micrograph(width: 50, height: 50, pixels: [Float](repeating: .nan, count: 2500)))
        }
    }

    // MARK: scatter

    /// Columns moved at random by 0.2 pixel along x and 0.1 along y, on a lattice whose lower part is stretched by 3 %.
    @Test func readsThePlantedScatter() throws {
        var random = Noise(seed: 11)
        var columns: [AtomColumn] = []
        for row in 0..<30 {
            for column in 0..<30 {
                let stretch = 0.03 * 20 * Double(max(0, row - 15))
                columns.append(AtomColumn(x: 20 * Double(column) + 0.2 * random.next(), y: 20 * Double(row) + stretch + 0.1 * random.next()))
            }
        }
        let directions = try ColumnPlanes.directions(of: columns)
        let scatter = try #require(try ColumnScatter.value(of: columns, along: Array(directions.prefix(2))))
        #expect(scatter.count == 2 * 30 * 28)
        // About 1700 values, two thirds of them independent of each other's columns: 5 % is two to three standard deviations.
        #expect(abs(scatter.x / 0.2 - 1) < 0.08 && abs(scatter.y / 0.1 - 1) < 0.08)
        #expect(abs(scatter.position / (0.025).squareRoot() - 1) < 0.08)
        // Five columns far off their places and one failed fit in the middle of the rest change little.
        for i in [100, 205, 333, 512, 700] { columns[i].x += 3 }
        columns[400].origin = .failedFit
        let after = try #require(try ColumnScatter.value(of: columns, along: Array(directions.prefix(2))))
        #expect(after.count == scatter.count - 6)
        #expect(abs(after.x / scatter.x - 1) < 0.03)
    }

    @Test func givesNoScatterForAFewColumns() throws {
        let columns = (0..<12).map { AtomColumn(x: Double($0 % 4) * 10, y: Double($0 / 4) * 10) }
        let direction = ColumnDirection(vector: ColumnPosition(x: 10, y: 0), planes: [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
        #expect(try ColumnScatter.value(of: columns, along: [direction]) == nil)
        #expect(throws: ColumnError.parameter("direction")) { try ColumnScatter.value(of: Array(columns.prefix(8)), along: [direction]) }
    }

    /// Rows 12 pixels apart with a value each, one value missing, the last row without any.
    @Test func meansAlongPlanes() throws {
        let columns = (0..<16).map { AtomColumn(x: Double($0 % 4) * 10, y: Double($0 / 4) * 12) }
        let direction = try #require(try ColumnPlanes.directions(of: columns).first { $0.vector.y == 0 })
        let values: [Double] = [1, 2, 3, 4, 5, .nan, 5, 8, 7, 7, 7, 7, .nan, .nan, .nan, .nan]
        let means = try ColumnPlanes.means(of: values, over: columns, along: direction)
        #expect(means.map(\.position) == [0, 12, 24])
        #expect(means.map(\.mean) == [2.5, 6, 7])
        #expect(means.map(\.count) == [4, 3, 4])
        #expect(abs(means[0].standardError - (5.0 / 12).squareRoot()) < 1e-12 && means[1].standardError == 1 && means[2].standardError == 0)
        #expect(throws: ColumnError.parameter("values")) { try ColumnPlanes.means(of: [1], over: columns, along: direction) }
    }
}
