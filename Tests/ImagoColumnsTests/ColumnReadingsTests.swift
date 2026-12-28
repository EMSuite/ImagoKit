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

    mutating func uniform() -> Double {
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

/// A lattice of round columns of height 1 on a background of 0.3, its first step turned by 0.2 and its second at a right angle to it.
private func lattice(step: Double, sigma: Double, noise: Double, second: Double = 0, width: Int = 300, height: Int = 300,
                     from left: Double = -10) throws -> (image: Micrograph, columns: [AtomColumn]) {
    var columns: [AtomColumn] = []
    let ax = step * cos(0.2), ay = step * sin(0.2)
    let n = Int(Double(max(width, height)) / step) + 2
    for i in -2 * n...2 * n {
        for j in -2 * n...2 * n {
            for (tall, offset) in [(1.0, 0.0), (second, 0.5)] where tall > 0 {
                let u = Double(i) + offset, v = Double(j) + offset
                let x = Double(width) / 2 + u * ax - v * ay, y = Double(height) / 2 + u * ay + v * ax
                guard x > left, y > -10, x < Double(width) + 10, y < Double(height) + 10 else { continue }
                columns.append(AtomColumn(x: x, y: y, sigmaX: sigma, sigmaY: sigma, volume: tall * 2 * .pi * sigma * sigma))
            }
        }
    }
    let drawn = try ColumnModel.image(of: columns, width: width, height: height, reach: 6)
    var random = Noise(seed: 7)
    let pixels = drawn.pixels.map { (value: Float) -> Float in value + 0.3 + Float(noise * random.next()) }
    return (try Micrograph(width: width, height: height, pixels: pixels), columns)
}

/// Is every planted column at least `margin` inside the image found once, and nothing else there?
private func findsEach(_ planted: [AtomColumn], _ found: [AtomColumn], in image: Micrograph, margin: Double, within: Double) -> Bool {
    func inside(_ c: AtomColumn) -> Bool {
        c.x > margin && c.y > margin && c.x < Double(image.width) - margin && c.y < Double(image.height) - margin
    }
    func near(_ a: AtomColumn, _ list: [AtomColumn]) -> Int { list.count { hypot($0.x - a.x, $0.y - a.y) < within } }
    return planted.filter(inside).allSatisfy { near($0, found) == 1 } && found.filter(inside).allSatisfy { near($0, planted) == 1 }
}

@Suite struct ColumnReadingsTests {
    // MARK: the separation

    /// From 6 to 40 pixels apart, without noise and with noise of nearly half a column's height, on images longer than wide.
    @Test(arguments: [(6.13, 0.0), (8.13, 0.0), (8.13, 0.1), (10.13, 0.001), (24, 0.02), (24, 0.1), (24, 0.4), (40, 0.1)])
    func suggestsASeparationThatFindsEachColumnOnce(step: Double, noise: Double) throws {
        let (image, planted) = try lattice(step: step, sigma: step / 5, noise: noise, width: 260, height: 400)
        let reading = try ColumnFinder.readSeparation(of: image)
        let search = try #require(reading.suggestion), steady = try #require(reading.steady)
        let middle = (Double(steady.lowerBound) * Double(steady.upperBound)).squareRoot()
        #expect(search.separation == Int(middle.rounded()))
        #expect(reading.separations == 2..<44 && reading.counts.count == 42)
        #expect(findsEach(planted, try ColumnFinder.find(in: image, by: search), in: image, margin: step + 2, within: step / 3))
        // All counts are of the inner part of the image, 43 pixels from the edge.
        let expected = (260.0 - 86) * (400 - 86) / (step * step), counted = Double(reading.counts[search.separation - 2])
        #expect(abs(counted - expected) <= 0.15 * expected + 1)
    }

    /// A second sublattice nearly as high is found with the first; one a fifth as high is left out.
    @Test func suggestsForTwoSublattices() throws {
        let both = try lattice(step: 26, sigma: 4, noise: 0.03, second: 0.8)
        #expect(findsEach(both.columns, try found(both.image), in: both.image, margin: 28, within: 6))
        let first = try lattice(step: 26, sigma: 4, noise: 0.03, second: 0.2)
        #expect(findsEach(first.columns.filter { $0.volume > 50 }, try found(first.image), in: first.image, margin: 28, within: 6))
    }

    private func found(_ image: Micrograph) throws -> [AtomColumn] {
        try ColumnFinder.find(in: image, by: #require(try ColumnFinder.readSeparation(of: image).suggestion))
    }

    /// Half of the image empty: its many small noise peaks need the higher threshold.
    @Test func suggestsBesideAnEmptyArea() throws {
        let (image, planted) = try lattice(step: 20, sigma: 4, noise: 0.05, width: 400, from: 200)
        let search = try #require(try ColumnFinder.readSeparation(of: image).suggestion)
        #expect(search.relativeThreshold > 0.3)
        #expect(findsEach(planted, try ColumnFinder.find(in: image, by: search), in: image, margin: 22, within: 6))
    }

    /// A frame of one constant value costs no time and holds no columns, with and without a blur.
    @Test(.timeLimit(.minutes(1)), arguments: [0.0, 1.0]) func passesOverConstantAreas(blur: Double) throws {
        let (inner, planted) = try lattice(step: 20, sigma: 4, noise: 0.02, width: 700, height: 700)
        let pixels = inner.pixels.indices.map { (i: Int) -> Float in
            let x = i % 700, y = i / 700
            return min(x, y) < 100 || max(x, y) >= 600 ? 0.9 : inner.pixels[i]
        }
        let image = try Micrograph(width: 700, height: 700, pixels: pixels)
        #expect(try ColumnFinder.readSeparation(of: image).suggestion != nil)
        let found = try ColumnFinder.find(in: image, by: ColumnFinder.Search(separation: 7, blur: blur))
        // Up to 4 pixels into the frame the blur mixes both, and a peak there is seen from 7 further.
        #expect(found.allSatisfy { min($0.x, $0.y) >= 89 && max($0.x, $0.y) <= 611 })
        let whole = planted.filter { min($0.x, $0.y) > 122 && max($0.x, $0.y) < 578 }
        #expect(whole.allSatisfy { p in found.count { hypot($0.x - p.x, $0.y - p.y) < 6 } == 1 })
        let flat = try Micrograph(width: 700, height: 700, pixels: (0..<490_000).map { $0 == 200_300 ? 0 : 1 })
        #expect(try ColumnFinder.readSeparation(of: flat).suggestion == nil)
        let half = try Micrograph(width: 700, height: 700, pixels: inner.pixels.indices.map { $0 % 700 < 350 ? 3 : inner.pixels[$0] })
        #expect(try ColumnFinder.readSeparation(of: half).suggestion != nil)
        var random = Noise(seed: 5)
        let coarse = try Micrograph(width: 700, height: 700, pixels: (0..<490_000).map { _ in random.uniform() < 0.5 ? 1 : 2 })
        #expect(try ColumnFinder.readSeparation(of: coarse).suggestion == nil)
    }

    /// Columns with flat tops, from an image of twelve grey levels, are found as Atomap's way finds them.
    @Test(arguments: [2, 4, 6]) func keepsColumnsWithFlatTops(separation: Int) throws {
        let (smooth, _) = try lattice(step: 20, sigma: 5, noise: 0, second: 0.7)
        let image = try Micrograph(width: 300, height: 300, pixels: smooth.pixels.map { (9 * $0).rounded() })
        let search = ColumnFinder.Search(separation: separation)
        #expect(try ColumnFinder.find(in: image, by: search) == ColumnFinder.find(in: image, separation: separation))
        // One separation alone gives what it gives as one of several.
        #expect(try ColumnFinder.find(in: image, separation: separation) == ColumnFinder.find(in: image, separations: 1...8)[separation - 1])
        #expect(try ColumnFinder.readSeparation(of: image).suggestion != nil)
    }

    /// Of a large image the middle is read: here the only part with columns.
    @Test func readsTheMiddleOfALargeImage() throws {
        let (inner, _) = try lattice(step: 24, sigma: 5, noise: 0)
        var pixels = [Float](repeating: 0, count: 2600 * 300)
        for y in 0..<300 { for x in 0..<300 { pixels[y * 2600 + 1150 + x] = inner.pixels[y * 300 + x] } }
        let reading = try ColumnFinder.readSeparation(of: Micrograph(width: 2600, height: 300, pixels: pixels))
        for y in 0..<300 { for x in 0..<200 { pixels[y * 2600 + x] = 50 * Float((x * 7 + y * 13) % 11) } }
        let beside = try ColumnFinder.readSeparation(of: Micrograph(width: 2600, height: 300, pixels: pixels))
        #expect(reading.suggestion != nil && beside == reading)
    }

    /// Noise 200 pixels wide, twenty times, and images with nothing to count.
    @Test func suggestsNothingWithoutColumns() throws {
        var random = Noise(seed: 3)
        for _ in 0..<20 {
            let noise = try Micrograph(width: 200, height: 200, pixels: (0..<40000).map { _ in Float(10 + random.next()) })
            #expect(try ColumnFinder.readSeparation(of: noise).suggestion == nil)
        }
        // Counting noise: a few pixels with one count or two, strewn over an empty image.
        for rate in [0.01, 0.03, 0.1] {
            let counts = (0..<262_144).map { _ -> Float in Float((random.uniform() < rate ? 1 : 0) + (random.uniform() < rate ? 1 : 0)) }
            #expect(try ColumnFinder.readSeparation(of: Micrograph(width: 512, height: 512, pixels: counts)).suggestion == nil)
        }
        let flat = try Micrograph(width: 100, height: 100, pixels: [Float](repeating: 1, count: 10000))
        #expect(try ColumnFinder.readSeparation(of: flat).suggestion == nil)
        #expect(try ColumnFinder.find(in: flat, by: ColumnFinder.Search(separation: 5)).isEmpty)
        // Nowhere positive: no threshold, and a count for each separation all the same.
        let negative = try ColumnFinder.readSeparation(of: Micrograph(width: 200, height: 200, pixels: lattice(step: 20, sigma: 4, noise: 0, width: 200, height: 200).image.pixels.map { $0 - 5 }))
        #expect(negative.suggestion == nil && negative.counts.count == negative.separations.count && !negative.counts.isEmpty)
        let ramp = try Micrograph(width: 100, height: 100, pixels: (0..<10000).map { Float($0 % 100 + $0 / 100) })
        #expect(try ColumnFinder.readSeparation(of: ramp).suggestion == nil)
        let small = try ColumnFinder.readSeparation(of: Micrograph(width: 20, height: 20, pixels: (0..<400).map { Float($0 % 7) }))
        #expect(small.suggestion == nil && small.counts.isEmpty && small.separations.isEmpty)
        #expect(throws: ColumnError.nonFinitePixel) {
            try ColumnFinder.readSeparation(of: Micrograph(width: 50, height: 50, pixels: [Float](repeating: .nan, count: 2500)))
        }
        #expect(throws: ColumnError.parameter("separation")) { try ColumnFinder.find(in: flat, by: ColumnFinder.Search(separation: 0)) }
        #expect(throws: ColumnError.parameter("blur")) { try ColumnFinder.find(in: flat, by: ColumnFinder.Search(separation: 5, blur: 1e6)) }
        #expect(throws: ColumnError.parameter("blur")) { try ColumnFinder.find(in: flat, by: ColumnFinder.Search(separation: 5, blur: -1)) }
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
        // One standard deviation of the reading is about 4 % here.
        #expect(abs(scatter.x / 0.2 - 1) < 0.08 && abs(scatter.y / 0.1 - 1) < 0.08)
        #expect(abs(scatter.position / (0.025).squareRoot() - 1) < 0.08)
        // The same direction twice counts once.
        #expect(try ColumnScatter.value(of: columns, along: [directions[0], directions[0]])?.count == 30 * 28)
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
        #expect(throws: ColumnError.invalidColumn(12)) { try ColumnScatter.value(of: columns + [AtomColumn(x: .nan, y: 0)], along: [direction]) }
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

    /// A rhombic lattice turned by half a radian: the planes along its first step lie 20 sin(70°) pixels apart, one after the other, however the direction runs.
    @Test func meansOnAnObliqueLattice() throws {
        let ax = 24 * cos(0.5), ay = 24 * sin(0.5), angle = 0.5 + 70 * Double.pi / 180
        let bx = 20 * cos(angle), by = 20 * sin(angle)
        var columns: [AtomColumn] = []
        for v in 0..<8 {
            for u in 0..<9 {
                let i = Double(u), j = Double(v)
                columns.append(AtomColumn(x: i * ax + j * bx, y: i * ay + j * by))
            }
        }
        for direction in try ColumnPlanes.directions(of: columns).prefix(2) {
            let own = abs(direction.length - 24) < 0.1
            let apart: Double = (own ? 20 : 24) * sin(70 * Double.pi / 180)
            let means = try ColumnPlanes.means(of: ColumnPlanes.planeDistances(columns, along: direction), over: columns, along: direction)
            #expect(means.count == (own ? 7 : 8))
            for (k, m) in means.enumerated() {
                #expect(abs(m.position - Double(k) * apart) < 0.05 && abs(m.mean - apart) < 1e-6 && m.count == (own ? 9 : 8))
            }
        }
    }
}
