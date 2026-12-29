// ObjectDetection and SpectrumSpots against the second writing of both on NumPy, SciPy and scikit-image
// (tools/noise-limits/pins.py). Choices, places and counts are exact; the numbers hold assert_allclose's float32 default (rtol 1e-5),
// their steps being rounded to Float32 at different places; masks may differ where a pixel sits on its threshold (at most 2 of 25,600).
import Foundation
@testable import ImagoFilters
import ImagoCore
import ImagoKitTestSupport
import Testing

struct NoiseLimitPins: Decodable, Sendable {
    struct Found: Decodable, Sendable {
        let side: Int, sigma, scale, noise, limit, contrast, sharpness: Double, weaker: Int, mask: Data, parts: Int, areas: [Int]
    }
    struct Object: Decodable, Sendable, CustomStringConvertible {
        let name: String, rows, columns: Int, pixels: Data, side: Int?, sigma: Double?, uneven: Bool?, least_height: Double?, found: Found?
        var description: String { name }
    }
    struct Shape: Decodable, Sendable, CustomStringConvertible {
        let name: String, rows, columns: Int, mask: Data, labels: Int, areas: [Int]
        var description: String { name }
    }
    struct Spot: Decodable, Sendable { let row, column: Int, radius, ratio, falseAlarms: Double }
    struct Spectrum: Decodable, Sendable, CustomStringConvertible {
        let name: String, rows, columns: Int, pixels: Data, hann: Bool, spots: [Spot]
        var description: String { name }
    }
    struct Law: Decodable, Sendable { let x, d1, d2, tail: Double }
    struct Height: Decodable, Sendable { let rate, area, squaredWidth, height: Double }
    let objects: [Object], shapes: [Shape], spectra: [Spectrum], fLaw: [Law], heights, measuredHeights: [Height]

    static let all: NoiseLimitPins = {
        let url = FixtureDirs.fixtures(of: "ImagoFiltersTests").appendingPathComponent("noise-limit-pins.json")
        return try! JSONDecoder().decode(NoiseLimitPins.self, from: Data(contentsOf: url))
    }()
    static func bits(_ d: Data, _ n: Int) -> [Bool] {
        let bytes = [UInt8](d)
        return (0..<n).map { (i: Int) -> Bool in
            let bit: UInt8 = 0x80 >> UInt8(i % 8)
            return bytes[i / 8] & bit != 0
        }
    }
}

private func close(_ a: Double, _ b: Double, _ rtol: Double) -> Bool { abs(a - b) <= rtol * abs(b) }

@Test(arguments: NoiseLimitPins.all.objects)
func objectsMatchTheReference(_ c: NoiseLimitPins.Object) throws {
    let settings = ObjectDetection.Settings(side: c.side.flatMap(ObjectDetection.Side.init), smoothing: c.sigma, unevenBackground: c.uneven ?? false,
                                            leastHeight: c.least_height ?? 0.5)
    let got = try ObjectDetection.find(c.pixels.map(Float.init), rows: c.rows, columns: c.columns, settings: settings)
    guard let want = c.found else { #expect(got == nil); return }
    let d = try #require(got)
    #expect(d.weaker == want.weaker)
    #expect(d.side.rawValue == want.side && d.smoothing == want.sigma && (d.backgroundScale ?? 0) == want.scale)
    // A noiseless picture's noise is the rounding of its smoothing: only its objects are compared.
    if want.noise > 0 {
        #expect(close(d.noise, want.noise, 1e-5) && close(d.limit, want.limit, 1e-5) && close(d.sharpness, want.sharpness, 1e-5),
                "\(d.noise) \(want.noise) \(d.limit) \(want.limit) \(d.sharpness) \(want.sharpness)")
    }
    #expect(close(d.contrast, want.contrast, 1e-5), "\(d.contrast) \(want.contrast)")
    #expect(zip(d.mask, NoiseLimitPins.bits(want.mask, c.rows * c.columns)).filter { $0 != $1 }.count <= 2)
    let parts = try ObjectDetection.separate(d.mask, rows: c.rows, columns: c.columns)
    try #require(parts.count == want.parts)
    var areas = [Int](repeating: 0, count: parts.count)
    for l in parts.labels where l > 0 { areas[Int(l) - 1] += 1 }
    #expect(zip(areas, want.areas).allSatisfy { abs($0 - $1) <= 2 }, "\(areas) \(want.areas)")
}

@Test(arguments: NoiseLimitPins.all.shapes)
func separatedShapesMatchTheReference(_ c: NoiseLimitPins.Shape) throws {
    let got = try ObjectDetection.separate(NoiseLimitPins.bits(c.mask, c.rows * c.columns), rows: c.rows, columns: c.columns)
    var areas = [Int](repeating: 0, count: got.count)
    for l in got.labels where l > 0 { areas[Int(l) - 1] += 1 }
    #expect(got.count == c.labels && areas == c.areas)
}

@Test(arguments: NoiseLimitPins.all.spectra)
func spectrumSpotsMatchTheReference(_ c: NoiseLimitPins.Spectrum) throws {
    var im = c.pixels.map(Double.init)
    let window: (Int) -> [Double] = { n in
        (0..<n).map { (i: Int) -> Double in
            let angle = 2 * Double.pi * Double(i) / Double(n)
            return 0.5 - 0.5 * cos(angle)
        }
    }
    let taper = c.hann ? (rows: window(c.rows), columns: window(c.columns)) : nil
    if let taper { for r in 0..<c.rows { for k in 0..<c.columns { im[r * c.columns + k] *= taper.rows[r] * taper.columns[k] } } }
    let mean = im.reduce(0, +) / Double(im.count)
    let got = try SpectrumSpots.find(power: centredPower(im.map { $0 - mean }, c.rows, c.columns), rows: c.rows, columns: c.columns, taper: taper)
    try #require(got.count == c.spots.count)
    for (g, w) in zip(got, c.spots) {
        #expect(g.row == w.row && g.column == w.column && g.radius == w.radius)
        #expect(close(g.ratio, w.ratio, 1e-7) && close(g.falseAlarms, w.falseAlarms, 1e-7), "\(g) \(w)")
    }
}

@Test func theLawsMatchSciPy() {
    for c in NoiseLimitPins.all.fLaw { #expect(close(FLaw.upperTail(c.x, c.d1, c.d2), c.tail, 1e-9), "\(c)") }
    for c in NoiseLimitPins.all.heights { #expect(close(NoiseLimit.height(rate: c.rate, area: c.area, squaredWidth: c.squaredWidth), c.height, 1e-9)) }
    for c in NoiseLimitPins.all.measuredHeights {
        let got = NoiseLimit.measuredHeight(rate: c.rate, area: c.area, squaredWidth: c.squaredWidth)
        #expect(c.height > 1000 ? got == .infinity : close(got, c.height, 1e-9), "\(c) \(got)")
    }
}

/// |F|², zero frequency at (rows / 2, columns / 2), by plain sums along each axis.
private func centredPower(_ a: [Double], _ rows: Int, _ columns: Int) -> [Double] {
    func pass(_ re: [Double], _ im: [Double], _ lines: Int, _ n: Int) -> ([Double], [Double]) {   // transforms each line of n, transposed
        let angles = (0..<n).map { (i: Int) -> Double in 2 * Double.pi * Double(i) / Double(n) }
        let co = angles.map { cos($0) }, si = angles.map { sin($0) }
        var outRe = [Double](repeating: 0, count: lines * n), outIm = outRe
        for l in 0..<lines {
            for k in 0..<n {
                var x = 0.0, y = 0.0, phase = 0
                for j in 0..<n {
                    let r = re[l * n + j], i = im[l * n + j]
                    x += r * co[phase] + i * si[phase]; y += i * co[phase] - r * si[phase]
                    phase += k; if phase >= n { phase -= n }
                }
                outRe[k * lines + l] = x; outIm[k * lines + l] = y
            }
        }
        return (outRe, outIm)
    }
    let first = pass(a, [Double](repeating: 0, count: a.count), rows, columns)
    let (re, im) = pass(first.0, first.1, columns, rows)
    var out = [Double](repeating: 0, count: a.count)
    for r in 0..<rows {
        for c in 0..<columns {
            let x = re[r * columns + c], y = im[r * columns + c]
            out[((r + rows / 2) % rows) * columns + (c + columns / 2) % columns] = x * x + y * y
        }
    }
    return out
}
