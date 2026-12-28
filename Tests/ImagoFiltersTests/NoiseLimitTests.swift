// ObjectDetection and SpectrumSpots on planted pictures (no fixtures): nothing in noise, what was planted where it was planted, and the
// refusals. The comparison with the Python writing of both is in ImagoKitParityTests.
import Foundation
import ImagoCore
import ImagoFilters
import Testing

@Suite struct NoiseLimitTests {
    /// Normal deviates from a small generator, the same on every run.
    private func normal(_ count: Int, seed: UInt64) -> [Float] {
        var state = seed
        func next() -> Double {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return (Double((z ^ (z >> 31)) >> 11) + 0.5) / Double(1 << 53)
        }
        return (0..<count).map { _ in Float((-2 * log(next())).squareRoot() * cos(2 * Double.pi * next())) }
    }

    private func planted(_ n: Int, noise seed: UInt64, _ height: Float, where inside: (Int, Int) -> Bool) -> [Float] {
        var a = normal(n * n, seed: seed)
        for r in 0..<n { for c in 0..<n where inside(r, c) { a[r * n + c] += height } }
        return a
    }

    /// Issue Electron-Microscopy-Studio#1375 and the walk of 28 December 2026: a fixed or an Otsu threshold gives thousands here.
    @Test func noiseHoldsNoObjects() throws {
        var pictures = 0
        for seed in 1...20 as ClosedRange<UInt64> where try ObjectDetection.find(normal(128 * 128, seed: seed), rows: 128, columns: 128) != nil { pictures += 1 }
        #expect(pictures <= 1, "one in a hundred expected")
    }

    @Test(arguments: [Float(3), -3]) func theSideAndTheDiscAreFound(_ height: Float) throws {
        let a = planted(128, noise: 7, height) { r, c in (r - 60) * (r - 60) + (c - 70) * (c - 70) <= 400 }
        let d = try #require(try ObjectDetection.find(a, rows: 128, columns: 128))
        #expect(d.side == (height > 0 ? .brighter : .darker))
        let parts = try ObjectDetection.separate(d.mask, rows: 128, columns: 128)
        #expect(parts.count == 1)
        let area = Double(d.mask.count { $0 })
        #expect(abs(area - 1257) < 0.1 * 1257, "\(area)")
    }

    /// The size is the particle's, not the smoothing's that found it.
    @Test func aSmallDiscKeepsItsArea() throws {
        let a = planted(128, noise: 11, 6) { r, c in (r - 60) * (r - 60) + (c - 70) * (c - 70) <= 36 }
        let d = try #require(try ObjectDetection.find(a, rows: 128, columns: 128))
        #expect(abs(Double(d.mask.count { $0 }) - 113) < 12, "\(d.mask.count { $0 })")
    }

    /// Two discs of the same size, one five times as high: each is outlined at half its own height.
    @Test func aWeakDiscBesideAStrongOneKeepsItsArea() throws {
        var a = planted(128, noise: 13, 4) { r, c in (r - 40) * (r - 40) + (c - 40) * (c - 40) <= 64 }
        for r in 0..<128 { for c in 0..<128 where (r - 88) * (r - 88) + (c - 88) * (c - 88) <= 64 { a[r * 128 + c] += 20 } }
        let d = try #require(try ObjectDetection.find(a, rows: 128, columns: 128))
        let parts = try ObjectDetection.separate(d.mask, rows: 128, columns: 128)
        #expect(parts.count == 2)
        for l in 1...2 as ClosedRange<Int32> {
            let area = parts.labels.count { $0 == l }
            #expect(abs(area - 197) <= 20, "\(area)")
        }
    }

    @Test func aLongNeedleIsOnePieceAndTouchingDiscsAreTwo() throws {
        let needle = planted(160, noise: 3, -4) { r, c in abs(r - 80) <= 4 && abs(c - 80) <= 60 }
        let d = try #require(try ObjectDetection.find(needle, rows: 160, columns: 160))
        #expect(try ObjectDetection.separate(d.mask, rows: 160, columns: 160).count == 1)
        for (h, w) in [(40, 50), (40, 80), (12, 140)] {   // #1375: a 40 × 80 rectangle became five parts
            let m = (0..<160 * 160).map { (i: Int) -> Bool in abs(i / 160 - 80) * 2 < h && abs(i % 160 - 80) * 2 < w }
            #expect(try ObjectDetection.separate(m, rows: 160, columns: 160).count == 1)
        }
        let two = (0..<160 * 160).map { (i: Int) -> Bool in
            let y = i / 160 - 80, x = i % 160
            return y * y + (x - 60) * (x - 60) <= 400 || y * y + (x - 97) * (x - 97) <= 400
        }
        #expect(try ObjectDetection.separate(two, rows: 160, columns: 160).count == 2)
    }

    @Test func emptyAndFullMasks() throws {
        #expect(try ObjectDetection.separate([Bool](repeating: false, count: 12), rows: 3, columns: 4).count == 0)
        #expect(try ObjectDetection.separate([Bool](repeating: true, count: 12), rows: 3, columns: 4).count == 1)
        #expect(try ObjectDetection.find([Float](repeating: 5, count: 400), rows: 20, columns: 20) == nil)
        #expect(try ObjectDetection.find([5], rows: 1, columns: 1) == nil)
    }

    /// Exponential power, the spectrum of white noise, on a slope; then one bin raised.
    @Test func onlyARaisedBinIsASpot() throws {
        let n = 128
        func spectrum(_ seed: UInt64) -> [Double] {
            let a = normal(n * n, seed: seed), b = normal(n * n, seed: seed &+ 1000)
            return (0..<n * n).map { (i: Int) -> Double in
                let q = hypot(Double(i / n - n / 2), Double(i % n - n / 2))
                let power = Double(a[i] * a[i] + b[i] * b[i]) / 2
                return power * exp(-q / 25)
            }
        }
        var pictures = 0
        for seed in 1...20 as ClosedRange<UInt64> where try !SpectrumSpots.find(power: spectrum(seed), rows: n, columns: n).isEmpty { pictures += 1 }
        #expect(pictures <= 1, "one in a hundred expected")
        var p = spectrum(50)
        p[90 * n + 80] = 40 * exp(-hypot(26, 16) / 25)
        let spots = try SpectrumSpots.find(power: p, rows: n, columns: n)
        #expect(spots.map(\.row) == [90] && spots.map(\.column) == [80])
        #expect(try #require(spots.first).falseAlarms < 0.01)
    }

    @Test func badCallsAreRefused() {
        let a = [Float](repeating: 0, count: 16)
        #expect(throws: FilterError.shape) { try ObjectDetection.find(a, rows: 4, columns: 5) }
        #expect(throws: FilterError.self) { try ObjectDetection.find(a.map { _ in .nan }, rows: 4, columns: 4) }
        #expect(throws: FilterError.self) { try ObjectDetection.find(a, rows: 4, columns: 4, settings: .init(smoothing: -1)) }
        #expect(throws: FilterError.self) { try ObjectDetection.find(a, rows: 4, columns: 4, settings: .init(falseAlarmRate: 0)) }
        #expect(throws: FilterError.shape) { try ObjectDetection.separate([true], rows: 2, columns: 2) }
        #expect(throws: FilterError.shape) { try SpectrumSpots.find(power: [1], rows: 2, columns: 2) }
        #expect(throws: FilterError.self) { try SpectrumSpots.find(power: [-1], rows: 1, columns: 1) }
        #expect(throws: FilterError.self) { try SpectrumSpots.find(power: [1], rows: 1, columns: 1, settings: .init(spacing: 1)) }
    }
}
