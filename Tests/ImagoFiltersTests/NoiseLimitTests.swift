// ObjectDetection and SpectrumSpots on planted pictures (no fixtures): nothing in noise, what was planted where it was planted, and the
// refusals. The comparison with the Python writing of both is in ImagoKitParityTests.
import Foundation
import ImagoCore
import ImagoFFT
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

    enum Noise: CaseIterable { case white, correlated, clipped, tenthOfACount, oneCount }

    private func noise(_ kind: Noise, _ n: Int, seed: UInt64) throws -> [Float] {
        let a = normal(n * n, seed: seed)
        /// Counts of a Poisson law, by its distribution function.
        func counts(_ mean: Double) -> [Float] {
            a.map { v in
                let u = 0.5 * erfc(-Double(v) / 2.0.squareRoot())
                var k = 0, term = exp(-mean), sum = term
                while sum < u && k < 60 { k += 1; term *= mean / Double(k); sum += term }
                return Float(k)
            }
        }
        return switch kind {
        case .white: a
        case .correlated: try SeparableFilters.gaussianFilter(a, rows: n, columns: n, sigma: (2, 2))
        case .clipped: a.map { max($0, 0) }
        case .tenthOfACount: counts(0.1)
        case .oneCount: counts(1)
        }
    }

    /// The stated rate, over 200 pictures of each kind: at 1 in 20, 10 are expected and more than 18 come by chance once in 200. The walk of
    /// 28 December 2026: a fixed or an Otsu threshold gives thousands of objects in every one.
    @Test(arguments: Noise.allCases) func noiseGivesObjectsNoOftenerThanTheRate(_ kind: Noise) throws {
        var pictures = 0
        for seed in 1...200 as ClosedRange<UInt64> {
            let a = try noise(kind, 128, seed: seed)
            if try ObjectDetection.find(a, rows: 128, columns: 128, settings: .init(falseAlarmRate: 0.05)) != nil { pictures += 1 }
        }
        #expect(pictures <= 18, "\(pictures) of 200")
    }

    /// A smoothing the caller gives holds the rate too, also one so coarse that the picture has few independent patches.
    @Test(arguments: [1.0, 16, 40]) func aGivenSmoothingHoldsTheRate(_ sigma: Double) throws {
        var pictures = 0
        for seed in 1...200 as ClosedRange<UInt64> {
            let a = normal(96 * 96, seed: seed)
            if try ObjectDetection.find(a, rows: 96, columns: 96, settings: .init(smoothing: sigma, falseAlarmRate: 0.05)) != nil { pictures += 1 }
        }
        #expect(pictures <= 18, "\(pictures) of 200")
    }

    /// Few counts: the disc is found, in one piece, without crumbs beside it.
    @Test func aDiscOfFewCountsIsOnePiece() throws {
        let low = try noise(.tenthOfACount, 160, seed: 5), high = try noise(.oneCount, 160, seed: 6)
        let a = (0..<160 * 160).map { (i: Int) -> Float in
            let y = i / 160 - 80, x = i % 160 - 80
            return y * y + x * x <= 576 ? high[i] : low[i]
        }
        let d = try #require(try ObjectDetection.find(a, rows: 160, columns: 160))
        #expect(d.side == .brighter)
        #expect(try ObjectDetection.separate(d.mask, rows: 160, columns: 160).count == 1)
        #expect(abs(Double(d.mask.count { $0 }) - 1793) < 0.12 * 1793, "\(d.mask.count { $0 })")
    }

    /// Hot pixels are not particles, and do not hide the one there is.
    @Test func hotPixelsAreNotObjects() throws {
        var a = planted(128, noise: 17, 3) { r, c in (r - 60) * (r - 60) + (c - 70) * (c - 70) <= 400 }
        for i in stride(from: 311, to: a.count, by: 499) { a[i] = 400 }
        let d = try #require(try ObjectDetection.find(a, rows: 128, columns: 128))
        #expect(try ObjectDetection.separate(d.mask, rows: 128, columns: 128).count == 1)
        #expect(abs(Double(d.mask.count { $0 }) - 1257) < 0.1 * 1257, "\(d.mask.count { $0 })")
        #expect(try ObjectDetection.find(a.map { $0 > 100 ? 0 : $0 }, rows: 128, columns: 128)?.smoothing == d.smoothing)
    }

    /// A large offset costs the noise no digits.
    @Test func anOffsetChangesNothing() throws {
        let a = planted(128, noise: 7, 3) { r, c in (r - 60) * (r - 60) + (c - 70) * (c - 70) <= 400 }.map { ($0 * 16).rounded() }
        let d = try #require(try ObjectDetection.find(a, rows: 128, columns: 128))
        #expect(try ObjectDetection.find(a.map { $0 + 1_000_000 }, rows: 128, columns: 128) == d)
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

    /// A particle five noise units high, 3 pixels from one of 20: found with it as one, and outlined by itself. Without the crumb rule the
    /// second case falls into up to ten pieces.
    @Test(arguments: [(Float(5), nil as Double?), (9, 8)]) func aWeakDiscCloseToAStrongOneIsNotLost(_ weak: Float, _ smoothing: Double?) throws {
        for seed in 1...6 as ClosedRange<UInt64> {
            var a = planted(128, noise: seed, 20) { r, c in (r - 64) * (r - 64) + (c - 45) * (c - 45) <= 64 }
            for r in 0..<128 { for c in 0..<128 where (r - 64) * (r - 64) + (c - 65) * (c - 65) <= 64 { a[r * 128 + c] += weak } }
            let d = try #require(try ObjectDetection.find(a, rows: 128, columns: 128, settings: .init(smoothing: smoothing)))
            let parts = try ObjectDetection.separate(d.mask, rows: 128, columns: 128)
            #expect(parts.count == 2, "seed \(seed)")
            #expect(abs(parts.labels.count { $0 > 0 } - 394) <= 20, "\(parts.labels.count { $0 > 0 })")
        }
    }

    /// A disc a quarter as high as two others and far from them: counted by default, returned when asked for.
    @Test func aWeakerDiscFarAwayIsCountedOrReturned() throws {
        var a = planted(256, noise: 29, 20) { r, c in (r - 60) * (r - 60) + (min(abs(c - 60), abs(c - 190))) * (min(abs(c - 60), abs(c - 190))) <= 625 }
        for r in 0..<256 { for c in 0..<256 where (r - 190) * (r - 190) + (c - 120) * (c - 120) <= 100 { a[r * 256 + c] += 5 } }
        let some = try #require(try ObjectDetection.find(a, rows: 256, columns: 256))
        #expect(some.weaker == 1 && !some.mask[190 * 256 + 120])
        let all = try #require(try ObjectDetection.find(a, rows: 256, columns: 256, settings: .init(leastHeight: 0)))
        #expect(all.weaker == 0 && all.mask[190 * 256 + 120])
        #expect(try ObjectDetection.separate(all.mask, rows: 256, columns: 256).count == 3)
    }

    /// Faint patches that barely pass the limit are weaker than two small discs, also when they cover more area.
    @Test func wideFaintPatchesDoNotSetTheTypicalHeight() throws {
        var a = planted(256, noise: 37, 20) { r, c in (r - 60) * (r - 60) + (c - 60) * (c - 60) <= 64 || (r - 60) * (r - 60) + (c - 190) * (c - 190) <= 64 }
        for r in 120..<132 { for c in 0..<256 where c % 64 >= 20 && c % 64 < 44 { a[r * 256 + c] += 1.3 } }
        let d = try #require(try ObjectDetection.find(a, rows: 256, columns: 256, settings: .init(smoothing: 1)))
        #expect(d.weaker == 4)
        #expect(try ObjectDetection.separate(d.mask, rows: 256, columns: 256).count == 2)
    }

    /// Levelling keeps the rate for a bowl (corners six noise units below the centre), a wave and a hump off the centre.
    @Test(arguments: 0..<3) func anUnevenBackgroundHoldsNoObjects(_ shape: Int) throws {
        func background(_ y: Float, _ x: Float) -> Float {
            switch shape {
            case 0: -3 * (y * y + x * x)
            case 1: 5 * sin(5.66 * x)
            default: 10 * exp(-((y - 0.4) * (y - 0.4) + (x + 0.3) * (x + 0.3)) / 0.405)
            }
        }
        var pictures = 0
        for seed in 1...40 as ClosedRange<UInt64> {
            var a = normal(256 * 256, seed: seed)
            for r in 0..<256 { for c in 0..<256 { a[r * 256 + c] += background(Float(r) / 128 - 1, Float(c) / 128 - 1) } }
            if try ObjectDetection.find(a, rows: 256, columns: 256, settings: .init(unevenBackground: true, falseAlarmRate: 0.05)) != nil { pictures += 1 }
        }
        #expect(pictures <= 5, "\(pictures) of 40")
    }

    /// Smoothing flattens a small disc more than a large one: of the same height, neither is the weaker.
    @Test func smallDiscsOfTheSameHeightAreNotWeaker() throws {
        let a = planted(256, noise: 31, 6) { r, c in
            let far = { (y: Int, x: Int) in (r - y) * (r - y) + (c - x) * (c - x) }
            return far(70, 70) <= 900 || far(70, 190) <= 900 || [(190, 50), (190, 110), (190, 170), (150, 220)].contains { far($0.0, $0.1) <= 16 }
        }
        let d = try #require(try ObjectDetection.find(a, rows: 256, columns: 256))
        #expect(d.weaker == 0)
        #expect(try ObjectDetection.separate(d.mask, rows: 256, columns: 256).count == 6)
    }

    /// Sixteen small discs close together are not one large object.
    @Test func aSmallGroupStaysApart() throws {
        var apart = 0
        for seed in 1...8 as ClosedRange<UInt64> {
            let a = planted(256, noise: seed, 6) { r, c in
                (0..<16).contains { i in
                    let y = r - 108 - 13 * (i / 4), x = c - 108 - 13 * (i % 4)
                    return y * y + x * x <= 16
                }
            }
            let d = try #require(try ObjectDetection.find(a, rows: 256, columns: 256))
            if try ObjectDetection.separate(d.mask, rows: 256, columns: 256).count == 16 { apart += 1 }
        }
        #expect(apart == 8, "\(apart) of 8")
    }

    /// A speck of a few pixels, far under what a smoothing of 16 can find, is not let in by the large disc beside it.
    @Test func aSpeckBesideALargeDiscIsNotAnObject() throws {
        var a = planted(160, noise: 23, 30) { r, c in (r - 80) * (r - 80) + (c - 60) * (c - 60) <= 225 }
        for r in 79...81 { for c in 82...84 { a[r * 160 + c] += 10 } }
        let d = try #require(try ObjectDetection.find(a, rows: 160, columns: 160, settings: .init(smoothing: 16)))
        #expect(try ObjectDetection.separate(d.mask, rows: 160, columns: 160).count == 1)
    }

    /// A hole of 3 × 3 pixels is closed at a smoothing of 4 (a resolution element of 69 pixels); one of 149 pixels stays.
    @Test func onlyHolesTheSmoothingResolvesStay() throws {
        for (radius, stays) in [(1, false), (7, true)] {
            let a = planted(128, noise: 19, 20) { r, c in
                let far = (r - 64) * (r - 64) + (c - 64) * (c - 64)
                return far <= 400 && (radius == 1 ? max(abs(r - 64), abs(c - 64)) > 1 : far > radius * radius)
            }
            let d = try #require(try ObjectDetection.find(a, rows: 128, columns: 128, settings: .init(smoothing: 4)))
            #expect(d.mask[64 * 128 + 64] != stays)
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

    /// A large spectrum is searched in bands at once: spots on every few lines are found whole, wherever a band ends, in either precision.
    @Test func aLargeSpectrumHasNoSeams() throws {
        let rows = 512, columns = 400, a = normal(rows * columns, seed: 8), b = normal(rows * columns, seed: 9)
        var p = zip(a, b).map { ($0 * $0 + $1 * $1) / 2 }
        let planted = (0..<41).map { (row: 262 + 5 * $0, column: 60 + ($0 * 97) % 280) }
        for s in planted { p[s.row * columns + s.column] = 60 }
        let spots = try SpectrumSpots.find(power: .float32(p), rows: rows, columns: columns)
        #expect(spots.map { [$0.row, $0.column] }.sorted { $0[0] < $1[0] } == planted.map { [$0.row, $0.column] })
        #expect(try SpectrumSpots.find(power: p.map(Double.init), rows: rows, columns: columns) == spots)
        #expect(try SpectrumSpots.find(power: .float64(p.map(Double.init)), rows: rows, columns: columns) == spots)
        p[7] = .nan
        #expect(throws: FilterError.self) { try SpectrumSpots.find(power: .float32(p), rows: rows, columns: columns) }
    }

    /// One bin so weak against the strongest that their quotient is below the least Double hides no spot.
    @Test func aBinNextToNothingHidesNoSpot() throws {
        let n = 128, a = normal(n * n, seed: 10), b = normal(n * n, seed: 11)
        var p: [Double] = zip(a, b).map { (x: Float, y: Float) -> Double in
            let power = Double(x * x + y * y) / 2
            return power * 1e298
        }
        for k in 0..<60 {
            let row = 68 + k, column = 20 + (k * 37) % 90
            p[row * n + column] = 1e300
        }
        let spots = try SpectrumSpots.find(power: p, rows: n, columns: n)
        p[5] = 1e-30
        #expect(spots.count > 20)
        #expect(try SpectrumSpots.find(power: p, rows: n, columns: n) == spots)
    }

    /// The rings of an amorphous film under a lens with astigmatism: ovals, not spots.
    @Test(arguments: [1.0, 1.05, 1.1]) func ovalRingsHoldNoSpots(_ axes: Double) throws {
        let n = 256
        var pictures = 0
        for seed in 1...10 as ClosedRange<UInt64> {
            let a = normal(n * n, seed: seed), b = normal(n * n, seed: seed &+ 1000)
            let p = (0..<n * n).map { (i: Int) -> Double in
                let y = Double(i / n - n / 2) * axes / Double(n), x = Double(i % n - n / 2) / Double(n)
                let wave = sin(Double.pi * 40 * (y * y + x * x) + 0.4)
                return Double(a[i] * a[i] + b[i] * b[i]) / 2 * (wave * wave + 0.02)
            }
            if try !SpectrumSpots.find(power: p, rows: n, columns: n).isEmpty { pictures += 1 }
        }
        #expect(pictures <= 1, "\(pictures) of 10")
    }

    /// A wave along an axis, or one bin off it, is one spot at its own bin, not a second one at its mirror image.
    @Test(arguments: [(0, 40), (1, 40), (40, 0), (40, 30)]) func aWaveIsOneSpotAtItsBin(_ row: Int, _ column: Int) throws {
        let n = 256
        for seed in 1...6 as ClosedRange<UInt64> {
            let a = normal(n * n, seed: seed), b = normal(n * n, seed: seed &+ 1000)
            var p = [Double](repeating: 0, count: n * n)
            for i in p.indices {
                // A real picture's spectrum: each bin the conjugate of its mirror image.
                let r = i / n - n / 2, c = i % n - n / 2
                let j = ((n - i / n) % n) * n + (n - i % n) % n
                let first = min(i, j), wave = (r == row && c == column) || (r == -row && c == -column) ? 30.0 : 0
                let re = Double(a[first]) + wave, im = Double(b[first])
                p[i] = (re * re + im * im) / 2
            }
            let spots = try SpectrumSpots.find(power: p, rows: n, columns: n)
            #expect(spots.map(\.row) == [n / 2 + row] && spots.map(\.column) == [n / 2 + column], "seed \(seed): \(spots)")
        }
    }

    /// A strong lattice seldom fits the frame a whole number of times, and leaks along its row and column: one spot, no others.
    @Test(arguments: [1.0, 3, 10]) func aStrongWaveBetweenBinsLeavesNoOtherSpots(_ strength: Double) throws {
        let n = 256
        /// The transform of a wave of `f` periods over n pixels, bin by bin.
        func wave(_ f: Double) -> [(re: Double, im: Double)] {
            (0..<n).map { k in
                (0..<n).reduce(into: (re: 0, im: 0)) { sum, i in
                    let t = 2 * Double.pi * (f - Double(k - n / 2)) * Double(i) / Double(n)
                    sum.re += cos(t); sum.im += sin(t)
                }
            }
        }
        let up = (wave(40.5), wave(30.5)), down = (wave(-40.5), wave(-30.5))
        for seed in 1...6 as ClosedRange<UInt64> {
            let a = normal(n * n, seed: seed), b = normal(n * n, seed: seed &+ 1000)
            let p = (0..<n * n).map { (i: Int) -> Double in
                let r = i / n, c = i % n, j = ((n - r) % n) * n + (n - c) % n, first = min(i, j)
                let (y, x, v, u) = (up.0[r], up.1[c], down.0[r], down.1[c]), scale = strength / 2 / Double(n)
                let re = Double(a[first]) / 2.0.squareRoot() + scale * (y.re * x.re - y.im * x.im + v.re * u.re - v.im * u.im)
                let im = (i <= j ? 1 : -1) * Double(b[first]) / 2.0.squareRoot() + scale * (y.re * x.im + y.im * x.re + v.re * u.im + v.im * u.re)
                return re * re + im * im
            }
            let spots = try SpectrumSpots.find(power: p, rows: n, columns: n)
            #expect(spots.count == 1, "seed \(seed): \(spots.count)")
            #expect(spots.allSatisfy { (168...169).contains($0.row) && (158...159).contains($0.column) })
        }
    }

    /// An offset for each scan line, two noise units strong, lies in one column of the spectrum.
    @Test func lineNoiseHoldsNoSpots() throws {
        let n = 256
        var pictures = 0
        for seed in 1...20 as ClosedRange<UInt64> {
            let a = normal(n * n, seed: seed), b = normal(n * n, seed: seed &+ 1000)
            let p = (0..<n * n).map { (i: Int) -> Double in
                let power = Double(a[i] * a[i] + b[i] * b[i]) / 2
                return i % n == n / 2 ? power * Double(1 + 4 * n) : power
            }
            if try !SpectrumSpots.find(power: p, rows: n, columns: n).isEmpty { pictures += 1 }
        }
        #expect(pictures <= 1, "\(pictures) of 20")
    }

    /// Uneven illumination without a window leaves streaks along the axes, |F| ~ 1 / k: not spots.
    @Test func theStreaksOfUnevenIlluminationHoldNoSpots() throws {
        let n = 128
        var pictures = 0
        for seed in 1...20 as ClosedRange<UInt64> {
            let a = normal(n * n, seed: seed), b = normal(n * n, seed: seed &+ 1000)
            let p = (0..<n * n).map { (i: Int) -> Double in
                let y = Double(i / n - n / 2), x = Double(i % n - n / 2)
                let streak = (y == 0 ? 3000 / max(abs(x), 1) : 0) + (x == 0 ? 2000 / max(abs(y), 1) : 0)
                let re = Double(a[i]), im = Double(b[i]) + streak
                return (re * re + im * im) / 2
            }
            if try !SpectrumSpots.find(power: p, rows: n, columns: n).isEmpty { pictures += 1 }
        }
        #expect(pictures <= 1, "\(pictures) of 20")
    }

    @Test func badCallsAreRefused() {
        let a = [Float](repeating: 0, count: 16)
        #expect(throws: FilterError.shape) { try ObjectDetection.find(a, rows: 4, columns: 5) }
        #expect(throws: FilterError.self) { try ObjectDetection.find(a.map { _ in .nan }, rows: 4, columns: 4) }
        #expect(throws: FilterError.self) { try ObjectDetection.find(a, rows: 4, columns: 4, settings: .init(smoothing: -1)) }
        #expect(throws: FilterError.self) { try ObjectDetection.find(a, rows: 4, columns: 4, settings: .init(falseAlarmRate: 0)) }
        #expect(throws: FilterError.self) { try ObjectDetection.find(a, rows: 4, columns: 4, settings: .init(leastHeight: 2)) }
        #expect(throws: FilterError.shape) { try ObjectDetection.separate([true], rows: 2, columns: 2) }
        #expect(throws: FilterError.shape) { try SpectrumSpots.find(power: [1], rows: 2, columns: 2) }
        #expect(throws: FilterError.self) { try SpectrumSpots.find(power: [-1], rows: 1, columns: 1) }
        #expect(throws: FilterError.self) { try SpectrumSpots.find(power: [1], rows: 1, columns: 1, settings: .init(spacing: 1)) }
    }
}
