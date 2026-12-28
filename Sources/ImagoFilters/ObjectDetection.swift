// SPDX-License-Identifier: GPL-3.0-only
//
//  ObjectDetection.swift (ImagoFilters)
//  Particles and precipitates of a micrograph told from its noise, with nothing set by hand: whether they are brighter or darker than
//  what surrounds them, how much smoothing they need, and the level they must pass. Fixed thresholds and Otsu's always split a picture
//  in two, so a picture of noise gives thousands of objects; here a picture without objects gives none.
//
//  METHOD, for each side (brighter, darker) and each smoothing of a ladder (Gaussian sigma 1, 2, 4 ... 32 pixels):
//    1. Background level and noise from the picture: a normal law cut at one sigma on both sides, by its first two moments, so
//       neither the objects nor others on the opposite side move it.
//    2. The limit: the height that `falseAlarmRate` maxima of a smooth Gaussian field of this size and correlation are expected to pass
//       (Worsley, Evans, Marrett and Neelin 1992, J. Cereb. Blood Flow Metab. 12, 900; Friston et al. 1994, Hum. Brain Mapp. 1, 210).
//       The rate is shared among all sides, smoothings and background scales tried, so it holds for the picture as a whole.
//    3. Objects reach the limit somewhere and extend to half their contrast (hysteresis); one smaller than the smoothing's own
//       resolution element is dropped.
//    The side and the smoothing whose outlines are sharpest against the noise win: the mean gradient on the outline over the
//    gradient's noise, times the square root of the outline's length.
//    4. Each object's outline is drawn again at half its own height, on the finest smoothing whose noise is a sixth of that height:
//       the smoothing that finds an object widens it. An object too weak for any finer smoothing keeps the outline it was found with,
//       and its area is then too large (a disc of radius 4 pixels at a height of one noise standard deviation: twice).
//  An uneven background is a choice of the caller (`unevenBackground`), as in ImageJ and ParticleSpy: then each picture is first
//  levelled by the median of its surroundings, at the scale that gives the sharpest outlines. Objects wider than about twice that
//  scale (a sixteenth of the picture's shorter side at most) are then taken for background.
//
//  LIMITS. The rate holds for noise that is even over the picture; bend contours and lattice fringes are not noise. A picture with
//  objects over most of its area has no background to measure. No Python package has this method whole: tools/noise-limits/reference.py
//  is a second writing of it on SciPy, and the pins compare the two.
//

import Foundation
import ImagoCore
import Synchronization

public nonisolated enum ObjectDetection {
    /// Which side of the background the objects lie on.
    public enum Side: Int, Sendable, Equatable, Hashable, CaseIterable {
        case brighter = 1
        case darker = -1
    }

    public struct Settings: Sendable, Equatable {
        /// nil tries both sides.
        public var side: Side?
        /// Gaussian sigma in pixels; nil tries `ObjectDetection.smoothings`.
        public var smoothing: Double?
        /// Level the picture first.
        public var unevenBackground: Bool
        /// The expected number of objects found in a picture of noise alone.
        public var falseAlarmRate: Double

        public init(side: Side? = nil, smoothing: Double? = nil, unevenBackground: Bool = false, falseAlarmRate: Double = 0.01) {
            self.side = side; self.smoothing = smoothing
            self.unevenBackground = unevenBackground; self.falseAlarmRate = falseAlarmRate
        }
    }

    /// The objects and what was chosen to find them. Heights are in the picture's units, measured from the background.
    public struct Detection: Sendable, Equatable {
        /// Row-major, true on an object.
        public let mask: [Bool]
        public let side: Side
        /// The smoothing the objects were found at (Gaussian sigma, pixels).
        public let smoothing: Double
        /// The levelling median's scale in pixels (its disc's radius is twice this); nil for an even background.
        public let backgroundScale: Double?
        /// The noise left after the smoothing (one standard deviation).
        public let noise: Double
        /// The height an object must reach.
        public let limit: Double
        /// The objects' own height (the median of their pixels above the limit), at `smoothing`.
        public let contrast: Double
        /// The outlines' sharpness against the noise, the score the choices were ranked by.
        public let sharpness: Double
    }

    /// The smoothings tried, in pixels. Those above a twentieth of the picture's shorter side are left out.
    public static let smoothings: [Double] = [1, 2, 4, 8, 16, 32]

    /// The objects of a picture (row-major `rows` × `columns`), or nil when nothing stands above its noise.
    public static func find(_ pixels: [Float], rows: Int, columns: Int, settings: Settings = Settings()) throws -> Detection? {
        guard rows > 0, columns > 0, pixels.count == ImagoSize.area(rows, columns) else { throw FilterError.shape }
        guard pixels.allSatisfy(\.isFinite) else { throw FilterError.parameter("pixel that is not finite") }
        guard settings.falseAlarmRate > 0, settings.falseAlarmRate <= 1 else { throw FilterError.parameter("falseAlarmRate") }
        if let s = settings.smoothing, !(s.isFinite && s > 0 && s <= 1024) { throw FilterError.parameter("smoothing") }
        guard rows > 1, columns > 1 else { return nil }
        let clean = despiked(pixels, rows, columns)
        let shorter = min(rows, columns)
        var scales: [Int?] = [nil]
        if settings.unevenBackground {
            var ladder: [Int?] = [], b = shorter / 16
            while b >= 16 { ladder.append(b); b /= 2 }
            scales = ladder.isEmpty ? [16] : ladder
        }
        var tries: [(sigma: Double, scale: Int?)] = []
        for sigma in settings.smoothing.map({ [$0] }) ?? smoothings {
            for scale in scales where settings.smoothing != nil || sigma == 1
                || (sigma <= Double(shorter) / 20 && scale.map({ sigma <= Double($0) / 4 }) ?? true) {
                tries.append((sigma, scale))
            }
        }
        let sides = settings.side.map { [$0] } ?? [.brighter, .darker]
        let rate = settings.falseAlarmRate / Double(tries.count * sides.count)
        var grounds: [Int: [Float]] = [:]
        for case let scale? in scales { grounds[scale] = try background(clean, rows, columns, scale: scale) }
        var best: Detection?
        var done = 0
        while done < tries.count {
            try Task.checkCancellation()
            let sigma = tries[done].sigma
            let group = tries[done...].prefix { $0.sigma == sigma }
            done += group.count
            let s = try SeparableFilters.gaussianFilter(clean, rows: rows, columns: columns, sigma: (sigma, sigma))
            let growth = (rows: edgeFactor(rows, sigma), columns: edgeFactor(columns, sigma))
            // The sides and the backgrounds of one smoothing, on every core.
            let jobs = group.flatMap { t in sides.map { (side: $0, scale: t.scale, ground: t.scale.flatMap { grounds[$0] }) } }
            for d in try inParallel(jobs.count, { i in
                try attempt(s, rows, columns, side: jobs[i].side, sigma: sigma, scale: jobs[i].scale, ground: jobs[i].ground, rate: rate, growth: growth)
            }) {
                if let d, d.sharpness > best?.sharpness ?? -.infinity { best = d }
            }
        }
        guard let best else { return nil }
        let outline = try redrawn(clean, rows, columns, best, ground: best.backgroundScale.flatMap { grounds[Int($0)] })
        // Holes no larger than the resolution element are noise in the object, not holes.
        let filled = try BinaryMorphology.removeSmallHoles(outline, width: columns, height: rows, maxSize: Int(element(best.smoothing)))
        return Detection(mask: filled, side: best.side, smoothing: best.smoothing,
                         backgroundScale: best.backgroundScale, noise: best.noise, limit: best.limit, contrast: best.contrast,
                         sharpness: best.sharpness)
    }

    /// The parts of touching objects: the watershed of the distance map, its basins joined again unless the neck between two of them is
    /// both under `neck` of the smaller one's half-width and `pixels` narrower than it. A needle or a rough disc has no such neck and
    /// stays one piece, however long it is; a fixed distance between centres cuts it into pieces of that length.
    public static func separate(_ mask: [Bool], rows: Int, columns: Int, neck: Double = 0.9,
                                pixels: Double = 1.5) throws -> Segmentation.LabelImage {
        guard rows > 0, columns > 0, mask.count == ImagoSize.area(rows, columns) else { throw FilterError.shape }
        guard neck.isFinite, neck >= 0, pixels.isFinite, pixels >= 0 else { throw FilterError.parameter("neck") }
        guard mask.contains(false) else {
            return Segmentation.LabelImage(width: columns, height: rows, labels: [Int32](repeating: 1, count: mask.count), count: 1)
        }
        let distance = try DistanceTransform.euclidean(foreground: mask, rows: rows, columns: columns)
        var tops = [Bool](repeating: false, count: mask.count)
        for r in 0..<rows {
            for c in 0..<columns where mask[r * columns + c] {
                let v = distance[r * columns + c]
                var top = true
                for y in max(r - 1, 0)...min(r + 1, rows - 1) {
                    for x in max(c - 1, 0)...min(c + 1, columns - 1) where distance[y * columns + x] > v { top = false }
                }
                tops[r * columns + c] = top
            }
        }
        let markers = try Segmentation.label(tops, width: columns, height: rows, connectivity: .eight)
        guard markers.count > 0 else {
            return Segmentation.LabelImage(width: columns, height: rows, labels: markers.labels, count: 0)
        }
        let basins = try Segmentation.watershed(image: distance.map { -$0 }, markers: markers.labels, rows: rows, columns: columns,
                                                mask: mask, connectivity: .eight)
        var peak = [Double](repeating: 0, count: markers.count + 1)
        for (i, l) in basins.enumerated() where l > 0 { peak[Int(l)] = max(peak[Int(l)], distance[i]) }
        // The widest place on each border between two basins.
        struct Pair: Hashable { let a: Int32, b: Int32 }
        var saddles: [Pair: Double] = [:]
        for r in 0..<rows {
            for c in 0..<columns {
                let i = r * columns + c, a = basins[i]
                guard a > 0 else { continue }
                for (dy, dx) in [(0, 1), (1, 0), (1, 1), (1, -1)] where r + dy < rows && c + dx >= 0 && c + dx < columns {
                    let j = i + dy * columns + dx, b = basins[j]
                    guard b > 0, a != b else { continue }
                    let key = Pair(a: min(a, b), b: max(a, b))
                    saddles[key] = max(saddles[key] ?? 0, min(distance[i], distance[j]))
                }
            }
        }
        var parent = Array(0...markers.count)
        func root(_ start: Int) -> Int {
            var i = start
            while parent[i] != i { parent[i] = parent[parent[i]]; i = parent[i] }
            return i
        }
        let ordered = saddles.sorted { ($1.value, $0.key.a, $0.key.b) < ($0.value, $1.key.a, $1.key.b) }
        for (pair, saddle) in ordered {
            let a = root(Int(pair.a)), b = root(Int(pair.b))
            guard a != b else { continue }
            let smaller = min(peak[a], peak[b])
            // The distance map's border pixels sit half a pixel inside the neck.
            guard saddle + 0.5 >= neck * smaller || smaller - saddle < pixels else { continue }
            peak[min(a, b)] = max(peak[a], peak[b])
            parent[max(a, b)] = min(a, b)
        }
        var number = [Int32](repeating: 0, count: markers.count + 1), next: Int32 = 0
        for i in 1...markers.count where root(i) == i { next += 1; number[i] = next }
        let labels = basins.map { $0 > 0 ? number[root(Int($0))] : 0 }
        return Segmentation.LabelImage(width: columns, height: rows, labels: labels, count: Int(next))
    }

    // MARK: One side, one smoothing, one background

    private static func attempt(_ s: [Float], _ rows: Int, _ columns: Int, side: Side, sigma: Double, scale: Int?,
                                ground: [Float]?, rate: Double, growth: (rows: [Double], columns: [Double])) throws -> Detection? {
        let (e, n) = heights(s, rows, columns, side: side, ground: ground)
        let high = NoiseLimit.height(rate: rate, area: Double(rows * columns), squaredWidth: n.squaredWidth) * n.deviation
        var seeds: [Float] = []
        for r in 0..<rows {
            for c in 0..<columns where Double(e[r * columns + c]) > high * growth.rows[r] * growth.columns[c] { seeds.append(e[r * columns + c]) }
        }
        guard !seeds.isEmpty else { return nil }
        let contrast = median(thinned(seeds))
        let found = try Thresholding.hysteresis(e.map(Double.init), width: columns, height: rows, low: contrast / 2,
                                                high: max(high, contrast / 2))
        let kept = try BinaryMorphology.removeSmallObjects(found, width: columns, height: rows, maxSize: Int(element(sigma)),
                                                           connectivity: .eight)
        guard kept.contains(true) else { return nil }
        let inner = try BinaryMorphology.erosion(kept, width: columns, height: rows, borderValue: true)
        var sum = 0.0, count = 0
        for r in 0..<rows {
            for c in 0..<columns where kept[r * columns + c] && !inner[r * columns + c] {
                // NumPy's gradient: central inside, one-sided on the picture's edge.
                let up = max(r - 1, 0), down = min(r + 1, rows - 1), left = max(c - 1, 0), right = min(c + 1, columns - 1)
                let gy = Double(s[down * columns + c] - s[up * columns + c]) / Double(down - up)
                let gx = Double(s[r * columns + right] - s[r * columns + left]) / Double(right - left)
                sum += (gy * gy + gx * gx).squareRoot(); count += 1
            }
        }
        guard count > 0 else { return nil }
        let unit = max(n.deviation * (4 * log(2) / n.squaredWidth).squareRoot(), 1e-6 * contrast)
        return Detection(mask: kept, side: side, smoothing: sigma,
                         backgroundScale: scale.map(Double.init), noise: n.deviation, limit: high, contrast: contrast, sharpness: sum / Double(count) / unit * Double(count).squareRoot())
    }

    /// The picture as heights above its background towards `side`, and the background's level and noise.
    private static func heights(_ s: [Float], _ rows: Int, _ columns: Int, side: Side, ground: [Float]?)
        -> ([Float], (level: Double, deviation: Double, squaredWidth: Double)) {
        let sign = Float(side.rawValue)
        var e: [Float]
        if let ground {
            e = zip(s, ground).map { ($0 - $1) * sign }
        } else {
            e = s.map { $0 * sign }
        }
        let n = noise(e, rows, columns)
        let zero = Float(n.level)
        for i in e.indices { e[i] -= zero }
        return (e, n)
    }

    // MARK: The outlines

    private static let outlineSmoothings: [Double] = [0.5, 0.7, 1, 1.4, 2, 2.8, 4, 5.7, 8, 11.3, 16, 22.6]

    private static func redrawn(_ clean: [Float], _ rows: Int, _ columns: Int, _ best: Detection, ground: [Float]?) throws -> [Bool] {
        let found = try Segmentation.label(best.mask, width: columns, height: rows, connectivity: .eight)
        guard best.mask.contains(false) else { return best.mask }
        // The object each pixel near one belongs to; 0 elsewhere.
        let away = try DistanceTransform.euclideanWithIndices(foreground: best.mask.map { !$0 }, rows: rows, columns: columns)
        let owner = found.labels.indices.map { i in
            away.distances[i] <= 2 * best.smoothing ? found.labels[away.nearestRows[i] * columns + away.nearestColumns[i]] : 0
        }
        let first = try core(found.labels, found.count, rows, columns)
        var out = [Bool](repeating: false, count: owner.count)
        var waiting = [Bool](repeating: true, count: found.count + 1)
        waiting[0] = false
        for sigma in outlineSmoothings where sigma < best.smoothing && waiting.contains(true) {
            try Task.checkCancellation()
            let s = try SeparableFilters.gaussianFilter(clean, rows: rows, columns: columns, sigma: (sigma, sigma))
            let (e, n) = heights(s, rows, columns, side: best.side, ground: ground)
            var inside = first, ready = waiting, half = [Double](repeating: 0, count: found.count + 1)
            var above = [Bool](repeating: false, count: owner.count)
            for pass in 0..<2 {
                var values = [[Float]](repeating: [], count: found.count + 1)
                for (i, o) in inside.enumerated() where o > 0 && ready[Int(o)] { values[Int(o)].append(e[i]) }
                for o in values.indices where ready[o] {
                    let height = values[o].isEmpty ? 0 : median(values[o])
                    ready[o] = height > 0 && height >= 6 * n.deviation
                    half[o] = height / 2
                }
                guard ready.contains(true) else { break }
                for (i, o) in owner.enumerated() { above[i] = ready[Int(o)] && Double(e[i]) > half[Int(o)] }
                if pass == 0 { inside = try core(zip(owner, above).map { $1 ? $0 : 0 }, found.count, rows, columns) }
            }
            guard ready.contains(true) else { continue }
            // Only what holds a pixel of the objects found, is larger than this smoothing's own resolution element and rises three
            // times the noise above the outline's height: the rest are crumbs of objects too weak for this smoothing.
            let pieces = try Segmentation.label(above, width: columns, height: rows, connectivity: .eight)
            var size = [Int](repeating: 0, count: pieces.count + 1)
            var held = [Bool](repeating: false, count: pieces.count + 1), clear = held
            for (i, l) in pieces.labels.enumerated() where l > 0 {
                size[Int(l)] += 1
                if best.mask[i] { held[Int(l)] = true }
                if Double(e[i]) > half[Int(owner[i])] + 3 * n.deviation { clear[Int(l)] = true }
            }
            for (i, l) in pieces.labels.enumerated() where l > 0 {
                if held[Int(l)], clear[Int(l)], Double(size[Int(l)]) > element(sigma) { out[i] = true; waiting[Int(owner[i])] = false }
            }
        }
        for (i, o) in found.labels.enumerated() where waiting[Int(o)] { out[i] = true }
        return out
    }

    /// The labels of the pixels at least half as deep inside their object as its deepest one, 0 elsewhere: inside the object even when
    /// the outline is too wide.
    private static func core(_ owner: [Int32], _ count: Int, _ rows: Int, _ columns: Int) throws -> [Int32] {
        // A frame of background, so an object the picture's edge cuts is deepest in its middle.
        let w = columns + 2, h = rows + 2
        var framed = [Bool](repeating: false, count: w * h)
        for r in 0..<rows { for c in 0..<columns { framed[(r + 1) * w + c + 1] = owner[r * columns + c] > 0 } }
        let depth = try DistanceTransform.euclidean(foreground: framed, rows: h, columns: w)
        var deepest = [Double](repeating: 0, count: count + 1)
        for r in 0..<rows {
            for c in 0..<columns {
                let o = Int(owner[r * columns + c])
                deepest[o] = max(deepest[o], depth[(r + 1) * w + c + 1])
            }
        }
        var out = owner
        for r in 0..<rows {
            for c in 0..<columns where 2 * depth[(r + 1) * w + c + 1] < deepest[Int(owner[r * columns + c])] { out[r * columns + c] = 0 }
        }
        return out
    }

    /// The area of a Gaussian's half-maximum disc: nothing smaller survives the smoothing as a shape.
    private static func element(_ sigma: Double) -> Double { Double.pi * (1.1774 * sigma) * (1.1774 * sigma) }

    /// `work(0) ... work(count - 1)` on every core, in order; the first error is thrown.
    private static func inParallel<T: Sendable>(_ count: Int, _ work: @Sendable (Int) throws -> T) throws -> [T] {
        let results = Mutex([Result<T, any Error>?](repeating: nil, count: count))
        DispatchQueue.concurrentPerform(iterations: count) { i in
            let r = Result { try work(i) }
            results.withLock { $0[i] = r }
        }
        return try results.withLock { try $0.compactMap { try $0?.get() } }
    }

    // MARK: Level and noise

    /// The variance of a standard normal law cut at one sigma on both sides: 1 - 2φ(1) / (2Φ(1) - 1).
    private static let cutVariance = 1 - 2 * exp(-0.5) / (2 * Double.pi).squareRoot() / erf(0.5.squareRoot())

    /// At most 2^18 values, evenly taken: enough for a level, and the cost of a large picture stays bounded.
    private static func thinned(_ x: [Float]) -> [Float] {
        let most = 1 << 18
        guard x.count > most else { return x }
        let step = (x.count + most - 1) / most | 1   // odd, so it does not keep to the same columns of a picture 2^n wide
        return stride(from: 0, to: x.count, by: step).map { x[$0] }
    }

    private static func median(_ x: [Float]) -> Double { median(sorted: x.sorted()) }

    private static func median(sorted s: [Float]) -> Double {
        let n = s.count
        return n % 2 == 1 ? Double(s[n / 2]) : Double((s[n / 2 - 1] + s[n / 2]) / 2)
    }

    private static func noise(_ e: [Float], _ rows: Int, _ columns: Int) -> (level: Double, deviation: Double, squaredWidth: Double) {
        // Sorted once, with running sums: each pass is then two searches.
        let x = thinned(e).sorted(), origin = median(sorted: x)
        var first = [0.0], second = [0.0]
        first.reserveCapacity(x.count + 1); second.reserveCapacity(x.count + 1)
        for v in x {
            let d = Double(v) - origin
            first.append(first[first.count - 1] + d); second.append(second[second.count - 1] + d * d)
        }
        /// The first place whose value is above `v` (or not below it).
        func place(_ v: Double, above: Bool) -> Int {
            var low = 0, high = x.count
            while low < high {
                let mid = (low + high) / 2, y = Double(x[mid])
                if above ? y <= v : y < v { low = mid + 1 } else { high = mid }
            }
            return low
        }
        var m = origin
        var s = 1.4826 * median(x.map { Float(abs(Double($0) - origin)) })
        if s == 0 {
            let mean = first[x.count] / Double(x.count)
            s = max(second[x.count] / Double(x.count) - mean * mean, 0).squareRoot()
        }
        for _ in 0..<200 {
            let from = place(m - s, above: true), to = place(m + s, above: false), n = Double(to - from)
            guard n >= 16 else { break }
            let mean = (first[to] - first[from]) / n, variance = (second[to] - second[from]) / n - mean * mean
            let m1 = origin + mean, s1 = (max(variance, 0) / cutVariance).squareRoot()
            let done = abs(m1 - m) + abs(s1 - s) <= 1e-4 * s
            m = m1; s = s1
            if done || s == 0 { break }
        }
        guard s > 0 else { return (m, 0, 1) }
        var gy = 0.0, gx = 0.0, n = 0
        for r in 0..<(rows - 1) {
            for c in 0..<(columns - 1) where Double(e[r * columns + c]) - m < s {
                let i = r * columns + c
                let y = Double(e[i + columns] - e[i]), x = Double(e[i + 1] - e[i])
                gy += y * y; gx += x * x; n += 1
            }
        }
        guard n > 0, gy > 0, gx > 0 else { return (m, s, 1) }
        return (m, s, max(4 * log(2) * s * s / ((gy / Double(n)) * (gx / Double(n))).squareRoot(), 1))
    }

    /// How much larger smoothed white noise is near a line's ends, where the mirrored samples repeat.
    private static func edgeFactor(_ n: Int, _ sigma: Double) -> [Double] {
        let kernel = SeparableFilters.gaussianKernel(sigma), radius = kernel.count / 2
        let whole = kernel.reduce(0) { $0 + $1 * $1 }
        var factor = [Double](repeating: 1, count: n)
        for i in 0..<n where i < radius || i >= n - radius {
            var weight: [Int: Double] = [:]
            for (k, w) in kernel.enumerated() {
                var j = (i - radius + k) % (2 * n)
                if j < 0 { j += 2 * n }
                if j >= n { j = 2 * n - 1 - j }
                weight[j, default: 0] += w
            }
            factor[i] = (weight.keys.sorted().reduce(0) { $0 + weight[$1]! * weight[$1]! } / whole).squareRoot()
        }
        return factor
    }

    /// Single hot or dead pixels replaced by the median of their 3 × 3.
    private static func despiked(_ a: [Float], _ rows: Int, _ columns: Int) -> [Float] {
        var med = a
        var w = [Float](repeating: 0, count: 9)
        for r in 0..<rows {
            for c in 0..<columns {
                var k = 0
                for y in (r - 1)...(r + 1) {
                    for x in (c - 1)...(c + 1) {
                        w[k] = a[min(max(y, 0), rows - 1) * columns + min(max(x, 0), columns - 1)]; k += 1
                    }
                }
                // Insertion sort of nine values.
                for i in 1..<9 {
                    let v = w[i]
                    var j = i - 1
                    while j >= 0, w[j] > v { w[j + 1] = w[j]; j -= 1 }
                    w[j + 1] = v
                }
                med[r * columns + c] = w[4]
            }
        }
        let away = zip(a, med).map { abs($0 - $1) }
        let s = 1.4826 * median(thinned(away))
        guard s > 0 else { return a }
        let most = Float(1.25 * NoiseLimit.height(rate: 0.01, area: Double(a.count), squaredWidth: 1) * s)
        for i in a.indices where away[i] <= most { med[i] = a[i] }
        return med
    }

    /// The median of the block means within 2 · `scale` (blocks of a quarter of it), smoothed by a block, bilinear between the
    /// blocks' centres. Past the picture's edge the background goes on along its slope (NumPy's `reflect_type="odd"`).
    private static func background(_ a: [Float], _ rows: Int, _ columns: Int, scale: Int) throws -> [Float] {
        let k = max(1, scale / 4), h = (rows + k - 1) / k, w = (columns + k - 1) / k
        var sum = [Double](repeating: 0, count: h * w), size = sum
        for r in 0..<rows {
            for c in 0..<columns { sum[(r / k) * w + c / k] += Double(a[r * columns + c]); size[(r / k) * w + c / k] += 1 }
        }
        for i in sum.indices { sum[i] /= size[i] }
        let reach = 2 * scale / k, pad = max(0, min(reach + 4, min(h, w) - 1)), ph = h + 2 * pad, pw = w + 2 * pad
        // Rows first, then columns, as NumPy pads its axes.
        var padded = [Double](repeating: 0, count: ph * pw)
        for r in 0..<h { for c in 0..<w { padded[(r + pad) * pw + c + pad] = sum[r * w + c] } }
        for i in 0..<pad {
            for c in pad..<(pad + w) {
                padded[(pad - 1 - i) * pw + c] = 2 * padded[pad * pw + c] - padded[(pad + 1 + i) * pw + c]
                padded[(pad + h + i) * pw + c] = 2 * padded[(pad + h - 1) * pw + c] - padded[(pad + h - 2 - i) * pw + c]
            }
        }
        for r in 0..<ph {
            for i in 0..<pad {
                padded[r * pw + pad - 1 - i] = 2 * padded[r * pw + pad] - padded[r * pw + pad + 1 + i]
                padded[r * pw + pad + w + i] = 2 * padded[r * pw + pad + w - 1] - padded[r * pw + pad + w - 2 - i]
            }
        }
        var disc: [(Int, Int)] = []
        for y in -reach...reach { for x in -reach...reach where y * y + x * x <= reach * reach { disc.append((y, x)) } }
        let lines = try inParallel(ph) { [disc, padded] r in
            var window = [Double](repeating: 0, count: disc.count), line = [Double](repeating: 0, count: pw)
            for c in 0..<pw {
                for (i, (y, x)) in disc.enumerated() { window[i] = padded[min(max(r + y, 0), ph - 1) * pw + min(max(c + x, 0), pw - 1)] }
                window.sort()
                line[c] = window[disc.count / 2]
            }
            return line
        }
        try Task.checkCancellation()
        let middle = Array(lines.joined())
        let smooth = try SeparableFilters.gaussianFilter(middle, rows: ph, columns: pw, sigma: (1, 1))
        var q = sum
        for r in 0..<h { for c in 0..<w { q[r * w + c] = smooth[(r + pad) * pw + c + pad] } }
        func places(_ n: Int, _ blocks: Int) -> [(Int, Int, Double)] {
            (0..<n).map { i in
                let p = min(max((Double(i) + 0.5) / Double(k) - 0.5, 0), Double(blocks - 1)), low = Int(p)
                return (low, min(low + 1, blocks - 1), p - Double(low))
            }
        }
        let y = places(rows, h), x = places(columns, w)
        var out = [Float](repeating: 0, count: a.count)
        for r in 0..<rows {
            let (r0, r1, fr) = y[r]
            for c in 0..<columns {
                let (c0, c1, fc) = x[c]
                let upper = q[r0 * w + c0] * (1 - fc) + q[r0 * w + c1] * fc, lower = q[r1 * w + c0] * (1 - fc) + q[r1 * w + c1] * fc
                out[r * columns + c] = Float(upper * (1 - fr) + lower * fr)
            }
        }
        return out
    }
}

/// The height noise reaches.
nonisolated enum NoiseLimit {
    /// In standard deviations: the height that `rate` maxima of a smooth Gaussian field over `area` pixels are expected to pass, its
    /// correlation's full width at half maximum squared being `squaredWidth` (the two-dimensional term of Worsley 1992). At least 1,
    /// below which the formula does not hold.
    static func height(rate: Double, area: Double, squaredWidth: Double) -> Double {
        let scale = area / squaredWidth * 4 * log(2) * pow(2 * .pi, -1.5)
        func excess(_ z: Double) -> Double { scale * z * exp(-z * z / 2) - rate }
        guard excess(1) > 0 else { return 1 }
        var low = 1.0, high = 40.0
        for _ in 0..<80 {
            let mid = (low + high) / 2
            if excess(mid) > 0 { low = mid } else { high = mid }
        }
        return (low + high) / 2
    }
}
