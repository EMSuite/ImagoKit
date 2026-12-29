// SPDX-License-Identifier: GPL-3.0-only
//
//  ObjectDetection.swift (ImagoFilters)
//  Particles and precipitates of a micrograph told from its noise, with nothing set by hand: whether they are brighter or darker than
//  what surrounds them, how much smoothing they need, and the level they must pass. Fixed thresholds and Otsu's always split a picture
//  in two, so a picture of noise gives thousands of objects; here a picture without objects gives none.
//
//  METHOD, for each side (brighter, darker) and each smoothing of a ladder (Gaussian sigma 1, 2, 4 ... 32 pixels):
//    1. Background level and noise from the picture: a normal law cut at 1.5 sigma on both sides, by its first two moments, so
//       objects over a small part of the picture hardly move it (figures below).
//    2. The limit: the height that `falseAlarmRate` maxima of a smooth field of this size and correlation are expected to pass, the
//       noise being measured on the same field (the t field of Worsley, Evans, Marrett and Neelin 1992, J. Cereb. Blood Flow Metab. 12,
//       900, and Worsley 1994, Adv. Appl. Probab. 26, 13). A skewed noise (few counts, a clipped black level) raises it by Cornish and
//       Fisher's first term, the skewness being read on the side away from the objects. The rate is shared among all sides, smoothings
//       and background scales tried, so it holds for the picture as a whole.
//    3. Objects reach the limit somewhere and extend to half their own height; one smaller than the smoothing's own resolution element
//       is dropped.
//    The side and the smoothing whose outlines are sharpest against the noise win: the mean gradient on the outline of the typical
//    objects over the gradient's noise, times the square root of the outline's length.
//    4. Each object's outline is drawn again at half its own height, on the finest smoothing whose noise is a sixth of that height:
//       the smoothing that finds an object widens it. An object too weak for any finer smoothing keeps the outline it was found with,
//       and its area is then too large (a disc of radius 4 pixels at a height of one noise standard deviation: twice).
//    5. What those outlines leave over is a weaker object found together with a stronger one. It gets its own outline when it stands
//       alone above three times the noise and the smoothing of step 3 would have found it without the other.
//    6. Objects under half the typical height (`leastHeight`) are counted in `weaker` and left out: scratches and wrinkles of a support
//       are real, but seldom what is asked for. Heights are read as in steps 4 and 5; the typical height is the median over the area of
//       the typical objects of step 3. Where contrast follows thickness (HAADF, mass-thickness contrast of spheres) small particles are
//       low, and those under half the typical size are left out too: a size distribution needs `leastHeight` 0. An outline at half height
//       is a disc's own edge, but only 0.87 of a sphere's radius.
//  An uneven background is a choice of the caller (`unevenBackground`), as in ImageJ and ParticleSpy: then each picture is first levelled
//  by a surface of second order and the median of its surroundings, at the scale that gives the sharpest outlines. Objects wider than about
//  twice that scale (16 pixels up to a sixteenth of the picture's shorter side) are then taken for background. The rate holds on a slope, a
//  bowl and a lens's fall-off. It does not hold on a background that goes up and down within the picture: a wave with a period under about
//  1.4 times the shorter side, a high hump in a large picture, and a step leave large, faint objects, because the coarsest scale does not
//  follow them. They take the place of real objects when those are few and weak. Keep objects to about 30 % of the area with this setting.
//
//  LIMITS. The rate holds for noise that is even over the picture; bend contours and lattice fringes are not noise. Strongly skewed,
//  correlated noise is found as objects: the speckle of a dark-field picture of an amorphous film always, the sum of ten such pictures at
//  the stated rate; so may be counts far under one a pixel that were smoothed before, an offset for each scan line as strong as the noise,
//  and counts whose noise changes across the picture. Objects four noise units high or more leave the noise read alone up to 30 % of the
//  area; two units high they raise it by 6 % at a tenth of the area, 17 % at a fifth and 39 % at 30 %. From about 40 % on there is no
//  longer a background to measure. A picture without any noise (a simulation) has no such limit and gives nil: threshold it. A small group
//  of small objects close together, three to five noise units high, can come back as one: give the smoothing then. Pictures of few counts
//  are smoothed over at least 50 counts. No Python package has this method whole: tools/noise-limits/reference.py is a second writing of it
//  on SciPy, and the pins compare the two.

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
        /// Gaussian sigma in pixels; nil tries `ObjectDetection.smoothings`. One too fine for the picture's counts or too coarse for
        /// its size finds nothing.
        public var smoothing: Double?
        /// Level the picture first.
        public var unevenBackground: Bool
        /// The expected number of objects found in a picture of noise alone.
        public var falseAlarmRate: Double
        /// How high an object must be against the typical one, 0 to 1. Weaker ones are counted in `Detection.weaker`; 0 returns them too.
        /// The typical height is the median over the area of the objects that reach half of `Detection.contrast`.
        /// Use 0 for a size distribution where contrast follows thickness: a sphere under about half the typical size is a weaker one.
        /// A sphere's outline at half its height has 0.87 of its radius.
        public var leastHeight: Double

        public init(side: Side? = nil, smoothing: Double? = nil, unevenBackground: Bool = false, falseAlarmRate: Double = 0.01,
                    leastHeight: Double = 0.5) {
            self.side = side; self.smoothing = smoothing
            self.unevenBackground = unevenBackground; self.falseAlarmRate = falseAlarmRate; self.leastHeight = leastHeight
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
        /// The height that tells an object from the noise, at `smoothing`.
        public let limit: Double
        /// The median height of all pixels above the limit at `smoothing`, the objects' soft edges with them.
        public let contrast: Double
        /// The outlines' sharpness against the noise, the score the choices were ranked by.
        public let sharpness: Double
        /// Objects above the noise that `mask` leaves out, because they are lower than `Settings.leastHeight` asks.
        /// Scratches and wrinkles, but also small particles where contrast follows thickness.
        public let weaker: Int

        public init(mask: [Bool], side: Side, smoothing: Double, backgroundScale: Double?, noise: Double, limit: Double,
                    contrast: Double, sharpness: Double, weaker: Int = 0) {
            self.mask = mask; self.side = side; self.smoothing = smoothing; self.backgroundScale = backgroundScale
            self.noise = noise; self.limit = limit; self.contrast = contrast; self.sharpness = sharpness; self.weaker = weaker
        }
    }

    /// The smoothings tried, in pixels. Those above a twentieth of the picture's shorter side are left out.
    public static let smoothings: [Double] = [1, 2, 4, 8, 16, 32]

    /// The objects of a picture (row-major `rows` × `columns`), or nil when nothing stands above its noise. Seconds of work on 2048 x 2048
    /// pixels, up to about a minute on 4096 x 4096 with tens of thousands of objects, twice that with `unevenBackground`, on every core:
    /// call it off the main actor. A cancelled task stops it.
    public static func find(_ pixels: [Float], rows: Int, columns: Int, settings: Settings = Settings()) throws -> Detection? {
        guard rows > 0, columns > 0, pixels.count == ImagoSize.area(rows, columns) else { throw FilterError.shape }
        guard pixels.allSatisfy(\.isFinite) else { throw FilterError.parameter("pixel that is not finite") }
        guard settings.falseAlarmRate > 0, settings.falseAlarmRate <= 1 else { throw FilterError.parameter("falseAlarmRate") }
        if let s = settings.smoothing, !(s.isFinite && s > 0 && s <= 1024) { throw FilterError.parameter("smoothing") }
        guard settings.leastHeight >= 0, settings.leastHeight <= 1 else { throw FilterError.parameter("leastHeight") }
        guard rows > 1, columns > 1 else { return nil }
        // From the middle value, so a large offset does not cost the noise its last digits.
        let middle = median(thinned(pixels))
        let clean = despiked(pixels.map { Float(Double($0) - middle) }, rows, columns)
        // Counts too few, or rounding too coarse, for a normal law: smooth over at least 50 pixels that differ from the most common one.
        let common = Float(median(clean)), apart = Double(clean.count { $0 != common }) / Double(clean.count)
        let least = apart > 0 && apart < 0.6 ? (50 / (4 * Double.pi * apart)).squareRoot() : 0
        let shorter = min(rows, columns)
        var scales: [Int?] = [nil]
        if settings.unevenBackground {
            var ladder: [Int?] = [], b = shorter / 16
            while b >= 16 { ladder.append(b); b /= 2 }
            scales = ladder.isEmpty ? [16] : ladder
        }
        var tries: [(sigma: Double, scale: Int?)] = []
        for sigma in settings.smoothing.map({ [$0] }) ?? smoothings where sigma >= least {
            for scale in scales where settings.smoothing != nil || sigma == 1
                || (sigma <= Double(shorter) / 20 && scale.map({ sigma <= Double($0) / 4 }) ?? true) {
                tries.append((sigma, scale))
            }
        }
        guard !tries.isEmpty else { return nil }
        let sides = settings.side.map { [$0] } ?? [.brighter, .darker]
        let rate = settings.falseAlarmRate / Double(tries.count * sides.count)
        // Levelled before any smoothing: a slope smoothed up to the picture's edge bends there.
        let flat = try scales.map { scale -> [Float] in
            guard let scale else { return clean }
            return zip(clean, try background(clean, rows, columns, scale: scale)).map { $0 - $1 }
        }
        // The noise's skewness at the finest smoothing, where most of it is left to read.
        let skews = try flat.map { picture -> [Double] in
            let finest = try SeparableFilters.gaussianFilter(picture, rows: rows, columns: columns, sigma: (1, 1))
            return sides.map { heights(finest, rows, columns, side: $0).1.skewness }
        }
        var best: Candidate?
        var done = 0
        while done < tries.count {
            try Task.checkCancellation()
            let sigma = tries[done].sigma
            let group = tries[done...].prefix { $0.sigma == sigma }
            done += group.count
            let growth = (rows: edgeFactor(rows, sigma), columns: edgeFactor(columns, sigma))
            var jobs: [(side: Side, scale: Int?, smooth: [Float], skewness: Double)] = []
            for t in group {
                let at = scales.firstIndex(of: t.scale) ?? 0
                let smooth = try SeparableFilters.gaussianFilter(flat[at], rows: rows, columns: columns, sigma: (sigma, sigma))
                for (k, side) in sides.enumerated() { jobs.append((side, t.scale, smooth, skews[at][k])) }
            }
            // The sides and the backgrounds of one smoothing side by side, four at most: each needs its own copies of the picture.
            for start in stride(from: 0, to: jobs.count, by: 4) {
                try Task.checkCancellation()
                let some = Array(jobs[start..<min(start + 4, jobs.count)])
                for d in try inParallel(some.count, { i in
                    try attempt(some[i].smooth, rows, columns, side: some[i].side, sigma: sigma, scale: some[i].scale, rate: rate, growth: growth, fineSkewness: some[i].skewness)
                }) {
                    if let d, d.sharpness > best?.sharpness ?? -.infinity { best = d }
                }
            }
        }
        guard let best else { return nil }
        let (outline, tall) = try redrawn(flat[scales.firstIndex(of: best.scale) ?? 0], rows, columns, best, least: least)
        // Objects far less high than the typical one are counted, not returned.
        let objects = try Segmentation.label(outline, width: columns, height: rows, connectivity: .eight)
        let own = medians(tall, by: objects.labels, count: objects.count)
        // The typical ones reach half the contrast, as in the choice of the smoothing: faint wrinkles may cover more area than the particles.
        let strong = tall.indices.filter { outline[$0] && own[Int(objects.labels[$0])] >= best.contrast / 2 }
        let typical = median((strong.isEmpty ? tall.indices.filter { outline[$0] } : strong).map { tall[$0] })
        let keep = own.map { $0 >= settings.leastHeight * typical }
        let kept = objects.labels.map { $0 > 0 && keep[Int($0)] }
        // Holes no larger than the resolution element are noise in the object, not holes.
        let filled = try BinaryMorphology.removeSmallHoles(kept, width: columns, height: rows, maxSize: Int(element(best.smoothing)))
        return Detection(mask: filled, side: best.side, smoothing: best.smoothing,
                         backgroundScale: best.scale.map(Double.init), noise: best.noise, limit: best.limit, contrast: best.contrast,
                         sharpness: best.sharpness, weaker: keep.dropFirst().count { !$0 })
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

    /// What one side, smoothing and background found.
    private struct Candidate {
        var mask: [Bool]
        /// The mask and all else of its objects above the limit: where a weaker object may be left over.
        var region: [Bool]
        var side: Side, smoothing: Double, scale: Int?, noise: Double, limit: Double, contrast: Double, sharpness: Double
    }

    private static func attempt(_ s: [Float], _ rows: Int, _ columns: Int, side: Side, sigma: Double, scale: Int?,
                                rate: Double, growth: (rows: [Double], columns: [Double]),
                                fineSkewness: Double) throws -> Candidate? {
        let (e, n) = heights(s, rows, columns, side: side)
        guard n.deviation > 0 else { return nil }
        let area = Double(rows * columns)
        // The skewness read here less two standard errors, or the finest smoothing's carried on: white noise loses it as 1 / sigma.
        let error = 11 / (NoiseLimit.freedom(area: area, squaredWidth: n.squaredWidth) / 0.45).squareRoot()
        let skewness = max(0, n.skewness - error, fineSkewness / sigma)
        let z = NoiseLimit.measuredHeight(rate: rate, area: area, squaredWidth: n.squaredWidth)
        guard z.isFinite else { return nil }
        let high = (z + skewness * (z * z - 1) / 6) * n.deviation
        let above = try Segmentation.label(e.map { Double($0) > high }, width: columns, height: rows, connectivity: .eight)
        var held = [Bool](repeating: false, count: above.count + 1), top = [Float](repeating: 0, count: above.count + 1)
        for r in 0..<rows {
            for c in 0..<columns {
                let v = e[r * columns + c], l = Int(above.labels[r * columns + c])
                guard l > 0 else { continue }
                top[l] = max(top[l], v)
                if Double(v) > high * growth.rows[r] * growth.columns[c] { held[l] = true }
            }
        }
        guard held.contains(true) else { return nil }
        // Each object to half its own height (the median of what lies above half its highest place), the highest ones to half the typical.
        let height = medians(e, by: above.labels.indices.map { e[$0] > top[Int(above.labels[$0])] / 2 ? above.labels[$0] : 0 }, count: above.count)
        var region = above.labels.map { held[Int($0)] }
        let contrast = median(thinned(e.indices.lazy.filter { region[$0] }.map { e[$0] }))
        var mask = e.indices.map { region[$0] && Double(e[$0]) > min(height[Int(above.labels[$0])], contrast) / 2 }
        // An object under twice the limit goes on below it, down to half its height.
        let low = held.indices.map { held[$0] && height[$0] < 2 * high }
        if low.contains(true), region.contains(false) {
            let away = try DistanceTransform.euclideanWithIndices(foreground: region.map { !$0 }, rows: rows, columns: columns)
            let wider = e.indices.map { i -> Bool in
                if mask[i] { return true }
                let l = Int(above.labels[away.nearestRows[i] * columns + away.nearestColumns[i]])
                return above.labels[i] == 0 && low[l] && Double(e[i]) > height[l] / 2
            }
            let joined = try Segmentation.label(wider, width: columns, height: rows, connectivity: .eight)
            var reached = [Bool](repeating: false, count: joined.count + 1)
            for (i, l) in joined.labels.enumerated() where mask[i] { reached[Int(l)] = true }
            mask = joined.labels.map { reached[Int($0)] }
            for i in mask.indices where mask[i] { region[i] = true }
        }
        let kept = try BinaryMorphology.removeSmallObjects(mask, width: columns, height: rows, maxSize: Int(element(sigma)),
                                                           connectivity: .eight)
        guard kept.contains(true) else { return nil }
        // The typical objects choose the smoothing: those that reach half the typical height.
        let objects = try Segmentation.label(kept, width: columns, height: rows, connectivity: .eight)
        var typical = [Bool](repeating: false, count: objects.count + 1)
        for (i, l) in objects.labels.enumerated() where l > 0 && Double(e[i]) >= contrast / 2 { typical[Int(l)] = true }
        let inner = try BinaryMorphology.erosion(kept, width: columns, height: rows, borderValue: true)
        var sum = 0.0, count = 0
        for r in 0..<rows {
            for c in 0..<columns where typical[Int(objects.labels[r * columns + c])] && !inner[r * columns + c] {
                // NumPy's gradient: central inside, one-sided on the picture's edge.
                let up = max(r - 1, 0), down = min(r + 1, rows - 1), left = max(c - 1, 0), right = min(c + 1, columns - 1)
                let gy = Double(s[down * columns + c] - s[up * columns + c]) / Double(down - up)
                let gx = Double(s[r * columns + right] - s[r * columns + left]) / Double(right - left)
                sum += (gy * gy + gx * gx).squareRoot(); count += 1
            }
        }
        guard count > 0 else { return nil }
        let unit = max(n.deviation * (4 * log(2) / n.squaredWidth).squareRoot(), 1e-6 * contrast)
        return Candidate(mask: kept, region: region, side: side, smoothing: sigma, scale: scale, noise: n.deviation, limit: high,
                         contrast: contrast, sharpness: sum / Double(count) / unit * Double(count).squareRoot())
    }

    /// The picture as heights above its background towards `side`, and the background's level and noise.
    private static func heights(_ s: [Float], _ rows: Int, _ columns: Int, side: Side)
        -> ([Float], Noise) {
        var e = s.map { $0 * Float(side.rawValue) }
        let n = noise(e, rows, columns)
        let zero = Float(n.level)
        for i in e.indices { e[i] -= zero }
        return (e, n)
    }

    /// The median of the values under each label, 0 for label 0 and for one without a pixel.
    private static func medians(_ values: [Float], by labels: [Int32], count: Int) -> [Double] {
        var groups = [[Float]](repeating: [], count: count + 1)
        for (i, l) in labels.enumerated() where l > 0 { groups[Int(l)].append(values[i]) }
        return groups.map { $0.isEmpty ? 0 : median($0) }
    }

    // MARK: The outlines

    private static let outlineSmoothings: [Double] = [0.5, 0.7, 1, 1.4, 2, 2.8, 4, 5.7, 8, 11.3, 16, 22.6]

    private static func redrawn(_ clean: [Float], _ rows: Int, _ columns: Int, _ best: Candidate,
                                least: Double) throws -> (outline: [Bool], heights: [Float]) {
        let found = try Segmentation.label(best.mask, width: columns, height: rows, connectivity: .eight)
        guard best.mask.contains(false) else { return (best.mask, [Float](repeating: Float(best.contrast), count: best.mask.count)) }
        // The object each pixel near one belongs to; 0 elsewhere.
        let away = try DistanceTransform.euclideanWithIndices(foreground: best.mask.map { !$0 }, rows: rows, columns: columns)
        let owner = found.labels.indices.map { i in
            away.distances[i] <= 2 * best.smoothing ? found.labels[away.nearestRows[i] * columns + away.nearestColumns[i]] : 0
        }
        let first = try core(found.labels, found.count, rows, columns)
        var out = [Bool](repeating: false, count: owner.count), tall = [Float](repeating: 0, count: owner.count)
        var waiting = [Bool](repeating: true, count: found.count + 1)
        waiting[0] = false
        for sigma in outlineSmoothings where sigma >= least && sigma < best.smoothing && waiting.contains(true) {
            try Task.checkCancellation()
            let s = try SeparableFilters.gaussianFilter(clean, rows: rows, columns: columns, sigma: (sigma, sigma))
            let (e, n) = heights(s, rows, columns, side: best.side)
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
            let (pieces, stands) = try standing(above, e, level: owner.map { half[Int($0)] }, noise: n.deviation, sigma, rows, columns)
            var held = [Bool](repeating: false, count: pieces.count + 1)
            for (i, l) in pieces.labels.enumerated() where best.mask[i] { held[Int(l)] = true }
            for (i, l) in pieces.labels.enumerated() where stands[Int(l)] && held[Int(l)] {
                out[i] = true; tall[i] = Float(2 * half[Int(owner[i])]); waiting[Int(owner[i])] = false
            }
        }
        if waiting.contains(true) {
            let s = try SeparableFilters.gaussianFilter(clean, rows: rows, columns: columns, sigma: (best.smoothing, best.smoothing))
            let height = medians(heights(s, rows, columns, side: best.side).0, by: first, count: found.count)
            for (i, o) in found.labels.enumerated() where waiting[Int(o)] { out[i] = true; tall[i] = Float(height[Int(o)]) }
        }
        try addWeaker(clean, rows, columns, best, least: least, to: &out, &tall)
        return (out, tall)
    }

    /// Adds what the outlines left over: a weaker object beside a stronger one, found with it as one. It stands alone above three times
    /// the noise at some smoothing (the stronger one's soft edge hangs together with it), and the smoothing that found both would have
    /// found it without the other. A weaker one in contact with one more than twice as high stays that one's edge.
    private static func addWeaker(_ clean: [Float], _ rows: Int, _ columns: Int, _ best: Candidate, least: Double,
                                  to out: inout [Bool], _ tall: inout [Float]) throws {
        /// Whether the smoothing that found the objects would have found these heights alone.
        func alsoFound(_ e: [Float], where kept: (Int) -> Bool) throws -> [Bool] {
            try SeparableFilters.gaussianFilter(e.indices.map { kept($0) ? e[$0] : 0 }, rows: rows, columns: columns,
                                                sigma: (best.smoothing, best.smoothing)).map { Double($0) > best.limit }
        }
        var first = true
        for sigma in outlineSmoothings where sigma >= least && sigma < best.smoothing {
            try Task.checkCancellation()
            let s = try SeparableFilters.gaussianFilter(clean, rows: rows, columns: columns, sigma: (sigma, sigma))
            let (e, n) = heights(s, rows, columns, side: best.side)
            // Mostly nothing but soft edges is left over, and all of it together would not have been found.
            if first, try !alsoFound(e, where: { best.region[$0] && !out[$0] }).contains(true) { return }
            first = false
            var added = true
            while added {
                added = false
                let above = out.indices.map { out[$0] || (best.region[$0] && Double(e[$0]) > 3 * n.deviation) }
                let pieces = try Segmentation.label(above, width: columns, height: rows, connectivity: .eight)
                var alone = [Bool](repeating: true, count: pieces.count + 1)
                alone[0] = false
                for (i, l) in pieces.labels.enumerated() where out[i] { alone[Int(l)] = false }
                guard alone.contains(true) else { break }
                let left = pieces.labels.map { alone[Int($0)] ? $0 : 0 }
                var values = [[Float]](repeating: [], count: pieces.count + 1)
                for (i, o) in try core(left, pieces.count, rows, columns).enumerated() where o > 0 { values[Int(o)].append(e[i]) }
                let half = values.map { v -> Double in
                    let height = v.isEmpty ? 0 : median(v)
                    return height > 0 && height >= 6 * n.deviation ? height / 2 : .infinity
                }
                let new = left.indices.map { left[$0] > 0 && Double(e[$0]) > half[Int(left[$0])] }
                let (found, keep) = try standing(new, e, level: left.map { half[Int($0)] }, noise: n.deviation, sigma, rows, columns)
                guard keep.contains(true) else { break }
                let own = try alsoFound(e, where: { keep[Int(found.labels[$0])] })
                var foundToo = [Bool](repeating: false, count: found.count + 1)
                for (i, l) in found.labels.enumerated() where keep[Int(l)] && own[i] { foundToo[Int(l)] = true }
                for (i, l) in found.labels.enumerated() where foundToo[Int(l)] {
                    out[i] = true; tall[i] = Float(2 * half[Int(left[i])]); added = true
                }
            }
        }
    }

    /// The pieces of an outline, and which of them stand: larger than the smoothing's own resolution element, and with an inside that
    /// rises three times the noise above the outline's level. The rest are crumbs of objects too weak for it.
    private static func standing(_ mask: [Bool], _ e: [Float], level: [Double], noise: Double, _ sigma: Double, _ rows: Int,
                                 _ columns: Int) throws -> (Segmentation.LabelImage, [Bool]) {
        let pieces = try Segmentation.label(mask, width: columns, height: rows, connectivity: .eight)
        var size = [Int](repeating: 0, count: pieces.count + 1), rises = [[Float]](repeating: [], count: pieces.count + 1)
        for l in pieces.labels where l > 0 { size[Int(l)] += 1 }
        for (i, l) in try core(pieces.labels, pieces.count, rows, columns).enumerated() where l > 0 {
            rises[Int(l)].append(Float(Double(e[i]) - level[i]))
        }
        return (pieces, zip(size, rises).map { Double($0) > element(sigma) && !$1.isEmpty && median($1) > 3 * noise })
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

    /// The background of a field of heights.
    private struct Noise {
        var level = 0.0, deviation = 0.0
        /// The squared full width at half maximum of its correlation, in pixels.
        var squaredWidth = 1.0
        /// Towards the objects, read from the other side, where they are not.
        var skewness = 0.0
    }

    /// Where the normal law is cut, in sigma, how much of it lies inside, and the variance of that part.
    private static let cut = 1.5
    private static let cutShare = erf(cut / 2.0.squareRoot())
    private static let cutVariance = 1 - 2 * cut * exp(-cut * cut / 2) / (2 * Double.pi).squareRoot() / cutShare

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

    private static func noise(_ e: [Float], _ rows: Int, _ columns: Int) -> Noise {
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
        for _ in 0..<200 {
            let from = place(m - cut * s, above: true), to = place(m + cut * s, above: false), n = Double(to - from)
            guard n >= 16 else { break }
            let mean = (first[to] - first[from]) / n, variance = (second[to] - second[from]) / n - mean * mean
            let m1 = origin + mean, s1 = (max(variance, 0) / cutVariance).squareRoot()
            let done = abs(m1 - m) + abs(s1 - s) <= 1e-4 * s
            m = m1; s = s1
            if done || s == 0 { break }
        }
        guard s > 0 else { return Noise(level: m) }
        // Two sigma below, were the law normal.
        let ground = Double(place(m + cut * s, above: false) - place(m - cut * s, above: true)) / cutShare
        let low = Double(x[min(x.count - 1, Int(0.02275 * ground))])
        var out = Noise(level: m, deviation: s, skewness: 2 * (2 - (m - low) / s))
        var gy = 0.0, gx = 0.0, n = 0
        for r in 0..<(rows - 1) {
            for c in 0..<(columns - 1) where Double(e[r * columns + c]) - m < s {
                let i = r * columns + c
                let y = Double(e[i + columns] - e[i]), x = Double(e[i + 1] - e[i])
                gy += y * y; gx += x * x; n += 1
            }
        }
        if n > 0, gy > 0, gx > 0 { out.squaredWidth = max(4 * log(2) * s * s / ((gy / Double(n)) * (gx / Double(n))).squareRoot(), 1) }
        return out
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

    /// A surface of second order through the block means (blocks of a quarter of `scale`), and on it the median of what is left within 2 ·
    /// `scale`, smoothed by a block, bilinear between the blocks' centres. Without the surface the median bends off at the picture's edges,
    /// and the corners of an unevenly lit picture come out as objects. The median is taken three times, each time of what the last left
    /// over: one alone leaves a wave of ten times its width or a broad hump. Past the picture's edge the background goes on along its slope
    /// (NumPy's `reflect_type="odd"`).
    private static func background(_ a: [Float], _ rows: Int, _ columns: Int, scale: Int) throws -> [Float] {
        let k = max(1, scale / 4), h = (rows + k - 1) / k, w = (columns + k - 1) / k
        var sum = [Double](repeating: 0, count: h * w), size = sum
        for r in 0..<rows {
            for c in 0..<columns { sum[(r / k) * w + c / k] += Double(a[r * columns + c]); size[(r / k) * w + c / k] += 1 }
        }
        for i in sum.indices { sum[i] /= size[i] }
        // The blocks' centres, -1 to 1 over the picture.
        func middle(_ i: Int, _ n: Int) -> Double { Double(i * k + min((i + 1) * k, n)) / Double(n) - 1 }
        let surface = surface(through: sum, rows: h, columns: w, y: (0..<h).map { middle($0, rows) }, x: (0..<w).map { middle($0, columns) })
        for r in 0..<h { for c in 0..<w { sum[r * w + c] -= value(of: surface, middle(r, rows), middle(c, columns)) } }
        let reach = 2 * scale / k
        var disc: [(Int, Int)] = []
        for y in -reach...reach { for x in -reach...reach where y * y + x * x <= reach * reach { disc.append((y, x)) } }
        var q = [Double](repeating: 0, count: sum.count)
        for _ in 0..<3 {
            let more = try middles(zip(sum, q).map { $0 - $1 }, h, w, disc, reach: reach)
            for i in q.indices { q[i] += more[i] }
        }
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
                let v = (Double(r) + 0.5) * 2 / Double(rows) - 1, u = (Double(c) + 0.5) * 2 / Double(columns) - 1
                out[r * columns + c] = Float(upper * (1 - fr) + lower * fr + value(of: surface, v, u))
            }
        }
        return out
    }

    /// The median of `a` within the disc, smoothed by one.
    private static func middles(_ a: [Double], _ h: Int, _ w: Int, _ disc: [(Int, Int)], reach: Int) throws -> [Double] {
        let pad = max(0, min(reach + 4, min(h, w) - 1)), ph = h + 2 * pad, pw = w + 2 * pad
        // Rows first, then columns, as NumPy pads its axes.
        var padded = [Double](repeating: 0, count: ph * pw)
        for r in 0..<h { for c in 0..<w { padded[(r + pad) * pw + c + pad] = a[r * w + c] } }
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
        let smooth = try SeparableFilters.gaussianFilter(Array(lines.joined()), rows: ph, columns: pw, sigma: (1, 1))
        return (0..<h).flatMap { r in (0..<w).map { smooth[(r + pad) * pw + $0 + pad] } }
    }

    /// 1, y, x, y², yx and x² with the factors `s`.
    private static func value(of s: [Double], _ y: Double, _ x: Double) -> Double {
        s[0] + s[1] * y + s[2] * x + (s[3] * y + s[4] * x) * y + s[5] * x * x
    }

    /// Least squares through the blocks, six times, each time without those that stand out of the last surface (the objects): zero when
    /// too few are left.
    private static func surface(through q: [Double], rows: Int, columns: Int, y: [Double], x: [Double]) -> [Double] {
        var s = [Double](repeating: 0, count: 6), used = [Bool](repeating: true, count: q.count)
        for _ in 0..<6 {
            guard min(rows, columns) >= 3, used.count(where: { $0 }) >= 12 else { break }
            var a = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 6)
            for i in q.indices where used[i] {
                let v = y[i / columns], u = x[i % columns], line = [1, v, u, v * v, v * u, u * u, q[i]]
                for m in 0..<6 { for n in 0..<7 { a[m][n] += line[m] * line[n] } }
            }
            // Gauss's elimination with the largest pivot.
            for m in 0..<6 {
                let top = (m..<6).max { abs(a[$0][m]) < abs(a[$1][m]) } ?? m
                a.swapAt(m, top)
                guard abs(a[m][m]) > 1e-9 else { return s }
                for n in 0..<6 where n != m {
                    let f = a[n][m] / a[m][m]
                    for l in m..<7 { a[n][l] -= f * a[m][l] }
                }
            }
            s = (0..<6).map { a[$0][6] / a[$0][$0] }
            let off = q.indices.map { abs(q[$0] - value(of: s, y[$0 / columns], x[$0 % columns])) }
            let sorted = off.sorted(), n = sorted.count, half = (sorted[(n - 1) / 2] + sorted[n / 2]) / 2
            used = off.map { $0 <= 2.5 * 1.4826 * half }
        }
        return s
    }
}

/// The height noise reaches.
nonisolated enum NoiseLimit {
    /// In standard deviations: the height that `rate` maxima of a smooth Gaussian field over `area` pixels are expected to pass, its
    /// correlation's full width at half maximum squared being `squaredWidth` (the two-dimensional term of Worsley 1992). At least 1,
    /// below which the formula does not hold.
    static func height(rate: Double, area: Double, squaredWidth: Double) -> Double {
        solve { z in log(term(area, squaredWidth) * z) - z * z / 2 - log(rate) }
    }

    /// The same for a noise that was itself measured on the field: in measured standard deviations, by the t field's density. Infinite
    /// where the field is too small to measure it.
    static func measuredHeight(rate: Double, area: Double, squaredWidth: Double) -> Double {
        let v = freedom(area: area, squaredWidth: squaredWidth)
        guard v >= 3 else { return .infinity }
        guard v < 1e6 else { return height(rate: rate, area: area, squaredWidth: squaredWidth) }
        let scale = term(area, squaredWidth) * exp(lgamma((v + 1) / 2) - lgamma(v / 2)) / (v / 2).squareRoot()
        return solve { z in log(scale * z) - (v - 1) / 2 * log1p(z * z / v) - log(rate) }
    }

    /// The degrees of freedom of the noise measured on a smooth field: its independent patches (0.8825 a squared width for a Gaussian
    /// correlation), times the 0.45 that the law cut at 1.5 sigma keeps of them (measured on fields of noise).
    static func freedom(area: Double, squaredWidth: Double) -> Double { 0.45 * 0.8825 * area / squaredWidth }

    private static func term(_ area: Double, _ squaredWidth: Double) -> Double { area / squaredWidth * 4 * log(2) * pow(2 * .pi, -1.5) }

    /// Where a falling `excess` passes zero, from 1 on; infinite when it does not by 1000.
    private static func solve(_ excess: (Double) -> Double) -> Double {
        guard excess(1) > 0 else { return 1 }
        guard excess(1000) < 0 else { return .infinity }
        var low = 1.0, high = 1000.0
        for _ in 0..<80 {
            let mid = (low + high) / 2
            if excess(mid) > 0 { low = mid } else { high = mid }
        }
        return (low + high) / 2
    }
}
