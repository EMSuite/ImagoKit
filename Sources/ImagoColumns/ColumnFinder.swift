// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnFinder.swift (ImagoColumns)
//  First positions of the atom columns: the brightest pixel of every neighbourhood, as Atomap's `get_atom_positions` finds them with
//  scikit-image's `peak_local_max(min_distance=separation, threshold_rel=)`. The result is the same pixel for pixel, in the same
//  order (brightest first). One pass over the image measures how far each peak reaches, so a whole range of separations (the way
//  Atomap's users choose one, `get_feature_separation`) costs about as much as one.
//

import Foundation
import ImagoCore
import ImagoFilters

public nonisolated enum ColumnFinder {
    /// The columns of a bright-column image, brightest first. `separation` is the smallest distance between two columns in whole
    /// pixels along x or y (a peak is the maximum of the square that reaches `separation` pixels to every side); a peak below
    /// `relativeThreshold` times the image's maximum, or within `separation` of the edge, is left out.
    public static func find(in image: Micrograph, separation: Int, relativeThreshold: Double = 0.02) throws -> [AtomColumn] {
        try find(in: image, separations: separation...separation, relativeThreshold: relativeThreshold)[0]
    }

    /// `find` for every separation of a range. The number of columns stays constant over the separations that suit the image.
    public static func find(in image: Micrograph, separations: ClosedRange<Int>,
                            relativeThreshold: Double = 0.02) throws -> [[AtomColumn]] {
        guard separations.lowerBound >= 1 else { throw ColumnError.parameter("separation") }
        guard relativeThreshold.isFinite else { throw ColumnError.parameter("relativeThreshold") }
        let (low, high) = try image.finiteRange()
        guard high > low else { return separations.map { _ in [] } }
        // The reach is never wanted beyond the image: a larger separation leaves only the border.
        let largest = min(separations.upperBound, max(image.width, image.height))
        let threshold = max(low, Float(relativeThreshold) * high)
        let peaks = try reachingPeaks(image, from: separations.lowerBound, to: largest, above: threshold,
                                      border: separations.lowerBound)
        return try separations.map { separation in
            try Task.checkCancellation()
            let candidates = peaks.filter {
                $0.reach >= min(separation, largest) && $0.x >= separation && $0.y >= separation
                    && $0.x < image.width - separation && $0.y < image.height - separation
            }
            return spaced(candidates, separation: separation).map { AtomColumn(x: Double($0.x), y: Double($0.y)) }
        }
    }

    /// The heights of the peaks each separation finds, highest first, all counted over the same part of the image (as far from the edge as the
    /// largest separation needs) so that the numbers can be compared. A height is that of the parabolas through a peak and its neighbours: the
    /// brightest pixel alone is lower the farther the column's centre lies from a pixel's.
    static func peakHeights(in image: Micrograph, separations: ClosedRange<Int>, relativeThreshold: Double) throws -> [[Float]] {
        let (low, high) = try image.finiteRange(), border = separations.upperBound
        guard high > low else { return separations.map { _ in [] } }
        let threshold = max(low, Float(relativeThreshold) * high)
        // Noise of a few grey levels is full of equally high peaks, and each would be searched around up to the largest separation. A lattice with columns
        // 5 or more pixels apart has one in 25 pixels at most.
        let dense = try reachingPeaks(image, from: 2, to: 3, above: threshold, border: border, connectedTopsOnce: true).count
        guard 16 * dense <= (image.width - 2 * border) * (image.height - 2 * border) else { return separations.map { _ in [] } }
        let peaks = try reachingPeaks(image, from: separations.lowerBound, to: border, above: threshold, border: border, connectedTopsOnce: true)
        let w = image.width
        func height(_ peak: Peak) -> Float {
            let i = peak.y * w + peak.x
            return [1, w].reduce(peak.value) { sum, step in
                let a = image.pixels[i - step], b = image.pixels[i + step], bend = 2 * peak.value - a - b
                return bend > 0 ? sum + (b - a) * (b - a) / (8 * bend) : sum
            }
        }
        return try separations.map { separation in
            try Task.checkCancellation()
            return spaced(peaks.filter { $0.reach >= separation }, separation: separation).map(height).sorted(by: >)
        }
    }

    /// 1 / intensity, which turns dark columns bright (Atomap's tutorial does this to annular bright-field images). Every pixel must be positive.
    public static func reciprocal(of image: Micrograph) throws -> Micrograph {
        let (low, _) = try image.finiteRange()
        guard low > 0 else { throw ColumnError.nonPositivePixel }
        // The reciprocal of an intensity in counts is tiny; relative to the smallest one it runs from 0 to 1.
        return try Micrograph(width: image.width, height: image.height, pixels: image.pixels.map { low / $0 }, x: image.x, y: image.y)
    }

    /// The image less its own Gaussian blur, raised so its smallest pixel is 0 (Atomap's `subtract_average_background`): columns on an uneven
    /// background, a wedge for example, then pass one threshold. For finding only; refine on the recorded image.
    public static func subtractingBackground(of image: Micrograph, blur: Double = 30) throws -> Micrograph {
        guard blur.isFinite, blur > 0 else { throw ColumnError.parameter("blur") }
        _ = try image.finiteRange()
        var out = try SeparableFilters.gaussianFilter(image.pixels, rows: image.height, columns: image.width, sigma: (blur, blur),
                                                      mode: .nearest)
        var low = Float.infinity
        for i in out.indices { out[i] = image.pixels[i] - out[i]; low = min(low, out[i]) }
        for i in out.indices { out[i] -= low }
        return try Micrograph(width: image.width, height: image.height, pixels: out, x: image.x, y: image.y)
    }

    struct Peak {
        let x: Int
        let y: Int
        let value: Float
        /// The largest square (pixels to each side, at most the largest separation asked for) without a brighter pixel.
        let reach: Int
    }

    /// The pixels above the threshold with no brighter one within `from` pixels and at least `border` (at least `from`) from the edge, brightest first,
    /// equal ones in row-major order.
    ///
    /// Of the equal pixels of a flat top every one is a peak, and `spaced` thins them out. So that a large flat area does not cost a search around each
    /// of its pixels, a search for one separation passes over what `spaced` would remove. For several, `connectedTopsOnce` passes over a pixel whose left or
    /// upper neighbour, equally high, stands for the top already; tops of an odd shape can then reach less far than they do, which only a count may accept.
    static func reachingPeaks(_ image: Micrograph, from smallest: Int, to largest: Int, above threshold: Float, border: Int,
                              connectedTopsOnce: Bool = false) throws -> [Peak] {
        let w = image.width, h = image.height
        var peaks: [Peak] = []
        // For one separation: the peak in each cell of that size, an index into `peaks` or -1. Two peaks in one cell would be closer than the separation.
        let cell = smallest == largest ? smallest : 0
        let across = cell > 0 ? w / cell + 1 : 0
        var inCell = [Int](repeating: -1, count: cell > 0 ? across * (h / cell + 1) : 0)
        var covered = [Bool](repeating: false, count: connectedTopsOnce ? w * h : 0)
        /// Is a peak of this height closer than the separation?
        func isTaken(_ x: Int, _ y: Int, _ v: Float) -> Bool {
            for cy in max(0, y / cell - 1)...(y / cell) {
                for cx in max(0, x / cell - 1)...min(across - 1, x / cell + 1) {
                    let k = inCell[cy * across + cx]
                    if k >= 0, peaks[k].value == v, max(abs(peaks[k].x - x), abs(peaks[k].y - y)) < cell { return true }
                }
            }
            return false
        }
        try image.pixels.withUnsafeBufferPointer { p in
            /// Is any pixel of the square ring at this distance brighter?
            func brighterRing(_ x: Int, _ y: Int, _ d: Int, than v: Float) -> Bool {
                let x0 = max(0, x - d), x1 = min(w - 1, x + d)
                for row in [y - d, y + d] where row >= 0 && row < h {
                    for c in x0...x1 where p[row * w + c] > v { return true }
                }
                let y0 = max(0, y - d + 1), y1 = min(h - 1, y + d - 1)
                guard y0 <= y1 else { return false }
                for column in [x - d, x + d] where column >= 0 && column < w {
                    for r in y0...y1 where p[r * w + column] > v { return true }
                }
                return false
            }
            for y in border..<max(border, h - border) {
                try Task.checkCancellation()
                for x in border..<max(border, w - border) {
                    let i = y * w + x, v = p[i]
                    // The four direct neighbours settle nearly every pixel (x and y are at least 1 from the edge).
                    guard v > threshold, p[i - 1] <= v, p[i + 1] <= v, p[i - w] <= v, p[i + w] <= v else { continue }
                    if connectedTopsOnce, (p[i - 1] == v && covered[i - 1]) || (p[i - w] == v && covered[i - w]) {
                        covered[i] = true
                        continue
                    }
                    if cell > 0, isTaken(x, y, v) { continue }
                    var reach = 0
                    while reach < largest, !brighterRing(x, y, reach + 1, than: v) { reach += 1 }
                    guard reach >= smallest else { continue }
                    if connectedTopsOnce { covered[i] = true }
                    if cell > 0 { inCell[y / cell * across + x / cell] = peaks.count }
                    peaks.append(Peak(x: x, y: y, value: v, reach: reach))
                }
            }
        }
        peaks.sort { $0.value > $1.value || ($0.value == $1.value && ($0.y, $0.x) < ($1.y, $1.x)) }
        return peaks
    }

    /// scikit-image's `ensure_spacing` with the maximum norm: in the given order a kept peak removes every later one closer than
    /// `separation` along both axes (equal pixels on a flat top).
    static func spaced(_ peaks: [Peak], separation: Int) -> [Peak] {
        guard separation > 1 else { return peaks }
        struct Cell: Hashable { let x: Int, y: Int }
        var kept: [Cell: [Peak]] = [:]
        return peaks.filter { p in
            let cell = Cell(x: p.x / separation, y: p.y / separation)
            for dy in -1...1 {
                for dx in -1...1 {
                    for q in kept[Cell(x: cell.x + dx, y: cell.y + dy)] ?? []
                    where max(abs(p.x - q.x), abs(p.y - q.y)) < separation { return false }
                }
            }
            kept[cell, default: []].append(p)
            return true
        }
    }
}

extension Micrograph {
    /// The smallest and the largest pixel; a NaN or infinite pixel is refused.
    nonisolated func finiteRange() throws -> (low: Float, high: Float) {
        var low = Float.infinity, high = -Float.infinity
        for v in pixels {
            guard v.isFinite else { throw ColumnError.nonFinitePixel }
            low = min(low, v); high = max(high, v)
        }
        return (low, high)
    }
}
