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
                                      border: separations.lowerBound, wholePlateaus: true)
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
        let peaks = try reachingPeaks(image, from: separations.lowerBound, to: border, above: max(low, Float(relativeThreshold) * high),
                                      border: border, wholePlateaus: false)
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

    /// The pixels above the threshold with no brighter one within `from` pixels and at least `border` (at least `from`) from the edge, brightest first, equal ones in
    /// row-major order. Of a flat top `wholePlateaus` gives every pixel; without it only those with a lower pixel on the left and above, one
    /// for a simple shape: a flat area of the image would otherwise cost a search around each of its pixels.
    static func reachingPeaks(_ image: Micrograph, from smallest: Int, to largest: Int, above threshold: Float,
                                      border: Int, wholePlateaus: Bool) throws -> [Peak] {
        let w = image.width, h = image.height
        var peaks: [Peak] = []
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
                    guard wholePlateaus || (p[i - 1] < v && p[i - w] < v) else { continue }
                    var reach = 0
                    while reach < largest, !brighterRing(x, y, reach + 1, than: v) { reach += 1 }
                    if reach >= smallest { peaks.append(Peak(x: x, y: y, value: v, reach: reach)) }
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
