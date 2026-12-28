// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnSeparation.swift (ImagoColumns)
//  A separation for `ColumnFinder.find` read from the image. Atomap's users plot the number of columns against the separation
//  (`get_feature_separation`) and take one from the stretch where the number stays the same; this does that by rule.
//
//  A stretch counts only while the peaks it leaves out are weaker than those it keeps. Between two and three column spacings the number is
//  constant again, but there the peaks that are left out are as high as those that stay: columns have been skipped.
//  In a noisy image every column carries several peaks and no stretch qualifies; the image is then blurred a little more and tried again.
//  Beside an empty area full of weak noise peaks only a higher threshold helps, which is tried last.
//

import Foundation
import ImagoCore
import ImagoFilters

extension ColumnFinder {
    /// How to find the columns of an image: what `find(in:by:)` takes.
    public nonisolated struct Search: Sendable, Equatable {
        /// The smallest distance between two columns, see `find(in:separation:relativeThreshold:)`.
        public var separation: Int
        /// The Gaussian blur in pixels that the image needs before its columns stand out from its noise, 0 for none.
        public var blur: Double
        public var relativeThreshold: Double

        public init(separation: Int, blur: Double = 0, relativeThreshold: Double = 0.02) {
            self.separation = separation; self.blur = blur; self.relativeThreshold = relativeThreshold
        }
    }

    /// The number of columns against the separation, for a plot, and the separation that follows from it.
    public nonisolated struct SeparationReading: Sendable, Equatable {
        /// The separations counted: from 2 up to a sixth of the image, at most 60. Empty for an image too small to count in.
        public let separations: Range<Int>
        /// The peaks for each, all counted in the same inner part of the image, as far from the edge as the largest separation needs: fewer than `find` gives.
        /// Of the image as it is after the suggested blur and above the suggested threshold.
        public let counts: [Int]
        /// The separations over which the number of columns stays the same within 3 %, nil where it is steady nowhere.
        public let steady: ClosedRange<Int>?
        /// The search with the geometric middle of `steady`.
        public let suggestion: Search?
    }

    /// Reads the separation that suits an image with bright columns (of one with dark columns take `reciprocal(of:)` first, or the gaps between
    /// them are found). Of an image wider or higher than 2048 pixels the middle 2048 are read.
    ///
    /// It is a reading of the peaks and no proof of a lattice: noise mostly gives no suggestion, a smooth texture can give one. Where two sublattices
    /// both stand out, the smaller separation that finds both mostly wins; the larger one is the user's choice. Rows of columns more than about three times as
    /// far apart as the columns in them can give none.
    public static func readSeparation(of image: Micrograph, relativeThreshold: Double = 0.02) throws -> SeparationReading {
        guard relativeThreshold.isFinite else { throw ColumnError.parameter("relativeThreshold") }
        _ = try image.finiteRange()
        let image = try middle(of: image, side: 2048)
        // Beyond a sixth of the image too few columns are left to count.
        let largest = min(60, min(image.width, image.height) / 6)
        guard largest >= 4 else { return SeparationReading(separations: 2..<2, counts: [], steady: nil, suggestion: nil) }
        var first: [Int]?
        for halfway in [false, true] {
            for blur in [0, 1, 1.5, 2, 3, 4] {
                let smooth = blur > 0 ? try blurred(image, by: blur) : image
                let (low, high) = try smooth.finiteRange()
                // Halfway between the darkest and the brightest pixel, as the fraction of the brightest that `find` takes.
                let threshold = halfway && high > 0 ? Double((low + high) / 2 / high) : relativeThreshold
                let heights = try peakHeights(in: smooth, separations: 2...largest, relativeThreshold: threshold)
                let counts = heights.map(\.count)
                first = first ?? counts
                // Peaks closer to each other than about four times the blur are made by it.
                guard let range = steadyRange(heights, floor: low), Double(range.upperBound) >= 4 * blur else { continue }
                let center = (Double(range.lowerBound) * Double(range.upperBound)).squareRoot()
                return SeparationReading(separations: 2..<(largest + 1), counts: counts, steady: range,
                                         suggestion: Search(separation: Int(center.rounded()), blur: blur, relativeThreshold: threshold))
            }
        }
        return SeparationReading(separations: 2..<(largest + 1), counts: first ?? [], steady: nil, suggestion: nil)
    }

    /// The columns of an image, brightest first, found in the blurred image where the search asks for a blur. Refine them on the image itself.
    ///
    /// Two things differ from `find(in:separation:relativeThreshold:)`, which follows Atomap to the pixel: of a flat top one place is taken, and a peak that rises
    /// less than a ten thousandth of the image's range above the lowest pixel within `separation` is none. An area of one constant value, as a shifted or turned image has at its
    /// edge, would otherwise fill with columns.
    public static func find(in image: Micrograph, by search: Search) throws -> [AtomColumn] {
        guard search.separation >= 1 else { throw ColumnError.parameter("separation") }
        guard search.relativeThreshold.isFinite else { throw ColumnError.parameter("relativeThreshold") }
        guard search.blur.isFinite, search.blur >= 0 else { throw ColumnError.parameter("blur") }
        let smooth = search.blur > 0 ? try blurred(image, by: search.blur) : image
        let (low, high) = try smooth.finiteRange(), separation = search.separation
        guard high > low, separation <= max(image.width, image.height) else { return [] }
        let peaks = try reachingPeaks(smooth, from: separation, to: separation, above: max(low, Float(search.relativeThreshold) * high),
                                      border: separation, wholePlateaus: false)
        // The second term is what rounding leaves of a constant area under a blur.
        let rise = max(1e-4 * (high - low), 4 * Float.ulpOfOne * max(abs(low), abs(high)))
        return spaced(peaks, separation: separation).filter { peak in
            let limit = peak.value - rise
            return (peak.y - separation...peak.y + separation).contains { row in
                let start = row * smooth.width + peak.x - separation
                return smooth.pixels[start...(start + 2 * separation)].contains { $0 <= limit }
            }
        }.map { AtomColumn(x: Double($0.x), y: Double($0.y)) }
    }

    /// The image under a Gaussian blur of `sigma` pixels, to find columns in where noise hides them.
    public static func blurred(_ image: Micrograph, by sigma: Double) throws -> Micrograph {
        guard sigma.isFinite, sigma > 0 else { throw ColumnError.parameter("sigma") }
        _ = try image.finiteRange()
        let pixels = try SeparableFilters.gaussianFilter(image.pixels, rows: image.height, columns: image.width, sigma: (sigma, sigma), mode: .nearest)
        return try Micrograph(width: image.width, height: image.height, pixels: pixels, x: image.x, y: image.y)
    }

    private static func middle(of image: Micrograph, side: Int) throws -> Micrograph {
        let width = min(side, image.width), height = min(side, image.height)
        guard width < image.width || height < image.height else { return image }
        let left = (image.width - width) / 2, top = (image.height - height) / 2
        var pixels: [Float] = []
        pixels.reserveCapacity(width * height)
        for row in top..<(top + height) { pixels += image.pixels[(row * image.width + left)..<(row * image.width + left + width)] }
        return try Micrograph(width: width, height: height, pixels: pixels)
    }

    /// The longest stretch of separations, by the ratio of its ends, with a steady number of columns. `heights` holds, from separation 2 on, the
    /// heights of the peaks each separation keeps, highest first; `floor` is the image's lowest pixel.
    private static func steadyRange(_ heights: [[Float]], floor: Float) -> ClosedRange<Int>? {
        let all = heights[0]
        /// Are the peaks this separation leaves out weaker than the ones it keeps? At most a tenth as many may be as high as those, within 1 %:
        /// where a column's centre falls in its pixel moves its measured height a little.
        let complete = heights.map { kept -> Bool in
            guard kept.count >= 10 else { return false }
            let weakest = kept[kept.count - 1 - kept.count / 10]
            let limit = weakest - 0.01 * (weakest - floor)
            let left = all.count { $0 >= limit } - kept.count { $0 >= limit }
            return 10 * left < kept.count
        }
        var best: (ratio: Double, range: ClosedRange<Int>)?
        for first in heights.indices {
            var last = first
            while last < heights.count, complete[last], 100 * (heights[first].count - heights[last].count) <= 3 * heights[first].count { last += 1 }
            // Shorter than three separations, or than a third of its start, a stretch is chance.
            guard last - first >= 3 else { continue }
            let range = (first + 2)...(last + 1), ratio = Double(range.upperBound + 1) / Double(range.lowerBound)
            guard ratio >= 1.35, ratio > best?.ratio ?? 0 else { continue }
            best = (ratio, range)
        }
        return best?.range
    }
}
