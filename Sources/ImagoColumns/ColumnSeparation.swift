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
        /// Of the image as it is after the suggested blur and above the suggested threshold. All 0 where the image is mere noise of
        /// a few grey levels or nowhere positive.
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
    /// are about equally high, the smaller separation that finds both mostly wins; the larger one is the user's choice. Rows of columns more than about three times as
    /// far apart as the columns in them can give none, and beside a small empty area some of its noise peaks are found with the columns.
    /// An image that is nowhere positive gives none, the threshold being a part of its brightest pixel.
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
                guard high > 0 else { break }
                // Halfway between the darkest and the brightest pixel, as the fraction of the brightest that `find` takes.
                let threshold = halfway ? (Double(low) / Double(high) + 1) / 2 : relativeThreshold
                let heights = try peakHeights(in: smooth, separations: 2...largest, relativeThreshold: threshold)
                let counts = heights.map(\.count)
                first = first ?? counts
                // Peaks closer to each other than about four times the blur are made by it.
                guard let range = steadyRange(heights, floor: low), Double(range.upperBound) >= 4 * blur else { continue }
                let center = (Double(range.lowerBound) * Double(range.upperBound)).squareRoot()
                let separation = Int(center.rounded())
                guard try isEvenlySpaced(find(in: smooth, separation: separation, relativeThreshold: threshold)) else { continue }
                return SeparationReading(separations: 2..<(largest + 1), counts: counts, steady: range,
                                         suggestion: Search(separation: separation, blur: blur, relativeThreshold: threshold))
            }
        }
        return SeparationReading(separations: 2..<(largest + 1), counts: first ?? [Int](repeating: 0, count: largest - 1), steady: nil,
                                 suggestion: nil)
    }

    /// The columns of an image, brightest first, found in the blurred image where the search asks for a blur. Refine them on the image itself.
    ///
    /// The peaks are those of `find(in:separation:relativeThreshold:)`, which follows Atomap to the pixel, but for the ones that rise less than a ten thousandth of the
    /// image's range (from its darkest to its brightest hundredth) above the lowest pixel within `separation`. An area of one constant value, as a shifted or turned
    /// image has at its edge, would otherwise fill with columns.
    public static func find(in image: Micrograph, by search: Search) throws -> [AtomColumn] {
        let smooth = search.blur == 0 ? image : try blurred(image, by: search.blur)
        let columns = try find(in: smooth, separation: search.separation, relativeThreshold: search.relativeThreshold)
        // A sample of the pixels is enough for the range, and one dead pixel does not set it.
        let sample = stride(from: 0, to: smooth.pixels.count, by: max(1, smooth.pixels.count / 9973)).map { smooth.pixels[$0] }.sorted()
        guard let largest = sample.last.map({ max(abs($0), abs(sample[0])) }) else { return [] }
        let edge = sample.count / 100, range = Double(sample[sample.count - 1 - edge]) - Double(sample[edge])
        // The second term is what rounding leaves of a constant area under a blur.
        let rise = max(1e-4 * range, 4 * Double(Float.ulpOfOne) * Double(largest))
        let reach = search.separation
        return columns.filter { column in
            let x = Int(column.x), y = Int(column.y)
            let limit = Double(smooth.pixels[y * smooth.width + x]) - rise
            return (y - reach...y + reach).contains { row in
                let start = row * smooth.width + x - reach
                return smooth.pixels[start...(start + 2 * reach)].contains { Double($0) <= limit }
            }
        }
    }

    /// The image under a Gaussian blur of `sigma` pixels, to find columns in where noise hides them.
    public static func blurred(_ image: Micrograph, by sigma: Double) throws -> Micrograph {
        guard sigma > 0, sigma <= Double(max(image.width, image.height)) else { throw ColumnError.parameter("blur") }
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

    /// Do most columns have their nearest neighbour about equally far away? Peaks strewn at random, as the brightest ones of counting noise are, do not.
    private static func isEvenlySpaced(_ columns: [AtomColumn]) throws -> Bool {
        let near = try ColumnNeighbours(of: columns, count: 1)
        let distances = columns.indices.compactMap { i in near.of(i).first.map { hypot(columns[$0].x - columns[i].x, columns[$0].y - columns[i].y) } }.sorted()
        guard !distances.isEmpty else { return false }
        let median = distances[distances.count / 2]
        return 10 * distances.count { $0 >= 0.7 * median && $0 <= 1.4 * median } >= 7 * distances.count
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
