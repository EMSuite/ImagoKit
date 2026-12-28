// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnSeparation.swift (ImagoColumns)
//  A separation for `ColumnFinder.find` read from the image. Atomap's users plot the number of columns against the separation
//  (`get_feature_separation`) and take one from the stretch where the number stays the same; this does that by rule.
//
//  A stretch counts only while what it leaves out is weaker than what it keeps. Between two and three column spacings the number is constant
//  again, but there the peaks that are left out are as bright as those that stay: columns have been skipped.
//  In a noisy image every column carries several peaks and no stretch qualifies; the image is then blurred a little more and tried again.
//

import Foundation
import ImagoCore
import ImagoFilters

extension ColumnFinder {
    public nonisolated struct Separation: Sendable, Equatable {
        /// The middle (geometric) of `range`, for `find`.
        public let separation: Int
        /// The separations over which the number of columns stays the same within 3 %.
        public let range: ClosedRange<Int>
        /// The Gaussian blur in pixels the image needed before its columns stood out from its noise, 0 for none. Find the columns in the image
        /// blurred by this much, and refine them on the recorded one.
        public let blur: Double
    }

    /// The separation that suits the image, or nil where the number of columns is constant over none, as in noise or in an image without columns.
    ///
    /// Where two sublattices both stand out clearly the smaller separation, that finds both, can win; the larger one is a choice only
    /// the user can make. Of an image wider or higher than 2048 pixels the middle 2048 are read.
    public static func suggestedSeparation(for image: Micrograph, relativeThreshold: Double = 0.02) throws -> Separation? {
        guard relativeThreshold.isFinite else { throw ColumnError.parameter("relativeThreshold") }
        _ = try image.finiteRange()
        let image = try middle(of: image, side: 2048)
        // Beyond a sixth of the image too few columns are left to count.
        let largest = min(60, min(image.width, image.height) / 6)
        guard largest >= 4 else { return nil }
        for blur in [0, 1, 1.5, 2, 3, 4] {
            let smooth = blur > 0 ? try blurred(image, by: blur) : image
            guard let range = try steadyRange(smooth, upTo: largest, relativeThreshold: relativeThreshold) else { continue }
            // Peaks nearer to each other than the blur leaves them are the blurred noise's.
            guard Double(range.upperBound) >= 4 * blur else { continue }
            let center = (Double(range.lowerBound) * Double(range.upperBound)).squareRoot()
            return Separation(separation: Int(center.rounded()), range: range, blur: blur)
        }
        return nil
    }

    /// The image under a Gaussian blur of `sigma` pixels, to find columns in where noise hides them.
    public static func blurred(_ image: Micrograph, by sigma: Double) throws -> Micrograph {
        guard sigma.isFinite, sigma > 0 else { throw ColumnError.parameter("sigma") }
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

    /// The longest stretch of separations, by the ratio of its ends, with a steady number of columns.
    private static func steadyRange(_ image: Micrograph, upTo largest: Int, relativeThreshold: Double) throws -> ClosedRange<Int>? {
        let smallest = 2
        let heights = try peakHeights(in: image, separations: smallest...largest, relativeThreshold: relativeThreshold)
        let all = heights[0]
        /// Are the peaks this separation leaves out weaker than the ones it keeps? At most a tenth as many may be as bright as those.
        let complete = heights.map { kept -> Bool in
            guard kept.count >= 4 else { return false }
            let weakest = kept[kept.count - 1 - kept.count / 10]
            let bright = all.count { $0 >= weakest } - kept.count { $0 >= weakest }
            return 10 * bright < kept.count
        }
        var best: (ratio: Double, range: ClosedRange<Int>)?
        for first in heights.indices {
            var last = first
            while last < heights.count, complete[last],
                  heights[first].count - heights[last].count <= max(1, heights[first].count * 3 / 100) { last += 1 }
            let range = (smallest + first)...max(smallest + first, smallest + last - 1)
            let ratio = Double(range.upperBound + 1) / Double(range.lowerBound)
            // Two steps more than one separation, and a third more in length, or it is no stretch.
            guard range.count >= 3, ratio >= 1.35, ratio > best?.ratio ?? 0 else { continue }
            best = (ratio, range)
        }
        return best?.range
    }
}
