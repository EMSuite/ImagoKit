// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnModel.swift (ImagoColumns)
//  The image the fitted Gaussians make, and an image without them, in which the weaker columns between them can be found and fitted (Atomap's
//  `get_model_image` and `remove_atoms_from_image_using_2d_gaussian`).
//

import Foundation
import ImagoCore

public nonisolated enum ColumnModel {
    /// The most pixels an image can be asked for, 32768 x 32768.
    public static let largestImage = 1 << 30

    /// The sum of the columns' Gaussians, each drawn out to `reach` times its larger width, on an image of this size. A column without a fit
    /// (its origin is not `.gaussian`) is drawn too, with the volume and widths it carries; one whose fit failed has no volume.
    public static func image(of columns: [AtomColumn], width: Int, height: Int, reach: Double = 5) throws -> Micrograph {
        guard width > 0, height > 0 else { throw MicrographError.emptySize(width: width, height: height) }
        guard width <= largestImage / height else { throw ColumnError.parameter("size") }
        var sum = [Double](repeating: 0, count: width * height)
        try add(columns, times: 1, to: &sum, width: width, height: height, reach: reach)
        return try Micrograph(width: width, height: height, pixels: sum.map { Float($0) })
    }

    /// The image less the columns' Gaussians. The fits leave their local background out, so it stays in the image; pixels can become
    /// negative, which `ColumnRefinement` allows for.
    ///
    /// Atomap fits the columns once more to the image before it subtracts them; call `ColumnRefinement.gaussian` first for the same result.
    public static func subtracting(_ columns: [AtomColumn], from image: Micrograph, reach: Double = 5) throws -> Micrograph {
        var sum = image.pixels.map { Double($0) }
        try add(columns, times: -1, to: &sum, width: image.width, height: image.height, reach: reach)
        return try Micrograph(width: image.width, height: image.height, pixels: sum.map { Float($0) }, x: image.x, y: image.y)
    }

    private static func add(_ columns: [AtomColumn], times sign: Double, to sum: inout [Double], width: Int, height: Int,
                            reach: Double) throws {
        guard reach.isFinite, reach > 0 else { throw ColumnError.parameter("reach") }
        for (index, c) in columns.enumerated() {
            if index & 255 == 0 { try Task.checkCancellation() }
            // The square of a width must be a number above 0 too, and the height one a 32-bit pixel holds.
            guard c.x.isFinite, c.y.isFinite, c.sigmaX > 0, c.sigmaX * c.sigmaX > 1e-300, c.sigmaX * c.sigmaX < 1e300, c.sigmaY > 0,
                  c.sigmaY * c.sigmaY > 1e-300, c.sigmaY * c.sigmaY < 1e300, c.rotation.isFinite,
                  c.volume.isFinite, Float(c.peakHeight).isFinite else { throw ColumnError.invalidColumn(index) }
            let extent = reach * c.majorSigma
            func range(_ centre: Double, _ size: Int) -> Range<Int> {
                let low = max(0, (centre - extent).rounded(.down)), high = min(Double(size), (centre + extent).rounded(.up))
                return low < high ? Int(low)..<Int(high) : 0..<0
            }
            let cosine = cos(c.rotation), sine = sin(c.rotation)
            let top = sign * c.peakHeight, ax = 0.5 / (c.sigmaX * c.sigmaX), ay = 0.5 / (c.sigmaY * c.sigmaY)
            let across = range(c.x, width)
            for row in range(c.y, height) {
                let dy = Double(row) - c.y
                for column in across {
                    let dx = Double(column) - c.x
                    let u = cosine * dx - sine * dy, v = sine * dx + cosine * dy
                    sum[row * width + column] += top * exp(-(u * u * ax + v * v * ay))
                }
            }
        }
    }
}
