// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnScatter.swift (ImagoColumns)
//  How well the positions of the columns repeat, and the mean of a value along each plane.
//
//  The error a least-squares fit reports for a position assumes that the noise of one pixel is independent of the next. In a recorded image it
//  mostly is not (the detector's response, a resampled or drift-corrected image), and the fit then reports several times too little.
//  The positions themselves say more: in a lattice each column lies halfway between its two neighbours in the plane, and the second
//  difference p₋ - 2p + p₊ of three equally uncertain positions scatters by √6 times the uncertainty of one. An even strain cancels in it, and a
//  strain that changes from column to column adds little. A real alternation from column to column does not cancel and counts as scatter, so
//  the value is an upper limit there. An error that neighbours share cancels as a strain does and is missed: a scan line's jitter, that moves a
//  whole row of columns, is seen only partly.
//

import Foundation

public nonisolated enum ColumnScatter {
    public nonisolated struct Value: Sendable, Equatable {
        /// The standard deviation of one position along x and along y, in pixels.
        public let x: Double
        public let y: Double
        /// How many threes of columns it is taken from.
        public let count: Int
        /// Along one axis, as the root mean square of both: of a distance between two columns it is √2 times this.
        public var position: Double { ((x * x + y * y) / 2).squareRoot() }
    }

    /// The scatter of the positions about the middle of their neighbours along `directions`, the first and shortest ones for example. It is read from the
    /// median, so a defect or a few bad fits do not raise it. Columns whose fit failed are left out. Nil with fewer than 20 threes of columns.
    ///
    /// Its own relative error is about 1.7 / √count: a tenth for 300 threes.
    public static func value(of columns: [AtomColumn], along directions: [ColumnDirection]) throws -> Value? {
        try columns.refuseUnusable()
        struct Three: Hashable { let a: Int, b: Int, c: Int }
        var seen = Set<Three>(), x: [Double] = [], y: [Double] = []
        for direction in directions {
            try direction.validate(for: columns)
            for plane in direction.planes where plane.count >= 3 {
                for k in 1..<(plane.count - 1) {
                    let three = Three(a: plane[k - 1], b: plane[k], c: plane[k + 1])
                    let a = columns[three.a], b = columns[three.b], c = columns[three.c]
                    guard a.origin != .failedFit, b.origin != .failedFit, c.origin != .failedFit, seen.insert(three).inserted else { continue }
                    x.append(abs(a.x - 2 * b.x + c.x)); y.append(abs(a.y - 2 * b.y + c.y))
                }
            }
        }
        guard x.count >= 20 else { return nil }
        /// The standard deviation of a normal distribution about 0 from the median of its magnitudes, over √6 for the second difference.
        func deviation(_ magnitudes: [Double]) -> Double {
            let sorted = magnitudes.sorted(), n = sorted.count
            return 1.482602218505602 * (sorted[(n - 1) / 2] + sorted[n / 2]) / 2 / 6.0.squareRoot()
        }
        return Value(x: deviation(x), y: deviation(y), count: x.count)
    }
}

extension ColumnPlanes {
    /// The mean of a value over one plane.
    public nonisolated struct PlaneMean: Sendable, Equatable {
        /// Where the plane lies across the direction, in pixels from the first plane: the mean over its columns.
        public let position: Double
        public let mean: Double
        /// The standard deviation of the values over the square root of their number, as if they were independent; NaN for a single one.
        public let standardError: Double
        public let count: Int
    }

    /// The mean of `values` along each plane, in the order of `direction.planes`. `values` holds one value per column, NaN for a column without one: a strain for
    /// example. A plane without a value is left out; one that a gap breaks in two gives two means at about the same position.
    public static func means(of values: [Double], over columns: [AtomColumn], along direction: ColumnDirection) throws -> [PlaneMean] {
        try direction.validate(for: columns)
        guard values.count == columns.count else { throw ColumnError.parameter("values") }
        /// The planes come in the order of a falling component along (v.y, -v.x).
        let step = direction.vector, length = direction.length
        func across(_ plane: [Int]) -> Double {
            plane.reduce(0) { $0 + columns[$1].y * step.x - columns[$1].x * step.y } / Double(plane.count) / length
        }
        guard let first = direction.planes.first.map(across) else { return [] }
        return direction.planes.compactMap { plane in
            let own = plane.map { values[$0] }.filter { !$0.isNaN }
            guard !own.isEmpty else { return nil }
            let n = Double(own.count), mean = own.reduce(0, +) / n
            let square = own.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
            return PlaneMean(position: across(plane) - first, mean: mean, standardError: n > 1 ? (square / (n - 1) / n).squareRoot() : .nan,
                             count: own.count)
        }
    }

    /// The mean distance along each plane, each distance counted for the plane of the column it is measured from.
    public static func means(of distances: [Distance], over columns: [AtomColumn], along direction: ColumnDirection) throws -> [PlaneMean] {
        var values = [Double](repeating: .nan, count: columns.count)
        for d in distances {
            guard columns.indices.contains(d.column) else { throw ColumnError.parameter("distances") }
            values[d.column] = d.distance
        }
        return try means(of: values, over: columns, along: direction)
    }
}
