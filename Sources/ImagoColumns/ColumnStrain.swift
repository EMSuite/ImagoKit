// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnStrain.swift (ImagoColumns)
//  What the positions say about the lattice around each column: its strain and rotation against a reference lattice, and the shift of a second
//  sublattice's column from the middle of its cell.
//
//  Strain, the real-space way (peak pairs: P. L. Galindo et al., Ultramicroscopy 107 (2007) 1186): with a0 and b0 the reference
//  steps along two repeat directions and s the steps measured from a column to its neighbours along +-a and +-b, the matrix F that turns the
//  reference steps into the measured ones is found by least squares, s = F s0. The distortion is F - 1. A column needs a neighbour
//  along both directions; with both neighbours of a direction present, its two steps are averaged by the fit.
//
//  The conventions are those of `GeometricPhaseAnalysis` in ImagoFilters: rows and columns of the image, D_ij = du_i / dr_j, strain the symmetric
//  part, rotation (D_rc - D_cr) / 2, small-deformation form. One difference of second order: the steps are compared with the reference lattice
//  here (Lagrangian, (a - a0) / a0), GPA differentiates in the strained image (Eulerian, (a - a0) / a); at 1 % strain that is 0.01 %.
//

import Foundation

public nonisolated enum ColumnStrain {
    /// The two steps of the unstrained lattice, in pixels.
    public nonisolated struct Reference: Sendable, Equatable {
        public let a: ColumnPosition
        public let b: ColumnPosition

        /// Each step must point the same way as the `vector` of the direction it is used with, whose sign is the kit's choice: a step the other
        /// way round reads as a distortion of -2.
        public init(a: ColumnPosition, b: ColumnPosition) throws {
            guard a.x.isFinite, a.y.isFinite, b.x.isFinite, b.y.isFinite else { throw ColumnError.parameter("reference") }
            let cross = abs(a.x * b.y - a.y * b.x)
            guard cross > 0.02 * hypot(a.x, a.y) * hypot(b.x, b.y) else { throw ColumnError.parameter("reference") }
            self.a = a; self.b = b
        }

        /// The mean steps between the columns `isReference` accepts, the substrate for example. Without it all columns count, and the strain is
        /// then the deviation from the image's mean lattice.
        public init(_ columns: [AtomColumn], a: ColumnDirection, b: ColumnDirection,
                    where isReference: (AtomColumn) -> Bool = { _ in true }) throws {
            func mean(_ direction: ColumnDirection) throws -> ColumnPosition {
                try direction.validate(for: columns)
                var x = 0.0, y = 0.0, n = 0.0
                for (i, j) in direction.steps where isReference(columns[i]) && isReference(columns[j]) {
                    x += columns[j].x - columns[i].x; y += columns[j].y - columns[i].y; n += 1
                }
                guard n > 0 else { throw ColumnError.parameter("reference") }
                return ColumnPosition(x: x / n, y: y / n)
            }
            try self.init(a: mean(a), b: mean(b))
        }
    }

    public nonisolated struct Value: Sendable, Equatable {
        /// The column, an index into the columns.
        public let column: Int
        /// du_i / dr_j, i and j the image's row (down) or column (to the right).
        public let distortionRR: Double, distortionRC: Double, distortionCR: Double, distortionCC: Double
        /// How many neighbours the fit used: 4 inside the lattice, 2 or 3 at its edge, where the value is noisier. Only where the columns are so
        /// irregular that two of them lead to the same one can it be more.
        public let neighbours: Int

        /// Strain along the rows' direction (down), along the columns' (to the right), and shear.
        public var strainRR: Double { distortionRR }
        public var strainCC: Double { distortionCC }
        public var strainRC: Double { (distortionRC + distortionCR) / 2 }
        /// In radians, positive clockwise as the image is seen (row 0 on top): the sign of `GeometricPhaseAnalysis`, and the opposite of
        /// `AtomColumn.rotation` and of the angle of `strain(along:)`.
        public var rotation: Double { (distortionRC - distortionCR) / 2 }

        /// Strain along a direction of the image, `angle` in radians counter-clockwise from the x axis as the image is seen, across an interface
        /// for example.
        public func strain(along angle: Double) -> Double {
            let c = cos(angle), r = -sin(angle)
            return strainCC * c * c + 2 * strainRC * r * c + strainRR * r * r
        }
    }

    /// The strain at every column that has a neighbour along both directions, in the order of the columns. The pixels must be square.
    public static func values(_ columns: [AtomColumn], a: ColumnDirection, b: ColumnDirection, reference: Reference) throws -> [Value] {
        try a.validate(for: columns)
        try b.validate(for: columns)
        // Sums of s s0ᵀ and s0 s0ᵀ over the steps of each column, as (row, column).
        var measured = [(rr: Double, rc: Double, cr: Double, cc: Double)](repeating: (0, 0, 0, 0), count: columns.count)
        var wanted = measured
        var alongA = [Int](repeating: 0, count: columns.count), alongB = alongA
        for (direction, step, isA) in [(a, reference.a, true), (b, reference.b, false)] {
            for (i, j) in direction.steps {
                let r = columns[j].y - columns[i].y, c = columns[j].x - columns[i].x
                // The step back from j has both signs turned, so its products are the same.
                for k in [i, j] {
                    measured[k].rr += r * step.y; measured[k].rc += r * step.x
                    measured[k].cr += c * step.y; measured[k].cc += c * step.x
                    wanted[k].rr += step.y * step.y; wanted[k].rc += step.y * step.x; wanted[k].cc += step.x * step.x
                    if isA { alongA[k] += 1 } else { alongB[k] += 1 }
                }
            }
        }
        return columns.indices.compactMap { k in
            guard alongA[k] > 0, alongB[k] > 0 else { return nil }
            let m = measured[k], w = wanted[k]
            let determinant = w.rr * w.cc - w.rc * w.rc
            // F = measured · wanted⁻¹
            return Value(column: k,
                         distortionRR: (m.rr * w.cc - m.rc * w.rc) / determinant - 1, distortionRC: (m.rc * w.rr - m.rr * w.rc) / determinant,
                         distortionCR: (m.cr * w.cc - m.cc * w.rc) / determinant, distortionCC: (m.cc * w.rr - m.cr * w.rc) / determinant - 1,
                         neighbours: alongA[k] + alongB[k])
        }
    }

    /// How far a column of a second sublattice lies from the middle of its cell.
    public nonisolated struct Shift: Sendable, Equatable {
        /// The middle of the cell's four corners.
        public let cell: ColumnPosition
        /// The column in it, an index into the second sublattice.
        public let column: Int
        /// From the middle of the cell to the column, in pixels. (Atomap's `get_polarization_from_second_sublattice` gives the opposite vector.)
        public let dx: Double
        public let dy: Double
    }

    /// The shift in every cell spanned by a step along `a` and one along `b`, with the column of `others` nearest to the cell's middle. In a
    /// ferroelectric perovskite `columns` are the A sites and `others` the B sites. A cell with no such column within a quarter of
    /// its shorter diagonal is left out (Atomap takes the nearest one however far it is).
    public static func shifts(of others: [AtomColumn], in columns: [AtomColumn], a: ColumnDirection, b: ColumnDirection) throws -> [Shift] {
        try a.validate(for: columns)
        try b.validate(for: columns)
        try others.refuseUnusable()
        try columns.refuseUnusable()
        func following(_ direction: ColumnDirection) -> [Int: Int] {
            var out: [Int: Int] = [:]
            for plane in direction.planes { for (i, j) in zip(plane, plane.dropFirst()) { out[i] = j } }
            return out
        }
        let nextA = following(a), nextB = following(b)
        let grid = ColumnGrid(others.map(\.position))
        return columns.indices.compactMap { i in
            guard let ia = nextA[i], let ib = nextB[i], let iab = nextA[ib] else { return nil }
            let corners = [i, ia, ib, iab].map { columns[$0] }
            let middle = ColumnPosition(x: corners.reduce(0) { $0 + $1.x } / 4, y: corners.reduce(0) { $0 + $1.y } / 4)
            guard let nearest = grid.nearest(to: middle) else { return nil }
            let dx = others[nearest].x - middle.x, dy = others[nearest].y - middle.y
            let diagonal = min(hypot(corners[3].x - corners[0].x, corners[3].y - corners[0].y),
                               hypot(corners[2].x - corners[1].x, corners[2].y - corners[1].y))
            guard hypot(dx, dy) <= diagonal / 4 else { return nil }
            return Shift(cell: middle, column: nearest, dx: dx, dy: dy)
        }
    }
}
