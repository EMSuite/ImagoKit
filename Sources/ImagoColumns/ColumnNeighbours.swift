// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnNeighbours.swift (ImagoColumns)
//  The nearest columns of every column (Atomap's `Sublattice.find_nearest_neighbors`), nearest first, found on a grid of cells.
//

import Foundation

public nonisolated struct ColumnNeighbours: Sendable, Equatable {
    /// Neighbours of column i: `indices[starts[i]..<starts[i + 1]]`.
    private let starts: [Int]
    private let indices: [Int]

    /// The number of columns the neighbours were found for.
    public var count: Int { starts.count - 1 }

    /// The neighbours of a column as indices into the columns, nearest first.
    public func of(_ column: Int) -> ArraySlice<Int> { indices[starts[column]..<starts[column + 1]] }

    /// The `count` nearest columns of each column (fewer when there are fewer). Atomap takes 8 before a refinement.
    ///
    /// `sublattice` gives each column the number of its sublattice, and then only columns of the same one count as neighbours: the mask of a
    /// dumbbell's two columns, for example, follows from the distance between dumbbells and not from the partner.
    public init(of columns: [AtomColumn], count: Int = 8, sublattice: [Int]? = nil) throws {
        guard count >= 1 else { throw ColumnError.parameter("count") }
        if let sublattice, sublattice.count != columns.count { throw ColumnError.parameter("sublattice") }
        try columns.refuseUnusable()
        var starts = [0], indices: [Int] = []
        starts.reserveCapacity(columns.count + 1)
        if let sublattice {
            // Each sublattice on its own grid, then put back in the order of the columns.
            var lists = [[Int]](repeating: [], count: columns.count)
            for members in Dictionary(grouping: columns.indices, by: { sublattice[$0] }).values {
                let own = try ColumnNeighbours(of: members.map { columns[$0] }, count: count)
                for (k, i) in members.enumerated() { lists[i] = own.of(k).map { members[$0] } }
            }
            for list in lists { indices += list; starts.append(indices.count) }
        } else {
            let grid = ColumnGrid(columns.map(\.position))
            for i in columns.indices {
                if i & 1023 == 0 { try Task.checkCancellation() }
                indices += grid.nearest(to: i, count: count)
                starts.append(indices.count)
            }
        }
        self.starts = starts
        self.indices = indices
    }
}

extension [AtomColumn] {
    /// Positions that are no number, or so far out (1e9 pixels) that no grid of cells holds them.
    nonisolated func refuseUnusable() throws {
        for (i, c) in enumerated() where !(abs(c.x) < 1e9 && abs(c.y) < 1e9) { throw ColumnError.invalidColumn(i) }
    }
}

/// Positions sorted into square cells of about two positions each.
nonisolated struct ColumnGrid {
    let positions: [ColumnPosition]
    private let minX: Double, minY: Double, cell: Double
    private let across: Int, down: Int
    private var starts: [Int]
    private var members: [Int]

    /// `cell` fixes the cell size; without it the size follows from the density.
    init(_ positions: [ColumnPosition], cell wanted: Double? = nil) {
        self.positions = positions
        let xs = positions.map(\.x), ys = positions.map(\.y)
        minX = xs.min() ?? 0; minY = ys.min() ?? 0
        let width = (xs.max() ?? 0) - minX, height = (ys.max() ?? 0) - minY
        // At most about four cells per position, however far apart they lie.
        let n = Double(max(1, positions.count))
        let floor = max((width * height / (4 * n)).squareRoot(), max(width, height) / (4 * n))
        let size = max(wanted ?? (2 * width * height / n).squareRoot(), floor)
        cell = size > 0 ? size : 1
        across = Int(width / cell) + 1; down = Int(height / cell) + 1
        starts = [Int](repeating: 0, count: across * down + 1)
        members = [Int](repeating: 0, count: positions.count)
        let cells = positions.map { [minX, minY, cell, across] (p: ColumnPosition) -> Int in
            let row = Int((p.y - minY) / cell), column = Int((p.x - minX) / cell)
            return row * across + column
        }
        for c in cells { starts[c + 1] += 1 }
        for c in 0..<(across * down) { starts[c + 1] += starts[c] }
        var next = starts
        for (i, c) in cells.enumerated() { members[next[c]] = i; next[c] += 1 }
    }

    private func cellOf(_ p: ColumnPosition) -> (Int, Int) {
        func clamped(_ v: Double, _ n: Int) -> Int { Int(min(max(v, 0), Double(n - 1))) }
        return (clamped((p.x - minX) / cell, across), clamped((p.y - minY) / cell, down))
    }

    /// Calls `body` with every position in the cells a square of `radius` around `p` touches.
    func forEach(within radius: Double, of p: ColumnPosition, _ body: (Int) -> Void) {
        let (x0, y0) = cellOf(ColumnPosition(x: p.x - radius, y: p.y - radius))
        let (x1, y1) = cellOf(ColumnPosition(x: p.x + radius, y: p.y + radius))
        for cy in y0...y1 { for m in starts[cy * across + x0]..<starts[cy * across + x1 + 1] { body(members[m]) } }
    }

    /// The `count` nearest other positions, nearest first, equal distances in index order.
    func nearest(to i: Int, count: Int) -> [Int] {
        let p = positions[i]
        var radius = cell
        while true {
            var found: [(distance: Double, index: Int)] = []
            forEach(within: radius, of: p) { j in
                guard j != i else { return }
                found.append((hypot(positions[j].x - p.x, positions[j].y - p.y), j))
            }
            found.sort { $0 < $1 }
            // Complete once the last one wanted lies inside the circle searched, or every position has been seen.
            if found.count >= count, found[count - 1].distance <= radius { return found.prefix(count).map(\.index) }
            if found.count == positions.count - 1 { return found.prefix(count).map(\.index) }
            radius *= 2
        }
    }

    /// The nearest position to any point, nil when there is none.
    func nearest(to p: ColumnPosition) -> Int? {
        guard !positions.isEmpty else { return nil }
        var radius = cell
        while true {
            var best = (distance: Double.infinity, index: -1)
            var seen = 0
            forEach(within: radius, of: p) { j in
                seen += 1
                let candidate = (distance: hypot(positions[j].x - p.x, positions[j].y - p.y), index: j)
                if candidate < best { best = candidate }
            }
            if best.distance <= radius || seen == positions.count { return best.index }
            radius *= 2
        }
    }
}
