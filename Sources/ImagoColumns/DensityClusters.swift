// SPDX-License-Identifier: GPL-3.0-only
//
//  DensityClusters.swift (ImagoColumns)
//  DBSCAN (M. Ester et al., KDD-96, 226) of points in the plane, with scikit-learn's answer: a point with at least `minimum` points within `eps`
//  (itself included) is a core point, core points within `eps` of each other share a cluster, any other point within `eps` of a core
//  point joins the first cluster that has one, and clusters are numbered by their first core point.
//
//  The points lie in square cells whose diagonal is `eps`, so points of one cell are all within reach of each other. A dense cluster, where
//  the plain algorithm compares every pair, is then settled cell by cell.
//

import Foundation

nonisolated enum DensityClusters {
    /// The mean of each cluster, in scikit-learn's order.
    static func means(of points: [ColumnPosition], eps: Double, minimum: Int) throws -> [ColumnPosition] {
        let labels = try labels(of: points, eps: eps, minimum: minimum)
        let count = (labels.max() ?? -1) + 1
        var sums = [(x: Double, y: Double, n: Double)](repeating: (0, 0, 0), count: count)
        for (p, l) in zip(points, labels) where l >= 0 { sums[l].x += p.x; sums[l].y += p.y; sums[l].n += 1 }
        return sums.map { ColumnPosition(x: $0.x / $0.n, y: $0.y / $0.n) }
    }

    /// The cluster of each point, -1 for none.
    static func labels(of points: [ColumnPosition], eps: Double, minimum: Int) throws -> [Int] {
        guard eps > 0, eps.isFinite else { return points.map { _ in -1 } }
        struct Cell: Hashable { let x: Int, y: Int }
        // A hair below eps / √2, so that rounding cannot put two points of a cell out of reach.
        let side = eps * 0.7071
        var numberOf: [Cell: Int] = [:]
        var cells: [Cell] = [], members: [[Int]] = [], cellOf: [Int] = []
        cellOf.reserveCapacity(points.count)
        for (i, p) in points.enumerated() {
            let cell = Cell(x: Int((p.x / side).rounded(.down)), y: Int((p.y / side).rounded(.down)))
            let c = numberOf[cell] ?? cells.count
            if c == cells.count { numberOf[cell] = c; cells.append(cell); members.append([]) }
            members[c].append(i); cellOf.append(c)
        }
        let around: [[Int]] = cells.map { cell in
            var out: [Int] = []
            for dy in -2...2 { for dx in -2...2 where dx != 0 || dy != 0 { if let c = numberOf[Cell(x: cell.x + dx, y: cell.y + dy)] { out.append(c) } } }
            return out
        }
        func within(_ i: Int, _ j: Int) -> Bool {
            let dx = points[i].x - points[j].x, dy = points[i].y - points[j].y
            return dx * dx + dy * dy <= eps * eps
        }

        var core = [Bool](repeating: false, count: points.count)
        for (c, own) in members.enumerated() {
            if c & 255 == 0 { try Task.checkCancellation() }
            if own.count >= minimum { for i in own { core[i] = true }; continue }
            for i in own {
                var n = own.count
                search: for d in around[c] { for j in members[d] where within(i, j) { n += 1; if n >= minimum { break search } } }
                core[i] = n >= minimum
            }
        }

        // Cells with core points, joined where two core points are within reach.
        var parent = Array(cells.indices)
        func root(_ c: Int) -> Int {
            var c = c
            while parent[c] != c { parent[c] = parent[parent[c]]; c = parent[c] }
            return c
        }
        let cores = members.map { $0.filter { core[$0] } }
        for c in cells.indices where !cores[c].isEmpty {
            if c & 255 == 0 { try Task.checkCancellation() }
            for d in around[c] where d < c && !cores[d].isEmpty && root(c) != root(d) {
                if cores[c].contains(where: { i in cores[d].contains { within(i, $0) } }) { parent[root(c)] = root(d) }
            }
        }
        var numbers: [Int: Int] = [:]
        var labels = [Int](repeating: -1, count: points.count)
        for i in points.indices where core[i] {
            let r = root(cellOf[i])
            let number = numbers[r] ?? numbers.count
            numbers[r] = number
            labels[i] = number
        }
        for i in points.indices where !core[i] {
            var first = Int.max
            for d in [cellOf[i]] + around[cellOf[i]] {
                guard let j = cores[d].first, labels[j] < first else { continue }
                if cores[d].contains(where: { within(i, $0) }) { first = labels[j] }
            }
            if first != Int.max { labels[i] = first }
        }
        return labels
    }
}
