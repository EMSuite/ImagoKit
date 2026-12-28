// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnPlanes.swift (ImagoColumns)
//  The directions in which the atom columns repeat and the planes (rows of columns) along each, as Atomap 0.4.2's `construct_zone_axes`
//  finds them, with what is read from the planes: the places halfway between columns, where a second sublattice sits, and the distance from
//  one plane to the next.
//
//  The directions: every vector between two columns up to 3.5 times the nearest-neighbour distance is taken, the vectors are clustered with
//  DBSCAN (scikit-learn's, eps 0.1 of their standard deviation, at least 10 members), and the clusters' means, rounded to
//  0.01 pixel as Atomap rounds them, are the lattice vectors. One of each opposite pair stays, and of parallel ones the shortest. Atomap
//  clusters a random 150 000 of the vectors when there are more; here all of them count, so a large image gives the same answer every time.
//

import Foundation

/// One repeat direction of the lattice and its planes.
public nonisolated struct ColumnDirection: Sendable, Equatable {
    /// The step from a column to the next in its plane, in pixels: the mean over the image, rounded to 0.01.
    public let vector: ColumnPosition
    /// The planes in order across the direction, each as indices into the columns, in the order of the step. A plane has at least two columns.
    /// Along a long step, to columns about as far away as the search reaches, planes can be broken into pieces and share columns, as Atomap's do:
    /// measure along the first, shortest directions.
    public let planes: [[Int]]

    /// The step's length in pixels.
    public var length: Double { hypot(vector.x, vector.y) }

    /// Every pair of successive columns, once also where planes share it.
    var steps: [(from: Int, to: Int)] {
        struct Pair: Hashable { let from: Int, to: Int }
        var seen = Set<Pair>()
        return planes.flatMap { zip($0, $0.dropFirst()) }.filter { seen.insert(Pair(from: $0.0, to: $0.1)).inserted }.map { (from: $0.0, to: $0.1) }
    }

    /// Refuses a direction that was found for other columns, as far as its indices show it.
    func validate(for columns: [AtomColumn]) throws {
        guard planes.allSatisfy({ $0.count >= 2 && $0.allSatisfy(columns.indices.contains) }) else { throw ColumnError.parameter("direction") }
    }
}

public nonisolated enum ColumnPlanes {
    /// The repeat directions, shortest step first. `tolerance` is how far a column may lie from where the step leads, as a fraction of half the
    /// nearest-neighbour distance (Atomap's `atom_plane_tolerance`); `neighbours` is how many near columns are looked at for the next one
    /// (Atomap's 15 counts the column itself, so 14 here); columns equally far count all or not at all. A step to columns that are only
    /// sometimes among them, on a nearly square lattice for example, gives broken planes; more neighbours mend them
    /// and can bring longer steps that are broken in turn.
    public static func directions(of columns: [AtomColumn], tolerance: Double = 0.5, neighbours: Int = 14) throws -> [ColumnDirection] {
        guard tolerance.isFinite, tolerance > 0, tolerance <= 1 else { throw ColumnError.parameter("tolerance") }
        guard neighbours >= 1 else { throw ColumnError.parameter("neighbours") }
        guard columns.count >= 3 else { throw ColumnError.noLattice }
        let near = try nearColumns(columns, count: neighbours)
        let half = medianNearestDistance(columns, near) / 2
        guard half > 0 else { throw ColumnError.noLattice }
        var out: [ColumnDirection] = []
        for vector in try latticeVectors(columns, half: half) {
            try Task.checkCancellation()
            let planes = planes(columns, near, along: vector, within: tolerance * half)
            // Atomap's `_remove_bad_zone_vectors`: a direction that mostly joins loose pairs is none.
            guard !planes.isEmpty, Double(planes.count { $0.count == 2 }) / Double(planes.count) <= 0.6 else { continue }
            out.append(ColumnDirection(vector: vector, planes: planes))
        }
        guard !out.isEmpty else { throw ColumnError.noLattice }
        return out
    }

    /// The places between the neighbouring columns of every plane, `fraction` of the way along the step: halfway, the first positions of a
    /// second sublattice (Atomap's `find_missing_atoms_from_zone_vector`).
    public static func positionsBetween(_ columns: [AtomColumn], along direction: ColumnDirection, fraction: Double = 0.5) throws -> [ColumnPosition] {
        guard fraction.isFinite else { throw ColumnError.parameter("fraction") }
        try direction.validate(for: columns)
        return direction.planes.flatMap { plane in
            zip(plane, plane.dropFirst()).map { a, b in
                ColumnPosition(x: columns[a].x + (columns[b].x - columns[a].x) * fraction, y: columns[a].y + (columns[b].y - columns[a].y) * fraction)
            }
        }
    }

    /// A distance and the place it belongs to, halfway between the things it is measured between.
    public nonisolated struct Distance: Sendable, Equatable {
        public let x: Double
        public let y: Double
        /// In pixels.
        public let distance: Double
        /// The column it is measured from, an index into the columns.
        public let column: Int
    }

    /// From each column to the next in its plane (Atomap's `get_atom_distance_list_from_zone_vector`).
    public static func columnDistances(_ columns: [AtomColumn], along direction: ColumnDirection) throws -> [Distance] {
        try direction.validate(for: columns)
        return direction.planes.flatMap { plane in
            zip(plane, plane.dropFirst()).map { a, b in
                Distance(x: (columns[a].x + columns[b].x) / 2, y: (columns[a].y + columns[b].y) / 2,
                         distance: hypot(columns[b].x - columns[a].x, columns[b].y - columns[a].y), column: a)
            }
        }
    }

    /// From each column to the next plane (Atomap's `get_monolayer_distance_list_from_zone_vector`): the shortest way to the line through that
    /// plane's columns, which goes on beyond its ends in the direction of its last four columns.
    ///
    /// Atomap measures to the nearest of about a hundred sample points per column on that line drawn 40 steps out at both ends, so its value
    /// is longer: mostly by less than a tenth of a pixel beside a long plane, by several pixels and at times far more beside a plane of a few
    /// columns.
    public static func planeDistances(_ columns: [AtomColumn], along direction: ColumnDirection) throws -> [Distance] {
        try direction.validate(for: columns)
        return zip(direction.planes, direction.planes.dropFirst()).flatMap { plane, next in
            let line = PlaneLine(next.map { columns[$0].position })
            return plane.map { i in
                let p = columns[i].position, q = line.closest(to: p)
                return Distance(x: (p.x + q.x) / 2, y: (p.y + q.y) / 2, distance: hypot(p.x - q.x, p.y - q.y), column: i)
            }
        }
    }

    /// The nearest columns of each. Where the last one taken and the next one are equally far, as on the exact lattice of a simulated image, a
    /// choice between them would be arbitrary and leave steps that lead there but not back, so all at that distance are left out.
    private static func nearColumns(_ columns: [AtomColumn], count: Int) throws -> [[Int]] {
        guard count < Int.max else { throw ColumnError.parameter("neighbours") }
        let near = try ColumnNeighbours(of: columns, count: count + 1)
        return columns.indices.map { i in
            let list = near.of(i)
            guard list.count > count, let next = list.last else { return Array(list) }
            func distance(_ j: Int) -> Double { hypot(columns[j].x - columns[i].x, columns[j].y - columns[i].y) }
            let limit = distance(next) * (1 - 1e-6)
            return list.dropLast().filter { distance($0) < limit }
        }
    }

    private static func medianNearestDistance(_ columns: [AtomColumn], _ near: [[Int]]) -> Double {
        let d = columns.indices.compactMap { i in near[i].first.map { hypot(columns[i].x - columns[$0].x, columns[i].y - columns[$0].y) } }.sorted()
        guard !d.isEmpty else { return 0 }
        return d.count % 2 == 1 ? d[d.count / 2] : (d[d.count / 2 - 1] + d[d.count / 2]) / 2
    }

    // MARK: the lattice vectors

    private static func latticeVectors(_ columns: [AtomColumn], half: Double) throws -> [ColumnPosition] {
        let radius = 7 * half
        let grid = ColumnGrid(columns.map(\.position), cell: radius)
        var vectors: [ColumnPosition] = []
        for i in columns.indices {
            if i & 255 == 0 { try Task.checkCancellation() }
            var near: [Int] = []
            grid.forEach(within: radius, of: columns[i].position) { if $0 != i { near.append($0) } }
            for j in near.sorted() {
                let dx = columns[j].x - columns[i].x, dy = columns[j].y - columns[i].y
                if dx * dx + dy * dy < radius * radius { vectors.append(ColumnPosition(x: dx, y: dy)) }
            }
        }
        guard !vectors.isEmpty else { return [] }
        // One standard deviation over both components, as `X.std()`.
        let n = Double(2 * vectors.count)
        let mean = vectors.reduce(0) { $0 + $1.x + $1.y } / n
        let deviation = (vectors.reduce(0) { $0 + ($1.x - mean) * ($1.x - mean) + ($1.y - mean) * ($1.y - mean) } / n).squareRoot()
        func rounded(_ v: Double) -> Double { (v * 100).rounded(.toNearestOrEven) / 100 }
        let means = try DensityClusters.means(of: vectors, eps: 0.1 * deviation, minimum: 10).map { ColumnPosition(x: rounded($0.x), y: rounded($0.y)) }
        return withoutParallels(means, tolerance: half / 1.5)
    }

    /// Atomap's `_remove_parallel_vectors`: shortest first; duplicates go, then every vector that is a whole multiple (up to 4) of a shorter one, and of
    /// two opposite ones the one whose longer component is negative.
    static func withoutParallels(_ vectors: [ColumnPosition], tolerance: Double) -> [ColumnPosition] {
        func length(_ v: ColumnPosition) -> Double { hypot(v.x, v.y) }
        let order = vectors.indices.sorted { (length(vectors[$0]), $0) < (length(vectors[$1]), $1) }.map { vectors[$0] }
        let sorted = order.indices.filter { i in
            !order[..<i].contains { hypot($0.x - order[i].x, $0.y - order[i].y) < tolerance }
        }.map { order[$0] }
        var removed = Set<ColumnPosition>()
        for (i, v) in sorted.enumerated() {
            for n in -4...4 {
                for w in sorted[(i + 1)...] where hypot(w.x - Double(n) * v.x, w.y - Double(n) * v.y) < tolerance {
                    if abs(length(v) - length(w)) < length(v) / 10 {
                        let vLeads = abs(v.x) >= abs(v.y) ? v.x > w.x : v.y > w.y
                        removed.insert(vLeads ? w : v)
                    } else {
                        removed.insert(w)
                    }
                }
            }
        }
        return sorted.filter { !removed.contains($0) }
    }

    // MARK: the planes

    private static func planes(_ columns: [AtomColumn], _ near: [[Int]], along v: ColumnPosition, within range: Double) -> [[Int]] {
        // A step longer than the search range always leads onwards, so a walk ends.
        guard hypot(v.x, v.y) > range else { return [] }
        /// The neighbour closest to one step (forward 1 or back -1) from a column.
        func next(_ i: Int, _ sign: Double) -> Int? {
            var best: (distance: Double, index: Int)?
            for j in near[i] {
                let d = hypot(columns[j].x - columns[i].x - sign * v.x, columns[j].y - columns[i].y - sign * v.y)
                if d < range, d < best?.distance ?? .infinity { best = (d, j) }
            }
            return best?.index
        }
        var taken = [Bool](repeating: false, count: columns.count)
        var out: [[Int]] = []
        for start in columns.indices where !taken[start] {
            var plane = [start]
            while let j = next(plane.last!, 1) { plane.append(j) }
            var back: [Int] = []
            while let j = next(back.last ?? start, -1) { back.append(j) }
            plane = back.reversed() + plane
            guard plane.count > 1 else { continue }
            for i in plane { taken[i] = true }
            out.append(plane)
        }
        // Atomap sorts by the distance to a point far out along (v.y, -v.x), the nearest first: by the largest component along it.
        let rank = out.map { $0.map { columns[$0].x * v.y - columns[$0].y * v.x }.max()! }
        return out.indices.sorted { (rank[$0], $1) > (rank[$1], $0) }.map { out[$0] }
    }
}

/// The line through a plane's columns, column to column, continued at both ends along the straight line through the last four.
private nonisolated struct PlaneLine {
    let points: [ColumnPosition]
    /// Unit vectors out of the first and the last point.
    let head: ColumnPosition, tail: ColumnPosition

    init(_ points: [ColumnPosition]) {
        self.points = points
        head = Self.outward(Array(points.prefix(4).reversed()))
        tail = Self.outward(Array(points.suffix(4)))
    }

    /// The direction from the first to the last of the points along their regression line (y on x or x on y, whichever runs longer).
    private static func outward(_ p: [ColumnPosition]) -> ColumnPosition {
        let n = Double(p.count)
        let mx = p.reduce(0) { $0 + $1.x } / n, my = p.reduce(0) { $0 + $1.y } / n
        var sxx = 0.0, sxy = 0.0, syy = 0.0
        for q in p { sxx += (q.x - mx) * (q.x - mx); sxy += (q.x - mx) * (q.y - my); syy += (q.y - my) * (q.y - my) }
        let dx = p.last!.x - p.first!.x, dy = p.last!.y - p.first!.y
        var u = abs(dx) > abs(dy) ? ColumnPosition(x: 1, y: sxy / sxx) : ColumnPosition(x: sxy / syy, y: 1)
        let length = hypot(u.x, u.y) * (u.x * dx + u.y * dy < 0 ? -1 : 1)
        u.x /= length; u.y /= length
        return u
    }

    func closest(to p: ColumnPosition) -> ColumnPosition {
        var best = points[0], bestDistance = Double.infinity
        func offer(_ a: ColumnPosition, _ dx: Double, _ dy: Double, limit: Double) {
            let along = ((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy)
            let t = along > 0 ? min(along, limit) : 0       // 0 as well when two columns coincide and `along` is NaN
            let q = ColumnPosition(x: a.x + t * dx, y: a.y + t * dy)
            let d = hypot(q.x - p.x, q.y - p.y)
            if d < bestDistance { best = q; bestDistance = d }
        }
        for (a, b) in zip(points, points.dropFirst()) { offer(a, b.x - a.x, b.y - a.y, limit: 1) }
        offer(points[0], head.x, head.y, limit: .infinity)
        offer(points[points.count - 1], tail.x, tail.y, limit: .infinity)
        return best
    }
}
