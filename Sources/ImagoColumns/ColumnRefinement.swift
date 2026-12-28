// SPDX-License-Identifier: GPL-3.0-only
//
//  ColumnRefinement.swift (ImagoColumns)
//  Sub-pixel positions of the atom columns the way Atomap 0.4.2 refines them (M. Nord et al., Adv. Struct. Chem. Imaging 3 (2017) 9): the
//  centre of mass of the pixels in a circle around the column, then a 2D elliptical Gaussian fitted to the pixels of a circle.
//
//  The steps are Atomap's (`Atom_Position._get_center_position_com`, `fit_atom_positions_gaussian`), with what follows from them:
//  - the circle's radius is a fraction of the distance to the nearest neighbour, whose position is the refined one when it came
//    earlier in the list, because Atomap refines the columns one after the other;
//  - the fit runs over the square around the circle, with zeros outside the circle;
//  - its background is no parameter: the median of the lowest 3 % of the circle's pixels is subtracted and what falls below 0 is set to 0;
//  - a fit is rejected when the centre leaves the circle, the volume is negative or one width is over 4 times the other. It is then tried
//    again, up to 10 times in all, on the pixels with their background taken off once more; the circle shrinks to 0.95 of its radius for the
//    second try and stays there, and a radius given in pixels does not shrink. After the tenth the centre of mass is taken.
//
//  Atomap ignores its own `rotation_enabled=False` and `centre_free=False`, so there is no such choice here.
//

import Foundation
import ImagoCore

/// How far around a column its pixels count.
public nonisolated enum ColumnMask: Sendable, Equatable {
    /// This fraction of the distance to the nearest neighbour (Atomap's `percent_to_nn`).
    case neighbourFraction(Double)
    /// A radius in pixels (Atomap's `mask_radius`).
    case radius(Double)

    fileprivate func validate() throws {
        switch self {
        case .neighbourFraction(let v): guard v.isFinite, v > 0, v <= 1 else { throw ColumnError.parameter("neighbourFraction") }
        case .radius(let v): guard v.isFinite, v > 0, v <= ColumnRefinement.largestRadius else { throw ColumnError.parameter("radius") }
        }
    }
}

public nonisolated enum ColumnRefinement {
    /// The widest circle in pixels: a fit holds seven numbers for every pixel of the square around it, on every core at once.
    public static let largestRadius = 256.0
    /// The most numbers one fit holds: the pixels of the rectangle around its circles, times six for every column in it.
    static let largestFit = 8_000_000

    /// Atomap's usual course in one call: the neighbours, the centre of mass, then the Gaussian fit, with its default masks.
    public static func refined(_ columns: [AtomColumn], in image: Micrograph) throws -> [AtomColumn] {
        let neighbours = try ColumnNeighbours(of: columns)
        let centred = try centreOfMass(columns, neighbours: neighbours, in: image)
        return try gaussian(centred, neighbours: neighbours, in: image)
    }

    /// Moves each column to the centre of mass of the pixels in its circle (`refine_atom_positions_using_center_of_mass`).
    ///
    /// The image must have no negative pixels to mean anything, so an image that has some is raised until its smallest is 0
    /// (Atomap's `fix_negative_values=True`; Atomap without it only warns). A column whose circle holds no intensity stays where it is.
    public static func centreOfMass(_ columns: [AtomColumn], neighbours: ColumnNeighbours, in image: Micrograph,
                                    mask: ColumnMask = .neighbourFraction(0.25)) throws -> [AtomColumn] {
        let source = try Source(image)
        return try refine(columns, groups: nil, neighbours: neighbours, mask: mask) { members, radii, _ in
            zip(members, radii).map { column, radius in
                var out = column
                (out.x, out.y) = source.centreOfMass(x: column.x, y: column.y, radius: radius)
                out.origin = .centreOfMass
                return out
            }
        }
    }

    /// Fits a 2D Gaussian to each column (`refine_atom_positions_using_2d_gaussian`). A column that was fitted before, or
    /// was given a volume other than the default 1, starts from its Gaussian. Negative pixels are handled as in `centreOfMass`.
    ///
    /// `groups` fits several columns at once, the two of a dumbbell for example (`Dumbbell_Lattice.refine_position_gaussian`): lists of
    /// indices in which each column appears at most once; a column in none stays as it is. The first column's circle serves the whole group,
    /// and a group is accepted or rejected as one. A group whose columns lie so far apart, or are so many, that its fit would not fit into
    /// memory many times over is refused (`ColumnError.groupTooLarge`). Without `groups` every column is fitted alone.
    public static func gaussian(_ columns: [AtomColumn], groups: [[Int]]? = nil, neighbours: ColumnNeighbours, in image: Micrograph,
                                mask: ColumnMask = .neighbourFraction(0.4)) throws -> [AtomColumn] {
        let source = try Source(image)
        return try refine(columns, groups: groups, neighbours: neighbours, mask: mask) { members, radii, solver in
            let shrinks: Bool
            if case .neighbourFraction = mask { shrinks = true } else { shrinks = false }
            return source.fitted(members, radii: radii, circleShrinks: shrinks, solver)
        }
    }

    // MARK: the order of the work

    /// Runs `body` for every group with the group's columns and the radius of each one's circle, on every core, with the result
    /// the one-after-the-other order gives: a group waits only for the earlier groups that hold a neighbour of its columns.
    private static func refine(_ columns: [AtomColumn], groups: [[Int]]?, neighbours: ColumnNeighbours, mask: ColumnMask,
                               _ body: @escaping @Sendable ([AtomColumn], [Double], LevenbergMarquardt) -> [AtomColumn]) throws -> [AtomColumn] {
        try mask.validate()
        guard neighbours.count == columns.count else { throw ColumnError.parameter("neighbours") }
        for (i, c) in columns.enumerated() {
            guard c.x.isFinite, c.y.isFinite, abs(c.x) < 1e9, abs(c.y) < 1e9, c.sigmaX.isFinite, c.sigmaX > 0, c.sigmaY.isFinite, c.sigmaY > 0,
                  c.rotation.isFinite, c.volume.isFinite else { throw ColumnError.invalidColumn(i) }
        }
        let groups = groups ?? columns.indices.map { [$0] }
        var groupOf = [Int](repeating: Int.max, count: columns.count)      // Int.max: in no group, so never moved
        for (g, members) in groups.enumerated() {
            guard !members.isEmpty else { throw ColumnError.parameter("groups") }
            for i in members {
                guard columns.indices.contains(i), groupOf[i] == Int.max else { throw ColumnError.parameter("groups") }
                groupOf[i] = g
            }
        }
        // Groups of one level need nothing from each other.
        var level = [Int](repeating: 0, count: groups.count)
        if case .neighbourFraction = mask {
            for (g, members) in groups.enumerated() {
                for i in members {
                    if neighbours.of(i).isEmpty { throw ColumnError.noNeighbour(i) }
                    for j in neighbours.of(i) where groupOf[j] < g { level[g] = max(level[g], level[groupOf[j]] + 1) }
                }
            }
        }
        var levels = [[Int]](repeating: [], count: (level.max() ?? -1) + 1)
        for (g, l) in level.enumerated() { levels[l].append(g) }

        var after = columns
        for members in levels {
            // Chunks small enough that a cancelled call stops soon.
            for start in stride(from: 0, to: members.count, by: 512) {
                try Task.checkCancellation()
                let chunk = Array(members[start..<min(members.count, start + 512)])
                let done = inParallel(chunk) { [after, groupOf] g, solver in
                    let own = groups[g].map { columns[$0] }
                    let radii: [Double] = groups[g].map { i in
                        switch mask {
                        case .radius(let r): return r
                        case .neighbourFraction(let fraction):
                            let nearest = neighbours.of(i).map { j in
                                let other = groupOf[j] < g ? after[j] : columns[j]
                                return hypot(columns[i].x - other.x, columns[i].y - other.y)
                            }.min()!
                            return nearest * fraction
                        }
                    }
                    // Nothing back: the circle, which is the first column's, is too wide. No columns back: the group is too large.
                    return radii[0] <= largestRadius ? body(own, radii, solver) : nil
                }
                for (g, result) in zip(chunk, done) {
                    guard let result else { throw ColumnError.circleTooLarge(groups[g][0]) }
                    if result.isEmpty { throw ColumnError.groupTooLarge(g) }
                    for (i, column) in zip(groups[g], result) { after[i] = column }
                }
            }
        }
        return after
    }

    private static func inParallel(_ groups: [Int],
                                   _ body: @Sendable (Int, LevenbergMarquardt) -> [AtomColumn]?) -> [[AtomColumn]?] {
        let workers = min(ProcessInfo.processInfo.activeProcessorCount, (groups.count + 7) / 8)
        guard workers > 1 else {
            let solver = LevenbergMarquardt()
            return groups.map { body($0, solver) }
        }
        var out = [[AtomColumn]?](repeating: nil, count: groups.count)
        out.withUnsafeMutableBufferPointer { buffer in
            // Each index is written by one worker only, and concurrentPerform returns when every worker has.
            nonisolated(unsafe) let slots = buffer
            withoutActuallyEscaping(body) { work in
                DispatchQueue.concurrentPerform(iterations: workers) { worker in
                    let solver = LevenbergMarquardt()
                    for k in stride(from: worker, to: groups.count, by: workers) { slots[k] = work(groups[k], solver) }
                }
            }
        }
        return out
    }
}

/// The image as the refinement reads it: no negative pixel.
private nonisolated struct Source: Sendable {
    let width: Int, height: Int
    let pixels: [Float]
    /// Added to every pixel.
    let raise: Double

    init(_ image: Micrograph) throws {
        let (low, _) = try image.finiteRange()
        width = image.width; height = image.height; pixels = image.pixels
        raise = low < 0 ? -Double(low) : 0
    }

    // MARK: centre of mass

    func centreOfMass(x: Double, y: Double, radius: Double) -> (Double, Double) {
        let cx = Int(x.rounded(.toNearestOrEven)), cy = Int(y.rounded(.toNearestOrEven)), reach = Int(radius.rounded(.up))
        var sum = 0.0, sumX = 0.0, sumY = 0.0
        for row in max(0, cy - reach)..<max(0, cy - reach, min(height, cy + reach + 1)) {
            for column in max(0, cx - reach)..<max(0, cx - reach, min(width, cx + reach + 1)) {
                let dx = Double(column - cx), dy = Double(row - cy)
                guard dx * dx + dy * dy <= radius * radius else { continue }
                let v = Double(pixels[row * width + column]) + raise
                sum += v; sumX += v * dx; sumY += v * dy
            }
        }
        return sum > 0 ? (Double(cx) + sumX / sum, Double(cy) + sumY / sum) : (x, y)
    }

    // MARK: Gaussian fit

    func fitted(_ columns: [AtomColumn], radii given: [Double], circleShrinks: Bool, _ solver: LevenbergMarquardt) -> [AtomColumn] {
        // The first column's radius serves the whole group.
        var radius = given[0]
        func rounded(_ v: Double) -> Int { Int(v.rounded(.toNearestOrEven)) }
        let x0 = max(0, rounded(columns.map(\.x).min()! - radius)), x1 = min(width, rounded(columns.map(\.x).max()! + radius) + 1)
        let y0 = max(0, rounded(columns.map(\.y).min()! - radius)), y1 = min(height, rounded(columns.map(\.y).max()! + radius) + 1)
        let w = x1 - x0, h = y1 - y0
        guard max(w, 0) * max(h, 0) <= ColumnRefinement.largestFit / (6 * columns.count) else { return [] }
        if w > 0, h > 0, w * h >= 6 * columns.count {
            var data = [Double](repeating: 0, count: w * h)
            for r in 0..<h { for c in 0..<w { data[r * w + c] = Double(pixels[(r + y0) * width + c + x0]) + raise } }
            for attempt in 0..<10 {
                if attempt == 1, circleShrinks { radius *= 0.95 }
                let inside = circles(columns, radius: radius, x0: x0, y0: y0, w: w, h: h)
                guard inside.contains(true) else { break }
                removeBackground(&data, inside)
                if let fit = fit(columns, data, inside, x0: x0, y0: y0, w: w, h: h, solver) { return fit }
            }
        }
        return zip(columns, given).map { column, radius in
            var out = column
            (out.x, out.y) = centreOfMass(x: column.x, y: column.y, radius: radius * pow(0.95, 9))
            out.volume = 0
            out.origin = .failedFit
            return out
        }
    }

    private func circles(_ columns: [AtomColumn], radius: Double, x0: Int, y0: Int, w: Int, h: Int) -> [Bool] {
        var inside = [Bool](repeating: false, count: w * h)
        for column in columns {
            for r in 0..<h {
                for c in 0..<w {
                    let dx = Double(c) - (column.x - Double(x0)), dy = Double(r) - (column.y - Double(y0))
                    if dx * dx + dy * dy <= radius * radius { inside[r * w + c] = true }
                }
            }
        }
        return inside
    }

    private func removeBackground(_ data: inout [Double], _ inside: [Bool]) {
        let values = zip(data, inside).filter(\.1).map(\.0).sorted()
        let background = median(values.prefix(max(1, Int(0.03 * Double(values.count)))))
        for i in data.indices { data[i] = inside[i] ? max(0, data[i] - background) : 0 }
    }

    private func median(_ sorted: ArraySlice<Double>) -> Double {
        let middle = sorted.startIndex + sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
    }

    /// One fit of all the columns to the prepared pixels; nil when it is rejected.
    private func fit(_ columns: [AtomColumn], _ data: [Double], _ inside: [Bool], x0: Int, y0: Int, w: Int, h: Int,
                     _ solver: LevenbergMarquardt) -> [AtomColumn]? {
        let high = median(data.sorted().suffix(max(1, Int(0.03 * Double(data.count)))))
        var p: [Double] = []
        for c in columns {
            let known = c.volume > 0 && (c.origin == .gaussian || c.volume != 1)
            p += [known ? c.volume : 10 * high, c.sigmaX, c.sigmaY, c.x - Double(x0), c.y - Double(y0), c.rotation]
        }
        solver.minimise(&p, residuals: w * h) { p, residuals, jacobian in
            Self.model(p, minus: data, w: w, h: h, residuals, jacobian)
        }
        var out: [AtomColumn] = []
        for (k, column) in columns.enumerated() {
            let q = p[(6 * k)..<(6 * k + 6)].map(\.self)
            guard q.allSatisfy(\.isFinite) else { return nil }
            // Atomap takes the pixel nearest to the centre, refuses the first row and column of the square, and asks the circle.
            guard q[3] >= 0, q[3] <= Double(w - 1), q[4] >= 0, q[4] <= Double(h - 1) else { return nil }
            let cx = Int(q[3].rounded()), cy = Int(q[4].rounded())
            guard cx > 0, cy > 0, inside[cy * w + cx], q[0] >= 0 else { return nil }
            let sx = abs(q[1]), sy = abs(q[2])
            guard sx > 0, sy > 0, max(sx, sy) <= 4 * min(sx, sy) else { return nil }
            var fitted = column
            fitted.volume = q[0]
            fitted.sigmaX = sx; fitted.sigmaY = sy
            fitted.x = q[3] + Double(x0); fitted.y = q[4] + Double(y0)
            let turn = q[5].truncatingRemainder(dividingBy: .pi)
            fitted.rotation = turn < 0 ? turn + .pi : turn
            // Nothing above the background: Atomap keeps such a "fit", with volume 0.
            fitted.origin = q[0] > 0 ? .gaussian : .failedFit
            out.append(fitted)
        }
        return out
    }

    /// The sum of the Gaussians less the data and, when asked, its derivatives. Six parameters per Gaussian: volume, the two widths,
    /// x, y, rotation.
    private static func model(_ p: [Double], minus data: [Double], w: Int, h: Int, _ residuals: UnsafeMutableBufferPointer<Double>,
                              _ jacobian: UnsafeMutableBufferPointer<Double>?) {
        let m = w * h
        if jacobian == nil { for i in 0..<m { residuals[i] = -data[i] } }
        for k in 0..<(p.count / 6) {
            let volume = p[6 * k], sx = p[6 * k + 1], sy = p[6 * k + 2], x = p[6 * k + 3], y = p[6 * k + 4]
            let cosine = cos(p[6 * k + 5]), sine = sin(p[6 * k + 5])
            let scale = 1 / (2 * .pi * sx * sy), ax = 1 / (sx * sx), ay = 1 / (sy * sy)
            let column = 6 * k * m
            for r in 0..<h {
                let dy = Double(r) - y
                for c in 0..<w {
                    let dx = Double(c) - x, i = r * w + c
                    let u = cosine * dx - sine * dy, v = sine * dx + cosine * dy
                    let e = scale * exp(-0.5 * (u * u * ax + v * v * ay)), g = volume * e
                    guard let jacobian else { residuals[i] += g; continue }
                    jacobian[column + i] = e
                    jacobian[column + m + i] = g * (u * u * ax - 1) / sx
                    jacobian[column + 2 * m + i] = g * (v * v * ay - 1) / sy
                    jacobian[column + 3 * m + i] = g * (u * cosine * ax + v * sine * ay)
                    jacobian[column + 4 * m + i] = g * (v * cosine * ay - u * sine * ax)
                    jacobian[column + 5 * m + i] = g * u * v * (ax - ay)
                }
            }
        }
    }
}
