//
//  ColumnTests.swift (ImagoColumnsTests)
//  The columns against planted truth, and what the module refuses.
//

import Foundation
@testable import ImagoColumns
import ImagoCore
import ImagoKitTestSupport
import Testing

/// Columns drawn as Gaussians on a flat background.
private func drawn(_ columns: [AtomColumn], width: Int, height: Int, background: Float = 0) throws -> Micrograph {
    let image = try ColumnModel.image(of: columns, width: width, height: height, reach: 8)
    return try Micrograph(width: width, height: height, pixels: image.pixels.map { $0 + background })
}

/// A lattice of `rows` x `columns` steps from (30, 30), each position passed through `move`.
private func lattice(_ rows: Int, _ columns: Int, step: Double = 20, sigma: Double = 3,
                     _ move: (ColumnPosition) -> ColumnPosition = { $0 }) -> [AtomColumn] {
    (0..<rows).flatMap { r in
        (0..<columns).map { c in
            let p = move(ColumnPosition(x: 30 + Double(c) * step, y: 30 + Double(r) * step))
            return AtomColumn(x: p.x, y: p.y, sigmaX: sigma, sigmaY: sigma, rotation: 0, volume: 1000)
        }
    }
}

@Suite struct ColumnTests {
    /// Atomap's own accuracy test (test_fitting_accuracy.py: 700 x 700, sigma 10), with its tolerances for the centre of mass (1e-4 pixel) and the
    /// Gaussian's widths (0.1 %). Atomap holds the fitted position to 1e-7 in 64 bit; the image has 32 bit here, so 1e-5.
    @Test func recoversDrawnColumns() throws {
        let truth = stride(from: 100, to: 700, by: 100).flatMap { y in
            stride(from: 100, to: 700, by: 100).map { AtomColumn(x: Double($0), y: Double(y), sigmaX: 10, sigmaY: 10, volume: 1000) }
        }
        let image = try drawn(truth, width: 700, height: 700)
        let moved = truth.enumerated().map { AtomColumn(x: $1.x + Double($0 % 5) - 2, y: $1.y + Double($0 % 3) - 1) }
        let neighbours = try ColumnNeighbours(of: moved)
        var centred = moved
        for _ in 0..<4 { centred = try ColumnRefinement.centreOfMass(centred, neighbours: neighbours, in: image) }
        #expect(farthest(centred, truth.map(\.x), truth.map(\.y)) <= 1e-4)
        let fitted = try ColumnRefinement.gaussian(moved, neighbours: neighbours, in: image)
        #expect(farthest(fitted, truth.map(\.x), truth.map(\.y)) <= 1e-5)
        #expect(fitted.allSatisfy { abs($0.sigmaX / 10 - 1) <= 1e-3 && abs($0.sigmaY / 10 - 1) <= 1e-3 && $0.origin == .gaussian })
    }

    /// Width, axis and volume of a slanted column, with the angle as the image is seen: counter-clockwise, row 0 on top.
    @Test func measuresASlantedColumn() throws {
        let column = AtomColumn(x: 40.3, y: 38.6, sigmaX: 5, sigmaY: 3, rotation: 0.6, volume: 500)
        let image = try drawn([column], width: 80, height: 80)
        let start = [AtomColumn(x: 41, y: 38)]
        let fit = try #require(try ColumnRefinement.gaussian(start, neighbours: ColumnNeighbours(of: start), in: image, mask: .radius(25)).first)
        #expect(hypot(fit.x - 40.3, fit.y - 38.6) < 1e-4)
        #expect(abs(fit.majorSigma - 5) < 1e-3 && abs(fit.minorSigma - 3) < 1e-3 && abs(fit.volume - 500) < 0.1)
        #expect(abs(fit.majorAxisAngle - 0.6) < 1e-4)
        #expect(abs(fit.ellipticity - 5.0 / 3) < 1e-3)
        // Along the long axis, up and to the right, the column is brighter than across it.
        func at(_ angle: Double) -> Float {
            image.pixels[Int((38.6 - 6 * sin(angle)).rounded()) * 80 + Int((40.3 + 6 * cos(angle)).rounded())]
        }
        #expect(at(0.6) > 2 * at(0.6 + .pi / 2))
    }

    /// The background of the circle is no part of the column, and what is left after subtraction is that background: within 5 % of the columns'
    /// height of 17.7, because at the circle's edge, where the background is read, a column still has 3 % of its height.
    @Test func subtractsTheColumns() throws {
        let truth = lattice(5, 6), image = try drawn(truth, width: 160, height: 140, background: 50)
        let fitted = try ColumnRefinement.refined(ColumnFinder.find(in: image, separation: 8, relativeThreshold: 0.5), in: image)
        #expect(fitted.count == 30)
        let left = try ColumnModel.subtracting(fitted, from: image)
        #expect(left.pixels.allSatisfy { abs($0 - 50) < 0.05 * 17.7 })
        #expect(image.pixels.max()! > 60)
    }

    @Test func findsNothingOnAFlatImage() throws {
        let flat = try Micrograph(width: 30, height: 20, pixels: [Float](repeating: 7, count: 600))
        #expect(try ColumnFinder.find(in: flat, separations: 1...4).map(\.count) == [0, 0, 0, 0])
        #expect(try ColumnFinder.find(in: flat, separation: 1000).isEmpty)
    }

    // MARK: lattice

    @Test func readsASquareLattice() throws {
        let columns = lattice(6, 8)
        let directions = try ColumnPlanes.directions(of: columns)
        #expect(directions[0].length == 20 && directions[1].length == 20)
        let right = try #require(directions.first { $0.vector.y == 0 }), down = try #require(directions.first { $0.vector.x == 0 })
        #expect(right.planes.count == 6 && right.planes.allSatisfy { $0.count == 8 })
        #expect(down.planes.count == 8 && down.planes.allSatisfy { $0.count == 6 })
        #expect(try ColumnPlanes.columnDistances(columns, along: right).allSatisfy { $0.distance == 20 })
        #expect(try ColumnPlanes.columnDistances(columns, along: right).count == 6 * 7)
        let apart = try ColumnPlanes.planeDistances(columns, along: right)
        #expect(apart.count == 5 * 8 && apart.allSatisfy { abs($0.distance - 20) < 1e-12 })
        #expect(try ColumnPlanes.positionsBetween(columns, along: right).allSatisfy { ($0.x - 40).truncatingRemainder(dividingBy: 20) == 0 })
        #expect(throws: ColumnError.noLattice) { try ColumnPlanes.directions(of: Array(columns.prefix(2))) }
        #expect(throws: ColumnError.parameter("direction")) { try ColumnPlanes.columnDistances(Array(columns.prefix(4)), along: right) }
    }

    /// The exact lattice of a simulated image: Atomap 0.4.2 finds these four directions, with 30, 30, 57 and 57 planes. Farther columns are equally
    /// far in groups of eight, of which 14 neighbours hold two.
    @Test func readsAnExactLattice() throws {
        let columns = (0..<900).map { AtomColumn(x: 20 + 20 * Double($0 % 30), y: 20 + 20 * Double($0 / 30)) }
        let directions = try ColumnPlanes.directions(of: columns)
        #expect(directions.map(\.planes.count) == [30, 30, 57, 57])
        #expect(directions.map { abs($0.vector.x) + abs($0.vector.y) } == [20, 20, 40, 40])
        for d in directions {
            let members: [Int] = d.planes.flatMap(\.self)
            #expect(Set(members).count == members.count)
        }
    }

    /// Two planes that share columns: their common step counts once.
    @Test func countsASharedStepOnce() throws {
        let columns = lattice(2, 3)
        let across = ColumnDirection(vector: .init(x: 20, y: 0), planes: [[0, 1, 2], [0, 1], [3, 4, 5]])
        let down = ColumnDirection(vector: .init(x: 0, y: 20), planes: [[0, 3], [1, 4], [2, 5]])
        let values = try ColumnStrain.values(columns, a: across, b: down, reference: .init(a: .init(x: 20, y: 0), b: .init(x: 0, y: 20)))
        #expect(values.map(\.neighbours) == [2, 3, 2, 2, 3, 2])
        var moved = columns
        moved[1].x += 1
        // The shared step 0 to 1 is 21 long and the step 1 to 2 is 19: once each, the mean is 20.
        #expect(try ColumnStrain.Reference(moved, a: across, b: down).a.x == 20)
    }

    /// A lattice turned counter-clockwise as the image is seen has a negative rotation, as in `GeometricPhaseAnalysis`.
    @Test func turnsClockwise() throws {
        let angle = Double.pi / 180
        let turned = lattice(6, 6) { ColumnPosition(x: $0.x * cos(angle) + $0.y * sin(angle), y: $0.y * cos(angle) - $0.x * sin(angle)) }
        let directions = try ColumnPlanes.directions(of: turned)
        func upright(_ d: ColumnDirection) -> ColumnPosition { .init(x: (d.vector.x / 20).rounded() * 20, y: (d.vector.y / 20).rounded() * 20) }
        let values = try ColumnStrain.values(turned, a: directions[0], b: directions[1],
                                             reference: .init(a: upright(directions[0]), b: upright(directions[1])))
        #expect(values.count == 36 && values.allSatisfy { abs($0.rotation + sin(angle)) < 1e-9 })
    }

    /// A strained and turned half against its unstrained half, from the image: the planted deformation comes back.
    @Test func measuresPlantedStrain() throws {
        // x' = x + 0.02 (x - 210) + 0.005 (y - 30), y' = y - 0.01 (y - 30) + 0.015 (x - 210) to the right of x = 210.
        let truth = lattice(9, 20) { p in
            guard p.x > 210 else { return p }
            let x = p.x - 210, y = p.y - 30
            return ColumnPosition(x: p.x + 0.02 * x + 0.005 * y, y: p.y - 0.01 * y + 0.015 * x)
        }
        let image = try drawn(truth, width: 450, height: 240, background: 10)
        let columns = try ColumnRefinement.refined(ColumnFinder.find(in: image, separation: 8, relativeThreshold: 0.5), in: image)
        #expect(columns.count == 180)
        let directions = try ColumnPlanes.directions(of: columns)
        let a = directions[0], b = directions[1]
        let reference = try ColumnStrain.Reference(columns, a: a, b: b) { $0.x < 215 }
        #expect(abs(max(abs(reference.a.x), abs(reference.b.x)) - 20) < 1e-3)
        let values = try ColumnStrain.values(columns, a: a, b: b, reference: reference)
        #expect(values.count == 180)
        for v in values {
            let x = columns[v.column].x
            if x < 200 {
                #expect([v.distortionRR, v.distortionRC, v.distortionCR, v.distortionCC].allSatisfy { abs($0) < 1e-4 })
            } else if x > 240 {
                #expect(abs(v.strainCC - 0.02) < 1e-4 && abs(v.strainRR + 0.01) < 1e-4)
                #expect(abs(v.strainRC - (0.015 + 0.005) / 2) < 1e-4 && abs(v.rotation - (0.015 - 0.005) / 2) < 1e-4)
                #expect(abs(v.strain(along: 0) - 0.02) < 1e-4 && abs(v.strain(along: .pi / 2) + 0.01) < 1e-4)
                // Up and to the right the shear counts against: x' grows with y, which runs down.
                #expect(abs(v.strain(along: .pi / 4) - (0.005 - 0.01)) < 1e-4)
            }
        }
        #expect(throws: ColumnError.parameter("reference")) { try ColumnStrain.Reference(a: .init(x: 5, y: 0), b: .init(x: 10, y: 0)) }
        #expect(throws: ColumnError.parameter("reference")) { try ColumnStrain.Reference(columns, a: a, b: b) { _ in false } }
    }

    /// B columns a little off the middle of their cells; a cell without its column gives nothing.
    @Test func measuresShiftsInTheCell() throws {
        let a = lattice(6, 7)
        var b = lattice(5, 6) { ColumnPosition(x: $0.x + 10 + 0.4, y: $0.y + 10 - 0.7) }
        b.remove(at: 8)
        let directions = try ColumnPlanes.directions(of: a)
        let shifts = try ColumnStrain.shifts(of: b, in: a, a: directions[0], b: directions[1])
        #expect(shifts.count == 29 && Set(shifts.map(\.column)).count == 29)
        #expect(shifts.allSatisfy { abs($0.dx - 0.4) < 1e-9 && abs($0.dy + 0.7) < 1e-9 })
    }

    /// DBSCAN: two dense groups and loose points, which belong to none.
    @Test func clustersByDensity() throws {
        let points = [(0.0, 0.0), (0.1, 0), (0, 0.1), (5, 5), (5.1, 5), (5, 5.1), (20, 20), (-9, 4)].map { ColumnPosition(x: $0.0, y: $0.1) }
        let means = try DensityClusters.means(of: points, eps: 0.2, minimum: 3)
        #expect(means.count == 2)
        #expect(hypot(means[0].x - 0.1 / 3, means[0].y - 0.1 / 3) < 1e-12 && hypot(means[1].x - 15.1 / 3, means[1].y - 15.1 / 3) < 1e-12)
    }

    // MARK: edges, refusals, cancellation

    @Test func staysAliveAtTheEdge() throws {
        let image = try drawn(lattice(4, 4), width: 120, height: 120, background: 1)
        // On, beyond and far beyond the edge, two at one place, and a circle without a pixel.
        let odd = [(0.0, 0.0), (119, 119), (-0.4, 60), (-30, 50), (1e8, 5), (50, 50), (50, 50), (3, 118.6)].map { AtomColumn(x: $0.0, y: $0.1) }
        for mask in [ColumnMask.neighbourFraction(0.4), .radius(0.2), .radius(3), .radius(30)] {
            let neighbours = try ColumnNeighbours(of: Array(odd[..<4]) + Array(odd[5...]))
            let columns = Array(odd[..<4]) + Array(odd[5...])
            for result in [try ColumnRefinement.centreOfMass(columns, neighbours: neighbours, in: image, mask: mask),
                           try ColumnRefinement.gaussian(columns, neighbours: neighbours, in: image, mask: mask)] {
                #expect(result.count == columns.count && result.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.volume.isFinite })
            }
        }
        #expect(throws: ColumnError.circleTooLarge(0)) { try ColumnRefinement.refined([odd[4], odd[0]], in: image) }
        #expect(try ColumnModel.image(of: odd, width: 10, height: 10).pixels.allSatisfy(\.isFinite))
    }

    @Test func refusesWhatItCannotUse() throws {
        let image = try drawn(lattice(3, 3), width: 100, height: 100, background: 1), columns = lattice(3, 3)
        let near = try ColumnNeighbours(of: columns)
        var broken = image.pixels
        broken[5000] = .nan
        let nan = try Micrograph(width: 100, height: 100, pixels: broken)
        #expect(throws: ColumnError.nonFinitePixel) { try ColumnFinder.find(in: nan, separation: 5) }
        #expect(throws: ColumnError.nonFinitePixel) { try ColumnRefinement.refined(columns, in: nan) }
        #expect(throws: ColumnError.nonPositivePixel) { try ColumnFinder.reciprocal(of: Micrograph(width: 2, height: 1, pixels: [0, 1])) }
        #expect(throws: ColumnError.parameter("separation")) { try ColumnFinder.find(in: image, separation: 0) }
        #expect(throws: ColumnError.parameter("relativeThreshold")) { try ColumnFinder.find(in: image, separation: 5, relativeThreshold: .nan) }
        #expect(throws: ColumnError.parameter("blur")) { try ColumnFinder.subtractingBackground(of: image, blur: 0) }
        #expect(throws: ColumnError.parameter("neighbourFraction")) {
            try ColumnRefinement.gaussian(columns, neighbours: near, in: image, mask: .neighbourFraction(1.2))
        }
        #expect(throws: ColumnError.parameter("radius")) { try ColumnRefinement.gaussian(columns, neighbours: near, in: image, mask: .radius(.infinity)) }
        #expect(throws: ColumnError.parameter("neighbours")) { try ColumnRefinement.gaussian(Array(columns.prefix(4)), neighbours: near, in: image) }
        #expect(throws: ColumnError.parameter("groups")) { try ColumnRefinement.gaussian(columns, groups: [[0, 1], [1, 2]], neighbours: near, in: image) }
        #expect(throws: ColumnError.parameter("groups")) { try ColumnRefinement.gaussian(columns, groups: [[9]], neighbours: near, in: image) }
        #expect(throws: ColumnError.noNeighbour(0)) { try ColumnRefinement.refined([columns[0]], in: image) }
        #expect(throws: ColumnError.invalidColumn(1)) { try ColumnNeighbours(of: [columns[0], AtomColumn(x: .nan, y: 0)]) }
        #expect(throws: ColumnError.invalidColumn(0)) { try ColumnModel.image(of: [AtomColumn(x: 1, y: 1, sigmaX: 0)], width: 5, height: 5) }
        #expect(throws: ColumnError.invalidColumn(0)) { try ColumnModel.image(of: [AtomColumn(x: 1, y: 1, sigmaX: 1e-200)], width: 5, height: 5) }
        #expect(throws: ColumnError.parameter("size")) { try ColumnModel.image(of: columns, width: .max, height: 2) }
        #expect(throws: ColumnError.parameter("size")) { try ColumnModel.image(of: columns, width: 1 << 61, height: 1) }
        #expect(throws: ColumnError.invalidColumn(0)) { try ColumnModel.image(of: [AtomColumn(x: 1, y: 1, volume: 1e40)], width: 5, height: 5) }
        let far = [AtomColumn(x: 0, y: 0), AtomColumn(x: 1e200, y: 1e200), AtomColumn(x: 3, y: 5)]
        #expect(throws: ColumnError.invalidColumn(1)) { try ColumnPlanes.directions(of: far) }
        #expect(throws: ColumnError.noLattice) { try ColumnPlanes.directions(of: [AtomColumn](repeating: columns[0], count: 40)) }
        let larger = lattice(6, 6), directions = try ColumnPlanes.directions(of: larger)
        #expect(throws: ColumnError.invalidColumn(1)) { try ColumnStrain.shifts(of: far, in: larger, a: directions[0], b: directions[1]) }
        // Two columns fitted at once across a large image.
        let wide = try Micrograph(width: 1000, height: 1000, pixels: [Float](repeating: 1, count: 1_000_000))
        let corners = [AtomColumn(x: 10, y: 10), AtomColumn(x: 990, y: 990)]
        #expect(throws: ColumnError.groupTooLarge(0)) {
            try ColumnRefinement.gaussian(corners, groups: [[0, 1]], neighbours: ColumnNeighbours(of: corners), in: wide, mask: .radius(5))
        }
        #expect(throws: ColumnError.circleTooLarge(1)) {
            try ColumnRefinement.gaussian(corners, groups: [[1, 0]], neighbours: ColumnNeighbours(of: corners), in: wide)
        }
        #expect(throws: ColumnError.parameter("reach")) { try ColumnModel.image(of: columns, width: 5, height: 5, reach: .infinity) }
        #expect(throws: ColumnError.parameter("tolerance")) { try ColumnPlanes.directions(of: columns, tolerance: 0) }
    }

    /// The columns not named by a group stay as they are.
    @Test func leavesUngroupedColumns() throws {
        let columns = lattice(3, 3), image = try drawn(columns, width: 100, height: 100, background: 1)
        let start = columns.map { AtomColumn(x: $0.x + 0.5, y: $0.y) }
        let out = try ColumnRefinement.gaussian(start, groups: [[4]], neighbours: ColumnNeighbours(of: start), in: image)
        #expect(out[4].origin == .gaussian && hypot(out[4].x - columns[4].x, out[4].y - columns[4].y) < 1e-3)
        #expect(out.indices.allSatisfy { $0 == 4 || out[$0] == start[$0] })
    }

    @Test func stopsWhenCancelled() async throws {
        let columns = lattice(6, 8), image = try drawn(columns, width: 200, height: 160, background: 1)
        let near = try ColumnNeighbours(of: columns)
        #expect(await throwsCancellation { try ColumnFinder.find(in: image, separation: 5) })
        #expect(await throwsCancellation { try ColumnRefinement.gaussian(columns, neighbours: near, in: image) })
        #expect(await throwsCancellation { try ColumnPlanes.directions(of: columns) })
        #expect(await throwsCancellation { try ColumnModel.subtracting(columns, from: image) })
    }
}
