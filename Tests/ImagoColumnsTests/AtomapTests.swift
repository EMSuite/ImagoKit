//
//  AtomapTests.swift (ImagoColumnsTests)
//  The columns against Atomap 0.4.2, run as its tutorial runs it, on crops of its public images and on made-up ones
//  (tools/columns/pins.py). Found columns, their order, the centres of mass and the planes are the same; a fitted position is held to
//  1e-4 pixel, because both solvers stop at a relative change of 1.5e-8 of the squares (the largest difference seen is in docs/parity.md).
//

import Foundation
import ImagoColumns
import ImagoCore
import Testing

@Suite struct AtomapTests {
    private struct Direction: Decodable { let vector: [Double], planes: [[Int]], between: Positions, planeDistances: [Double] }
    private struct SrTiO3: Decodable {
        let image: ImagePin, separation: Int, counts: [Int], levelled: Positions
        let start: Positions, centred: Positions, fitted: FittedPins, directions: [Direction]
    }

    /// Finding, on a public dark-field image: every separation from 2 to 30 pixels, and the positions in Atomap's order.
    @Test func findsTheSameColumns() throws {
        let p: SrTiO3 = try pins("sto"), image = try p.image.micrograph()
        let range = try ColumnFinder.find(in: image, separations: 2...30)
        #expect(range.map(\.count) == p.counts)
        #expect(range[p.separation - 2] == p.start.columns)
        #expect(try ColumnFinder.find(in: image, separation: p.separation) == p.start.columns)
        #expect(try ColumnFinder.find(in: ColumnFinder.subtractingBackground(of: image), separation: p.separation) == p.levelled.columns)
    }

    @Test func refinesTheSameColumns() throws {
        let p: SrTiO3 = try pins("sto"), image = try p.image.micrograph()
        let start = p.start.columns, neighbours = try ColumnNeighbours(of: start)
        let centred = try ColumnRefinement.centreOfMass(start, neighbours: neighbours, in: image)
        #expect(farthest(centred, p.centred.x, p.centred.y) <= 1e-9)
        #expect(centred.allSatisfy { $0.origin == .centreOfMass })
        let fitted = try ColumnRefinement.gaussian(centred, neighbours: neighbours, in: image)
        expectSame(fitted, p.fitted, "sto")
        #expect(try ColumnRefinement.refined(start, in: image) == fitted)
    }

    @Test func findsTheSamePlanes() throws {
        let p: SrTiO3 = try pins("sto"), columns = zip(p.fitted.x, p.fitted.y).map { AtomColumn(x: $0, y: $1) }
        let directions = try ColumnPlanes.directions(of: columns)
        #expect(directions.map { [$0.vector.x, $0.vector.y] } == p.directions.map(\.vector))
        for (ours, atomap) in zip(directions, p.directions) {
            // Atomap can list a plane of a long step from its end to its start or out of order; ours always run along the step.
            func forward(_ plane: [Int]) -> [Int] {
                let first = columns[plane[0]], last = columns[plane[plane.count - 1]]
                return (last.x - first.x) * ours.vector.x + (last.y - first.y) * ours.vector.y < 0 ? plane.reversed() : plane
            }
            #expect(ours.planes == atomap.planes.map(forward))
            let between = try ColumnPlanes.positionsBetween(columns, along: ours)
            guard ours.planes == atomap.planes else { continue }
            #expect(zip(between, zip(atomap.between.x, atomap.between.y)).allSatisfy { hypot($0.x - $1.0, $0.y - $1.1) <= 1e-9 })
            #expect(between.count == atomap.between.x.count)
            // Atomap reads the distance off samples of the next plane's line, 40 steps longer at both ends, so here it is never shorter and
            // longer by no more than half the way between two samples can make it (a quarter more for an uneven step). Below four columns its line reaches much further out.
            let distances = try ColumnPlanes.planeDistances(columns, along: ours).map(\.distance)
            try #require(distances.count == atomap.planeDistances.count)
            var index = 0
            for (plane, next) in zip(ours.planes, ours.planes.dropFirst()) {
                let apart = 1.25 * ours.length * Double(next.count + 80) / Double(100 * (next.count + 2))
                for _ in plane {
                    if next.count >= 4 {
                        #expect(atomap.planeDistances[index] >= distances[index] - 1e-6)
                        #expect(atomap.planeDistances[index] <= hypot(distances[index], apart / 2) + 1e-6)
                    }
                    index += 1
                }
            }
        }
    }

    private struct Film: Decodable {
        let adf: ImagePin, abf: ImagePin, separation: Int, dark: RefinementPins, A: RefinementPins, B: RefinementPins, O: RefinementPins
        let withoutA: [Double]
    }

    /// The tutorial's whole chain on a public film: the A columns, then the B columns and the oxygen between them, each in what is left of the
    /// bright-field image once the stronger columns are gone. The images go through 32 bit here and through 64 bit in Atomap, and the
    /// differences add up from step to step.
    @Test func followsTheTutorialToTheOxygen() throws {
        let p: Film = try pins("film")
        let found = try ColumnFinder.find(in: p.adf.micrograph(), separation: p.separation)
        #expect(found == p.dark.start.columns)
        let dark = try ColumnRefinement.refined(found, in: p.adf.micrograph())
        expectSame(dark, p.dark.fitted, "dark")

        let bright = try ColumnFinder.reciprocal(of: p.abf.micrograph())
        let a = try ColumnRefinement.refined(dark.map { AtomColumn($0.position) }, in: bright)
        expectSame(a, p.A.fitted, "A")

        func less(_ columns: [AtomColumn], _ image: Micrograph) throws -> Micrograph {
            // Atomap fits once more before it subtracts.
            try ColumnModel.subtracting(ColumnRefinement.gaussian(columns, neighbours: ColumnNeighbours(of: columns), in: image), from: image)
        }
        let withoutA = try less(a, bright)
        let samples = stride(from: 0, to: withoutA.height, by: 9).flatMap { r in
            stride(from: 0, to: withoutA.width, by: 9).map { c in Double(withoutA.pixels[r * withoutA.width + c]) }
        }
        #expect(samples.count == p.withoutA.count)
        #expect(zip(samples, p.withoutA).allSatisfy { abs($0 - $1) <= 2e-6 })

        let b = try ColumnRefinement.refined(
            ColumnPlanes.positionsBetween(a, along: ColumnPlanes.directions(of: a)[1]).map { AtomColumn($0) }, in: withoutA)
        expectSame(b, p.B.fitted, position: 1e-3, "B")
        let oxygen = try ColumnRefinement.refined(
            ColumnPlanes.positionsBetween(b, along: ColumnPlanes.directions(of: b)[0]).map { AtomColumn($0) }, in: less(b, withoutA))
        expectSame(oxygen, p.O.fitted, position: 1e-3, "O")
    }

    private struct Retry: Decodable { let image: ImagePin, fraction: RefinementPins, radius: RefinementPins }

    /// Weak columns and places without one: the fits Atomap rejects, tries again and gives up are the same.
    @Test func givesUpWhereAtomapDoes() throws {
        let p: Retry = try pins("retry"), image = try p.image.micrograph()
        for (name, pin, com, fit) in [("fraction", p.fraction, ColumnMask.neighbourFraction(0.25), ColumnMask.neighbourFraction(0.4)),
                                      ("radius", p.radius, .radius(3), .radius(3.5))] {
            let start = pin.start.columns, neighbours = try ColumnNeighbours(of: start)
            let centred = try ColumnRefinement.centreOfMass(start, neighbours: neighbours, in: image, mask: com)
            #expect(farthest(centred, pin.centred.x, pin.centred.y) <= 1e-9)
            #expect(pin.fitted.volume.contains(0))
            // Noise has flat minima, in which the two solvers stop a little further apart.
            expectSame(try ColumnRefinement.gaussian(centred, neighbours: neighbours, in: image, mask: fit), pin.fitted, position: 1e-3, name)
        }
    }

    private struct Negative: Decodable { let image: ImagePin, once: RefinementPins, twice: FittedPins }

    /// An image that runs below 0, and a second round of refinement, which starts from the Gaussians of the first.
    @Test func refinesNegativePixelsTwice() throws {
        let p: Negative = try pins("negative"), image = try p.image.micrograph()
        #expect(image.pixels.min()! < -20)
        let start = p.once.start.columns, neighbours = try ColumnNeighbours(of: start)
        let centred = try ColumnRefinement.centreOfMass(start, neighbours: neighbours, in: image)
        // Atomap raises a 32-bit image in 32 bit, the kit in 64.
        #expect(farthest(centred, p.once.centred.x, p.once.centred.y) <= 1e-6)
        let once = try ColumnRefinement.gaussian(centred, neighbours: neighbours, in: image)
        expectSame(once, p.once.fitted, "once")
        let again = try ColumnRefinement.centreOfMass(once, neighbours: neighbours, in: image)
        expectSame(try ColumnRefinement.gaussian(again, neighbours: neighbours, in: image), p.twice, "twice")
    }

    private struct Pairs: Decodable { let image: ImagePin, start: [Positions], fraction: [FittedPins], radius: [FittedPins] }

    /// The two columns of a dumbbell fitted at once.
    @Test func fitsDumbbells() throws {
        let p: Pairs = try pins("pairs"), image = try p.image.micrograph()
        let n = p.start[0].x.count, columns = p.start[0].columns + p.start[1].columns
        let neighbours = try ColumnNeighbours(of: columns, sublattice: columns.indices.map { $0 / n })
        for (name, pin, mask) in [("fraction", p.fraction, ColumnMask.neighbourFraction(0.4)), ("radius", p.radius, .radius(5))] {
            let fitted = try ColumnRefinement.gaussian(columns, groups: (0..<n).map { [$0, $0 + n] }, neighbours: neighbours, in: image,
                                                       mask: mask)
            expectSame(Array(fitted[..<n]), pin[0], "\(name), first")
            expectSame(Array(fitted[n...]), pin[1], "\(name), second")
        }
    }

    private struct Polar: Decodable { let columns: Positions, others: Positions, a: [Double], b: [Double], cell: Positions, vector: Positions }

    /// Atomap's vector points from the column to the middle of its cell, ours the other way.
    @Test func measuresTheSamePolarShift() throws {
        let p: Polar = try pins("polar"), columns = p.columns.columns
        let directions = try ColumnPlanes.directions(of: columns)
        let a = try #require(directions.first { [$0.vector.x, $0.vector.y] == p.a }), b = try #require(directions.first { [$0.vector.x, $0.vector.y] == p.b })
        let shifts = try ColumnStrain.shifts(of: p.others.columns, in: columns, a: a, b: b)
        #expect(shifts.count == p.cell.x.count)
        for s in shifts {
            let i = try #require(p.cell.x.indices.first { hypot(p.cell.x[$0] - s.cell.x, p.cell.y[$0] - s.cell.y) < 1e-6 })
            #expect(hypot(s.dx + p.vector.x[i], s.dy + p.vector.y[i]) <= 1e-9)
        }
    }
}
