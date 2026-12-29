//
//  KnownPlacesTests.swift (ImagoColumnsTests)
//  Finding, fitting and strain where every column's place is known: a published multislice image of a precipitate in strained aluminium
//  (SimulatedPrecipitate; tools/gpa/precipitate.py). Atomap says how alike two programs are; this says how near both are to the atoms.
//
//  Every bound is about 1.5 times the error measured on 2026-12-29, which the tests print.
//

import Foundation
@testable import ImagoColumns
import ImagoCore
import ImagoKitTestSupport
import Testing

@Suite struct KnownPlacesTests {
    private struct Match { let fitted: AtomColumn, known: SimulatedPrecipitate.Column, x: Double, y: Double }

    private func fitted() throws -> (truth: SimulatedPrecipitate, columns: [AtomColumn]) {
        let truth = try SimulatedPrecipitate.load()
        let image = try Micrograph(width: truth.width, height: truth.height, pixels: truth.pixels())
        let found = try ColumnFinder.find(in: image, separation: 6)
        return (truth, try ColumnRefinement.refined(found, in: image))
    }

    /// Each fitted column that lies 6 pixels inside the image with the known one next to it, and how far it lies from that one, in Å.
    private func matches(_ columns: [AtomColumn], _ truth: SimulatedPrecipitate) -> [Match?] {
        columns.map { (column) -> Match? in
            guard column.x > 6, column.y > 6, column.x < Double(truth.width - 7), column.y < Double(truth.height - 7) else { return nil }
            let x = truth.first + truth.pixel * column.x, y = truth.first + truth.pixel * column.y
            let near = truth.columns.min { hypot($0.x - x, $0.y - y) < hypot($1.x - x, $1.y - y) }
            return near.map { Match(fitted: column, known: $0, x: x - $0.x, y: y - $0.y) }
        }
    }

    private func rms(_ values: [Double]) -> Double { (values.reduce(0) { $0 + $1 * $1 } / Double(values.count)).squareRoot() }

    @Test func everyColumnIsFoundWithinAPicometreOrTwo() throws {
        let (truth, columns) = try fitted()
        let all = matches(columns, truth).compactMap(\.self)
        // Every known column well inside the image is found, and none twice.
        let last = truth.first + truth.pixel * Double(truth.width - 1), inside = (truth.first + 1)...(last - 1)
        let expected = truth.columns.filter { inside.contains($0.x) && inside.contains($0.y) }
        let missed = expected.filter { known in
            !columns.contains { hypot(truth.first + truth.pixel * $0.x - known.x, truth.first + truth.pixel * $0.y - known.y) < 0.2 }
        }
        #expect(missed.isEmpty, "\(missed.count) of \(expected.count) missed")
        #expect(Set(all.map { [$0.known.x, $0.known.y] }).count == all.count)
        for (z, bound) in [(13, 0.011), (14, 0.010), (12, 0.019)] {
            let of = all.filter { $0.known.z == z }
            let error = rms(of.flatMap { [$0.x, $0.y] })
            print("columns of atomic number \(z): \(of.count), rms \(error) Å")
            #expect(error <= bound, "atomic number \(z): \(error) Å")
        }
        let most = all.map { hypot($0.x, $0.y) }.max() ?? .infinity
        print("columns: \(columns.count) found, \(expected.count) inside, farthest \(most) Å")
        #expect(most <= 0.062, "farthest \(most) Å")
    }

    /// The two lattice directions along x and y, and the unstrained steps that point the way they do.
    private func lattice(_ columns: [AtomColumn], step: Double) throws -> (a: ColumnDirection, b: ColumnDirection, reference: ColumnStrain.Reference) {
        let directions = try ColumnPlanes.directions(of: columns), near = 0.05 * step
        let across = try #require(directions.first { abs(abs($0.vector.x) - step) < near && abs($0.vector.y) < near })
        let down = try #require(directions.first { abs(abs($0.vector.y) - step) < near && abs($0.vector.x) < near })
        return (across, down, try ColumnStrain.Reference(a: ColumnPosition(x: across.vector.x < 0 ? -step : step, y: 0),
                                                         b: ColumnPosition(x: 0, y: down.vector.y < 0 ? -step : step)))
    }

    private func distortion(_ value: ColumnStrain.Value) -> [Double] {
        [value.distortionRR, value.distortionRC, value.distortionCR, value.distortionCC]
    }

    /// The strain from the known places themselves, in the whole cell: four neighbours against the affine map of eight. The two differ where
    /// the strain changes from one column to the next, which it does beside the precipitate.
    @Test func theStrainOfTheKnownPlaces() throws {
        let truth = try SimulatedPrecipitate.load(), known = truth.columns.filter { $0.z == 13 }
        let columns = known.map { AtomColumn(x: $0.x / truth.pixel, y: $0.y / truth.pixel) }
        let (a, b, reference) = try lattice(columns, step: truth.step / truth.pixel)
        let values = try ColumnStrain.values(columns, a: a, b: b, reference: reference).filter { $0.neighbours == 4 }
        for (away, count, bound, largest) in [(10.0..<60.0, 1050, 1.8e-4, 2e-3), (3.0..<10.0, 212, 7.7e-3, 0.035)] {
            var errors: [Double] = []
            for value in values {
                guard let d = known[value.column].distortion, let distance = known[value.column].away, away.contains(distance) else { continue }
                // The truth is written in the strained crystal, 1 - 1/F; the kit's columns are compared with the reference lattice, F - 1.
                let determinant = (1 - d[0]) * (1 - d[3]) - d[1] * d[2]
                let wanted = [(1 - d[3]) / determinant - 1, d[1] / determinant, d[2] / determinant, (1 - d[0]) / determinant - 1]
                errors += zip(distortion(value), wanted).map(-)
            }
            let most = errors.map(abs).max() ?? .infinity
            print("strain of the known places, \(away) Å: \(errors.count / 4) columns, rms \(rms(errors)), largest \(most)")
            #expect(errors.count == 4 * count)
            #expect(rms(errors) <= bound && most <= largest, "\(away) Å")
        }
    }

    /// What fitting adds: the strain from the places fitted in the image against the strain from the known places of the same columns, by the
    /// same neighbours. The precipitate has a lattice of its own, so only the aluminium counts.
    @Test func theStrainOfTheFittedPlaces() throws {
        let (truth, every) = try fitted(), matched = matches(every, truth)
        let pairs = matched.compactMap(\.self).filter { $0.known.z == 13 }, columns = pairs.map(\.fitted)
        let places = pairs.map { AtomColumn(x: ($0.known.x - truth.first) / truth.pixel, y: ($0.known.y - truth.first) / truth.pixel) }
        let (a, b, reference) = try lattice(columns, step: truth.step / truth.pixel)
        let measured = try ColumnStrain.values(columns, a: a, b: b, reference: reference).filter { $0.neighbours == 4 }
        let known = try ColumnStrain.values(places, a: a, b: b, reference: reference).filter { $0.neighbours == 4 }
        let errors = zip(measured, known).flatMap { zip(distortion($0), distortion($1)).map(-) }
        let most = errors.map(abs).max() ?? .infinity
        print("strain of the fitted places: \(measured.count) columns, rms \(rms(errors)), largest \(most)")
        #expect(measured.count == 30 && known.count == 30)
        #expect(rms(errors) <= 3.5e-3 && most <= 0.011)
    }
}
