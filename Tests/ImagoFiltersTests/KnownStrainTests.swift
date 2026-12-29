//
//  KnownStrainTests.swift (ImagoFiltersTests)
//  GPA where the strain is known from atom positions and not from a formula: the aluminium around a precipitate, relaxed by molecular dynamics,
//  in a published simulation (SimulatedPrecipitate; tools/gpa/precipitate.py). The truth at a column is the affine map of its eight neighbours.
//
//  GPA smooths over about 1 / (2 pi sigma), here 1.6 Å, so it is held to the truth by distance from the precipitate, whose own lattice differs.
//  Every bound is about 1.5 times the error measured on 2026-12-29, which a test prints.
//

import Foundation
import ImagoKitTestSupport
import Testing
@testable import ImagoFilters

@Suite struct KnownStrainTests {
    typealias GPA = GeometricPhaseAnalysis

    /// The errors of the four distortions at the columns `away` Å from the precipitate and `margin` pixels inside the image.
    private func errors(_ result: GPA.Result, _ truth: SimulatedPrecipitate, pixel: Double, first: Double, margin: Int,
                        away: Range<Double>) -> [[Double]] {
        truth.columns.compactMap { (column) -> [Double]? in
            guard let known = column.distortion, let distance = column.away, away.contains(distance) else { return nil }
            let row = Int(((column.y - first) / pixel).rounded()), across = Int(((column.x - first) / pixel).rounded())
            guard row >= margin, row < result.rows - margin, across >= margin, across < result.columns - margin else { return nil }
            let k = row * result.columns + across
            return [result.dRR[k] - known[0], result.dRC[k] - known[1], result.dCR[k] - known[2], result.dCC[k] - known[3]]
        }
    }

    /// The largest root mean square of the four, and the largest single error.
    private func check(_ errors: [[Double]], count: Int, rms: Double, largest: Double, _ name: String,
                       sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(errors.count == count, "\(name): \(errors.count) columns", sourceLocation: sourceLocation)
        guard !errors.isEmpty else { return }
        let spread = (0..<4).map { (q: Int) -> Double in
            let sum = errors.reduce(0.0) { $0 + $1[q] * $1[q] }
            return (sum / Double(errors.count)).squareRoot()
        }
        let worst = spread.max() ?? .infinity, most = errors.joined().map(abs).max() ?? .infinity
        print("GPA known strain, \(name): rms \(worst), largest \(most), \(errors.count) columns")
        #expect(worst <= rms, "\(name): rms \(worst)", sourceLocation: sourceLocation)
        #expect(most <= largest, "\(name): largest \(most)", sourceLocation: sourceLocation)
    }

    /// The whole cell, drawn from the column places: what GPA itself adds, without the optics.
    @Test(arguments: [0.2, 0.3]) func theDrawnCell(sigma: Double) throws {
        let truth = try SimulatedPrecipitate.load(), side = 512
        let g = truth.cell / truth.step / Double(side)
        let result = try GPA.analyze(truth.drawn(side: side), rows: side, columns: side, g1: (0, g), g2: (g, 0), sigmaInLatticeUnits: sigma)
        func at(_ away: Range<Double>) -> [[Double]] { errors(result, truth, pixel: truth.cell / Double(side), first: 0, margin: 25, away: away) }
        check(at(10..<60), count: 902, rms: 2.7e-4, largest: 1.7e-3, "drawn, sigma \(sigma), from 10 Å")
        check(at(6..<10), count: 138, rms: 3e-3, largest: 0.013, "drawn, sigma \(sigma), 6 to 10 Å")
        check(at(3..<6), count: 74, rms: 8.5e-3, largest: 0.024, "drawn, sigma \(sigma), 3 to 6 Å")
    }

    /// The published dark-field image, 32 Å wide, with its probe and its frame's edge.
    @Test func thePublishedImage() throws {
        let truth = try SimulatedPrecipitate.load(), g = truth.pixel / truth.step
        let image = try truth.pixels().map(Double.init)
        let result = try GPA.analyze(image, rows: truth.height, columns: truth.width, g1: (0, g), g2: (g, 0))
        check(errors(result, truth, pixel: truth.pixel, first: truth.first, margin: 20, away: 5..<60), count: 17, rms: 5.6e-3, largest: 0.011,
              "published, from 5 Å")
        check(errors(result, truth, pixel: truth.pixel, first: truth.first, margin: 20, away: 2..<5), count: 8, rms: 0.0134, largest: 0.023,
              "published, 2 to 5 Å")
    }

    /// An image's brightness holds no strain. The undiffracted peak once reached through a wide mask: 0.3 of the spacing lets 0.4 % of it by,
    /// which added 1 % of strain to the drawn cell above.
    @Test(arguments: [0.2, 0.3, 0.4]) func brightnessIsNoStrain(sigma: Double) throws {
        let p = PlantedLattice("bump")
        let dark = try GPA.analyze(p.image, rows: p.n, columns: p.n, g1: p.g1, g2: p.g2, sigmaInLatticeUnits: sigma)
        let bright = try GPA.analyze(p.image.map { $0 + 1000 }, rows: p.n, columns: p.n, g1: p.g1, g2: p.g2, sigmaInLatticeUnits: sigma)
        for (a, b) in [(dark.dRR, bright.dRR), (dark.dRC, bright.dRC), (dark.dCR, bright.dCR), (dark.dCC, bright.dCC)] {
            #expect(p.interiorMax(a, b) <= 1e-9)
        }
    }
}
