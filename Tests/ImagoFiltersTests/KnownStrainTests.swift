//
//  KnownStrainTests.swift (ImagoFiltersTests)
//  GPA where the strain is known from atom positions and not from a formula: the aluminium around a precipitate, relaxed by molecular dynamics,
//  in a published simulation (SimulatedPrecipitate; tools/gpa/precipitate.py). The truth at a column is the affine map of its eight neighbours.
//
//  GPA smooths over about 1 / (2 pi sigma), here 1.6 Å, so it is held to the truth by distance from the precipitate, whose own lattice differs.
//  Every bound is 1.4 to 1.6 times the error measured on 2026-12-29, which a test prints.
//

import Foundation
import ImagoCore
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
    @Test(arguments: [(sigma: 0.2, rms: 1e-4, largest: 7e-4), (sigma: 0.3, rms: 2.7e-4, largest: 1.7e-3)])
    func theDrawnCell(sigma: Double, rms: Double, largest: Double) throws {
        let truth = try SimulatedPrecipitate.load(), side = 512
        let g = truth.cell / truth.step / Double(side)
        let result = try GPA.analyze(truth.drawn(side: side), rows: side, columns: side, g1: (0, g), g2: (g, 0), sigmaInLatticeUnits: sigma)
        func at(_ away: Range<Double>) -> [[Double]] { errors(result, truth, pixel: truth.cell / Double(side), first: 0, margin: 25, away: away) }
        check(at(10..<60), count: 902, rms: rms, largest: largest, "drawn, sigma \(sigma), from 10 Å")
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

    /// A uniform brightness holds no strain. The undiffracted peak once reached through a wide mask: 0.3 of the spacing lets 0.4 % of it by,
    /// which added 1 % of strain to the drawn cell above.
    @Test(arguments: [0.2, 0.3, 0.4]) func brightnessIsNoStrain(sigma: Double) throws {
        let p = PlantedLattice("bump")
        let dark = try GPA.analyze(p.image, rows: p.n, columns: p.n, g1: p.g1, g2: p.g2, sigmaInLatticeUnits: sigma)
        let bright = try GPA.analyze(p.image.map { $0 + 1000 }, rows: p.n, columns: p.n, g1: p.g1, g2: p.g2, sigmaInLatticeUnits: sigma)
        for (a, b) in [(dark.dRR, bright.dRR), (dark.dRC, bright.dRC), (dark.dCR, bright.dCR), (dark.dCC, bright.dCC)] {
            #expect(p.interiorMax(a, b) <= 1e-9)
        }
    }

    /// A brightness that changes slowly, ten times the fringes, adds under 1 % at this mask: a thicker middle, contamination. It
    /// added 19 % before.
    @Test func aSlowChangeOfBrightnessIsHardlyStrain() throws {
        let p = PlantedLattice("perfect"), centre = Double(p.n - 1) / 2
        let image = p.image.enumerated().map { (k, value) -> Double in
            let row = Double(k / p.n) - centre, column = Double(k % p.n) - centre
            return value + 20 * exp(-(row * row + column * column) / (2 * 20 * 20))
        }
        let result = try GPA.analyze(image, rows: p.n, columns: p.n, g1: p.g1, g2: p.g2, sigmaInLatticeUnits: 0.3)
        let none = [Double](repeating: 0, count: p.n * p.n)
        let most = max(p.interiorMax(result.dRR, none), p.interiorMax(result.dCC, none))
        print("GPA under a hump of brightness: \(most)")
        #expect(most <= 0.012)
    }

    /// Where the image is empty there is no phase, whatever the brightness of the lattice beside it, and an empty area in the reference window
    /// does not set the strain of the crystal. The crystal's own edge does, by 1.5 % across it here.
    @Test func anEmptyAreaHasNoStrain() throws {
        let n = 256, g = 1.0 / 8
        let image = (0..<(n * n)).map { (k: Int) -> Double in
            let row = Double(k / n), column = Double(k % n)
            return column < 128 ? 2 + cos(2 * Double.pi * g * row) + cos(2 * Double.pi * g * column) : 0
        }
        let whole = GPA.ReferenceWindow(rows: 64..<192, columns: 40..<216)
        let result = try GPA.analyze(image, rows: n, columns: n, g1: (0, g), g2: (g, 0), reference: whole)
        #expect(result.dRR[128 * n + 192].isNaN && result.dCC[128 * n + 192].isNaN)
        print("GPA beside an empty area: \(result.dRR.filter(\.isNaN).count) pixels without a phase, offset \(result.referenceOffset)")
        #expect(abs(result.dRR[128 * n + 64]) <= 1e-3 && abs(result.dCC[128 * n + 64]) <= 0.022)
    }

    /// An image without fringes: what rounding leaves is not read as a lattice. 60 is no power of two, so its transform does round.
    @Test(arguments: [60, 64]) func aConstantImageHasNoStrain(n: Int) throws {
        let flat = [Double](repeating: 0.1, count: n * n)
        let result = try GPA.analyze(flat, rows: n, columns: n, g1: (0, 0.125), g2: (0.125, 0))
        #expect(result.dRR.allSatisfy(\.isNaN) && result.dCC.allSatisfy(\.isNaN))
        #expect(throws: GeometricPhaseAnalysisError.invalidReferenceWindow) {
            try GPA.analyze(flat, rows: n, columns: n, g1: (0, 0.125), g2: (0.125, 0), reference: .init(rows: 0..<n, columns: 0..<n))
        }
    }

    /// What a recorded image has in its reference window: noise in the vacuum beside the crystal, or a saturated pixel. The lattice is 2 % off
    /// the reflections, so noise, whose mean distortion is none, would show.
    @Test(arguments: ["noisy vacuum", "spike"]) func theReferenceIsTheCrystals(_ disturbance: String) throws {
        let n = 256, g = disturbance == "spike" ? 0.125 : 0.25, lattice = g / 1.02, grains = noise(n, n, seed: 3).pixels
        var image = (0..<(n * n)).map { (k: Int) -> Double in
            let row = Double(k / n), column = Double(k % n)
            let fringes = cos(2 * Double.pi * lattice * row) + cos(2 * Double.pi * lattice * column)
            // Even noise from 0 to 100, in units of its standard deviation, is a third of the fringes' amplitude.
            let grain = (Double(grains[k]) - 50) / 28.9 * 3.3
            if disturbance == "spike" { return 1000 + 10 * fringes }
            return column < 128 ? 1000 + 10 * fringes + grain : grain
        }
        if disturbance == "spike" { image[120 * n + 130] = 65535 }
        // Eight by eight cells about the spike; two thirds of the other window are vacuum.
        let window = disturbance == "spike" ? GPA.ReferenceWindow(rows: 88..<152, columns: 98..<162) : .init(rows: 64..<192, columns: 60..<256)
        let result = try GPA.analyze(image, rows: n, columns: n, g1: (0, g), g2: (g, 0), reference: window)
        print("GPA reference, \(disturbance): \(result.referenceOffset)")
        // GPA writes the strain of a lattice 1.02 times longer as 1 - 1 / 1.02.
        #expect(abs(result.referenceOffset.dRR - 0.0196) <= 1e-3)
    }

    /// The amplitude is half the fringe's, whatever the mask, until it reaches the next reflection (0.5).
    @Test(arguments: [0.2, 0.3, 0.4]) func theAmplitudeIsTheFringes(sigma: Double) throws {
        let p = PlantedLattice("perfect"), middle = p.n / 2 * p.n + p.n / 2
        let result = try GPA.analyze(p.image, rows: p.n, columns: p.n, g1: p.g1, g2: p.g2, sigmaInLatticeUnits: sigma)
        #expect(abs(result.amplitude1[middle] - 0.5) <= 3e-3 && abs(result.amplitude2[middle] - 0.5) <= 3e-3)
    }
}
