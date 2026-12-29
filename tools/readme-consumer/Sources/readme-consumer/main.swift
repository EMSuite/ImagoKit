// README.md's program, verbatim (tools/readme-consumer/run.sh checks it line by line), then checks on its numbers.
import Foundation
import ImagoAlignment
import ImagoCore
import ImagoFFT
import ImagoFilters

var real = [Float](repeating: 0, count: 64)
var imaginary = real
real[0] = 1
let fft = FFT1D(n: real.count)!
fft.transform(re: &real, im: &imaginary, forward: true)
fft.transform(re: &real, im: &imaginary, forward: false)
// Both directions are unnormalised: divide these inverse results by Float(fft.n).

// A 256 × 256 image, 0.02 nm pixels: two lattice fringes on a constant background.
let n = 256
var pixels = [Float](repeating: 0, count: n * n)
for row in 0..<n {
    for col in 0..<n {
        let x = Double(col) / Double(n), y = Double(row) / Double(n)
        pixels[row * n + col] = Float(100 + 10 * cos(2 * Double.pi * (40 * x + 12 * y)) + 6 * cos(2 * Double.pi * (-15 * x + 35 * y)))
    }
}
let image = try Micrograph(width: n, height: n, pixels: pixels,
                           x: AxisCalibration(scale: 0.02, unit: "nm"), y: AxisCalibration(scale: 0.02, unit: "nm"))

// The centred spectrum (NumPy's fftshift(fft2(x))) and its radial profile against physical |q|.
let spectrum = try PowerSpectrum.compute(image)
let profile = try RadialProfile.compute(spectrum)
print("spectrum", spectrum.width, "×", spectrum.height, "in", spectrum.unitsX, "; profile bins:", profile.points.count)

// Click near each spot (row, column of the centred spectrum): the estimator snaps and refines to sub-pixel.
let a = try SpotMeasurement.measure(image, clickRow: n / 2 + 12, clickColumn: n / 2 + 40)
let b = try SpotMeasurement.measure(image, clickRow: n / 2 + 35, clickColumn: n / 2 - 15)
let pair = try LatticePair.measure(a, b)
print(String(format: "d₁ = %.4f nm, d₂ = %.4f nm, angle = %.2f°", a.dNanometres!, b.dNanometres!, pair.angle))

// Keep only the first lattice (a Bragg filter), then the HRTEM background-subtraction and Wiener filters.
let bragg = try MaskedInverseFFT.compute(image, spots: [a.maskSpot(radius: 3, edge: 2)])
let filtered = try HRTEMFilter.filter(image)
print("Bragg-filtered image:", bragg.image.count, "pixels; HRTEM filters ran", filtered.passes, "passes")

// Drift: a field of three blobs, displaced by a known sub-pixel amount, is registered back (phase correlation refined to
// 1/20 pixel) and the pair is summed after alignment.
var blobs = [Float](repeating: 5, count: n * n)
for (r0, c0) in [(60.0, 70.0), (120.0, 180.0), (190.0, 90.0)] {
    for row in 0..<n {
        for col in 0..<n {
            let d2 = (Double(row) - r0) * (Double(row) - r0) + (Double(col) - c0) * (Double(col) - c0)
            blobs[row * n + col] += Float(100 * exp(-d2 / 18))
        }
    }
}
let field = try Micrograph(width: n, height: n, pixels: blobs)
let drifted = try ImageShift.fourierShift(field, by: PixelShift(row: -2.5, column: 1.25))
let drift = try PhaseCorrelation.register(reference: field, moving: drifted, upsampleFactor: 20, normalization: .unnormalized)
let summed = try AlignedSum.sum([field, drifted], shifts: [.zero, drift.shift])
print("registered drift:", drift.shift.row, drift.shift.column, "px; aligned sum of", summed.frameCount, "frames")

// Particles in the same field: total-variation denoising, Otsu's threshold, one marker per blob from peak_local_max, and a
// marker-controlled watershed inside the thresholded mask.
let smooth = try Denoise.totalVariationChambolle(blobs, rows: n, columns: n, weight: 2)
let level = Float(try Thresholding.otsu(.float32(smooth)))
let foreground = Thresholding.mask(smooth, threshold: level)
let peaks = try PeakLocalMax.find(smooth, rows: n, columns: n, minDistance: 10, thresholdAbs: Double(level))
let seeds = try Segmentation.markers(peakRows: peaks.map(\.row), peakColumns: peaks.map(\.column), rows: n, columns: n)
let particles = try Segmentation.watershed(image: smooth.map { -Double($0) }, markers: seeds, rows: n, columns: n,
                                           mask: foreground)
print("particles:", Set(particles.filter { $0 > 0 }).count, "above Otsu's level", level)

// The field's background by a rolling ball of radius 20 px, and the mask cleaned by a binary opening.
let background = try RollingBall.background(image: blobs, rows: n, columns: n, radius: 20)
let cleaned = try BinaryMorphology.opening(foreground, width: n, height: n)
print("background at a corner:", background[0], "; mask pixels before and after the opening:",
      foreground.filter { $0 }.count, cleaned.filter { $0 }.count)

// GPA strain of the lattice image from its two strongest reflections (checked on simulated images; not on a recorded one).
let lattice = pixels.map(Double.init)
let reflections = try GeometricPhaseAnalysis.findReflections(lattice, rows: n, columns: n)
let strain = try GeometricPhaseAnalysis.analyze(lattice, rows: n, columns: n, g1: reflections.g1, g2: reflections.g2)
print("GPA reflections:", reflections.g1, reflections.g2, "; strain at the centre:", strain.strainRR[n / 2 * n + n / 2])

// The checks on the steps after the README's program. Rolling ball: the background never exceeds the image and is the
// flat 5 far from the blobs. Opening: the cleaned mask lies inside the foreground and keeps the three particles.
// GPA: the reflections are the planted (12, 40) and (−35, 15) cycles over 256 px; the lattice is perfect, so the strain
// is small everywhere it is defined.
let backgroundOK = zip(background, blobs).allSatisfy { $0 <= $1 + 1e-3 } && abs(background[0] - 5) < 1e-3
let cleanedOK = zip(cleaned, foreground).allSatisfy { !$0 || $1 } && cleaned.contains(true)
    && [(60, 70), (120, 180), (190, 90)].allSatisfy { cleaned[$0.0 * n + $0.1] }
let plantedG1 = (12.0 / 256, 40.0 / 256), plantedG2 = (-35.0 / 256, 15.0 / 256)
let reflectionsOK = abs(reflections.g1.row - plantedG1.0) < 1e-6 && abs(reflections.g1.column - plantedG1.1) < 1e-6
    && abs(reflections.g2.row - plantedG2.0) < 1e-6 && abs(reflections.g2.column - plantedG2.1) < 1e-6
let worstStrain = (strain.strainRR + strain.strainCC + strain.strainRC).filter(\.isFinite).map(abs).max() ?? .infinity
print("checks: largest |strain| of the perfect lattice", worstStrain)

// The planted truth: d = 1/|q| with q = (40, 12) and (−15, 35) cycles over 5.12 nm; the angle between them.
let qa = (40.0 / 5.12, 12.0 / 5.12), qb = (-15.0 / 5.12, 35.0 / 5.12)
let plantedAngle = try SpotMeasurement.angle(qa: qa, qb: qb)
let ok = real[0] == 64 && real.dropFirst().allSatisfy { $0 == 0 }
    && imaginary.allSatisfy { $0 == 0 }
    && abs(a.dNanometres! * (qa.0 * qa.0 + qa.1 * qa.1).squareRoot() - 1) < 2e-3
    && abs(b.dNanometres! * (qb.0 * qb.0 + qb.1 * qb.1).squareRoot() - 1) < 2e-3
    && abs(pair.angle - plantedAngle) < 0.1
    && bragg.image.count == n * n && filtered.passes >= 1
    && drift.shift == PixelShift(row: 2.5, column: -1.25) && summed.frameCount == 2 && summed.counts.allSatisfy { $0 == 2 }
    && Set(peaks.map { [$0.row, $0.column] }) == [[60, 70], [120, 180], [190, 90]]
    && Set(particles) == [0, 1, 2, 3]
    && [(60, 70), (120, 180), (190, 90)].allSatisfy { particles[$0.0 * n + $0.1] > 0 }
    && backgroundOK && cleanedOK && reflectionsOK && worstStrain < 1e-3
print("readme-consumer summary: \(ok ? "passed" : "FAILED")")
if !ok { exit(1) }
