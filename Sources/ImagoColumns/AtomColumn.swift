// SPDX-License-Identifier: GPL-3.0-only
//
//  AtomColumn.swift (ImagoColumns)
//  One atom column of a high-resolution image: where it is and the 2D Gaussian that describes it. Everything is in pixels:
//  x is the pixel column (to the right), y the pixel row (down), pixel (0, 0) centred on x = y = 0. The caller turns pixels into
//  lengths with the image's calibration.
//

import Foundation

public nonisolated struct ColumnPosition: Sendable, Equatable, Hashable {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) { self.x = x; self.y = y }
}

/// An atom column. The Gaussian is Atomap's: with u = cos(rotation) dx - sin(rotation) dy and v = sin(rotation) dx + cos(rotation) dy,
/// the intensity is volume / (2 pi sigmaX sigmaY) exp(-u² / 2 sigmaX² - v² / 2 sigmaY²).
public nonisolated struct AtomColumn: Sendable, Equatable {
    /// How the position was last found.
    public enum Origin: String, Sendable, CaseIterable {
        /// A peak of the image, or a position the caller gave.
        case initial
        /// The centre of mass of the pixels around the column.
        case centreOfMass
        /// A 2D Gaussian fit.
        case gaussian
        /// No Gaussian could be fitted: every try was rejected and the centre of mass was taken instead, or the circle held nothing above its
        /// background. `volume` is 0 and the widths mean nothing.
        case failedFit
    }

    public var x: Double
    public var y: Double
    /// The two widths of the Gaussian, along the axes `rotation` turns.
    public var sigmaX: Double
    public var sigmaY: Double
    /// The turn of the `sigmaX` axis from the image's x axis, in radians from 0 to pi, counter-clockwise as the image is seen (row 0 on top).
    public var rotation: Double
    /// The integral of the Gaussian over the plane, in intensity times pixels (Atomap's `amplitude_gaussian`). Before a fit it is 1, which
    /// stands for unknown.
    public var volume: Double
    public var origin: Origin

    public init(x: Double, y: Double, sigmaX: Double = 1, sigmaY: Double = 1, rotation: Double = 0.01, volume: Double = 1,
                origin: Origin = .initial) {
        self.x = x; self.y = y
        self.sigmaX = sigmaX; self.sigmaY = sigmaY
        self.rotation = rotation; self.volume = volume
        self.origin = origin
    }

    public init(_ position: ColumnPosition) { self.init(x: position.x, y: position.y) }

    public var position: ColumnPosition { ColumnPosition(x: x, y: y) }
    /// The larger and the smaller width.
    public var majorSigma: Double { max(sigmaX, sigmaY) }
    public var minorSigma: Double { min(sigmaX, sigmaY) }
    /// The larger width divided by the smaller one: 1 for a round column.
    public var ellipticity: Double { majorSigma / minorSigma }
    /// The direction of the larger width in radians from 0 to pi, counted as `rotation`. Arbitrary for a round column.
    public var majorAxisAngle: Double {
        let angle = sigmaX > sigmaY ? rotation : rotation + .pi / 2
        return angle.truncatingRemainder(dividingBy: .pi)
    }
    /// The height of the Gaussian above its background.
    public var peakHeight: Double { volume / (2 * .pi * sigmaX * sigmaY) }
}

public nonisolated enum ColumnError: Error, Equatable, Sendable {
    /// A pixel is NaN or infinite.
    case nonFinitePixel
    /// A pixel is zero or negative where the reciprocal of the image is taken.
    case nonPositivePixel
    /// A parameter is out of range; the text names it.
    case parameter(String)
    /// A column's position is not a number or beyond 1e9 pixels, or a width is not a positive number, or its
    /// Gaussian is higher than a pixel can hold; the value is its index.
    case invalidColumn(Int)
    /// The mask is a fraction of the distance to the next column, and this column (its index) has none.
    case noNeighbour(Int)
    /// The circle around this column (its index) is wider than `ColumnRefinement.largestRadius`.
    case circleTooLarge(Int)
    /// The columns of this group (its index) lie too far apart, or are too many, to be fitted at once.
    case groupTooLarge(Int)
    /// The columns repeat in no direction (too few of them, or no lattice).
    case noLattice
}
