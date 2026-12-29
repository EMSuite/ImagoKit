import Foundation

/// The published simulated image of a precipitate in aluminium whose every atom position is known, as tools/gpa/precipitate.py wrote it:
/// E. Christiansen et al., Zenodo, 10.5281/zenodo.3694308, CC BY 4.0. Lengths in Å, x to the right, y down.
package struct SimulatedPrecipitate: Decodable {
    package struct Column: Decodable {
        package let x: Double, y: Double
        /// 13 for aluminium, 12 and 14 for the magnesium and silicon of the precipitate.
        package let z: Int
        /// The distance to the nearest magnesium or silicon column.
        package let away: Double?
        /// [rr, rc, cr, cc], D_ij = du_i / dr_j against the unstrained aluminium lattice, in the strained crystal.
        package let distortion: [Double]?
    }

    package let width: Int, height: Int
    /// The image's pixel size and the place of its first pixel.
    package let pixel: Double, first: Double
    /// The side of the periodic cell and the lattice step in it, along x and y.
    package let cell: Double, step: Double
    package let columns: [Column]

    private static let folder = FixtureDirs.fixtures(of: "ImagoColumnsTests")

    package static func load() throws -> SimulatedPrecipitate {
        let data = try Data(contentsOf: folder.appendingPathComponent("precipitate-truth.json"))
        return try JSONDecoder().decode(SimulatedPrecipitate.self, from: data)
    }

    /// The annular dark-field image, row-major.
    package func pixels() throws -> [Float] {
        let bytes = [UInt8](try Data(contentsOf: Self.folder.appendingPathComponent("precipitate-haadf.f32")))
        return (0..<(width * height)).map { (i: Int) -> Float in
            var word: UInt32 = 0
            for k in (0..<4).reversed() { word = word << 8 | UInt32(bytes[4 * i + k]) }
            return Float(bitPattern: word)
        }
    }

    /// The whole cell drawn from the column places alone, `side` pixels wide: a round spot of 0.45 Å sigma per column, brighter for a heavier
    /// one. Column (x, y) lies at pixel (row y, column x) times side / cell, and the image is periodic, as the cell is.
    package func drawn(side: Int) -> [Double] {
        let scale = Double(side) / cell, sigma = 0.45 * scale
        let reach = Int((5 * sigma).rounded(.up))
        var image = [Double](repeating: 0, count: side * side)
        func spot(_ centre: Double) -> [(index: Int, value: Double)] {
            let middle = Int(centre)
            return ((middle - reach)...(middle + reach)).map { (k: Int) -> (index: Int, value: Double) in
                let d = (Double(k) - centre) / sigma
                return (((k % side) + side) % side, exp(-0.5 * d * d))
            }
        }
        for column in columns {
            let across = spot(column.x * scale), weight = pow(Double(column.z), 1.7)
            for down in spot(column.y * scale) {
                let start = down.index * side, height = weight * down.value
                for point in across { image[start + point.index] += height * point.value }
            }
        }
        return image
    }
}
