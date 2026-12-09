// RadialProfileCSV and SpotsCSV against tools/csvexport/pins.py: the application's own writers, run offline on seeded
// cases (NaN, infinities, subnormals, controls, quotes, commas, newlines, uncalibrated axes, crops, empty tables).
// Text is tested exact: the kit must reproduce each file byte for byte.
import Foundation
import ImagoCore
import ImagoFFT
import Testing

private func dbl(_ b: UInt64) -> Double { Double(bitPattern: b) }

private struct AxisJ: Decodable, Sendable {
    let originBits: UInt64, scaleBits: UInt64
    let unit: String
    var axis: AxisCalibration { AxisCalibration(scale: dbl(scaleBits), unit: unit, origin: dbl(originBits)) }
}

private struct HeaderJ: Decodable, Sendable {
    let software, fileName, object: String
    let imageWidth, imageHeight: Int
    let x, y: AxisJ?
    let notes: [String]
    let crop: [Int]?
    let spectrumWidth, spectrumHeight: Int
    let spacingXBits, spacingYBits: UInt64
    let unitsX, unitsY: String
    var header: FFTExportHeader {
        FFTExportHeader(software: software, fileName: fileName, object: object, imageWidth: imageWidth,
                        imageHeight: imageHeight, x: x?.axis, y: y?.axis, notes: notes,
                        crop: crop.map { PixelCrop(row: $0[0], col: $0[1], height: $0[2], width: $0[3]) },
                        spectrumWidth: spectrumWidth, spectrumHeight: spectrumHeight, spacingX: dbl(spacingXBits),
                        spacingY: dbl(spacingYBits), unitsX: unitsX, unitsY: unitsY)
    }
}

private struct SpotJ: Decodable, Sendable {
    let clickedRow, clickedCol, snappedRow, snappedCol: Int
    let centroidRowBits, centroidColBits: UInt64
    let width, height: Int
    let qxBits, qyBits, qBits, dBits: UInt64
    let units, reciprocalUnits: String
    let neighbour: Bool
    var measurement: SpotMeasurement {
        SpotMeasurement(clickedRow: clickedRow, clickedCol: clickedCol, snappedRow: snappedRow, snappedCol: snappedCol,
                        centroidRow: dbl(centroidRowBits), centroidCol: dbl(centroidColBits), width: width, height: height,
                        qx: dbl(qxBits), qy: dbl(qyBits), q: dbl(qBits), d: dbl(dBits), units: units,
                        reciprocalUnits: reciprocalUnits, neighbour: neighbour, precision: .float32)
    }
}

private struct ExportPins: Decodable, Sendable {
    struct Constants: Decodable, Sendable { let profileValidation, spotsValidation, lineage: String }
    struct Radial: Decodable, Sendable {
        struct Input: Decodable, Sendable {
            let header: HeaderJ
            let units: String
            let widthBits: UInt64
            let meanBits: [UInt64]
            let count: [Int]
        }
        let input: Input
        let expected: String?
    }
    struct Spots: Decodable, Sendable {
        struct Row: Decodable, Sendable { let number: Int; let inMask: Bool; let m: SpotJ }
        struct Input: Decodable, Sendable {
            let header: HeaderJ
            let rows: [Row]
            let omitted: Int
            let maskRadiusBits, maskEdgeBits: UInt64
            let notes: [String]
        }
        let input: Input
        let expected: String?
    }
    let constants: Constants
    let radial: [Radial]
    let spots: [Spots]

    static func load() throws -> ExportPins {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/csv-export-pins.json")
        return try JSONDecoder().decode(ExportPins.self, from: Data(contentsOf: url))
    }
}

@Suite("FFTExportCSV") struct FFTExportCSVTests {
    @Test func radialProfileTextIsTheApplicationsByteForByte() throws {
        let pins = try ExportPins.load()
        var written = 0
        for c in pins.radial {
            let i = c.input
            let profile = try #require(RadialProfile(width: dbl(i.widthBits), units: i.units,
                                                     mean: i.meanBits.map(dbl), count: i.count))
            let text = RadialProfileCSV.text(profile, header: i.header.header, title: "macTEM radial profile",
                                             validation: pins.constants.profileValidation, lineage: pins.constants.lineage)
            #expect(text == c.expected)
            if text != nil { written += 1 }
        }
        #expect(written == pins.radial.filter { $0.expected != nil }.count && written >= 8)
    }

    @Test func spotsTextIsTheApplicationsByteForByte() throws {
        let pins = try ExportPins.load()
        var written = 0
        for c in pins.spots {
            let i = c.input
            let rows = i.rows.map { SpotsCSV.Row(number: $0.number, measured: $0.m.measurement, inMask: $0.inMask) }
            let text = SpotsCSV.text(rows: rows, omitted: i.omitted, maskRadius: dbl(i.maskRadiusBits), maskEdge: dbl(i.maskEdgeBits),
                                     notes: i.notes, header: i.header.header, title: "macTEM spots",
                                     validation: pins.constants.spotsValidation, lineage: pins.constants.lineage)
            #expect(text == c.expected)
            if text != nil { written += 1 }
        }
        #expect(written == pins.spots.filter { $0.expected != nil }.count && written >= 8)
    }

    /// The pinned sentences are the ones the application writes today: they name what each number is checked against and
    /// carry no internal milestone id and promise nothing for a later one.
    @Test func pinnedSentencesNameNoMilestone() throws {
        let c = try ExportPins.load().constants
        for sentence in [c.profileValidation, c.spotsValidation, c.lineage] {
            #expect(sentence.range(of: #"V[0-9]+-[0-9]"#, options: .regularExpression) == nil, "\(sentence)")
            #expect(!sentence.contains("until"), "\(sentence)")
        }
    }

    /// EMS#1204: with a window or filter on, the exports said "NO window". The header's `preprocess` changes the transform
    /// line (and the spots sentence that points at it); nil, empty and blank keep the pinned text byte for byte.
    @Test func preprocessIsNamedOnTheTransformLine() throws {
        let pins = try ExportPins.load()
        let c = try #require(pins.radial.first { $0.expected != nil })
        let i = c.input
        let profile = try #require(RadialProfile(width: dbl(i.widthBits), units: i.units, mean: i.meanBits.map(dbl), count: i.count))
        func radial(_ preprocess: String?) -> String? {
            var h = i.header.header
            h.preprocess = preprocess
            return RadialProfileCSV.text(profile, header: h, title: "macTEM radial profile",
                                         validation: pins.constants.profileValidation, lineage: pins.constants.lineage)
        }
        #expect(i.header.header.preprocess == nil)
        for none in [nil, "", "  \n"] as [String?] { #expect(radial(none) == c.expected) }
        let on = try #require(radial("Hann window, Gaussian smoothing σ 2 px"))
        let line = try #require(on.split(separator: "\n").first { $0.hasPrefix("# transform:") })
        #expect(line.contains("AFTER preprocessing (Hann window, Gaussian smoothing σ 2 px)"))
        #expect(!on.contains("NO window") && !on.contains("NOT removed"))
        #expect(on.replacingOccurrences(of: String(line), with: "# transform: \(FFTExportText.transformNote)") == c.expected)

        let s = try #require(pins.spots.first { $0.expected != nil })
        let j = s.input
        let rows = j.rows.map { SpotsCSV.Row(number: $0.number, measured: $0.m.measurement, inMask: $0.inMask) }
        var h = j.header.header
        h.preprocess = "Hann window"
        let spots = try #require(SpotsCSV.text(rows: rows, omitted: j.omitted, maskRadius: dbl(j.maskRadiusBits),
                                               maskEdge: dbl(j.maskEdgeBits), notes: j.notes, header: h, title: "macTEM spots",
                                               validation: pins.constants.spotsValidation, lineage: pins.constants.lineage))
        #expect(spots.contains("# transform: \(FFTExportText.transformSentence(preprocess: "Hann window"))"))
        #expect(spots.contains("AFTER preprocessing (Hann window)"))
        #expect(!spots.contains("NO window") && !spots.contains("(the transform above is not)"))
        #expect(FFTExportText.spotSentence(preprocess: nil) == FFTExportText.spotNote)
    }

    @Test func subjectAndNoFileWithoutBins() throws {
        #expect(FFTExportText.subject(crop: nil, imageWidth: 2048, imageHeight: 1024) == "the whole image, 2048 x 1024 px")
        #expect(FFTExportText.subject(crop: PixelCrop(row: 404, col: 812, height: 256, width: 256), imageWidth: 1, imageHeight: 1)
                == "region 256 x 256 px at (812, 404) (column, row of its top-left pixel)")
        let profile = try #require(RadialProfile(width: 1, units: "1/nm", mean: [5], count: [1]))     // only the DC bin
        let h = try ExportPins.load().radial[0].input.header.header
        #expect(RadialProfileCSV.text(profile, header: h, title: "t", validation: "v", lineage: "l") == nil)
        #expect(SpotsCSV.text(rows: [], omitted: 0, maskRadius: 3, maskEdge: 2, notes: [], header: h, title: "t",
                              validation: "v", lineage: "l") == nil)
    }
}
