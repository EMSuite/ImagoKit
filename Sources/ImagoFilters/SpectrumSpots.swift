// SPDX-License-Identifier: GPL-3.0-only
//
//  SpectrumSpots.swift (ImagoFilters)
//  The spots of a power spectrum that its noise does not explain, at a stated false-alarm rate. A count of spots asked for ("the six
//  strongest") is always filled, with noise where the lattice gives fewer; here a picture without a lattice gives none.
//
//  METHOD. The power of a noise bin is exponential about its local mean (Welch 1967, IEEE Trans. Audio Electroacoust. 15, 70; the spectrum
//  may slope, as an amorphous film's does), and the mean of several bins follows a gamma law. At each local maximum the mean power over one
//  bin, and over discs of radius 1.5 and 3 bins for the broader spots of small particles, is divided by the background: the highest of the
//  medians of a ring around it, of arcs through it at its own distance from the centre, level and tilted by up to 0.15 (so the rings of an
//  amorphous film are background, those of an astigmatic lens too), and of the line through the centre on either side of it. Where the
//  background changes across the disc it is also read line by line: along rows and columns (the streaks of the picture's edges, of line
//  noise and of a strong spot that lies between two bins) and along arcs (a steep slope); a few bright bins among dark ones then count as
//  fewer. The ratio of two such means follows an F law; its upper tail, times the number of bins and discs tried, is the expected number of
//  such spots in noise alone.
//
//  LIMITS. The law asks for a whole transform (no zero padding) of noise that is even over the picture. A taper correlates neighbouring
//  bins: pass its axis windows. The rings of a film must be wider than about 4 bins: of 24 pictures with rings 4 bins wide at the edge of
//  the spectrum, 7 gave a false spot; with 8 bins none did, for lenses with an axis ratio up to 1.1. Take the transform before any
//  smoothing: a Gaussian of 3 pixels leaves nothing at the outer frequencies but the window's leakage, which is no noise. Use a window when
//  a straight edge crosses the picture: without one its streak gives spots. Use one to see weak spots beside a strong one, too: without it
//  they drown in the strong one's streaks, which count as background. The 200 strongest maxima for each disc size are tried, so a spectrum
//  with more spots does not give them all. No Python package has this method; tools/noise-limits/reference.py is a second writing of it on
//  SciPy, and the pins compare the two.

import Foundation
import ImagoCore
import ImagoFFT

public nonisolated enum SpectrumSpots {
    public struct Settings: Sendable, Equatable {
        /// The expected number of spots found in the spectrum of noise alone.
        public var falseAlarmRate: Double
        /// The least distance between two spots, in bins; the background is read out to twice it.
        public var spacing: Int
        /// Spots within this many bins of the centre are left out.
        public var excludedRadius: Int

        public init(falseAlarmRate: Double = 0.01, spacing: Int = 8, excludedRadius: Int = 6) {
            self.falseAlarmRate = falseAlarmRate; self.spacing = spacing; self.excludedRadius = excludedRadius
        }
    }

    public struct Spot: Sendable, Equatable {
        /// The bin at the centre of mass of the spot's power above the background.
        public let row: Int
        public let column: Int
        /// The radius in bins of the disc the spot stands out in most: 0, 1.5 or 3.
        public let radius: Double
        /// Its mean power over the background's.
        public let ratio: Double
        /// How many spots this strong the noise alone is expected to give in the whole spectrum (at most 1).
        public let falseAlarms: Double

        public init(row: Int, column: Int, radius: Double, ratio: Double, falseAlarms: Double) {
            self.row = row; self.column = column; self.radius = radius; self.ratio = ratio; self.falseAlarms = falseAlarms
        }
    }

    /// The spots of `power` (|F|² of a real picture, row-major, zero frequency at (rows / 2, columns / 2), on a linear scale of any
    /// unit), least likely to be noise first. One of each mirror pair: `row > rows / 2`, or on that row `column > columns / 2`.
    /// `taper`: the windows the picture was multiplied by along its rows' axis and its columns' axis, nil for none.
    public static func find(power: [Double], rows: Int, columns: Int, settings: Settings = Settings(),
                            taper: (rows: [Double], columns: [Double])? = nil) throws -> [Spot] {
        try search(power, rows, columns, settings, taper)
    }

    /// The same of `PowerSpectrum.power`, read in the precision it is held in: a large spectrum is not copied.
    public static func find(power: SpectrumValues, rows: Int, columns: Int, settings: Settings = Settings(),
                            taper: (rows: [Double], columns: [Double])? = nil) throws -> [Spot] {
        switch power {
        case .float32(let p): try search(p, rows, columns, settings, taper)
        case .float64(let p): try search(p, rows, columns, settings, taper)
        }
    }

    private static func search<P: BinaryFloatingPoint & Sendable>(_ power: [P], _ rows: Int, _ columns: Int, _ settings: Settings,
                                                                  _ taper: (rows: [Double], columns: [Double])?) throws -> [Spot] {
        guard rows > 0, columns > 0, power.count == ImagoSize.area(rows, columns) else { throw FilterError.shape }
        let extent = try Extent(power, rows)
        guard settings.falseAlarmRate > 0, settings.falseAlarmRate <= 1 else { throw FilterError.parameter("falseAlarmRate") }
        guard (2...256).contains(settings.spacing) else { throw FilterError.parameter("spacing") }
        guard settings.excludedRadius >= 0 else { throw FilterError.parameter("excludedRadius") }
        if let taper { guard taper.rows.count == rows, taper.columns.count == columns else { throw FilterError.shape } }
        guard extent.most > 0, min(rows, columns) >= 16 else { return [] }

        let field = Field(power: power, scale: extent.most, rows: rows, columns: columns, spacing: settings.spacing)
        let correlation = (rows: taper.map { powerCorrelation(ofWindow: $0.rows) } ?? [1, 0, 0, 0, 0, 0, 0],
                           columns: taper.map { powerCorrelation(ofWindow: $0.columns) } ?? [1, 0, 0, 0, 0, 0, 0])
        func spread(_ c: [Double]) -> Double { c[0] + 2 * c.dropFirst().reduce(0, +) }
        let binsPerFree = spread(correlation.rows) * spread(correlation.columns)
        let discs = [0, 1.5, 3].map(Disc.init)
        let maxima = try field.maxima(discs, excluded: Double(settings.excludedRadius), least: max(extent.least / extent.most, .leastNonzeroMagnitude))
        let tries = Double(3 * maxima.bins)
        guard tries > 0 else { return [] }
        var found: [Spot] = []
        for (disc, candidates) in zip(discs, maxima.ofDisc) {
            var shared = 0.0
            for (a, b) in disc.bins { for (c, d) in disc.bins { shared += correlation.rows[abs(a - c)] * correlation.columns[abs(b - d)] } }
            let free = Double(disc.bins.count * disc.bins.count) / shared
            // What a maximum must stand above its ring to be kept whatever the other backgrounds say: they only raise the background and
            // widen the law, and that far out no law is narrower than this one. At a rate of 1 every maximum is kept.
            let asked = settings.falseAlarmRate / tries
            let floor = settings.falseAlarmRate == 1 || asked > 0.01 ? 0 : (1 - 1e-9) * FLaw.ratio(ofTail: asked, 2 * free, 2 * 0.48 * 1e6 / binsPerFree)
            for (_, mean, r, c) in candidates {
                try Task.checkCancellation()
                guard let ground = field.background(r, c, radius: disc.radius, disc: disc.bins, below: mean * log(2) / floor),
                      ground.median > 0 else { continue }
                let ratio = mean / (ground.median / log(2))
                // 0.48: how much a median knows against a mean, under the exponential law (ln²2).
                let tail = FLaw.upperTail(ratio, 2 * free * ground.alike, 2 * 0.48 * Double(ground.count) / binsPerFree)
                guard let place = field.place(r, c, disc.bins, above: ground.median / log(2)) else { continue }
                found.append(Spot(row: place.row, column: place.column, radius: disc.radius, ratio: ratio, falseAlarms: min(1, tail * tries)))
            }
        }
        found.sort { ($0.falseAlarms, $1.ratio, $0.row, $0.column) < ($1.falseAlarms, $0.ratio, $1.row, $1.column) }
        var kept: [Spot] = []
        for spot in found {
            guard spot.falseAlarms <= settings.falseAlarmRate else { break }
            // Neither beside a spot already kept nor beside its mirror image.
            let clear = kept.allSatisfy {
                let dr = $0.row - spot.row, dc = $0.column - spot.column
                let mr = $0.row + spot.row - 2 * field.centreRow, mc = $0.column + spot.column - 2 * field.centreColumn
                return min(dr * dr + dc * dc, mr * mr + mc * mc) >= settings.spacing * settings.spacing
            }
            if clear { kept.append(spot) }
        }
        return kept
    }

    /// The largest power and the least above zero.
    private struct Extent {
        var most = 0.0, least = Double.infinity

        init<P: BinaryFloatingPoint & Sendable>(_ power: [P], _ rows: Int) throws {
            let columns = power.count / rows
            let bands = SpectrumSpots.bands(rows, columns)
            for part in try ObjectDetection.inParallel(bands.count, { part -> (Double, Double) in
                var most = P.zero, least = P.infinity
                let band = bands[part]
                try power.withUnsafeBufferPointer { p in
                    var isPower = true
                    for i in band.lowerBound * columns..<band.upperBound * columns {
                        let v = p[i]
                        if !(v >= 0 && v < .infinity) { isPower = false }
                        if v > most { most = v }
                        if v > 0, v < least { least = v }
                    }
                    guard isPower else { throw FilterError.parameter("power below zero or not finite") }
                }
                return (Double(most), Double(least))
            }) { most = max(most, part.0); least = min(least, part.1) }
        }
    }

    /// The bands that `rows` lines of `length` are worked in at once. They follow from the size alone: a running sum's last digits depend
    /// on where a band begins, and the result must not depend on how many cores are free.
    private static func bands(_ rows: Int, _ length: Int) -> [Range<Int>] {
        let count = max(1, min(rows, 16, rows * length >> 16))
        return (0..<count).map { rows * $0 / count..<rows * ($0 + 1) / count }
    }

    /// The bins within a radius of one.
    private struct Disc: Sendable {
        let radius: Double, reach: Int, bins: [(Int, Int)]
        init(_ radius: Double) {
            let k = Int(radius)
            self.radius = radius; reach = k
            bins = (-k...k).flatMap { a in (-k...k).filter { Double(a * a + $0 * $0) <= radius * radius }.map { (a, $0) } }
        }
    }

    /// A local maximum of the means over a disc: how far it stands above a rough background, only to put the maxima in order.
    private typealias Maximum = (rank: Double, mean: Double, row: Int, column: Int)

    /// The strongest maxima of each disc, strongest first, and the number of bins looked at.
    private struct Maxima: Sendable {
        var bins = 0
        var ofDisc: [[Maximum]] = [[], [], []]

        mutating func trim(_ d: Int) {
            ofDisc[d].sort { ($1.rank, $0.row, $0.column) < ($0.rank, $1.row, $1.column) }
            ofDisc[d].removeLast(max(0, ofDisc[d].count - 200))
        }
    }

    /// How alike the powers of noise bins 0 to 6 apart are under a window along one axis: |Σ w² e^(-2πi d n / N)|² / (Σ w²)².
    static func powerCorrelation(ofWindow w: [Double]) -> [Double] {
        let whole = w.reduce(0) { $0 + $1 * $1 }
        guard whole > 0 else { return [1, 0, 0, 0, 0, 0, 0] }
        return (0..<7).map { d in
            guard d < w.count else { return 0 }
            var re = 0.0, im = 0.0
            for (n, v) in w.enumerated() {
                let angle = 2 * Double.pi * Double(d) * Double(n) / Double(w.count)
                re += v * v * cos(angle); im += v * v * sin(angle)
            }
            return (re * re + im * im) / (whole * whole)
        }
    }

    /// A spot's background: its level, the number of bins behind it, and how alike the spot's own bins are under it (1 when even).
    private struct Ground { var median = 0.0, count = 0, alike = 1.0 }

    /// The spectrum and the places its background is read from.
    private struct Field<P: BinaryFloatingPoint & Sendable>: Sendable {
        /// Read against `scale`, the strongest bin, so no sum overflows.
        let power: [P], scale: Double, rows: Int, columns: Int, spacing: Int
        var centreRow: Int { rows / 2 }
        var centreColumn: Int { columns / 2 }
        var shorter: Double { Double(min(rows, columns)) }

        /// From the centre, in bins.
        func distance(_ r: Int, _ c: Int) -> Double {
            Double((r - centreRow) * (r - centreRow) + (c - centreColumn) * (c - centreColumn)).squareRoot()
        }

        /// The frequency, in bins of the shorter side: a spectrum that is not square has other steps along each axis.
        func frequency(_ r: Int, _ c: Int) -> (row: Double, column: Double) {
            (Double(r - centreRow) * shorter / Double(rows), Double(c - centreColumn) * shorter / Double(columns))
        }

        func isKept(_ r: Int, _ c: Int) -> Bool {
            guard r > centreRow || (r == centreRow && c > centreColumn) else { return false }
            let f = frequency(r, c)
            return (f.row * f.row + f.column * f.column).squareRoot() < shorter / 2 - 1
        }

        func bin(_ r: Int, _ c: Int) -> Double { Double(power[r * columns + c]) / scale }

        /// The local maxima of the means over each of `discs` in the half that is kept, further than `excluded` from the centre. Line by
        /// line, in bands at once, so that a large spectrum needs little beside itself.
        func maxima(_ discs: [Disc], excluded: Double, least: Double) throws -> Maxima {
            let lines = rows - centreRow
            var all = Maxima()
            let bands = SpectrumSpots.bands(lines, columns)
            for band in try ObjectDetection.inParallel(bands.count, { part in
                maxima(discs, centreRow + bands[part].lowerBound..<centreRow + bands[part].upperBound, excluded, least)
            }) {
                all.bins += band.bins
                for d in discs.indices { all.ofDisc[d] += band.ofDisc[d] }
            }
            try Task.checkCancellation()
            for d in discs.indices { all.trim(d) }
            return all
        }

        private func maxima(_ discs: [Disc], _ band: Range<Int>, _ excluded: Double, _ least: Double) -> Maxima {
            var out = Maxima()
            guard !band.isEmpty else { return out }
            var rough = Rough(self, least: least, from: band.lowerBound)
            // The lines of the spectrum under the widest disc, wrapped round at both ends, and the last three lines of each disc's means.
            let reach = 3, wide = columns + 2 * reach, held = 2 * reach + 1
            var lines = [Double](repeating: 0, count: held * wide)
            func load(_ y: Int) {
                let row = (y + rows) % rows, at = (y + rows) % held * wide
                for c in 0..<columns { lines[at + reach + c] = bin(row, c) }
                for c in 0..<reach {
                    lines[at + c] = lines[at + columns + c]
                    lines[at + reach + columns + c] = lines[at + reach + c]
                }
            }
            var means = [[Double]](repeating: [Double](repeating: 0, count: 3 * columns), count: discs.count)
            func average(_ y: Int) {
                for (d, disc) in discs.enumerated() {
                    lines.withUnsafeBufferPointer { line in
                        means[d].withUnsafeMutableBufferPointer { mean in
                            let to = y % 3 * columns, count = Double(disc.bins.count)
                            for c in 0..<columns { mean[to + c] = 0 }
                            for (a, b) in disc.bins {
                                let from = (y + a + rows) % held * wide + reach + b
                                for c in 0..<columns { mean[to + c] += line[from + c] }
                            }
                            for c in 0..<columns { mean[to + c] /= count }
                        }
                    }
                }
            }
            let first = max(band.lowerBound - 1, 0)
            for y in first - reach..<first + reach { load(y) }
            for y in first..<band.lowerBound + 1 { load(y + reach); average(y) }
            for r in band {
                if r + 1 < rows { load(r + 1 + reach); average(r + 1) }
                rough.move(to: r)
                let kept = (0..<columns).filter { isKept(r, $0) && distance(r, $0) > excluded }
                out.bins += kept.count
                for (d, disc) in discs.enumerated() {
                    means[d].withUnsafeBufferPointer { mean in
                        let here = r % 3 * columns, beside = (max(r - 1, 0)...min(r + 1, rows - 1)).map { $0 % 3 * columns }
                        for c in kept {
                            let v = mean[here + c]
                            guard v > 0, !beside.contains(where: { line in
                                (max(c - 1, 0)...min(c + 1, columns - 1)).contains { mean[line + $0] > v }
                            }), distance(r, c) > excluded + disc.radius else { continue }
                            out.ofDisc[d].append((log(v) - rough.line[c], v, r, c))
                        }
                    }
                    if out.ofDisc[d].count > 4000 { out.trim(d) }
                }
            }
            for d in discs.indices { out.trim(d) }
            return out
        }

        /// The mean logarithm of the power over a square of four spacings, line after line: `ndimage.uniform_filter`, reflected at the edges.
        private struct Rough {
            let field: Field, least: Double, reach: Int
            /// The square's mean about each bin of the line moved to.
            private(set) var line: [Double]
            private var logs: [Double], sums: [Double], next: Int

            init(_ field: Field, least: Double, from row: Int) {
                self.field = field; self.least = least
                reach = 2 * field.spacing
                line = [Double](repeating: 0, count: field.columns)
                sums = line
                logs = [Double](repeating: 0, count: (2 * reach + 1) * field.columns)
                next = row - reach
            }

            mutating func move(to row: Int) {
                let columns = field.columns, held = 2 * reach + 1
                while next <= row + reach {
                    let from = Self.reflected(next, field.rows), at = (next + held * (reach + 1)) % held * columns
                    for c in 0..<columns {
                        let v = log(max(field.bin(from, c), least))
                        sums[c] += v - logs[at + c]
                        logs[at + c] = v
                    }
                    next += 1
                }
                var sum = 0.0
                for c in -reach...reach { sum += sums[Self.reflected(c, columns)] }
                for c in 0..<columns {
                    line[c] = sum / Double(held * held)
                    sum += sums[Self.reflected(c + reach + 1, columns)] - sums[Self.reflected(c - reach, columns)]
                }
            }

            private static func reflected(_ i: Int, _ n: Int) -> Int {
                let m = ((i % (2 * n)) + 2 * n) % (2 * n)
                return m < n ? m : 2 * n - 1 - m
            }
        }

        /// The bin at the centre of mass of a disc's power above the background's mean, in the half that is kept.
        func place(_ r: Int, _ c: Int, _ disc: [(Int, Int)], above mean: Double) -> (row: Int, column: Int)? {
            var sum = 0.0, down = 0.0, across = 0.0
            for (a, b) in disc {
                let v = max(bin((r + a + rows) % rows, (c + b + columns) % columns) - mean, 0)
                sum += v; down += v * Double(a); across += v * Double(b)
            }
            var row = r, column = c
            if sum > 0 { row += Int((down / sum + 0.5).rounded(.down)); column += Int((across / sum + 0.5).rounded(.down)) }
            if row < centreRow || (row == centreRow && column < centreColumn) { row = 2 * centreRow - row; column = 2 * centreColumn - column }
            return row >= 0 && row < rows && column >= 0 && column < columns ? (row, column) : nil
        }

        func value(_ y: Double, _ x: Double) -> Double? {
            let r = Int((y + 0.5).rounded(.down)), c = Int((x + 0.5).rounded(.down))
            guard r >= 0, r < rows, c >= 0, c < columns else { return nil }
            return bin(r, c)
        }

        /// The highest of the medians of the ring, the arcs, the two halves of the radial line and the streaks, and the number of bins
        /// behind it; nil when that of the ring alone is above `limit`.
        func background(_ row: Int, _ column: Int, radius: Double, disc: [(Int, Int)], below limit: Double) -> Ground? {
            let outer = 2 * spacing, inner = max(Double(spacing) / 2, radius + 3)
            var ring: [Double] = []
            for dy in -outer...outer {
                for dx in -outer...outer {
                    let d = Double(dy * dy + dx * dx).squareRoot(), r = row + dy, c = column + dx
                    if d >= inner, d <= Double(outer), r >= 0, r < rows, c >= 0, c < columns { ring.append(bin(r, c)) }
                }
            }
            let middle = ring.count >= 8 ? Self.median(ring) : 0
            if middle > limit { return nil }
            let f = frequency(row, column), q = (f.row * f.row + f.column * f.column).squareRoot(), angle = atan2(f.row, f.column)
            let yStep = Double(rows) / shorter, xStep = Double(columns) / shorter
            let from = (radius + 3) / q
            /// Three bins wide, on both sides of the place, `tilt` bins outwards a bin along on one side and inwards on the other.
            func arc(to end: Double, tilt: Double) -> [Double] {
                var out: [Double] = []
                let steps = max(0, Int(((end - from) * q).rounded(.up)))
                for off in [-1.0, 0, 1] {
                    for sign in [1.0, -1] {
                        for i in 0..<steps {
                            let along = from + Double(i) * (1 / q), t = angle + sign * along, at = (q + off) * (1 + tilt * sign * along)
                            if let v = value(Double(centreRow) + at * sin(t) * yStep, Double(centreColumn) + at * cos(t) * xStep) { out.append(v) }
                        }
                    }
                }
                return out
            }
            let level = arc(to: min(max(48 / q, 0.7), 1.2), tilt: 0)
            var best: Ground?
            func offer(_ m: Double, _ count: Int) {
                if best.map({ (m, count) > ($0.median, $0.count) }) ?? true { best = Ground(median: m, count: count) }
            }
            if ring.count >= 8 { offer(middle, ring.count) }
            if level.count >= 8 { offer(Self.median(level), level.count) }
            for tilt in [-0.15, -0.1, -0.05, 0.05, 0.1, 0.15] {
                let bins = arc(to: 24 / q, tilt: tilt)
                if bins.count >= 8 { offer(Self.median(bins), bins.count) }
            }
            let length = distance(row, column)
            for sign in [1.0, -1] {
                var line: [Double] = [], u = radius + 3
                while u < Double(outer + 1) {
                    let at = length + sign * u
                    if at >= 2, let v = value(Double(centreRow) + at * Double(row - centreRow) / length,
                                              Double(centreColumn) + at * Double(column - centreColumn) / length) { line.append(v) }
                    u += 1
                }
                if line.count >= 4 { offer(Self.median(line), min(ring.count, level.count)) }
            }
            // Where the background changes across the spot it is read line by line: along the rows and columns (the streaks of a picture's
            // unmatched edges, of line noise and of a strong spot between two bins), and along arcs (a steep slope).
            let k = Int(radius), beside = Array(-outer...outer).filter { abs($0) >= k + 3 }
            var kinds = [
                byLines(disc.map(\.0)) { j in
                    beside.compactMap { u in column + u >= 0 && column + u < columns && row + j < rows && row + j >= 0 ? bin(row + j, column + u) : nil }
                },
                byLines(disc.map(\.1)) { j in
                    beside.compactMap { u in row + u >= 0 && row + u < rows && column + j < columns && column + j >= 0 ? bin(row + u, column + j) : nil }
                }
            ]
            if k > 0 {
                let turns = (k + 3...24).flatMap { [Double($0) / q, -Double($0) / q] }
                let far = disc.map { (a, b) -> Int in
                    let f = frequency(row + a, column + b)
                    return Int(((f.row * f.row + f.column * f.column).squareRoot() - q + 0.5).rounded(.down))
                }
                kinds.append(byLines(far) { j in
                    turns.compactMap { t in
                        value(Double(centreRow) + (q + Double(j)) * sin(angle + t) * yStep, Double(centreColumn) + (q + Double(j)) * cos(angle + t) * xStep)
                    }
                })
            }
            for case let kind? in kinds where best.map({ (kind.median, kind.count, kind.alike) > ($0.median, $0.count, $0.alike) }) ?? true { best = kind }
            return best
        }

        /// The background of a spot whose bins lie on different lines: each line's median, weighted by the spot's bins on it. A few bright
        /// bins among dark ones count as fewer (`alike`).
        private func byLines(_ lines: [Int], _ values: (Int) -> [Double]) -> Ground? {
            var total = 0.0, square = 0.0, count = 0
            for j in Set(lines).sorted() {
                let line = values(j)
                guard line.count >= 4 else { return nil }
                let share = Double(lines.count { $0 == j }), middle = Self.median(line)
                total += share * middle; square += share * middle * middle; count += line.count
            }
            guard square > 0 else { return nil }
            return Ground(median: total / Double(lines.count), count: count, alike: total * total / (Double(lines.count) * square))
        }

        static func median(_ x: [Double]) -> Double {
            let s = x.sorted(), n = s.count
            return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
        }
    }
}

/// The F law's upper tail (`scipy.stats.f.sf`).
nonisolated enum FLaw {
    static func upperTail(_ x: Double, _ d1: Double, _ d2: Double) -> Double {
        guard x > 0, d1 > 0, d2 > 0 else { return 1 }
        return incompleteBeta(d2 / (d2 + d1 * x), d2 / 2, d1 / 2)
    }

    /// The ratio whose upper tail is `tail`, within 1e-12 of it.
    static func ratio(ofTail tail: Double, _ d1: Double, _ d2: Double) -> Double {
        var low = 0.0, high = 1.0
        while high < 1e12, upperTail(high, d1, d2) > tail { low = high; high *= 2 }
        for _ in 0..<60 where high - low > 1e-12 * high {
            let middle = (low + high) / 2
            if upperTail(middle, d1, d2) > tail { low = middle } else { high = middle }
        }
        return low
    }

    /// The regularised incomplete beta function I_x(a, b), by its continued fraction (Lentz; DLMF 8.17.22).
    static func incompleteBeta(_ x: Double, _ a: Double, _ b: Double) -> Double {
        if x <= 0 { return 0 }
        if x >= 1 { return 1 }
        if x > (a + 1) / (a + b + 2) { return 1 - incompleteBeta(1 - x, b, a) }
        let front = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x)) / a
        let tiny = 1e-300
        var c = 1.0, d = 1 / max(abs(1 - (a + b) * x / (a + 1)), tiny) * (1 - (a + b) * x / (a + 1) < 0 ? -1 : 1), h = d
        for m in 1...2000 {
            let m = Double(m)
            for term in [m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))] {
                d = 1 + term * d; if abs(d) < tiny { d = tiny }; d = 1 / d
                c = 1 + term / c; if abs(c) < tiny { c = tiny }
                h *= d * c
            }
            if abs(d * c - 1) < 1e-15 { break }
        }
        return front * h
    }
}
