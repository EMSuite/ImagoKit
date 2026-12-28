// SPDX-License-Identifier: GPL-3.0-only
//
//  LevenbergMarquardt.swift (ImagoColumns)
//  MINPACK's Levenberg-Marquardt least squares (`lmder`, `qrfac`, `lmpar`, `qrsolv`), the routine behind `scipy.optimize.leastsq` and so
//  behind the fits HyperSpy runs for Atomap, with SciPy's defaults: ftol = xtol = 1.49012e-8, gtol = 0, factor = 100, the variables
//  scaled by the largest column norms met. The Jacobian is analytic where HyperSpy takes forward differences: the minimum is the same,
//  and a direction the residual does not depend on (the turn of a round Gaussian) stays put instead of following rounding noise.
//
//  One object holds the buffers of a fit and is used again for the next one; it is not shared between threads.
//

import Foundation

nonisolated final class LevenbergMarquardt {
    /// Fills the residuals (m values) and, when asked, the Jacobian (m rows by n columns, column-major) at the parameters.
    typealias Model = (_ parameters: [Double], _ residuals: UnsafeMutableBufferPointer<Double>,
                       _ jacobian: UnsafeMutableBufferPointer<Double>?) -> Void

    private var fvec: [Double] = [], trial: [Double] = [], fjac: [Double] = []
    private static let epsilon = Double.ulpOfOne
    private static let tolerance = 1.49012e-8

    /// Minimises the sum of the squared residuals from `x`. The search ends when it has converged or after SciPy's budget of
    /// evaluations, a Jacobian counted as the n evaluations SciPy spends on one; the last accepted parameters are the answer either way.
    func minimise(_ x: inout [Double], residuals m: Int, _ model: Model) {
        let n = x.count
        precondition(m >= n && n > 0)
        if fvec.count != m { fvec = [Double](repeating: 0, count: m); trial = fvec }
        if fjac.count != m * n { fjac = [Double](repeating: 0, count: m * n) }
        var pivot = [Int](repeating: 0, count: n)
        let zeros = [Double](repeating: 0, count: n)
        var diag = zeros, qtf = zeros, rdiag = zeros, norms = zeros, step = zeros, next = zeros, work = zeros
        let budget = 200 * (n + 1)
        fvec.withUnsafeMutableBufferPointer { fvec in
            trial.withUnsafeMutableBufferPointer { trial in
                fjac.withUnsafeMutableBufferPointer { r in
                    model(x, fvec, nil)
                    var evaluations = 1
                    var fnorm = Self.norm(UnsafeBufferPointer(fvec))
                    var par = 0.0, delta = 0.0, xnorm = 0.0
                    var first = true
                    while true {
                        model(x, trial, r)
                        evaluations += n
                        Self.factorise(m, n, r, &pivot, &rdiag, &norms)
                        if first {
                            for j in 0..<n { diag[j] = norms[j] == 0 ? 1 : norms[j]; work[j] = diag[j] * x[j] }
                            xnorm = Self.norm(work)
                            delta = xnorm == 0 ? 100 : 100 * xnorm
                        }
                        // The first n components of Qᵀ f; `trial` is scratch here.
                        _ = trial.update(fromContentsOf: fvec)
                        for j in 0..<n {
                            let c = j * m
                            if r[c + j] != 0 {
                                var sum = 0.0
                                for i in j..<m { sum += r[c + i] * trial[i] }
                                let t = -sum / r[c + j]
                                for i in j..<m { trial[i] += r[c + i] * t }
                            }
                            r[c + j] = rdiag[j]
                            qtf[j] = trial[j]
                        }
                        var gnorm = 0.0
                        if fnorm != 0 {
                            for j in 0..<n where norms[pivot[j]] != 0 {
                                var sum = 0.0
                                for i in 0...j { sum += r[i + j * m] * (qtf[i] / fnorm) }
                                gnorm = max(gnorm, abs(sum / norms[pivot[j]]))
                            }
                        }
                        if gnorm <= 0 { return }
                        for j in 0..<n { diag[j] = max(diag[j], norms[j]) }
                        var ratio = 0.0
                        repeat {
                            Self.dampedStep(n, m, r, pivot, diag, qtf, delta, &par, &step)
                            for j in 0..<n { step[j] = -step[j]; next[j] = x[j] + step[j]; work[j] = diag[j] * step[j] }
                            let pnorm = Self.norm(work)
                            if first { delta = min(delta, pnorm) }
                            model(next, trial, nil)
                            evaluations += 1
                            let fnorm1 = Self.norm(UnsafeBufferPointer(trial))
                            let actual = 0.1 * fnorm1 < fnorm ? 1 - (fnorm1 / fnorm) * (fnorm1 / fnorm) : -1
                            for j in 0..<n { work[j] = 0 }
                            for j in 0..<n { for i in 0...j { work[i] += r[i + j * m] * step[pivot[j]] } }
                            let t1 = Self.norm(work) / fnorm, t2 = par.squareRoot() * pnorm / fnorm
                            let predicted = t1 * t1 + 2 * t2 * t2
                            let slope = -(t1 * t1 + t2 * t2)
                            ratio = predicted != 0 ? actual / predicted : 0
                            if ratio <= 0.25 {
                                var t = actual >= 0 ? 0.5 : 0.5 * slope / (slope + 0.5 * actual)
                                if 0.1 * fnorm1 >= fnorm || t < 0.1 { t = 0.1 }
                                delta = t * min(delta, pnorm / 0.1)
                                par /= t
                            } else if par == 0 || ratio >= 0.75 {
                                delta = 2 * pnorm
                                par *= 0.5
                            }
                            if ratio >= 1e-4 {
                                for j in 0..<n { x[j] = next[j]; work[j] = diag[j] * x[j] }
                                _ = fvec.update(fromContentsOf: trial)
                                xnorm = Self.norm(work)
                                fnorm = fnorm1
                                first = false
                            }
                            if abs(actual) <= Self.tolerance && predicted <= Self.tolerance && 0.5 * ratio <= 1 { return }
                            if delta <= Self.tolerance * xnorm { return }
                            // A NaN from a hopeless start fails every comparison above, and the budget ends it.
                            if evaluations >= budget { return }
                            if delta <= Self.epsilon * xnorm || gnorm <= Self.epsilon { return }
                        } while !(ratio >= 1e-4)
                    }
                }
            }
        }
    }

    // MARK: the linear algebra

    private static func norm(_ x: [Double]) -> Double { x.withUnsafeBufferPointer { norm($0) } }

    /// The Euclidean norm; scaled by the largest component only when the plain sum of squares would overflow or underflow.
    private static func norm(_ x: UnsafeBufferPointer<Double>) -> Double {
        var sum = 0.0
        for v in x { sum += v * v }
        if sum > 1e-280 && sum < 1e300 { return sum.squareRoot() }
        var largest = 0.0
        for v in x { largest = max(largest, abs(v)) }
        guard largest > 0, largest.isFinite else { return sum == 0 ? largest : sum }
        sum = 0
        for v in x { sum += (v / largest) * (v / largest) }
        return largest * sum.squareRoot()
    }

    /// `qrfac`: Householder QR with column pivoting. R's strict upper triangle and the reflections stay in `a`, its diagonal goes to `rdiag`.
    private static func factorise(_ m: Int, _ n: Int, _ a: UnsafeMutableBufferPointer<Double>, _ pivot: inout [Int],
                                  _ rdiag: inout [Double], _ norms: inout [Double]) {
        func below(_ j: Int, from i: Int) -> Double { norm(UnsafeBufferPointer(rebasing: a[(j * m + i)..<(j * m + m)])) }
        var reference = rdiag
        for j in 0..<n {
            norms[j] = below(j, from: 0)
            rdiag[j] = norms[j]; reference[j] = norms[j]; pivot[j] = j
        }
        for j in 0..<n {
            var largest = j
            for k in j..<n where rdiag[k] > rdiag[largest] { largest = k }
            if largest != j {
                for i in 0..<m { a.swapAt(i + j * m, i + largest * m) }
                rdiag[largest] = rdiag[j]
                reference[largest] = reference[j]
                pivot.swapAt(j, largest)
            }
            let c = j * m
            var length = below(j, from: j)
            if length != 0 {
                if a[c + j] < 0 { length = -length }
                for i in j..<m { a[c + i] /= length }
                a[c + j] += 1
                for k in (j + 1)..<max(n, j + 1) {
                    let d = k * m
                    var sum = 0.0
                    for i in j..<m { sum += a[c + i] * a[d + i] }
                    let t = sum / a[c + j]
                    for i in j..<m { a[d + i] -= t * a[c + i] }
                    if rdiag[k] != 0 {
                        let q = a[d + j] / rdiag[k]
                        rdiag[k] *= max(0, 1 - q * q).squareRoot()
                        let lost = rdiag[k] / reference[k]
                        if 0.05 * lost * lost <= epsilon {
                            rdiag[k] = j + 1 < m ? below(k, from: j + 1) : 0
                            reference[k] = rdiag[k]
                        }
                    }
                }
            }
            rdiag[j] = -length
        }
    }

    /// `lmpar`: the step x that minimises |J x - f| with |D x| within a tenth of `delta`, and the damping that gives it.
    private static func dampedStep(_ n: Int, _ m: Int, _ r: UnsafeMutableBufferPointer<Double>, _ pivot: [Int], _ diag: [Double],
                                   _ qtb: [Double], _ delta: Double, _ par: inout Double, _ x: inout [Double]) {
        let smallest = Double.leastNormalMagnitude
        var a = qtb
        var rank = n
        for j in 0..<n {
            if r[j + j * m] == 0 && rank == n { rank = j }
            if rank < n { a[j] = 0 }
        }
        for j in stride(from: rank - 1, through: 0, by: -1) {
            a[j] /= r[j + j * m]
            for i in 0..<j { a[i] -= r[i + j * m] * a[j] }
        }
        for j in 0..<n { x[pivot[j]] = a[j] }
        var scaled = zip(diag, x).map { $0 * $1 }
        var length = norm(scaled)
        var excess = length - delta
        if excess <= 0.1 * delta { par = 0; return }
        var lower = 0.0
        if rank >= n {
            for j in 0..<n { a[j] = diag[pivot[j]] * (scaled[pivot[j]] / length) }
            for j in 0..<n {
                var sum = 0.0
                for i in 0..<j { sum += r[i + j * m] * a[i] }
                a[j] = (a[j] - sum) / r[j + j * m]
            }
            let t = norm(a)
            lower = excess / delta / t / t
        }
        for j in 0..<n {
            var sum = 0.0
            for i in 0...j { sum += r[i + j * m] * qtb[i] }
            a[j] = sum / diag[pivot[j]]
        }
        let gradient = norm(a)
        var upper = gradient / delta
        if upper == 0 { upper = smallest / min(delta, 0.1) }
        par = min(max(par, lower), upper)
        if par == 0 { par = gradient / length }
        var sdiag = [Double](repeating: 0, count: n)
        for iteration in 1...10 {
            if par == 0 { par = max(smallest, 0.001 * upper) }
            let root = par.squareRoot()
            solveDamped(n, m, r, pivot, diag.map { root * $0 }, qtb, &x, &sdiag)
            scaled = zip(diag, x).map { $0 * $1 }
            length = norm(scaled)
            let previous = excess
            excess = length - delta
            if abs(excess) <= 0.1 * delta || (lower == 0 && excess <= previous && previous < 0) || iteration == 10 { return }
            for j in 0..<n { a[j] = diag[pivot[j]] * (scaled[pivot[j]] / length) }
            for j in 0..<n {
                a[j] /= sdiag[j]
                for i in (j + 1)..<max(n, j + 1) { a[i] -= r[i + j * m] * a[j] }
            }
            let t = norm(a)
            let correction = excess / delta / t / t
            if excess > 0 { lower = max(lower, par) }
            if excess < 0 { upper = min(upper, par) }
            par = max(lower, par + correction)
        }
    }

    /// `qrsolv`: least squares of (R; D) by Givens rotations. The strict lower triangle of `r` receives the transposed factor.
    private static func solveDamped(_ n: Int, _ m: Int, _ r: UnsafeMutableBufferPointer<Double>, _ pivot: [Int], _ d: [Double],
                                    _ qtb: [Double], _ x: inout [Double], _ sdiag: inout [Double]) {
        var work = qtb
        for j in 0..<n {
            for i in j..<n { r[i + j * m] = r[j + i * m] }
            x[j] = r[j + j * m]
        }
        for j in 0..<n {
            if d[pivot[j]] != 0 {
                for k in j..<n { sdiag[k] = 0 }
                sdiag[j] = d[pivot[j]]
                var extra = 0.0
                for k in j..<n where sdiag[k] != 0 {
                    let rkk = r[k + k * m]
                    let sine: Double, cosine: Double
                    if abs(rkk) < abs(sdiag[k]) {
                        let cotangent = rkk / sdiag[k]
                        sine = 0.5 / (0.25 + 0.25 * cotangent * cotangent).squareRoot()
                        cosine = sine * cotangent
                    } else {
                        let tangent = sdiag[k] / rkk
                        cosine = 0.5 / (0.25 + 0.25 * tangent * tangent).squareRoot()
                        sine = cosine * tangent
                    }
                    r[k + k * m] = cosine * rkk + sine * sdiag[k]
                    let t = cosine * work[k] + sine * extra
                    extra = -sine * work[k] + cosine * extra
                    work[k] = t
                    for i in (k + 1)..<max(n, k + 1) {
                        let u = cosine * r[i + k * m] + sine * sdiag[i]
                        sdiag[i] = -sine * r[i + k * m] + cosine * sdiag[i]
                        r[i + k * m] = u
                    }
                }
            }
            sdiag[j] = r[j + j * m]
            r[j + j * m] = x[j]
        }
        var rank = n
        for j in 0..<n {
            if sdiag[j] == 0 && rank == n { rank = j }
            if rank < n { work[j] = 0 }
        }
        for j in stride(from: rank - 1, through: 0, by: -1) {
            var sum = 0.0
            for i in (j + 1)..<max(rank, j + 1) { sum += r[i + j * m] * work[i] }
            work[j] = (work[j] - sum) / sdiag[j]
        }
        for j in 0..<n { x[pivot[j]] = work[j] }
    }
}
