// The integrals behind American options. The formulas are in ashmath/stochastic_calculus/early_exercise.py.
#include <algorithm>
#include <cmath>

#include "float_math.hpp"
#include "parallel.hpp"
#include "special.hpp"

namespace ash {
namespace {

Real times(const Real& a, const Real& b, long long p) { return multiply(a, b, p); }
Real exp_of(const Real& x, long long p) { return exp({x, Real()}, p).re; }

Real exp_less_1(const Real& x, long long p) {   // without losing digits where x is small
    if (x.is_zero()) return x;
    if (x.top() >= -1) return add(exp_of(x, p + 3), -1, p);
    Real total = x, term = x;
    for (long long k = 2; term.top() > x.top() - p - 2; k++) {
        term = divide(times(term, x, p), k, p);
        total = add(total, term, p);
    }
    return total;
}

// erf(x), where bell is e**(-x**2)
Real erf_of(const Real& x, const Real& bell, const Real& two_over_root_pi, long long p) {
    if (x.is_zero()) return x;
    if (bell.is_zero() || bell.top() < -p - 3) return x.is_negative() ? -1 : 1;
    Real square = times(x, x, p);
    Complex three_halves{Real::from_decimal(15, -1), Real()};
    Real sum = hypergeometric({{1, Real()}}, {three_halves}, {square, Real()}, 1000000, p).value.re;
    return times(times(two_over_root_pi, x, p), times(bell, sum, p), p);
}

}  // namespace

std::vector<std::pair<Real, Real>> exercise_sums(const ExerciseSums& s, long long p) {
    std::vector<std::pair<Real, Real>> out(s.log_times.size());
    std::vector<double> rough_ends;
    for (const Real& end : s.ends) rough_ends.push_back(rough_double(end));
    Real half = Real::from_decimal(5, -1), root_half = sqrt(half, p);
    Real front = divide(2, sqrt(pi(p), p), p);
    double work = 20e3 * (double)(out.size() * s.y.size()) * (s.dividend.is_zero() ? 1 : 2);
    in_parallel(out.size(), work, [&](std::size_t i) {
        std::vector<std::vector<Real>> spots(s.pieces.size());
        std::vector<std::size_t> wanted;
        for (const Real& log_rest : s.logs) {
            Real x = add(1, -divide(add(s.log_times[i], log_rest, p), 2, p), p);
            Real at = ln({x, Real()}, p).re;
            double rough = rough_double(at);
            std::size_t piece = 0;
            while (piece + 1 < s.pieces.size() && rough_ends[piece + 1] <= rough) piece++;
            const Real &low = s.ends[piece], &high = s.ends[piece + 1];
            Real z = add(divide(times(add(at, -low, p), 2, p), add(high, -low, p), p), -1, p);
            if (compare(z, 1) > 0) z = 1;
            if (compare(z, -1) < 0) z = -1;
            spots[piece].push_back(std::move(z));
            wanted.push_back(piece);
        }
        std::vector<std::vector<Real>> values(s.pieces.size());
        std::vector<std::size_t> next(s.pieces.size());
        for (std::size_t j = 0; j < spots.size(); j++)
            if (!spots[j].empty()) values[j] = chebyshev_sums(s.pieces[j], spots[j], p);
        const Real &a = s.a[i], &root = s.root_times[i];
        Real grow = times(s.volatility, root, p), move = times(s.drift, root, p);
        Real decline = times(s.dividend, times(root, root, p), p), right, left;
        for (std::size_t m = 0; m < s.y.size(); m++) {
            const Real& b = values[wanted[m]][next[wanted[m]]++];
            const Real& y = s.y[m];
            Real step = times(s.roots[m], b, p), d;
            if (!y.is_zero()) d = add(divide(add(step, -a, p), y, p), times(move, y, p), p);
            Real price = add(s.fixed, times(s.above, exp_less_1(times(grow, step, p), p), p), p);
            Real bell = exp_of(-times(times(d, d, p), half, p), p);
            if (s.dividend.is_zero()) {
                right = add(right, times(times(s.weights[m], bell, p), price, p), p);
                continue;
            }
            Real decay = times(s.weights[m], exp_of(-times(decline, times(y, y, p), p), p), p);
            right = add(right, times(times(decay, bell, p), price, p), p);
            left = add(left, times(times(decay, y, p), erf_of(times(d, root_half, p), bell, front, p), p), p);
        }
        out[i] = {std::move(right), times(times(left, decline, p), half, p)};
    });
    return out;
}

std::vector<double> exercise_slopes(const ExerciseSlopes& e) {
    const std::vector<double>& factors = e.pieces[0];
    std::size_t n = factors.size();
    double low = e.ends[0], length = e.ends[1] - low, mu = e.drift * e.volatility, v = e.volatility, q = e.dividend;
    std::vector<double> out(e.places.size() * (n + 1));
    auto polynomials = [n](double z, double* t) {
        t[0] = 1;
        if (n > 1) t[1] = z;
        for (std::size_t j = 2; j < n; j++) t[j] = 2 * z * t[j - 1] - t[j - 2];
    };
    auto bell = [](double x) { return flt::exp(-x * x / 2) * 0.3989422804014327; };
    constexpr double ROOT_HALF = 0.7071067811865476;
    double work = 40.0 * (double)(e.places.size() * e.y.size()) * (double)(n + 10);
    in_parallel(e.places.size(), work, [&](std::size_t i) {
        std::vector<double> here(n), there(n), left_slope(n), right_slope(n);
        polynomials(e.places[i], here.data());
        double log_time = -2 * flt::expm1(low + (e.places[i] + 1) / 2 * length);
        double root = flt::exp((e.log_time + log_time) / 2), a = 0;
        for (std::size_t j = 0; j < n; j++) a += factors[j] * here[j];
        double decay = flt::exp(-q * root * root);
        double d = e.gap == 0 ? -a + mu * root / v : (e.gap / root - v * a + mu * root) / v;
        double left = decay * flt::erfc(-d * ROOT_HALF) / 2 - flt::expm1(-q * root * root) / 2, right = 0;
        for (std::size_t j = 0; j < n; j++) left_slope[j] = -decay * bell(d) * here[j];
        for (std::size_t m = 0; m < e.y.size(); m++) {
            double y = e.y[m], rest = e.roots[m];
            double s = flt::log1p(-(log_time + e.logs[m]) / 2), b = 0;
            std::size_t piece = 0;
            while (piece + 1 < e.pieces.size() && e.ends[piece + 1] <= s) piece++;
            double z = 2 * (s - e.ends[piece]) / (e.ends[piece + 1] - e.ends[piece]) - 1;
            z = std::max(-1.0, std::min(1.0, z));
            if (piece == 0) {
                polynomials(z, there.data());
                for (std::size_t j = 0; j < n; j++) b += factors[j] * there[j];
            } else {
                std::fill(there.begin(), there.end(), 0.0);
                double back = 0;
                const std::vector<double>& c = e.pieces[piece];
                for (std::size_t j = c.size(); j-- > 1;) {
                    double next = 2 * z * b - back + c[j];
                    back = b;
                    b = next;
                }
                b = z * b - back + c[0];
            }
            d = y == 0 ? 0 : -(a - rest * b) / y + mu * root * y / v;
            double x = v * root * rest * b, price = e.fixed + e.above * flt::expm1(x);
            double weight = flt::exp(-q * root * root * y * y) * e.weights[m];
            double size = weight * bell(d) * root;
            right += size * price / v;
            if (q != 0) left += q * root * root * y * weight * (flt::erfc(-d * ROOT_HALF) / 2 - 0.5);
            double by_d = -size * price / v * d, by_b = size * e.above * flt::exp(x) * root * rest;
            double left_by_d = q * root * y * size;
            for (std::size_t j = 0; j < n; j++) {
                double change = y == 0 ? 0 : -(here[j] - rest * there[j]) / y;
                right_slope[j] += by_d * change + by_b * there[j];
                left_slope[j] += left_by_d * change;
            }
        }
        double* row = out.data() + i * (n + 1);
        for (std::size_t j = 0; j < n; j++) row[j] = left_slope[j] / left - right_slope[j] / right;
        row[n] = flt::log(left / right);
    });
    return out;
}

}  // namespace ash
