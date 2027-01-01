#include "box.hpp"
#include "float_math.hpp"

#include <cmath>

namespace ash {
namespace {

const Real& least(const Real& x, const Real& y) { return compare(x, y) <= 0 ? x : y; }
const Real& most(const Real& x, const Real& y) { return compare(x, y) >= 0 ? x : y; }

Interval hull(const Interval& x, const Interval& y) {
    return {least(x.lower, y.lower), most(x.upper, y.upper)};
}

Interval point(const Real& x) { return {x, x}; }
Interval halved(const Interval& x, long long p) { return divide(x, point(2), p); }
Interval squared(const Interval& x, long long p) { return power(x, point(2), p); }

Interval size_squared(const Box& z, long long p) {
    return plus(squared(z.re, p), squared(z.im, p), p);
}

// The angle of the point (x, y), which isn't 0 or a negative number.
Interval angle(const Real& x, const Real& y, long long p) {
    if (y.is_zero()) return {};
    if (x.sign() > 0 && compare(y.abs(), x) <= 0) return atan(divide(point(y), point(x), p), p);
    Interval quarter = halved(pi_interval(p), p);
    if (y.is_negative()) quarter = negative(quarter);
    return minus(quarter, atan(divide(point(x), point(y), p), p), p);
}

// The real part of sqrt(x + iy).
Interval root_part(const Real& x, const Real& y, long long p) {
    if (y.is_zero()) return x.sign() > 0 ? sqrt(point(x), p) : Interval();
    Interval length = sqrt(size_squared({point(x), point(y)}, p), p);
    if (x.sign() >= 0) return sqrt(halved(plus(length, point(x), p), p), p);
    Interval twice = times(minus(length, point(x), p), point(2), p);
    return divide(point(y.abs()), sqrt(twice, p), p);
}

}  // namespace

Box negative(const Box& z) { return {negative(z.re), negative(z.im)}; }

Box plus(const Box& z, const Box& w, long long p) {
    return {plus(z.re, w.re, p), plus(z.im, w.im, p)};
}

Box minus(const Box& z, const Box& w, long long p) { return plus(z, negative(w), p); }

Box times(const Box& z, const Box& w, long long p) {
    if (w.is_real()) return {times(z.re, w.re, p), times(z.im, w.re, p)};
    if (z.is_real()) return times(w, z, p);
    return {minus(times(z.re, w.re, p), times(z.im, w.im, p), p),
            plus(times(z.re, w.im, p), times(z.im, w.re, p), p)};
}

Box times(const Box& z, long long n, long long p) {
    if (n == 1) return z;
    return {times(z.re, point(n), p), times(z.im, point(n), p)};
}

Box square(const Box& z, long long p) {
    if (z.is_real()) return {squared(z.re, p), {}};
    return {minus(squared(z.re, p), squared(z.im, p), p),
            times(times(z.re, z.im, p), point(2), p)};
}

Box divide(const Box& z, const Box& w, long long p) {
    if (w.has_zero())
        throw DivideByZero(w.is_zero() ? "division by zero"
                                       : "division by an interval that contains 0");
    if (w.is_real()) return {divide(z.re, w.re, p), divide(z.im, w.re, p)};
    Interval size = size_squared(w, p + 5);
    Box top = times(z, {w.re, negative(w.im)}, p + 5);
    return {divide(top.re, size, p), divide(top.im, size, p)};
}

Box exp(const Box& z, long long p) {
    Interval size = exp(z.re, p);
    if (z.is_real()) return {std::move(size), {}};
    return {times(size, cos(z.im, p), p), times(size, sin(z.im, p), p)};
}

std::pair<Box, Box> sin_cos(const Box& z, long long p) {
    Interval s = sin(z.re, p), c = cos(z.re, p);
    if (z.is_real()) return {{std::move(s), {}}, {std::move(c), {}}};
    Interval sh = sinh(z.im, p), ch = cosh(z.im, p);
    return {{times(s, ch, p), times(c, sh, p)}, {times(c, ch, p), negative(times(s, sh, p))}};
}

Box ln(const Box& z, long long p, Edge edge) {
    if (z.has_zero()) throw std::domain_error("log is infinite at 0");
    if (z.im.has_zero() && z.re.lower.is_negative()) {
        if (edge != Edge::constant || !z.is_real())
            throw std::domain_error("log jumps at the negative numbers");
        return {ln(negative(z.re), p), pi_interval(p)};
    }
    Interval turn;
    if (!z.is_real()) {
        turn = angle(z.re.lower, z.im.lower, p);
        if (!z.is_point()) {
            turn = hull(turn, angle(z.re.upper, z.im.upper, p));
            turn = hull(turn, angle(z.re.lower, z.im.upper, p));
            turn = hull(turn, angle(z.re.upper, z.im.lower, p));
        }
    }
    if (z.is_real()) return {ln(z.re, p), {}};
    return {halved(ln(size_squared(z, p), p), p), std::move(turn)};
}

Box sqrt(const Box& z, long long p, Edge edge) {
    if (z.im.has_zero() && z.re.lower.sign() <= 0) {
        if (edge == Edge::constant && z.is_real() && z.re.upper.sign() <= 0)
            return {{}, sqrt(negative(z.re), p)};
        if (edge == Edge::none || z.re.lower.is_negative())
            throw std::domain_error(z.has_zero() ? "a root has no slope at 0"
                                                 : "sqrt jumps at the negative numbers");
    }
    if (z.is_real()) return {sqrt(z.re, p), {}};
    // The real part goes up with x and with |y|. The imaginary part of
    // sqrt(x + iy) is the real part of sqrt(-x + iy), with the sign of y.
    Interval height = abs(z.im);
    Real left = -z.re.upper, right = -z.re.lower;
    Interval re = hull(root_part(z.re.lower, height.lower, p), root_part(z.re.upper, height.upper, p));
    auto size = [&](const Real& closest, const Real& farthest) {
        return hull(root_part(left, closest, p), root_part(right, farthest, p));
    };
    if (z.im.lower.sign() >= 0) return {std::move(re), size(height.lower, height.upper)};
    if (z.im.upper.sign() <= 0) return {std::move(re), negative(size(height.lower, height.upper))};
    return {std::move(re), hull(negative(size(Real(), -z.im.lower)), size(Real(), z.im.upper))};
}

Box hull(const Box& z, const Box& w) { return {hull(z.re, w.re), hull(z.im, w.im)}; }

bool overlap(const Interval& x, const Interval& y) {
    return compare(x.lower, y.upper) <= 0 && compare(y.lower, x.upper) <= 0;
}
bool overlap(const Box& z, const Box& w) { return overlap(z.re, w.re) && overlap(z.im, w.im); }

bool inside(const Box& z, const Box& w) {
    auto in = [](const Interval& x, const Interval& y) {
        return compare(x.lower, y.lower) >= 0 && compare(x.upper, y.upper) <= 0;
    };
    return in(z.re, w.re) && in(z.im, w.im);
}

Box rounded(const Box& z, long long p) {
    auto shorter = [p](const Interval& x) -> Interval {
        return {round(x.lower, p, Round::down), round(x.upper, p, Round::up)};
    };
    return {shorter(z.re), shorter(z.im)};
}

Box around(const Complex& center, const Real& r) {
    auto side = [&](const Real& x) -> Interval {
        long long p = SHORT + std::max(0ll, x.is_zero() || r.is_zero() ? 0 : top_gap(x, r));
        return {add(x, -r, p, Round::down), add(x, r, p, Round::up)};
    };
    return {side(center.re), side(center.im)};
}

Complex middle(const Box& z, long long p) {
    auto half = [p](const Interval& x) {
        return x.is_point() ? round(x.lower, p) : divide(add(x.lower, x.upper, EXACT), 2, p);
    };
    return {half(z.re), half(z.im)};
}

Real largest(const Box& z) {
    Real x = abs(z.re).upper, y = abs(z.im).upper;
    if (y.is_zero()) return round(x, SHORT, Round::up);
    if (x.is_zero()) return round(y, SHORT, Round::up);
    return sqrt(up_plus(up_times(x, x), up_times(y, y)), SHORT, Round::up);
}

Real smallest(const Box& z) {
    Real x = abs(z.re).lower, y = abs(z.im).lower;
    if (y.is_zero()) return round(x, SHORT, Round::down);
    if (x.is_zero()) return round(y, SHORT, Round::down);
    return sqrt(add(down_times(x, x), down_times(y, y), SHORT, Round::down), SHORT, Round::down);
}

Real power_of_ten(long long n) { return Real::from_decimal(1, n); }

double log10_of(const Real& x) {
    const BigInt& m = x.m;
    double value = 0;
    for (std::size_t i = m.size(), n = 0; i-- > 0 && n < 3; n++)
        value += (double)m[i] * flt::pow(1e19, -(double)n);
    return flt::log10(value) + 19.0 * (double)(m.size() - 1) + 19.0 * (double)x.k.clamp();
}

}  // namespace ash
