#include "functions.hpp"

#include "fixed.hpp"

namespace ash {
namespace {

// ---------------------------------------------------------------------------
// Real functions
// ---------------------------------------------------------------------------

BigInt to_fixed(const Real& x, std::size_t n) {   // rounds towards zero
    long long shift = (x.k + (long long)n).clamp();
    return shift >= 0 ? x.m.raise_limbs((std::size_t)shift) : x.m.drop_limbs((std::size_t)-shift);
}

Real from_fixed(BigInt v, std::size_t n, long long p) {
    return round(Real(std::move(v), -(long long)n), p);
}

Real pi_with(long long digits) {   // correct to at least this many
    std::size_t n = limbs_for(digits) + 1;
    return Real(fixed_pi(n), -(long long)n);
}

void check_size(const Real& x) {
    if (!x.is_zero() && x.top() > MAX_EXACT)
        throw std::length_error("argument is too large for this function");
}

// Is x so small that p digits can't tell f(x) from x?
bool is_tiny(const Real& x, long long p) { return -x.top() > p + 1; }

long long leading_places(const Real& x) {   // zeros after the decimal point, more or less
    return x.is_zero() ? 0 : std::max(0ll, -x.top());
}

Real exp(const Real& x, long long p) {
    if (x.is_zero()) return 1;
    check_size(x);
    // e**x = 10**k * e**r with 0 <= r < ln(10)
    std::size_t n = limbs_for(p + 15), more = limbs_for(std::max(0ll, x.top() + 1));
    auto [k, r] = BigInt::divmod(to_fixed(x, n + more), fixed_ln10(n + more));
    Real y(fixed_exp(r.drop_limbs(more), n), -(long long)n);
    return round(multiply(y, Real::from_decimal(1, k), EXACT), p);
}

Real ln(const Real& x, long long p) {   // x > 0
    // x = y * 10**k with y roughly between 0.3 and 3
    long long length = (long long)x.m.digits();
    BigInt k = x.k.big() * BigInt(LIMB_DIGITS) + BigInt(length - 1);
    Real y = k.is_zero() ? x : Real::from_decimal(x.m, 1 - length);
    if (compare(y, 3) > 0) {
        y = Real::from_decimal(x.m, -length);
        k = k + 1;
    }
    std::size_t n = limbs_for(p + 15);
    if (k.is_zero()) {
        Real d = add(y, -1, EXACT);
        if (d.is_zero()) return 0;
        if (is_tiny(d, p)) return add(d, divide(multiply(d, d, EXACT), -2, p + 5), p);
        n = limbs_for(p + 15 + leading_places(d));   // y is near 1: keep the small digits
    }
    BigInt total = fixed_ln(to_fixed(y, n), n);
    if (!k.is_zero()) {
        std::size_t more = limbs_for((long long)k.digits());
        total = total.raise_limbs(more) + k * fixed_ln10(n + more);
        n += more;
    }
    return from_fixed(std::move(total), n, p);
}

struct Pair {
    Real first, second;
};

Pair sin_cos(const Real& x, long long p) {
    if (x.is_zero()) return {0, 1};
    check_size(x);
    if (is_tiny(x, p)) return {round(x, p), 1};
    long long digits = p + 15 + std::max(x.top(), -x.top());
    for (;;) {
        // |x| = q * pi/2 + r, |r| <= pi/4
        std::size_t n = limbs_for(digits);
        BigInt half_pi = fixed_pi(n + 1).over(2).drop_limbs(1);
        auto [q, r] = BigInt::divmod(to_fixed(x.abs(), n) + half_pi.over(2), half_pi);
        r = r - half_pi.over(2);
        long long have = (long long)r.digits();
        if (have < p + 8) {   // landed near a zero: use more digits
            digits += p + 10 - have;
            continue;
        }
        // Large x needed extra digits only to find r.
        std::size_t keep = limbs_for(p + 15 + (long long)n * LIMB_DIGITS - have);
        if (keep < n) {
            r = r.drop_limbs(n - keep);
            n = keep;
        }
        SinCos at = fixed_sin_cos(r.abs(), n);
        if (r.is_negative()) at.sin = -std::move(at.sin);
        limb quarter = q.is_zero() ? 0 : q[0] % 4;
        if (quarter % 2) {
            std::swap(at.sin, at.cos);
            at.cos = -std::move(at.cos);
        }
        if (quarter >= 2) {
            at.sin = -std::move(at.sin);
            at.cos = -std::move(at.cos);
        }
        if (x.is_negative()) at.sin = -std::move(at.sin);
        return {from_fixed(std::move(at.sin), n, p), from_fixed(std::move(at.cos), n, p)};
    }
}

Real atan_small(const Real& t, long long p) {   // 0 <= t <= 1
    if (t.is_zero()) return 0;
    if (is_tiny(t, p)) return round(t, p);
    std::size_t n = limbs_for(p + 15 + leading_places(t));
    return from_fixed(fixed_atan(to_fixed(t, n), n), n, p);
}

// Angle of the point (x, y), from -pi to pi.
Real atan2(const Real& y, const Real& x, long long p) {
    long long g = p + 10;
    if (y.is_zero()) return x.is_negative() ? pi(p) : Real();
    Real ax = x.abs(), ay = y.abs(), a;
    if (compare(ay, ax) <= 0)
        a = atan_small(divide(ay, ax, g), g);
    else
        a = add(divide(pi_with(g), 2, g), -atan_small(divide(ax, ay, g), g), g);
    if (x.is_negative()) a = add(pi_with(g), -a, g);
    return round(y.is_negative() ? -a : a, p);
}

Pair sinh_cosh(const Real& x, long long p) {
    if (x.is_zero()) return {0, 1};
    if (is_tiny(x, p)) return {round(x, p), 1};
    long long g = p + 10 + leading_places(x);
    Real up = exp(x, g), down = divide(1, up, g);
    return {divide(add(up, -down, g), 2, p), divide(add(up, down, g), 2, p)};
}

Real half_pi(long long p) { return divide(pi_with(p + 10), 2, p); }

Real side(const Real& x, long long p) {   // sqrt(1 - x**2)
    return sqrt(add(1, -multiply(x, x, EXACT), p + 10), p + 10);
}

Real acosh(const Real& x, long long p) {   // x >= 1
    Real d = add(x, -1, p + 10);
    if (d.is_zero()) return 0;
    long long g = p + 10 + leading_places(d);
    Real s = sqrt(add(multiply(x, x, EXACT), -1, g), g);
    return ln(add(x, s, g), p);
}

Real asinh(const Real& x, long long p) {
    if (x.is_zero()) return 0;
    if (is_tiny(x, p)) return round(x, p);
    Real ax = x.abs();
    long long g = p + 10 + leading_places(ax);
    Real s = sqrt(add(multiply(ax, ax, EXACT), 1, g), g), r = ln(add(ax, s, g), p);
    return x.is_negative() ? -r : r;
}

Real atanh(const Real& x, long long p) {   // |x| < 1
    if (x.is_zero()) return 0;
    if (is_tiny(x, p)) return round(x, p);
    long long g = p + 10 + leading_places(x) + leading_places(add(1, -x.abs(), p + 10));
    Real ratio = divide(add(1, x, g), add(1, -x, g), g);
    return divide(ln(ratio, p + 5), 2, p);
}

// ---------------------------------------------------------------------------
// Helpers for complex numbers
// ---------------------------------------------------------------------------

Complex times_i(const Complex& z) { return {-z.im, z.re}; }
Complex over_i(const Complex& z) { return {z.im, -z.re}; }
Complex negative(const Complex& z) { return {-z.re, -z.im}; }

Complex add(const Complex& z, const Complex& w, long long p) {
    return {ash::add(z.re, w.re, p), ash::add(z.im, w.im, p)};
}

// Round, and drop a part that is only rounding noise next to the other. This is
// what lets exp(i*pi) show as -1 rather than -1 + 0.000...01i.
Complex tidy(Complex z, long long p) {
    Complex r{round(std::move(z.re), p), round(std::move(z.im), p)};
    if (p > 3 && !r.re.is_zero() && !r.im.is_zero()) {
        long long gap = top_gap(r.re, r.im);
        if (gap > p - 3)
            r.im = Real();
        else if (-gap > p - 3)
            r.re = Real();
    }
    return r;
}

Complex raw_exp(const Complex& z, long long p) {
    long long g = p + 10;
    Real size = exp(z.re, g);
    if (z.is_real()) return {round(std::move(size), p), Real()};
    Pair at = sin_cos(z.im, g);
    return {multiply(size, at.second, p), multiply(size, at.first, p)};
}

// Digits for a complex inverse function to work with. The extra ones make up
// for what is lost to cancellation near the points where these functions
// misbehave (0, +-1, +-i, huge z).
long long guarded(const Complex& z, long long p) {
    Complex square = multiply(z, z, p + 10);
    long long extra = 20;
    Real size = abs(z, 10);
    if (!size.is_zero()) extra += 2 * std::max(size.top(), -size.top());
    for (int sign : {1, -1}) {
        Complex near = sign > 0 ? square : negative(square);
        extra += leading_places(abs({ash::add(1, near.re, p + 10), near.im}, 10));
    }
    return p + extra;
}

Complex root_product(const Complex& a, const Complex& b, long long g) {
    return multiply(sqrt(a, g), sqrt(b, g), g);
}

const Complex ONE{1, Real()};
const Complex MINUS_ONE{-1, Real()};

}  // namespace

// ---------------------------------------------------------------------------
// The functions
// ---------------------------------------------------------------------------

Real pi(long long p) { return round(pi_with(p + 10), p); }

Complex arg(const Complex& z, long long p) { return {atan2(z.im, z.re, p), Real()}; }

Complex exp(const Complex& z, long long p) {
    if (z.is_real()) return {exp(z.re, p), Real()};
    return tidy(raw_exp(z, p + 5), p);
}

Complex ln(const Complex& z, long long p) {
    if (z.is_zero()) throw std::domain_error("log of zero is undefined");
    if (z.is_real()) return {ln(z.re.abs(), p), atan2(z.im, z.re, p)};
    Real size = add(multiply(z.re, z.re, EXACT), multiply(z.im, z.im, EXACT), 2 * p + 10);
    return {divide(ln(size, p + 5), 2, p), atan2(z.im, z.re, p)};
}

Complex log(const Complex& z, const Complex& base, long long p) {
    Complex bottom = ln(base, p + 10), top = ln(z, p + 10);
    Complex r = divide(top, bottom, p + 5);
    return {round(std::move(r.re), p), round(std::move(r.im), p)};
}

Complex sin(const Complex& z, long long p) {
    if (z.is_real()) return {sin_cos(z.re, p).first, Real()};
    long long g = p + 10;
    Pair at = sin_cos(z.re, g);
    Pair h = sinh_cosh(z.im, g);
    return tidy({multiply(at.first, h.second, EXACT), multiply(at.second, h.first, EXACT)}, p);
}

Complex cos(const Complex& z, long long p) {
    if (z.is_real()) return {sin_cos(z.re, p).second, Real()};
    long long g = p + 10;
    Pair at = sin_cos(z.re, g);
    Pair h = sinh_cosh(z.im, g);
    return tidy({multiply(at.second, h.second, EXACT), -multiply(at.first, h.first, EXACT)}, p);
}

Complex tan(const Complex& z, long long p) {
    long long g = p + 10;
    Pair at = sin_cos(z.re, g);
    if (z.is_real()) return {divide(at.first, at.second, p), Real()};
    Pair h = sinh_cosh(z.im, g);
    Complex top{multiply(at.first, h.second, EXACT), multiply(at.second, h.first, EXACT)};
    Complex bottom{multiply(at.second, h.second, EXACT), -multiply(at.first, h.first, EXACT)};
    return tidy(divide(top, bottom, g), p);
}

Complex sinh(const Complex& z, long long p) {
    if (z.is_real()) return {sinh_cosh(z.re, p).first, Real()};
    return over_i(sin(times_i(z), p));
}

Complex cosh(const Complex& z, long long p) {
    if (z.is_real()) return {sinh_cosh(z.re, p).second, Real()};
    return cos(times_i(z), p);
}

Complex tanh(const Complex& z, long long p) {
    if (!z.is_real()) return over_i(tan(times_i(z), p));
    if (z.re.is_zero() || is_tiny(z.re, p)) return {round(z.re, p), Real()};
    Pair h = sinh_cosh(z.re, p + 10);
    return {divide(h.first, h.second, p), Real()};
}

// For a real input outside the usual range (asin(2), acosh(-3), ...) the answer
// is complex, and matches Python's cmath.

Complex asin(const Complex& z, long long p) {
    const Real& x = z.re;
    if (!z.is_real()) {   // -i * ln(i*z + sqrt(1-z) * sqrt(1+z))
        long long g = guarded(z, p);
        Complex s = root_product(add(ONE, negative(z), g), add(ONE, z, g), g);
        return tidy(over_i(ln(add(times_i(z), s, g), g)), p);
    }
    if (compare(x.abs(), 1) <= 0) return {atan2(x, side(x, p), p), Real()};
    Real quarter = half_pi(p);
    return {x.is_negative() ? -quarter : quarter, acosh(x.abs(), p)};
}

Complex acos(const Complex& z, long long p) {
    const Real& x = z.re;
    if (!z.is_real()) {   // -i * ln(z + i * sqrt(1-z) * sqrt(1+z))
        long long g = guarded(z, p);
        Complex s = root_product(add(ONE, negative(z), g), add(ONE, z, g), g);
        return tidy(over_i(ln(add(z, times_i(s), g), g)), p);
    }
    if (compare(x.abs(), 1) <= 0) return {atan2(side(x, p), x, p), Real()};
    return {x.is_negative() ? pi(p) : Real(), -acosh(x.abs(), p)};
}

Complex atan(const Complex& z, long long p) {
    if (z.is_real()) return {atan2(z.re, 1, p), Real()};
    if (z.re.is_zero() && compare(z.im.abs(), 1) == 0)
        throw std::domain_error("atan(i) and atan(-i) are infinite");
    long long g = guarded(z, p);   // i/2 * (ln(1 - i*z) - ln(1 + i*z))
    Complex w = times_i(z);
    Complex d = add(ln(add(ONE, negative(w), g), g), negative(ln(add(ONE, w, g), g)), g);
    return tidy(divide(times_i(d), {2, Real()}, g), p);
}

Complex asinh(const Complex& z, long long p) {
    if (z.is_real()) return {asinh(z.re, p), Real()};
    return over_i(asin(times_i(z), p));
}

Complex acosh(const Complex& z, long long p) {
    const Real& x = z.re;
    if (!z.is_real()) {   // ln(z + sqrt(z-1) * sqrt(z+1))
        long long g = guarded(z, p);
        Complex s = root_product(add(z, MINUS_ONE, g), add(z, ONE, g), g);
        return tidy(ln(add(z, s, g), g), p);
    }
    if (compare(x, 1) >= 0) return {acosh(x, p), Real()};
    if (compare(x, -1) >= 0) return {Real(), acos(z, p).re};
    return {acosh(x.abs(), p), pi(p)};
}

Complex atanh(const Complex& z, long long p) {
    const Real& x = z.re;
    if (!z.is_real()) {   // (ln(1 + z) - ln(1 - z)) / 2
        long long g = guarded(z, p);
        Complex d = add(ln(add(ONE, z, g), g), negative(ln(add(ONE, negative(z), g), g)), g);
        return tidy(divide(d, {2, Real()}, g), p);
    }
    Real ax = x.abs();
    int c = compare(ax, 1);
    if (c == 0) throw std::domain_error("atanh(1) and atanh(-1) are infinite");
    if (c < 0) return {atanh(x, p), Real()};
    long long g = p + 10 + leading_places(add(ax, -1, p + 10));
    Real ratio = divide(add(ax, 1, g), add(ax, -1, g), g);
    Real re = divide(ln(ratio, p + 5), 2, p);
    return {x.is_negative() ? -re : re, half_pi(p)};
}

Complex root(const Complex& z, const BigInt& n, long long p) {
    if (z.is_zero()) return z;
    long long g = p + 15 + (long long)BigInt(z.re.top()).digits() +
                  (long long)BigInt(z.im.top()).digits();
    Complex exponent = divide(ln(z, g), {Real(n, 0), Real()}, g);
    return exp(exponent, p);
}

Complex power(const Complex& z, const Complex& w, long long p) {
    const Real& n = w.re;
    if (w.is_real() && n.is_whole() && n.top() < 1000) {
        if (!n.is_negative()) return power(z, n.whole(), p);
        if (z.is_zero()) throw DivideByZero("zero can't be raised to a negative power");
        return divide(ONE, power(z, n.whole().abs(), p + 10), p);
    }
    if (z.is_zero()) {
        if (n.sign() > 0) return {};
        throw DivideByZero("zero can't be raised to that power");
    }
    if (w.is_real() && equal(n, Real::from_decimal(5, -1))) return sqrt(z, p);
    // z**w = e**(w * ln(z))
    Complex rough = multiply(w, ln(z, 10), 10);
    long long g = p + 15;
    for (const Real* x : {&rough.re, &rough.im})
        if (!x->is_zero()) g = std::max(g, p + 15 + x->top() + 1);
    return exp(multiply(w, ln(z, g), g), p);
}

}  // namespace ash
