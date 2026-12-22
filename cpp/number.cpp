#include "number.hpp"

namespace ash {

Exponent::Exponent(BigInt&& x) : small_(0) {
    if (x.size() <= 1 && (x.is_zero() || x[0] <= (limb)LIMIT))
        small_ = x.is_zero() ? 0 : x.is_negative() ? -(long long)x[0] : (long long)x[0];
    else
        big_ = std::make_unique<BigInt>(std::move(x));
}

Exponent Exponent::half() const {
    if (big_) return Exponent(BigInt::divmod(*big_, 2).first);
    return Exponent(small_ / 2);
}

// ---------------------------------------------------------------------------
// Real numbers
// ---------------------------------------------------------------------------

namespace {

Real rounded(BigInt&& m, Exponent&& k, long long p, Round to, bool more = false) {
    Cut how = to == Round::nearest                        ? Cut::nearest
              : (to == Round::up) != m.is_negative() ? Cut::outwards
                                                     : Cut::inwards;
    std::size_t dropped = p == EXACT ? m.strip() : m.round_digits((std::size_t)p, more, how);
    if (m.is_zero()) return Real();
    return Real::raw(std::move(m), dropped ? k + (long long)dropped : std::move(k));
}

int trailing_zeros(limb x) {   // of a nonzero limb, in decimal
    int n = 0;
    for (; x % 10 == 0; x /= 10) n++;
    return n;
}

}  // namespace

long long top_gap(const Real& x, const Real& y) {
    return (x.k - y.k).clamp() * LIMB_DIGITS + (long long)x.m.digits() -
           (long long)y.m.digits();
}

Real::Real(BigInt mantissa, Exponent exponent) {
    *this = rounded(std::move(mantissa), std::move(exponent), EXACT, Round::nearest);
}

Real Real::from_decimal(const BigInt& m, const BigInt& e) {
    auto [k, shift] = BigInt::divmod(e, LIMB_DIGITS);
    if (shift.is_zero()) return Real(m, Exponent(std::move(k)));
    return Real(m.raise_digits((std::size_t)shift[0]), Exponent(std::move(k)));
}

std::pair<BigInt, BigInt> Real::decimal() const {
    if (is_zero()) return {};
    int zeros = trailing_zeros(m[0]);
    BigInt short_m = m;
    if (zeros) {
        BigInt unit = BigInt(1).raise_digits((std::size_t)zeros);
        short_m = BigInt::divmod(m, unit).first;   // no remainder, so rounding down is harmless
    }
    return {std::move(short_m), k.big() * BigInt(LIMB_DIGITS) + BigInt(zeros)};
}

long long Real::bottom() const {
    return is_zero() ? 0 : k.clamp() * LIMB_DIGITS + trailing_zeros(m[0]);
}

Real round(Real x, long long p, Round to) {
    if (p == EXACT || (long long)x.m.digits() <= p) return x;
    return rounded(std::move(x.m), std::move(x.k), p, to);
}

Real add(const Real& x, const Real& y, long long p, Round to) {
    if (x.is_zero()) return round(y, p, to);
    if (y.is_zero()) return round(x, p, to);
    if (p != EXACT) {
        if (top_gap(x, y) < 0) return add(y, x, p, to);
        // If y is far too small to matter, a tiny stand-in rounds the same way
        // and avoids building a gigantic number. floor counts limbs from x.k.
        long long last = (long long)x.m.digits() - p - 4;    // well below the last digit kept
        long long floor = (last < 0 ? -(long long)limbs_for(-last) : 0) - 1;
        long long y_top = (y.k - x.k).clamp() * LIMB_DIGITS + (long long)y.m.digits() - 1;
        if (y_top < floor * LIMB_DIGITS)
            return rounded(x.m.raise_limbs((std::size_t)-floor) + BigInt(y.sign()),
                           x.k + floor, p, to);
    }
    long long gap = (x.k - y.k).clamp();
    if (gap == 0) return rounded(x.m + y.m, Exponent(x.k), p, to);
    if (gap > 0) return rounded(x.m.raise_limbs((std::size_t)gap) + y.m, Exponent(y.k), p, to);
    return rounded(x.m + y.m.raise_limbs((std::size_t)-gap), Exponent(x.k), p, to);
}

Real multiply(const Real& x, const Real& y, long long p, Round to) {
    if (x.is_zero() || y.is_zero()) return Real();
    return rounded(x.m * y.m, x.k + y.k, p, to);
}

Real divide(const Real& x, const Real& y, long long p, Round to) {
    if (y.is_zero()) throw DivideByZero();
    if (x.is_zero()) return Real();
    if (x.is_whole() && y.is_whole() && x.top() <= MAX_EXACT && top_gap(x, y) >= 0) {
        auto [q, r] = BigInt::divmod(x.whole(), y.whole());
        if (r.is_zero()) return Real(std::move(q), 0);
    }
    std::size_t shift = limbs_for(p + 3 + (long long)y.m.digits() - (long long)x.m.digits());
    auto [q, r] = BigInt::divmod(x.m.abs().raise_limbs(shift), y.m.abs());
    if (x.is_negative() != y.is_negative()) q = -std::move(q);
    return rounded(std::move(q), x.k - y.k - (long long)shift, p, to, !r.is_zero());
}

Real sqrt(const Real& x, long long p, Round to) {
    if (x.is_zero()) return Real();
    std::size_t shift = limbs_for(2 * (p + 3) - (long long)x.m.digits());
    if ((x.k - (long long)shift).is_odd()) shift++;
    BigInt m = x.m.raise_limbs(shift), r = m.isqrt();
    bool more = BigInt::compare(r * r, m) != 0;
    return rounded(std::move(r), (x.k - (long long)shift).half(), p, to, more);
}

int compare(const Real& x, const Real& y) {
    int sx = x.sign(), sy = y.sign();
    if (sx != sy) return sx < sy ? -1 : 1;
    if (sx == 0) return 0;
    if (long long gap = top_gap(x, y)) return gap > 0 ? sx : -sx;
    // The leading limbs line up now. Whatever is left over in one is not zero.
    std::size_t n = x.m.size(), m = y.m.size();
    for (std::size_t i = 1; i <= std::min(n, m); i++)
        if (x.m[n - i] != y.m[m - i]) return x.m[n - i] < y.m[m - i] ? -sx : sx;
    return n == m ? 0 : n < m ? -sx : sx;
}

bool equal(const Real& x, const Real& y) {
    return x.k == y.k && BigInt::compare(x.m, y.m) == 0;
}

std::pair<Real, Real> divmod(const Real& x, const Real& y) {
    if (y.is_zero()) throw DivideByZero();
    long long apart = x.bottom() - y.bottom();
    if (apart > MAX_EXACT || apart < -MAX_EXACT)
        throw std::length_error("numbers are too far apart in size for // and %");
    long long gap = (x.k - y.k).clamp();
    auto [q, r] = gap >= 0 ? BigInt::divmod(x.m.raise_limbs((std::size_t)gap), y.m)
                           : BigInt::divmod(x.m, y.m.raise_limbs((std::size_t)-gap));
    return {Real(std::move(q), 0), Real(std::move(r), gap >= 0 ? y.k : x.k)};
}

// ---------------------------------------------------------------------------
// Complex numbers. The steps and the extra digits are those of the Python
// version, so that both give the same digits.
// ---------------------------------------------------------------------------

Complex plus(const Complex& z, const Complex& w, long long p) {
    return {plus(z.re, w.re, p), plus(z.im, w.im, p)};
}

Complex minus(const Complex& z, const Complex& w, long long p) {
    return {plus(z.re, -w.re, p), plus(z.im, -w.im, p)};
}

Complex times(const Complex& z, const Complex& w, long long p) {
    return multiply(z, w, multiplies_exactly(z, w) ? EXACT : p);
}

Complex negative(const Complex& z) { return {-z.re, -z.im}; }

Complex multiply(const Complex& z, const Complex& w, long long p) {
    if (z.is_real() && w.is_real()) return {multiply(z.re, w.re, p), Real()};
    return {add(multiply(z.re, w.re, EXACT), -multiply(z.im, w.im, EXACT), p),
            add(multiply(z.re, w.im, EXACT), multiply(z.im, w.re, EXACT), p)};
}

Complex divide(const Complex& z, const Complex& w, long long p) {
    if (w.is_real()) return {divide(z.re, w.re, p), divide(z.im, w.re, p)};
    long long g = p + 10;
    Real size = add(multiply(w.re, w.re, EXACT), multiply(w.im, w.im, EXACT), g);
    Real re = add(multiply(z.re, w.re, EXACT), multiply(z.im, w.im, EXACT), g);
    Real im = add(multiply(z.im, w.re, EXACT), -multiply(z.re, w.im, EXACT), g);
    return {divide(re, size, p), divide(im, size, p)};
}

Real abs(const Complex& z, long long p) {
    if (z.is_real()) return round(z.re.abs(), p);
    return sqrt(add(multiply(z.re, z.re, EXACT), multiply(z.im, z.im, EXACT), 2 * p + 10), p);
}

Complex sqrt(const Complex& z, long long p) {
    if (z.is_real()) {
        if (z.re.is_negative()) return {Real(), sqrt(-z.re, p)};
        return {sqrt(z.re, p), Real()};
    }
    long long g = p + 10;
    Real t = sqrt(divide(add(z.re.abs(), abs(z, g), g), 2, g), g);
    Real other = divide(z.im.abs(), multiply(t, 2, EXACT), g);
    if (z.re.is_negative()) std::swap(t, other);
    if (z.im.is_negative()) other = -std::move(other);
    return {round(std::move(t), p), round(std::move(other), p)};
}

Complex power(Complex z, BigInt n, long long p) {
    long long g = p + 10 + (long long)n.digits();
    if (z.re.is_whole() && z.im.is_whole()) {
        long long longest = std::max(z.re.is_zero() ? 0 : z.re.top() + 1,
                                     z.im.is_zero() ? 0 : z.im.top() + 1);
        if (longest == 0 ||
            (longest <= MAX_EXACT && BigInt::compare(n, MAX_EXACT / longest) <= 0))
            g = p = EXACT;
    }
    Complex r{1, Real()};
    while (!n.is_zero()) {
        if (n.is_odd()) r = multiply(r, z, g);
        n = n.over(2);
        if (!n.is_zero()) z = multiply(z, z, g);
    }
    return {round(std::move(r.re), p), round(std::move(r.im), p)};
}

}  // namespace ash
