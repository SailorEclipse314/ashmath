#include "special.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

#include "binary.hpp"
#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {

double rough_double(const Real& x) {
    if (x.is_zero()) return 0;
    long long top = x.top();
    if (top < -300) return 0;
    if (top > 300) return x.is_negative() ? -1e300 : 1e300;
    double r = 0;
    for (std::size_t i = x.m.size(), used = 0; i-- && used < 2; used++)
        r += (double)x.m[i] * flt::pow(10.0, (double)(((long long)i + x.k.clamp()) * LIMB_DIGITS));
    return x.is_negative() ? -r : r;
}

namespace {

const Complex ONE{1, Real()};
constexpr double PI = 3.14159265358979323846;

Complex whole(long long n) { return {n, Real()}; }

constexpr long long NOTHING = -(1ll << 62);

// The power of ten of the leading digit, for comparing sizes roughly.
long long top_of(const Complex& z) {
    long long top = NOTHING;
    if (!z.re.is_zero()) top = z.re.top();
    if (!z.im.is_zero()) top = std::max(top, z.im.top());
    return top;
}

Real size_of(const Complex& z) {   // to a few digits
    if (z.is_real()) return round(z.re.abs(), 20);
    return abs({round(z.re, 20), round(z.im, 20)}, 20);
}

Complex shifted(const Complex& z, long long n, long long p) { return {plus(z.re, n, p), z.im}; }

// The angle of z, for z near or in the right half plane.
double angle(const Complex& z) {
    long long top = top_of(z);
    if (z.is_real() || top == NOTHING) return z.re.is_negative() ? PI : 0;
    Real scale = Real::from_decimal(1, -top);
    return flt::atan2(rough_double(multiply(z.im, scale, 20)), rough_double(multiply(z.re, scale, 20)));
}

// ---------------------------------------------------------------------------
// Bernoulli numbers, from the tangent numbers T: B_2k is
// +-2k T_k / (4**k (4**k - 1)) (R. Brent and D. Harvey, 2011).
// ---------------------------------------------------------------------------

struct Bernoulli {
    std::vector<BigInt> tangents;   // T_1, T_2, ...
    std::vector<Real> values;       // B_2, B_4, ... to so many digits
    std::vector<long long> digits;
};

}  // namespace

std::vector<BigInt> tangent_numbers(std::size_t n) {
    std::vector<BigInt> t(n + 1);
    if (n) t[1] = 1;
    for (std::size_t k = 2; k <= n; k++) t[k] = t[k - 1] * BigInt((long long)k - 1);
    for (std::size_t k = 2; k <= n; k++) {
        check_interrupt();
        for (std::size_t j = k; j <= n; j++)
            t[j] = BigInt::combine(t[j - 1], j - k, t[j], j - k + 2);
    }
    t.erase(t.begin());
    return t;
}

Real bernoulli(std::size_t k, long long p) {
    static Bernoulli table;
    static std::mutex lock;   // the zeros of zeta are polished on several threads
    std::lock_guard<std::mutex> hold(lock);
    if (table.tangents.size() < k) {
        std::size_t n = std::max(k, table.tangents.size() * 3 / 2 + 30);
        table.tangents = tangent_numbers(n);
        table.values.resize(n);
        table.digits.resize(n);
    }
    if (table.digits[k - 1] < p) {
        BigInt power = 1;
        for (std::size_t i = 0; i < k; i += 30)
            power = power * BigInt(1ll << (2 * std::min<std::size_t>(30, k - i)));
        Real top(table.tangents[k - 1] * BigInt((long long)(k % 2 ? 2 * k : 0) -
                                                (long long)(k % 2 ? 0 : 2 * k)), 0);
        table.values[k - 1] = divide(top, Real(power * (power - BigInt(1)), 0), p);
        table.digits[k - 1] = p;
    }
    return table.values[k - 1];
}

// ---------------------------------------------------------------------------
// Gamma, by Stirling's series after moving z up to where that is accurate
// ---------------------------------------------------------------------------

namespace {

struct Moved {
    Complex log;        // log Gamma(z + n)
    Complex product;    // z (z + 1) ... (z + n - 1)
    double angle = 0;   // of the product, counting whole turns
};

Moved move_up(const Complex& z, long long p) {
    long long digits = std::max(0ll, top_of(z)) + 1;
    double goal = (double)p * 0.4 + 10 + 2 * (double)digits - rough_double(z.re);
    long long n = std::max(0ll, (long long)std::ceil(goal));
    Moved m;
    m.product = ONE;
    for (long long k = 0; k < n; k++) {
        Complex factor = shifted(z, k, p);
        m.angle += angle(factor);
        m.product = times(m.product, factor, p);
    }
    Complex w = shifted(z, n, p), half{divide(1, 2, p), Real()};
    Complex log_2pi{ln({multiply(2, pi(p), p), Real()}, p).re, Real()};
    m.log = plus(minus(times(minus(w, half, p), ln(w, p), p), w, p), times(log_2pi, half, p), p);
    Complex power = divide(ONE, w, p), square = times(power, power, p);
    long long tiny = std::max(0ll, top_of(m.log)) - p - 3;
    for (long long k = 1; k < 4 * p + 50; k++) {
        Real c = divide(bernoulli((std::size_t)k, p), 2 * k * (2 * k - 1), p);
        Complex term = times({c, Real()}, power, p);
        m.log = plus(m.log, term, p);
        if (top_of(term) < tiny) break;
        power = times(power, square, p);
    }
    return m;
}

}  // namespace

Complex gamma(const Complex& z, long long p) {
    if (z.is_real() && fits_fast_gamma(z.re)) return {fast_gamma(z.re, p), Real()};
    Moved m = move_up(z, p);
    return divide(exp(m.log, p), m.product, p);
}

Complex log_gamma(const Complex& z, long long p) {
    if (z.is_real() && fits_fast_gamma(z.re)) return {fast_log_gamma(z.re, p), Real()};
    Moved m = move_up(z, p);
    Complex log = ln(m.product, p);
    double turns = std::round((m.angle - angle(m.product)) / (2 * PI));
    log.im = plus(log.im, multiply(2 * (long long)turns, pi(p), p), p);
    return minus(m.log, log, p);
}

// ---------------------------------------------------------------------------
// Hypergeometric series
// ---------------------------------------------------------------------------

namespace {

// Term k + 1 over term k.
struct Ratio {
    Complex top, bottom;

    Ratio(const List& a, const List& b, const Complex& z, long long k, long long p)
        : top(z), bottom(whole(k + 1)) {
        for (const Complex& x : a) top = times(top, shifted(x, k, p), p);
        for (const Complex& x : b) bottom = times(bottom, shifted(x, k, p), p);
    }
};

// The same series for real a and b in fixed point, which is much faster. A parameter with
// few digits, like 1.5, is a fraction of two words, and the others are fixed-point numbers.
class FixedSeries {
public:
    // False if some number is too large or too small for this.
    bool set(const List& a, const List& b, const Complex& z, long long p) {
        n = limbs_for(p + 15) + 1;
        long long size = top_of(z);
        if (size > 12 || size < -p) return false;
        for (const Complex& x : a)
            if (!x.is_real() || !add(x.re, true)) return false;
        for (const Complex& x : b)
            if (!x.is_real() || !add(x.re, false)) return false;
        re = to_fixed(z.re, n);
        im = to_fixed(z.im, n);
        z_size = rough_double(size_of(z));
        return true;
    }

    // False if it has to be done in another way.
    bool run(long long limit, long long p, Sum& out) {
        BigInt x = BigInt(1).raise_limbs(n), y, total_x, total_y, most = x;
        std::size_t top = x.digits();
        for (long long k = 0; k <= limit; k++) {
            if (k % 64 == 0) check_interrupt();
            total_x = total_x + x;
            if (!y.is_zero()) total_y = total_y + y;
            double ratio = z_size / (double)(k + 1);
            for (const Part& part : parts) {
                double here = part.about + (double)k;
                if (here == 0 && part.whole) {   // the terms end here, or are infinite
                    if (!part.on_top) return false;
                    done(out, total_x, total_y, most, p);
                    return true;
                }
                if (!part.on_top && std::abs(here) < 1e-6) return false;
                ratio = part.on_top ? ratio * here : ratio / here;
            }
            if (im.is_zero()) {
                x = BigInt::multiply_drop(x, re, n);
            } else {
                BigInt next = BigInt::multiply_drop(x, re, n) - BigInt::multiply_drop(y, im, n);
                y = BigInt::multiply_drop(x, im, n) + BigInt::multiply_drop(y, re, n);
                x = std::move(next);
            }
            step(x, k);
            if (!y.is_zero()) step(y, k);
            std::size_t size = std::max(x.digits(), y.digits());
            if (size >= top) {
                BigInt sum = x.abs() + y.abs();   // at most sqrt(2) times too large
                if (BigInt::compare(sum, most) > 0) most = std::move(sum);
                top = size;
            }
            if (std::abs(ratio) < 0.9 && (long long)size + p + 2 <
                                             (long long)std::max(total_x.digits(), total_y.digits())) {
                done(out, total_x, total_y, most, p);
                return true;
            }
            if (!size) return false;
        }
        throw std::range_error("the hypergeometric series converges too slowly here");
    }

private:
    struct Part {
        bool on_top, small, whole;
        long long over, under;   // the parameter is over/under if small
        BigInt fixed;
        double about;
    };
    std::vector<Part> parts;
    std::size_t n = 0;
    BigInt re, im;
    double z_size = 0;

    bool add(const Real& x, bool on_top) {
        if (!x.is_zero() && (x.top() > 12 || x.top() < -12)) return false;
        Part part{on_top, false, x.is_whole(), 0, 1, BigInt(), rough_double(x)};
        auto [m, e] = x.decimal();
        if (m.digits() <= 12 && BigInt::compare(e, -6) >= 0) {
            part.small = true;
            Real scaled = x;
            while (!scaled.is_whole()) {
                scaled = multiply(scaled, 10, EXACT);
                part.under *= 10;
            }
            BigInt v = scaled.whole();
            part.over = v.is_zero() ? 0 : (long long)v[0] * (v.is_negative() ? -1 : 1);
            if (v.size() > 1) return false;
        } else {
            part.fixed = to_fixed(x, n);
        }
        parts.push_back(std::move(part));
        return true;
    }

    // v times the parameters on top, over the others and k + 1
    void step(BigInt& v, long long k) const {
        long long up = 1, down = k + 1;
        bool minus = v.is_negative();
        auto join = [](long long& product, long long factor) {   // false if it gets too long
            if ((double)product * (double)factor > 9e18) return false;
            product *= factor;
            return true;
        };
        auto raise = [&] { v = BigInt::combine(v, (limb)up, BigInt(), 0); up = 1; };
        auto lower = [&] { v = v.over((limb)down); down = 1; };
        if (minus) v = -std::move(v);
        BigInt under;
        for (const Part& part : parts) {
            if (part.small) {
                long long here = part.over + k * part.under;
                if (here < 0) {
                    minus = !minus;
                    here = -here;
                }
                long long a = part.on_top ? here : part.under, b = part.on_top ? part.under : here;
                if (a != b) {
                    if (!join(up, a)) raise(), join(up, a);
                    if (!join(down, b)) {
                        raise();
                        lower();
                        join(down, b);
                    }
                }
            } else {
                BigInt here = part.fixed + BigInt(k).raise_limbs(n);
                if (here.is_negative()) {
                    minus = !minus;
                    here = -std::move(here);
                }
                if (part.on_top) v = BigInt::multiply_drop(v, here, n);
                else under = under.is_zero() ? std::move(here) : BigInt::multiply_drop(under, here, n);
            }
        }
        if (up != 1) raise();
        if (down != 1) lower();
        if (!under.is_zero()) v = BigInt::divmod(v.raise_limbs(n), under).first;
        if (minus) v = -std::move(v);
    }

    void done(Sum& out, BigInt& x, BigInt& y, BigInt& most, long long p) const {
        out.value = {from_fixed(std::move(x), n, p), from_fixed(std::move(y), n, p)};
        out.size = from_fixed(std::move(most), n, 20);
    }
};

double bits_of(const Binary& x) {   // log2 |x| in units of the last word
    if (!x.size) return -1e9;
    double top = (double)x.w[x.size - 1];
    return 64.0 * (x.size - 1) + flt::log2(top);
}

// The hypergeometric series for real parameters in binary fixed point. Parameters with few digits,
// like 1.5, are fractions of two words. The others below the line would need a division of long
// numbers for each term, so the sum keeps their product as a common denominator for a while.
class BinarySeries {
public:
    explicit BinarySeries(long long p) : bits(p + 15), limbs(limbs_for(p + 15) + 1) {}

    // False if some number is too large or too small for this.
    bool set(const List& a, const List& b, const Complex& z, long long p) {
        long long size = top_of(z);
        if (size > 12 || size < -p) return false;
        for (const Complex& x : a)
            if (!x.is_real() || !add(x.re, true, p)) return false;
        for (const Complex& x : b)
            if (!x.is_real() || !add(x.re, false, p)) return false;
        z_size = rough_double(size_of(z));
        // a short z joins the fractions, and 1/(k + 1) is there anyway
        if (z.is_real() && fraction(z.re, z_over, z_under, p)) {
            short_z = true;
        } else {
            re = bits.from(to_fixed(z.re, limbs), limbs);
            im = bits.from(to_fixed(z.im, limbs), limbs);
        }
        return !(im.size && long_below);
    }

    // False if it has to be done in another way.
    bool run(long long limit, long long p, Sum& out) {
        Binary x = bits.whole(1), y, total_x, total_y, common = x, scratch;
        double most = 0, enough = ((double)p + 2) * 3.3219281, unit = 64.0 * bits.n;
        for (long long k = 0; k <= limit; k++) {
            if (k % 64 == 0) check_interrupt();
            Bits::add(total_x, x);
            Bits::add(total_y, y);
            limb up = 1, down = 1;
            bool minus = false;
            double ratio = z_size / (double)(k + 1);
            for (const Part& part : parts) {
                double here = part.about + (double)k;
                if (here == 0 && part.whole) {   // the terms end here, or are infinite
                    if (!part.on_top) return false;
                    done(out, total_x, total_y, common, most, p);
                    return true;
                }
                if (!part.on_top && std::abs(here) < 1e-6) return false;
                ratio = part.on_top ? ratio * here : ratio / here;
            }
            auto on_top = [&](limb factor) {
                if ((double)up * (double)factor > 1.8e19) flush(x, y, up, down);
                up *= factor;
            };
            auto below = [&](limb factor) {
                if ((double)down * (double)factor > 1.8e19) flush(x, y, up, down);
                down *= factor;
            };
            below((limb)(k + 1));
            if (short_z) {
                minus = z_over < 0;
                on_top((limb)std::abs(z_over));
                below((limb)z_under);
            }
            for (const Part& part : parts) {
                if (part.small) {
                    long long here = part.over + k * part.under;
                    if (here < 0) minus = !minus, here = -here;
                    if (here == part.under) continue;
                    part.on_top ? on_top((limb)here) : below((limb)here);
                    if (part.under != 1) part.on_top ? below((limb)part.under) : on_top((limb)part.under);
                } else {
                    Binary here = bits.whole((limb)k);
                    Bits::add(here, part.exact);
                    if (part.on_top) {
                        bits.multiply(scratch, x, here);
                        x = scratch;
                        if (y.size) {
                            bits.multiply(scratch, y, here);
                            y = scratch;
                        }
                    } else {
                        bits.multiply(scratch, total_x, here);
                        total_x = scratch;
                        bits.multiply(scratch, common, here);
                        common = scratch;
                    }
                }
            }
            flush(x, y, up, down);
            if (!short_z && im.size) {
                Binary a = bits.times(x, re), b = bits.times(y, im), c = bits.times(x, im);
                bits.multiply(scratch, y, re);
                Bits::add(scratch, c);
                y = scratch;
                Bits::add(a, b, true);
                x = a;
            } else if (!short_z) {
                bits.multiply(scratch, x, re);
                x = scratch;
                if (y.size) return false;
            }
            if (minus) {
                x.minus = !x.minus && x.size;
                y.minus = !y.minus && y.size;
            }
            double size = std::max(bits_of(x), bits_of(y)), scale = long_below ? bits_of(common) : unit;
            most = std::max(most, size - scale);
            if (std::abs(ratio) < 0.9 && size + enough < std::max(bits_of(total_x), bits_of(total_y))) {
                done(out, total_x, total_y, common, most, p);
                return true;
            }
            if (size < 0) return false;
            if (long_below && (k % 24 == 23 || std::abs(scale - unit) > 512)) {
                x = quotient(x, common);
                total_x = quotient(total_x, common);
                common = bits.whole(1);
            }
        }
        throw std::range_error("the hypergeometric series converges too slowly here");
    }

private:
    struct Part {
        bool on_top, small, whole;
        long long over, under;   // the parameter is over/under if small
        Binary exact;
        double about;
    };
    std::vector<Part> parts;
    Bits bits;
    std::size_t limbs;
    Binary re, im;
    double z_size = 0;
    bool short_z = false, long_below = false;
    long long z_over = 0, z_under = 1;

    static bool fraction(const Real& x, long long& over, long long& under, long long p) {
        auto [m, e] = x.decimal();
        under = 1;
        if (m.digits() <= 12 && BigInt::compare(e, -6) >= 0) {
            Real scaled = x;
            while (!scaled.is_whole()) {
                scaled = multiply(scaled, 10, EXACT);
                under *= 10;
            }
        } else {
            // thirds that were rounded to the digits of this calculation
            Real thrice = multiply(x, 3, EXACT), near = round(thrice, 5);
            if (!near.is_whole() || near.top() > 4 || near.is_zero()) return false;
            Real off = ash::add(thrice, -near, EXACT);
            if (!off.is_zero() && off.top() > near.top() - p + 1) return false;
            under = 3;
            over = (long long)rough_double(near);
            return true;
        }
        BigInt v = multiply(x, under, EXACT).whole();
        if (v.size() > 1 || v.digits() > 14) return false;
        over = v.is_zero() ? 0 : (long long)v[0] * (v.is_negative() ? -1 : 1);
        for (long long d : {2, 5})
            while (under % d == 0 && over % d == 0) under /= d, over /= d;
        return true;
    }

    bool add(const Real& x, bool on_top, long long p) {
        if (!x.is_zero() && (x.top() > 12 || x.top() < -12)) return false;
        Part part{on_top, false, x.is_whole(), 0, 1, Binary(), rough_double(x)};
        part.small = fraction(x, part.over, part.under, p);
        if (!part.small) {
            part.exact = bits.from(to_fixed(x, limbs), limbs);
            if (!on_top) long_below = true;
        }
        parts.push_back(part);
        return true;
    }

    static void flush(Binary& x, Binary& y, limb& up, limb& down) {
        if (up != 1) {
            Bits::multiply(x, up);
            Bits::multiply(y, up);
        }
        Bits::divide(x, down);
        Bits::divide(y, down);
        up = down = 1;
    }

    Binary quotient(const Binary& x, const Binary& y) const {
        BigInt q = BigInt::divmod(bits.back(x, limbs).raise_limbs(limbs), bits.back(y, limbs)).first;
        return bits.from(q, limbs);
    }

    void done(Sum& out, const Binary& x, const Binary& y, const Binary& common, double most, long long p) const {
        out.value = {from_fixed(bits.back(x, limbs), limbs, p + 5), from_fixed(bits.back(y, limbs), limbs, p)};
        if (long_below) out.value.re = divide(out.value.re, from_fixed(bits.back(common, limbs), limbs, p + 5), p);
        else out.value.re = round(out.value.re, p);
        double digits = most * 0.30102999566398120, whole = std::floor(digits);
        out.size = Real::from_decimal((long long)(1e6 * flt::pow(10.0, digits - whole)), (long long)whole - 6);
    }
};

}  // namespace

Sum hypergeometric(const List& a, const List& b, const Complex& z, long long limit, long long p) {
    Sum sum{Complex(), 1};
    if (!z.is_zero()) {
        try {
            BinarySeries fast(p);
            if (fast.set(a, b, z, p) && fast.run(limit, p, sum)) return sum;
        } catch (const TooLong&) {
        }
        FixedSeries fast;
        if (fast.set(a, b, z, p) && fast.run(limit, p, sum)) return sum;
        sum = {Complex(), 1};
    }
    Complex term = ONE;
    long long biggest = 0;
    for (long long k = 0;; k++) {
        if (k % 64 == 0) check_interrupt();
        sum.value = plus(sum.value, term, p);
        if (term.is_zero()) return sum;
        Ratio ratio(a, b, z, k, p);
        term = divide(times(term, ratio.top, p), ratio.bottom, p);
        long long top = top_of(term);
        if (top >= biggest) {
            Real size = size_of(term);
            if (compare(size, sum.size) > 0) sum.size = std::move(size);
            biggest = top;
        }
        if (top < top_of(sum.value) - p - 2 &&     // small, and getting smaller
            compare(size_of(ratio.top), multiply(size_of(ratio.bottom),
                                                 Real::from_decimal(9, -1), 20)) < 0)
            return sum;
        if (k > limit)
            throw std::range_error("the hypergeometric series converges too slowly here");
    }
}

void add_hypergeometric(const List& a, const List& b, const Complex& z, long long first,
                        long long last, Complex& total, Complex& term, long long p) {
    for (long long k = first; k < last; k++) {
        if (k % 64 == 0) check_interrupt();
        total = plus(total, term, p);
        Ratio ratio(a, b, z, k, p);
        term = divide(times(term, ratio.top, p), ratio.bottom, p);
    }
}

// ---------------------------------------------------------------------------
// Continued fractions, by Lentz's method
// ---------------------------------------------------------------------------

namespace {

struct Fraction {
    Complex value, c, d, tiny;
    long long p;

    Fraction(const Complex& first, long long digits)
        : tiny{Real::from_decimal(1, -2 * digits), Real()}, p(digits) {
        value = c = nonzero(first);
    }
    const Complex& nonzero(const Complex& z) const { return z.is_zero() ? tiny : z; }

    // Goes one level down, to ... + a / (b + ...). True if that made no difference.
    bool next(const Complex& a, const Complex& b) {
        d = divide(ONE, nonzero(plus(b, times(a, d, p), p)), p);
        c = nonzero(plus(b, divide(a, c, p), p));
        Complex change = times(c, d, p);
        value = times(value, change, p);
        return top_of(minus(change, ONE, p)) < -p - 2;
    }
};

constexpr long long MOST_LEVELS = 100000;

}  // namespace

Complex gamma_fraction(const Complex& s, const Complex& x, long long p) {
    Complex b = minus(shifted(x, 1, p), s, p);
    Fraction f(b, p);
    for (long long i = 1; i < MOST_LEVELS; i++) {
        if (i % 64 == 0) check_interrupt();
        b = shifted(b, 2, p);
        if (f.next(times(whole(i), shifted(s, -i, p), p), b)) return f.value;
    }
    throw std::range_error("the incomplete gamma fraction isn't converging");
}

Complex beta_fraction(const Complex& a, const Complex& b, const Complex& x, long long p) {
    Complex sum = plus(a, b, p);
    Fraction f(ONE, p);
    auto level = [&](const Complex& top, const Complex& other, long long m) {
        Complex bottom = times(shifted(a, m, p), shifted(a, m + 1, p), p);
        return f.next(divide(times(times(top, other, p), x, p), bottom, p), ONE);
    };
    level(negative(a), sum, 0);
    for (long long m = 1; m < MOST_LEVELS; m++) {
        if (m % 64 == 0) check_interrupt();
        level(whole(m), shifted(b, -m, p), 2 * m - 1);
        if (level(negative(shifted(a, m, p)), shifted(sum, m, p), 2 * m))
            return divide(ONE, f.value, p);
    }
    throw std::range_error("the incomplete beta fraction isn't converging");
}

// ---------------------------------------------------------------------------
// Zeta functions
// ---------------------------------------------------------------------------

namespace {

Complex power_of(const Complex& w, const Complex& s, long long p) {   // w**-s
    if (s.is_real() && s.re.is_whole() && s.re.top() < 3) {
        BigInt n = s.re.whole();
        bool below = n.is_negative();
        Complex r = power(w, below ? -n : n, p);
        return below ? r : divide(ONE, r, p);
    }
    return exp(negative(times(s, ln(w, p), p)), p);
}

// a**-s, (a + 1)**-s, ..., count of them.
List powers(const Complex& s, const Complex& a, std::size_t count, long long p) {
    constexpr double EACH = 5e3;               // roughly the time for one, in nanoseconds
    List r(count);
    if (!(a.is_real() && equal(a.re, 1))) {
        in_parallel(count, EACH * (double)count, [&](std::size_t n) {
            r[n] = power_of(shifted(a, (long long)n, p), s, p);
        });
        return r;
    }
    // Only primes need the whole calculation: 6**-s is 2**-s * 3**-s.
    std::vector<std::size_t> factor(count + 1), primes;
    for (std::size_t n = 2; n <= count; n++) {
        if (factor[n]) continue;
        primes.push_back(n);
        for (std::size_t m = n * n; m <= count; m += n)
            if (!factor[m]) factor[m] = n;
    }
    in_parallel(primes.size(), EACH * (double)primes.size(), [&](std::size_t i) {
        r[primes[i] - 1] = power_of(whole((long long)primes[i]), s, p);
    });
    if (count) r[0] = ONE;
    for (std::size_t n = 4; n <= count; n++)
        if (factor[n]) r[n - 1] = times(r[factor[n] - 1], r[n / factor[n] - 1], p);
    return r;
}

}  // namespace

Sum zeta(const Complex& s, const Complex& a, long long p) {
    double start = (double)p * 0.4 + std::fabs(rough_double(s.im)) / (2 * PI) + 10 +
                   rough_double(size_of(s)) / 4 - rough_double(a.re);
    if (start > 1e9) throw std::length_error("this needs too many terms");
    for (std::size_t n = (std::size_t)std::max(1.0, start);; n = n * 3 / 2 + 10) {
        List terms = powers(s, a, n + 1, p);
        Complex last = std::move(terms.back()), w = shifted(a, (long long)n, p);
        terms.pop_back();
        Sum sum{Complex(), Real()};
        for (const Complex& term : terms) {
            if (term.is_zero()) continue;
            sum.value = plus(sum.value, term, p);
            sum.size = plus(sum.size, size_of(term), 20);
        }
        Complex tail = divide(times(w, last, p), minus(s, ONE, p), p);
        sum.value = plus(plus(sum.value, tail, p), divide(last, whole(2), p), p);
        sum.size = plus(plus(sum.size, size_of(tail), 20), size_of(last), 20);

        // The rest is a sum of B_2k / (2k)! s (s + 1) ... (s + 2k - 2) w**(1 - s - 2k).
        Complex square = times(w, w, p), part = divide(times(s, last, p), times(w, whole(2), p), p);
        long long before = 1ll << 62;
        for (long long k = 1; k < 4 * p + 200; k++) {
            check_interrupt();
            Complex term = times({bernoulli((std::size_t)k, p), Real()}, part, p);
            sum.value = plus(sum.value, term, p);
            long long top = top_of(term);
            if (top < top_of({sum.size, Real()}) - p - 3) return sum;
            if (top > before + 1) break;       // it turned around: start further out
            before = std::min(before, top);
            Complex next = times(shifted(s, 2 * k - 1, p), shifted(s, 2 * k, p), p);
            part = divide(times(part, next, p),
                          times(square, whole((2 * k + 1) * (2 * k + 2)), p), p);
        }
    }
}

Sum lerch(const Complex& z, const Complex& s, const Complex& a, long long p) {
    if (z.is_real() && s.is_real() && equal(a.re, 1) && a.is_real() && s.re.is_whole() &&
        s.re.sign() > 0 && compare(s.re, 8) <= 0 && compare(z.re.abs(), 1) < 0)
        return {{fast_polylog(z.re, (int)rough_double(s.re), p), Real()}, 1};
    double shrink = -flt::log(std::max(rough_double(size_of(z)), 1e-300));
    if (!(shrink > 0)) throw std::invalid_argument("needs |z| < 1");
    double count = (double)p * 2.31 / shrink + 10, edge = rough_double(size_of(s));
    for (;; count *= 2) {
        if (count > 4e5) throw std::range_error("the series converges too slowly");
        List terms = powers(s, a, (std::size_t)count, p);
        Sum sum{Complex(), Real()};
        Complex power = ONE;
        for (std::size_t n = 0; n < terms.size(); n++) {
            Complex term = times(power, terms[n], p);
            sum.value = plus(sum.value, term, p);
            Real size = size_of(term);
            if (compare(size, sum.size) > 0) sum.size = std::move(size);
            if (n > 3 && top_of(term) < top_of(sum.value) - p - 2 && (double)n + rough_double(a.re) > edge)
                return sum;
            power = times(power, z, p);
        }
    }
}

}  // namespace ash
