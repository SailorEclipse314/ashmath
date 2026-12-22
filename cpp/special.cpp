#include "special.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

#include "parallel.hpp"

namespace ash {
namespace {

const Complex ONE{1, Real()};
constexpr double PI = 3.14159265358979323846;

Complex whole(long long n) { return {n, Real()}; }

double to_double(const Real& x) {
    if (x.is_zero()) return 0;
    long long top = x.top();
    if (top < -300) return 0;
    if (top > 300) return x.is_negative() ? -1e300 : 1e300;
    double r = 0;
    for (std::size_t i = x.m.size(), used = 0; i-- && used < 2; used++)
        r += (double)x.m[i] * std::pow(10.0, (double)(((long long)i + x.k.clamp()) * LIMB_DIGITS));
    return x.is_negative() ? -r : r;
}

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
    return std::atan2(to_double(multiply(z.im, scale, 20)), to_double(multiply(z.re, scale, 20)));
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
    double goal = (double)p * 0.4 + 10 + 2 * (double)digits - to_double(z.re);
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
    Moved m = move_up(z, p);
    return divide(exp(m.log, p), m.product, p);
}

Complex log_gamma(const Complex& z, long long p) {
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

}  // namespace

Sum hypergeometric(const List& a, const List& b, const Complex& z, long long limit, long long p) {
    Sum sum{Complex(), 1};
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
    double start = (double)p * 0.4 + std::fabs(to_double(s.im)) / (2 * PI) + 10 +
                   to_double(size_of(s)) / 4 - to_double(a.re);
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
    double shrink = -std::log(std::max(to_double(size_of(z)), 1e-300));
    if (!(shrink > 0)) throw std::invalid_argument("needs |z| < 1");
    double count = (double)p * 2.31 / shrink + 10, edge = to_double(size_of(s));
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
            if (n > 3 && top_of(term) < top_of(sum.value) - p - 2 && (double)n + to_double(a.re) > edge)
                return sum;
            power = times(power, z, p);
        }
    }
}

}  // namespace ash
