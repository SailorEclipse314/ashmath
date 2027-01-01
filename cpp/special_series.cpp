// Taylor coefficients of special functions, with proven error bounds.
//
// Each function is a finite sum plus an error. If the error is at most M on discs
// with radius r around the points of a box, then by Cauchy's estimate its
// coefficient k is at most M / r**k there. That turns a bound on the error of the
// value into bounds for all coefficients.

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>

#include "analytic.hpp"
#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

const Box ONE = Box::whole(1);

Box real_box(Real x) { return {{x, x}, {}}; }
Box inverse(const Box& z, long long p) { return divide(ONE, z, p); }

Box widened(const Box& z, const Real& r) {
    auto wider = [&](const Interval& x) -> Interval {
        return {add(x.lower, -r, SHORT, Round::down), add(x.upper, r, SHORT, Round::up)};
    };
    return {wider(z.re), wider(z.im)};
}

Real half_width(const Box& z) {
    auto width = [](const Interval& x) { return add(x.upper, -x.lower, SHORT, Round::up); };
    return largest({{width(z.re), width(z.re)}, {width(z.im), width(z.im)}});
}

Real up_power_of_two(long long n) {   // exact where n is small
    Real r = 1;
    for (long long i = 0; i < n; i++) r = up_times(r, 2);
    return r;
}

double about(const Real& x) {   // a double close to x, or 0 where that is too small
    return x.is_zero() ? 0 : (x.is_negative() ? -1 : 1) * flt::pow(10.0, log10_of(x.abs()));
}

void add_to(Box& total, const Box& z, long long p) { total = plus(total, z, p); }

// a(t) * (x + t), where a may lose its last coefficient.
void times_linear(BoxSeries& a, const Box& x, long long p) {
    for (std::size_t k = a.size(); k-- > 0;) {
        a[k] = times(a[k], x, p);
        if (k > 0) add_to(a[k], a[k - 1], p);
    }
}

// Coefficient k gets an error of at most bound / r**k.
void add_error(BoxSeries& a, Real bound, const Real& r) {
    if (bound.is_zero()) return;
    for (Box& c : a) {
        Interval e{-bound, bound};
        long long digits = 0;       // that c has before those of the error
        for (const Real* x : {&c.re.lower, &c.re.upper, &c.im.lower, &c.im.upper})
            if (!x->is_zero()) digits = std::max(digits, top_gap(*x, bound));
        c = plus(c, {e, e}, digits + SHORT);
        bound = up_over(bound, r);
    }
}

// ---------------------------------------------------------------------------
// Bernoulli numbers, as fractions: B(2k) = (-1)**(k-1) 2k T(k) / (4**k (4**k - 1)),
// where the T(k) are the tangent numbers 1, 2, 16, 272, ...
// ---------------------------------------------------------------------------

struct Bernoulli {                    // position k is about B(2k)
    std::vector<std::pair<BigInt, BigInt>> fractions;
    std::vector<Real> sizes;          // at least |B(2k)|

    std::size_t size() const { return fractions.size(); }
    Interval value(std::size_t k, long long p) const {
        Real top(fractions[k].first, 0), bottom(fractions[k].second, 0);
        return divide(Interval{top, top}, Interval{bottom, bottom}, p);
    }
};

std::shared_ptr<const Bernoulli> bernoulli(std::size_t count) {
    static std::mutex lock;
    static std::shared_ptr<const Bernoulli> known;
    std::lock_guard<std::mutex> hold(lock);
    if (known && known->size() > count) return known;
    std::size_t n = std::max<std::size_t>(64, count + count / 2);
    std::vector<BigInt> t(n + 1);
    t[1] = 1;
    for (std::size_t k = 2; k <= n; k++) t[k] = t[k - 1] * BigInt((long long)k - 1);
    for (std::size_t k = 2; k <= n; k++)
        for (std::size_t j = k; j <= n; j++)
            t[j] = t[j - 1] * BigInt((long long)(j - k)) + t[j] * BigInt((long long)(j - k + 2));
    auto made = std::make_shared<Bernoulli>();
    made->fractions.emplace_back(1, 1);
    BigInt four = 1;
    for (std::size_t k = 1; k <= n; k++) {
        four = four * BigInt(4);
        BigInt top = t[k] * BigInt(2 * (long long)k);
        made->fractions.emplace_back(k % 2 ? std::move(top) : -std::move(top), four * (four - BigInt(1)));
    }
    for (std::size_t k = 0; k <= n; k++) made->sizes.push_back(abs(made->value(k, SHORT)).upper);
    known = made;
    return known;
}

// ---------------------------------------------------------------------------
// ln(gamma(w)) for a real part above 0, by Stirling's series:
//     (w - 1/2) ln(w) - w + ln(2 pi)/2 + sum of B(2k) / (2k (2k-1) w**(2k-1))
// If the first term left out is k = K, the error is at most its size times
// s**K, where s = 1/cos(angle/2)**2 = 2|w| / (|w| + Re w).
// ---------------------------------------------------------------------------

BoxSeries stirling(const Box& w, std::size_t order, long long p) {
    const Real r = Real::from_decimal(5, -1);
    const Box disc = widened(w, r);
    if (disc.re.lower.sign() <= 0) throw std::domain_error("Stirling's series needs Re z > 0");
    const Real least = smallest(disc);
    const Real ratio = divide(disc.re.lower, largest(disc), SHORT, Round::down);
    const Real s = up_over(2, add(1, ratio, SHORT, Round::down));
    const Real shrink = up_over(s, down_times(least, least));

    // Add terms until the error is small enough or stops going down.
    const long long goal = -p - (long long)order / 3;
    const std::size_t most = (std::size_t)(2 * p + 50);
    auto b = bernoulli(64);
    Real error, power = up_times(shrink, least);
    std::size_t K = 1;
    for (;; K++) {
        const long long k = (long long)K;
        if (K >= b->size()) b = bernoulli(K + 1);
        Real next = up_over(up_times(b->sizes[K], power), 2 * k * (2 * k - 1));
        if (K > 1 && compare(next, error) >= 0) {
            K--;
            break;
        }
        error = std::move(next);
        if (error.top() < goal || K >= most) break;
        power = up_times(power, shrink);
    }

    // (w0 - 1/2 + t) * ln(w0 + t) - w0 - t + ln(2 pi)/2
    BoxSeries line{w, ONE}, result = ln_series(line, order, p);
    result.resize(order + 1);
    times_linear(result, minus(w, real_box(r), p), p);
    result[0] = minus(result[0], w, p);
    if (order > 0) result[1] = minus(result[1], ONE, p);
    Interval turn = times(pi_interval(p), Interval{2, 2}, p);
    add_to(result[0], {divide(ln(turn, p), Interval{2, 2}, p), {}}, p);

    // c * (w0 + t)**-m has the coefficients c * binomial(-m, j) * w0**(-m-j).
    const Box u = inverse(w, p);
    std::vector<Box> powers{ONE};
    while (powers.size() < 2 * K + order) powers.push_back(times(powers.back(), u, p));
    for (std::size_t i = 1; i < K; i++) {
        const long long k = (long long)i, m = 2 * k - 1;
        Interval c = divide(b->value(i, p), Interval{2 * k * m, 2 * k * m}, p);
        BigInt ways = 1;
        for (std::size_t j = 0; j <= order; j++) {
            Real n(ways, 0);
            Interval weight = times(c, Interval{n, n}, p);
            add_to(result[j], times(powers[(std::size_t)m + j], {weight, {}}, p), p);
            ways = -(ways * BigInt(m + (long long)j)).over((limb)(j + 1));
        }
    }
    add_error(result, error, r);
    return result;
}

// How far to move z to the right before using Stirling's series.
long long steps_right(const Box& z, long long p) {
    double x = about(z.re.lower), y = about(abs(z.im).lower), need = 0.45 * (double)p + 3;
    if (!(x > -1e5)) throw std::length_error("too far to the left for the gamma function");
    double reach = y >= need ? 2 : need;
    return x >= reach ? 0 : (long long)std::ceil(reach - x);
}

Box moved(const Box& z, long long n, long long p) { return plus(z, Box::whole(n), p); }

BoxSeries loggamma(const Box& z, std::size_t order, long long p) {
    long long n = steps_right(z, p);
    p += 8 + (long long)std::max(0.0, z.is_zero() ? 0 : log10_of(largest(moved(z, n, SHORT))));
    BoxSeries result = stirling(moved(z, n, p), order, p);
    for (long long k = 0; k < n; k++) {
        BoxSeries part = ln_series({moved(z, k, p), ONE}, order, p);
        for (std::size_t j = 0; j <= order; j++) result[j] = minus(result[j], part[j], p);
    }
    return result;
}

BoxSeries reciprocal_gamma(const Box& z, std::size_t order, long long p) {
    long long n = steps_right(z, p);
    p += 8 + (long long)std::max(0.0, log10_of(largest(moved(z, n + 2, SHORT))));
    BoxSeries log = stirling(moved(z, n, p), order, p);
    for (Box& c : log) c = negative(c);
    BoxSeries result = exp_series(log, order, p);
    result.resize(order + 1);
    for (long long k = 0; k < n; k++) times_linear(result, moved(z, k, p), p);
    return result;
}

// ---------------------------------------------------------------------------
// Hypergeometric series: the sum of c[k] z**k, where c[k+1]/c[k] is the product
// of the (a + k) over that of the (b + k) and k + 1.
// ---------------------------------------------------------------------------

struct Hyper {
    std::vector<Box> a, b;   // b includes the 1 that gives k!

    explicit Hyper(const SpecialFunction& f) : a(f.a), b(f.b) {
        b.push_back(ONE);
        if (a.size() > b.size())
            throw std::domain_error("this hypergeometric series is infinite everywhere");
    }
    bool is_entire() const {     // or a polynomial, if an a is 0, -1, -2, ...
        return a.size() < b.size() || std::any_of(a.begin(), a.end(), [](const Box& x) {
                   return x.is_point() && x.is_real() && x.re.lower.is_whole() &&
                          x.re.lower.sign() <= 0;
               });
    }

    Box next(const Box& c, long long k, long long p) const {
        Box top = c, bottom = ONE;
        for (const Box& x : a) top = times(top, moved(x, k, p), p);
        for (const Box& x : b) bottom = times(bottom, moved(x, k, p), p);
        return divide(top, bottom, p);
    }

    // At least |c[i+1]/c[i]| for every i >= k, or a negative number if k is too small.
    Real ratio(long long k) const {
        Real r = 1;
        for (std::size_t i = 0; i < b.size(); i++) {
            Real room = add(k, -largest(b[i]), SHORT, Round::down);   // at most |b + k|
            if (room.sign() <= 0) return -1;
            // |a + i| / |b + i| <= 1 + |a - b| / |b + i|, which goes down with i
            Real top = i < a.size()
                           ? up_plus(1, up_over(largest(minus(a[i], b[i], SHORT)), room))
                           : up_over(1, room);
            r = up_times(r, top);
        }
        return r;
    }

    // Calls use(k, |c[k]| x**k) for every term up to where the rest is at most
    // the number returned.
    template <class Use>
    Real sizes(const Real& x, long long digits, long long most, Use use) const {
        Box c = ONE;
        Real power = 1, total;
        for (long long k = 0;; k++) {
            if (k > most) throw std::length_error("this hypergeometric series is too slow here");
            if (k % 256 == 255) check_interrupt();
            Real term = up_times(largest(c), power);
            if (term.is_zero()) return {};               // it ends here
            Real q = up_times(ratio(k), x);
            if (!q.is_negative() && compare(q, Real::from_decimal(99, -2)) < 0) {
                Real rest = up_over(term, add(1, -q, SHORT, Round::down));
                if (compare(rest, multiply(total, power_of_ten(-digits), SHORT)) <= 0) return rest;
            }
            use(k, term);
            total = up_plus(total, term);
            c = next(c, k, SHORT);
            power = up_times(power, x);
        }
    }

    // At least |f| on the disc |z| <= x.
    Real bound(const Real& x) const {
        Real total;
        Real rest = sizes(x, 3, 3000, [&](long long, const Real& term) { total = up_plus(total, term); });
        return up_plus(total, rest);
    }

    BoxSeries series(const Box& z, std::size_t order, long long p) const {
        const Real size = largest(z);
        Real r = 1;                                      // the radius for Cauchy's estimate
        if (!is_entire()) {
            r = divide(add(1, -size, SHORT, Round::down), 2, SHORT, Round::down);
            if (r.sign() <= 0) throw std::domain_error("this hypergeometric series needs |z| < 1");
        }
        long long last = -1;
        Real most;
        const long long lost_by_r = (long long)std::ceil(-(double)order * log10_of(r));
        Real rest = sizes(up_plus(size, r), p + 5 + lost_by_r,
                          z.is_point() ? 30000 : 3000, [&](long long k, const Real& term) {
            last = k;
            if (compare(term, most) > 0) most = term;
        });
        // Large terms can cancel, and that takes more digits.
        p += 5 + (most.is_zero() ? 0 : (long long)std::max(0.0, log10_of(most)));
        std::vector<Box> c{ONE};
        while ((long long)c.size() <= last) c.push_back(next(c.back(), (long long)c.size() - 1, p));
        BoxSeries result(order + 1);
        for (std::size_t k = c.size(); k-- > 0;) {
            times_linear(result, z, p);
            add_to(result[0], c[k], p);
        }
        add_error(result, rest, r);
        return result;
    }
};

// ---------------------------------------------------------------------------
// (s - 1) zeta(s, a) for a > 0, by Euler-Maclaurin summation. With A = N + a,
// zeta(s, a) is the sum of (n + a)**-s for n < N, plus
//     A**(1-s)/(s-1) + A**-s/2 + sum of B(2j)/(2j)! (s)(s+1)...(s+2j-2) A**(1-s-2j).
// After the term j = K, where x = Re s > 1 - 2K, the error is at most
//     |B(2K)|/(2K)! |s (s+1) ... (s+2K-1)| A**(1-x-2K) / (x+2K-1).
// Without the pole, it's zeta(s, a) - 1/(s-1) instead.
// ---------------------------------------------------------------------------

// n**-(s + t), given ln(n).
BoxSeries exponential(const Box& s, const Box& log, std::size_t order, long long p) {
    BoxSeries r{exp(negative(times(s, log, p)), p)};
    const Box step = negative(log);
    for (std::size_t j = 1; j <= order; j++)
        r.push_back(divide(times(r.back(), step, p), Box::whole((long long)j), p));
    return r;
}

// (A**(1-s) - 1) / (s - 1), which isn't infinite at s = 1. last is A**-s.
BoxSeries pole_part(const Box& s, const Box& A, const Box& log, const BoxSeries& last,
                    std::size_t order, long long p) {
    const Box x = moved(s, -1, p);
    if (compare(smallest(x), 1) > 0) {
        BoxSeries top;
        for (const Box& c : last) top.push_back(times(c, A, p));
        top[0] = minus(top[0], ONE, p);
        return quotient(top, {x, ONE}, order, p);
    }
    // It is -ln(A) (e**u - 1) / u with u = -(s - 1) ln(A).
    const Box slope = negative(log);
    BoxSeries result = Hyper({SpecialFunction::hyper, {ONE}, {Box::whole(2)}})
                           .series(times(x, slope, p), order, p);
    Box power = slope;
    for (Box& c : result) {
        c = times(c, power, p);
        power = times(power, slope, p);
    }
    return result;
}

BoxSeries zeta(const Box& s, const Box& a, std::size_t order, long long p, bool without_pole) {
    if (!a.is_real() || a.re.lower.sign() <= 0)
        throw std::domain_error("the Hurwitz zeta function needs a > 0 here");
    const Real r = Real::from_decimal(5, -1);
    const Box disc = widened(s, r);
    const double size = about(largest(disc)), left = about(disc.re.lower);
    if (size > 20000) throw std::length_error("too far out for the zeta function");
    const double goal = (double)p + (double)order / 3 + 2;
    const long long N = std::max(1ll, (long long)std::ceil((size + 2.4 * goal) / 2.8));
    const Box A = moved(a, N, p + 10);
    p += 10 + (long long)std::ceil(std::max(0.0, -left) * log10_of(A.re.upper) + flt::log10(size + 10));

    BoxSeries sum(order + 1);
    for (long long n = 0; n < N; n++) {
        BoxSeries term = exponential(s, ln(moved(a, n, p), p), order, p);
        for (std::size_t j = 0; j <= order; j++) add_to(sum[j], term[j], p);
    }
    const Box log = ln(A, p), u = inverse(A, p), u2 = square(u, p);
    const BoxSeries last = exponential(s, log, order, p);   // A**-s

    // The terms with Bernoulli numbers, without A**-s.
    const Real shrink = largest(u2);
    // |A**-s| / A * A**2 and the product of |s + i| so far, at most
    Real error = -1, size_so_far = largest(ash::exp(negative(times(disc, log, SHORT)), SHORT));
    size_so_far = up_times(size_so_far, largest(A));
    BoxSeries product(order + 1), extra(order + 1);
    product[0] = s;
    if (order > 0) product[1] = ONE;
    extra[0] = divide(ONE, Box::whole(2), p);
    Box power = u;                       // A**(1-2j)
    BigInt factorial = 1;
    const std::size_t most = (std::size_t)(3 * goal + size) + 20;
    std::size_t j = 1;
    auto b = bernoulli(64);
    for (;; j++) {
        const long long k = 2 * (long long)j;
        if (j + 1 >= b->size()) b = bernoulli(2 * j);
        factorial = factorial * BigInt((k - 1) * k);
        Real f(factorial, 0);
        Interval weight = divide(b->value(j, p), Interval{f, f}, p);
        Box c = times(power, {weight, {}}, p);
        for (std::size_t i = 0; i <= order; i++) add_to(extra[i], times(product[i], c, p), p);

        size_so_far = up_times(size_so_far, shrink);
        for (long long i = k - 2; i < k; i++)
            size_so_far = up_times(size_so_far, largest(moved(disc, i, SHORT)));
        Real room = add(disc.re.lower, k - 1, SHORT, Round::down);
        if (room.sign() > 0) {
            error = up_over(up_times(size_so_far, abs(weight).upper), room);
            if (log10_of(error) < -goal) break;
        }
        if (j > most) break;
        times_linear(product, moved(s, k - 1, p), p);
        times_linear(product, moved(s, k, p), p);
        power = times(power, u2, p);
    }
    if (error.is_negative()) throw std::length_error("too far to the left for the zeta function");
    BoxSeries rest = ash::product(last, extra, order, p);
    for (std::size_t i = 0; i <= order; i++) add_to(sum[i], rest[i], p);
    if (without_pole) {
        BoxSeries part = pole_part(s, A, log, last, order, p);
        for (std::size_t i = 0; i <= order; i++) add_to(sum[i], part[i], p);
        add_error(sum, error, r);
        return sum;
    }
    times_linear(sum, moved(s, -1, p), p);
    for (std::size_t i = 0; i <= order; i++) add_to(sum[i], times(last[i], A, p), p);
    add_error(sum, up_times(error, largest(moved(disc, -1, SHORT))), r);

    // The zeros at -2, -4, ... are known.
    bool is_riemann = a.is_point() && equal(a.re.lower, 1);
    if (is_riemann && s.is_point() && s.is_real() && s.re.lower.is_whole() &&
        s.re.lower.is_negative() && !s.re.lower.whole().is_odd())
        sum[0] = {};
    return sum;
}

// ---------------------------------------------------------------------------
// All of them
// ---------------------------------------------------------------------------

BoxSeries basic(const SpecialFunction& f, const Box& z, std::size_t order, long long p) {
    switch (f.kind) {
        case SpecialFunction::reciprocal_gamma: return reciprocal_gamma(z, order, p);
        case SpecialFunction::loggamma: return loggamma(z, order, p);
        case SpecialFunction::zeta: return zeta(z, f.a[0], order, p, false);
        case SpecialFunction::zeta_without_pole: return zeta(z, f.a[0], order, p, true);
        default: return Hyper(f).series(z, order, p);
    }
}

// The same points come up again and again, for discs of many sizes around them.
bool same(const Box& z, const Box& w) {
    return equal(z.re.lower, w.re.lower) && equal(z.re.upper, w.re.upper) &&
           equal(z.im.lower, w.im.lower) && equal(z.im.upper, w.im.upper);
}

struct Remembered {
    SpecialFunction f;
    Box z;
    long long p;
    BoxSeries series;

    bool fits(const SpecialFunction& g, const Box& w, std::size_t order, long long digits) const {
        return p == digits && series.size() > order && f.kind == g.kind && same(z, w) &&
               std::equal(f.a.begin(), f.a.end(), g.a.begin(), g.a.end(), same) &&
               std::equal(f.b.begin(), f.b.end(), g.b.begin(), g.b.end(), same);
    }
};

BoxSeries remembered(const SpecialFunction& f, const Box& z, std::size_t order, long long p) {
    static thread_local std::vector<Remembered> known;
    static thread_local std::size_t next = 0;
    for (const Remembered& x : known)
        if (x.fits(f, z, order, p))
            return {x.series.begin(), x.series.begin() + (std::ptrdiff_t)order + 1};
    BoxSeries c = basic(f, z, order, p);
    if (known.size() < 24) known.push_back({f, z, p, c});
    else known[next++ % known.size()] = {f, z, p, c};
    return c;
}

void check_size(const SpecialFunction& f, const Real& width) {
    if (f.kind != SpecialFunction::hyper && compare(width, 60) > 0)
        throw std::length_error("a proof on such a large region takes too long");
}

Real bound_on_disc(const SpecialFunction& f, const Complex& center, const Real& r) {
    if (f.kind == SpecialFunction::hyper)
        return Hyper(f).bound(up_plus(largest(Box::point(center)), r));
    check_size(f, r);
    return largest(remembered(f, around(center, r), 0, 10)[0]);
}

// For a box that isn't tiny: the Taylor polynomial at its center, plus what the
// rest of the series can be.
BoxSeries from_center(const SpecialFunction& f, const Box& z, const Real& width,
                      std::size_t order, long long p) {
    // More digits than this would be lost in the width of the box.
    const Real size = largest(z);
    const long long gap = std::max(0ll, top_gap(compare(size, 1) > 0 ? size : Real(1), width));
    p = std::min(p, (30 + gap) / 10 * 10);
    const Complex center = middle(z, p + 10);
    const Box offset = minus(z, Box::point(center), p);
    const Real reach = largest(offset);
    const std::size_t terms =
        order + 2 + (std::size_t)(gap < 2 ? 12 : std::min(12ll, p / gap + 1));
    BoxSeries c = remembered(f, Box::point(center), terms - 1, p), result(order + 1);
    for (std::size_t k = c.size(); k-- > 0;) {
        times_linear(result, offset, p);
        add_to(result[0], c[k], p);
    }

    // Bounds on discs that are 2**4 or so times as large. Powers of 2 are used, as
    // then different boxes with the same center can share them.
    const double least = std::ceil(log10_of(reach) / flt::log10(2.0));
    const Real enough = multiply(half_width(result[order]), power_of_ten(-2), SHORT);
    Real best = -1, best_room, best_size;
    double too_far = 1e300;
    for (double level : {std::max(least + 4, -3.0), least + 5, least + 3, least + 7, least + 2}) {
        if (level >= too_far) continue;
        const Real R = level >= 0 ? up_power_of_two((long long)level)
                                  : divide(1, up_power_of_two(-(long long)level), SHORT, Round::down);
        if (compare(R, multiply(reach, 2, SHORT, Round::up)) <= 0) continue;
        try {
            const Real M = bound_on_disc(f, center, R);
            // On discs with radius room around the points of the box, the rest is
            // at most M q**terms / (1 - q).
            const Real room = up_over(up_times(reach, (long long)order), (long long)(terms - order));
            const Real q = up_over(up_plus(reach, room), R);
            const Real left = add(1, -q, SHORT, Round::down);
            if (left.sign() <= 0) continue;
            Real rest = up_over(M, left);
            for (std::size_t i = 0; i < terms; i++) rest = up_times(rest, q);
            Real last = rest;                      // the error of the last coefficient
            for (std::size_t i = 0; i < order; i++) last = up_over(last, room);
            if (best.is_negative() || compare(last, best_size) < 0) {
                best = std::move(rest);
                best_room = order == 0 ? Real(1) : room;
                best_size = std::move(last);
            }
            if (compare(best_size, enough) < 0) break;
        } catch (const std::logic_error&) {
            too_far = level;
        }
    }
    if (best.is_negative()) throw std::domain_error("this function has no value near here");
    add_error(result, best, best_room);
    return result;
}

}  // namespace

BoxSeries special_series(const SpecialFunction& f, const Box& z, std::size_t order, long long p) {
    const std::size_t all = order + (std::size_t)f.derivative;
    const Real width = half_width(z);
    BoxSeries c;
    if (width.is_zero()) {
        c = remembered(f, z, all, p);
    } else {
        try {
            c = from_center(f, z, width, all, p);
        } catch (const std::logic_error&) {
        }
    }
    if (c.empty()) {
        check_size(f, width);
        c = basic(f, z, all, p);
    }
    for (long long i = 0; i < f.derivative; i++) {
        for (std::size_t k = 1; k < c.size(); k++) c[k - 1] = times(c[k], (long long)k, p);
        c.pop_back();
    }
    return c;
}

}  // namespace ash
