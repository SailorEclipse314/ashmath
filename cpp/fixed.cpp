#include "fixed.hpp"
#include "float_math.hpp"

#include <cmath>
#include <vector>

namespace ash {
namespace {

constexpr double LIMB_BITS = 63.1;

BigInt one(std::size_t n) { return BigInt(1).raise_limbs(n); }

BigInt times(const BigInt& a, const BigInt& b, std::size_t n) {
    return BigInt::multiply_drop(a, b, n);
}

BigInt quotient(const BigInt& a, const BigInt& b, std::size_t n) {   // a / b
    return BigInt::divmod(a.raise_limbs(n), b).first;
}

double to_double(const BigInt& x, std::size_t n) {
    double r = 0;
    for (std::size_t i = x.size(), used = 0; i-- && used < 3; used++)
        r += (double)x[i] * flt::pow(1e19, (double)i - (double)n);
    return r;
}

BigInt from_double(double x, std::size_t n) {   // |x| < 1.8, n >= 1, kept to one limb
    BigInt r = BigInt::from_limb((limb)(std::fabs(x) * 1e19)).raise_limbs(n - 1);
    return x < 0 ? -std::move(r) : r;
}

BigInt halve(BigInt x, int times) {
    for (; times > 0; times -= 62) x = x.over(limb(1) << std::min(times, 62));
    return x;
}

// How to add up x + x**2/2! + ... for x < 2**-halvings: with this many
// multiplications by x, or by x**group, plus cheap divisions by small numbers.
struct Plan {
    int halvings;
    std::size_t group, extra;   // extra limbs to work with

    Plan(std::size_t n, double effort) {
        double bits = LIMB_BITS * (double)n;
        halvings = (int)(effort * std::sqrt(bits)) + 2;
        double terms = 2;       // until 2**-halvings*terms / terms! is below 2**-bits
        for (int i = 0; i < 6; i++)
            terms = bits / (halvings + flt::log2(std::max(terms, 3.0) / 2.72)) + 1;
        group = 2 * std::max<std::size_t>(1, (std::size_t)(std::sqrt(terms) / 2 + 0.5));
        extra = 1 + (std::size_t)halvings / 25;
    }
};

// Sums of x**i / i! split by i modulo group, each still to be multiplied by
// x**(i modulo group). Follows D. M. Smith, "Efficient multiple-precision
// evaluation of elementary functions" (1989). alternate flips the sign of
// every second pair of terms, which gives cos and sin.
std::vector<BigInt> grouped_series(const BigInt& power, std::size_t group, std::size_t n,
                                   bool alternate) {
    std::vector<BigInt> sums(group);
    BigInt term = one(n);
    for (limb i = 0; !term.is_zero();) {
        BigInt& sum = sums[i % group];
        sum = alternate && i % 4 >= 2 ? sum - term : sum + term;
        i++;
        if (i % group == 0) term = times(term, power, n);
        term = term.over(i);
    }
    return sums;
}

BigInt power_of(const BigInt& x, std::size_t k, std::size_t n) {
    if (k == 1) return x;
    BigInt half = power_of(x, k / 2, n), r = times(half, half, n);
    return k % 2 ? times(r, x, n) : r;
}

}  // namespace

BigInt fixed_exp(const BigInt& x, std::size_t n) {
    return n <= WITH_TABLES ? table_exp(x, n) : series_exp(x, n);
}

SinCos fixed_sin_cos(const BigInt& x, std::size_t n) {
    return n <= WITH_TABLES ? table_sin_cos(x, n) : series_sin_cos(x, n);
}

BigInt series_exp(const BigInt& x, std::size_t n) {
    if (x.is_zero()) return one(n);
    Plan plan(n, 0.45);
    std::size_t g = n + plan.extra;
    BigInt r = halve(x.raise_limbs(plan.extra), plan.halvings);
    auto sums = grouped_series(power_of(r, plan.group, g), plan.group, g, false);
    BigInt total = sums[plan.group - 1];
    for (std::size_t i = plan.group - 1; i--;) total = times(total, r, g) + sums[i];
    for (int i = 0; i < plan.halvings; i++) total = times(total, total, g);
    return total.drop_limbs(plan.extra);
}

SinCos series_sin_cos(const BigInt& x, std::size_t n) {
    if (x.is_zero()) return {BigInt(), one(n)};
    Plan plan(n, 0.18);
    plan.extra = 1 + (std::size_t)plan.halvings / 15;
    std::size_t g = n + plan.extra;
    BigInt r = halve(x.raise_limbs(plan.extra), plan.halvings), square = times(r, r, g);
    BigInt power = power_of(square, plan.group / 2, g);
    auto sums = grouped_series(power, plan.group, g, true);
    sums[0] = sums[0] - one(g);                 // work with v = cos - 1, which stays accurate
    BigInt sin = sums[plan.group - 1], v = sums[plan.group - 2];
    for (std::size_t i = plan.group - 2; i > 0; i -= 2) {
        sin = times(sin, square, g) + sums[i - 1];
        v = times(v, square, g) + sums[i - 2];
    }
    sin = times(sin, r, g);
    for (int i = 0; i < plan.halvings; i++) {   // double the angle
        sin = times(sin, v, g) + sin;
        sin = sin + sin;
        v = times(v, v, g) + v + v;
        v = v + v;
    }
    return {sin.drop_limbs(plan.extra), (v + one(g)).drop_limbs(plan.extra)};
}

// Both inverses start from an answer y with a fifth of the digits. What is left,
// ln(x / e**y) or the angle between x and tan(y), is so small that three terms of
// its series are enough. Up to 5 limbs, an ordinary float is a good enough start.

namespace {

BigInt three_terms(const BigInt& w, bool alternate, std::size_t n) {   // w + w**3/3 + w**5/5
    BigInt square = times(w, w, n), cube = times(square, w, n);
    BigInt third = cube.over(3), fifth = times(cube, square, n).over(5);
    return w + (alternate ? -third : third) + fifth;
}

}  // namespace

BigInt fixed_ln(const BigInt& x, std::size_t n) {
    if (n < 2) return fixed_ln(x.raise_limbs(2 - n), 2).drop_limbs(2 - n);
    BigInt y;
    if (n <= 5) {
        y = from_double(flt::log(to_double(x, n)), n);
    } else {
        std::size_t low = n - (n / 5 + 1);
        y = fixed_ln(x.drop_limbs(low), n - low).raise_limbs(low);
    }
    BigInt a = x, b = one(n);                   // a / b = x / e**y
    if (y.is_negative())
        a = times(x, fixed_exp(-y, n), n);
    else
        b = fixed_exp(y, n);
    BigInt w = quotient(a - b, a + b, n);       // ln(a / b) = 2 * atanh(w)
    w = three_terms(w, false, n);
    return y + w + w;
}

BigInt fixed_atan(const BigInt& x, std::size_t n) {
    if (n < 2) return fixed_atan(x.raise_limbs(2 - n), 2).drop_limbs(2 - n);
    BigInt y;
    if (n <= 5) {
        y = from_double(flt::atan(to_double(x, n)), n);
    } else {
        std::size_t low = n - (n / 5 + 1);
        y = fixed_atan(x.drop_limbs(low), n - low).raise_limbs(low);
    }
    if (y.is_negative()) y = BigInt();          // rounding noise near 0
    SinCos at = fixed_sin_cos(y, n);
    BigInt w = quotient(times(x, at.cos, n) - at.sin, at.cos + times(x, at.sin, n), n);
    return y + three_terms(w, true, n);
}

// ---------------------------------------------------------------------------
// Constants, by splitting each series in halves so that most of the work is
// a few large multiplications. The longest version so far is kept.
// ---------------------------------------------------------------------------

namespace {

struct Split {
    BigInt p, q, t;
};

// The series of D. and G. Chudnovsky (1988): 14 digits of pi per term.
Split chudnovsky(long long a, long long b) {
    if (b - a == 1) {
        Split s;
        s.p = BigInt(6 * a - 5) * BigInt(2 * a - 1) * BigInt(6 * a - 1);
        s.q = BigInt(a) * BigInt(a) * BigInt(a) * BigInt(10939058860032000);   // 640320**3 / 24
        s.t = s.p * (BigInt(545140134) * BigInt(a) + BigInt(13591409));
        if (a % 2) s.t = -std::move(s.t);
        return s;
    }
    long long m = a + (b - a) / 2;
    Split x = chudnovsky(a, m), y = chudnovsky(m, b);
    return {x.p * y.p, x.q * y.q, x.t * y.q + x.p * y.t};
}

// 1/(2a+1) + 1/((2a+3) k**2) + ... as t / (p * q), where q = k**(2 * terms).
Split arc_series(limb k, long long a, long long b) {
    if (b - a == 1) {
        BigInt square = BigInt::from_limb(k * k);
        return {BigInt(2 * a + 1), square, square};
    }
    long long m = a + (b - a) / 2;
    Split x = arc_series(k, a, m), y = arc_series(k, m, b);
    return {x.p * y.p, x.q * y.q, x.t * y.p * y.q + x.p * y.t};
}

BigInt atanh_inverse(limb k, std::size_t n) {   // atanh(1/k)
    long long terms = (long long)(LIMB_BITS * (double)n / (2 * flt::log2((double)k))) + 2;
    Split s = arc_series(k, 0, terms);
    return quotient(s.t, s.p * s.q * BigInt::from_limb(k), n);
}

template <class F>
BigInt remembered(BigInt& value, std::size_t& have, std::size_t n, F compute) {
    if (have < n) {
        value = compute(n + 1).drop_limbs(1);
        have = n;
    }
    return value.drop_limbs(have - n);
}

}  // namespace

BigInt fixed_pi(std::size_t n) {
    static thread_local BigInt value;
    static thread_local std::size_t have = 0;
    return remembered(value, have, n, [](std::size_t g) {
        Split s = chudnovsky(1, (long long)((double)g * LIMB_DIGITS / 14.18) + 3);
        BigInt root = BigInt(10005).raise_limbs(2 * g).isqrt();
        return BigInt::divmod(BigInt(426880) * root * s.q, BigInt(13591409) * s.q + s.t).first;
    });
}

BigInt fixed_ln10(std::size_t n) {
    static thread_local BigInt value;
    static thread_local std::size_t have = 0;
    return remembered(value, have, n, [](std::size_t g) {
        return BigInt(46) * atanh_inverse(31, g) + BigInt(34) * atanh_inverse(49, g) +
               BigInt(20) * atanh_inverse(161, g);
    });
}

}  // namespace ash
