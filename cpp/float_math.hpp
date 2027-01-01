// sqrt, exp, ln, sin and so on for ordinary floats, written from scratch: nothing here calls the C library's
// functions, only + - * /, the square root that every processor has, and tests of the bits.
//
// Most results are off by less than one unit in the last place. To get there, the steps that matter carry
// a second float with what the first one couldn't hold (Two). Tables bring the argument close to 0, where
// a short series does the rest.
#pragma once

#include <cmath>       // only for sqrt, floor, ceil, fabs and such, which are single steps of the processor
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>

#include "float_tables.hpp"
#include "limb.hpp"

namespace ash {
namespace flt {

using std::ceil;
using std::fabs;
using std::floor;
using std::sqrt;
using C = std::complex<double>;

inline constexpr double PI = 0x1.921fb54442d18p+1, HALF_PI = 0x1.921fb54442d18p+0, HALF_PI_LO = 0x1.1a62633145c07p-54;
inline constexpr double LN2_HI = 0x1.62e42fefa0000p-1, LN2_LO = 0x1.cf79abc9e3b3ap-40;   // the first one has 40 bits
inline constexpr double INF = std::numeric_limits<double>::infinity();
inline constexpr double NAN_ = std::numeric_limits<double>::quiet_NaN();

inline std::uint64_t bits_of(double x) {
    std::uint64_t b;
    std::memcpy(&b, &x, 8);
    return b;
}
inline double of_bits(std::uint64_t b) {
    double x;
    std::memcpy(&x, &b, 8);
    return x;
}
inline bool is_nan(double x) { return x != x; }
inline bool is_finite(double x) { return (bits_of(x) >> 52 & 0x7ff) != 0x7ff; }
inline double with_sign(double x, double s) {
    constexpr std::uint64_t TOP = 1ull << 63;
    return of_bits((bits_of(x) & ~TOP) | (bits_of(s) & TOP));
}
inline double nearest(double x) {   // a whole number, for |x| < 2**51
    constexpr double BIG = 6755399441055744.0;
    volatile double shifted = x + BIG;
    return shifted - BIG;
}

// ---- pairs ----

inline Two quick_sum(double a, double b) {   // a is the larger one
    double s = a + b;
    return {s, b - (s - a)};
}
inline Two sum(double a, double b) {
    double s = a + b, t = s - a;
    return {s, (a - (s - t)) + (b - t)};
}
inline Two sum(Two a, Two b) {
    Two s = sum(a.hi, b.hi);
    return quick_sum(s.hi, s.lo + a.lo + b.lo);
}
inline Two times(double a, double b) {
    constexpr double SPLIT = 134217729.0;
    double t = SPLIT * a, ah = t - (t - a), al = a - ah;
    t = SPLIT * b;
    double bh = t - (t - b), bl = b - bh, p = a * b;
    return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}
inline Two times(Two a, Two b) {
    Two p = times(a.hi, b.hi);
    return quick_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
inline Two over(Two a, Two b) {
    double q = a.hi / b.hi;
    Two p = times(q, b.hi);
    return quick_sum(q, ((a.hi - p.hi) - p.lo + a.lo - q * b.lo) / b.hi);
}
inline Two root(Two a) {
    if (!(a.hi > 0)) return {0, 0};
    double s = sqrt(a.hi);
    Two p = times(s, s);
    return quick_sum(s, ((a.hi - p.hi) - p.lo + a.lo) / (2 * s));
}
inline Two negative(Two a) { return {-a.hi, -a.lo}; }

// ---- powers of 2 ----

inline double scaled(double x, int e) {   // x * 2**e
    while (e > 1000) x *= 0x1p1000, e -= 1000;
    while (e < -960) {
        if (e < -3000) return x * 0;
        // keep all bits until the last step, so that a tiny result is only rounded once
        if (e >= -1980) return x * of_bits((std::uint64_t)(e + 960 + 1023) << 52) * 0x1p-960;
        x *= 0x1p-960, e += 960;
    }
    return x * of_bits((std::uint64_t)(e + 1023) << 52);
}
inline double split_power(double x, int& e) {   // x = m * 2**e with 0.5 <= |m| < 1
    e = 0;
    if (x == 0 || !is_finite(x)) return x;
    if (fabs(x) < 0x1p-1022) x *= 0x1p64, e = -64;
    std::uint64_t b = bits_of(x);
    e += (int)(b >> 52 & 0x7ff) - 1022;
    return of_bits((b & ~(0x7ffull << 52)) | (1022ull << 52));
}

// ---- exp and ln ----

inline Two exp_pair(Two x, int& e) {   // e**x as a pair times 2**e, for |x| < 800
    constexpr double STEP_HI = LN2_HI / 64, STEP_LO = LN2_LO / 64;
    double k = nearest(x.hi * 92.332482616893656877);
    int n = (int)k;
    double a = x.hi - k * STEP_HI, r = a - k * STEP_LO;
    double left = ((a - r) - k * STEP_LO) + x.lo;
    const Two& t = EXPS[n & 63];
    e = (n - (n & 63)) / 64;
    double r2 = r * r;
    double more = r2 * (0.5 + r * (1.0 / 6 + r * (1.0 / 24 + r * (1.0 / 120 + r * (1.0 / 720 + r / 5040)))));
    Two p = times(t.hi, r);
    Two s = quick_sum(t.hi, p.hi);
    return quick_sum(s.hi, s.lo + (p.lo + t.lo + t.hi * (more + left) + t.lo * r));
}

inline double exp_of(Two x) {
    if (x.hi > 709.79) return x.hi < 709.7827128933841 ? 0x1.fffffffffffffp+1023 : INF;
    if (x.hi < -745.2) return 0;
    if (is_nan(x.hi)) return x.hi;
    int e;
    Two y = exp_pair(x, e);
    return e < -1000 || e > 1000 ? scaled(y.hi + y.lo, e) : (y.hi + y.lo) * of_bits((std::uint64_t)(e + 1023) << 52);
}

inline double exp(double x) {
    if (!(fabs(x) < 708)) return exp_of({x, 0});
    // the same as exp_pair, without what only matters for pairs
    constexpr double STEP_HI = LN2_HI / 64, STEP_LO = LN2_LO / 64;
    double k = nearest(x * 92.332482616893656877);
    int n = (int)k;
    double r = (x - k * STEP_HI) - k * STEP_LO, r2 = r * r;
    const Two& t = EXPS[n & 63];
    double p = r + r2 * (0.5 + r * (1.0 / 6 + r * (1.0 / 24 + r * (1.0 / 120))));
    double y = t.hi + (t.lo + t.hi * p);
    return y * of_bits((std::uint64_t)((n >> 6) + 1023) << 52);
}

inline Two ln_pair(double x) {   // for 0 < x < infinity
    int e = 0;
    if (x < 0x1p-1022) x *= 0x1p64, e = -64;
    std::uint64_t b = bits_of(x);
    e += (int)(b >> 52) - 1023;
    double z = of_bits((b & 0xfffffffffffffull) | 0x3ff0000000000000ull);
    if (z > 1.4140625) z /= 2, e++;
    int k = (int)(z * 128 + 0.5);
    double c = k / 128.0, f = z - c;
    const Two& t = LOGS[k - 89];
    double r = f / c, high = of_bits(bits_of(r) & ~0x7ffffffull);     // 26 bits, so that its square is exact
    double low = (f - high * c) / c;
    double square = high * high / 2;
    double more = r * r * r * (1.0 / 3 - r * (1.0 / 4 - r * (1.0 / 5 - r * (1.0 / 6 - r * (1.0 / 7 - r * (1.0 / 8 - r / 9))))));
    Two s = sum(e * LN2_HI, t.hi), u = sum(s.hi, high), v = sum(u.hi, -square);
    return quick_sum(v.hi, v.lo + (u.lo + (s.lo + (low + (more - low * (high + low / 2) + (e * LN2_LO + t.lo))))));
}

inline double log(double x) {
    if (!(x > 0)) return x == 0 ? -INF : NAN_;
    if (x == INF) return x;
    return ln_pair(x).hi;
}

inline Two ln1p_pair(double x) {   // ln(1 + x) for x > -1
    if (fabs(x) < 0x1p-8) {
        double high = of_bits(bits_of(x) & ~0x7ffffffull), low = x - high;
        double more = x * x * x * (1.0 / 3 - x * (1.0 / 4 - x * (1.0 / 5 - x * (1.0 / 6 - x * (1.0 / 7 - x / 8)))));
        Two s = quick_sum(x, -high * high / 2);
        return quick_sum(s.hi, s.lo + (more - low * (high + low / 2)));
    }
    Two s = sum(1.0, x), r = ln_pair(s.hi);
    return quick_sum(r.hi, r.lo + s.lo / s.hi);
}
inline double log1p(double x) {
    if (!(x > -1)) return x == -1 ? -INF : NAN_;
    return x == INF || x == 0 ? x : ln1p_pair(x).hi;
}
inline double log2(double x) {
    if (!(x > 0) || x == INF) return log(x);
    int e;
    double m = split_power(x, e);
    if (m == 0.5) return e - 1;
    if (m < 0.70710678118654752) m *= 2, e--;
    Two r = times(ln_pair(m), {0x1.71547652b82fep+0, 0x1.777d0ffda0d24p-56}), s = sum((double)e, r.hi);
    return s.hi + (s.lo + r.lo);
}
inline double log10(double x) {
    if (!(x > 0) || x == INF) return log(x);
    Two r = times(ln_pair(x), {0x1.bcb7b1526e50ep-2, 0x1.95355baaafad3p-57});
    return r.hi + r.lo;
}
inline double expm1(double x) {
    if (fabs(x) < 0x1p-6) {
        if (fabs(x) < 0x1p-54) return x;
        double r2 = x * x;
        return x + (r2 / 2 + r2 * x * (1.0 / 6 + x * (1.0 / 24 + x * (1.0 / 120 + x * (1.0 / 720 + x * (1.0 / 5040 + x / 40320))))));
    }
    if (x > 40) return exp(x);
    if (x < -40) return -1;
    if (is_nan(x)) return x;
    int e;
    Two y = exp_pair({x, 0}, e);
    double unit = of_bits((std::uint64_t)(e + 1023) << 52);
    Two r = sum(y.hi * unit, -1.0);
    return r.hi + (r.lo + y.lo * unit);
}

inline bool is_whole(double x) { return floor(x) == x; }
inline bool is_odd(double x) { return fabs(x) < 0x1p53 && is_whole(x) && ((long long)x & 1); }

inline double pow(double x, double y) {
    if (y == 0 || x == 1) return 1;
    if (y == 1) return x;
    if (y == 2) return x * x;
    if (is_nan(x) || is_nan(y)) return NAN_;
    if (!is_finite(y)) return fabs(x) == 1 ? 1 : (fabs(x) > 1) == (y > 0) ? INF : 0;
    bool minus = std::signbit(x) && is_odd(y);
    if (x == 0 || !is_finite(x)) {
        double r = (x == 0) == (y > 0) ? 0.0 : INF;
        return minus ? -r : r;
    }
    if (x < 0 && !is_whole(y)) return NAN_;
    Two l = ln_pair(fabs(x));
    double r;
    if (fabs(y) > 0x1p80 || fabs(y * l.hi) > 800) {
        r = (l.hi > 0) == (y > 0) ? INF : 0.0;
        if (l.hi == 0) r = 1;
    } else {
        Two p = times(y, l.hi);
        r = exp_of(quick_sum(p.hi, p.lo + y * l.lo));
    }
    return minus ? -r : r;
}
inline double cbrt(double x) {
    if (x == 0 || !is_finite(x)) return x;
    Two l = ln_pair(fabs(x)), third = over(l, {3.0, 0});
    return with_sign(exp_of(third), x);
}

// ---- sin, cos and tan ----

// x = q * pi/2 + r. Gives q modulo 4 and r, with |r| <= pi/4 or a bit more.
inline int quarter_turns(double x, Two& r) {
    double size = fabs(x);
    if (size < 0.7853981633974483) {
        r = {x, 0};
        return 0;
    }
    if (size < 0x1p20) {
        // pi/2 in pieces of 33 bits, so that q times each is exact
        constexpr double P1 = 0x1.921fb54400000p+0, P2 = 0x1.0b4611a600000p-34, P3 = 0x1.3198a2e000000p-69, P4 = 0x1.b839a252049c1p-104;
        double q = nearest(x * 0.63661977236758134308);
        Two a = sum(x - q * P1, -q * P2), b = sum(a.hi, -q * P3);
        r = quick_sum(b.hi, b.lo + a.lo - q * P4);
        return (int)((long long)q & 3);
    }
    // For larger ones: only the binary digits of 2/pi that matter (M. Payne and R. Hanek, 1983).
    std::uint64_t b = bits_of(size), m = (b & 0xfffffffffffffull) | 1ull << 52;
    int e = (int)(b >> 52) - 1075;                    // size = m * 2**e
    // 2/pi in words: word k counts 2**(-64*(k+1)). What is a multiple of 4 after multiplying is left out.
    int skip = e > 2 ? e - 2 : 0, word = skip / 64, shift = skip % 64;
    std::uint64_t window[4], product[4] = {};
    for (int i = 0; i < 4; i++) {                     // window[3] is the top one
        int at = word + i;
        window[3 - i] = shift ? TWO_OVER_PI[at] << shift | TWO_OVER_PI[at + 1] >> (64 - shift) : TWO_OVER_PI[at];
    }
    std::uint64_t carry = 0;
    for (int i = 0; i < 4; i++) {
        Wide t = add_wide(mul_wide(window[i], m), carry);
        product[i] = t.lo;
        carry = t.hi;
    }
    // Now 2/pi * size = product / 2**(256 + skip - e), modulo 4. Bring the point behind the two top bits.
    int up = e - skip;                                // 2 or less: product counts 2**(up - 256)
    up = 2 - up;                                      // 0 for large ones; small ones have a few bits in carry
    if (up) {
        for (int i = 0; i < 3; i++) product[i] = up < 64 ? product[i] >> up | product[i + 1] << (64 - up) : product[i + 1];
        product[3] = up < 64 ? product[3] >> up | carry << (64 - up) : carry;
    }
    int q = (int)(product[3] >> 62);
    bool minus = product[3] >> 61 & 1;                // more than half a quarter turn: go down from the next one
    for (int i = 3; i > 0; i--) product[i] = product[i] << 2 | product[i - 1] >> 62;
    product[0] <<= 2;
    if (minus) {
        q++;
        for (auto& w : product) w = ~w;
    }
    double part = 0x1p-64;
    int top = 3;
    if (!product[3]) top = 2, part = 0x1p-128;
    int zeros = 0;
    while (!(product[top] << zeros >> 63)) zeros++;
    std::uint64_t first = zeros ? product[top] << zeros | product[top - 1] >> (64 - zeros) : product[top];
    std::uint64_t second = zeros ? product[top - 1] << zeros | product[top - 2] >> (64 - zeros) : product[top - 1];
    part *= of_bits((std::uint64_t)(1023 - zeros) << 52);
    Two f = quick_sum((double)(first >> 11) * 2048 * part, ((double)(first & 2047) + (double)second * 0x1p-64) * part);
    r = times(f, {HALF_PI, HALF_PI_LO});
    if (minus != (x < 0)) r = negative(r);
    return (x < 0 ? -q : q) & 3;
}

inline void sin_cos_pair(Two r, Two& s, Two& c) {   // |r| <= 0.8
    bool minus = r.hi < 0;
    if (minus) r = negative(r);
    int k = (int)(r.hi * 32 + 0.5);
    Two d = quick_sum(r.hi - k / 32.0, r.lo);
    double x = d.hi, x2 = x * x;
    double sine = x * x2 * (-1.0 / 6 + x2 * (1.0 / 120 + x2 * (-1.0 / 5040 + x2 / 362880))) + d.lo;    // without x
    double cosine = x2 * (-0.5 + x2 * (1.0 / 24 + x2 * (-1.0 / 720 + x2 / 40320))) - x * d.lo;            // without 1
    if (k == 0) {
        s = quick_sum(x, sine);
        Two square = times(x, x);
        c = quick_sum(1.0, -square.hi / 2);
        c = quick_sum(c.hi, c.lo + (cosine + square.hi / 2 - square.lo / 2));
    } else {
        const Two &S = SINES[k], &K = COSINES[k];
        Two a = times(K.hi, x), b = times(S.hi, x), u = quick_sum(S.hi, a.hi), v = quick_sum(K.hi, -b.hi);
        s = quick_sum(u.hi, u.lo + (a.lo + S.lo + K.lo * x + K.hi * sine + S.hi * cosine));
        c = quick_sum(v.hi, v.lo + (K.lo - b.lo - S.lo * x + K.hi * cosine - S.hi * sine));
    }
    if (minus) s = negative(s);
}

inline void sin_cos_pairs(double x, Two& s, Two& c) {
    Two r, a, b;
    int q = quarter_turns(x, r);
    sin_cos_pair(r, a, b);
    if (q & 1) {
        s = b;
        c = negative(a);
    } else {
        s = a;
        c = b;
    }
    if (q & 2) s = negative(s), c = negative(c);
}
inline void sin_cos(double x, double& s, double& c) {
    if (!is_finite(x)) {
        s = c = NAN_;
        return;
    }
    Two a, b;
    sin_cos_pairs(x, a, b);
    s = x == 0 ? x : a.hi;
    c = b.hi;
}
// One of them alone: from r in [-0.8, 0.8], with which = 0 for the sine and 1 for the cosine.
inline double sin_or_cos(double x, int which) {
    if (!is_finite(x)) return NAN_;
    Two r;
    int q = quarter_turns(x, r) + which;
    bool minus = q & 2;
    if (!(q & 1) && r.hi < 0) r = negative(r), minus = !minus;
    else if (r.hi < 0) r = negative(r);
    int k = (int)(r.hi * 32 + 0.5);
    double d = r.hi - k / 32.0, d2 = d * d, y;
    double sine = d * d2 * (-1.0 / 6 + d2 * (1.0 / 120 + d2 * (-1.0 / 5040))) + r.lo;
    double cosine = d2 * (-0.5 + d2 * (1.0 / 24 + d2 * (-1.0 / 720)));
    if (q & 1) {
        const Two &S = SINES[k], &K = COSINES[k];
        Two b = quick_sum(K.hi, -S.hi * d);
        y = b.hi + (b.lo + (K.lo + K.hi * cosine - S.hi * sine - d * r.lo * K.hi));
    } else if (k == 0) {
        y = d + sine;
    } else {
        const Two &S = SINES[k], &K = COSINES[k];
        Two a = times(K.hi, d), u = quick_sum(S.hi, a.hi);
        y = u.hi + (u.lo + (a.lo + S.lo + K.hi * sine + S.hi * cosine));
    }
    return minus ? -y : y;
}
inline double sin(double x) { return x == 0 ? x : sin_or_cos(x, 0); }
inline double cos(double x) { return sin_or_cos(x, 1); }
inline double tan(double x) {
    if (x == 0) return x;
    if (!is_finite(x)) return NAN_;
    Two s, c;
    sin_cos_pairs(x, s, c);
    return over(s, c).hi;
}

// ---- the inverse functions ----

inline Two atan_pair(Two y, Two x) {   // the angle of (x, y) for 0 <= y, 0 < x and y about x or less
    double t = y.hi / x.hi;
    int k = (int)(t * 32 + 0.5);
    if (k > 32) k = 32;
    if (k) {
        double c = k / 32.0;
        Two a = times(c, x.hi), b = times(c, y.hi);
        a.lo += c * x.lo;
        b.lo += c * y.lo;
        Two n = sum(y, negative(a));
        x = sum(x, b);
        y = n;
    }
    Two z = over(y, x);
    double z2 = z.hi * z.hi;
    double more = z.hi * z2 * (-1.0 / 3 + z2 * (1.0 / 5 + z2 * (-1.0 / 7 + z2 * (1.0 / 9 - z2 / 11))));
    if (!k) return quick_sum(z.hi, z.lo + more);
    Two s = quick_sum(ATANS[k].hi, z.hi);
    return quick_sum(s.hi, s.lo + (z.lo + ATANS[k].lo + more));
}
inline Two angle_pair(Two y, Two x) {   // the same for any y >= 0 and any x, not both 0
    bool left = x.hi < 0;
    if (left) x = negative(x);
    Two r;
    if (y.hi > x.hi)
        r = sum({HALF_PI, HALF_PI_LO}, negative(atan_pair(x, y)));
    else
        r = atan_pair(y, x);
    return left ? sum({2 * HALF_PI, 2 * HALF_PI_LO}, negative(r)) : r;
}
inline double atan2(double y, double x) {
    if (is_nan(x) || is_nan(y)) return NAN_;
    bool left = std::signbit(x);
    double a = fabs(y), b = fabs(x);
    if (a == 0) return with_sign(left ? PI : 0.0, y);
    if (b == 0) return with_sign(HALF_PI, y);
    if (a == INF || b == INF) return with_sign(a != b ? (a == INF ? HALF_PI : left ? PI : 0.0) : left ? 3 * (PI / 4) : PI / 4, y);
    int e, f;
    double m = split_power(a, e), n = split_power(b, f);
    if (e - f > 60) return with_sign(HALF_PI, y);
    if (f - e > 60) return with_sign(left ? PI : a / b, y);
    if (e > f) n = scaled(n, f - e);
    else m = scaled(m, e - f);
    Two r = angle_pair({m, 0}, {left ? -n : n, 0});
    return with_sign(r.hi, y);
}
inline double atan(double x) {
    double a = fabs(x);
    if (is_nan(x) || a < 0x1p-27) return x;
    if (a > 0x1p60) return with_sign(HALF_PI, x);
    return with_sign((a > 1 ? angle_pair({a, 0}, {1, 0}) : atan_pair({a, 0}, {1, 0})).hi, x);
}
inline Two side(double x) {   // sqrt(1 - x**2)
    Two p = times(x, x), s = sum(1.0, -p.hi);
    return root(quick_sum(s.hi, s.lo - p.lo));
}
inline double asin(double x) {
    double a = fabs(x);
    if (!(a <= 1)) return NAN_;
    if (a < 0x1p-27) return x;
    return with_sign(angle_pair({a, 0}, side(a)).hi, x);
}
inline double acos(double x) {
    if (!(fabs(x) <= 1)) return NAN_;
    if (x == 1) return 0;
    if (x == 0) return HALF_PI;
    return angle_pair(side(x), {x, 0}).hi;
}

// ---- sinh and its family ----

inline double sinh(double x) {
    double a = fabs(x);
    if (a < 0.25) {
        double x2 = x * x;
        return x + x * x2 * (1.0 / 6 + x2 * (1.0 / 120 + x2 * (1.0 / 5040 + x2 * (1.0 / 362880 + x2 * (1.0 / 39916800 + x2 / 6227020800.0)))));
    }
    if (is_nan(x)) return x;
    if (a > 711) return with_sign(INF, x);
    int e;
    Two y = exp_pair({a, 0}, e);
    if (a > 40) return with_sign(scaled(y.hi, e - 1), x);
    double unit = of_bits((std::uint64_t)(e + 1022) << 52);
    y = {y.hi * unit, y.lo * unit};
    Two z = over({0.25, 0}, y), r = sum(y, negative(z));
    return with_sign(r.hi, x);
}
inline double cosh(double x) {
    double a = fabs(x);
    if (is_nan(x)) return x;
    if (a > 711) return INF;
    int e;
    Two y = exp_pair({a, 0}, e);
    if (a > 40) return scaled(y.hi, e - 1);
    double unit = of_bits((std::uint64_t)(e + 1022) << 52);
    y = {y.hi * unit, y.lo * unit};
    return sum(y, over({0.25, 0}, y)).hi;
}
inline double tanh(double x) {
    double a = fabs(x);
    if (is_nan(x) || a < 0x1p-28) return x;
    if (a > 22) return with_sign(1.0, x);
    if (a < 0.25) {
        double x2 = x * x;
        Two s = quick_sum(a, a * x2 * (1.0 / 6 + x2 * (1.0 / 120 + x2 * (1.0 / 5040 + x2 * (1.0 / 362880 + x2 * (1.0 / 39916800 + x2 / 6227020800.0))))));
        Two p = times(a, a), c = quick_sum(1.0, p.hi / 2);
        c = quick_sum(c.hi, c.lo + p.lo / 2 + x2 * x2 * (1.0 / 24 + x2 * (1.0 / 720 + x2 * (1.0 / 40320 + x2 * (1.0 / 3628800 + x2 / 479001600.0)))));
        return with_sign(over(s, c).hi, x);
    }
    int e;
    Two y = exp_pair({2 * a, 0}, e);
    double unit = of_bits((std::uint64_t)(e + 1023) << 52);
    y = {y.hi * unit, y.lo * unit};
    return with_sign(over(sum(y, {-1.0, 0}), sum(y, {1.0, 0})).hi, x);
}
inline Two ln_of(Two x) {   // of a pair
    Two r = ln_pair(x.hi);
    return quick_sum(r.hi, r.lo + x.lo / x.hi);
}
inline double asinh(double x) {
    double a = fabs(x);
    if (!is_finite(x) || a < 0x1p-28) return x;
    if (a > 0x1p28) return with_sign(sum(ln_pair(a), {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56}).hi, x);
    Two p = times(a, a), r = root(sum({1.0, 0}, p));
    if (a > 0.5) return with_sign(ln_of(sum(r, {a, 0})).hi, x);
    // ln(1 + (x + x**2/(1 + sqrt(1 + x**2))))
    Two t = sum({a, 0}, over(p, sum({1.0, 0}, r))), y = ln1p_pair(t.hi);
    return with_sign(y.hi + (y.lo + t.lo / (1 + t.hi)), x);
}
inline double acosh(double x) {
    if (!(x >= 1)) return NAN_;
    if (x == INF) return x;
    if (x > 0x1p28) return sum(ln_pair(x), {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56}).hi;
    double t = x - 1;
    Two p = times(t, t), r = root(sum(p, {2 * t, 0})), s = sum(r, {t, 0});        // exact to the end near 1
    Two y = ln1p_pair(s.hi);
    return y.hi + (y.lo + s.lo / (1 + s.hi));
}
inline double atanh(double x) {
    double a = fabs(x);
    if (!(a <= 1)) return NAN_;
    if (a == 1) return with_sign(INF, x);
    if (a < 0x1p-28) return x;
    Two t = over({2 * a, 0}, sum(1.0, -a)), y = ln1p_pair(t.hi);
    return with_sign((y.hi + (y.lo + t.lo / (1 + t.hi))) / 2, x);
}

inline double hypot(double x, double y) {
    x = fabs(x), y = fabs(y);
    if (x == INF || y == INF) return INF;
    if (is_nan(x) || is_nan(y)) return NAN_;
    if (x < y) {
        double t = x;
        x = y;
        y = t;
    }
    if (y == 0) return x;
    double unit = 1;
    if (x > 0x1p500) unit = 0x1p600, x *= 0x1p-600, y *= 0x1p-600;
    else if (y < 0x1p-450) unit = 0x1p-600, x *= 0x1p600, y *= 0x1p600;
    if (x > y * 0x1p60) return x * unit;
    double h = sqrt(x * x + y * y);
    Two a = times(x, x), b = times(y, y), c = times(h, h);
    return (h + (((a.hi - c.hi) + b.hi) - c.lo + a.lo + b.lo) / (2 * h)) * unit;
}

// ---- erf and gamma ----

inline double erfc_scaled(double x) {   // exp(x**2)*erfc(x) for x >= 0.5
    double t = 2 * (x - 4) / (x + 4), a = 0, b = 0;
    for (int k = 33; k > 0; k--) {
        double next = t * a - b + ERFC[k];
        b = a;
        a = next;
    }
    return (t / 2 * a - b + ERFC[0] / 2) / (1 + 2 * x);
}
inline double small_erf(double x) {   // |x| <= 1
    double x2 = x * x, r = 0;
    for (int k = 19; k > 0; k--) r = r * x2 + ERF[k];
    return x * ERF[0] + x * x2 * r;
}
inline double erfc(double x) {
    if (is_nan(x)) return x;
    if (x < 0.5) return x < -6 ? 2 : x < -1 ? 2 - erfc(-x) : 1 - small_erf(x);
    if (x > 27.3) return 0;
    Two p = times(x, x);
    return exp_of({-p.hi, -p.lo}) * erfc_scaled(x);
}
inline double erf(double x) {
    if (is_nan(x)) return x;
    if (fabs(x) < 1) return small_erf(x);
    return with_sign(fabs(x) > 6 ? 1.0 : 1 - erfc(fabs(x)), x);
}

inline double sin_pi(double x) {   // sin(pi*x)
    double a = fabs(x);
    if (!is_finite(x)) return NAN_;
    if (a >= 0x1p52) return 0;
    double q = floor(2 * a + 0.5);
    Two r = times({a - q / 2, 0}, {PI, 2 * HALF_PI_LO}), s, c;
    sin_cos_pair(r, s, c);
    int k = (int)((long long)q & 3);
    double y = k & 1 ? c.hi : s.hi;
    return (k >= 2) != (x < 0) ? -y : y;
}
inline double ln_gamma_of_2_plus(double x) {   // |x| <= 1/2
    double r = 0;
    for (int k = 29; k >= 0; k--) r = r * x + LOG_GAMMA[k];
    return r * x;
}
inline double stirling_rest(double x) {
    double y = 1 / (x * x);
    return (1.0 / 12 - y * (1.0 / 360 - y * (1.0 / 1260 - y * (1.0 / 1680 - y * (1.0 / 1188 - y * (691.0 / 360360 - y / 156)))))) / x;
}
inline double gamma(double x) {   // not a number where it is infinite, as in Python
    if (is_nan(x) || x == INF) return x;
    if (x == 0) return with_sign(INF, x);
    if (x < 0 && is_whole(x)) return NAN_;
    if (x < 0 && !(x > -0.5)) {
        if (x < -185) return is_odd(floor(x)) ? -0.0 : 0.0;
        double s = sin_pi(x), g = gamma(-x);
        return x < -170 ? -PI / s / g / x : -PI / (x * s * g);
    }
    if (x > 171.7) return INF;
    if (x >= 20) {
        Two l = ln_pair(x), p = times(x - 0.5, l.hi);
        Two t = sum(quick_sum(p.hi, p.lo + (x - 0.5) * l.lo), {-x, 0});
        t = sum(t, {0x1.d67f1c864beb5p-1, -0x1.65b5a1b7ff5dfp-55});       // ln(sqrt(2*pi))
        return exp_of(quick_sum(t.hi, t.lo + stirling_rest(x)));
    }
    if (x <= 0.5) return exp(ln_gamma_of_2_plus(x)) / (x * (1 + x));
    if (x <= 1.5) return exp(ln_gamma_of_2_plus(x - 1)) / x;
    Two product = {1, 0};
    while (x > 2.5) {
        x -= 1;
        product = times(product, {x, 0});
    }
    return exp(ln_gamma_of_2_plus(x - 2)) * product.hi;
}
inline double lgamma(double x) {   // ln|gamma(x)|
    if (is_nan(x)) return x;
    if (!is_finite(x)) return INF;
    if (x <= 0 && is_whole(x)) return INF;
    if (x < -0.5) return log(PI / fabs(x * sin_pi(x))) - lgamma(-x);
    if (x <= 0.5) return ln_gamma_of_2_plus(x) - log(fabs(x)) - log1p(x);
    if (x <= 1.5) return ln_gamma_of_2_plus(x - 1) - log(x);
    if (x <= 2.5) return ln_gamma_of_2_plus(x - 2);
    if (x < 20) return log(gamma(x));
    Two l = ln_pair(x), p = times(x - 0.5, l.hi);
    if (!is_finite(p.lo)) return x * (l.hi - 1);
    Two t = sum(quick_sum(p.hi, p.lo + (x - 0.5) * l.lo), {-x, 0});
    return t.hi + (t.lo + 0.91893853320467274178 + stirling_rest(x));
}

// ---- complex numbers ----

inline double abs(double x) { return fabs(x); }
inline double abs(C z) { return hypot(z.real(), z.imag()); }
inline double arg(C z) { return atan2(z.imag(), z.real()); }
inline C polar(double r, double angle) {
    double s, c;
    sin_cos(angle, s, c);
    return {r * c, r * s};
}
inline C exp(C z) {
    if (z.imag() == 0) return {exp(z.real()), z.imag()};
    if (z.real() > 700) {
        C half = polar(exp(z.real() / 2), z.imag());
        double more = exp(z.real() / 2);
        return {half.real() * more, half.imag() * more};
    }
    return polar(exp(z.real()), z.imag());
}
inline C log(C z) {
    double x = fabs(z.real()), y = fabs(z.imag()), r = x > y ? x : y, s = x > y ? y : x;
    if (r > 0.5 && r < 2) {       // near the unit circle: ln(r**2 + s**2)/2 without losing digits
        Two t = sum(times(r - 1, r + 1), times(s, s));
        // r + 1 can be rounded, but then r is so far from 1 that it doesn't matter
        if (fabs(t.hi) < 0.5) return {log1p(t.hi) / 2, arg(z)};
    }
    return {log(hypot(x, y)), arg(z)};
}
inline C sqrt(C z) {
    double x = z.real(), y = z.imag();
    if (x == 0 && y == 0) return {0, y};
    double unit = 1;
    if (fabs(x) > 0x1p1000 || fabs(y) > 0x1p1000) x /= 4, y /= 4, unit = 2;
    else if (fabs(x) < 0x1p-1000 && fabs(y) < 0x1p-1000) x *= 0x1p100, y *= 0x1p100, unit = 0x1p-50;
    double t = sqrt((fabs(x) + hypot(x, y)) / 2);
    if (x >= 0) return {t * unit, y / (2 * t) * unit};
    return {fabs(y) / (2 * t) * unit, with_sign(t, y) * unit};
}
inline C sin(C z) {
    double s, c;
    sin_cos(z.real(), s, c);
    return {s * cosh(z.imag()), c * sinh(z.imag())};
}
inline C cos(C z) {
    double s, c;
    sin_cos(z.real(), s, c);
    return {c * cosh(z.imag()), -s * sinh(z.imag())};
}
inline C sinh(C z) {
    double s, c;
    sin_cos(z.imag(), s, c);
    return {sinh(z.real()) * c, cosh(z.real()) * s};
}
inline C cosh(C z) {
    double s, c;
    sin_cos(z.imag(), s, c);
    return {cosh(z.real()) * c, sinh(z.real()) * s};
}
inline C tanh(C z) {
    double x = z.real(), y = z.imag();
    if (fabs(x) > 22) {
        double e = exp(-2 * fabs(x));
        return {with_sign(1.0, x), 4 * sin(y) * cos(y) * e};
    }
    double t = tan(y), s = sinh(x), k = cosh(x), secant = 1 + t * t, below = 1 + secant * s * s;
    if (!is_finite(t)) return {k / s, 0};
    return {secant * k * s / below, t / below};
}
inline C tan(C z) {
    C r = tanh(C(-z.imag(), z.real()));
    return {r.imag(), -r.real()};
}
inline C asinh(C z) {
    C a = sqrt(C(1 + z.imag(), -z.real())), b = sqrt(C(1 - z.imag(), z.real()));
    return {asinh(a.real() * b.imag() - a.imag() * b.real()), atan2(z.imag(), a.real() * b.real() - a.imag() * b.imag())};
}
inline C asin(C z) {
    C r = asinh(C(-z.imag(), z.real()));
    return {r.imag(), -r.real()};
}
inline C acos(C z) {
    C a = sqrt(C(1 - z.real(), -z.imag())), b = sqrt(C(1 + z.real(), z.imag()));
    return {2 * atan2(a.real(), b.real()), asinh(b.real() * a.imag() - b.imag() * a.real())};
}
inline C acosh(C z) {
    C a = sqrt(C(z.real() - 1, z.imag())), b = sqrt(C(z.real() + 1, z.imag()));
    return {asinh(a.real() * b.real() + a.imag() * b.imag()), 2 * atan2(a.imag(), b.real())};
}
inline C atanh(C z) {
    double x = z.real(), y = z.imag();
    if (y == 0 && fabs(x) < 1) return {atanh(x), y};
    double y2 = y * y, a = fabs(x);
    return {with_sign(log1p(4 * a / ((1 - a) * (1 - a) + y2)) / 4, x), atan2(2 * y, (1 - x) * (1 + x) - y2) / 2};
}
inline C atan(C z) {
    C r = atanh(C(-z.imag(), z.real()));
    return {r.imag(), -r.real()};
}
inline C pow(C z, C w) {
    if (w == C(0)) return 1;
    if (z == C(0)) return w.real() > 0 ? C(0) : C(NAN_, NAN_);
    return exp(w * log(z));
}
inline C pow(C z, double w) { return pow(z, C(w)); }

}  // namespace flt
}  // namespace ash
