// Special functions of real numbers in fixed point: a BigInt v stands for v / BASE**n.
// The formulas are those of special.cpp and ashmath/special, which work for complex numbers too.
#include <algorithm>
#include <cmath>
#include <map>

#include "binary.hpp"
#include "fixed.hpp"
#include "float_math.hpp"
#include "parallel.hpp"
#include "special.hpp"

namespace ash {
namespace {

struct Fixed {
    std::size_t n;

    explicit Fixed(long long digits) : n(limbs_for(digits) + 1) {}

    BigInt of(const Real& x) const { return to_fixed(x, n); }
    BigInt whole(long long x) const { return BigInt(x).raise_limbs(n); }
    BigInt times(const BigInt& a, const BigInt& b) const { return BigInt::multiply_drop(a, b, n); }
    BigInt over(const BigInt& a, const BigInt& b) const {
        return BigInt::divmod(a.raise_limbs(n), b).first;
    }
    Real back(BigInt v, long long p) const { return from_fixed(std::move(v), n, p); }
};

BigInt scaled(const BigInt& x, long long factor) {   // factor >= 0
    BigInt r = BigInt::combine(x, (limb)factor, BigInt(), 0);
    return x.is_negative() ? -std::move(r) : r;
}

Real ln_of(const Real& x, long long p) { return ln({x, Real()}, p).re; }

// B_2, B_4, ... for the values of n that were used lately, as T(number, n)
template <class T, class Make>
const T& kept_bernoulli(std::size_t k, std::size_t n, Make make) {
    static thread_local std::map<std::size_t, std::vector<T>> all;
    if (all.size() > 20 && !all.count(n)) all.clear();
    std::vector<T>& values = all[n];
    while (values.size() < k) {
        std::size_t i = values.size() + 1;
        long long room = std::max(0ll, bernoulli(i, 5).top());
        values.push_back(make(bernoulli(i, (long long)n * LIMB_DIGITS + room + 5)));
    }
    return values[k - 1];
}

const BigInt& fixed_bernoulli(std::size_t k, const Fixed& f) {
    return kept_bernoulli<BigInt>(k, f.n, [&](const Real& x) { return f.of(x); });
}

const Binary& binary_bernoulli(std::size_t k, const Bits& bits) {
    Fixed f(((long long)bits.n + 1) * LIMB_DIGITS);
    return kept_bernoulli<Binary>(k, (std::size_t)bits.n, [&](const Real& x) { return bits.from(f.of(x), f.n); });
}

double bernoulli_size(std::size_t k) {   // log10 |B_2k|, a little too large
    static thread_local std::vector<double> sizes;
    while (sizes.size() < k) sizes.push_back((double)bernoulli(sizes.size() + 1, 5).top() + 1);
    return sizes[k - 1];
}

// How many terms with B_2k the sums in powers of 1/w need for p digits after the point.
std::size_t terms_for(double w, long long p, int m) {
    double place = flt::log10(w);
    for (std::size_t k = 1;; k++) {
        double size = bernoulli_size(k) - (double)(2 * k) * place;
        if (m > 1) size += (m - 1) * flt::log10((double)(2 * k + m - 1));
        if (size < -(double)p - 3 || k > (std::size_t)(4 * p + 50)) return k;
    }
}

// The sum of B_2k / (2k (2k - 1) w**(2k - 1)), given 1/w
Real stirling_tail(const BigInt& low, std::size_t terms, const Fixed& f, const Bits* bits, long long p) {
    if (bits) {
        Binary by = bits->from(low, f.n), square = bits->times(by, by), sum, next;
        for (std::size_t k = terms; k; k--) {
            bits->multiply(next, sum, square);
            sum = binary_bernoulli(k, *bits);
            Bits::divide(sum, (limb)(2 * k * (2 * k - 1)));
            Bits::add(sum, next);
        }
        return f.back(bits->back(bits->times(sum, by), f.n), p);
    }
    BigInt square = f.times(low, low), sum;
    for (std::size_t k = terms; k; k--)
        sum = f.times(sum, square) + fixed_bernoulli(k, f).over((limb)(2 * k * (2 * k - 1)));
    return f.back(f.times(sum, low), p);
}

// z (z + 1) ... (z + count - 1) as a number with p digits
Real rising(const Real& z, long long count, const Fixed& f, const Bits* bits, long long p) {
    BigInt at = f.of(z), product = f.whole(1);
    if (bits) {
        Binary x = bits->from(at, f.n), one = bits->whole(1), r = one, next;
        for (long long k = 0; k < count; k++) {
            bits->multiply(next, r, x);
            r = next;
            Bits::add(x, one);
        }
        return f.back(bits->back(r, f.n), p);
    }
    for (long long k = 0; k < count; k++) product = f.times(product, at + f.whole(k));
    return f.back(std::move(product), p);
}

// log Gamma(w) without the product that got w there
Real stirling(const Real& w, const Fixed& f, const Bits* bits, long long p) {
    double size = (double)w.top() < 15 ? rough_double(w) : flt::pow(10.0, (double)w.top());
    Real tail = stirling_tail(f.of(divide(1, w, p + 5)), terms_for(size, p, 0), f, bits, p);
    static thread_local Real log_2pi;
    static thread_local long long have = 0;
    if (have < p) {
        log_2pi = ln_of(multiply(2, pi(p + 5), p + 5), p + 5);
        have = p;
    }
    Real half = divide(1, 2, EXACT + 5);
    Real main = multiply(add(w, -half, EXACT), ln_of(w, p + 5), p + 5);
    return add(add(add(main, -w, p + 5), multiply(log_2pi, half, p + 5), p + 5), tail, p);
}

struct Lifted {
    Real log, product;
};

constexpr long long MOST_BITS = 1000;                    // digits, for Bits

Lifted lift(const Real& z, long long p) {
    long long digits = std::max(0ll, z.top()) + 1;
    p += 2 * digits;
    long long count = z.top() > 9 ? 0
                                  : std::max(0ll, (long long)std::ceil((double)p * 0.5 + 8 - rough_double(z)));
    Fixed f(p + 10);
    Bits bits(std::min(p, MOST_BITS) + 10);
    const Bits* fast = p <= MOST_BITS ? &bits : nullptr;
    Real product = count ? rising(z, count, f, fast, p) : Real(1);
    return {stirling(add(z, count, EXACT), f, fast, p), std::move(product)};
}

}  // namespace

bool fits_fast_gamma(const Real& z) { return z.sign() > 0 && z.top() >= -3 && z.top() < 100; }

Real fast_gamma(const Real& z, long long p) {
    Lifted at = lift(z, p + 5);
    return divide(exp({std::move(at.log), Real()}, p + 5).re, at.product, p);
}

Real fast_log_gamma(const Real& z, long long p) {
    if (equal(z, 1) || equal(z, 2)) return 0;
    for (long long more = 5;;) {
        Lifted at = lift(z, p + more);
        Real value = add(at.log, -ln_of(at.product, p + more), p);
        long long lost = at.log.top() - value.top();     // near 1 and 2 it is nearly 0
        if (lost < more) return value;
        more = lost + 5;
    }
}

namespace {

// polygamma, with lost as how many digits it lost
Real polygamma(int m, const Real& z, long long p, long long& lost) {
    double size = rough_double(z);
    double wide = flt::log10(std::max(size, (double)p) + 10) * (m + 1);
    long long digits = p + 12 + (long long)wide + 2 * std::max(0ll, -z.top()) * (m + 1);
    long long count = std::max(0ll, (long long)std::ceil((double)digits * 0.45 + 5 + m - size));
    double w = size + (double)count;
    Fixed f(digits);
    BigInt at = f.of(z), top = at + f.whole(count), low = f.over(f.whole(1), top);
    BigInt square = f.times(low, low), sum;
    std::size_t terms = terms_for(w, digits, m);
    if (digits <= MOST_BITS) {
        Bits bits(digits);
        Binary by = bits.from(square, f.n), total, next;
        for (std::size_t k = terms; k; k--) {
            bits.multiply(next, total, by);
            total = binary_bernoulli(k, bits);
            if (!m) Bits::divide(total, 2 * k);
            for (int j = 1; j < m; j++) Bits::multiply(total, (limb)(2 * k) + (limb)j);
            Bits::add(total, next);
        }
        sum = bits.back(total, f.n);
        terms = 0;
    }
    for (std::size_t k = terms; k; k--) {
        const BigInt& b = fixed_bernoulli(k, f);
        BigInt c;
        if (!m) {
            c = b.over(2 * k);
        } else {
            c = b;                                     // times (2k + m - 1)! / (2k)!
            for (int j = 1; j < m; j++) c = scaled(c, (long long)(2 * k) + j);
        }
        sum = f.times(sum, square) + c;
    }
    sum = f.times(sum, square);
    if (!m) {
        // the sum of 1/(z + j), as one fraction
        BigInt above, below = f.whole(1);
        long long j = 0;
        if (digits <= MOST_BITS) {
            Bits bits(digits);
            Binary here = bits.from(at, f.n), one = bits.whole(1), over, under = one, next;
            for (; j < count; j++) {
                bits.multiply(next, over, here);
                Bits::add(next, under);
                over = next;
                bits.multiply(next, under, here);
                under = next;
                Bits::add(here, one);
            }
            above = bits.back(over, f.n);
            below = bits.back(under, f.n);
        }
        for (; j < count; j++) {
            BigInt here = at + f.whole(j);
            above = f.times(above, here) + below;
            below = f.times(below, here);
        }
        if (count) sum = sum + f.over(above, below);
        sum = sum + low.over(2);
        Real log = ln_of(from_fixed(std::move(top), f.n, digits), p + 10);
        Real value = add(log, -f.back(std::move(sum), p + 10), p + 10);
        lost = value.is_zero() ? p : log.top() - value.top();
        return value;
    }
    BigInt factorial = f.whole(1);                       // (m - 1)!
    for (int j = 2; j < m; j++) factorial = scaled(factorial, j);
    sum = sum + factorial + scaled(f.times(factorial, low), m).over(2);
    for (int j = 0; j < m; j++) sum = f.times(sum, low);
    BigInt back;
    for (long long j = 0; j < count; j++) {
        BigInt one = f.over(f.whole(1), at + f.whole(j)), power = one;
        for (int i = 0; i < m; i++) power = f.times(power, one);
        back = back + power;
    }
    sum = sum + scaled(f.times(back, factorial), m);
    Real value = f.back(std::move(sum), p);
    return m % 2 ? value : -value;
}

}  // namespace

// The derivative m of the logarithm of Gamma', for z > 0
Real polygamma(int m, const Real& z, long long p) {
    for (long long more = 7;;) {
        long long lost = 0;
        Real value = polygamma(m, z, p + more, lost);
        if (lost <= more) return round(value, p);
        if (lost > 100000) throw std::range_error("this is too close to where it is 0");
        more = lost + 7;
    }
}

// ---------------------------------------------------------------------------
// The mean of Gauss, and the complete elliptic integrals
// ---------------------------------------------------------------------------

namespace {

struct Mean {
    BigInt value, squares;   // the mean, and the sum of 2**(k - 1) (a_k - b_k)**2/4 over the steps
};

Mean mean_of(BigInt a, BigInt b, const Fixed& f) {   // both above 0
    Mean out;
    for (int k = 0;; k++) {
        BigInt half = (a - b).over(2);
        if (half.size() <= f.n / 2 && k) {            // the next step would change nothing
            out.value = (a + b).over(2);
            // the mean is (a + b)/2 - (a - b)**2/(16 a) to this order
            BigInt square = f.times(half, half);
            out.value = out.value - f.over(square, a).over(4);
            out.squares = out.squares + BigInt(2).power((unsigned long long)k) * square;
            return out;
        }
        out.squares = out.squares + BigInt(2).power((unsigned long long)k) * f.times(half, half);
        BigInt next = a - half;
        b = (a * b).isqrt();
        a = std::move(next);
    }
}

}  // namespace

Real fast_agm(const Real& a, const Real& b, long long p) {   // both above 0
    Real big = compare(a, b) < 0 ? b : a, small = compare(a, b) < 0 ? a : b;
    Real part = divide(small, big, p + 10);
    Fixed f(p + 10 - part.top());
    return multiply(f.back(mean_of(f.whole(1), f.of(part), f).value, p + 5), big, p);
}

std::pair<Real, Real> elliptic_K_and_E(const Real& m, long long p) {   // m < 1
    Real rest = add(1, -m, EXACT);
    Fixed f(p + 15 + std::max(0ll, -rest.top()) + std::max(0ll, m.top()));
    Mean mean = mean_of(f.whole(1), f.of(sqrt(rest, (long long)f.n * LIMB_DIGITS)), f);
    BigInt K = f.over(fixed_pi(f.n), mean.value).over(2);
    BigInt E = f.times(K, f.whole(1) - f.of(m).over(2) - mean.squares);
    return {f.back(std::move(K), p), f.back(std::move(E), p)};
}

// ---------------------------------------------------------------------------
// The second Bessel functions of whole orders, by their series with a logarithm
// ---------------------------------------------------------------------------

Real bessel_second(long long order, const Real& z, bool modified, long long p) {   // order >= 0, z > 0
    double size = rough_double(z);
    long long guard = (long long)((modified ? 0.87 : 0.44) * size) + 12;
    for (;; guard *= 2) {
        long long digits = p + guard;
        Fixed f(digits);
        digits += 5;
        Real half = divide(z, 2, digits), square = multiply(half, half, digits);
        BigInt t = f.of(square), I, H, term = f.whole(1), harmonic;
        for (long long j = 1; j <= order; j++) harmonic = harmonic + f.whole(1).over((limb)j);
        // I: the sum of t**k / (k! (order + 1)_k), and H: the same times H_k + H_(order + k)
        double edge = rough_double(square);
        bool done = digits <= MOST_BITS;
        if (done) {
            Bits bits(digits);
            Binary by = bits.from(t, f.n), here = bits.whole(1), sum, other, next, add = bits.from(harmonic, f.n);
            for (limb k = 0;; k++) {
                Bits::add(sum, here);
                bits.multiply(next, here, add);
                Bits::add(other, next);
                bits.multiply(next, here, by);
                here = next;
                limb a = k + 1, b = (limb)order + k + 1;
                Bits::divide(here, a);
                Bits::divide(here, b);
                if (!modified && here.size) here.minus = !here.minus;
                if (here.is_zero() && (double)a * (double)b > edge) break;
                next = bits.whole(a + b);
                Bits::divide(next, a);
                Bits::divide(next, b);
                Bits::add(add, next);
            }
            I = bits.back(sum, f.n);
            H = bits.back(other, f.n);
        }
        for (long long k = 0; !done; k++) {
            I = I + term;
            H = H + f.times(term, harmonic);
            term = f.times(term, t).over((limb)(k + 1)).over((limb)(order + k + 1));
            if (!modified) term = -std::move(term);
            if (term.is_zero() && (double)(k + 1) * (double)(order + k + 1) > edge) break;
            harmonic = harmonic + f.whole(1).over((limb)(k + 1)) + f.whole(1).over((limb)(order + k + 1));
        }
        static thread_local Real euler;
        static thread_local long long have = 0;
        if (have < digits) {
            euler = -polygamma(0, 1, digits + 20);
            have = digits + 20;
        }
        Real factorial = 1, power = 1;                   // (order - 1)! and (z/2)**order
        for (long long j = 1; j <= order; j++) {
            if (j < order) factorial = multiply(factorial, j, digits);
            power = multiply(power, half, digits);
        }
        // ln(z/2) I - (H/2 - gamma I), all times (z/2)**order / order!
        Real i = f.back(std::move(I), digits), h = f.back(std::move(H), digits);
        Real log = add(ln_of(half, digits), euler, digits);
        Real main = add(multiply(log, i, digits), -divide(h, 2, digits), digits), front = 0;
        long long most = std::max(multiply(log, i, 5).top(), h.top());
        if (order) {
            main = divide(multiply(main, power, digits), multiply(factorial, order, digits), digits);
            most += power.top() - multiply(factorial, order, 5).top() + 1;
            // the powers below: half the sum of (order - k - 1)!/k! (-+t)**k / (z/2)**order
            BigInt sum, next = f.whole(1);
            for (long long k = 0; k < order; k++) {
                sum = sum + next;
                if (k + 1 < order) {
                    next = f.times(next, t).over((limb)(k + 1)).over((limb)(order - k - 1));
                    if (modified) next = -std::move(next);
                }
            }
            front = divide(divide(multiply(f.back(std::move(sum), digits), factorial, digits), power, digits), 2,
                           digits);
            most = std::max(most, front.top());
        }
        Real value;
        if (modified) value = add(front, order % 2 ? main : -main, digits);
        else value = divide(multiply(add(main, -front, digits), 2, digits), pi(digits), digits);
        if (!value.is_zero() && most - value.top() + 5 <= guard) return round(value, p);
        if (guard > 100000) throw std::range_error("the series loses too many digits");
    }
}

// The sums of c[j] T_j(x) for x from -1 to 1, by Clenshaw's rule
std::vector<Real> chebyshev_sums(const std::vector<Real>& c, const std::vector<Real>& at, long long p) {
    long long top = -(1ll << 40);
    for (const Real& x : c)
        if (!x.is_zero()) top = std::max(top, x.top());
    if (top == -(1ll << 40)) return std::vector<Real>(at.size());
    std::vector<Real> out;
    Fixed f(p + 8);
    Real scale = Real::from_decimal(1, top + 1), back = Real::from_decimal(1, -top - 1);
    std::vector<BigInt> fixed;
    for (const Real& x : c) fixed.push_back(f.of(multiply(x, back, EXACT)));
    if (p + 8 <= MOST_BITS) {
        Bits bits(p + 8);
        std::vector<Binary> values;
        for (const BigInt& x : fixed) values.push_back(bits.from(x, f.n));
        for (const Real& x : at) {
            Binary twice = bits.from(f.of(x), f.n), a, b, next;
            Bits::multiply(twice, 2);
            for (std::size_t j = values.size(); j-- > 1;) {
                bits.multiply(next, a, twice);
                Bits::add(next, b, true);
                Bits::add(next, values[j]);
                b = a;
                a = next;
            }
            Bits::divide(twice, 2);
            bits.multiply(next, a, twice);
            Bits::add(next, b, true);
            Bits::add(next, values[0]);
            out.push_back(multiply(f.back(bits.back(next, f.n), p), scale, p));
        }
        return out;
    }
    for (const Real& x : at) {
        BigInt here = f.of(x), a, b;
        for (std::size_t j = fixed.size(); j-- > 1;) {
            BigInt next = scaled(f.times(a, here), 2) - b + fixed[j];
            b = std::move(a);
            a = std::move(next);
        }
        out.push_back(multiply(f.back(f.times(a, here) - b + fixed[0], p), scale, p));
    }
    return out;
}

namespace {

limb power_part(limb k, int& left) {   // k**(as much of left as fits in a word)
    limb r = 1;
    while (left > 0 && (double)r * (double)k < 1.8e19) {
        r *= k;
        left--;
    }
    return r;
}

}  // namespace

// The sum of z**(k - 1) / k**s over k = 1, 2, ..., for whole s from 1 to 8 and |z| < 1
Real fast_polylog(const Real& z, int s, long long p) {
    Fixed f(p + 12);
    BigInt x = f.of(z);
    try {
        Bits bits(p + 12);
        Binary by = bits.from(x, f.n), power = bits.whole(1), sum, term;
        for (long long k = 1; power.size; k++) {
            if (k % 1024 == 0) check_interrupt();
            term = power;
            for (int left = s; left > 0;) Bits::divide(term, power_part((limb)k, left));
            Bits::add(sum, term);
            bits.multiply(term, power, by);
            power = term;
        }
        return f.back(bits.back(sum, f.n), p);
    } catch (const TooLong&) {
    }
    BigInt power = f.whole(1), sum;
    for (long long k = 1; !power.is_zero(); k++) {
        if (k % 1024 == 0) check_interrupt();
        BigInt term = power;
        for (int left = s; left > 0;) term = term.over(power_part((limb)k, left));
        sum = sum + term;
        power = f.times(power, x);
    }
    return f.back(std::move(sum), p);
}

}  // namespace ash
