// Numerical integration of formulas.

#include <cmath>

#include "formula.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

Complex scaled(const Real& w, const Complex& v, long long p) {
    return {multiply(w, v.re, p), multiply(w, v.im, p)};
}

Real size_of(const Complex& z, long long p) { return z.is_real() ? z.re.abs() : abs(z, p); }

// Runs the formula at one point and keeps the weighted totals.
struct Sampler {
    Formula& f;
    std::vector<Complex>& x;
    long long p;
    Complex total;
    Real size;

    void add(Complex point, const Real& weight) {
        x.back() = std::move(point);
        const Complex& v = f(x, p);
        total = plus(total, scaled(weight, v, p), p);
        size = plus(size, multiply(weight, size_of(v, p), p), p);
    }
};

struct Legendre {
    BigInt value, slope;
};

// P_m(x) and its slope in fixed point, where one is BASE**n.
Legendre legendre(const BigInt& x, long long m, std::size_t n, const BigInt& one) {
    BigInt before = one, now = x;
    for (long long k = 1; k < m; k++) {
        BigInt next = (BigInt::multiply_drop(x, now, n) * BigInt(2 * k + 1) - before * BigInt(k))
                          .over((limb)k + 1);
        before = std::move(now);
        now = std::move(next);
    }
    BigInt top = (BigInt::multiply_drop(x, now, n) - before) * BigInt(m);
    BigInt bottom = BigInt::multiply_drop(x, x, n) - one;
    return {std::move(now), BigInt::divmod(top.raise_limbs(n), bottom).first};
}

double rough_root(long long m, long long i) {   // the i-th root of P_m, as a float
    double x = flt::cos(3.14159265358979 * (4.0 * (double)i - 1) / (4.0 * (double)m + 2));
    for (int step = 0; step < 6; step++) {
        double before = 1, now = x;
        for (long long k = 1; k < m; k++) {
            double next = ((double)(2 * k + 1) * x * now - (double)k * before) / (double)(k + 1);
            before = now;
            now = next;
        }
        x -= now * (x * x - 1) / ((double)m * (x * now - before));
    }
    return x;
}

}  // namespace

std::vector<Node> gauss_nodes(long long m, long long digits) {
    long long keep = digits + 10;
    std::size_t n = limbs_for(keep + 2 * (long long)BigInt(m).digits()) + 1;
    BigInt one = BigInt(1).raise_limbs(n);
    std::vector<Node> nodes;
    for (long long i = 1; i <= (m + 1) / 2; i++) {
        check_interrupt();
        BigInt x;                         // odd m also has a point at 0
        if (2 * i <= m) {
            x = BigInt::from_limb((limb)(rough_root(m, i) * 1e19)).raise_limbs(n - 1);
            // Newton's method doubles the 15 or so digits each time.
            for (long long good = 12; good < (long long)n * LIMB_DIGITS; good *= 2) {
                Legendre at = legendre(x, m, n, one);
                x = x - BigInt::divmod(at.value.raise_limbs(n), at.slope).first;
            }
        }
        BigInt slope = m == 1 ? one : legendre(x, m, n, one).slope;
        BigInt bottom = BigInt::multiply_drop(one - BigInt::multiply_drop(x, x, n),
                                              BigInt::multiply_drop(slope, slope, n), n);
        BigInt weight = BigInt::divmod((one + one).raise_limbs(n), bottom).first;
        nodes.push_back({round(Real(x, -(long long)n), keep),
                         round(Real(weight, -(long long)n), keep)});
    }
    return nodes;
}

Estimate gauss(Formula& f, std::vector<Complex>& x, const Complex& a, const Complex& b,
               const std::vector<const Complex*>& nodes, long long p) {
    const Complex two{2, Real()};
    Complex half = divide(minus(b, a, p), two, p), middle = divide(plus(a, b, p), two, p);
    Sampler sums{f, x, p, {}, {}};
    for (std::size_t i = 0; i + 1 < nodes.size(); i += 2) {
        check_interrupt();
        const Real &t = nodes[i]->re, &weight = nodes[i + 1]->re;
        if (t.is_zero()) {
            sums.add(middle, weight);
            continue;
        }
        Complex step = scaled(t, half, p);
        sums.add(plus(middle, step, p), weight);
        sums.add(minus(middle, step, p), weight);
    }
    return {times(half, sums.total, p), multiply(size_of(half, p), sums.size, p)};
}

std::optional<Estimate> tanh_sinh(Formula& f, std::vector<Complex>& x, const Complex& a,
                                  const Complex& b, long long digits, long long p) {
    const Complex two{2, Real()};
    Complex half = divide(minus(b, a, p), two, p), middle = divide(plus(a, b, p), two, p);
    Real half_size = size_of(half, p), quarter_turn = divide(pi(p), 2, p);
    Real tiny = Real::from_decimal(1, -(digits + 5)), h = 1;
    Real tolerance = Real::from_decimal(1, -(digits - 5));
    Sampler sums{f, x, p, {}, {}};
    Complex previous;
    for (int level = 0; level < 14; level++) {
        if (level == 0) sums.add(middle, quarter_turn);
        for (long long k = 1;; k += level ? 2 : 1) {
            check_interrupt();
            Real t = multiply(k, h, p), u = exp({t, Real()}, p).re, down = divide(1, u, p);
            Real sinh2 = add(u, -down, p), cosh2 = add(u, down, p);
            Real v = exp({multiply(quarter_turn, sinh2, p), Real()}, p).re;   // e**(pi*sinh(t))
            Real v1 = add(v, 1, p), gap = divide(2, v1, p);   // distance from the end, over 1
            Real weight = divide(multiply(multiply(multiply(quarter_turn, cosh2, p), 2, p), v, p),
                                 multiply(v1, v1, p), p);
            if (compare(weight, tiny) < 0 || compare(gap, tiny) < 0) break;
            Complex step = scaled(gap, half, p);
            sums.add(minus(b, step, p), weight);
            sums.add(plus(a, step, p), weight);
        }
        Complex estimate = scaled(h, times(half, sums.total, p), p);
        Real size = multiply(multiply(half_size, sums.size, p), h, p);
        if (level) {
            Real change = size_of(minus(estimate, previous, p), p);
            if (compare(change, multiply(size, tolerance, p)) <= 0)
                return Estimate{std::move(estimate), std::move(size)};
        }
        previous = std::move(estimate);
        h = divide(h, 2, p);
    }
    return std::nullopt;
}

}  // namespace ash
