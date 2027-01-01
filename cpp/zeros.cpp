#include "zeros.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

using cd = std::complex<double>;
constexpr double PI = 3.14159265358979323846;
constexpr long long NOTHING = -(1ll << 62);

// ---------------------------------------------------------------------------
// Between Real and double
// ---------------------------------------------------------------------------

double to_double(const Real& x) {
    if (x.is_zero()) return 0;
    long long top = x.top();
    if (top < -300) return 0;
    if (top > 300) return x.is_negative() ? -1e300 : 1e300;
    double r = 0;
    for (std::size_t i = x.m.size(), used = 0; i-- && used < 2; used++)
        r += (double)x.m[i] * flt::pow(10.0, (double)(((long long)i + x.k.clamp()) * LIMB_DIGITS));
    return x.is_negative() ? -r : r;
}

Real real_of(double x) {   // exactly the 17 digits printf gives
    if (x == 0) return Real();
    char text[40];
    std::snprintf(text, sizeof text, "%.16e", x);
    std::string all(text), digits;
    std::size_t e = all.find('e');
    for (std::size_t i = 0; i < e; i++)
        if (all[i] >= '0' && all[i] <= '9') digits += all[i];
    long long exponent = std::stoll(all.substr(e + 1)) - (long long)(digits.size() - 1);
    BigInt m = BigInt::parse(digits.c_str(), digits.size());
    return Real::from_decimal(x < 0 ? -m : m, BigInt(exponent));
}

long long top_of(const Real& x) { return x.is_zero() ? NOTHING : x.top(); }
long long top_of(const Complex& z) { return std::max(top_of(z.re), top_of(z.im)); }

long long digits_before_point(double x) {   // at least 1
    x = std::fabs(x);
    return x < 10 ? 1 : (long long)std::floor(flt::log10(x)) + 1;
}

Real minus(const Real& x, const Real& y, long long p) { return add(x, -y, p); }
Real cosine(const Real& x, long long p) { return cos(Complex{x, Real()}, p).re; }
Real sine(const Real& x, long long p) { return sin(Complex{x, Real()}, p).re; }
Real log_of(const Real& x, long long p) { return ln(Complex{x, Real()}, p).re; }
Real half() { return Real::from_decimal(5, -1); }

}  // namespace

// ---------------------------------------------------------------------------
// digamma, theta and theta'
// ---------------------------------------------------------------------------

Complex digamma(const Complex& z, long long p) {
    long long g = p + 10;
    // Stirling's series is good to g digits once |w| is past about 0.37 g.
    double far = 0.4 * (double)g + 10, x = to_double(z.re), y = std::fabs(to_double(z.im));
    long long n = y >= far ? 0 : std::max(0ll, (long long)std::ceil(std::sqrt(far * far - y * y) - x));
    Complex w{add(z.re, Real(n), g), z.im};
    Complex one{1, Real()};
    Complex inverse = divide(one, w, g), square = multiply(inverse, inverse, g);
    Complex sum = minus(ln(w, g), multiply(inverse, Complex{half(), Real()}, g), g);
    Complex power = square;
    long long tiny = std::max(0ll, top_of(sum)) - g - 2, previous = NOTHING;
    for (long long k = 1; k < 4 * g + 50; k++) {
        Real c = divide(bernoulli((std::size_t)k, g), 2 * k, g);
        Complex term = multiply(power, Complex{c, Real()}, g);
        sum = minus(sum, term, g);
        if (top_of(term) < tiny) break;
        if (k > 2 && top_of(term) > previous) throw std::range_error("digamma's series diverged");
        previous = top_of(term);
        power = multiply(power, square, g);
    }
    for (long long j = 0; j < n; j++)
        sum = minus(sum, divide(one, Complex{add(z.re, Real(j), g), z.im}, g), g);
    return {round(sum.re, p), round(sum.im, p)};
}

Real siegel_theta(const Real& t, long long p) {
    double size = std::fabs(to_double(t));
    long long g = p + 5 + digits_before_point(size * (flt::log(size + 2) + 1));
    if (size > (double)p + 20) {
        // Its asymptotic series, whose smallest term is near e**(-pi t):
        // t/2 log(t / 2 pi) - t/2 - pi/8 + sum (1 - 2**(1-2k)) |B_2k| / (4k (2k-1) t**(2k-1))
        Real u = t.abs(), two_pi = multiply(pi(g), 2, g);
        Real sum = minus(multiply(divide(u, 2, g), minus(log_of(divide(u, two_pi, g), g), 1, g), g),
                         divide(pi(g), 8, g), g);
        Real inverse = divide(1, u, p + 5), square = multiply(inverse, inverse, p + 5), power = inverse;
        BigInt four = 4;
        for (long long k = 1; k < 4 * p + 50; k++, four = four * BigInt(4)) {
            // (1 - 2**(1-2k)) = (4**k - 2) / 4**k
            Real c = divide(multiply(bernoulli((std::size_t)k, p + 5).abs(), Real(four - BigInt(2), 0), p + 5),
                            multiply(Real(four, 0), Real(4 * k * (2 * k - 1)), EXACT), p + 5);
            Real term = multiply(c, power, p + 5);
            sum = add(sum, term, g);
            if (term.is_zero() || term.top() < -(p + 3)) break;
            power = multiply(power, square, p + 5);
        }
        return t.is_negative() ? -sum : sum;
    }
    Complex z{divide(1, 4, g), divide(t, 2, g)};
    Real log_pi = log_of(pi(g), g);
    return minus(log_gamma(z, g).im, multiply(divide(t, 2, g), log_pi, g), g);
}

Real siegel_theta_slope(const Real& t, long long p) {
    long long g = p + 5;
    Complex z{divide(1, 4, g), divide(t, 2, g)};
    return divide(minus(digamma(z, g).re, log_of(pi(g), g), g), 2, g);
}

namespace {

// ---------------------------------------------------------------------------
// The Riemann-Siegel correction terms
//
// With a = sqrt(t / 2 pi), N = floor(a) and p = 1 - 2 (a - N),
//     Z(t) = 2 sum_{n<=N} cos(theta - t log n) / sqrt(n)
//            + 2 (-1)**(N-1) a**-1/2 Re(e^(i delta) sum_k G_k(p) / a**k)
// where delta = theta(t) - (t/2 log(t / 2 pi) - t/2 - pi/8) and
//     G_k(p) = sum_l d[k][l] F^(3k-2l)(p) / (pi**(2k-l) (2i)**l),
//     F(z) = (e^(pi i (z**2/2 + 3/8)) - i sqrt(2) cos(pi z/2)) / (2 cos(pi z)).
// The d come from a recurrence. This is J. Arias de Reyna's form of the
// expansion (High precision computation of Riemann's zeta function by the
// Riemann-Siegel formula, Math. Comp. 80, 2011), as mpmath uses it. Here
// each G_k is kept as a power series in p, so evaluating it is one pass of
// Horner's rule. Its coefficients are all below 1 and none of the sums lose
// digits, except the one for the Taylor coefficients of F, which is worked
// out with that many more digits.
// ---------------------------------------------------------------------------

// The zigzag numbers A_0, A_2, A_4, ...: the secant numbers |E_2m|.
std::vector<BigInt> secant_numbers(std::size_t count) {
    std::vector<BigInt> out, row{BigInt(1)};
    out.push_back(1);
    for (std::size_t n = 1; out.size() < count; n++) {   // Seidel's triangle
        std::vector<BigInt> next(n + 1);
        for (std::size_t k = 1; k <= n; k++) next[k] = next[k - 1] + row[n - k];
        row = std::move(next);
        if (n % 2 == 0) out.push_back(row[n]);
    }
    return out;
}

class Table {
public:
    Table(long long digits, std::size_t most) : digits(digits), most(most) {
        p_ = digits + 40;
        make_d();
        g_.resize(most);
        accuracy_.assign(most, 0);
    }

    const long long digits;   // the coefficients are good to about 10**-digits
    const std::size_t most;   // rows there can be

    // The coefficients of G_k as a power series in p, good to about
    // 10**-accuracy (at most digits). Later terms are divided by a**k, so
    // they need fewer digits.
    const std::vector<Complex>& row(std::size_t k, long long accuracy) {
        accuracy = rounded(accuracy);
        std::lock_guard<std::mutex> hold(lock_);
        if (accuracy_[k] < accuracy) {
            make_c(needed_c(k, accuracy));
            make_row(k, accuracy);
            accuracy_[k] = accuracy;
        }
        return g_[k];
    }

    // Makes rows 0 ... count - 1 good to accuracy(k), on all cores.
    template <class F>
    void prepare(std::size_t count, F accuracy) {
        std::lock_guard<std::mutex> hold(lock_);
        std::vector<std::size_t> rows;
        std::vector<long long> wanted;
        std::size_t J = 0;
        for (std::size_t k = 0; k < std::min(count, most); k++) {
            long long a = rounded(accuracy(k));
            if (accuracy_[k] >= a) continue;
            rows.push_back(k);
            wanted.push_back(a);
            J = std::max(J, needed_c(k, a));
        }
        make_c(J);
        in_parallel(rows.size(), 1e9, [&](std::size_t i) { make_row(rows[i], wanted[i]); });
        for (std::size_t i = 0; i < rows.size(); i++) accuracy_[rows[i]] = wanted[i];
    }

private:
    // c[n], the coefficient of z**(2n) in F, from Euler numbers (Arias de
    // Reyna, part II, section 3.14). The sum cancels: its terms are near 4**n
    // while c[n] is near (pi/2)**n / n!.
    long long rounded(long long accuracy) const {
        return std::min(digits, std::max(10ll, (accuracy + 9) / 10 * 10));
    }
    static std::size_t last_j(std::size_t k, long long accuracy) {
        return (std::size_t)(1.25 * (double)accuracy + 30) + k;
    }
    static std::size_t needed_c(std::size_t k, long long accuracy) {
        return (last_j(k, accuracy) + 3 * k) / 2 + 1;
    }

    void make_c(std::size_t J) {   // makes sure there are at least J
        if (c_.size() >= J) return;
        J = std::max(J, c_.size() * 3 / 2);
        double lost = 0.61 * (double)J + flt::lgamma((double)J + 1) / flt::log(10.0) -
                      0.196 * (double)J;
        long long P = p_ + 10 + (long long)lost;
        std::vector<BigInt> A = secant_numbers(J);
        Real pi_ = pi(P), square = multiply(pi_, pi_, P), half_pi = divide(pi_, 2, P);
        std::vector<Real> v(J), w(2 * J);
        Real r = 1;   // pi**(2n) / (2n)!
        for (std::size_t n = 0; n < J; n++) {
            if (n) r = divide(multiply(r, square, P), Real((long long)((2 * n - 1) * 2 * n)), P);
            v[n] = multiply(Real(A[n], 0), r, P);
        }
        w[0] = 1;
        for (std::size_t n = 1; n < 2 * J; n++)
            w[n] = divide(multiply(w[n - 1], half_pi, P), Real((long long)n), P);
        Real mu = divide(sqrt(Real(2), P), 2, P);
        Real eighth = divide(multiply(pi_, 3, P), 8, P);
        Complex nu{divide(cosine(eighth, P), 2, P), divide(sine(eighth, P), 2, P)};
        c_.resize(J);
        for (std::size_t n = 0; n < J; n++) {
            Real s1;   // sum (-1)**k v[k] w[2n - 2k]
            Real parts[4];   // sum i**(n-k) v[k] w[n-k], by (n - k) mod 4
            for (std::size_t k = 0; k <= n; k++) {
                Real a = multiply(v[k], w[2 * n - 2 * k], P);
                s1 = add(s1, k % 2 ? -a : a, P);
                Real& part = parts[(n - k) % 4];
                part = add(part, multiply(v[k], w[n - k], P), P);
            }
            Real P1 = multiply(mu, n % 2 ? s1 : -s1, P);   // times i
            Complex P2{minus(parts[0], parts[2], P), minus(parts[1], parts[3], P)};
            Complex c{minus(multiply(nu.re, P2.re, P), multiply(nu.im, P2.im, P), P),
                      add(add(multiply(nu.re, P2.im, P), multiply(nu.im, P2.re, P), P), P1, P)};
            c_[n] = {round(c.re, p_), round(c.im, p_)};
        }
        scaled_.resize(J);   // c[n] (2n)!
        Real factorial = 1;
        for (std::size_t n = 0; n < J; n++) {
            if (n) factorial = multiply(factorial, Real((long long)((2 * n - 1) * 2 * n)), EXACT);
            scaled_[n] = {multiply(c_[n].re, factorial, p_), multiply(c_[n].im, factorial, p_)};
        }
    }

    // d[k][l] for l <= 3k/2 (part II, section 3.17, with sigma = 1/2).
    void make_d() {
        long long P = p_ + 10;
        d_.resize(most);
        d_[0] = {Real(1)};
        auto at = [&](std::size_t n, long long k) {
            return k < 0 || k >= (long long)d_[n].size() ? Real() : d_[n][(std::size_t)k];
        };
        for (std::size_t n = 1; n < most; n++) {
            std::size_t top = 3 * n / 2;
            d_[n].resize(top + 1);
            for (std::size_t k = 0; k <= top; k++) {
                long long m = 3 * (long long)n - 2 * (long long)k;
                if (m) {
                    d_[n][k] = add(multiply(Real(-(m + 1)), at(n - 1, (long long)k - 2), P),
                                   divide(at(n - 1, (long long)k), Real(4 * m), P), P);
                    continue;
                }
                Real s;
                for (std::size_t r = 0; r < k; r++) {
                    BigInt f = 1;   // (2k - 2r)! / (k - r)!
                    for (std::size_t i = k - r + 1; i <= 2 * (k - r); i++) f = f * BigInt((long long)i);
                    Real term = multiply(d_[n][r], Real(f, 0), P);
                    s = add(s, (k - r) % 2 ? term : -term, P);
                }
                d_[n][k] = s;
            }
        }
    }

    void make_row(std::size_t k, long long accuracy) {
        long long P = accuracy + 40;
        std::size_t jmax = last_j(k, accuracy);
        std::vector<Complex> row(jmax + 1);
        Real pi_ = pi(P), pi_power = 1, two_power = 1;
        std::vector<Real> pi_powers(2 * k + 1);
        for (std::size_t i = 0; i <= 2 * k; i++) {
            pi_powers[i] = pi_power;
            pi_power = multiply(pi_power, pi_, P);
        }
        std::vector<double> log_factorial(jmax + 1);   // log10 j!
        for (std::size_t j = 0; j <= jmax; j++) log_factorial[j] = flt::lgamma((double)j + 1) / flt::log(10.0);
        // The coefficient of p**j is sum_l r_l c[n] (2n)! / j! with n = (j + m) / 2.
        for (std::size_t l = 0; l <= 3 * k / 2; l++, two_power = multiply(two_power, 2, P)) {
            std::size_t m = 3 * k - 2 * l;
            if (d_[k][l].is_zero()) continue;
            // d / (pi**(2k-l) 2**l), times (-i)**l
            Real r = divide(d_[k][l], multiply(pi_powers[2 * k - l], two_power, P), P);
            long long size = top_of(r);
            for (std::size_t j = m % 2; j <= jmax && (j + m) / 2 < scaled_.size(); j += 2) {
                const Complex& x = scaled_[(j + m) / 2];
                // Each part only needs the digits that reach 10**-digits once divided by j!.
                double needed = (double)(size + top_of(x) + accuracy + 8) - log_factorial[j];
                if (needed < 0) continue;
                long long q = std::min(P, (long long)needed + 3);
                Real re = multiply(x.re, r, q), im = multiply(x.im, r, q);
                switch (l % 4) {
                    case 0: break;
                    case 1: std::swap(re, im); im = -im; break;
                    case 2: re = -re; im = -im; break;
                    case 3: std::swap(re, im); re = -re; break;
                }
                row[j] = {add(row[j].re, re, P), add(row[j].im, im, P)};
            }
        }
        Real factorial = 1;
        for (std::size_t j = 0; j <= jmax; j++) {
            if (j) factorial = multiply(factorial, Real((long long)j), P);
            row[j] = {divide(row[j].re, factorial, P), divide(row[j].im, factorial, P)};
        }
        std::size_t last = 0;
        for (std::size_t j = 0; j <= jmax; j++) {
            row[j] = {round(row[j].re, accuracy + 5), round(row[j].im, accuracy + 5)};
            if (top_of(row[j]) >= -(accuracy + 3)) last = j;
        }
        row.resize(last + 1);
        g_[k] = std::move(row);
    }

    long long p_;
    std::vector<Complex> c_, scaled_;
    std::vector<std::vector<Real>> d_;
    std::vector<std::vector<Complex>> g_;
    std::vector<long long> accuracy_;
    std::mutex lock_;
};

constexpr std::size_t MOST_TERMS = 72;

std::shared_ptr<Table> table_for(long long digits) {
    static std::mutex lock;
    static std::shared_ptr<Table> made;
    std::lock_guard<std::mutex> hold(lock);
    if (!made || made->digits < digits)
        made = std::make_shared<Table>((digits + 9) / 10 * 10, MOST_TERMS);
    return made;
}

// The power series g at p (|p| <= 1), to about 10**-w.
Complex horner(const std::vector<Complex>& g, const Real& p, long long w) {
    std::size_t end = g.size();
    while (end > 1 && top_of(g[end - 1]) < -(w + 2)) end--;
    Real re, im;
    for (std::size_t j = end; j--;) {
        re = add(multiply(re, p, w), g[j].re, w);
        im = add(multiply(im, p, w), g[j].im, w);
    }
    return {re, im};
}

thread_local bool used_riemann_siegel = false;

// log n to P digits and n**-1/2 to q digits, for n = 1 ... N, kept for the
// next call on the same thread.
struct Logs {
    long long P = 0, q = 0;
    std::vector<Real> log, root;   // from n = 1
};

const Logs& logs_for(std::size_t N, long long P, long long q) {
    thread_local Logs made;
    if (made.P < P || made.q < q) made = Logs{P, q, {}, {}};
    for (std::size_t i = made.log.size(); i < N; i++) {
        Real n((long long)i + 1);
        made.log.push_back(log_of(n, made.P));
        made.root.push_back(divide(1, sqrt(n, made.q + 5), made.q));
    }
    return made;
}

// Z(t) by the Riemann-Siegel formula, with an error below about 10**-w.
// False if t is too small for that.
bool riemann_siegel(const Real& t, long long w, Real& out) {
    double td = to_double(t);
    // Each correction term is roughly a times smaller than the one before.
    if (td < 30 || (double)(w + 3) > 0.95 * (double)MOST_TERMS * flt::log10(std::sqrt(td / (2 * PI))))
        return false;
    long long dt = digits_before_point(td * (flt::log(td) + 1));
    long long P = w + dt + 8, q = w + 6;
    Real a = sqrt(divide(t, multiply(pi(P), 2, P), P), P);
    long long N = (long long)std::floor(to_double(a));
    Real frac = minus(a, Real(N), P);
    if (frac.is_negative()) {
        N--;
        frac = add(frac, 1, P);
    } else if (compare(frac, 1) >= 0) {
        N++;
        frac = add(frac, -1, P);
    }
    Real p = add(1, multiply(frac, -2, P), q);

    // The correction, first: it says whether this can work at all.
    std::shared_ptr<Table> table = table_for(q);
    Real inverse = divide(1, a, q), scale = 1;
    Complex X;
    std::vector<long long> sizes;
    long long goal = -(w + 3);
    double log_a = flt::log10(to_double(a));
    auto accuracy = [&](std::size_t k) { return w + 5 - (long long)((double)k * log_a); };
    table->prepare((std::size_t)((double)(w + 3) / log_a) + 4, accuracy);
    bool done = false;
    for (std::size_t k = 0; k < table->most && !done; k++) {
        if (k % 8 == 0) check_interrupt();
        Complex G = horner(table->row(k, accuracy(k)), p, std::max(10ll, accuracy(k)));
        Complex term{multiply(G.re, scale, q), multiply(G.im, scale, q)};
        X = {add(X.re, term.re, q), add(X.im, term.im, q)};
        sizes.push_back(top_of(term));
        if (k >= 1 && sizes[k] < goal && sizes[k - 1] < goal) done = true;
        // Even and odd terms differ in size, so compare pairs of them.
        if (!done && k >= 5) {
            long long now = std::max(sizes[k], sizes[k - 1]);
            long long before = std::max(sizes[k - 4], sizes[k - 5]);
            double step = (double)(now - before) / 4;
            if (step >= 0 || (double)k + (double)(now - goal) / -step > (double)table->most + 2)
                return false;
        }
        scale = multiply(scale, inverse, q);
    }
    if (!done) return false;

    Real theta = siegel_theta(t, q);
    Real log_ratio = log_of(divide(t, multiply(pi(P), 2, P), P), P);
    Real smooth = minus(multiply(divide(t, 2, P), minus(log_ratio, 1, P), P),
                        divide(pi(P), 8, P), P);
    Real delta = minus(theta, smooth, q);

    const Logs& logs = logs_for((std::size_t)N, P, q);
    std::vector<Real> terms((std::size_t)N);
    in_parallel((std::size_t)N, 20e3 * (double)N, [&](std::size_t i) {
        Real phase = minus(theta, multiply(t, logs.log[i], P), q);
        terms[i] = multiply(cosine(phase, q), logs.root[i], q);
    });
    Real sum;
    for (const Real& term : terms) sum = add(sum, term, q);

    Real rotated = minus(multiply(cosine(delta, q), X.re, q), multiply(sine(delta, q), X.im, q), q);
    Real correction = divide(multiply(rotated, 2, q), sqrt(a, q), q);
    if (N % 2 == 0) correction = -correction;
    out = add(multiply(sum, 2, q), correction, q);
    return true;
}

// Z(t) = Re(e^(i theta) zeta(1/2 + i t)) with zeta by Euler-Maclaurin.
Real euler_maclaurin(const Real& t, long long w) {
    double td = std::fabs(to_double(t));
    // Absolute error: the terms add up to about 2 sqrt(their number).
    double count = 0.4 * (double)w + td / (2 * PI) + 20;
    long long extra = digits_before_point(2 * std::sqrt(count)) + 3;
    Complex s{half(), t};
    Sum zeta_value = zeta(s, Complex{1, Real()}, w + extra);
    Real theta = siegel_theta(t, w + 5);
    Complex turn = exp(Complex{Real(), theta}, w + 5);
    return minus(multiply(turn.re, zeta_value.value.re, w + 5),
                 multiply(turn.im, zeta_value.value.im, w + 5), w + 5);
}

}  // namespace

Real siegel_z(const Real& t, long long p) {
    Real u = t.abs(), out;
    used_riemann_siegel = riemann_siegel(u, p, out);
    return used_riemann_siegel ? out : euler_maclaurin(u, p);
}

bool siegel_z_used_riemann_siegel() { return used_riemann_siegel; }

namespace {

// ---------------------------------------------------------------------------
// The same in ordinary floats
// ---------------------------------------------------------------------------

constexpr double RS_FROM = 200;   // below this, Euler-Maclaurin

struct Fast {
    std::vector<double> log_n, root_n;     // log n and n**-1/2, from n = 0
    std::vector<std::vector<cd>> g;        // the correction series
    std::vector<std::vector<double>> tails;   // tails[k][j] = sum of |g[k][i]| for i >= j
    std::vector<double> bernoulli;         // B_2k / (2k)!
};

Fast fast;

// Builds what the float versions need, for t up to T. Call it before using
// them on several threads.
void prepare_fast(double T) {
    static std::mutex lock;
    std::lock_guard<std::mutex> hold(lock);
    if (fast.g.empty()) {
        Table table(22, 30);
        table.prepare(table.most, [](std::size_t) { return 22; });
        for (std::size_t k = 0; k < table.most; k++) {
            std::vector<cd> row;
            for (const Complex& c : table.row(k, 22)) row.emplace_back(to_double(c.re), to_double(c.im));
            while (row.size() > 1 && std::abs(row.back()) < 1e-19) row.pop_back();
            std::vector<double> tail(row.size());
            double total = 0;
            for (std::size_t j = row.size(); j--;) {
                total += std::abs(row[j]);
                tail[j] = total;
            }
            fast.g.push_back(std::move(row));
            fast.tails.push_back(std::move(tail));
        }
        fast.bernoulli.push_back(0);   // B_2k / (2k)!
        Real factorial = 1;
        for (long long k = 1; k <= 60; k++) {
            factorial = multiply(factorial, Real((2 * k - 1) * 2 * k), EXACT);
            fast.bernoulli.push_back(to_double(divide(bernoulli((std::size_t)k, 25), factorial, 25)));
        }
    }
    std::size_t need = (std::size_t)std::max(std::sqrt(std::max(T, 0.0) / (2 * PI)), (RS_FROM + 100) / PI) + 3;
    if (fast.log_n.size() < need) {
        std::size_t start = fast.log_n.size();
        fast.log_n.resize(need);
        fast.root_n.resize(need);
        for (std::size_t n = std::max<std::size_t>(start, 1); n < need; n++) {
            fast.log_n[n] = flt::log((double)n);
            fast.root_n[n] = 1 / std::sqrt((double)n);
        }
    }
}

// theta(t) - (t/2 log(t / 2 pi) - t/2 - pi/8), for t >= 30
double theta_tail(double t) {
    double u = 1 / t, v = u * u;
    return u * (1.0 / 48 + v * (7.0 / 5760 + v * (31.0 / 80640 + v * (127.0 / 430080 +
                v * (511.0 / 1216512)))));
}

double theta_fast(double t) {
    if (t < 0) return -theta_fast(-t);
    if (t >= 30) return t / 2 * flt::log(t / (2 * PI)) - t / 2 - PI / 8 + theta_tail(t);
    // Im log Gamma(1/4 + i t/2) by Stirling's series after moving up by 20
    constexpr int UP = 20;
    double turned = 0;
    for (int j = 0; j < UP; j++) turned += flt::atan2(t / 2, 0.25 + j);
    cd w(0.25 + UP, t / 2), v = 1.0 / (w * w);
    cd series = (1.0 / w) * (1.0 / 12 + v * (-1.0 / 360 + v * (1.0 / 1260 + v * (-1.0 / 1680 +
                v * (1.0 / 1188 + v * (-691.0 / 360360))))));
    cd lg = (w - 0.5) * flt::log(w) - w + series;
    return lg.imag() - turned - t / 2 * flt::log(PI);
}

double theta_slope_fast(double t) {
    t = std::fabs(t);
    if (t >= 30) {
        double v = 1 / (t * t);
        return 0.5 * flt::log(t / (2 * PI)) -
               v * (1.0 / 48 + v * (7.0 / 1920 + v * (31.0 / 16128 + v * (127.0 / 61440))));
    }
    constexpr int UP = 20;
    cd z(0.25, t / 2), w = z + (double)UP, v = 1.0 / (w * w);
    cd psi = flt::log(w) - 0.5 / w - v * (1.0 / 12 + v * (-1.0 / 120 + v * (1.0 / 252 +
             v * (-1.0 / 240 + v * (1.0 / 132 + v * (-691.0 / 32760))))));
    for (int j = 0; j < UP; j++) psi -= 1.0 / (z + (double)j);
    return 0.5 * psi.real() - 0.5 * flt::log(PI);
}

double z_euler_maclaurin(double t) {
    std::size_t N = (std::size_t)std::ceil((t + 100) / PI);
    cd s(0.5, t), sum = 0;
    for (std::size_t n = 1; n < N; n++) {
        double phase = t * fast.log_n[n];
        sum += fast.root_n[n] * cd(flt::cos(phase), -flt::sin(phase));
    }
    double phase = t * fast.log_n[N];
    cd last = fast.root_n[N] * cd(flt::cos(phase), -flt::sin(phase));
    sum += (double)N * last / (s - 1.0) + 0.5 * last;
    cd part = s * last / (double)N;   // s (s+1) ... (s+2k-2) N**(-s-2k+1)
    for (int k = 1; k < (int)fast.bernoulli.size() - 1; k++) {
        cd term = fast.bernoulli[(std::size_t)k] * part;
        sum += term;
        if (std::abs(term) < 1e-18) break;
        part *= (s + (2.0 * k - 1)) * (s + 2.0 * k) / ((double)N * (double)N);
    }
    double theta = theta_fast(t);
    return flt::cos(theta) * sum.real() - flt::sin(theta) * sum.imag();
}

// sin x and cos x for many x at once, |x| < 10**15. The x are reduced by
// multiples of pi/2 (with pi/2 in three parts, as in fdlibm), then Taylor
// series on [-pi/4, pi/4]. Plain arithmetic, so the compiler can vectorize it.
void sines_and_cosines(const double* x, double* sines, double* cosines, std::size_t count) {
    constexpr double TWO_OVER_PI = 0.63661977236758134308, ROUND = 6755399441055744.0;   // 1.5 * 2**52
    constexpr double P1 = 1.57079632673412561417e+00, P2 = 6.07710050630396597660e-11,
                     P3 = 2.02226624871116645580e-21;
    for (std::size_t i = 0; i < count; i++) {
        double q = (x[i] * TWO_OVER_PI + ROUND) - ROUND;   // the nearest whole number
        double r = ((x[i] - q * P1) - q * P2) - q * P3;
        double r2 = r * r;
        double s = r * (1 + r2 * (-1.0 / 6 + r2 * (1.0 / 120 + r2 * (-1.0 / 5040 + r2 * (1.0 / 362880 +
                   r2 * (-1.0 / 39916800 + r2 * (1.0 / 6227020800 + r2 * (-1.0 / 1307674368000 +
                   r2 * (1.0 / 355687428096000)))))))));
        double c = 1 + r2 * (-0.5 + r2 * (1.0 / 24 + r2 * (-1.0 / 720 + r2 * (1.0 / 40320 +
                   r2 * (-1.0 / 3628800 + r2 * (1.0 / 479001600 + r2 * (-1.0 / 87178291200 +
                   r2 * (1.0 / 20922789888000))))))));
        // q mod 4 and q mod 2, rounding in the same way: (q - 1.5) / 4 is
        // within 3/8 of floor(q / 4)
        double m = q - 4 * (((q - 1.5) * 0.25 + ROUND) - ROUND);
        double odd = m - 2 * (((m - 0.5) * 0.5 + ROUND) - ROUND);
        double A = (1 - odd) * (1 - m), B = odd * (m - 2);   // cos x = A c + B s
        cosines[i] = A * c + B * s;
        sines[i] = A * s - B * c;
    }
}

// With slope, also Z'(t). The correction terms are summed until they are
// below tiny.
double z_riemann_siegel(double t, double* slope = nullptr, double tiny = 1e-18) {
    double a = std::sqrt(t / (2 * PI));
    std::size_t N = (std::size_t)a;
    double p = 1 - 2 * (a - (double)N);
    double tail = theta_tail(t);
    double theta = t / 2 * flt::log(t / (2 * PI)) - t / 2 - PI / 8 + tail;
    thread_local std::vector<double> phases, sines, cosines;
    phases.resize(N + 1);
    sines.resize(N + 1);
    cosines.resize(N + 1);
    for (std::size_t n = 1; n <= N; n++) phases[n] = theta - t * fast.log_n[n];
    sines_and_cosines(phases.data() + 1, sines.data() + 1, cosines.data() + 1, N);
    double sum = 0, turn = 0;
    for (std::size_t n = 1; n <= N; n++) sum += fast.root_n[n] * cosines[n];
    if (slope) {
        double speed = theta_slope_fast(t);   // d/dt of theta - t log n is theta' - log n
        for (std::size_t n = 1; n <= N; n++) turn += fast.root_n[n] * sines[n] * (speed - fast.log_n[n]);
    }
    // X = sum_k G_k(p) / a**k, and dX/dt from G_k'(p) dp/dt and d(a**-k)/dt
    cd X = 0, dX = 0;
    double scale = 1, previous = 1, da = 1 / (4 * PI * a), dp = -2 * da;
    for (std::size_t k = 0; k < fast.g.size(); k++) {
        const std::vector<cd>& row = fast.g[k];
        // only the coefficients that reach 10**-18 once divided by a**k
        std::size_t end = row.size();
        double enough = tiny / scale;
        while (end > 1 && fast.tails[k][end - 1] < enough) end--;
        cd G = 0, dG = 0;
        for (std::size_t j = end; j--;) {
            if (slope) dG = dG * p + G;
            G = G * p + row[j];
        }
        double size = std::abs(G) * scale;
        X += G * scale;
        if (slope) dX += dG * (dp * scale) - G * ((double)k * scale / a * da);
        if (size < tiny && previous < tiny) break;
        previous = size;
        scale /= a;
    }
    double c = flt::cos(tail), s = flt::sin(tail), root = 1 / std::sqrt(a);
    double rotated = c * X.real() - s * X.imag();
    double correction = 2 * root * rotated;
    double sign = N % 2 ? 1 : -1;
    if (slope) {
        double dtail = theta_slope_fast(t) - 0.5 * flt::log(t / (2 * PI));
        // d/dt Re(e^(i tail) X) = Re(e^(i tail) (i tail' X + X'))
        cd inner = cd(0, dtail) * X + dX;
        double drotated = c * inner.real() - s * inner.imag();
        double dcorrection = 2 * root * (drotated - rotated * da / (2 * a));
        *slope = -2 * turn + sign * dcorrection;
    }
    return 2 * sum + sign * correction;
}

double z_fast(double t) {   // after prepare_fast
    t = std::fabs(t);
    return t < RS_FROM ? z_euler_maclaurin(t) : z_riemann_siegel(t);
}

// ---------------------------------------------------------------------------
// Gram points
// ---------------------------------------------------------------------------

double lambert_w(double x) {   // the principal branch, for x >= -1/e
    double w = x < -0.25 ? -1 + std::sqrt(std::max(0.0, 2 * (1 + flt::exp(1.0) * x)))
             : x < 3     ? flt::log1p(x)
                         : flt::log(x) - flt::log(flt::log(x));
    for (int i = 0; i < 50; i++) {
        double e = flt::exp(w), f = w * e - x;
        double step = f / (e * (w + 1) - (w + 2) * f / (2 * w + 2));
        w -= step;
        if (std::fabs(step) <= 1e-16 * (1 + std::fabs(w))) break;
    }
    return w;
}

double gram_fast(double n) {
    // theta(t) is about t/2 log(t / 2 pi e) - pi/8, which Lambert's W inverts.
    double g = 2 * PI * flt::exp(1 + lambert_w((8 * n + 1) / (8 * flt::exp(1.0))));
    for (int i = 0; i < 60; i++) {
        double step = (theta_fast(g) - n * PI) / theta_slope_fast(g);
        g -= step;
        if (std::fabs(step) <= 1e-15 * g) break;
    }
    return g;
}

}  // namespace


double siegel_z_fast(double t) {
    prepare_fast(std::fabs(t));
    return z_fast(t);
}

Real gram_point(long long n, long long p) {
    if (n < -1) throw std::invalid_argument("Gram points start at n = -1");
    double start = gram_fast((double)n);
    long long before = digits_before_point(start);
    long long want = std::max(5ll, p - before + 5);   // digits after the point
    long long have = std::max(3ll, 12 - before);
    Real g = real_of(start);
    for (int i = 0; i < 200; i++) {
        check_interrupt();
        long long now = std::min(want, 2 * have + 5), P = now + before + 10;
        Real f = minus(siegel_theta(g, now + 3), multiply(Real(n), pi(P), P), now + 3);
        Real step = divide(f, siegel_theta_slope(g, now + 3), now + 3);
        g = minus(g, step, P);
        if (now == want && (step.is_zero() || step.top() < -(want - 3))) break;
        have = now;
    }
    return round(g, p);
}

// ---------------------------------------------------------------------------
// Finding the zeros
//
// Z changes sign at each zero on the critical line. The Gram points g_n
// (theta(g_n) = n pi) are where to look: g_n is "good" if (-1)**n Z(g_n) > 0,
// and between two good Gram points g_j < g_k there are k - j zeros (Rosser's
// rule; it holds up to past 10**7 zeros). So each such block is searched,
// halving the steps between the points Z is known at, until it shows that
// many sign changes. If it never does, the block is joined to the next one.
// Each sign change is then closed in on with Brent's method, in floats,
// and, if more digits are needed, by the secant method with siegel_z.
// ---------------------------------------------------------------------------

namespace {

struct Bracket {
    double low, high, z_low, z_high;
};

// Brent's method (R. Brent, Algorithms for minimization without derivatives,
// 1973). z_low and z_high must have opposite signs. Leaves a bracket no
// wider than about want, or as small as floats allow if want is 0.
void brent(Bracket& b, double want) {
    double a = b.low, c = b.high, fa = b.z_low, fc = b.z_high;
    double x = c, fx = fc, d = c - a, e = d;
    for (int i = 0; i < 200; i++) {
        if ((fx > 0) == (fc > 0)) {
            c = a;
            fc = fa;
            d = e = x - a;
        }
        if (std::fabs(fc) < std::fabs(fx)) {
            a = x;
            x = c;
            c = a;
            fa = fx;
            fx = fc;
            fc = fa;
        }
        double tolerance = std::max(2 * std::numeric_limits<double>::epsilon() * std::fabs(x), want / 4);
        double m = (c - x) / 2;
        if (std::fabs(m) <= tolerance || fx == 0) break;
        if (std::fabs(e) >= tolerance && std::fabs(fa) > std::fabs(fx)) {
            double s = fx / fa, P, Q;
            if (a == c) {
                P = 2 * m * s;
                Q = 1 - s;
            } else {
                double q = fa / fc, r = fx / fc;
                P = s * (2 * m * q * (q - r) - (x - a) * (r - 1));
                Q = (q - 1) * (r - 1) * (s - 1);
            }
            if (P > 0) Q = -Q;
            else P = -P;
            if (2 * P < std::min(3 * m * Q - std::fabs(tolerance * Q), std::fabs(e * Q))) {
                e = d;
                d = P / Q;
            } else {
                d = e = m;
            }
        } else {
            d = e = m;
        }
        a = x;
        fa = fx;
        x += std::fabs(d) > tolerance ? d : (m > 0 ? tolerance : -tolerance);
        fx = z_fast(x);
    }
    if (fx == 0) {
        b = {x, x, 0, 0};
        return;
    }
    // x and c bracket the zero
    if (x < c) b = {x, c, fx, fc};
    else b = {c, x, fc, fx};
}

// Newton's method with Z', kept inside the bracket, for t >= RS_FROM. Stops
// once a step is below want / 4, and leaves low = high = the zero. The z
// keep their signs.
void newton(Bracket& b, double want) {
    double x = b.low - b.z_low * (b.high - b.low) / (b.z_high - b.z_low), last = 0;
    for (int i = 0; i < 100; i++) {
        double slope, z = z_riemann_siegel(x, &slope, std::max(1e-18, want * 1e-4));
        if (z == 0) break;
        if ((z > 0) == (b.z_low > 0)) {
            b.low = x;
            b.z_low = z;
        } else {
            b.high = x;
            b.z_high = z;
        }
        double next = x - z / slope;
        bool newtons = next > b.low && next < b.high;
        if (!newtons) {   // the secant through the ends instead
            next = b.low - b.z_low * (b.high - b.low) / (b.z_high - b.z_low);
            double width = b.high - b.low;
            next = std::min(std::max(next, b.low + width / 16), b.high - width / 16);
        }
        double step = std::fabs(next - x);
        x = next;
        if (step < std::max(want / 4, 4 * std::numeric_limits<double>::epsilon() * x)) break;
        // Newton's error squares each time: e' = C e**2. With C from the last
        // two steps, stop if the next step would be small enough anyway.
        if (newtons && last > 0 && step < last / 4 && 4 * (step / (last * last)) * step * step < want / 4)
            break;
        last = newtons ? step : 0;
    }
    b.low = b.high = x;
}

struct Point {
    double t, z;
};

int sign_changes(const std::vector<Point>& points) {
    int count = 0;
    for (std::size_t i = 1; i < points.size(); i++)
        if ((points[i - 1].z > 0) != (points[i].z > 0)) count++;
    return count;
}

constexpr int DEEPEST = 12;   // halvings of a block

// The sign changes in a block of Gram points, if there are as many as expected.
bool search_block(std::vector<Point> points, int expected, std::vector<Bracket>& out) {
    for (int depth = 0;; depth++) {
        if (sign_changes(points) == expected) break;
        if (depth == DEEPEST) return false;
        std::vector<Point> finer;
        finer.reserve(2 * points.size());
        for (std::size_t i = 0; i + 1 < points.size(); i++) {
            finer.push_back(points[i]);
            double t = (points[i].t + points[i + 1].t) / 2;
            finer.push_back({t, z_fast(t)});
        }
        finer.push_back(points.back());
        points = std::move(finer);
    }
    for (std::size_t i = 1; i < points.size(); i++)
        if ((points[i - 1].z > 0) != (points[i].z > 0))
            out.push_back({points[i - 1].t, points[i].t, points[i - 1].z, points[i].z});
    return true;
}

// Calls take(brackets) with every sign change of Z below T, in order, in
// groups. Each bracket holds one zero; the last ones may be above T.
template <class F>
void scan(double T, F take) {
    if (!(T > 0)) return;
    if (!(T < 1e13)) throw std::length_error("T is too large");
    prepare_fast(T + 1000);
    constexpr std::size_t CHUNK = 1 << 15;
    std::vector<Point> points;    // at Gram points, from a good one on
    long long next = -1;          // the n of the next Gram point to add
    auto add_points = [&](std::size_t count) {
        std::size_t start = points.size();
        points.resize(start + count);
        double each = 3e3 + 40 * std::sqrt(T / (2 * PI));
        in_parallel(count, each * (double)count, [&](std::size_t i) {
            double g = gram_fast((double)(next + (long long)i));
            points[start + i] = {g, z_fast(g)};
        });
        next += (long long)count;
    };
    auto good = [&](std::size_t i) {
        long long n = next - (long long)(points.size() - i);
        return n % 2 == 0 ? points[i].z > 0 : points[i].z < 0;
    };
    double first_count = std::max(0.0, theta_fast(T) / PI) + 8;
    add_points((std::size_t)std::min<double>(first_count, CHUNK));
    constexpr std::size_t SPARE = 3;   // blocks kept for joining to a failed one
    for (;;) {
        check_interrupt();
        std::vector<std::size_t> goods;
        for (std::size_t i = 0; i < points.size(); i++)
            if (good(i)) goods.push_back(i);
        if (goods.empty() || goods[0] != 0)
            throw std::range_error("the first Gram point of a block isn't good");
        std::size_t past = goods.size();   // the first good Gram point at or above T
        for (std::size_t i = 0; i < goods.size(); i++)
            if (points[goods[i]].t >= T) {
                past = i;
                break;
            }
        bool last_round = past + SPARE < goods.size();
        std::size_t doing = last_round ? past : goods.size() > SPARE + 1 ? goods.size() - 1 - SPARE : 0;
        std::vector<std::vector<Bracket>> found(doing);
        std::vector<char> ok(doing);
        double each = 2e4 + 200 * std::sqrt(T / (2 * PI));
        in_parallel(doing, each * (double)doing, [&](std::size_t b) {
            std::vector<Point> block(points.begin() + (std::ptrdiff_t)goods[b],
                                     points.begin() + (std::ptrdiff_t)goods[b + 1] + 1);
            ok[b] = search_block(std::move(block), (int)(goods[b + 1] - goods[b]), found[b]);
        });
        // Join a failed block to its neighbours, before and after, until the
        // sign changes add up. Rosser's rule fails now and then, and a block
        // may hide two extra zeros in one sign change that its neighbour lacks.
        std::vector<Bracket> all;
        std::vector<std::size_t> first(doing + SPARE + 2);   // block b's brackets start at all[first[b]]
        std::vector<std::size_t> group(doing + SPARE + 2);   // the first block of b's joined group
        for (std::size_t b = 0; b < doing; b++) {
            first[b] = all.size();
            group[b] = b;
            if (ok[b]) {
                all.insert(all.end(), found[b].begin(), found[b].end());
                continue;
            }
            bool fixed = false;
            for (std::size_t span = 2; span <= 2 * SPARE + 1 && !fixed; span++) {
                for (std::size_t back = 0; back < span && !fixed; back++) {
                    if (back > b) break;
                    std::size_t from = group[b - back], end = b - back + span;
                    if (end >= goods.size() || end <= b) continue;
                    std::vector<Point> block(points.begin() + (std::ptrdiff_t)goods[from],
                                             points.begin() + (std::ptrdiff_t)goods[end] + 1);
                    std::vector<Bracket> more;
                    if (!search_block(std::move(block), (int)(goods[end] - goods[from]), more)) continue;
                    all.resize(first[from]);
                    all.insert(all.end(), more.begin(), more.end());
                    if (end + 1 > first.size()) {
                        first.resize(end + 1);
                        group.resize(end + 1);
                    }
                    for (std::size_t c = from; c < end; c++) {
                        first[c] = first[from];
                        group[c] = from;
                    }
                    doing = std::max(doing, end);
                    b = end - 1;
                    fixed = true;
                }
            }
            if (!fixed) {
                char text[120];
                std::snprintf(text, sizeof text,
                              "couldn't separate the zeros of zeta between t = %.6f and %.6f",
                              points[goods[b]].t, points[goods[b + 1]].t);
                throw std::range_error(text);
            }
        }
        if (last_round) {
            take(all);
            return;
        }
        // Keep the last few blocks for the next round, which may join them to a
        // failed one.
        std::size_t keep = doing > SPARE ? group[doing - SPARE] : 0;
        if (keep == 0) keep = doing;
        all.resize(keep < doing ? first[keep] : all.size());
        take(all);
        points.erase(points.begin(), points.begin() + (std::ptrdiff_t)goods[keep]);
        add_points(CHUNK);
    }
}

double absolute_error_fast(double t) { return 4e-16 * t * (1 + flt::log(t)); }

Real polish(const Bracket& b, long long digits) {
    long long before = digits_before_point(b.high);
    long long want = digits - before + 3;   // digits after the point
    double x = (b.low + b.high) / 2;
    if (x >= RS_FROM) {
        // Newton's method with the slope from floats, which is good to about
        // 10 digits, so each step gains about that many digits.
        double slope;
        z_riemann_siegel(x, &slope);
        double size = std::fabs(slope);
        long long w = want + 3 + (size < 1 ? (long long)std::ceil(-flt::log10(std::max(size, 1e-30))) : 0);
        long long P = w + before + 5;
        Real X = real_of(x), S = real_of(slope);
        for (int i = 0; i < 100; i++) {
            Real f = siegel_z(X, w);
            if (f.is_zero()) break;
            Real step = divide(f, S, P);
            X = minus(X, step, P);
            if (step.top() < 6 - want) break;   // the error left is below step / 10**7
        }
        return round(X, digits);
    }
    // the secant method, from just outside the floats' bracket
    double slope = b.high > b.low ? std::fabs((b.z_high - b.z_low) / (b.high - b.low)) : 1;
    long long w = want + 3 + (slope < 1 ? (long long)std::ceil(-flt::log10(std::max(slope, 1e-30))) : 0);
    long long P = w + before + 5;
    double pad = 4 * absolute_error_fast(b.high);
    Real x0 = real_of(b.low - pad), x1 = real_of(b.high + pad);
    Real f0 = siegel_z(x0, w), f1 = siegel_z(x1, w);
    for (int i = 0; i < 100; i++) {
        Real gap = minus(f1, f0, P);
        if (gap.is_zero() || f1.is_zero()) break;
        Real step = divide(multiply(f1, minus(x1, x0, P), P), gap, P);
        x0 = std::move(x1);
        f0 = std::move(f1);
        x1 = minus(x0, step, P);
        f1 = siegel_z(x1, w);
        if (step.is_zero() || step.top() < -(want + 1)) break;
    }
    return round(x1, digits);
}

}  // namespace

std::vector<Real> zeta_zeros(double T, long long digits) {
    if (digits < 1) throw std::invalid_argument("the precision must be 1 or more");
    std::vector<Bracket> brackets;
    scan(T, [&](std::vector<Bracket>& found) {
        for (Bracket& b : found)
            if (b.low < T) brackets.push_back(b);
    });
    // Close in on each zero in floats. They are enough if their error is far
    // below the last digit wanted. The rounding is checked by the sign of Z
    // halfway between the two candidates, where that's close.
    struct Rounded {
        long long digits = 0, exponent = 0;   // digits * 10**exponent
        bool floats = false;
    };
    std::vector<Rounded> rounded(brackets.size());
    double each = 1e3 * (10 + std::sqrt(T / (2 * PI)) / 4);
    in_parallel(brackets.size(), each * (double)brackets.size(), [&](std::size_t i) {
        Bracket& b = brackets[i];
        long long before = digits_before_point(b.high);
        double unit = flt::pow(10.0, (double)(before - digits)), error = absolute_error_fast(b.high);
        bool floats = digits <= 15 && error * 1000 < unit;
        if (!floats) {
            brent(b, 0);
            return;
        }
        if (b.low >= RS_FROM) newton(b, unit * 1e-3);
        else brent(b, unit * 1e-3);
        double m = (b.low + b.high) / 2 / unit, k = std::floor(m), frac = m - k;
        bool up = frac > 0.5;
        if (std::fabs(frac - 0.5) < 20 * (error / unit + 1e-3)) {
            double z = z_fast((k + 0.5) * unit);
            if (std::fabs(z) < 3 * error) return;   // too close to tell
            up = (z > 0) == (b.z_low > 0);             // the zero is above the halfway point
        }
        rounded[i] = {(long long)k + up, before - digits, true};
    });
    while (!brackets.empty()) {   // the zeros just above T
        const Bracket& b = brackets.back();
        if ((b.low + b.high) / 2 <= T) break;
        brackets.pop_back();
    }
    if (T >= 5000 && (long long)brackets.size() != count_zeta_zeros(T))
        throw std::range_error("the zeros found don't add up to N(T), the number there are");
    std::vector<Real> zeros(brackets.size());
    std::vector<std::size_t> slow;
    for (std::size_t i = 0; i < brackets.size(); i++) {
        if (rounded[i].floats) zeros[i] = Real::from_decimal(rounded[i].digits, rounded[i].exponent);
        else slow.push_back(i);
    }
    if (!slow.empty()) {
        // build the tables on this thread first
        const Bracket& first = brackets[slow[0]];
        siegel_z(real_of(first.low), digits + 10);
        siegel_z(real_of(brackets[slow.back()].low), digits + 10);
        in_parallel(slow.size(), 1e9, [&](std::size_t i) {
            zeros[slow[i]] = polish(brackets[slow[i]], digits);
        });
    }
    return zeros;
}

namespace {

// The sign of Z(t), from floats unless they're too close to tell.
bool z_positive(double t) {
    double z = z_fast(t);
    if (std::fabs(z) > 3 * absolute_error_fast(t) + 1e-12) return z > 0;
    return siegel_z(real_of(t), 30).sign() > 0;
}

// N(T) by Turing's method, as improved by Lehman and Brent: when K Gram blocks
// in a row satisfy Rosser's rule, K >= 0.0061 log(t)**2 + 0.08 log(t), then
// N(g_n) <= n + 1 at the first Gram point g_n of them, and N(g_p) >= p + 1 at
// the last one g_p. So N(g_n) = n + 1 exactly where K good blocks come before
// g_n and K after. This only looks at the Gram points near T, so it's fast at
// any height. Returns -1 if it can't settle the count.
long long turing_count(double T) {
    prepare_fast(T + 1000);
    double L = flt::log(T + 1000);
    std::size_t K = (std::size_t)std::ceil(0.0061 * L * L + 0.08 * L) + 1;
    long long middle = (long long)std::floor(theta_fast(T) / PI);
    for (long long width = 50 + 20 * (long long)K; width <= 20000; width *= 2) {
        check_interrupt();
        long long low = middle - width;
        if (low < 100) return -1;
        std::size_t count = (std::size_t)(2 * width + 1);
        std::vector<Point> points(count);
        in_parallel(count, (3e3 + 40 * std::sqrt(T / (2 * PI))) * (double)count, [&](std::size_t i) {
            double g = gram_fast((double)(low + (long long)i));
            points[i] = {g, z_fast(g)};
        });
        std::vector<std::size_t> goods;
        for (std::size_t i = 0; i < count; i++) {
            long long n = low + (long long)i;
            if (n % 2 == 0 ? points[i].z > 0 : points[i].z < 0) goods.push_back(i);
        }
        if (goods.size() < 2 * K + 4) continue;
        std::size_t blocks = goods.size() - 1;
        std::vector<char> ok(blocks);
        std::vector<std::vector<Bracket>> found(blocks);
        in_parallel(blocks, 1e9, [&](std::size_t b) {
            std::vector<Point> block(points.begin() + (std::ptrdiff_t)goods[b],
                                     points.begin() + (std::ptrdiff_t)goods[b + 1] + 1);
            ok[b] = search_block(std::move(block), (int)(goods[b + 1] - goods[b]), found[b]);
        });
        auto settled = [&](std::size_t j) {   // N(g) is known at the jth good Gram point
            if (j < K || j + K > blocks) return false;
            for (std::size_t b = j - K; b < j + K; b++)
                if (!ok[b]) return false;
            return true;
        };
        long long a = -1, b = -1;   // settled good Gram points at or below T, and above it
        for (std::size_t j = 0; j < goods.size(); j++) {
            if (!settled(j)) continue;
            if (points[goods[j]].t <= T) a = (long long)j;
            else {
                b = (long long)j;
                break;
            }
        }
        if (a < 0 || b < 0) continue;
        // between them are exactly as many zeros as Gram intervals, so each
        // sign change has one zero
        std::size_t ia = goods[(std::size_t)a], ib = goods[(std::size_t)b];
        std::vector<Bracket> between;
        bool all_ok = true;
        for (long long j = a; j < b; j++) {
            all_ok = all_ok && ok[(std::size_t)j];
            between.insert(between.end(), found[(std::size_t)j].begin(), found[(std::size_t)j].end());
        }
        if (!all_ok) {
            between.clear();
            std::vector<Point> block(points.begin() + (std::ptrdiff_t)ia, points.begin() + (std::ptrdiff_t)ib + 1);
            if (!search_block(std::move(block), (int)(ib - ia), between)) continue;
        }
        long long total = low + (long long)ia + 1;   // N(g_a)
        for (const Bracket& z : between) {
            if (z.high <= T) total++;
            else if (z.low < T && z_positive(T) != (z.z_low > 0)) total++;
        }
        return total;
    }
    return -1;
}

}  // namespace

long long count_zeta_zeros(double T) {
    if (!(T < 1e13)) throw std::length_error("T is too large");
    if (T >= 5000) {
        long long count = turing_count(T);
        if (count >= 0) return count;
    }
    long long count = 0;
    scan(T, [&](std::vector<Bracket>& found) {
        for (const Bracket& b : found) {
            if (b.high <= T) count++;
            else if (b.low < T && (z_fast(T) > 0) != (b.z_low > 0)) count++;
        }
    });
    return count;
}

}  // namespace ash
