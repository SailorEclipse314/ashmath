// Special functions with ordinary floats, for plots.
#include "float_special.hpp"
#include "float_math.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace ash {
namespace {

using C = std::complex<double>;

constexpr double NONE = std::numeric_limits<double>::quiet_NaN();
const double PI = flt::acos(-1.0);

// ln(sin(pi z)), with some multiple of 2 pi i. sin itself is too large far from the real axis.
C ln_sin_pi(C z) {
    if (std::fabs(z.imag()) < 3) {
        double x = z.real() - 2 * std::round(z.real() / 2);      // exact, unlike pi * z
        return flt::log(flt::sin(PI * C(x, z.imag())));
    }
    C turn = z.imag() > 0 ? C(0, PI) : C(0, -PI);
    return -turn * z - flt::log(2.0) + turn / 2.0 + flt::log(1.0 - flt::exp(2.0 * turn * z));
}

// ln(gamma(z)) for real parts of 1/2 or more, by Lanczos' method.
C ln_gamma(C z) {
    static const double parts[] = {
        0.99999999999999709182, 57.156235665862923517, -59.597960355475491248,
        14.136097974741747174, -0.49191381609762019978, 0.33994649984811888699e-4,
        0.46523628927048575665e-4, -0.98374475304879564677e-4, 0.15808870322491248884e-3,
        -0.21026444172410488319e-3, 0.21743961811521264320e-3, -0.16431810653676389022e-3,
        0.84418223983852743293e-4, -0.26190838401581408670e-4, 0.36899182659531624704e-5};
    C sum = parts[0];
    for (int k = 1; k < 15; k++) sum += parts[k] / (z - 1.0 + (double)k);
    C t = z + 4.7421875 - 0.5;
    return (z - 0.5) * flt::log(t) - t + flt::log(2.5066282746310005024 * sum);
}

bool is_pole_of_gamma(C z) {
    return z.imag() == 0 && z.real() <= 0 && z.real() == std::floor(z.real());
}

}  // namespace

C complex_gamma(C z) {
    if (is_pole_of_gamma(z)) return {NONE, NONE};
    if (z.real() < 0.5) return flt::exp(flt::log(PI) - ln_sin_pi(z) - ln_gamma(1.0 - z));
    return flt::exp(ln_gamma(z));
}

// The Riemann zeta function, by the Euler-Maclaurin formula.
C complex_zeta(C s) {
    if (s == 1.0) return {NONE, NONE};
    if (s.real() < 0) {                 // by its value on the other side of 1/2
        if (is_pole_of_gamma(s / 2.0)) return 0;
        return flt::exp(s * flt::log(2.0) + (s - 1.0) * flt::log(PI) + ln_sin_pi(s / 2.0) +
                        ln_gamma(1.0 - s)) * complex_zeta(1.0 - s);
    }
    if (s.real() > 60) return 1.0 + flt::exp(-s * flt::log(2.0));
    double high = std::fabs(s.imag());
    if (high > 1e5) return {NONE, NONE};         // that would take too long for a picture
    std::size_t n = 12 + (std::size_t)(high * 0.6);
    static const std::vector<double> logs = [] {
        std::vector<double> r(60100);
        for (std::size_t k = 1; k < r.size(); k++) r[k] = flt::log((double)k);
        return r;
    }();
    C sum = 0;
    for (std::size_t k = 1; k < n; k++) sum += flt::exp(-s * logs[k]);
    double top = (double)n;
    C power = flt::exp(-s * logs[n]);
    sum += power * top / (s - 1.0) + power / 2.0;
    // Bernoulli number 2k divided by (2k)!
    static const double parts[] = {
        8.3333333333333333e-2, -1.3888888888888889e-3, 3.3068783068783069e-5,
        -8.2671957671957672e-7, 2.0876756987868099e-8, -5.2841901386874932e-10,
        1.3382536530684679e-11, -3.3896802963225829e-13, 8.5860620562778446e-15,
        -2.1748686985580619e-16, 5.5090028283602295e-18, -1.3954464685812523e-19};
    C term = power * s / top;
    for (int k = 0; k < 12; k++) {
        sum += parts[k] * term;
        term *= (s + (double)(2 * k + 1)) * (s + (double)(2 * k + 2)) / (top * top);
    }
    return sum;
}

double real_gamma(double x) {
    return x <= 0 && x == std::floor(x) ? NONE : flt::gamma(x);
}

C complex_log_gamma(C z) {
    if (!(z.real() > 0)) return {NONE, NONE};       // as in Python
    return z.real() < 0.5 ? ln_gamma(z + 1.0) - flt::log(z) : ln_gamma(z);
}

namespace {

constexpr int N = 48;       // out here, because in a function MSVC wants the lambda to capture it

// exp(-z^2) erfc(-i z) for Im z >= 0, by Weideman's rational approximation.
C faddeeva(C z) {
    static const double L = flt::sqrt(N / flt::sqrt(2.0));
    static const std::array<double, N> parts = [] {
        std::array<double, N> r{};
        constexpr int M = 2 * N;
        for (int n = 0; n < N; n++) {
            double sum = 0;
            for (int k = -M + 1; k < M; k++) {
                double t = L * flt::tan(k * PI / M / 2);
                sum += flt::exp(-t * t) * (L * L + t * t) * flt::cos((n + 1) * k * PI / M);
            }
            r[(std::size_t)n] = sum / (2 * M);
        }
        return r;
    }();
    C iz(-z.imag(), z.real()), below = L - iz, ratio = (L + iz) / below, sum = 0;
    for (std::size_t n = N; n-- > 0;) sum = sum * ratio + parts[n];
    return 2.0 * sum / (below * below) + 1 / flt::sqrt(PI) / below;
}

}  // namespace

C complex_erfc(C z) {
    if (z.real() < 0) return 2.0 - complex_erfc(-z);
    if (flt::abs(z) < 1) return 1.0 - complex_erf(z);
    return flt::exp(-z * z) * faddeeva({-z.imag(), z.real()});
}

C complex_erf(C z) {
    if (flt::abs(z) >= 1) return z.real() < 0 ? complex_erfc(-z) - 1.0 : 1.0 - complex_erfc(z);
    C sum = 0, term = z;
    for (int k = 0; k < 30; k++) {
        sum += term / (double)(2 * k + 1);
        term *= -z * z / (double)(k + 1);
    }
    return sum * 2.0 / flt::sqrt(PI);
}

double gamma_part(double k, double x) {
    if (!(k > 0) || x != x) return NONE;
    if (x <= 0) return 0;
    if (std::isinf(x)) return 1;
    double front = flt::exp(k * flt::log(x) - x - flt::lgamma(k));
    if (x < k + 1) {
        double sum = 1 / k, term = sum;
        for (int n = 1; n < 100000 && term > sum * 1e-17; n++) sum += term *= x / (k + n);
        return front * sum;
    }
    // Lentz's method for the continued fraction of the other part.
    double b = x + 1 - k, c = 1e300, d = 1 / b, h = d;
    for (int n = 1; n < 100000; n++) {
        double a = -n * (n - k);
        b += 2;
        d = a * d + b;
        c = b + a / c;
        if (std::fabs(d) < 1e-300) d = 1e-300;
        if (std::fabs(c) < 1e-300) c = 1e-300;
        d = 1 / d;
        h *= d * c;
        if (std::fabs(d * c - 1) < 1e-16) break;
    }
    return 1 - front * h;
}

double beta_part(double x, double a, double b) {
    if (x != x || a != a || b != b) return NONE;
    if (a <= 0) return x >= 0 && b > 0 ? 1 : NONE;
    if (x <= 0 || b <= 0) return x >= 1 ? 1 : 0;
    if (x >= 1) return 1;
    if (x > (a + 1) / (a + b + 2)) return 1 - beta_part(1 - x, b, a);
    double front = flt::exp(a * flt::log(x) + b * flt::log1p(-x) + flt::lgamma(a + b) -
                            flt::lgamma(a) - flt::lgamma(b));
    double c = 1, d = 1 - (a + b) * x / (a + 1);
    if (std::fabs(d) < 1e-300) d = 1e-300;
    d = 1 / d;
    double h = d;
    for (int m = 1; m < 100000; m++) {
        double before = h;
        for (double part : {m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))}) {
            d = 1 + part * d;
            c = 1 + part / c;
            if (std::fabs(d) < 1e-300) d = 1e-300;
            if (std::fabs(c) < 1e-300) c = 1e-300;
            d = 1 / d;
            h *= d * c;
        }
        if (std::fabs(h - before) < 1e-16 * std::fabs(h)) break;
    }
    return front * h / a;
}

}  // namespace ash
