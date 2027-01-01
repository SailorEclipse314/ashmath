// The parts of the special functions that take the longest. The formulas around
// them are in ashmath/special. Results are good to about p digits, so callers
// ask for more digits than they need, as the Python versions of these do.
#pragma once

#include <utility>
#include <vector>

#include "functions.hpp"

namespace ash {

using List = std::vector<Complex>;

// T_1 ... T_n, the coefficients of tan x = T_1 x + T_2 x**3 / 3! + ...
std::vector<BigInt> tangent_numbers(std::size_t n);

Real bernoulli(std::size_t k, long long p);      // B_2k, for k >= 1

double rough_double(const Real& x);                 // at most about 1e300

// Faster ones for real numbers (fast_real.cpp). The first two need fits_fast_gamma(z).
bool fits_fast_gamma(const Real& z);
Real fast_gamma(const Real& z, long long p);
Real fast_log_gamma(const Real& z, long long p);
Real polygamma(int m, const Real& z, long long p);                            // z > 0
Real fast_agm(const Real& a, const Real& b, long long p);                     // both above 0
std::pair<Real, Real> elliptic_K_and_E(const Real& m, long long p);           // m < 1
Real bessel_second(long long order, const Real& z, bool modified, long long p);   // Y or K, for z > 0
Real fast_polylog(const Real& z, int s, long long p);   // the sum of z**(k - 1) / k**s, 1 <= s

std::vector<Real> chebyshev_sums(const std::vector<Real>& c, const std::vector<Real>& at, long long p);

// What the equation for early exercise needs (early_exercise.cpp): for each time the two integrals
// over the rule (y, weights, ln(1 - y**2), sqrt(1 - y**2)).
struct ExerciseSums {
    std::vector<std::vector<Real>> pieces;
    std::vector<Real> ends, y, weights, logs, roots, log_times, root_times, a;
    Real volatility, drift, dividend, fixed, above;   // drift is mu/volatility
};
std::vector<std::pair<Real, Real>> exercise_sums(const ExerciseSums& s, long long p);

// The same with floats: for each place a row with the slopes of ln(left/right) by the factors of the
// first piece, and that number itself.
struct ExerciseSlopes {
    std::vector<std::vector<double>> pieces;
    std::vector<double> ends, y, weights, logs, roots, places;
    double volatility, drift, dividend, fixed, above, gap, log_time;
};
std::vector<double> exercise_slopes(const ExerciseSlopes& e);

// For Re z > 0. The logarithm is the branch without jumps.
Complex gamma(const Complex& z, long long p);
Complex log_gamma(const Complex& z, long long p);

struct Sum {
    Complex value;
    Real size;   // of the biggest term, or of all terms together
};

// The hypergeometric series. Throws range_error after limit terms.
Sum hypergeometric(const List& a, const List& b, const Complex& z, long long limit, long long p);

// Its terms from first to last - 1: adds them to total, and moves term along.
void add_hypergeometric(const List& a, const List& b, const Complex& z, long long first,
                        long long last, Complex& total, Complex& term, long long p);

// Continued fractions for the incomplete gamma and beta functions.
Complex gamma_fraction(const Complex& s, const Complex& x, long long p);
Complex beta_fraction(const Complex& a, const Complex& b, const Complex& x, long long p);

// The Hurwitz zeta function by Euler-Maclaurin summation. With a = 1 it's
// Riemann's. No a + n may be 0, and s must not be 1.
Sum zeta(const Complex& s, const Complex& a, long long p);

// The sum of z**n / (n + a)**s, for |z| < 1.
Sum lerch(const Complex& z, const Complex& s, const Complex& a, long long p);

}  // namespace ash
