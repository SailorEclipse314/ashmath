// The parts of the special functions that take the longest. The formulas around
// them are in ashmath/special. Results are good to about p digits, so callers
// ask for more digits than they need, as the Python versions of these do.
#pragma once

#include <vector>

#include "functions.hpp"

namespace ash {

using List = std::vector<Complex>;

// T_1 ... T_n, the coefficients of tan x = T_1 x + T_2 x**3 / 3! + ...
std::vector<BigInt> tangent_numbers(std::size_t n);

Real bernoulli(std::size_t k, long long p);      // B_2k, for k >= 1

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
