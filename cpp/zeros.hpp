// The zeros of the Riemann zeta function on the critical line, and the
// functions around them: the Riemann-Siegel Z and theta functions, theta's
// derivative and the Gram points. ashmath/special/zeta_zeros.py has the
// formulas in Python. Results with a precision p are good to about p digits
// after the decimal point (an absolute error near 10**-p), unless it says
// otherwise.
#pragma once

#include <vector>

#include "special.hpp"

namespace ash {

// psi(z) = Gamma'(z) / Gamma(z), for Re z > 0. Good to about p digits.
Complex digamma(const Complex& z, long long p);

// theta(t) = Im log Gamma(1/4 + i t/2) - t/2 log(pi), and its derivative,
// for real t.
Real siegel_theta(const Real& t, long long p);
Real siegel_theta_slope(const Real& t, long long p);

// Z(t) = e^(i theta(t)) zeta(1/2 + i t) for real t, with an error below
// about 10**-p. By the Riemann-Siegel formula with as many correction terms
// as that needs (Arias de Reyna's form of them), or by Euler-Maclaurin
// summation where t is too small for that.
Real siegel_z(const Real& t, long long p);

// How Z(t) was worked out last on this thread: true for Riemann-Siegel.
bool siegel_z_used_riemann_siegel();

// Z(t) in ordinary floats, for speed: good to about 10**-15 * t log t.
double siegel_z_fast(double t);

// The n-th Gram point, where theta(g) = n pi, for n >= -1. Good to p
// significant digits.
Real gram_point(long long n, long long p);

// The zeros 1/2 + i gamma of zeta with 0 < gamma <= T, as the gammas, each
// rounded to digits significant digits.
std::vector<Real> zeta_zeros(double T, long long digits);

// How many there are: N(T), the number of zeros with 0 < gamma <= T.
long long count_zeta_zeros(double T);

}  // namespace ash
