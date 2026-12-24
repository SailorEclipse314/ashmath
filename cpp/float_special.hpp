// Special functions with ordinary floats, for plots. NaN where they have no value.
#pragma once

#include <complex>

namespace ash {

std::complex<double> complex_gamma(std::complex<double> z);
std::complex<double> complex_log_gamma(std::complex<double> z);
std::complex<double> complex_zeta(std::complex<double> s);
std::complex<double> complex_erf(std::complex<double> z);
std::complex<double> complex_erfc(std::complex<double> z);
double real_gamma(double x);

// The incomplete gamma function of shape k up to x, as a part of the whole from 0 to 1.
double gamma_part(double k, double x);

// The same for the incomplete beta function of a and b, for x from 0 to 1. With a <= 0 all of
// it is at x = 0, and with b <= 0 at x = 1.
double beta_part(double x, double a, double b);

}  // namespace ash
