// Elementary functions of real and complex numbers.
//
// Each returns its answer rounded to p digits, after working with at least 10
// more. The complex ones follow ashmath/core/number.py step by step.
#pragma once

#include "number.hpp"

namespace ash {

Real pi(long long p);

// x * BASE**n without what is behind the point, and v / BASE**n as a number with p digits.
BigInt to_fixed(const Real& x, std::size_t n);
Real from_fixed(BigInt v, std::size_t n, long long p);

Complex exp(const Complex& z, long long p);
Complex ln(const Complex& z, long long p);
Complex log(const Complex& z, const Complex& base, long long p);
Complex sin(const Complex& z, long long p);
Complex cos(const Complex& z, long long p);
Complex tan(const Complex& z, long long p);
Complex sinh(const Complex& z, long long p);
Complex cosh(const Complex& z, long long p);
Complex tanh(const Complex& z, long long p);
Complex asin(const Complex& z, long long p);
Complex acos(const Complex& z, long long p);
Complex atan(const Complex& z, long long p);
Complex asinh(const Complex& z, long long p);
Complex acosh(const Complex& z, long long p);
Complex atanh(const Complex& z, long long p);
Complex arg(const Complex& z, long long p);
Complex root(const Complex& z, const BigInt& n, long long p);   // n >= 1
Complex power(const Complex& z, const Complex& w, long long p);

}  // namespace ash
