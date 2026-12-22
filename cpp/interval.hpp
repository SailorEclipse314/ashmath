// Interval arithmetic: every result is sure to hold the true answer.
//
// ashmath/core/interval.py has the same steps in Python, and both must give the
// same ends.
#pragma once

#include "number.hpp"

namespace ash {

struct Interval {
    Real lower, upper;   // lower <= upper

    bool is_point() const { return equal(lower, upper); }
    bool has_zero() const { return lower.sign() <= 0 && upper.sign() >= 0; }
};

// Raises an error if the intervals overlap, so that the answer isn't known.
bool certainly_less(const Interval& x, const Interval& y);
bool certainly_at_most(const Interval& x, const Interval& y);

// Each end is rounded outwards to p digits. The ends of +, -, * and / are the
// best possible ones. So are those of the functions, except now and then the
// last digit.
Interval negative(const Interval& x);
Interval abs(const Interval& x);
Interval plus(const Interval& x, const Interval& y, long long p);
Interval minus(const Interval& x, const Interval& y, long long p);
Interval times(const Interval& x, const Interval& y, long long p);
Interval divide(const Interval& x, const Interval& y, long long p);
Interval power(const Interval& x, const Interval& y, long long p);

Interval pi_interval(long long p);
Interval sqrt(const Interval& x, long long p);
Interval root(const Interval& x, const BigInt& n, long long p);   // n >= 1
Interval exp(const Interval& x, long long p);
Interval ln(const Interval& x, long long p);
Interval log(const Interval& x, const Interval& base, long long p);
Interval sin(const Interval& x, long long p);
Interval cos(const Interval& x, long long p);
Interval tan(const Interval& x, long long p);
Interval cot(const Interval& x, long long p);
Interval asin(const Interval& x, long long p);
Interval acos(const Interval& x, long long p);
Interval atan(const Interval& x, long long p);
Interval sinh(const Interval& x, long long p);
Interval cosh(const Interval& x, long long p);
Interval tanh(const Interval& x, long long p);
Interval asinh(const Interval& x, long long p);
Interval acosh(const Interval& x, long long p);
Interval atanh(const Interval& x, long long p);

}  // namespace ash
