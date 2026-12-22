// Boxes: rectangles in the complex plane that are sure to hold the true answer.
#pragma once

#include "interval.hpp"

namespace ash {

struct Box {
    Interval re, im;

    static Box point(const Complex& z) { return {{z.re, z.re}, {z.im, z.im}}; }
    static Box whole(long long n) { return {{n, n}, {}}; }

    bool is_point() const { return re.is_point() && im.is_point(); }
    bool is_real() const { return im.lower.is_zero() && im.upper.is_zero(); }
    bool is_zero() const { return is_real() && re.lower.is_zero() && re.upper.is_zero(); }
    bool has_zero() const { return re.has_zero() && im.has_zero(); }
};

// Every result is rounded outwards to about p digits.
Box negative(const Box& z);
Box plus(const Box& z, const Box& w, long long p);
Box minus(const Box& z, const Box& w, long long p);
Box times(const Box& z, const Box& w, long long p);
Box times(const Box& z, long long n, long long p);
Box square(const Box& z, long long p);
Box divide(const Box& z, const Box& w, long long p);
Box exp(const Box& z, long long p);
std::pair<Box, Box> sin_cos(const Box& z, long long p);

// These two have a branch cut at the negative numbers. A box that touches it is
// an error, since functions with a jump in them have no Taylor series there.
// A known constant on the cut is fine, and gets the value from above. Edge::ends
// also takes the square root of a box that starts at 0, where only the slope is
// missing.
enum class Edge { none, ends, constant };
Box ln(const Box& z, long long p, Edge edge = Edge::none);
Box sqrt(const Box& z, long long p, Edge edge = Edge::none);

Box hull(const Box& z, const Box& w);
bool overlap(const Interval& x, const Interval& y);   // also if they only touch
bool overlap(const Box& z, const Box& w);
bool inside(const Box& z, const Box& w);              // is z in w?
Box rounded(const Box& z, long long p);
Box around(const Complex& center, const Real& r);     // a square that holds the disc
Complex middle(const Box& z, long long p);

// ---------------------------------------------------------------------------
// Sizes: bounds to 18 digits
// ---------------------------------------------------------------------------

constexpr long long SHORT = 18;

inline Real up_plus(const Real& x, const Real& y) { return add(x, y, SHORT, Round::up); }
inline Real up_times(const Real& x, const Real& y) { return multiply(x, y, SHORT, Round::up); }
inline Real down_times(const Real& x, const Real& y) { return multiply(x, y, SHORT, Round::down); }
inline Real up_over(const Real& x, const Real& y) { return divide(x, y, SHORT, Round::up); }

Real largest(const Box& z);    // at least |z| for all z in the box
Real smallest(const Box& z);   // at most |z| for all z in the box
Real power_of_ten(long long n);
double log10_of(const Real& x);   // roughly, for x > 0

}  // namespace ash
