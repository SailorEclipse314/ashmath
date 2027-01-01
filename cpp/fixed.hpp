// The series behind the elementary functions, in fixed point: the BigInt v
// stands for v / BASE**n. Results are off by a few units in the last limb.
#pragma once

#include "bigint.hpp"

namespace ash {

BigInt fixed_pi(std::size_t n);
BigInt fixed_ln10(std::size_t n);

BigInt fixed_exp(const BigInt& x, std::size_t n);    // 0 <= x < 3
BigInt fixed_ln(const BigInt& x, std::size_t n);     // 0.3 < x < 3.1
BigInt fixed_atan(const BigInt& x, std::size_t n);   // 0 <= x <= 1

struct SinCos {
    BigInt sin, cos;
};
SinCos fixed_sin_cos(const BigInt& x, std::size_t n);   // 0 <= x < 1

// The two ways to work out exp, sin and cos: a method for up to WITH_TABLES limbs that
// uses tables (tables.cpp), and one for any size.
constexpr std::size_t WITH_TABLES = 300;
BigInt table_exp(const BigInt& x, std::size_t n);
SinCos table_sin_cos(const BigInt& x, std::size_t n);
BigInt series_exp(const BigInt& x, std::size_t n);
SinCos series_sin_cos(const BigInt& x, std::size_t n);

}  // namespace ash
