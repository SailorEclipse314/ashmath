// Groebner bases of ideals of polynomials in several variables.
#pragma once

#include <utility>
#include <vector>

#include "bigint.hpp"

namespace ash {

enum class Order { lex, grlex, grevlex };

using Powers = std::vector<std::uint32_t>;                  // one for each variable
using Terms = std::vector<std::pair<Powers, BigInt>>;       // in any order

// The reduced Groebner basis, modulo a prime p < 2**62 or over the fractions if p is 0.
// Modulo p the leading coefficients of the result are 1. Over the fractions all are whole
// numbers without a common factor, the leading ones positive.
// With grevlex, any of the first `block` variables can count more than all others: terms are
// compared by the powers of these, and only then by the rest, both with grevlex.
std::vector<Terms> groebner_basis(const std::vector<Terms>& given, std::size_t variables,
                                  Order order, limb p, std::size_t block = 0);

}  // namespace ash
