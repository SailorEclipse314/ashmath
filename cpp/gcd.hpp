#pragma once

#include <cstdint>
#include <vector>

namespace ash {

// The gcd of two numbers in binary words, lowest first. It is quick when they have about
// the same size.
std::vector<std::uint64_t> gcd_words(std::vector<std::uint64_t> a, std::vector<std::uint64_t> b);

}  // namespace ash
