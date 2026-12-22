// Prime numbers.
#pragma once

#include <cstdint>
#include <vector>

#include "bigint.hpp"

namespace ash {

std::vector<std::uint64_t> primes_up_to(std::uint64_t limit);

std::uint64_t count_primes(std::uint64_t n);          // n < 2**62

bool is_prime(const BigInt& n);                       // n < 3317044064679887385961981

// A factor of n, not 1 or n. n must be odd, composite and below 2**256.
BigInt find_factor(const BigInt& n);

}  // namespace ash
