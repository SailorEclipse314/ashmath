// Finite groups: all subgroups, and groups from generators and relations.
#pragma once

#include <cstdint>
#include <vector>

namespace ash {

using Places = std::vector<std::uint32_t>;   // elements of a group, by number. 0 is the identity
using Bits = std::vector<std::uint64_t>;     // a set of them: bit i % 64 of word i / 64

// One subgroup from each class of conjugate ones, for a group of n elements.
// columns[k][x] is x * g for the generator number k = g, reached[x] = {y, k} says that
// element x is y * (generator k), and conjugations[k][x] is g**-1 * x * g.
std::vector<Bits> subgroup_classes(std::size_t n, const std::vector<Places>& columns,
                                   const std::vector<std::pair<std::uint32_t, std::uint32_t>>& reached,
                                   const std::vector<Places>& conjugations);

// Todd and Coxeter's method. Letter 2k is generator k and 2k + 1 its inverse. The result has
// a column for each letter: where it takes each coset of the subgroup, which is number 0.
std::vector<Places> coset_table(std::size_t letters, const std::vector<Places>& relations,
                                const std::vector<Places>& subgroup, std::size_t most);

}  // namespace ash
