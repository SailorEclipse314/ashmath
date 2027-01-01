// Integrals over several variables, one inside the other, to any number of digits.
#pragma once

#include <optional>
#include <vector>

#include "formula.hpp"

namespace ash {
namespace nested {       // plots have an Axis of their own

// One variable. Its formulas know the variables before it.
struct Axis {
    std::optional<Real> low, high;      // none: at infinity
    std::vector<Real> places;           // where the function isn't smooth
    std::vector<Formula> breaks;        // more of these, which move with the variables before
    std::vector<Formula> edges;         // the function is tiny beyond the first and last of these
    std::vector<Formula> above;         // the function is 0 unless these are all above 0 (they know this variable too)
};

// An integral over the variables from the second one on.
struct Inside {
    Formula f;
    std::vector<Axis> axes;
};

// before * the product of the integrals inside, all of them functions of the first variable.
struct Product {
    std::optional<Formula> before;
    std::vector<Inside> parts;
};

struct Nested {
    Complex value;
    Real size;            // about the integral of the absolute value
    bool cut = false;     // the function blows up so fast at an end that this needs more digits on the way
    bool sure = true;     // everything has settled
};

// The integral over the first variable of the sum of these products.
Nested nested_integral(const Axis& first, const std::vector<Product>& sum, long long digits, long long p);

}  // namespace nested
}  // namespace ash
