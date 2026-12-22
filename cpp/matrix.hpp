// Matrices of Real and Complex numbers. The steps are those of _lu and the like
// in ashmath/core/matrix.py, so the results match to the last digit.
#pragma once

#include <vector>

#include "number.hpp"

namespace ash {

struct Grid {
    std::size_t rows = 0, columns = 0;
    std::vector<Complex> v;   // row by row

    Complex* operator[](std::size_t i) { return v.data() + i * columns; }
    const Complex* operator[](std::size_t i) const { return v.data() + i * columns; }
};

Grid multiply(const Grid& a, const Grid& b, long long p);

struct Factors {   // both triangles in one grid
    Grid lu;
    std::vector<std::size_t> order;
    int sign = 1;
};
// Throws DivideByZero if the best pivot is no bigger than smallest.
Factors factor(Grid a, const Real& smallest, long long p);

// Replaces each column of b by the x with A x = b.
void solve(const Factors& f, Grid& b, long long p);

// Reduced row echelon form, in place. Numbers up to tolerance count as 0.
std::vector<std::size_t> reduce(Grid& a, const Real& tolerance, long long p);

}  // namespace ash
