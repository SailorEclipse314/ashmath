// Matrices of Real and Complex numbers. The steps are those of _lu and the like
// in ashmath/core/matrix.py, so the results match to the last digit.
//
// Nearly all of the work is in sums of products (dot.hpp), which are rounded once. If the numbers are too far
// apart in size for that, everything goes step by step, with a rounding after each.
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

// The same for all of b at once, with enough digits to make up for those that cancel, and rounded to p. If
// nearly all of them cancel it gives up, unless checked says that the matrix isn't singular. Then it
// returns false. With b == nullptr, x becomes the determinant instead.
bool solve_surely(const Grid& a, const Grid* b, Grid& x, bool checked, long long p);

// Is the determinant exactly 0? It works modulo several primes. (It could only be wrong if all of them
// divide it, which won't happen by chance.)
bool is_singular(const Grid& a);

// a = q r by Householder reflections. a becomes r.
Grid split_qr(Grid& a, long long p);

// All roots of a polynomial with these coefficients, highest power first and the first and last not 0, to p
// digits, by the method of Aberth and Ehrlich. Empty if some of them are too close together to be sure.
std::vector<Complex> separate_roots(const std::vector<Complex>& c, long long p);

}  // namespace ash
