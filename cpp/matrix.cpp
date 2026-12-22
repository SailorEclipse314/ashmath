#include "matrix.hpp"

#include <algorithm>

#include "parallel.hpp"

namespace ash {
namespace {

// Roughly the time of one x - y * z, in nanoseconds.
double step_time(const Complex& sample, long long p) {
    double limbs = (double)std::min(limbs_for(p), limbs_for(sample.re.top() + 1) + 100);
    return (sample.is_real() ? 1 : 4) * (100 + 6 * limbs * std::min(limbs, 100.0));
}

Real size_of(const Complex& z, long long p) { return z.is_real() ? z.re.abs() : abs(z, p); }

// The row, from start on, with the biggest number in this column.
std::size_t find_pivot(const Grid& a, std::size_t start, std::size_t column, long long p,
                       Real& biggest) {
    std::size_t best = start;
    biggest = size_of(a[start][column], p);
    for (std::size_t i = start + 1; i < a.rows; i++) {
        Real size = size_of(a[i][column], p);
        if (compare(size, biggest) > 0) {
            best = i;
            biggest = std::move(size);
        }
    }
    return best;
}

void swap_rows(Grid& a, std::size_t i, std::size_t j) {
    if (i != j) std::swap_ranges(a[i], a[i] + a.columns, a[j]);
}

}  // namespace

Grid multiply(const Grid& a, const Grid& b, long long p) {
    Grid r{a.rows, b.columns, std::vector<Complex>(a.rows * b.columns)};
    if (r.v.empty() || !a.columns) return r;
    double work = (double)r.v.size() * (double)a.columns * step_time(a.v[0], p);
    in_parallel(a.rows, work, [&](std::size_t i) {
        for (std::size_t j = 0; j < b.columns; j++) {
            Complex total;
            for (std::size_t k = 0; k < a.columns; k++)
                if (!a[i][k].is_zero() && !b[k][j].is_zero())
                    total = plus(total, times(a[i][k], b[k][j], p), p);
            r[i][j] = std::move(total);
        }
    });
    return r;
}

Factors factor(Grid a, const Real& smallest, long long p) {
    std::size_t n = a.rows;
    Factors f{std::move(a), std::vector<std::size_t>(n), 1};
    Grid& lu = f.lu;
    for (std::size_t i = 0; i < n; i++) f.order[i] = i;
    for (std::size_t k = 0; k < n; k++) {
        Real biggest;
        std::size_t best = find_pivot(lu, k, k, p, biggest);
        if (compare(biggest, smallest) <= 0)
            throw DivideByZero("the matrix is singular (it has no inverse)");
        if (best != k) {
            swap_rows(lu, k, best);
            std::swap(f.order[k], f.order[best]);
            f.sign = -f.sign;
        }
        const Complex* top = lu[k];
        std::size_t left = n - k - 1;
        in_parallel(left, (double)(left * left) * step_time(top[k], p), [&](std::size_t i) {
            Complex* row = lu[k + 1 + i];
            if (row[k].is_zero()) return;
            row[k] = divide(row[k], top[k], p);
            for (std::size_t j = k + 1; j < n; j++)
                if (!top[j].is_zero()) row[j] = minus(row[j], times(row[k], top[j], p), p);
        });
    }
    return f;
}

void solve(const Factors& f, Grid& b, long long p) {
    std::size_t n = f.lu.rows;
    if (!n) return;
    double work = (double)(n * n) * (double)b.columns * step_time(f.lu.v[0], p);
    in_parallel(b.columns, work, [&](std::size_t column) {
        std::vector<Complex> y(n);
        for (std::size_t i = 0; i < n; i++) y[i] = b[f.order[i]][column];
        auto take = [&](std::size_t i, std::size_t j) {
            const Complex& c = f.lu[i][j];
            if (!c.is_zero()) y[i] = minus(y[i], times(c, y[j], p), p);
        };
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t j = 0; j < i; j++) take(i, j);
        for (std::size_t i = n; i--;) {
            for (std::size_t j = i + 1; j < n; j++) take(i, j);
            y[i] = divide(y[i], f.lu[i][i], p);
        }
        for (std::size_t i = 0; i < n; i++) b[i][column] = std::move(y[i]);
    });
}

std::vector<std::size_t> reduce(Grid& a, const Real& tolerance, long long p) {
    std::vector<std::size_t> pivots;
    for (std::size_t c = 0; c < a.columns && pivots.size() < a.rows; c++) {
        std::size_t r = pivots.size();
        Real biggest;
        std::size_t best = find_pivot(a, r, c, p, biggest);
        if (compare(biggest, tolerance) <= 0) {
            for (std::size_t i = r; i < a.rows; i++) a[i][c] = Complex();
            continue;
        }
        swap_rows(a, r, best);
        Complex* top = a[r];
        Complex pivot = top[c];
        for (std::size_t j = 0; j < a.columns; j++) top[j] = divide(top[j], pivot, p);
        in_parallel(a.rows, (double)a.v.size() * step_time(pivot, p), [&](std::size_t i) {
            if (i == r || a[i][c].is_zero()) return;
            Complex f = a[i][c];
            for (std::size_t j = 0; j < a.columns; j++)
                a[i][j] = minus(a[i][j], times(f, top[j], p), p);
        });
        pivots.push_back(c);
    }
    for (Complex& z : a.v)
        if (compare(size_of(z, p), tolerance) <= 0) z = Complex();
    return pivots;
}

}  // namespace ash
