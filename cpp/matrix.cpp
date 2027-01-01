#include "matrix.hpp"

#include <algorithm>
#include <cmath>

#include "dot.hpp"
#include "parallel.hpp"
#include "prime.hpp"
#include "primes.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

// Roughly the time of one x - y * z with a rounding, in nanoseconds.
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

// ---------------------------------------------------------------------------
// Step by step, with a rounding after each. This is for numbers that are too far apart for dot().
// ---------------------------------------------------------------------------

Grid multiply_by_steps(const Grid& a, const Grid& b, long long p) {
    Grid r{a.rows, b.columns, std::vector<Complex>(a.rows * b.columns)};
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

Factors factor_by_steps(Grid a, const Real& smallest, long long p) {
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

void solve_by_steps(const Factors& f, Grid& b, long long p) {
    std::size_t n = f.lu.rows;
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

std::vector<std::size_t> reduce_by_steps(Grid& a, const Real& tolerance, long long p) {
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

// ---------------------------------------------------------------------------
// With sums of products
// ---------------------------------------------------------------------------

// Roughly the time of a sum of n products, in nanoseconds.
double dot_time(std::size_t n, const Complex& sample, long long p) {
    double limbs = (double)std::min(limbs_for(p), limbs_for(sample.re.top() + 1) + 100);
    return (sample.is_real() ? 1 : 4) * (250 + (double)n * (2 + limbs * limbs));
}

Grid multiply_by_sums(const Grid& a, const Grid& b, long long p) {
    Grid r{a.rows, b.columns, std::vector<Complex>(a.rows * b.columns)};
    std::vector<Strips> rows(a.rows), columns(b.columns);
    for (std::size_t i = 0; i < a.rows; i++) {
        rows[i].reset(a.columns, strip_width(p));
        for (std::size_t k = 0; k < a.columns; k++) rows[i].set(k, a[i][k]);
    }
    for (std::size_t j = 0; j < b.columns; j++) {
        columns[j].reset(b.rows, strip_width(p));
        for (std::size_t k = 0; k < b.rows; k++) columns[j].set(k, b[k][j]);
    }
    in_parallel(a.rows, (double)r.v.size() * dot_time(a.columns, a.v[0], p), [&](std::size_t i) {
        for (std::size_t j = 0; j < b.columns; j++)
            r[i][j] = dot(nullptr, rows[i], 0, columns[j], 0, a.columns, false, p);
    });
    return r;
}

// The method of Crout: column k of L and row k of U each come from one sum of products.
Factors factor_by_sums(Grid a, const Real& smallest, long long p) {
    std::size_t n = a.rows;
    Factors f{std::move(a), std::vector<std::size_t>(n), 1};
    Grid& lu = f.lu;
    std::vector<Strips> left(n), above(n);       // rows of L, columns of U
    for (std::size_t i = 0; i < n; i++) {
        f.order[i] = i;
        left[i].reset(n, strip_width(p));
        above[i].reset(n, strip_width(p));
    }
    for (std::size_t k = 0; k < n; k++) {
        std::size_t rest = n - k;
        double work = (double)rest * dot_time(k, lu.v[0], p);
        in_parallel(rest, work, [&](std::size_t i) {
            Complex& z = lu[k + i][k];
            if (k) z = dot(&z, left[k + i], 0, above[k], 0, k, true, p);
        });
        Real biggest;
        std::size_t best = find_pivot(lu, k, k, p, biggest);
        if (compare(biggest, smallest) <= 0)
            throw DivideByZero("the matrix is singular (it has no inverse)");
        if (best != k) {
            swap_rows(lu, k, best);
            std::swap(left[k], left[best]);
            std::swap(f.order[k], f.order[best]);
            f.sign = -f.sign;
        }
        above[k].set(k, lu[k][k]);
        in_parallel(rest - 1, 2 * work, [&](std::size_t i) {
            std::size_t j = k + 1 + i;
            Complex &right = lu[k][j], &down = lu[j][k];
            if (k) right = dot(&right, left[k], 0, above[j], 0, k, true, p);
            above[j].set(k, right);
            if (down.is_zero()) return;
            down = divide(down, lu[k][k], p);
            left[j].set(k, down);
        });
    }
    return f;
}

void solve_by_sums(const Factors& f, Grid& b, long long p) {
    std::size_t n = f.lu.rows;
    std::vector<Strips> rows(n);                // of L and U together
    for (std::size_t i = 0; i < n; i++) {
        rows[i].reset(n, strip_width(p));
        for (std::size_t j = 0; j < n; j++)
            if (i != j) rows[i].set(j, f.lu[i][j]);
    }
    double work = 2 * (double)n * (double)b.columns * dot_time(n / 2, f.lu.v[0], p);
    in_parallel(b.columns, work, [&](std::size_t column) {
        std::vector<Complex> y(n);
        std::size_t start = n;                  // all are 0 before this
        for (std::size_t i = n; i--;) {
            y[i] = b[f.order[i]][column];
            if (!y[i].is_zero()) start = i;
        }
        Strips done;
        done.reset(n, strip_width(p));
        for (std::size_t i = start; i < n; i++) {
            if (i > start) y[i] = dot(&y[i], rows[i], start, done, start, i - start, true, p);
            done.set(i, y[i]);
        }
        done.reset(n, strip_width(p));
        for (std::size_t i = n; i--;) {
            if (i + 1 < n) y[i] = dot(&y[i], rows[i], i + 1, done, i + 1, n - i - 1, true, p);
            y[i] = divide(y[i], f.lu[i][i], p);
            done.set(i, y[i]);
        }
        for (std::size_t i = 0; i < n; i++) b[i][column] = std::move(y[i]);
    });
}

// Like factor, but it goes past columns without a pivot. Then the rows are cleared from below.
std::vector<std::size_t> reduce_by_sums(Grid& a, const Real& tolerance, long long p) {
    std::size_t m = a.rows, n = a.columns, most = std::min(m, n);
    std::vector<std::size_t> pivots;
    std::vector<Strips> left(m), above(n);
    for (Strips& x : left) x.reset(most, strip_width(p));
    for (Strips& x : above) x.reset(most, strip_width(p));
    for (std::size_t c = 0; c < n && pivots.size() < m; c++) {
        std::size_t r = pivots.size();
        double one = dot_time(r, a.v[0], p);
        in_parallel(m - r, (double)(m - r) * one, [&](std::size_t i) {
            Complex& z = a[r + i][c];
            if (r) z = dot(&z, left[r + i], 0, above[c], 0, r, true, p);
        });
        Real biggest;
        std::size_t best = find_pivot(a, r, c, p, biggest);
        if (compare(biggest, tolerance) <= 0) {
            for (std::size_t i = r; i < m; i++) a[i][c] = Complex();
            continue;
        }
        swap_rows(a, r, best);
        std::swap(left[r], left[best]);
        above[c].set(r, a[r][c]);
        in_parallel(n - c - 1, (double)(n - c - 1) * one, [&](std::size_t i) {
            Complex& z = a[r][c + 1 + i];
            if (r) z = dot(&z, left[r], 0, above[c + 1 + i], 0, r, true, p);
            above[c + 1 + i].set(r, z);
        });
        for (std::size_t i = r + 1; i < m; i++) {
            if (a[i][c].is_zero()) continue;
            left[i].set(r, divide(a[i][c], a[r][c], p));
            a[i][c] = Complex();
        }
        pivots.push_back(c);
    }
    std::size_t rank = pivots.size();
    for (std::size_t i = rank; i < m; i++)
        for (std::size_t j = 0; j < n; j++) a[i][j] = Complex();
    std::vector<Strips> rows(rank);              // what each row has at the pivots after its own
    for (std::size_t r = 0; r < rank; r++) {
        rows[r].reset(rank, strip_width(p));
        for (std::size_t s = r + 1; s < rank; s++) rows[r].set(s, a[r][pivots[s]]);
    }
    std::vector<std::size_t> others;
    for (std::size_t j = 0; j < n; j++)
        if (!std::binary_search(pivots.begin(), pivots.end(), j)) others.push_back(j);
    in_parallel(others.size(), (double)(others.size() * rank) * dot_time(rank / 2, a.v[0], p), [&](std::size_t place) {
        std::size_t j = others[place];
        Strips done;
        done.reset(rank, strip_width(p));
        for (std::size_t r = rank; r--;) {
            Complex& z = a[r][j];
            if (r + 1 < rank) z = dot(&z, rows[r], r + 1, done, r + 1, rank - r - 1, true, p);
            z = divide(z, a[r][pivots[r]], p);
            done.set(r, z);
        }
    });
    for (std::size_t r = 0; r < rank; r++)
        for (std::size_t s = r; s < rank; s++) a[r][pivots[s]] = r == s ? Complex{1, Real()} : Complex();
    for (Complex& z : a.v)
        if (compare(size_of(z, p), tolerance) <= 0) z = Complex();
    return pivots;
}

long long top_of(const Complex& z) {
    if (z.re.is_zero()) return z.im.top();
    return z.im.is_zero() ? z.re.top() : std::max(z.re.top(), z.im.top());
}

// Roughly how many digits cancel, as _digits_lost in matrix.py says.
long long digits_lost(const Grid& a, const Grid& lu) {
    long long high = 0, low = 0, sum = 3;
    for (std::size_t k = 0; k < a.columns; k++) {
        bool found = false;
        long long size = 0;
        for (std::size_t i = 0; i < a.rows; i++)
            if (!a[i][k].is_zero()) {
                size = found ? std::max(size, top_of(a[i][k])) : top_of(a[i][k]);
                found = true;
            }
        high = k ? std::max(high, size) : size;
        low = k ? std::min(low, size) : size;
        sum += std::max(0ll, size - top_of(lu[k][k]) - 3);
    }
    return sum + std::max(0ll, high - low - 3);
}

}  // namespace

Grid multiply(const Grid& a, const Grid& b, long long p) {
    if (!a.rows || !b.columns || !a.columns)
        return {a.rows, b.columns, std::vector<Complex>(a.rows * b.columns)};
    try {
        return multiply_by_sums(a, b, p);
    } catch (const TooFar&) {
        return multiply_by_steps(a, b, p);
    }
}

Factors factor(Grid a, const Real& smallest, long long p) {
    if (!a.rows) return {std::move(a), {}, 1};
    try {
        return factor_by_sums(a, smallest, p);
    } catch (const TooFar&) {
        return factor_by_steps(std::move(a), smallest, p);
    }
}

void solve(const Factors& f, Grid& b, long long p) {
    if (!f.lu.rows || !b.columns) return;
    Grid x = b;
    try {
        solve_by_sums(f, x, p);
        b = std::move(x);
    } catch (const TooFar&) {
        solve_by_steps(f, b, p);
    }
}

std::vector<std::size_t> reduce(Grid& a, const Real& tolerance, long long p) {
    if (a.v.empty()) return {};
    Grid x = a;
    try {
        std::vector<std::size_t> pivots = reduce_by_sums(x, tolerance, p);
        a = std::move(x);
        return pivots;
    } catch (const TooFar&) {
        return reduce_by_steps(a, tolerance, p);
    }
}

bool solve_surely(const Grid& a, const Grid* b, Grid& x, bool checked, long long p) {
    for (long long more = 10;;) {
        long long g = p + more, lost = g;
        try {
            Factors f = factor(a, Real(), g);
            lost = digits_lost(a, f.lu);
            if (lost <= more - 5) {
                if (b) {
                    x = *b;
                    solve(f, x, g);
                } else {
                    x = {1, 1, {Complex{f.sign, Real()}}};
                    for (std::size_t i = 0; i < a.rows; i++) x.v[0] = times(x.v[0], f.lu[i][i], g);
                }
                for (Complex& z : x.v) z = plus(z, Complex(), p);
                return true;
            }
        } catch (const DivideByZero&) {
        }
        if (lost > g / 2 && !checked) return false;
        more = std::max(lost + 10, 2 * more);
    }
}

// ---------------------------------------------------------------------------
// Modulo primes
// ---------------------------------------------------------------------------

namespace {

struct Field {                                  // a prime of the form 4 n + 1 has a square root of -1
    Prime prime;
    limb i;
};

const std::vector<Field>& fields() {
    static const std::vector<Field> made = [] {
        std::vector<Field> list;
        for (limb p = (limb(1) << 61) + 1; list.size() < 4; p += 4) {
            if (!is_prime(BigInt((long long)p))) continue;
            Prime prime(p);
            for (limb a = 2;; a++) {
                limb i = prime.power(prime.make(a), (p - 1) / 4);
                if (prime.multiply(i, i) != prime.subtract(0, prime.one())) continue;
                list.push_back({prime, i});
                break;
            }
        }
        return list;
    }();
    return made;
}

bool is_singular_in(const Grid& a, const Field& field) {
    const Prime& prime = field.prime;
    std::size_t n = a.rows;
    limb base = prime.make(BASE), back = prime.inverse(base);
    auto convert = [&](const Real& x) {
        if (x.is_zero()) return limb(0);
        long long k = x.k.clamp();
        return prime.multiply(prime.make(x.m), prime.power(k < 0 ? back : base, (limb)(k < 0 ? -k : k)));
    };
    std::vector<limb> v(n * n);
    for (std::size_t i = 0; i < v.size(); i++)
        v[i] = prime.add(convert(a.v[i].re), prime.multiply(field.i, convert(a.v[i].im)));
    for (std::size_t k = 0; k < n; k++) {
        std::size_t p = k;
        while (p < n && !v[p * n + k]) p++;
        if (p == n) return true;
        if (p != k) std::swap_ranges(&v[k * n], &v[k * n] + n, &v[p * n]);
        const limb* top = &v[k * n];
        limb inverse = prime.inverse(top[k]);
        in_parallel(n - k - 1, 3.0 * (double)((n - k) * (n - k)), [&](std::size_t i) {
            limb* row = &v[(k + 1 + i) * n];
            if (!row[k]) return;
            limb f = prime.subtract(0, prime.multiply(row[k], inverse));
            for (std::size_t j = k + 1; j < n; j++) row[j] = prime.add(row[j], prime.multiply(f, top[j]));
        });
    }
    return false;
}

}  // namespace

bool is_singular(const Grid& a) {
    for (const Complex& z : a.v)
        for (const Real* x : {&z.re, &z.im})
            if (x->k.clamp() >= Exponent::LIMIT || x->k.clamp() <= -Exponent::LIMIT) throw TooFar();
    for (const Field& field : fields())
        if (!is_singular_in(a, field)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Q R
// ---------------------------------------------------------------------------

namespace {

Complex conjugate(const Complex& z) { return {z.re, -z.im}; }

}  // namespace

// All reflections together are I - V T V^H, where column k of V is the vector of the k-th one and T is upper
// triangular (R. Schreiber and C. Van Loan, 1989). So each column needs only a few sums of products.
Grid split_qr(Grid& a, long long p) {
    std::size_t m = a.rows, n = a.columns, most = std::min(m - 1, n), width = strip_width(p);
    std::vector<Strips> v_columns(most), v_rows(m), t_rows(most), t_columns(most);     // columns are conjugated
    for (Strips& x : v_columns) x.reset(m, width);
    for (Strips& x : v_rows) x.reset(most, width);
    for (Strips& x : t_rows) x.reset(most, width);
    for (Strips& x : t_columns) x.reset(most, width);
    const Complex sample = a.v[0];
    std::vector<Complex> x(m), w(most), u(most);
    Grid turned_v{m, most, std::vector<Complex>(m * most)};         // the conjugates of V
    for (std::size_t j = 0; j < n; j++) {
        std::size_t done = std::min(j, most);
        Strips xs, ws, us;
        xs.reset(m, width);
        for (std::size_t i = 0; i < m; i++) xs.set(i, x[i] = a[i][j]);
        if (done) {
            in_parallel(done, (double)done * dot_time(m, sample, p), [&](std::size_t t) {
                w[t] = dot(nullptr, v_columns[t], t, xs, t, m - t, false, p);
            });
            ws.reset(done, width);
            us.reset(done, width);
            for (std::size_t t = 0; t < done; t++) ws.set(t, w[t]);
            for (std::size_t t = 0; t < done; t++) us.set(t, dot(nullptr, t_columns[t], 0, ws, 0, t + 1, false, p));
            in_parallel(m, (double)m * dot_time(done, sample, p), [&](std::size_t i) {
                x[i] = dot(&x[i], v_rows[i], 0, us, 0, std::min(i + 1, done), true, p);
            });
        }
        for (std::size_t i = 0; i < m; i++) a[i][j] = i <= j ? x[i] : Complex();
        if (j >= most) continue;
        Strips flat, turned;
        auto square = [&] {                      // the sum of |x[i]|^2 from j on
            flat.reset(m, width);
            turned.reset(m, width);
            for (std::size_t i = j; i < m; i++) {
                flat.set(i, x[i]);
                turned.set(i, conjugate(x[i]));
            }
            return dot(nullptr, turned, j, flat, j, m - j, false, p).re;
        };
        Real size = sqrt(square(), p);
        if (size.is_zero()) continue;
        Complex phase{1, Real()};
        if (!x[j].is_zero()) phase = divide(x[j], Complex{size_of(x[j], p), Real()}, p);
        Complex step = times(phase, Complex{size, Real()}, p);
        a[j][j] = negative(step);
        x[j] = plus(x[j], step, p);
        Complex twice{divide(2, square(), p), Real()};
        for (std::size_t i = j; i < m; i++) {
            v_columns[j].set(i, turned_v[i][j] = conjugate(x[i]));
            v_rows[i].set(j, x[i]);
        }
        in_parallel(j, (double)j * dot_time(m - j, sample, p), [&](std::size_t t) {
            w[t] = dot(nullptr, v_columns[t], j, flat, j, m - j, false, p);
        });
        ws.reset(j, width);
        for (std::size_t t = 0; t < j; t++) ws.set(t, w[t]);
        for (std::size_t t = 0; t < j; t++) {
            Complex z = negative(times(twice, dot(nullptr, t_rows[t], t, ws, t, j - t, false, p), p));
            u[t] = std::move(z);
        }
        u[j] = twice;
        for (std::size_t t = 0; t <= j; t++) {
            t_rows[t].set(j, u[t]);
            t_columns[j].set(t, conjugate(u[t]));
        }
    }
    Grid q{m, m, std::vector<Complex>(m * m)};
    in_parallel(m, 2 * (double)(m * m) * dot_time(most / 2, sample, p), [&](std::size_t column) {
        Strips w, u;                             // w is column of V^H, and u is T w
        w.reset(most, width);
        u.reset(most, width);
        std::size_t few = std::min(column + 1, most);
        for (std::size_t t = 0; t < few; t++) w.set(t, turned_v[column][t]);
        for (std::size_t t = 0; t < few; t++) u.set(t, dot(nullptr, t_rows[t], t, w, t, few - t, false, p));
        for (std::size_t i = 0; i < m; i++) {
            Complex one{i == column ? 1 : 0, Real()};
            q[i][column] = dot(&one, v_rows[i], 0, u, 0, std::min(i + 1, few), true, p);
        }
    });
    return q;
}

// ---------------------------------------------------------------------------
// Roots of a polynomial
// ---------------------------------------------------------------------------

namespace {

double log_size(const Complex& z) {              // log10 |z|
    auto one = [](const Real& x) {
        std::size_t n = x.m.size();
        double top = (double)x.m[n - 1] + (n > 1 ? (double)x.m[n - 2] / (double)BASE : 0);
        return flt::log10(top) + (double)(x.k.clamp() + (long long)n - 1) * LIMB_DIGITS;
    };
    if (z.re.is_zero()) return one(z.im);
    if (z.im.is_zero()) return one(z.re);
    double a = one(z.re), b = one(z.im);
    if (a < b) std::swap(a, b);
    return a + flt::log10(1 + flt::pow(10.0, 2 * (b - a))) / 2;
}

Real real_of(double x) {                         // 15 digits of it
    if (x == 0) return Real();
    int e = (int)std::floor(flt::log10(std::fabs(x)));
    return Real::from_decimal(BigInt(std::llround(x * flt::pow(10.0, 15 - e))), BigInt(e - 15));
}

// Places to start from, with sizes from the Newton polygon (D. Bini, 1996).
std::vector<Complex> first_places(const std::vector<Complex>& c) {
    std::size_t n = c.size() - 1;
    std::vector<double> size(n + 1, -HUGE_VAL);  // for powers from 0 up
    for (std::size_t k = 0; k <= n; k++)
        if (!c[n - k].is_zero()) size[k] = log_size(c[n - k]);
    std::vector<std::size_t> corners;
    for (std::size_t k = 0; k <= n; k++) {
        if (size[k] == -HUGE_VAL) continue;
        while (corners.size() > 1) {
            std::size_t a = corners[corners.size() - 2], b = corners.back();
            if ((size[b] - size[a]) * (double)(k - a) > (size[k] - size[a]) * (double)(b - a)) break;
            corners.pop_back();
        }
        corners.push_back(k);
    }
    std::vector<Complex> z;
    for (std::size_t s = 0; s + 1 < corners.size(); s++) {
        std::size_t a = corners[s], b = corners[s + 1], many = b - a;
        double radius = (size[a] - size[b]) / (double)many, whole = std::floor(radius);
        Real unit = Real::from_decimal(1, BigInt((long long)whole));
        for (std::size_t j = 0; j < many; j++) {
            double angle = 6.283185307179586 * ((double)j / (double)many + (double)s / (double)n) + 0.7;
            double r = flt::pow(10.0, radius - whole);
            z.push_back({multiply(real_of(r * flt::cos(angle)), unit, EXACT), multiply(real_of(r * flt::sin(angle)), unit, EXACT)});
        }
    }
    return z;
}

// Moves z to the roots, with g digits, until the next step would be smaller than 10**-goal times the root.
bool settle(const std::vector<Complex>& all, std::vector<Complex>& z, long long g, double goal) {
    std::size_t n = z.size();
    std::vector<Complex> c;
    for (const Complex& x : all) c.push_back({round(x.re, g), round(x.im, g)});
    std::vector<char> settled(n, 0);
    for (int sweeps = 0; sweeps < 200; sweeps++) {
        std::vector<Complex> next = z;
        in_parallel(n, 8.0 * (double)(n * n) * step_time(c[0], g), [&](std::size_t i) {
            if (settled[i]) return;
            Complex value = c[0], slope;
            for (std::size_t k = 1; k <= n; k++) {
                slope = plus(multiply(slope, z[i], g), value, g);
                value = plus(multiply(value, z[i], g), c[k], g);
            }
            if (value.is_zero()) settled[i] = !slope.is_zero();
            if (value.is_zero() || slope.is_zero()) return;
            Complex one{1, Real()}, step = divide(value, slope, g), pull;
            for (std::size_t j = 0; j < n; j++) {
                Complex gap = minus(z[i], z[j], 20);
                if (j != i && !gap.is_zero()) pull = plus(pull, divide(one, gap, 20), 20);
            }
            Complex under = minus(one, multiply(step, pull, 20), 20);
            if (!under.is_zero()) step = divide(step, under, g);
            next[i] = minus(z[i], step, g);
            // The next step would be about the square of this one.
            settled[i] = !next[i].is_zero() && log_size(step) < log_size(next[i]) - goal / 2 - 4;
        });
        z = std::move(next);
        if (std::all_of(settled.begin(), settled.end(), [](char x) { return x != 0; })) return true;
    }
    return false;
}

// log10 of how far z can be from a root, worked out with g digits: n |f/f'|, where f has a rounding error too.
double distance(const std::vector<Complex>& c, const Complex& z, long long g) {
    std::size_t n = c.size() - 1;
    Complex value = c[0], slope;
    double size = log_size(z), largest = log_size(c[0]) + size * (double)n;
    for (std::size_t k = 1; k <= n; k++) {
        slope = plus(multiply(slope, z, g), value, g);
        value = plus(multiply(value, z, g), c[k], g);
        if (!c[k].is_zero()) largest = std::max(largest, log_size(c[k]) + size * (double)(n - k));
    }
    if (slope.is_zero()) return HUGE_VAL;
    double off = largest - (double)g + 1.5 + 2 * flt::log10((double)n + 1);
    if (!value.is_zero()) off = std::max(off, log_size(value));
    return off + 0.31 - log_size(slope) + flt::log10((double)n);
}

}  // namespace

std::vector<Complex> separate_roots(const std::vector<Complex>& c, long long p) {
    std::size_t n = c.size() - 1;
    std::vector<Complex> z = first_places(c);
    std::vector<double> off(n);
    long long g = p + 15;
    // First with only as many digits as it takes to tell the roots apart.
    std::vector<long long> fewer;
    for (long long d = g / 2 + 10; d > 40 + 2 * (long long)n; d = d / 2 + 10) fewer.push_back(d);
    while (!fewer.empty()) {
        if (!settle(c, z, fewer.back(), (double)(fewer.back() - (long long)n - 8))) return {};
        fewer.pop_back();
    }
    // If the polynomial is so sensitive that p + 15 digits aren't enough, it goes on with more.
    for (int round = 0;; round++) {
        if (round == 5 || !settle(c, z, g, (double)p + 8)) return {};
        std::vector<double> missing(n);
        in_parallel(n, 8.0 * (double)(n * n) * step_time(c[0], g), [&](std::size_t i) {
            off[i] = z[i].is_zero() ? HUGE_VAL : distance(c, z[i], g);
            missing[i] = z[i].is_zero() ? HUGE_VAL : off[i] - (log_size(z[i]) - (double)p - 2.5);
        });
        double most = *std::max_element(missing.begin(), missing.end());
        if (most <= 0) break;
        if (!(most < 1e6)) return {};
        g += (long long)most + 10;
    }
    for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < i; j++) {     // discs around different roots
            Complex gap = minus(z[i], z[j], 20);
            if (gap.is_zero() || log_size(gap) < std::max(off[i], off[j]) + 1) return {};
        }
    bool is_real = std::all_of(c.begin(), c.end(), [](const Complex& x) { return x.is_real(); });
    for (std::size_t i = 0; i < n; i++) {
        long long top = top_of(z[i]);
        for (Real* part : {&z[i].re, &z[i].im}) {
            if (part->is_zero()) continue;
            // With real coefficients the conjugate is a root too, and only one is in the disc.
            bool none = part == &z[i].im && is_real && log_size({*part, Real()}) < off[i];
            long long digits = std::min(p, p + 1 - (top - part->top()));
            *part = none || digits <= 0 ? Real() : ash::round(*part, digits);
        }
    }
    return z;
}

}  // namespace ash
