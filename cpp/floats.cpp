#include "floats.hpp"

#include <algorithm>
#include <cmath>

#include "bigint.hpp"
#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

using Pair = std::complex<double>;

constexpr double EPSILON = 2.3e-16;
constexpr std::size_t MOST_WITH_MORE_DIGITS = 20;   // with 40 rows Python would need 6 seconds

// std::complex checks for infinities on every multiplication, which is slow.
double times(double x, double y) { return x * y; }
Pair times(const Pair& x, const Pair& y) {
    return {x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real()};
}

// r += sign * a * b for tables of real numbers.
void add_product(std::vector<double>& r, const std::vector<double>& a,
                 const std::vector<double>& b, std::size_t rows, std::size_t inner,
                 std::size_t columns, double sign) {
    constexpr std::size_t ROWS = 16, INNER = 64;   // small blocks stay in the cache
    double work = 0.4 * (double)rows * (double)inner * (double)columns;
    in_parallel((rows + ROWS - 1) / ROWS, work, [&](std::size_t block) {
        std::size_t first = block * ROWS, last = std::min(rows, first + ROWS);
        for (std::size_t start = 0; start < inner; start += INNER) {
            std::size_t end = std::min(inner, start + INNER);
            for (std::size_t i = first; i < last; i++) {
                double* out = r.data() + i * columns;
                for (std::size_t k = start; k < end; k++) {
                    double x = sign * a[i * inner + k];
                    const double* row = b.data() + k * columns;
                    for (std::size_t j = 0; j < columns; j++) out[j] += x * row[j];
                }
            }
        }
    });
}

template <class T>
std::vector<T> numbers(const Floats& a) {
    std::vector<T> r(a.re.begin(), a.re.end());
    if constexpr (std::is_same_v<T, Pair>)
        for (std::size_t i = 0; i < a.im.size(); i++) r[i].imag(a.im[i]);
    return r;
}

// Gaussian elimination on a, turning b into the x with a x = b. Also works out
// the determinant. Returns false if a is singular as far as 16 digits can tell.
// Each row is first scaled by a power of 2, so that rows of very different sizes
// do no harm.
template <class T>
bool eliminate(std::vector<T>& a, std::size_t n, std::vector<T>& b, std::size_t columns,
               Scaled& determinant) {
    Pair fraction = 1;
    long exponent = 0;
    for (std::size_t i = 0; i < n; i++) {
        double size = 0;
        for (std::size_t j = 0; j < n; j++) size = std::max(size, flt::abs(a[i * n + j]));
        int e = 0;
        std::frexp(size, &e);
        for (std::size_t j = 0; j < n; j++) a[i * n + j] *= std::ldexp(1.0, -e / 2);
        for (std::size_t j = 0; j < n; j++) a[i * n + j] *= std::ldexp(1.0, -(e - e / 2));
        for (std::size_t j = 0; j < columns; j++) {
            b[i * columns + j] *= std::ldexp(1.0, -e / 2);
            b[i * columns + j] *= std::ldexp(1.0, -(e - e / 2));
        }
        exponent += e;
    }
    std::vector<double> sizes(n);
    for (std::size_t i = 0; i < n * n; i++) sizes[i % n] = std::max(sizes[i % n], flt::abs(a[i]));

    for (std::size_t k = 0; k < n; k++) {
        std::size_t best = k;
        for (std::size_t i = k + 1; i < n; i++)
            if (flt::abs(a[i * n + k]) > flt::abs(a[best * n + k])) best = i;
        T* top = &a[k * n];
        if (best != k) {
            std::swap_ranges(top, top + n, &a[best * n]);
            std::swap_ranges(b.begin() + (std::ptrdiff_t)(k * columns),
                             b.begin() + (std::ptrdiff_t)((k + 1) * columns),
                             b.begin() + (std::ptrdiff_t)(best * columns));
            fraction = -fraction;
        }
        if (!(flt::abs(top[k]) > EPSILON * (double)n * sizes[k])) return false;
        fraction = times(fraction, Pair(top[k]));
        int e = 0;
        std::frexp(flt::abs(fraction), &e);
        fraction *= std::ldexp(1.0, -e);
        exponent += e;
        std::size_t left = n - k - 1;
        in_parallel(left, 0.5 * (double)(left * (left + columns)), [&](std::size_t i) {
            i += k + 1;
            T* row = &a[i * n];
            T f = row[k] / top[k];
            if (f == T(0)) return;
            for (std::size_t j = k + 1; j < n; j++) row[j] -= times(f, top[j]);
            for (std::size_t j = 0; j < columns; j++)
                b[i * columns + j] -= times(f, b[k * columns + j]);
        });
    }
    constexpr std::size_t WIDTH = 32;
    in_parallel((columns + WIDTH - 1) / WIDTH, 0.5 * (double)(n * n * columns),
                [&](std::size_t block) {
        std::size_t first = block * WIDTH, last = std::min(columns, first + WIDTH);
        for (std::size_t i = n; i--;) {
            T* out = &b[i * columns];
            for (std::size_t k = i + 1; k < n; k++) {
                T f = a[i * n + k];
                for (std::size_t j = first; j < last; j++) out[j] -= times(f, b[k * columns + j]);
            }
            for (std::size_t j = first; j < last; j++) out[j] /= a[i * n + i];
        }
    });
    determinant = {fraction, exponent};
    return true;
}

template <class T>
Floats solve_as(const Floats& a, const Floats& b) {
    std::vector<T> left = numbers<T>(a), x = numbers<T>(b);
    Scaled unused;
    if (!eliminate(left, a.rows, x, b.columns, unused))
        throw DivideByZero("the matrix is singular (it has no inverse)");
    Floats r(b.rows, b.columns, std::is_same_v<T, Pair>);
    for (std::size_t i = 0; i < x.size(); i++) {
        r.re[i] = std::real(x[i]);
        if constexpr (std::is_same_v<T, Pair>) r.im[i] = x[i].imag();
    }
    return r;
}

template <class T>
Scaled determinant_as(const Floats& a) {
    std::vector<T> left = numbers<T>(a), none;
    Scaled result;
    return eliminate(left, a.rows, none, 0, result) ? result : Scaled{};
}

// Turn a into an upper triangle plus one more diagonal, keeping its eigenvalues
// (Householder reflections).
void make_hessenberg(std::vector<Pair>& a, std::size_t n) {
    std::vector<Pair> v(n), sums(n);
    for (std::size_t k = 0; k + 2 < n; k++) {
        check_interrupt();
        double size = 0;
        for (std::size_t i = k + 1; i < n; i++) size += std::norm(v[i] = a[i * n + k]);
        size = flt::sqrt(size);
        if (size == 0) continue;
        double first = flt::abs(v[k + 1]);
        v[k + 1] += first > 0 ? v[k + 1] / first * size : Pair(size);
        double scale = 2 / (2 * size * (size + first));
        std::fill(sums.begin(), sums.end(), Pair(0));
        for (std::size_t i = k + 1; i < n; i++)
            for (std::size_t j = k; j < n; j++) sums[j] += times(std::conj(v[i]), a[i * n + j]);
        for (std::size_t i = k + 1; i < n; i++) {
            Pair f = v[i] * scale;
            for (std::size_t j = k; j < n; j++) a[i * n + j] -= times(f, sums[j]);
        }
        for (std::size_t i = 0; i < n; i++) {
            Pair sum = 0;
            for (std::size_t j = k + 1; j < n; j++) sum += times(a[i * n + j], v[j]);
            sum *= scale;
            for (std::size_t j = k + 1; j < n; j++) a[i * n + j] -= times(sum, std::conj(v[j]));
        }
    }
}

// The rows and columns in groups, so that each group on its own has some of the eigenvalues: with
// the groups in the right order, there are only zeros below their blocks. Two rows are in the same
// group if a chain of nonzero numbers leads from each to the other (Tarjan's algorithm).
std::vector<std::vector<std::size_t>> separate(const std::vector<Pair>& a, std::size_t n) {
    constexpr std::size_t NEW = (std::size_t)-1;
    std::vector<std::vector<std::size_t>> groups;
    std::vector<std::size_t> found(n, NEW), low(n), next(n), path, open;
    std::vector<bool> waiting(n);
    std::size_t count = 0;
    for (std::size_t first = 0; first < n; first++) {
        if (found[first] != NEW) continue;
        path.push_back(first);
        while (!path.empty()) {
            std::size_t i = path.back();
            if (found[i] == NEW) {
                found[i] = low[i] = count++;
                open.push_back(i);
                waiting[i] = true;
            }
            bool deeper = false;
            for (; next[i] < n && !deeper; next[i]++) {
                std::size_t j = next[i];
                if (a[i * n + j] == Pair(0)) continue;
                if (found[j] == NEW) {
                    path.push_back(j);
                    deeper = true;
                    break;                // comes back to j when its row is done
                }
                if (waiting[j]) low[i] = std::min(low[i], low[j]);
            }
            if (deeper) continue;
            path.pop_back();
            if (low[i] != found[i]) continue;
            groups.emplace_back();
            for (std::size_t j = NEW; j != i;) {
                j = open.back();
                open.pop_back();
                waiting[j] = false;
                groups.back().push_back(j);
            }
            std::sort(groups.back().begin(), groups.back().end());
        }
    }
    return groups;
}

// Multiply each row by a power of 2 and divide the column by it, until both are about equally
// large. That keeps the eigenvalues, and small ones no longer drown in the rounding of large numbers.
void balance(std::vector<Pair>& a, std::size_t n) {
    bool changed = true;
    for (int round = 0; changed && round < 100; round++) {
        changed = false;
        for (std::size_t i = 0; i < n; i++) {
            double row = 0, column = 0;
            for (std::size_t j = 0; j < n; j++) {
                if (j == i) continue;
                row = std::max(row, flt::abs(a[i * n + j]));
                column = std::max(column, flt::abs(a[j * n + i]));
            }
            if (row == 0 || column == 0) continue;
            int up = 0, down = 0;
            std::frexp(column, &up);
            std::frexp(row, &down);
            int e = (up - down) / 2;
            if (e == 0) continue;
            changed = true;
            for (std::size_t j = 0; j < n; j++) {
                if (j == i) continue;
                Pair &x = a[i * n + j], &y = a[j * n + i];
                x = {std::ldexp(x.real(), e), std::ldexp(x.imag(), e)};
                y = {std::ldexp(y.real(), -e), std::ldexp(y.imag(), -e)};
            }
        }
    }
}

// The QR algorithm with Wilkinson's shifts, for a matrix that separate() can't take apart.
// Returns false if 16 digits may be too few, and the group is small enough to work with more.
bool eigenvalues_of_group(std::vector<Pair> a, std::size_t n, bool real, bool hermitian,
                          std::vector<Pair>& values) {
    if (n == 1) {
        values = a;
        return true;
    }
    balance(a, n);
    std::vector<double> sizes(n);         // of each row and its column
    for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < n; j++)
            sizes[i] = std::max({sizes[i], flt::abs(a[i * n + j]), flt::abs(a[j * n + i])});
    double size = *std::max_element(sizes.begin(), sizes.end());
    double least = *std::min_element(sizes.begin(), sizes.end()) / size;
    bool uneven = least < 1e-2;
    if (uneven && n <= MOST_WITH_MORE_DIGITS) return false;
    values.assign(n, 0);
    if (uneven) {                         // with the large rows first, the small ones keep their digits
        std::vector<std::size_t> order(n);
        for (std::size_t i = 0; i < n; i++) order[i] = i;
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t i, std::size_t j) { return sizes[i] > sizes[j]; });
        std::vector<Pair> sorted(n * n);
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t j = 0; j < n; j++) sorted[i * n + j] = a[order[i] * n + order[j]];
        a = std::move(sorted);
    }
    int e = 0;
    std::frexp(size, &e);
    for (Pair& z : a) z = {std::ldexp(z.real(), -e), std::ldexp(z.imag(), -e)};
    make_hessenberg(a, n);

    std::vector<double> cosines(n);
    std::vector<Pair> sines(n);
    std::size_t end = n;              // rows from end on are done
    for (int tries = 0; end;) {
        check_interrupt();
        std::size_t last = end - 1, start = last;
        for (; start; start--) {      // the block to work on starts after a 0
            double near = flt::abs(a[start * n + start]) + flt::abs(a[(start - 1) * n + start - 1]);
            double below = flt::abs(a[start * n + start - 1]);
            if (below > EPSILON * (near > 0 ? near : 1)) continue;
            if (!uneven || tries > 100) break;
            // Next to a much larger number that isn't enough: it must not change the smaller one either.
            const Pair &p = a[(start - 1) * n + start - 1], &s = a[start * n + start];
            double small = std::min(flt::abs(p), flt::abs(s));
            if (below * flt::abs(a[(start - 1) * n + start]) <= EPSILON * small * flt::abs(p - s)) break;
        }
        if (start == last) {
            values[last] = a[last * n + last];
            end--;
            tries = 0;
            continue;
        }
        if (++tries > 300) throw std::invalid_argument("the eigenvalues didn't settle");
        Pair p = a[(last - 1) * n + last - 1], q = a[(last - 1) * n + last];
        Pair r = a[last * n + last - 1], s = a[last * n + last];
        Pair half = (p - s) / 2.0, root = flt::sqrt(half * half + q * r);
        if (std::real(std::conj(half) * root) < 0) root = -root;
        Pair shift = half + root == Pair(0) ? s : s - q * r / (half + root);
        if (tries % 10 == 0) shift = s + flt::abs(r);   // break out of a cycle

        for (std::size_t i = start; i < end; i++) a[i * n + i] -= shift;
        for (std::size_t k = start; k < last; k++) {
            Pair *top = &a[k * n], *low = top + n, x = top[k], y = low[k];
            double length = flt::sqrt(std::norm(x) + std::norm(y)), size_x = flt::abs(x);
            double c = length > 0 ? size_x / length : 1;
            Pair w = length > 0 ? (size_x > 0 ? x / size_x : Pair(1)) * std::conj(y) / length : 0;
            cosines[k] = c;
            sines[k] = w;
            for (std::size_t j = k; j < end; j++) {
                Pair u = top[j], v = low[j];
                top[j] = c * u + times(w, v);
                low[j] = c * v - times(std::conj(w), u);
            }
        }
        for (std::size_t i = start; i < end; i++) {
            Pair* row = &a[i * n];
            for (std::size_t k = i ? std::max(start, i - 1) : start; k < last; k++) {
                Pair u = row[k], v = row[k + 1];
                row[k] = cosines[k] * u + times(std::conj(sines[k]), v);
                row[k + 1] = cosines[k] * v - times(sines[k], u);
            }
        }
        for (std::size_t i = start; i < end; i++) a[i * n + i] += shift;
    }
    if (real)                         // then they come in conjugate pairs
        for (Pair& z : values) {
            if (z.imag() <= 0) continue;
            auto gap = [&](const Pair& w) {
                return w.imag() < 0 ? flt::abs(std::conj(w) - z) : INFINITY;
            };
            Pair& w = *std::min_element(values.begin(), values.end(),
                [&](const Pair& u, const Pair& v) { return gap(u) < gap(v); });
            if (gap(w) < 1e-6) {
                z = (z + std::conj(w)) / 2.0;
                w = std::conj(z);
            }
        }
    // What is only rounding becomes 0. It is as large as the last digits of the matrix, whose size is
    // about 1 here, or of the eigenvalue itself if the rows have very different sizes.
    for (Pair& z : values) {
        double noise = 1e-15 * (double)n * (uneven ? std::max(least * least, flt::abs(z)) : 1);
        if (hermitian || std::fabs(z.imag()) <= noise) z.imag(0);
        if (std::fabs(z.real()) <= noise) z.real(0);
        z = {std::ldexp(z.real(), e), std::ldexp(z.imag(), e)};
    }
    return true;
}

}  // namespace

Floats::Floats(std::size_t rows_, std::size_t columns_, bool complex)
    : rows(rows_), columns(columns_), re(rows_ * columns_), im(complex ? rows_ * columns_ : 0) {}

Floats Floats::transpose(bool conjugate) const {
    Floats r(columns, rows, !is_real());
    for (std::size_t i = 0; i < rows; i++)
        for (std::size_t j = 0; j < columns; j++) {
            r.re[j * rows + i] = re[i * columns + j];
            if (!is_real()) r.im[j * rows + i] = conjugate ? -im[i * columns + j] : im[i * columns + j];
        }
    return r;
}

Floats Floats::scaled(Pair factor) const {
    Floats r(rows, columns, !is_real() || factor.imag() != 0);
    for (std::size_t i = 0; i < re.size(); i++) {
        if (r.is_real()) {
            r.re[i] = re[i] * factor.real();
        } else {
            Pair z = times(Pair(re[i], is_real() ? 0 : im[i]), factor);
            r.re[i] = z.real();
            r.im[i] = z.imag();
        }
    }
    return r;
}

Floats add(const Floats& a, const Floats& b, double sign) {
    Floats r = a;
    if (!b.is_real() && r.is_real()) r.make_complex();
    for (std::size_t i = 0; i < b.re.size(); i++) r.re[i] += sign * b.re[i];
    for (std::size_t i = 0; i < b.im.size(); i++) r.im[i] += sign * b.im[i];
    return r;
}

Floats multiply(const Floats& a, const Floats& b) {
    Floats r(a.rows, b.columns, !a.is_real() || !b.is_real());
    auto part = [&](std::vector<double>& out, const std::vector<double>& x,
                    const std::vector<double>& y, double sign) {
        if (!x.empty() && !y.empty()) add_product(out, x, y, a.rows, a.columns, b.columns, sign);
    };
    part(r.re, a.re, b.re, 1);
    part(r.re, a.im, b.im, -1);
    part(r.im, a.re, b.im, 1);
    part(r.im, a.im, b.re, 1);
    return r;
}

Floats solve(const Floats& a, const Floats& b) {
    return a.is_real() && b.is_real() ? solve_as<double>(a, b) : solve_as<Pair>(a, b);
}

Scaled determinant(const Floats& a) {
    return a.is_real() ? determinant_as<double>(a) : determinant_as<Pair>(a);
}

Eigenvalues eigenvalues(const Floats& matrix) {
    std::size_t n = matrix.rows;
    std::vector<Pair> a = numbers<Pair>(matrix), found;
    Eigenvalues result;
    bool hermitian = true;
    for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < n; j++) {
            double size = flt::abs(a[i * n + j]);
            if (!(size - size == 0)) throw std::invalid_argument("the matrix has infinite numbers in it");
            hermitian = hermitian && a[i * n + j] == std::conj(a[j * n + i]);
        }
    for (const auto& group : separate(a, n)) {
        std::size_t m = group.size();
        std::vector<Pair> part(m * m);
        for (std::size_t i = 0; i < m; i++)
            for (std::size_t j = 0; j < m; j++) part[i * m + j] = a[group[i] * n + group[j]];
        if (eigenvalues_of_group(std::move(part), m, matrix.is_real(), hermitian, found))
            result.values.insert(result.values.end(), found.begin(), found.end());
        else
            result.hard.push_back(group);
    }
    return result;
}

}  // namespace ash
