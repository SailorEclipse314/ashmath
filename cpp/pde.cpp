#include "pde.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

using Values = std::vector<double>;

// The weights that give the k-th derivative at `at` from values at 0, 1, ..., n - 1 (Fornberg).
Values weights(double at, std::size_t n, std::size_t k) {
    std::vector<Values> c(n, Values(k + 1));
    c[0][0] = 1;
    double c1 = 1, c4 = -at;
    for (std::size_t i = 1; i < n; i++) {
        double c2 = 1, c5 = c4;
        c4 = (double)i - at;
        for (std::size_t j = 0; j < i; j++) {
            double c3 = (double)i - (double)j;
            c2 *= c3;
            if (j + 1 == i)
                for (std::size_t d = std::min(i, k) + 1; d-- > 0;)
                    c[i][d] = c1 * ((d ? (double)d * c[i - 1][d - 1] : 0) - c5 * c[i - 1][d]) / c2;
            for (std::size_t d = std::min(i, k) + 1; d-- > 0;)
                c[j][d] = (c4 * c[j][d] - (d ? (double)d * c[j][d - 1] : 0)) / c3;
        }
        c1 = c2;
    }
    Values r(n);
    for (std::size_t i = 0; i < n; i++) r[i] = c[i][k];
    return r;
}

// One derivative along one axis: for each place on it, which others count and how much.
struct Difference {
    std::vector<std::vector<std::pair<std::size_t, double>>> rows;

    Difference(std::size_t places, double step, std::size_t k, bool around) {
        std::size_t width = k + 1 + k % 2, half = width / 2;      // second order in the middle
        if (places < width + 2) throw std::invalid_argument("the grid is too small");
        double size = flt::pow(step, -(double)k);
        Values middle = weights((double)half, width, k);
        for (std::size_t i = 0; i < places; i++) {
            rows.emplace_back();
            auto add = [&](std::size_t place, double w) {
                if (w != 0) rows.back().push_back({place, w * size});
            };
            if (around || (i >= half && i + half < places)) {
                for (std::size_t j = 0; j < width; j++)
                    add((i + places + j - half) % places, middle[j]);
            } else {
                std::size_t wide = k + 2, first = i < half ? 0 : places - wide;
                Values w = weights((double)i - (double)first, wide, k);
                for (std::size_t j = 0; j < wide; j++) add(first + j, w[j]);
            }
        }
    }
};

struct Grid {
    const Equation& e;
    std::array<std::size_t, 2> places{1, 1};         // without the last if it's the first again
    std::array<double, 2> step{1, 1};
    std::size_t count = 1;
    Values where;                                    // the coordinates of each place
    std::vector<std::vector<Difference>> parts;      // for each derivative, along x and then y
    std::vector<std::array<int, 2>> which;           // which of the parts, or -1
    Difference out_x, out_y;                         // first derivatives, for the sides
    struct Edge {
        std::size_t place, side;
    };
    std::vector<Edge> edges;                         // where a condition holds

    static std::size_t places_of(const Equation& e, std::size_t d) {
        if (d >= e.dimensions) return 1;
        return e.cells[d] + (e.sides[2 * d].kind == Side::around ? 0 : 1);
    }
    static double step_of(const Equation& e, std::size_t d) {
        return d < e.dimensions ? (e.high[d] - e.low[d]) / (double)e.cells[d] : 1;
    }

    explicit Grid(const Equation& given)
        : e(given), places{places_of(given, 0), places_of(given, 1)},
          step{step_of(given, 0), step_of(given, 1)}, count(places[0] * places[1]),
          out_x(places[0], step[0], 1, given.sides[0].kind == Side::around),
          out_y(std::max<std::size_t>(places[1], 8), step[1], 1, given.sides[2].kind == Side::around) {
        for (std::size_t k = 0; k < count; k++) {
            where.push_back(e.low[0] + step[0] * (double)(k % places[0]));
            if (e.dimensions == 2) where.push_back(e.low[1] + step[1] * (double)(k / places[0]));
        }
        for (const auto& orders : e.derivatives) {
            parts.emplace_back();
            which.push_back({-1, -1});
            for (std::size_t d = 0; d < e.dimensions; d++)
                if (orders[d] > 0) {
                    which.back()[d] = (int)parts.back().size();
                    parts.back().emplace_back(places[d], step[d], (std::size_t)orders[d],
                                              e.sides[2 * d].kind == Side::around);
                }
        }
        // The corners go to the sides of x.
        for (std::size_t d = e.dimensions; d-- > 0;)
            for (std::size_t end = 0; end < 2; end++) {
                std::size_t side = 2 * d + end;
                if (e.sides[side].kind != Side::given) continue;
                std::size_t stride = d ? places[0] : 1, others = places[1 - d];
                for (std::size_t j = 0; j < others; j++) {
                    std::size_t place = (end ? places[d] - 1 : 0) * stride + j * (d ? 1 : places[0]);
                    edges.erase(std::remove_if(edges.begin(), edges.end(),
                                               [&](const Edge& old) { return old.place == place; }),
                                edges.end());
                    edges.push_back({place, side});
                }
            }
        // First those with only u in them, because the others may need their values.
        std::stable_sort(edges.begin(), edges.end(), [&](const Edge& p, const Edge& q) {
            return (e.sides[p.side].b == 0) > (e.sides[q.side].b == 0);
        });
    }

    // Calls f(place, weight) for all places that count for the derivative along d at `place`.
    template <class F>
    void along(const Difference& part, std::size_t d, std::size_t place, F f) const {
        std::size_t stride = d ? places[0] : 1, i = place / stride % places[d];
        for (auto [j, w] : part.rows[i]) f(place - i * stride + j * stride, w);
    }

    const Difference& outward(std::size_t d) const { return d ? out_y : out_x; }

    // The numbers that g needs at the edges.
    Values at_edges(const std::vector<Edge>& some, double time) const {
        Values in;
        for (const Edge& edge : some) {
            if (e.order) in.push_back(time);
            for (std::size_t d = 0; d < e.dimensions; d++)
                in.push_back(where[edge.place * e.dimensions + d]);
        }
        return in;
    }

    // g at each edge.
    Values given(double time) const {
        Values r(edges.size());
        for (std::size_t side = 0; side < 4; side++) {
            std::vector<Edge> some;
            std::vector<std::size_t> to;
            for (std::size_t k = 0; k < edges.size(); k++)
                if (edges[k].side == side) some.push_back(edges[k]), to.push_back(k);
            if (some.empty()) continue;
            Values in = at_edges(some, time), out(some.size());
            e.sides[side].g(some.size(), in.data(), out.data());
            for (std::size_t k = 0; k < some.size(); k++) r[to[k]] = out[k];
        }
        return r;
    }

    // Sets u at the edges to what the conditions say.
    void hold(double time, double* u) const {
        if (edges.empty()) return;
        Values g = given(time);
        for (std::size_t k = 0; k < edges.size(); k++) {
            const Side& side = e.sides[edges[k].side];
            std::size_t d = edges[k].side / 2, place = edges[k].place;
            double own = side.a, rest = 0, sign = edges[k].side % 2 ? side.b : -side.b;
            if (side.b != 0)
                along(outward(d), d, place, [&](std::size_t other, double w) {
                    if (other == place) own += sign * w;
                    else rest += sign * w * u[other];
                });
            u[place] = (g[k] - rest) / own;
        }
    }

    // What f gets at each place.
    Values inputs(double time, const double* u) const {
        std::size_t n = e.dimensions, before = (e.order ? 1 : 0) + n + 1,
                    width = before + e.derivatives.size();
        Values in(count * width);
        for (std::size_t k = 0; k < count; k++) {
            double* to = &in[k * width];
            if (e.order) *to++ = time;
            for (std::size_t d = 0; d < n; d++) *to++ = where[k * n + d];
            *to = u[k];
        }
        in_parallel(e.derivatives.size(), 8.0 * (double)(count * e.derivatives.size()),
                    [&](std::size_t p) {
            Values one(u, u + count), next(count);
            for (std::size_t d = 0; d < n; d++) {
                if (which[p][d] < 0) continue;
                const Difference& part = parts[p][(std::size_t)which[p][d]];
                std::size_t stride = d ? places[0] : 1;
                for (std::size_t k = 0; k < count; k++) {
                    std::size_t i = k / stride % places[d], base = k - i * stride;
                    double sum = 0;
                    for (const auto& [j, w] : part.rows[i]) sum += w * one[base + j * stride];
                    next[k] = sum;
                }
                std::swap(one, next);
            }
            for (std::size_t k = 0; k < count; k++) in[k * width + before + p] = one[k];
        });
        return in;
    }

    // f at every place. Outside the domain's inside it doesn't matter.
    void work_out(double time, const double* u, double* out) const {
        Values in = inputs(time, u);
        e.f(count, in.data(), out);
    }
};

bool is_finite(const Values& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

// The state in time: u, and then u_t if order is 2.
struct Motion {
    const Grid& grid;
    std::size_t count, size;
    double work = 0;           // how many places have been worked out

    explicit Motion(const Grid& g) : grid(g), count(g.count), size(g.count * g.e.order) {}

    void hold(double time, Values& y) const { grid.hold(time, y.data()); }

    // y must fulfil the conditions at the sides already.
    Values speed(double time, const Values& y) {
        Values r(size);
        double* last = &r[size - count];
        grid.work_out(time, y.data(), last);
        if (size > count) std::copy(y.begin() + (long)count, y.end(), r.begin());
        for (const Grid::Edge& edge : grid.edges)
            for (std::size_t k = edge.place; k < size; k += count) r[k] = 0;
        work += (double)count;
        return r;
    }
};

// The size of an error, where 1 is as much as is allowed. It's measured against the largest value
// so far, in most for u and u_t, because what is much smaller can't be seen in the plot.
double error_of(const Values& off, const Values& next, double accuracy, std::size_t count,
                Values& most) {
    double sum = 0;
    for (std::size_t part = 0; part < most.size(); part++) {
        double now = most[part];
        for (std::size_t k = part * count; k < (part + 1) * count; k++)
            now = std::max(now, std::fabs(next[k]));
        for (std::size_t k = part * count; k < (part + 1) * count; k++) {
            double one = off[k] / (accuracy * now);
            sum += one * one;
        }
    }
    return std::sqrt(sum / (double)next.size());
}

// The Runge-Kutta-Chebyshev method (Sommeijer, Shampine and Verwer): many cheap stages for
// long steps, where ordinary methods need tiny ones because u spreads out.
bool chebyshev_step(Motion& m, double t, double h, double stiff, const Values& y, const Values& f0,
                    Values& next, Values& off) {
    std::size_t s = 1 + (std::size_t)std::ceil(std::sqrt(1.54 * h * stiff + 1));
    s = std::max<std::size_t>(s, 2);
    double w0 = 1 + 2.0 / 13 / ((double)s * (double)s);
    // T, T' and T'' at w0 for two orders, by their recurrences.
    Values T(s + 1), D(s + 1), DD(s + 1), b(s + 1);
    T[0] = 1, T[1] = w0, D[1] = 1;
    for (std::size_t j = 2; j <= s; j++) {
        T[j] = 2 * w0 * T[j - 1] - T[j - 2];
        D[j] = 2 * w0 * D[j - 1] - D[j - 2] + 2 * T[j - 1];
        DD[j] = 2 * w0 * DD[j - 1] - DD[j - 2] + 4 * D[j - 1];
        b[j] = DD[j] / (D[j] * D[j]);
    }
    b[0] = b[1] = b[2];
    double w1 = D[s] / DD[s];
    auto c = [&](std::size_t j) { return j == 1 ? w1 * DD[2] / D[2] / D[2] : w1 * DD[j] / D[j]; };
    Values before = y, now = y;
    for (std::size_t k = 0; k < y.size(); k++) now[k] += b[1] * w1 * h * f0[k];
    m.hold(t + c(1) * h, now);
    for (std::size_t j = 2; j <= s; j++) {
        double mu = 2 * b[j] * w0 / b[j - 1], nu = -b[j] / b[j - 2], much = 2 * b[j] * w1 / b[j - 1],
               less = -(1 - b[j - 1] * T[j - 1]) * much;
        Values f = m.speed(t + c(j - 1) * h, now);
        for (std::size_t k = 0; k < y.size(); k++) {
            double v = (1 - mu - nu) * y[k] + mu * now[k] + nu * before[k] + much * h * f[k] +
                       less * h * f0[k];
            before[k] = now[k];
            now[k] = v;
        }
        m.hold(t + c(j) * h, now);
    }
    if (!is_finite(now)) return false;
    Values f1 = m.speed(t + h, now);
    off.resize(y.size());
    for (std::size_t k = 0; k < y.size(); k++)
        off[k] = 0.8 * (y[k] - now[k]) + 0.4 * h * (f0[k] + f1[k]);
    for (const Grid::Edge& edge : m.grid.edges) off[edge.place] = 0;
    next = std::move(now);
    return true;
}

// The Bogacki-Shampine method of order 3, for waves and other motion.
bool wave_step(Motion& m, double t, double h, const Values& y, const Values& f0, Values& next,
               Values& off) {
    using Part = std::pair<const Values*, double>;
    auto stage = [&](double part, const std::vector<Part>& sum) {
        Values r = y;
        for (auto [f, w] : sum)
            for (std::size_t k = 0; k < r.size(); k++) r[k] += h * w * (*f)[k];
        m.hold(t + part * h, r);
        return r;
    };
    Values f1 = m.speed(t + h / 2, stage(0.5, {Part(&f0, 0.5)}));
    Values f2 = m.speed(t + 0.75 * h, stage(0.75, {Part(&f1, 0.75)}));
    next = stage(1, {Part(&f0, 2.0 / 9), Part(&f1, 1.0 / 3), Part(&f2, 4.0 / 9)});
    if (!is_finite(next)) return false;
    Values f3 = m.speed(t + h, next);
    off.resize(y.size());
    for (std::size_t k = 0; k < y.size(); k++)
        off[k] = h * (-5.0 / 72 * f0[k] + f1[k] / 12 + f2[k] / 9 - f3[k] / 8);
    for (const Grid::Edge& edge : m.grid.edges) off[edge.place] = 0;
    return true;
}

// The size of the largest eigenvalue of the speed's slopes: how stiff it is.
double stiffness(Motion& m, double t, const Values& y, const Values& f0, Values& way) {
    double size = 0;
    for (double v : y) size = std::max(size, std::fabs(v));
    double small = 1e-6 * std::max(size, 1e-3), found = 0;
    if (way.empty()) {
        way.resize(y.size());
        for (std::size_t k = 0; k < y.size(); k++)       // rough, so that it has the fastest parts
            way[k] = ((k * 7919) % 13 < 6 ? 1.0 : -1.0) * (1 + (double)(k % 5) / 7);
    }
    for (int round = 0; round < 60; round++) {
        double most = 0;
        for (double v : way) most = std::max(most, std::fabs(v));
        if (!(most > 0)) return 0;
        Values moved = y;
        for (std::size_t k = 0; k < y.size(); k++) moved[k] += way[k] / most * small;
        m.hold(t, moved);
        Values f = m.speed(t, moved);
        if (!is_finite(f)) break;
        double square = 0, before = 0;
        for (std::size_t k = 0; k < y.size(); k++) {
            double v = moved[k] - y[k];
            before += v * v;
            way[k] = (f[k] - f0[k]);
            square += way[k] * way[k];
        }
        double now = std::sqrt(square / std::max(before, 1e-300));
        bool done = round > 3 && std::fabs(now - found) < 0.01 * now;
        found = std::max(now, 0.0);
        if (done) break;
    }
    return found * 1.2;
}

Frames move(const Grid& grid, const std::vector<double>& times, double accuracy, double most_work) {
    const Equation& e = grid.e;
    Motion m(grid);
    Values y(m.size);
    for (std::size_t part = 0; part < e.order; part++)
        e.start[part](grid.count, grid.where.data(), &y[part * grid.count]);
    bool spreads = false;
    if (e.order == 1)
        for (const auto& d : e.derivatives) spreads = spreads || (d[0] + d[1] > 0 && (d[0] + d[1]) % 2 == 0);
    Frames r;
    double t = times[0], h = 0;
    auto keep = [&] {
        r.values.insert(r.values.end(), y.begin(), y.begin() + (long)grid.count);
        r.count++;
    };
    keep();                              // as it was given, also where the sides say something else
    m.hold(t, y);
    Values f0 = m.speed(t, y), next, off, way;
    if (!is_finite(f0)) return r;
    double stiff = 0;
    Values most(e.order, 1e-30);
    auto grow = [&] {
        for (std::size_t k = 0; k < y.size(); k++)
            most[k / grid.count] = std::max(most[k / grid.count], std::fabs(y[k]));
    };
    grow();
    std::size_t steps = 0;
    double end = times.back();
    for (std::size_t frame = 1; frame < times.size(); frame++) {
        while (t < times[frame]) {
            check_interrupt();
            if (m.work > most_work) {
                r.tired = true;
                return r;
            }
            if (steps++ % 20 == 0) {
                stiff = spreads || !h ? stiffness(m, t, y, f0, way) : stiff;
                if (!(stiff < 1e15)) return r;                // it blows up
                if (h == 0) h = std::min(end - t, 0.1 / std::max(stiff, 1e-9));
            }
            double left = times[frame] - t;
            bool last = h >= left * (1 - 1e-9);
            double step = last ? left : std::min(h, left / 2 > h / 2 ? h : left);
            if (spreads && step * stiff > 40000) step = 40000 / stiff, last = false;
            bool fine = spreads ? chebyshev_step(m, t, step, stiff, y, f0, next, off)
                                : wave_step(m, t, step, y, f0, next, off);
            double error = fine ? error_of(off, next, accuracy, grid.count, most) : 1e9;
            double factor = std::max(0.1, std::min(5.0, 0.8 * flt::pow(std::max(error, 1e-10), -1.0 / 3)));
            if (error <= 1) {
                t = last ? times[frame] : t + step;
                y = next;
                grow();
                f0 = m.speed(t, y);
                h = last ? std::max(h, step * factor) : step * factor;
                if (!is_finite(f0)) return r;
            } else {
                h = step * factor;
                if (h < 1e-13 * std::max(std::fabs(t), end - times[0])) return r;   // it blows up
            }
        }
        keep();
    }
    return r;
}

// Solves a banded system in place: row i has the columns i - band to i + 2*band.
bool solve_band(std::vector<double>& a, Values& b, std::size_t band) {
    std::size_t n = b.size(), width = 3 * band + 1;
    auto at = [&](std::size_t i, std::size_t j) -> double& { return a[i * width + (j + band - i)]; };
    for (std::size_t k = 0; k < n; k++) {
        if (k % 64 == 0) check_interrupt();
        std::size_t below = std::min(n, k + band + 1), right = std::min(n, k + 2 * band + 1), best = k;
        for (std::size_t i = k + 1; i < below; i++)
            if (std::fabs(at(i, k)) > std::fabs(at(best, k))) best = i;
        if (!(std::fabs(at(best, k)) > 1e-300)) return false;
        if (best != k) {
            for (std::size_t j = k; j < right; j++) std::swap(at(k, j), at(best, j));
            std::swap(b[k], b[best]);
        }
        in_parallel(below - k - 1, 0.5 * (double)((below - k) * (right - k)), [&](std::size_t p) {
            std::size_t i = k + 1 + p;
            double m = at(i, k) / at(k, k);
            if (m == 0) return;
            double *to = &at(i, k), *from = &at(k, k);
            for (std::size_t j = 0; j < right - k; j++) to[j] -= m * from[j];
            b[i] -= m * b[k];
        });
    }
    for (std::size_t k = n; k-- > 0;) {
        for (std::size_t j = k + 1; j < std::min(n, k + 2 * band + 1); j++) b[k] -= at(k, j) * b[j];
        b[k] /= at(k, k);
    }
    return true;
}

// f = 0 everywhere, by Newton's method.
Frames rest(const Grid& grid) {
    const Equation& e = grid.e;
    std::size_t n = grid.count, kinds = e.derivatives.size() + 1, before = e.dimensions;
    std::vector<long> edge(n, -1);
    for (std::size_t k = 0; k < grid.edges.size(); k++) edge[grid.edges[k].place] = (long)k;
    Values u(n), g = grid.given(0);
    Frames r;
    double last = std::numeric_limits<double>::infinity();
    for (int round = 0; round < 30; round++) {
        Values in = grid.inputs(0, u.data()), value(n);
        std::size_t width = before + kinds;
        e.f(n, in.data(), value.data());
        std::vector<Values> slopes;
        for (std::size_t p = 0; p < kinds; p++) {
            Values up = in, down = in, high(n), low(n);
            Values small(n);
            for (std::size_t k = 0; k < n; k++) {
                double& v = in[k * width + before + p];
                small[k] = 1e-5 * std::max(1.0, std::fabs(v));
                up[k * width + before + p] += small[k];
                down[k * width + before + p] -= small[k];
            }
            e.f(n, up.data(), high.data());
            e.f(n, down.data(), low.data());
            for (std::size_t k = 0; k < n; k++) high[k] = (high[k] - low[k]) / (2 * small[k]);
            slopes.push_back(std::move(high));
        }
        std::vector<std::vector<std::pair<std::size_t, double>>> rows(n);
        Values right(n);
        std::size_t band = 1;
        for (std::size_t k = 0; k < n; k++) {
            auto add = [&](std::size_t column, double w) {
                if (w == 0) return;
                rows[k].push_back({column, w});
                band = std::max(band, column > k ? column - k : k - column);
            };
            if (edge[k] >= 0) {
                const Side& side = e.sides[grid.edges[(std::size_t)edge[k]].side];
                std::size_t which = grid.edges[(std::size_t)edge[k]].side, d = which / 2;
                double sum = side.a * u[k];
                add(k, side.a);
                if (side.b != 0)
                    grid.along(grid.outward(d), d, k, [&](std::size_t other, double w) {
                        w *= which % 2 ? side.b : -side.b;
                        sum += w * u[other];
                        add(other, w);
                    });
                right[k] = g[(std::size_t)edge[k]] - sum;
                continue;
            }
            right[k] = -value[k];
            add(k, slopes[0][k]);
            for (std::size_t p = 1; p < kinds; p++) {
                const auto& which = grid.which[p - 1];
                double slope = slopes[p][k];
                if (which[0] >= 0 && which[1] >= 0)
                    grid.along(grid.parts[p - 1][1], 1, k, [&](std::size_t middle, double v) {
                        grid.along(grid.parts[p - 1][0], 0, middle,
                                   [&](std::size_t other, double w) { add(other, slope * v * w); });
                    });
                else
                    for (std::size_t d = 0; d < 2; d++)
                        if (which[d] >= 0)
                            grid.along(grid.parts[p - 1][0], d, k,
                                       [&](std::size_t other, double w) { add(other, slope * w); });
            }
        }
        if ((double)n * (double)band > 5e7) throw std::invalid_argument("the grid is too fine");
        std::vector<double> matrix(n * (3 * band + 1));
        for (std::size_t k = 0; k < n; k++)
            for (auto [column, w] : rows[k]) matrix[k * (3 * band + 1) + (column + band - k)] += w;
        if (!is_finite(right) || !solve_band(matrix, right, band) || !is_finite(right)) return r;
        double change = 0, size = 1e-300;
        for (std::size_t k = 0; k < n; k++) {
            u[k] += right[k];
            change = std::max(change, std::fabs(right[k]));
            size = std::max(size, std::fabs(u[k]));
        }
        if (change <= 1e-8 * size || (change >= last && change < 1e-5 * size)) {
            r.values = u;
            r.count = 1;
            return r;
        }
        last = change;
    }
    return r;
}

}  // namespace

Frames solve_equation(const Equation& e, const std::vector<double>& times, double accuracy,
                      double most_work) {
    if (e.dimensions < 1 || e.dimensions > 2 || e.order > 2 || (e.order && times.empty()) ||
        e.start.size() < e.order)
        throw std::invalid_argument("wrong equation");
    Grid grid(e);
    Frames r = e.order ? move(grid, times, accuracy, most_work) : rest(grid);
    // The last place again, where the two sides are the same.
    std::array<std::size_t, 2> full{e.cells[0] + 1, e.dimensions == 2 ? e.cells[1] + 1 : 1};
    Frames whole = r;
    whole.values.clear();
    for (std::size_t frame = 0; frame < r.count; frame++)
        for (std::size_t j = 0; j < full[1]; j++)
            for (std::size_t i = 0; i < full[0]; i++)
                whole.values.push_back(r.values[frame * grid.count + j % grid.places[1] * grid.places[0] +
                                                i % grid.places[0]]);
    return whole;
}

}  // namespace ash
