// Fluids: air that flows around things, waves on water, and splashing drops.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "simulate.hpp"
#include "simulate_clock.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

// ---------------------------------------------------------------------------
// Flow in cells
// ---------------------------------------------------------------------------

// The nine ways in which particles go in a step, how many do at rest, and the opposite ways.
constexpr int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}, CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
constexpr double W[9] = {4 / 9.0, 1 / 9.0, 1 / 9.0, 1 / 9.0, 1 / 9.0, 1 / 36.0, 1 / 36.0, 1 / 36.0, 1 / 36.0};
constexpr int BACK[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
constexpr double FASTEST = 0.35;                // in cells for each step
constexpr int MIRROR[9] = {0, 1, 4, 3, 2, 8, 7, 6, 5};      // at a floor

inline void rest(double density, double u, double v, double* out) {
    // The parts that go left, stay, and go right, times those that go down, stay and go up.
    const double across[3] = {(1 / 3.0 + u * u - u) / 2, 2 / 3.0 - u * u, (1 / 3.0 + u * u + u) / 2};
    const double up[3] = {(1 / 3.0 + v * v - v) / 2, 2 / 3.0 - v * v, (1 / 3.0 + v * v + v) / 2};
    for (int k = 0; k < 9; k++) out[k] = density * across[CX[k] + 1] * up[CY[k] + 1];
}

inline void moments(const double* f, double& density, double& u, double& v) {
    density = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    u = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / density;
    v = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / density;
}

// The flow of something across the side between b and c, for a speed towards c. a is before b, and d after c.
inline double carried(double speed, double a, double b, double c, double d) {
    const double from = speed > 0 ? b : c, before = speed > 0 ? b - a : c - d, after = speed > 0 ? c - b : b - c;
    const double slope = before * after > 0 ? 2 * before * after / (before + after) : 0;      // van Leer's
    return speed * (from + slope * (1 - std::abs(speed)) / 2);
}

}  // namespace

std::vector<double> flow_start(const std::vector<double>& u, const std::vector<double>& v) {
    std::vector<double> state(9 * u.size());
    for (std::size_t i = 0; i < u.size(); i++) rest(1, u[i], v[i], &state[9 * i]);
    return state;
}

std::vector<double> flow_field(const Flow& f, const std::vector<double>& state, int what) {
    const std::ptrdiff_t nx = f.columns, ny = f.rows, n = nx * ny;
    std::vector<double> u(n), v(n), out(n);
    for (std::ptrdiff_t i = 0; i < n; i++) {
        double density = NAN;
        if (f.solid[i] == 0) moments(&state[9 * i], density, u[i], v[i]);
        out[i] = density;
    }
    if (what == 1 || what == 2) {
        for (std::ptrdiff_t i = 0; i < n; i++) if (f.solid[i] == 0) out[i] = what == 1 ? u[i] : v[i];
    } else if (what == 3) {
        for (std::ptrdiff_t j = 0; j < ny; j++)
            for (std::ptrdiff_t c = 0; c < nx; c++) {
                const std::ptrdiff_t i = j * nx + c;
                if (f.solid[i] != 0) continue;
                const std::ptrdiff_t left = c > 0 ? i - 1 : i, right = c + 1 < nx ? i + 1 : i;
                const std::ptrdiff_t down = j > 0 ? i - nx : i, above = j + 1 < ny ? i + nx : i;
                out[i] = (v[right] - v[left]) / (double)std::max<std::ptrdiff_t>(1, right - left) -
                         (u[above] - u[down]) / (double)std::max<std::ptrdiff_t>(1, (above - down) / nx);
            }
    }
    return out;
}

double run_flow(Flow& f, std::vector<double>& state, double steps, double budget) {
    const std::ptrdiff_t nx = f.columns, ny = f.rows, n = nx * ny;
    std::vector<double> next(9 * n), u(n), v(n), smoke(state.begin() + 9 * n, state.end()), later(n);
    state.resize(9 * n);
    const double tau = 3 * f.viscosity + 0.5, eddies = 18 * std::sqrt(2.0) * f.turbulence * f.turbulence;
    std::vector<double> push_x(ny), push_y(ny);     // for each row
    // The cell where the smoke at (c, j) is, or i itself where nothing gets through.
    auto beside = [&](std::ptrdiff_t i, std::ptrdiff_t c, std::ptrdiff_t j) {
        if (c < 0 || c >= nx) { if (f.across != Flow::AROUND) return i; c = (c + nx) % nx; }
        if (j < 0 || j >= ny) { if (f.up != Flow::AROUND) return i; j = (j + ny) % ny; }
        const std::ptrdiff_t k = j * nx + c;
        return f.solid[k] != 0 ? i : k;
    };
    f.force_x = f.force_y = 0;
    double done = 0;
    const Run run{steps, 1, budget};
    Clock clock(run);
    const bool wind = f.across == Flow::OPEN;
    // Sound would run to and fro for long, so the flow gets back to normal softly near both ends.
    const double soft = std::max(3.0, (double)nx / 10);
    auto near_end = [&](std::ptrdiff_t cells) { const double a = 1 - (double)cells / soft; return a > 0 ? 0.2 * a * a : 0; };
    while (done < steps && (done == 0 || clock.step(1) > 0)) {
        in_parallel(ny, 40.0 * (double)n, [&](std::size_t row) {
            const std::ptrdiff_t j = (std::ptrdiff_t)row;
            push_x[j] = push_y[j] = 0;
            for (std::ptrdiff_t c = 0; c < nx; c++) {
                const std::ptrdiff_t i = j * nx + c;
                if (f.solid[i] != 0) continue;
                double g[9];
                for (int k = 0; k < 9; k++) {          // what comes in from the cells around it
                    std::ptrdiff_t from = c - CX[k], under = j - CY[k];
                    int way = k;
                    if (from < 0 || from >= nx) {
                        if (f.across == Flow::AROUND) from = (from + nx) % nx;
                        else { g[k] = state[9 * i + BACK[k]]; continue; }
                    }
                    if (under < 0 || under >= ny) {
                        if (f.up == Flow::AROUND) under = (under + ny) % ny;
                        else if (f.up == Flow::OPEN) under = j, way = MIRROR[k];
                        else { g[k] = state[9 * i + BACK[k]]; continue; }
                    }
                    const std::ptrdiff_t there = under * nx + from;
                    if (f.solid[there] != 0) {         // it bounces back, and pushes what is there
                        g[k] = state[9 * i + BACK[k]];
                        push_x[j] -= 2 * g[k] * CX[k], push_y[j] -= 2 * g[k] * CY[k];
                    } else g[k] = state[9 * there + way];
                }
                double density, a, b, now[9];
                moments(g, density, a, b);
                rest(density, a, b, now);
                double xx = 0, xy = 0, yy = 0;         // how far it is from rest
                for (int k = 1; k < 9; k++) {
                    const double more = g[k] - now[k];
                    xx += more * CX[k] * CX[k], xy += more * CX[k] * CY[k], yy += more * CY[k] * CY[k];
                }
                const double slow = eddies == 0 ? tau :
                    (tau + std::sqrt(tau * tau + eddies * std::sqrt(xx * xx + 2 * xy * xy + yy * yy) / density)) / 2;
                const double keep = 1 - 1 / slow;
                double fx = f.push_x, fy = f.push_y + f.lift * (smoke[i] - f.usual);
                const double fast = flt::hypot(a + fx, b + fy);
                if (fast > FASTEST) {                  // these cells can't show more
                    fx = (a + fx) * FASTEST / fast - a, fy = (b + fy) * FASTEST / fast - b;
                }
                rest(density, a + fx, b + fy, now);
                double* out = &next[9 * i];
                // Only what is needed for the viscosity stays, with the parts of third and fourth order that belong to it
                // (Malaspinas 2015). That keeps fast flows from breaking up.
                const double xxy = 2 * a * xy + b * xx, xyy = 2 * b * xy + a * yy, both = a * a * yy + b * b * xx + 4 * a * b * xy;
                for (int k = 0; k < 9; k++) {
                    const double hx = CX[k] * CX[k] - 1 / 3.0, hy = CY[k] * CY[k] - 1 / 3.0;
                    out[k] = now[k] + keep * W[k] * (4.5 * (hx * xx + 2 * CX[k] * CY[k] * xy + hy * yy) +
                                                     13.5 * (hx * CY[k] * xxy + hy * CX[k] * xyy) + 20.25 * hx * hy * both);
                }
                u[i] = a + fx / 2, v[i] = b + fy / 2;
                const double first = wind ? near_end(c) : 0, last = wind ? near_end(nx - 1 - c) : 0;
                if (first > 0) {
                    rest(1, f.wind, 0, g);
                    for (int k = 0; k < 9; k++) out[k] += first * (g[k] - out[k]);
                }
                if (last > 0) {
                    rest(1 - density, a, b, g);
                    for (int k = 0; k < 9; k++) out[k] += last * g[k];
                }
            }
            if (wind && nx > 2) {
                double density, a, b, one[9], two[9];
                if (f.solid[j * nx] == 0) {
                    density = 1;
                    if (f.solid[j * nx + 1] == 0) moments(&next[9 * (j * nx + 1)], density, a, b);
                    rest(density, f.wind, 0, &next[9 * (j * nx)]);
                    u[j * nx] = f.wind, v[j * nx] = 0;
                }
                const std::ptrdiff_t last = j * nx + nx - 1;
                if (f.solid[last] == 0 && f.solid[last - 1] == 0) {
                    moments(&next[9 * (last - 1)], density, a, b);
                    rest(density, a, b, one), rest(1, a, b, two);
                    for (int k = 0; k < 9; k++) next[9 * last + k] = next[9 * (last - 1) + k] - one[k] + two[k];
                    u[last] = a, v[last] = b;
                }
            }
        });
        state.swap(next);
        for (std::ptrdiff_t j = 0; j < ny; j++) f.force_x += push_x[j], f.force_y += push_y[j];
        in_parallel(ny, 15.0 * (double)n, [&](std::size_t row) {
            const std::ptrdiff_t j = (std::ptrdiff_t)row;
            for (std::ptrdiff_t c = 0; c < nx; c++) {
                const std::ptrdiff_t i = j * nx + c;
                if (f.solid[i] != 0) { later[i] = 0; continue; }
                if (f.keeps[i] == f.keeps[i]) { later[i] = f.keeps[i]; continue; }
                double change = 0;
                const double here = smoke[i];
                for (int way = 0; way < 4; way++) {
                    const int dx = way == 0 ? 1 : way == 1 ? -1 : 0, dy = way == 2 ? 1 : way == 3 ? -1 : 0;
                    const std::ptrdiff_t k = beside(i, c + dx, j + dy);
                    if (k == i) continue;              // a wall, or the wind leaves here
                    const double speed = dx ? dx * (u[i] + u[k]) / 2 : dy * (v[i] + v[k]) / 2;
                    const double before = smoke[beside(i, c - dx, j - dy)], after = smoke[beside(k, c + 2 * dx, j + 2 * dy)];
                    change -= carried(speed, before, here, smoke[k], after) - speed * here;
                    change += f.spread * (smoke[k] - here);
                }
                later[i] = (here + change) * (1 - f.fade);
            }
        });
        smoke.swap(later);
        done += 1, clock.took(1);
    }
    f.force_x /= std::max(done, 1.0), f.force_y /= std::max(done, 1.0);
    for (std::ptrdiff_t i = 0; i < 9 * n; i++)
        if (!std::isfinite(state[i]) && f.solid[i / 9] == 0) throw std::range_error("the flow got too fast for these cells");
    state.insert(state.end(), smoke.begin(), smoke.end());
    return done;
}

// ---------------------------------------------------------------------------
// Waves on water
// ---------------------------------------------------------------------------

namespace {

inline double least(double a, double b) { return a * b <= 0 ? 0 : std::abs(a) < std::abs(b) ? a : b; }

// What goes through a side between two states of depth, speed through it and speed along it, by Harten, Lax and van Leer.
inline void through(double g, double hl, double ul, double vl, double hr, double ur, double vr, double* out) {
    const double cl = std::sqrt(g * hl), cr = std::sqrt(g * hr);
    double slow = std::min(ul - cl, ur - cr), fast = std::max(ul + cl, ur + cr);
    if (hl <= 0) slow = ur - 2 * cr;             // the front runs over dry ground
    if (hr <= 0) fast = ul + 2 * cl;
    slow = std::min(slow, 0.0), fast = std::max(fast, 0.0);
    if (!(fast > slow)) { out[0] = out[1] = out[2] = 0; return; }
    const double a[3] = {hl * ul, hl * ul * ul + g * hl * hl / 2, 0}, b[3] = {hr * ur, hr * ur * ur + g * hr * hr / 2, 0};
    out[0] = (fast * a[0] - slow * b[0] + slow * fast * (hr - hl)) / (fast - slow);
    out[1] = (fast * a[1] - slow * b[1] + slow * fast * (hr * ur - hl * ul)) / (fast - slow);
    out[2] = out[0] * (out[0] > 0 ? vl : vr);
}

}  // namespace

double run_water(const Water& w, std::vector<double>& state, const Run& run) {
    const std::ptrdiff_t nx = w.columns, ny = w.rows, n = nx * ny;
    const double dry = 1e-9;
    std::vector<double> change(3 * n), first;
    // How fast everything changes: after Audusse and others (2004), so that a lake at rest stays at rest.
    auto rates = [&](const std::vector<double>& q) {
        std::fill(change.begin(), change.end(), 0.0);
        std::vector<double> speed[2] = {std::vector<double>(n), std::vector<double>(n)};
        for (std::ptrdiff_t i = 0; i < n; i++)
            if (q[i] > dry) speed[0][i] = q[n + i] / q[i], speed[1][i] = q[2 * n + i] / q[i];
        for (int d = 0; d < 2; d++) {
            const std::ptrdiff_t many = d ? ny : nx, lines = d ? nx : ny, step = d ? nx : 1, jump = d ? 1 : nx;
            const double size = d ? w.dy : w.dx;
            if (many < 2) continue;
            const std::vector<double>&u = speed[d], &v = speed[1 - d];
            in_parallel(lines, 60.0 * (double)n, [&](std::size_t line) {
                const std::ptrdiff_t start = (std::ptrdiff_t)line * jump;
                // At side k, between the cells k - 1 and k. Slopes only where it's wet on both sides.
                auto cell = [&](std::ptrdiff_t k) { return start + std::max<std::ptrdiff_t>(0, std::min(many - 1, k)) * step; };
                struct Side { double h, u, v, z; };
                auto edge = [&](std::ptrdiff_t k, double to) {
                    const std::ptrdiff_t i = cell(k), a = cell(k - 1), b = cell(k + 1);
                    double level = q[i] + w.ground[i], h = q[i], us = u[i], vs = v[i];
                    if (k > 0 && k < many - 1 && q[a] > dry && q[b] > dry && q[i] > dry) {
                        level += to * least(level - q[a] - w.ground[a], q[b] + w.ground[b] - level);
                        h = std::max(0.0, h + to * least(q[i] - q[a], q[b] - q[i]));
                        us += to * least(u[i] - u[a], u[b] - u[i]), vs += to * least(v[i] - v[a], v[b] - v[i]);
                    }
                    return Side{h, us, vs, level - h};
                };
                for (std::ptrdiff_t k = 0; k <= many; k++) {
                    Side l = edge(std::max<std::ptrdiff_t>(k - 1, 0), k > 0 ? 0.5 : -0.5);
                    Side r = edge(std::min(k, many - 1), k < many ? -0.5 : 0.5);
                    if (k == 0 && !w.open) l.u = -l.u;       // a wall is like a mirror
                    if (k == many && !w.open) r.u = -r.u;
                    const double high = std::max(l.z, r.z);
                    const double hl = std::max(0.0, l.h + l.z - high), hr = std::max(0.0, r.h + r.z - high);
                    double f[3];
                    through(w.gravity, hl, l.u, l.v, hr, r.u, r.v, f);
                    const double g = w.gravity / 2;
                    if (k > 0) {
                        const std::ptrdiff_t i = cell(k - 1);
                        change[i] -= f[0] / size;
                        change[(1 + d) * n + i] -= (f[1] + g * (l.h * l.h - hl * hl)) / size;
                        change[(2 - d) * n + i] -= f[2] / size;
                    }
                    if (k < many) {
                        const std::ptrdiff_t i = cell(k);
                        change[i] += f[0] / size;
                        change[(1 + d) * n + i] += (f[1] + g * (r.h * r.h - hr * hr)) / size;
                        change[(2 - d) * n + i] += f[2] / size;
                    }
                }
                for (std::ptrdiff_t k = 0; k < many; k++) {   // the ground inside of the cell pushes too
                    const Side l = edge(k, -0.5), r = edge(k, 0.5);
                    change[(1 + d) * n + cell(k)] += w.gravity / 2 * (l.h + r.h) * (l.z - r.z) / size;
                }
            });
        }
    };
    Clock clock(run);
    for (;;) {
        double quick = 1e-300;
        for (std::ptrdiff_t i = 0; i < n; i++) {
            if (!std::isfinite(state[i])) throw std::range_error("the water got too fast");
            if (state[i] <= dry) continue;
            const double c = std::sqrt(w.gravity * state[i]);
            quick = std::max(quick, (std::abs(state[n + i] / state[i]) + c) / w.dx + (ny > 1 ? (std::abs(state[2 * n + i] / state[i]) + c) / w.dy : 0));
        }
        const double h = clock.step(run.accuracy / quick);
        if (h == 0) break;
        auto tidy = [&](std::vector<double>& q) {
            for (std::ptrdiff_t i = 0; i < n; i++)
                if (!(q[i] > dry)) q[i] = std::max(q[i], 0.0), q[n + i] = q[2 * n + i] = 0;
        };
        first = state;
        rates(state);
        for (std::ptrdiff_t i = 0; i < 3 * n; i++) state[i] += h * change[i];
        tidy(state);
        rates(state);
        const double keep = flt::exp(-w.friction * h);
        for (std::ptrdiff_t i = 0; i < 3 * n; i++) state[i] = ((first[i] + state[i] + h * change[i]) / 2) * (i < n ? 1 : keep);
        tidy(state);
        clock.took(h);
    }
    return clock.done();
}

// ---------------------------------------------------------------------------
// Drops
// ---------------------------------------------------------------------------

namespace {

// For each drop, those that are closer than `reach`, in order.
class Neighbors {
public:
    void find(const std::vector<double>& x, std::size_t n, std::size_t D, double reach) {
        const std::size_t size = n | 1;
        start_.assign(size + 1, 0), order_.resize(n), key_.resize(n), near.resize(n);
        auto key = [&](const std::int64_t* c) {
            return (std::size_t)((std::uint64_t)(c[0] * 73856093) ^ (std::uint64_t)(c[1] * 19349663) ^ (std::uint64_t)(c[2] * 83492791)) % size;
        };
        auto cell = [&](std::size_t i, std::int64_t* c) {
            c[2] = 0;
            for (std::size_t d = 0; d < D; d++) c[d] = (std::int64_t)std::floor(x[i * D + d] / reach);
        };
        std::int64_t c[3];
        for (std::size_t i = 0; i < n; i++) cell(i, c), key_[i] = key(c), start_[key_[i] + 1]++;
        for (std::size_t k = 0; k < size; k++) start_[k + 1] += start_[k];
        fill_ = start_;
        for (std::size_t i = 0; i < n; i++) order_[fill_[key_[i]]++] = (std::uint32_t)i;
        in_parallel(n, 500.0 * (double)n, [&](std::size_t i) {
            std::int64_t mine[3];
            cell(i, mine);
            near[i].clear();
            std::size_t seen[27], many = 0;             // two cells may share a key
            for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int e = D == 3 ? -1 : 0; e <= (D == 3); e++) {
                const std::int64_t there[3] = {mine[0] + a, mine[1] + b, mine[2] + e};
                const std::size_t k = key(there);
                if (std::find(seen, seen + many, k) != seen + many) continue;
                seen[many++] = k;
                for (std::size_t m = start_[k]; m < start_[k + 1]; m++) {
                    const std::size_t j = order_[m];
                    double far = 0;
                    for (std::size_t d = 0; d < D; d++) { const double w = x[j * D + d] - x[i * D + d]; far += w * w; }
                    if (j != i && far < reach * reach) near[i].push_back((std::uint32_t)j);
                }
            }
            std::sort(near[i].begin(), near[i].end());
        });
    }
    std::vector<std::vector<std::uint32_t>> near;

private:
    std::vector<std::size_t> start_, fill_, key_;
    std::vector<std::uint32_t> order_;
};

// How crowded it is around a drop at the distance r, and how strongly that pushes. Both have no factors: only how they
// compare with drops at rest, in a grid of squares or cubes, counts.
inline double crowd(double r2) { const double a = 1 - r2; return a * a * a; }
inline double shove(double r) { return (1 - r) * (1 - r); }

}  // namespace

double run_splash(const Splash& s, std::vector<double>& state, const Run& run) {
    constexpr double REACH = 2.2;                       // in spacings
    constexpr int ROUNDS = 4, PARTS = 64;
    const std::size_t D = s.dimensions, n = state.size() / 2 / D;
    double* v = state.data() + n * D;
    const double reach = REACH * s.spacing;
    double full = 0, stiff = 0;
    // What a wall does at each distance from 0 to the reach: as if there were drops at rest behind it.
    double wall[PARTS + 2] = {}, wall_push[PARTS + 2] = {};
    for (int a = -3; a <= 3; a++) for (int b = -3; b <= 3; b++) for (int c = D == 3 ? -3 : 0; c <= (D == 3 ? 3 : 0); c++) {
        const double flat = b * b + c * c, r2 = (a * a + flat) / (REACH * REACH);
        if (r2 < 1) full += crowd(r2), stiff += r2 > 0 ? shove(std::sqrt(r2)) * shove(std::sqrt(r2)) : 0;
        for (int k = 0; k <= PARTS && a >= 0; k++) {
            const double away = (double)k / PARTS * REACH + a + 0.5, far = std::sqrt(away * away + flat) / REACH;
            if (far < 1) wall[k] += crowd(far * far), wall_push[k] += shove(far) * away / (far * REACH);
        }
    }
    std::vector<double> x(n * D), push(n), way(n * D), move(n * D), smooth;
    Neighbors all;
    Clock clock(run);
    while (double h = clock.step(run.accuracy)) {
        auto inside = [&](std::size_t i) {
            const double low = s.box[2 * (i % D)] + s.spacing / 4, high = s.box[2 * (i % D) + 1] - s.spacing / 4;
            x[i] = std::max(low, std::min(high, x[i]));
        };
        for (std::size_t i = 0; i < n * D; i++) {
            if (!std::isfinite(state[i])) throw std::range_error("a drop got infinitely far away");
            v[i] += h * s.gravity[i % D], x[i] = state[i] + h * v[i];
            inside(i);
        }
        all.find(x, n, D, reach);
        const double cost = 150.0 * (double)n * (D == 3 ? 3 : 1);
        for (int round = 0; round < ROUNDS; round++) {
            in_parallel(n, cost, [&](std::size_t i) {
                double density = 1, hard = 0, sum[3] = {0, 0, 0}, walls[3] = {0, 0, 0};
                for (std::uint32_t j : all.near[i]) {
                    double far = 0, to[3];
                    for (std::size_t d = 0; d < D; d++) to[d] = x[j * D + d] - x[i * D + d], far += to[d] * to[d];
                    if (far >= reach * reach || far == 0) continue;
                    const double r = std::sqrt(far) / reach, b = shove(r);
                    density += crowd(r * r), hard += b * b;
                    for (std::size_t d = 0; d < D; d++) sum[d] += b * to[d] / (r * reach);
                }
                for (std::size_t k = 0; k < 2 * D; k++) {
                    const double away = (k % 2 ? s.box[k] - x[i * D + k / 2] : x[i * D + k / 2] - s.box[k]) / reach * PARTS;
                    if (!(away < PARTS)) continue;
                    const int m = (int)std::max(away, 0.0);
                    const double part = std::max(away, 0.0) - m;
                    density += wall[m] + part * (wall[m + 1] - wall[m]);
                    walls[k / 2] += (k % 2 ? 1 : -1) * (wall_push[m] + part * (wall_push[m + 1] - wall_push[m]));
                }
                for (std::size_t d = 0; d < D; d++) sum[d] += walls[d], hard += sum[d] * sum[d], way[i * D + d] = walls[d];
                push[i] = std::max(0.0, density / full - 1) / (hard + 0.1 * stiff);     // only against being too close
            });
            in_parallel(n, cost, [&](std::size_t i) {
                double sum[3] = {0, 0, 0};
                for (std::size_t d = 0; d < D; d++) sum[d] = push[i] * way[i * D + d];
                for (std::uint32_t j : all.near[i]) {
                    if (push[i] + push[j] == 0) continue;
                    double far = 0, to[3];
                    for (std::size_t d = 0; d < D; d++) to[d] = x[j * D + d] - x[i * D + d], far += to[d] * to[d];
                    if (far >= reach * reach || far == 0) continue;
                    const double r = std::sqrt(far) / reach, g = (push[i] + push[j]) * shove(r) / (r * reach);
                    for (std::size_t d = 0; d < D; d++) sum[d] += g * to[d];
                }
                for (std::size_t d = 0; d < D; d++) move[i * D + d] = sum[d] * full * reach / 6;
            });
            const double most = 0.3 * s.spacing;
            for (std::size_t i = 0; i < n * D; i++) x[i] -= std::max(-most, std::min(most, move[i])), inside(i);
        }
        for (std::size_t i = 0; i < n * D; i++) v[i] = (x[i] - state[i]) / h, state[i] = x[i];
        if (s.stickiness > 0) {
            smooth.resize(n * D);
            const double part = 1 - flt::exp(-s.stickiness * h);
            in_parallel(n, cost, [&](std::size_t i) {
                double sum[3] = {0, 0, 0};
                for (std::uint32_t j : all.near[i]) {
                    double far = 0;
                    for (std::size_t d = 0; d < D; d++) { const double w = x[j * D + d] - x[i * D + d]; far += w * w; }
                    if (far >= reach * reach) continue;
                    const double a = part * crowd(far / (reach * reach)) / full;
                    for (std::size_t d = 0; d < D; d++) sum[d] += a * (v[j * D + d] - v[i * D + d]);
                }
                for (std::size_t d = 0; d < D; d++) smooth[i * D + d] = sum[d];
            });
            for (std::size_t i = 0; i < n * D; i++) v[i] += smooth[i];
        }
        clock.took(h);
    }
    return clock.done();
}

}  // namespace ash
