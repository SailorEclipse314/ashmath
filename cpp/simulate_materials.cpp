// Solids that bend and crack, cloth, and atoms.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "simulate.hpp"
#include "simulate_clock.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

using Pairs = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

// All pairs that are closer than `reach`, in order.
void close_pairs(const double* x, std::size_t n, std::size_t dims, double reach, Pairs& found) {
    found.clear();
    if (n == 0) return;
    double low[3] = {0, 0, 0}, size[3] = {reach, reach, reach};
    std::size_t many[3] = {1, 1, 1};
    for (std::size_t d = 0; d < dims; d++) {
        double high = low[d] = x[d];
        for (std::size_t i = 1; i < n; i++) low[d] = std::min(low[d], x[i * dims + d]), high = std::max(high, x[i * dims + d]);
        const double most = dims == 2 ? 1000 : 100;           // not too many cells when something flew far away
        many[d] = (std::size_t)std::max(1.0, std::min(most, std::floor((high - low[d]) / reach) + 1));
        size[d] = std::max(reach, (high - low[d]) / (double)many[d] * (1 + 1e-12));
    }
    std::vector<std::uint32_t> start(many[0] * many[1] * many[2] + 1, 0), order(n), cell(n);
    for (std::size_t i = 0; i < n; i++) {
        std::size_t c = 0;
        for (std::size_t d = dims; d-- > 0;) c = c * many[d] + std::min(many[d] - 1, (std::size_t)((x[i * dims + d] - low[d]) / size[d]));
        cell[i] = (std::uint32_t)c, start[c + 1]++;
    }
    for (std::size_t c = 1; c < start.size(); c++) start[c] += start[c - 1];
    std::vector<std::uint32_t> next(start.begin(), start.end() - 1);
    for (std::size_t i = 0; i < n; i++) order[next[cell[i]]++] = (std::uint32_t)i;
    for (std::size_t i = 0; i < n; i++) {
        const std::size_t before = found.size(), cx = cell[i] % many[0], cy = cell[i] / many[0] % many[1], cz = cell[i] / many[0] / many[1];
        for (std::size_t z = cz ? cz - 1 : 0; z <= std::min(cz + 1, many[2] - 1); z++)
            for (std::size_t y = cy ? cy - 1 : 0; y <= std::min(cy + 1, many[1] - 1); y++)
                for (std::size_t c = cx ? cx - 1 : 0; c <= std::min(cx + 1, many[0] - 1); c++) {
                    const std::size_t k = (z * many[1] + y) * many[0] + c;
                    for (std::uint32_t m = start[k]; m < start[k + 1]; m++) {
                        const std::uint32_t j = order[m];
                        if (j <= i) continue;
                        double far = 0;
                        for (std::size_t d = 0; d < dims; d++) far += (x[i * dims + d] - x[j * dims + d]) * (x[i * dims + d] - x[j * dims + d]);
                        if (far < reach * reach) found.emplace_back((std::uint32_t)i, j);
                    }
                }
        std::sort(found.begin() + (std::ptrdiff_t)before, found.end());
    }
}

// The pairs again, once something moved further than `room`/2 since they were found.
class Neighbors {
public:
    Neighbors(std::size_t n, std::size_t dims, double reach, double room) : n_(n), dims_(dims), reach_(reach), room_(room) {}
    const Pairs& of(const double* x) {
        double most = then_.empty() ? INFINITE : 0;
        for (std::size_t i = 0; i < then_.size(); i += dims_) {
            double far = 0;
            for (std::size_t d = 0; d < dims_; d++) far += (x[i + d] - then_[i + d]) * (x[i + d] - then_[i + d]);
            most = std::max(most, far);
        }
        if (most > room_ * room_ / 4) close_pairs(x, n_, dims_, reach_ + room_, pairs_), then_.assign(x, x + n_ * dims_);
        return pairs_;
    }

private:
    std::size_t n_, dims_;
    double reach_, room_;
    std::vector<double> then_;
    Pairs pairs_;
};

}  // namespace

// ---------------------------------------------------------------------------
// Solids
// ---------------------------------------------------------------------------

double run_solid(Solid& s, std::vector<double>& state, const Run& run) {
    const std::size_t n = s.masses.size(), m = s.bonds.size() / Solid::BOND;
    double *x = state.data(), *v = x + 2 * n;
    std::vector<double> f(2 * n), hold(n, 0.0);
    bool loose = s.loose;                         // can parts touch each other?
    double stiffest = 0;
    for (std::size_t k = 0; k < m; k++) {
        const double* b = &s.bonds[k * Solid::BOND];
        hold[(std::size_t)b[0]] += b[4], hold[(std::size_t)b[1]] += b[4], stiffest = std::max(stiffest, b[4]);
        loose = loose || b[4] == 0;
    }
    stiffest = std::max(stiffest, s.hard);
    double quick = 0;
    for (std::size_t i = 0; i < n; i++)
        if (!s.fixed[i]) quick = std::max(quick, (hold[i] + (loose ? 3 * stiffest : 0)) / s.masses[i]);
    double most = quick > 0 ? run.accuracy / std::sqrt(quick) : INFINITE;
    if (s.damping > 0 && quick > 0) most = std::min(most, 0.4 / (s.damping * quick));
    const double touch = 0.9 * s.spacing;
    Neighbors near(n, 2, touch, 0.3 * s.spacing);
    auto pull = [&] {
        std::fill(f.begin(), f.end(), 0.0);
        for (std::size_t k = 0; k < m; k++) {
            double* b = &s.bonds[k * Solid::BOND];
            if (b[4] == 0) continue;
            const std::size_t i = 2 * (std::size_t)b[0], j = 2 * (std::size_t)b[1];
            const double dx = x[j] - x[i], dy = x[j + 1] - x[i + 1], r = std::sqrt(dx * dx + dy * dy);
            if (r > (1 + s.breaks) * b[3]) {
                b[4] = 0, loose = true;
                continue;
            }
            const double bent = (r - b[2]) / b[3];
            if (std::fabs(bent) > s.yields)               // it stays like that
                b[2] = std::max(b[2] + (bent > 0 ? bent - s.yields : bent + s.yields) * b[3], 0.3 * b[3]);
            const double rate = (dx * (v[j] - v[i]) + dy * (v[j + 1] - v[i + 1])) / r;
            const double a = b[4] * (r - b[2] + s.damping * rate) / r;
            f[i] += a * dx, f[i + 1] += a * dy, f[j] -= a * dx, f[j + 1] -= a * dy;
        }
        if (loose)
            for (const auto& pair : near.of(x)) {
                const std::size_t i = 2 * pair.first, j = 2 * pair.second;
                const double dx = x[j] - x[i], dy = x[j + 1] - x[i + 1], r2 = dx * dx + dy * dy;
                if (r2 >= touch * touch || r2 == 0) continue;
                const double r = std::sqrt(r2), rate = (dx * (v[j] - v[i]) + dy * (v[j + 1] - v[i + 1])) / r;
                const double a = std::min(0.0, stiffest * (r - touch) + 0.3 * std::sqrt(stiffest * s.masses[i / 2]) * rate) / r;
                f[i] += a * dx, f[i + 1] += a * dy, f[j] -= a * dx, f[j + 1] -= a * dy;
            }
    };
    auto kick = [&](double h) {
        for (std::size_t i = 0; i < n; i++)
            if (!s.fixed[i]) v[2 * i] += h * f[2 * i] / s.masses[i], v[2 * i + 1] += h * (f[2 * i + 1] / s.masses[i] - s.gravity);
    };
    pull();
    Clock clock(run);
    while (double h = clock.step(most)) {
        kick(h / 2);
        const double kept = flt::exp(-s.drag * h);
        for (std::size_t i = 0; i < n; i++) {
            if (!s.fixed[i]) v[2 * i] *= kept, v[2 * i + 1] *= kept;
            x[2 * i] += h * v[2 * i], x[2 * i + 1] += h * v[2 * i + 1];
            if (s.fixed[i] || x[2 * i + 1] >= s.floor) continue;
            x[2 * i + 1] = s.floor;
            if (v[2 * i + 1] >= 0) continue;
            const double push = -v[2 * i + 1], across = std::fabs(v[2 * i]);
            v[2 * i + 1] = 0, v[2 * i] *= across > 0 ? std::max(0.0, 1 - s.friction * push / across) : 0;
        }
        pull();
        kick(h / 2);
        clock.took(h);
    }
    return clock.done();
}

std::vector<double> solid_stress(const Solid& s, const std::vector<double>& state, double density) {
    const std::size_t n = s.masses.size();
    std::vector<double> all(3 * n), out(n);
    for (std::size_t k = 0; k < s.bonds.size(); k += Solid::BOND) {
        const double* b = &s.bonds[k];
        const std::size_t i = (std::size_t)b[0], j = (std::size_t)b[1];
        const double dx = state[2 * j] - state[2 * i], dy = state[2 * j + 1] - state[2 * i + 1], r = std::sqrt(dx * dx + dy * dy);
        const double a = b[4] * (r - b[2]) / r / 2;
        for (std::size_t e : {i, j}) all[3 * e] += a * dx * dx, all[3 * e + 1] += a * dx * dy, all[3 * e + 2] += a * dy * dy;
    }
    for (std::size_t i = 0; i < n; i++) {
        const double middle = (all[3 * i] + all[3 * i + 2]) / 2, half = flt::hypot((all[3 * i] - all[3 * i + 2]) / 2, all[3 * i + 1]);
        out[i] = (middle >= 0 ? middle + half : middle - half) * density / s.masses[i];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Cloth
// ---------------------------------------------------------------------------

double run_cloth(Cloth& c, std::vector<double>& state, const Run& run) {
    const std::size_t n = c.masses.size(), links = c.links.size() / Cloth::LINK;
    double *x = state.data(), *v = x + 3 * n;
    std::vector<double> to(3 * n), f(3 * n), light(n);
    for (std::size_t i = 0; i < n; i++) light[i] = c.fixed[i] ? 0 : 1 / c.masses[i];
    Clock clock(run);
    while (double h = clock.step(run.accuracy)) {
        // The air pushes on each triangle across it, by how fast it comes.
        std::fill(f.begin(), f.end(), 0.0);
        for (std::size_t k = 0; c.air > 0 && k + 2 < c.faces.size(); k += 3) {
            const std::size_t p[3] = {3 * (std::size_t)c.faces[k], 3 * (std::size_t)c.faces[k + 1], 3 * (std::size_t)c.faces[k + 2]};
            double a[3], b[3], rel[3];
            for (int d = 0; d < 3; d++) {
                a[d] = x[p[1] + d] - x[p[0] + d], b[d] = x[p[2] + d] - x[p[0] + d];
                rel[d] = c.wind[d] - (v[p[0] + d] + v[p[1] + d] + v[p[2] + d]) / 3;
            }
            const double nx = a[1] * b[2] - a[2] * b[1], ny = a[2] * b[0] - a[0] * b[2], nz = a[0] * b[1] - a[1] * b[0];
            const double twice = std::sqrt(nx * nx + ny * ny + nz * nz);          // of the area
            if (twice == 0) continue;
            const double in = (rel[0] * nx + rel[1] * ny + rel[2] * nz) / twice, push = c.air / 2 * in * std::fabs(in) / 2 / 3;
            for (std::size_t q : p) f[q] += push * nx, f[q + 1] += push * ny, f[q + 2] += push * nz;
        }
        const double kept = flt::exp(-c.drag * h);
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t d = 0; d < 3; d++) {
                double& speed = v[3 * i + d];
                if (light[i] > 0) speed = (speed + h * (f[3 * i + d] * light[i] - (d == 2 ? c.gravity : 0))) * kept;
                to[3 * i + d] = x[3 * i + d] + h * speed;
            }
        for (std::size_t k = 0; k < links; k++) {
            double* l = &c.links[k * Cloth::LINK];
            if (l[2] <= 0) continue;
            const std::size_t i = (std::size_t)l[0], j = (std::size_t)l[1];
            const double dx = to[3 * j] - to[3 * i], dy = to[3 * j + 1] - to[3 * i + 1], dz = to[3 * j + 2] - to[3 * i + 2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz), w = light[i] + light[j];
            if (r == 0 || w == 0) continue;
            if (l[4] != 0 && r > (1 + c.tears) * l[2]) {
                l[2] = -l[2];
                continue;
            }
            const double g = (r - l[2]) / (w + l[3] / (h * h)) / r;
            const double a = g * light[i], b = g * light[j];
            to[3 * i] += a * dx, to[3 * i + 1] += a * dy, to[3 * i + 2] += a * dz;
            to[3 * j] -= b * dx, to[3 * j + 1] -= b * dy, to[3 * j + 2] -= b * dz;
        }
        for (std::size_t k = 0; k + 6 < c.balls.size(); k += 7)
            for (int d = 0; d < 3; d++) c.balls[k + d] += h * c.balls[k + 4 + d];
        for (std::size_t i = 0; i < n; i++) {
            if (light[i] == 0) continue;
            double *p = &to[3 * i], *from = &x[3 * i];
            // Out of what is in the way, and slower along it. (nx, ny, nz) points away from it.
            const double still[3] = {0, 0, 0};
            auto stop = [&](double nx, double ny, double nz, double deep, const double* speed) {
                p[0] += deep * nx, p[1] += deep * ny, p[2] += deep * nz;
                double go[3] = {p[0] - from[0] - h * speed[0], p[1] - from[1] - h * speed[1], p[2] - from[2] - h * speed[2]};
                const double out = go[0] * nx + go[1] * ny + go[2] * nz;
                go[0] -= out * nx, go[1] -= out * ny, go[2] -= out * nz;
                const double along = std::sqrt(go[0] * go[0] + go[1] * go[1] + go[2] * go[2]);
                const double back = along > 0 ? std::min(1.0, c.friction * deep / along) : 0;
                for (int d = 0; d < 3; d++) p[d] -= back * go[d];
            };
            for (std::size_t k = 0; k + 6 < c.balls.size(); k += 7) {
                const double *b = &c.balls[k], dx = p[0] - b[0], dy = p[1] - b[1], dz = p[2] - b[2], r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < b[3] && r > 0) stop(dx / r, dy / r, dz / r, b[3] - r, b + 4);
            }
            if (p[2] < c.floor) stop(0, 0, 1, c.floor - p[2], still);
        }
        for (std::size_t k = 0; k < 3 * n; k++) v[k] = light[k / 3] > 0 ? (to[k] - x[k]) / h : v[k], x[k] = to[k];
        clock.took(h);
    }
    return clock.done();
}

// ---------------------------------------------------------------------------
// Atoms
// ---------------------------------------------------------------------------

namespace {

const double FAR = 2.5;               // where the force ends
struct Force {
    double push, energy;              // push: the force for each unit of distance
};

// Lennard-Jones, changed a little so that the force and the energy go to 0 at FAR.
Force between(double r2) {
    static const double s = flt::pow(FAR, -6), end = 24 * (2 * s * s - s) / FAR, least = 4 * (s * s - s);
    const double near = std::max(r2, 0.5), r = std::sqrt(near), t = 1 / (near * near * near);
    return {(24 * (2 * t * t - t) / r - end) / r, 4 * (t * t - t) - least + (r - FAR) * end};
}

}  // namespace

double run_atoms(const Atoms& a, std::vector<double>& state, const Run& run) {
    const std::size_t D = a.dimensions, n = state.size() / 2 / D;
    double *x = state.data(), *v = x + n * D;
    std::vector<double> f(n * D);
    Neighbors near(n, D, FAR, 0.4);
    auto pull = [&] {
        for (std::size_t k = 0; k < n * D; k++) f[k] = k % D == D - 1 ? -a.gravity : 0;
        for (const auto& pair : near.of(x)) {
            const double *p = &x[pair.first * D], *q = &x[pair.second * D];
            double r2 = 0;
            for (std::size_t d = 0; d < D; d++) r2 += (p[d] - q[d]) * (p[d] - q[d]);
            if (r2 >= FAR * FAR) continue;
            const double push = between(r2).push;
            for (std::size_t d = 0; d < D; d++) {
                const double g = push * (p[d] - q[d]);
                f[pair.first * D + d] += g, f[pair.second * D + d] -= g;
            }
        }
    };
    auto free = [&](std::size_t k) { return a.held < 0 || k / D != (std::size_t)a.held; };
    pull();
    Clock clock(run);
    while (double h = clock.step(run.accuracy)) {
        for (std::size_t k = 0; k < n * D; k++) {
            if (free(k)) v[k] += h / 2 * f[k];
            x[k] += h * v[k];
            const double low = a.box[2 * (k % D)] + 0.5, high = a.box[2 * (k % D) + 1] - 0.5;
            if (x[k] < low) x[k] = std::min(2 * low - x[k], high), v[k] = std::fabs(v[k]);
            if (x[k] > high) x[k] = std::max(2 * high - x[k], low), v[k] = -std::fabs(v[k]);
        }
        pull();
        double twice = 0;
        for (std::size_t k = 0; k < n * D; k++) {
            if (free(k)) v[k] += h / 2 * f[k];
            twice += v[k] * v[k];
        }
        if (a.bath > 0 && twice > 0) {            // it gets closer to the temperature around it, as in Berendsen's method
            const double now = twice / (double)(n * D), by = std::sqrt(std::max(0.25, std::min(4.0, 1 + h * a.bath * (a.temperature / now - 1))));
            for (std::size_t k = 0; k < n * D; k++)
                if (free(k)) v[k] *= by;
        }
        clock.took(h);
    }
    return clock.done();
}

std::vector<double> atoms_around(const std::vector<double>& state, std::size_t D) {
    const std::size_t n = state.size() / 2 / D;
    std::vector<double> out(4 * n);
    Pairs pairs;
    close_pairs(state.data(), n, D, FAR, pairs);
    for (const auto& pair : pairs) {
        const double *p = &state[pair.first * D], *q = &state[pair.second * D];
        double r2 = 0;
        for (std::size_t d = 0; d < D; d++) r2 += (p[d] - q[d]) * (p[d] - q[d]);
        const double half = between(r2).energy / 2;
        out[4 * pair.first] += half, out[4 * pair.second] += half;
        if (r2 >= 1.5 * 1.5) continue;
        const double turn = 6 * flt::atan2(q[1] - p[1], q[0] - p[0]), re = flt::cos(turn), im = flt::sin(turn);
        for (std::size_t i : {(std::size_t)pair.first, (std::size_t)pair.second}) out[4 * i + 1] += 1, out[4 * i + 2] += re, out[4 * i + 3] += im;
    }
    return out;
}

}  // namespace ash
