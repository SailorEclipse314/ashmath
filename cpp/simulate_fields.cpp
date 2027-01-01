// Light, charges and magnets.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "simulate.hpp"
#include "simulate_clock.hpp"
#include "float_math.hpp"

namespace ash {

// ---------------------------------------------------------------------------
// Light
// ---------------------------------------------------------------------------

double run_light(Light& l, std::vector<double>& state, double steps, double budget) {
    const std::ptrdiff_t nx = l.columns, ny = l.rows, n = nx * ny;
    double *e = state.data(), *hx = e + n, *hy = hx + n, *ex_ = hy + n, *ey_ = ex_ + n, *hx_ = ey_ + n, *hy_ = hx_ + n, *mean = hy_ + n;
    std::vector<double> keep(n), gain(n);
    for (std::ptrdiff_t i = 0; i < n; i++) {
        const double square = l.index[i] * l.index[i], lost = square > 0 ? l.loss[i] * l.step / 2 / square : 0;
        keep[i] = square > 0 ? (1 - lost) / (1 + lost) : 0, gain[i] = square > 0 ? l.step / square / (1 + lost) : 0;
    }
    // How much the helpers keep near open sides ("perfectly matched layers", as in Roden and Gedney 2000): at whole cells
    // for the electric field, and half a cell further for the magnetic one.
    auto edges = [&](std::ptrdiff_t many, bool open, double shift) {
        std::vector<double> b(many, 1.0);
        for (std::ptrdiff_t k = 0; k < many && open; k++) {
            const double from = std::min((double)k + shift, (double)(many - 1 - k) - shift), deep = 1 - from / Light::EDGE;
            if (deep > 0) b[k] = flt::exp(-3.2 * deep * deep * deep * l.step);
        }
        return b;
    };
    const std::vector<double> ax = edges(nx, l.open_across, 0), bx = edges(nx, l.open_across, 0.5);
    const std::vector<double> ay = edges(ny, l.open_up, 0), by = edges(ny, l.open_up, 0.5);
    double done = 0;
    const Run run{steps, 1, budget};
    Clock clock(run);
    while (done < steps && (done == 0 || clock.step(1) > 0)) {
        in_parallel(ny, 6.0 * (double)n, [&](std::size_t row) {
            const std::ptrdiff_t j = (std::ptrdiff_t)row, start = j * nx;
            const double* above = j + 1 < ny ? e + start + nx : l.around ? e : nullptr;
            for (std::ptrdiff_t c = 0, i = start; c < nx; c++, i++) {
                const double dy = (above ? above[c] : 0) - e[i], dx = (c + 1 < nx ? e[i + 1] : 0) - e[i];
                if (by[j] < 1) hx_[i] = by[j] * hx_[i] + (by[j] - 1) * dy;
                if (bx[c] < 1) hy_[i] = bx[c] * hy_[i] + (bx[c] - 1) * dx;
                hx[i] -= l.step * (dy + hx_[i]), hy[i] += l.step * (dx + hy_[i]);
            }
        });
        in_parallel(ny, 8.0 * (double)n, [&](std::size_t row) {
            const std::ptrdiff_t j = (std::ptrdiff_t)row, start = j * nx;
            const double* below = j > 0 ? hx + start - nx : l.around ? hx + n - nx : nullptr;
            for (std::ptrdiff_t c = 0, i = start; c < nx; c++, i++) {
                const double dx = hy[i] - (c > 0 ? hy[i - 1] : 0), dy = hx[i] - (below ? below[c] : 0);
                if (ax[c] < 1) ex_[i] = ax[c] * ex_[i] + (ax[c] - 1) * dx;
                if (ay[j] < 1) ey_[i] = ay[j] * ey_[i] + (ay[j] - 1) * dy;
                e[i] = keep[i] * e[i] + gain[i] * (dx + ex_[i] - dy - ey_[i]);
            }
        });
        const double now = l.time + done * l.step, angle = l.phase + l.frequency * (done + 1) * l.step;
        const double way = (now - l.middle) / (l.width > 0 ? l.width : 1), begun = now * l.frequency / 12;
        const double strong = l.width > 0 ? flt::exp(-way * way) : begun < 1 ? begun * begun * (3 - 2 * begun) : 1;
        for (std::size_t k = 0; k < l.sources.size(); k++) {
            const std::ptrdiff_t i = (std::ptrdiff_t)l.sources[k];
            e[i] += 2 * gain[i] * l.strengths[k] * strong * flt::sin(angle - l.delays[k]);
        }
        in_parallel(ny, 1.0 * (double)n, [&](std::size_t row) {
            for (std::size_t i = row * nx; i < (row + 1) * nx; i++) mean[i] = l.memory * mean[i] + (1 - l.memory) * e[i] * e[i];
        });
        done += 1, clock.took(1);
    }
    for (std::ptrdiff_t i = 0; i < n; i++)
        if (!std::isfinite(e[i])) throw std::range_error("the light got infinitely strong");
    return done;
}

// ---------------------------------------------------------------------------
// Charges
// ---------------------------------------------------------------------------

namespace {

// Adds the accelerations by the forces between charges. Returns the square of the shortest time in which much changes.
double pushes(const Charges& c, const double* x, std::vector<double>& a) {
    const std::size_t D = c.dimensions, n = c.charges.size();
    const double soft = c.softening * c.softening;
    std::vector<double> quickest(n, 0.0);
    if (c.strength == 0 || n < 2) return INFINITE;
    in_parallel(n, 5.0 * (double)n * (double)n, [&](std::size_t i) {
        double sum[3] = {0, 0, 0}, most = 0;
        if (c.charges[i] != 0) for (std::size_t j = 0; j < n; j++) {
            if (j == i || c.charges[j] == 0) continue;
            double r2 = soft, to[3];
            for (std::size_t d = 0; d < D; d++) to[d] = x[i * D + d] - x[j * D + d], r2 += to[d] * to[d];
            const double f = c.strength * c.charges[i] * c.charges[j] / (r2 * std::sqrt(r2));
            for (std::size_t d = 0; d < D; d++) sum[d] += f * to[d];
            most = std::max(most, std::abs(f) * (1 / c.masses[i] + 1 / c.masses[j]));
        }
        for (std::size_t d = 0; d < D; d++) a[i * D + d] += sum[d] / c.masses[i];
        quickest[i] = most;
    });
    const double most = *std::max_element(quickest.begin(), quickest.end());
    return most > 0 ? 1 / most : INFINITE;
}

}  // namespace

double charges_energy(const Charges& c, const std::vector<double>& x) {
    const std::size_t D = c.dimensions, n = c.charges.size();
    double all = 0;
    for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < i; j++) {
            double r2 = c.softening * c.softening;
            for (std::size_t d = 0; d < D; d++) { const double w = x[i * D + d] - x[j * D + d]; r2 += w * w; }
            all += c.strength * c.charges[i] * c.charges[j] / std::sqrt(r2);
        }
    return all;
}

std::vector<double> charges_potential(const Charges& c, const std::vector<double>& x, const std::vector<double>& points) {
    const std::size_t D = c.dimensions, n = c.charges.size(), many = points.size() / D;
    std::vector<double> out(many);
    in_parallel(many, 3.0 * (double)n * (double)many, [&](std::size_t p) {
        double sum = 0;
        for (std::size_t i = 0; i < n; i++) {
            double r2 = c.softening * c.softening;
            for (std::size_t d = 0; d < D; d++) { const double w = x[i * D + d] - points[p * D + d]; r2 += w * w; }
            sum += c.charges[i] / std::sqrt(std::max(r2, 1e-300));
        }
        out[p] = c.strength * sum;
    });
    return out;
}

double run_charges(const Charges& c, std::vector<double>& state, const Run& run) {
    const std::size_t D = c.dimensions, n = c.charges.size();
    double *x = state.data(), *v = x + n * D;
    const bool each_e = c.electric.size() > D, each_b = c.magnetic.size() > 3;
    double turns = 0;                                      // the fastest circle
    for (std::size_t i = 0; i < n; i++) {
        const double* b = &c.magnetic[each_b ? 3 * i : 0];
        if (c.fixed[i] == 0) turns = std::max(turns, std::abs(c.charges[i] / c.masses[i]) * std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
    }
    std::vector<double> a(n * D);
    auto accelerate = [&] {
        std::fill(a.begin(), a.end(), 0.0);
        const double slow = pushes(c, x, a);
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t d = 0; d < D; d++) a[i * D + d] += c.charges[i] / c.masses[i] * c.electric[(each_e ? i * D : 0) + d];
        return slow;
    };
    double slow = accelerate();
    Clock clock(run);
    while (double h = clock.step(run.accuracy / std::sqrt(1 / slow + turns * turns + 1e-300))) {
        // Half a push, half a turn, the way, and the same backwards. A turn is exact, so that it keeps the speed.
        auto turn = [&](double time) {
            if (turns == 0) return;
            for (std::size_t i = 0; i < n; i++) {
                if (c.fixed[i] != 0) continue;
                const double *b = &c.magnetic[each_b ? 3 * i : 0], size = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
                if (size == 0) continue;
                const double angle = -c.charges[i] / c.masses[i] * size * time, s = flt::sin(angle), k = 1 - flt::cos(angle);
                const double q[3] = {b[0] / size, b[1] / size, b[2] / size};
                double w[3] = {v[i * D], v[i * D + 1], D == 3 ? v[i * D + 2] : 0};
                const double along = q[0] * w[0] + q[1] * w[1] + q[2] * w[2];
                const double cross[3] = {q[1] * w[2] - q[2] * w[1], q[2] * w[0] - q[0] * w[2], q[0] * w[1] - q[1] * w[0]};
                for (std::size_t d = 0; d < D; d++) v[i * D + d] = w[d] + s * cross[d] + k * (along * q[d] - w[d]);
            }
        };
        auto push = [&](double time) {
            for (std::size_t i = 0; i < n * D; i++) if (c.fixed[i / D] == 0) v[i] += time * a[i];
        };
        push(h / 2), turn(h / 2);
        const double kept = flt::exp(-c.drag * h);
        for (std::size_t i = 0; i < n * D; i++) {
            if (c.fixed[i / D] == 0) v[i] *= kept;
            x[i] += h * v[i];
            if (c.box.empty()) continue;
            const double low = c.box[2 * (i % D)], high = c.box[2 * (i % D) + 1];
            if (x[i] < low) x[i] = std::min(high, 2 * low - x[i]), v[i] = std::abs(v[i]);
            if (x[i] > high) x[i] = std::max(low, 2 * high - x[i]), v[i] = -std::abs(v[i]);
        }
        slow = accelerate();
        turn(h / 2), push(h / 2);
        clock.took(h);
        if (!std::isfinite(slow) && slow != INFINITE) throw std::range_error("two charges got too close");
    }
    for (double value : state) if (!std::isfinite(value)) throw std::range_error("a charge got infinitely fast");
    return clock.done();
}

// ---------------------------------------------------------------------------
// Magnets
// ---------------------------------------------------------------------------

std::vector<double> magnets_field(const Magnets& m, const std::vector<double>& state, const std::vector<double>& points) {
    const std::size_t n = m.moments.size(), many = points.size() / 2;
    std::vector<double> out(2 * many), px(n), py(n);
    for (std::size_t i = 0; i < n; i++) px[i] = m.moments[i] * flt::cos(state[3 * i + 2]), py[i] = m.moments[i] * flt::sin(state[3 * i + 2]);
    in_parallel(many, 5.0 * (double)n * (double)many, [&](std::size_t p) {
        double bx = m.field_x, by = m.field_y;
        for (std::size_t i = 0; i < n; i++) {
            const double dx = points[2 * p] - state[3 * i], dy = points[2 * p + 1] - state[3 * i + 1];
            const double r2 = std::max(dx * dx + dy * dy, m.radii[i] * m.radii[i] / 4), r5 = m.strength / (r2 * r2 * std::sqrt(r2));
            const double along = 3 * (px[i] * dx + py[i] * dy);
            bx += r5 * (along * dx - r2 * px[i]), by += r5 * (along * dy - r2 * py[i]);
        }
        out[2 * p] = bx, out[2 * p + 1] = by;
    });
    return out;
}

namespace {

// How hard two magnets push that touch: like (distance/r)^-12, and as strongly as they attract each other at most when their
// middles are r = both radii apart.
inline double hardness(const Magnets& m, std::size_t i, std::size_t j, double r) {
    return m.strength * std::abs(m.moments[i] * m.moments[j]) / (r * r * r) / 2;
}

// Forces and torques, for each magnet. Gives the square of the shortest time in which much changes.
double pull(const Magnets& m, const double* s, std::vector<double>& f) {
    const std::size_t n = m.moments.size();
    std::vector<double> quickest(n, 0.0), px(n), py(n);
    for (std::size_t i = 0; i < n; i++) px[i] = m.moments[i] * flt::cos(s[3 * i + 2]), py[i] = m.moments[i] * flt::sin(s[3 * i + 2]);
    in_parallel(n, 12.0 * (double)n * (double)n, [&](std::size_t i) {
        double fx = 0, fy = 0, torque = px[i] * m.field_y - py[i] * m.field_x;
        double most = std::abs(m.moments[i]) * flt::hypot(m.field_x, m.field_y) / m.turning[i];
        for (std::size_t j = 0; j < n; j++) {
            if (j == i) continue;
            const double dx = s[3 * i] - s[3 * j], dy = s[3 * i + 1] - s[3 * j + 1], r2 = dx * dx + dy * dy, r = std::sqrt(r2);
            const double r5 = m.strength / (r2 * r2 * r), a = px[i] * dx + py[i] * dy, b = px[j] * dx + py[j] * dy;
            const double both = px[i] * px[j] + py[i] * py[j];
            // The force is 3/r^5*((a*q + b*p) + both*r - 5*a*b/r^2*r), and the torque p x B.
            const double w = 3 * r5 * (both - 5 * a * b / r2);
            const double wide = m.radii[i] + m.radii[j], part = wide * wide / r2, six = part * part * part;
            const double hard = r < 2.5 * wide ? 12 * hardness(m, i, j, wide) * six * six / r2 : 0;
            fx += 3 * r5 * (a * px[j] + b * px[i]) + (w + hard) * dx, fy += 3 * r5 * (a * py[j] + b * py[i]) + (w + hard) * dy;
            torque += px[i] * r5 * (3 * b * dy - r2 * py[j]) - py[i] * r5 * (3 * b * dx - r2 * px[j]);
            const double size = std::abs(m.moments[i] * m.moments[j]) * r5;
            most = std::max(most, 12 * (size + hard) * (1 / m.masses[i] + 1 / m.masses[j]) + 2 * size * r2 * (1 / m.turning[i] + 1 / m.turning[j]));
        }
        f[3 * i] = fx, f[3 * i + 1] = fy, f[3 * i + 2] = torque, quickest[i] = most;
    });
    const double most = *std::max_element(quickest.begin(), quickest.end());
    return most > 0 ? 1 / most : INFINITE;
}

}  // namespace

double magnets_energy(const Magnets& m, const std::vector<double>& s) {
    const std::size_t n = m.moments.size();
    double all = 0;
    for (std::size_t i = 0; i < n; i++) {
        const double px = m.moments[i] * flt::cos(s[3 * i + 2]), py = m.moments[i] * flt::sin(s[3 * i + 2]);
        all -= px * m.field_x + py * m.field_y;
        for (std::size_t j = 0; j < i; j++) {
            const double qx = m.moments[j] * flt::cos(s[3 * j + 2]), qy = m.moments[j] * flt::sin(s[3 * j + 2]);
            const double dx = s[3 * i] - s[3 * j], dy = s[3 * i + 1] - s[3 * j + 1], r2 = dx * dx + dy * dy, r = std::sqrt(r2);
            all += m.strength * (px * qx + py * qy - 3 * (px * dx + py * dy) * (qx * dx + qy * dy) / r2) / (r2 * r);
            const double wide = m.radii[i] + m.radii[j];
            if (r < 2.5 * wide) all += hardness(m, i, j, wide) * flt::pow(wide / r, 12);
        }
    }
    return all;
}

double run_magnets(const Magnets& m, std::vector<double>& state, const Run& run) {
    const std::size_t n = m.moments.size();
    double *x = state.data(), *v = x + 3 * n;
    std::vector<double> f(3 * n);
    double slow = pull(m, x, f);
    auto free = [&](std::size_t k) { return m.fixed[k / 3] == 0 || (m.fixed[k / 3] == 1 && k % 3 == 2); };
    auto push = [&](double time) {
        for (std::size_t k = 0; k < 3 * n; k++) if (free(k)) v[k] += time * f[k] / (k % 3 == 2 ? m.turning : m.masses)[k / 3];
    };
    Clock clock(run);
    while (double h = clock.step(run.accuracy * std::sqrt(slow))) {
        push(h / 2);
        const double kept = flt::exp(-m.drag * h);
        for (std::size_t k = 0; k < 3 * n; k++) {
            if (free(k)) v[k] *= kept;
            if (free(k) || k % 3 != 2) x[k] += h * v[k];
            if (k % 3 == 2 || m.box.empty() || !free(k)) continue;
            const double r = m.radii[k / 3], low = m.box[2 * (k % 3)] + r, high = m.box[2 * (k % 3) + 1] - r;
            if (x[k] < low) x[k] = low, v[k] = std::abs(v[k]) / 2;
            if (x[k] > high) x[k] = high, v[k] = -std::abs(v[k]) / 2;
        }
        slow = pull(m, x, f);
        push(h / 2);
        clock.took(h);
        if (!(slow > 0)) throw std::range_error("two magnets got too close");
    }
    for (double value : state) if (!std::isfinite(value)) throw std::range_error("a magnet got infinitely fast");
    return clock.done();
}

}  // namespace ash
