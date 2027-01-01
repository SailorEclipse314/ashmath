// Bodies and light around a black hole that may spin and be charged.
// The coordinates are those of Kerr and Schild, x, y and z, where nothing special happens at the horizon.

#include <algorithm>
#include <cmath>

#include "simulate_clock.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

constexpr int STAGES = 7, NUMBERS = 7;                  // x, y, z, their momenta, and the clock of the body
constexpr double PART[STAGES][STAGES - 1] = {
    {}, {1.0 / 5}, {3.0 / 40, 9.0 / 40}, {44.0 / 45, -56.0 / 15, 32.0 / 9},
    {19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
    {9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
    {35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84}};
constexpr double WRONG[STAGES] = {71.0 / 57600, 0, -71.0 / 16695, 71.0 / 1920, -17253.0 / 339200, 22.0 / 525, -1.0 / 40};

double radius(const Hole& h, const double* x) {
    const double a2 = h.spin * h.spin, b = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - a2;
    return std::sqrt((b + std::sqrt(b * b + 4 * a2 * x[2] * x[2])) / 2);
}

// How fast everything changes with the time t, for a body with this mass and energy.
void slopes(const Hole& h, const double* s, double mass, double energy, double* out) {
    const double x = s[0], y = s[1], z = s[2], px = s[3], py = s[4], pz = s[5], a = h.spin;
    const double r = radius(h, s), r2 = r * r, below = r2 * r2 + a * a * z * z, d = r2 + a * a;
    const double top = (2 * h.mass * r - h.charge * h.charge) * r2, f = top / below;
    const double lx = (r * x + a * y) / d, ly = (r * y - a * x) / d, lz = z / r;
    const double along = energy + lx * px + ly * py + lz * pz;
    const double rate = energy + f * along;             // of the time
    const double rs[3] = {x * r2 * r / below, y * r2 * r / below, z * r * d / below};
    const double f_r = (6 * h.mass * r2 - 2 * h.charge * h.charge * r) / below - top * 4 * r2 * r / (below * below);
    const double f_z = -top * 2 * a * a * z / (below * below);
    const double l_r = (x * px + y * py) / d - 2 * r * (lx * px + ly * py) / d - z * pz / r2;
    const double l_here[3] = {(r * px - a * py) / d, (a * px + r * py) / d, pz / r};
    out[0] = (px - f * along * lx) / rate, out[1] = (py - f * along * ly) / rate, out[2] = (pz - f * along * lz) / rate;
    for (int k = 0; k < 3; k++)
        out[3 + k] = (along * along * (f_r * rs[k] + (k == 2 ? f_z : 0)) / 2 + f * along * (l_here[k] + l_r * rs[k])) / rate;
    out[6] = mass / rate;
}

// One step from s to next. It gives how wrong it is, where 1 is just good enough.
double step(const Hole& h, const double* s, double k[STAGES][NUMBERS], double mass, double energy, double length, double accuracy, double* next) {
    for (int stage = 1; stage < STAGES; stage++) {
        for (int i = 0; i < NUMBERS; i++) {
            double sum = 0;
            for (int p = 0; p < stage; p++) sum += PART[stage][p] * k[p][i];
            next[i] = s[i] + length * sum;
        }
        slopes(h, next, mass, energy, k[stage]);
    }
    double wrong[2] = {0, 0}, size[2] = {0, 0};
    for (int i = 0; i < 6; i++) {
        double sum = 0;
        for (int p = 0; p < STAGES; p++) sum += WRONG[p] * k[p][i];
        if (!std::isfinite(next[i]) || !std::isfinite(sum)) return INFINITE;
        wrong[i / 3] = std::max(wrong[i / 3], std::fabs(length * sum)), size[i / 3] += next[i] * next[i];
    }
    return std::max(wrong[0] / std::sqrt(size[0]), wrong[1] / std::sqrt(size[1])) / accuracy;
}

double longer(double wrong) { return std::isfinite(wrong) ? std::min(5.0, std::max(0.1, 0.9 * flt::pow(std::max(wrong, 1e-10), -0.2))) : 0.1; }

double horizon(const Hole& h) {
    return h.mass + std::sqrt(std::max(0.0, h.mass * h.mass - h.spin * h.spin - h.charge * h.charge));
}

}  // namespace

// The momentum x, y, z and the energy of something with this velocity, as one sees it who hovers there without angular momentum.
void hole_momentum(const Hole& h, const double* x, const double* v, double mass, double* out) {
    const double a = h.spin, r = radius(h, x), across = std::max(flt::hypot(x[0], x[1]), 1e-9 * r);
    const double cosine = x[2] / r, sine2 = std::max(1 - cosine * cosine, 1e-18), sine = std::sqrt(sine2);
    const double sigma = r * r + a * a * cosine * cosine, extra = 2 * h.mass * r - h.charge * h.charge;
    const double delta = r * r + a * a - extra, d = r * r + a * a;
    const double big = d * d - a * a * delta * sine2;
    // How r and the angles theta and phi change with x, y and z.
    const double below = r * r * r * r + a * a * x[2] * x[2];
    const double dr[3] = {x[0] * r * r * r / below, x[1] * r * r * r / below, x[2] * r * d / below};
    const double flat = across > 1e-8 * r ? 1 / (across * across) : 0;
    double phi[3] = {-x[1] * flat, x[0] * flat, 0}, theta[3];
    for (int k = 0; k < 3; k++) theta[k] = -((k == 2 ? 1 : 0) - cosine * dr[k]) / (r * sine);
    // The velocity along them.
    double nr = 0, nt = 0, vr = 0, vt = 0, vp = (v[1] * x[0] - v[0] * x[1]) / across;
    for (int k = 0; k < 3; k++) nr += dr[k] * dr[k], nt += theta[k] * theta[k], vr += v[k] * dr[k], vt += v[k] * theta[k];
    vr /= std::sqrt(nr), vt /= std::sqrt(nt);
    if (!flat) vt = vp = 0;                             // on the axis. x and y come at the end
    const double gamma = mass > 0 ? mass / std::sqrt(1 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])) : 1;
    const double L = gamma * vp * std::sqrt(big / sigma) * sine;
    const double E = gamma * std::sqrt(sigma * delta / big) + a * extra / big * L;
    // From the coordinates of Boyer and Lindquist to these, where the time and phi are others, and change with r too.
    const double pr = gamma * vr * std::sqrt(sigma / delta) + E * extra / delta - L * a * (1 / delta - 1 / d);
    const double pt = gamma * vt * std::sqrt(sigma);
    for (int k = 0; k < 3; k++) out[k] = pr * dr[k] + pt * theta[k] + L * phi[k];
    if (!flat) out[0] = gamma * v[0], out[1] = gamma * v[1];
    out[3] = E;
}

void run_hole(const Hole& h, std::vector<double>& state, const Run& run) {
    const double end = 0.3 * horizon(h);
    for (std::size_t from = 0; from < state.size(); from += HOLE_NUMBERS) {
        check_interrupt();
        double* s = &state[from];                       // x, y, z, px, py, pz, clock, mass, energy, gone
        if (s[9] != 0) continue;
        double k[STAGES][NUMBERS], next[NUMBERS], done = 0, length = run.duration;
        slopes(h, s, s[7], s[8], k[0]);
        for (long tries = 0; done < run.duration * (1 - 1e-13) && tries < 1000000; tries++) {
            length = std::min(length, run.duration - done);
            const double wrong = step(h, s, k, s[7], s[8], length, run.accuracy, next);
            if (wrong <= 1) {
                done += length;
                std::copy(next, next + NUMBERS, s), std::copy(k[STAGES - 1], k[STAGES - 1] + NUMBERS, k[0]);
                if (radius(h, s) < end) {
                    s[9] = 1;
                    break;
                }
            }
            length *= longer(wrong);
        }
    }
}

std::vector<double> see_disk(const DiskView& view, std::size_t first, std::size_t last) {
    // Light goes the same way back if the hole spins the other way.
    Hole h;
    h.mass = 1, h.spin = -view.spin;
    const double edge = 1.001 * horizon(h), sine = flt::sin(view.inclination), cosine = flt::cos(view.inclination);
    const double at[3] = {view.distance * sine, 0, view.distance * cosine};
    std::vector<double> out(4 * (last - first) * view.columns);
    in_parallel(last - first, 5e4 * (double)((last - first) * view.columns), [&](std::size_t row) {
        for (std::size_t column = 0; column < view.columns; column++) {
            const double right = ((double)column + 0.5 - (double)view.columns / 2) * view.pixel / view.distance;
            const double up = ((double)(row + first) + 0.5 - (double)view.rows / 2) * view.pixel / view.distance;
            const double size = std::sqrt(1 + right * right + up * up);
            const double v[3] = {(-sine - up * cosine) / size, right / size, (-cosine + up * sine) / size};
            double s[NUMBERS] = {at[0], at[1], at[2]}, p[4], k[STAGES][NUMBERS], next[NUMBERS], length = view.distance / 4, passed = 0;
            hole_momentum(h, at, v, 0, p);
            s[3] = p[0], s[4] = p[1], s[5] = p[2];
            const double energy = p[3], turning = s[1] * s[3] - s[0] * s[4];    // of the real light, which goes the other way
            slopes(h, s, 0, energy, k[0]);
            double* found = &out[4 * (row * view.columns + column)];
            for (int tries = 0; tries < 2000; tries++) {
                double wrong = step(h, s, k, 0, energy, length, view.accuracy, next);
                if (!(wrong <= 1)) {
                    length *= longer(wrong);
                    continue;
                }
                if ((s[2] > 0) != (next[2] > 0)) {      // through the plane of the disk
                    double low = 0, high = length, z_low = s[2], z_high = next[2], hit[NUMBERS], m[STAGES][NUMBERS], part = length;
                    std::copy(k[0], k[0] + NUMBERS, m[0]);
                    for (int again = 0; again < 12; again++) {
                        part = again % 4 == 3 ? (low + high) / 2 : low + (high - low) * z_low / (z_low - z_high);
                        step(h, s, m, 0, energy, part, view.accuracy, hit);
                        if (std::fabs(hit[2]) < 1e-7) break;
                        if ((hit[2] > 0) == (z_low > 0)) low = part, z_low = hit[2];
                        else high = part, z_high = hit[2];
                    }
                    const double r = radius(h, hit), a = view.spin;
                    if (r >= view.inner && r <= view.outer) {
                        const double omega = 1 / (r * std::sqrt(r) + a);
                        const double rate = 1 / std::sqrt(1 - 2 / r + 4 * a / r * omega - (r * r + a * a + 2 * a * a / r) * omega * omega);
                        found[0] = r, found[1] = flt::atan2(hit[1], hit[0]);
                        found[2] = 1 / (rate * (energy - omega * turning)), found[3] = passed + part;
                        break;
                    }
                }
                const double r = radius(h, next);
                passed += length;
                if (r < edge) break;                    // 0: from the hole comes nothing
                if (r > 1.2 * view.distance) {
                    const double size = std::sqrt(k[STAGES - 1][0] * k[STAGES - 1][0] + k[STAGES - 1][1] * k[STAGES - 1][1] + k[STAGES - 1][2] * k[STAGES - 1][2]);
                    found[0] = -1, found[1] = flt::atan2(k[STAGES - 1][1], k[STAGES - 1][0]), found[2] = flt::acos(k[STAGES - 1][2] / size);
                    break;
                }
                std::copy(next, next + NUMBERS, s), std::copy(k[STAGES - 1], k[STAGES - 1] + NUMBERS, k[0]);
                length = std::min(length * longer(wrong), view.distance);
            }
        }
    });
    return out;
}

std::vector<double> disk_light(const std::vector<double>& seen, double spin, double inner, double time, const std::vector<double>& spots, double sky) {
    std::vector<double> out(seen.size() / 4);
    constexpr double PI = 3.14159265358979323846;
    const std::size_t block = 1024;
    in_parallel(out.size() / block + 1, 200.0 * (double)out.size(), [&](std::size_t b) {
        for (std::size_t k = b * block; k < std::min(out.size(), (b + 1) * block); k++) {
            const double r = seen[4 * k], phi = seen[4 * k + 1], shift = seen[4 * k + 2];
            if (r < 0 && sky > 0) {                         // lines every 15 degrees
                const double u = phi * 12 / PI, w = shift * 12 / PI;
                out[k] = std::fabs(u - std::round(u)) * flt::sin(shift) < 0.04 || std::fabs(w - std::round(w)) < 0.04 ? sky : 0;
            }
            if (r <= 0) continue;
            const double turned = phi - (time - seen[4 * k + 3]) / (r * std::sqrt(r) + spin);
            const double part = std::min(1.0, inner / r);
            const double light = part * part * part * (1 - std::sqrt(part)) / 0.0567;     // of a thin disk. 1 at the brightest place
            double more = 1;
            for (std::size_t s = 0; s < spots.size(); s += 4) {     // r, phi, size, how bright
                const double far = (r - spots[s]) / spots[s + 2];
                if (std::fabs(far) > 3) continue;
                const double around = std::remainder(turned - spots[s + 1], 2 * PI) * r / spots[s + 2] / 3;
                if (std::fabs(around) < 3) more += spots[s + 3] * flt::exp(-far * far - around * around);
            }
            out[k] = light * more * shift * shift * shift * shift;
        }
    });
    return out;
}

}  // namespace ash
