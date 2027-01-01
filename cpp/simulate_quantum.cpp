// Waves of quantum mechanics.

#include <cmath>
#include <complex>

#include "simulate_clock.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

using Wave = std::complex<double>;

// Crank and Nicolson's method along one line, with the second derivative right to the fourth order. The wave is 0 in walls.
class Line {
public:
    Line(double turn, std::size_t longest) : side_(1.0 / 12, -turn), middle_(5.0 / 6, 2 * turn), up_(longest), over_(longest) {
        Wave last = 0;
        for (std::size_t k = 0; k < longest; k++) {
            over_[k] = 1.0 / (middle_ - side_ * last);
            last = up_[k] = side_ * over_[k];
        }
    }

    void go(Wave* psi, const unsigned char* wall, std::size_t n, std::size_t step, std::vector<Wave>& kept) const {
        const Wave side = std::conj(side_), middle = std::conj(middle_);
        for (std::size_t from = 0; from < n; from++) {
            if (wall[from * step]) continue;
            std::size_t to = from;
            Wave before = 0, solved = 0;
            for (; to < n && !wall[to * step]; to++) {
                const Wave here = psi[to * step], next = to + 1 < n && !wall[(to + 1) * step] ? psi[(to + 1) * step] : Wave(0);
                kept[to] = solved = (side * (before + next) + middle * here - side_ * solved) * over_[to - from];
                before = here;
            }
            Wave later = 0;
            for (std::size_t k = to; k-- > from;) psi[k * step] = later = kept[k] - up_[k - from] * later;
            from = to;
        }
    }

private:
    Wave side_, middle_;
    std::vector<Wave> up_, over_;
};

}  // namespace

double run_quantum(const Quantum& q, std::vector<double>& state, const Run& run) {
    const std::size_t n = q.potential.size(), nx = q.columns, ny = n / nx;
    std::vector<Wave> psi(n), half(n);
    std::vector<unsigned char> wall(n);
    for (std::size_t k = 0; k < n; k++) {
        wall[k] = std::isinf(q.potential[k]);
        psi[k] = wall[k] ? Wave(0) : Wave(state[k], state[n + k]);
        half[k] = wall[k] ? Wave(0) : flt::polar(flt::exp(-q.loss[k] * q.step / 2), -q.potential[k] * q.step / 2);
    }
    const Line across(q.speed * q.step / 2, nx), up(q.speed * q.step / 2, ny);
    std::vector<Wave> kept(std::max(nx, ny));
    const auto start = std::chrono::steady_clock::now();
    double done = 0;
    while (done < run.duration) {
        check_interrupt();
        if (done > 0 && run.budget > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > run.budget) break;
        for (std::size_t k = 0; k < n; k++) psi[k] *= half[k];
        for (std::size_t j = 0; j < ny; j++) across.go(&psi[j * nx], &wall[j * nx], nx, 1, kept);
        if (ny > 1)
            for (std::size_t i = 0; i < nx; i++) up.go(&psi[i], &wall[i], ny, nx, kept);
        for (std::size_t k = 0; k < n; k++) psi[k] *= half[k];
        done++;
    }
    for (std::size_t k = 0; k < n; k++) state[k] = psi[k].real(), state[n + k] = psi[k].imag();
    return done;
}

}  // namespace ash
