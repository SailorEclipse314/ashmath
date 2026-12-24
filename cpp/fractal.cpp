#include "fractal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "parallel.hpp"

namespace ash {
namespace {

constexpr double NONE = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t MORE = 100;      // steps after a number left, until it's large enough to be smooth

struct Pair {
    double x, y;
};

Pair times(Pair a, Pair b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }

double size2(Pair z) { return z.x * z.x + z.y * z.y; }

// WAY: 2 for squares, 1 for another whole power, 0 for any power.
template <int WAY>
Pair raised(Pair z, double power) {
    if (WAY == 2) return {z.x * z.x - z.y * z.y, 2 * z.x * z.y};
    if (WAY == 1) {
        Pair r = z;
        for (int k = 1; k < (int)power; k++) r = times(r, z);
        return r;
    }
    double size = size2(z);
    if (size == 0) return {0, 0};
    double r = std::pow(size, power / 2), angle = std::atan2(z.y, z.x) * power;
    return {r * std::cos(angle), r * std::sin(angle)};
}

template <int WAY, bool FOLD>
class Runner {
public:
    explicit Runner(const Fractal& f)
        : f_(f), side_(f.upright ? -1.0 : 1.0),
          large_(std::max(2.0, std::pow(2.0, 1 / (f.power - 1)))) {}

    void operator()(double x, double y, float* out) const {
        if (!(std::isfinite(x) && std::isfinite(y))) {
            std::fill(out, out + f_.width(), (float)NONE);
            return;
        }
        Pair z{f_.re, f_.im}, c{x, y};
        if (f_.fixed) std::swap(z, c);
        // From here on it can only get larger.
        double limit = large_ * large_, other = size2(c);
        double far = std::max(1e12, limit * 1e6);
        auto left = [=](double size) { return size > limit && size >= other; };

        bool traps = f_.gives == Fractal::point || f_.gives == Fractal::cross || f_.gives == Fractal::circle;
        double nearest = traps && f_.fixed ? trap(z) : std::numeric_limits<double>::infinity();
        bool slopes = f_.gives == Fractal::distance;
        Pair along{f_.fixed ? 1.0 : 0.0, 0}, up{0, f_.fixed ? 1.0 : 0.0};     // how z changes with x and with y

        std::size_t k = 0, check = 8;
        double size = size2(z);
        Pair old = z;
        while (!left(size)) {
            if (k == f_.most) return inside(z, nearest, out);
            if (slopes) change(z, along, up);
            z = step(z, c);
            k++;
            size = size2(z);
            if (traps) {
                nearest = std::min(nearest, trap(z));
            } else {                       // the same number again: it goes around forever
                if (z.x == old.x && z.y == old.y) return inside(z, nearest, out);
                if (k == check) old = z, check *= 2;
            }
        }
        out[0] = (float)k;
        if (f_.gives == Fractal::last) {
            out[1] = (float)z.x, out[2] = (float)z.y;
            return;
        }
        std::size_t count = k;
        for (std::size_t i = 0; i < MORE && size < far; i++) {
            Pair next = step(z, c);
            double bigger = size2(next);
            if (!std::isfinite(bigger)) break;
            if (slopes) change(z, along, up);
            z = next, size = bigger, count++;
        }
        double logarithm = std::log(size) / 2;
        out[1] = (float)((double)count - std::log(logarithm / std::log(2.0)) / std::log(f_.power));
        if (traps) out[2] = (float)nearest;
        if (slopes) {
            double steep = std::hypot(z.x * along.x + z.y * along.y, z.x * up.x + z.y * up.y);
            double d = size * logarithm / steep;
            out[2] = d >= 0 ? (float)d : 0.0f;
        }
    }

private:
    Pair folded(Pair z) const { return FOLD ? Pair{std::fabs(z.x), side_ * std::fabs(z.y)} : z; }

    Pair step(Pair z, Pair c) const {
        Pair r = raised<WAY>(folded(z), f_.power);
        return {r.x + c.x, r.y + c.y};
    }

    // What one step from z does to the slopes.
    void change(Pair z, Pair& along, Pair& up) const {
        Pair w = folded(z), m;
        if (WAY == 2) {
            m = {2 * w.x, 2 * w.y};
        } else {
            m = f_.power == std::floor(f_.power) ? raised<1>(w, f_.power - 1) : raised<0>(w, f_.power - 1);
            m = {m.x * f_.power, m.y * f_.power};
        }
        for (Pair* v : {&along, &up}) {
            if (FOLD) *v = {z.x < 0 ? -v->x : v->x, z.y < 0 ? -side_ * v->y : side_ * v->y};
            *v = times(m, *v);
        }
        if (!f_.fixed) along.x += 1, up.y += 1;
    }

    double trap(Pair z) const {
        if (f_.gives == Fractal::cross) return std::min(std::fabs(z.x), std::fabs(z.y));
        double size = std::sqrt(size2(z));
        return f_.gives == Fractal::circle ? std::fabs(size - 1) : size;
    }

    void inside(Pair z, double nearest, float* out) const {
        out[0] = out[1] = -1;
        if (f_.gives == Fractal::last) out[1] = (float)z.x, out[2] = (float)z.y;
        else if (f_.gives == Fractal::distance) out[2] = 0;
        else if (f_.gives != Fractal::smooth) out[2] = (float)nearest;
    }

    const Fractal& f_;
    double side_, large_;
};

template <int WAY, bool FOLD>
std::vector<float> run(const Fractal& f, const std::vector<double>& xs, const std::vector<double>& ys) {
    std::size_t width = f.width();
    std::vector<float> out(xs.size() * ys.size() * width);
    Runner<WAY, FOLD> one(f);
    double each = (double)std::min<std::size_t>(f.most, 100) * (WAY == 0 ? 60 : 4);
    in_parallel(ys.size(), (double)(xs.size() * ys.size()) * each, [&](std::size_t j) {
        check_interrupt();
        for (std::size_t i = 0; i < xs.size(); i++) one(xs[i], ys[j], &out[(j * xs.size() + i) * width]);
    });
    return out;
}

}  // namespace

std::vector<float> escape(const Fractal& f, const std::vector<double>& xs, const std::vector<double>& ys) {
    if (!(f.power >= 1.1 && f.power <= 64) || !std::isfinite(f.re) || !std::isfinite(f.im) || f.most < 1)
        throw std::invalid_argument("wrong numbers for a fractal");
    int way = f.power == 2 ? 2 : f.power == std::floor(f.power) ? 1 : 0;
    if (f.fold)
        return way == 2 ? run<2, true>(f, xs, ys) : way ? run<1, true>(f, xs, ys) : run<0, true>(f, xs, ys);
    return way == 2 ? run<2, false>(f, xs, ys) : way ? run<1, false>(f, xs, ys) : run<0, false>(f, xs, ys);
}

}  // namespace ash
