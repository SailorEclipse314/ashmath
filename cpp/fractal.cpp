#include "fractal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "parallel.hpp"
#include "float_math.hpp"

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
    double r = flt::pow(size, power / 2), angle = flt::atan2(z.y, z.x) * power;
    return {r * flt::cos(angle), r * flt::sin(angle)};
}

template <int WAY, bool FOLD>
class Runner {
public:
    explicit Runner(const Fractal& f)
        : f_(f), side_(f.upright ? -1.0 : 1.0),
          large_(std::max(2.0, flt::pow(2.0, 1 / (f.power - 1)))) {}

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
        double logarithm = flt::log(size) / 2;
        out[1] = (float)((double)count - flt::log(logarithm / flt::log(2.0)) / flt::log(f_.power));
        if (traps) out[2] = (float)nearest;
        if (slopes) {
            double steep = flt::hypot(z.x * along.x + z.y * along.y, z.x * up.x + z.y * up.y);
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
        double size = flt::sqrt(size2(z));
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

// ---------------------------------------------------------------------------
// Formulas of the user
// ---------------------------------------------------------------------------

namespace {

using C = std::complex<double>;

constexpr std::size_t MOST_ENDS = 1000;

bool is_finite(C z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

// How far z has got, on a scale where it goes up by about as much at each step. Any scale without
// jumps gives smooth steps: where one place takes a step more than its neighbour, the first is just
// below the limit and the other just above.
double height(C z) { return flt::log1p(flt::log1p(flt::abs(z))); }

class Repeater {
public:
    Repeater(const Repeated& f, const std::vector<double>& xs, const std::vector<double>& ys, float* out, C* rest)
        : f_(f), xs_(xs), ys_(ys), out_(out), rest_(rest), limit_(height(100)) {}

    // The places from a to b, counted row by row.
    void operator()(std::size_t a, std::size_t b) const {
        std::size_t width = f_.width();
        std::vector<std::size_t> place;
        std::vector<C> z, c, old, next;
        std::vector<double> far, nearest;
        for (std::size_t p = a; p < b; p++) {
            C at(xs_[p % xs_.size()], ys_[p / xs_.size()]);
            if (is_finite(at)) place.push_back(p), z.push_back(at);
            else std::fill(out_ + p * width, out_ + (p + 1) * width, (float)NONE);
        }
        std::size_t n = place.size();
        if (!f_.fixed) {
            c = z;
            if (f_.first) f_.first(n, c.data(), z.data());
            else std::fill(z.begin(), z.end(), C(0));
        }
        old = z;
        nearest.assign(n, std::numeric_limits<double>::infinity());
        if (f_.fixed && traps()) for (std::size_t i = 0; i < n; i++) nearest[i] = trap(z[i]);
        if (f_.settles) far.assign(n, 0);
        else measure(z, c, n, far);
        // Keeps only the places that go on.
        std::size_t kept = 0, check = 8;
        auto keep = [&](std::size_t i, C now, double v) {
            place[kept] = place[i], z[kept] = now, old[kept] = old[i], far[kept] = v, nearest[kept] = nearest[i];
            if (!f_.fixed) c[kept] = c[i];
            kept++;
        };
        for (std::size_t i = 0; i < n; i++) {
            if (!is_finite(z[i])) put(place[i], -1, -1, z[i], nearest[i]);
            else if (!f_.settles && far[i] > 0) put(place[i], 0, 0, z[i], nearest[i]);
            else keep(i, z[i], far[i]);
        }
        n = kept;
        std::vector<double> now;
        for (std::size_t k = 1; k <= f_.most && n; k++) {
            if (f_.alone) check_interrupt();
            run(f_.step, z, c, n, next);
            if (f_.settles) {
                now.resize(n);
                for (std::size_t i = 0; i < n; i++) {
                    double moved = flt::abs(next[i] - z[i]) / std::max(1.0, flt::abs(next[i]));
                    now[i] = moved == 0 ? 700 : flt::log(f_.tolerance / moved);
                }
            } else {
                measure(next, c, n, now);
            }
            kept = 0;
            for (std::size_t i = 0; i < n; i++) {
                C w = next[i];
                if (!is_finite(w)) {            // too large for a float, or there is no such number
                    if (f_.settles) put(place[i], -1, -1, z[i], nearest[i]);
                    else put(place[i], (double)k, (double)k, z[i], nearest[i]);
                    continue;
                }
                if (traps()) nearest[i] = std::min(nearest[i], trap(w));
                if (now[i] > 0) {
                    double low = scaled(far[i]), high = scaled(now[i]);
                    double part = f_.settles && k == 1 ? 1 : low / (low - high);
                    put(place[i], (double)k, (double)(k - 1) + part, w, nearest[i]);
                } else if (w == old[i] && !traps()) {
                    put(place[i], -1, -1, w, nearest[i]);
                } else {
                    keep(i, w, now[i]);
                }
            }
            n = kept;
            if (k == check) std::copy(z.begin(), z.begin() + (std::ptrdiff_t)n, old.begin()), check *= 2;
        }
        for (std::size_t i = 0; i < n; i++) put(place[i], -1, -1, z[i], nearest[i]);
    }

private:
    bool traps() const { return f_.gives == Fractal::point || f_.gives == Fractal::cross || f_.gives == Fractal::circle; }

    double trap(C z) const {
        if (f_.gives == Fractal::cross) return std::min(std::fabs(z.real()), std::fabs(z.imag()));
        return f_.gives == Fractal::circle ? std::fabs(flt::abs(z) - 1) : flt::abs(z);
    }

    void run(const Complexes& g, const std::vector<C>& z, const std::vector<C>& c, std::size_t n,
             std::vector<C>& out) const {
        out.resize(z.size());
        if (f_.fixed) {
            g(n, z.data(), out.data());
            return;
        }
        std::vector<C> in(2 * n);
        for (std::size_t i = 0; i < n; i++) in[2 * i] = z[i], in[2 * i + 1] = c[i];
        g(n, in.data(), out.data());
    }

    // Above 0 for each z that has left. In between it goes up without jumps.
    void measure(const std::vector<C>& z, const std::vector<C>& c, std::size_t n, std::vector<double>& out) const {
        out.resize(n);
        if (f_.stop) {
            std::vector<C> found;
            run(f_.stop, z, c, n, found);
            for (std::size_t i = 0; i < n; i++) out[i] = found[i].real();
        } else {
            for (std::size_t i = 0; i < n; i++) out[i] = height(z[i]) - limit_;
        }
    }

    double scaled(double v) const { return f_.settles || f_.stop ? flt::asinh(v) : v; }

    void put(std::size_t p, double steps, double smooth, C z, double nearest) const {
        float* out = out_ + p * f_.width();
        out[0] = (float)steps, out[1] = (float)smooth;
        if (rest_) rest_[p] = z;
        if (f_.gives == Fractal::last) out[1] = (float)z.real(), out[2] = (float)z.imag();
        else if (traps()) out[2] = (float)nearest;
        else if (f_.width() == 3) out[2] = 0;
    }

    const Repeated& f_;
    const std::vector<double>&xs_, &ys_;
    float* out_;
    C* rest_;                       // where each place ended
    double limit_;
};

// About how far each place is from the set, from how fast the smooth steps change next to it. As in
// escape(), but as if z were squared at each step.
void add_distances(std::vector<float>& out, const std::vector<double>& xs, const std::vector<double>& ys) {
    std::size_t columns = xs.size(), rows = ys.size();
    in_parallel(rows, 5.0 * (double)(columns * rows), [&](std::size_t j) {
        for (std::size_t i = 0; i < columns; i++) {
            float* here = &out[(j * columns + i) * 3];
            if (!(here[0] >= 0)) continue;
            // The slope one way: from both neighbours, or infinite next to the set.
            auto slope = [&](std::size_t at, std::size_t count, std::size_t apart, const std::vector<double>& along) {
                std::size_t back = at ? 1 : 0, on = at + 1 < count ? 1 : 0;
                if (!back && !on) return 0.0;
                const float *a = here - back * apart * 3, *b = here + on * apart * 3;
                if (!(a[0] >= 0) || !(b[0] >= 0)) return std::numeric_limits<double>::infinity();
                return ((double)b[1] - (double)a[1]) / (along[at + on] - along[at - back]);
            };
            double steep = flt::hypot(slope(i, columns, 1, xs), slope(j, rows, columns, ys));
            here[2] = (float)std::min(1e30, 1 / (steep * flt::log(2.0)));
        }
    });
}

}  // namespace

std::vector<float> repeat(const Repeated& f, const std::vector<double>& xs, const std::vector<double>& ys,
                          std::vector<std::complex<double>>& ends) {
    std::size_t count = xs.size() * ys.size();
    std::vector<float> out(count * f.width());
    std::vector<C> rest(f.groups() ? count : 0);
    Repeater all(f, xs, ys, out.data(), f.groups() ? rest.data() : nullptr);
    if (f.alone) {
        all(0, count);
    } else {
        constexpr std::size_t PIECE = 256;
        in_parallel((count + PIECE - 1) / PIECE, 1e3 * (double)count, [&](std::size_t i) {
            all(i * PIECE, std::min(count, (i + 1) * PIECE));
        });
    }
    if (f.gives == Fractal::distance && !f.settles) add_distances(out, xs, ys);
    if (!f.groups() || f.gives == Fractal::last) return out;
    std::size_t before = 0;                 // the last one is most often the right one
    for (std::size_t p = 0; p < count; p++) {
        if (!(out[3 * p] >= 0)) continue;
        C z = rest[p];
        double room = 1e3 * f.tolerance * std::max(1.0, flt::abs(z));
        auto near = [&](std::size_t k) { return k < ends.size() && flt::abs(ends[k] - z) <= room; };
        if (!near(before)) {
            for (before = 0; before < ends.size() && !near(before); before++) {}
            if (before == ends.size() && ends.size() < MOST_ENDS) ends.push_back(z);
        }
        out[3 * p + 2] = (float)before;
    }
    return out;
}

}  // namespace ash
