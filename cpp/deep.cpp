#include "deep.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double CLOSE = 0x1p-24;      // how much a jump may change a difference, compared to its size
constexpr std::size_t MORE = 100;      // as in fractal.cpp

struct Pair {
    double x = 0, y = 0;
};

Pair operator+(Pair a, Pair b) { return {a.x + b.x, a.y + b.y}; }
Pair operator*(Pair a, Pair b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
Pair operator*(double a, Pair b) { return {a * b.x, a * b.y}; }
double size2(Pair z) { return z.x * z.x + z.y * z.y; }
double size(Pair z) { return flt::hypot(z.x, z.y); }          // these can be too small to be squared

Pair raised(Pair z, int power) {
    Pair r{1, 0};
    for (; power > 0; power--) r = r * z;
    return r;
}

double trap(Fractal::Gives gives, Pair z) {
    if (gives == Fractal::cross) return std::min(std::fabs(z.x), std::fabs(z.y));
    double r = std::sqrt(size2(z));
    return gives == Fractal::circle ? std::fabs(r - 1) : r;
}

// Many steps as one: a difference d becomes a*d + b*(difference of c), if d is at most `most`.
struct Jump {
    Pair a, b;
    double most = 0, nearest = INF;    // nearest: what the path has for the traps in these steps
};

// A path with jumps of 1, 2, 4, ... steps. Those of 2**k steps start at 0, 2**k, 2*2**k, ...
class Road {
public:
    Road(const DeepFractal::Path& path, const Fractal& f, double widest) : gives_(f.gives) {
        for (auto z : path) z_.push_back({z.real(), z.imag()});
        int power = (int)f.power;
        std::vector<Jump> one(z_.size() - 1);
        for (std::size_t i = 0; i < one.size(); i++) {
            one[i].a = f.power * raised(z_[i], power - 1);
            one[i].b = {f.fixed ? 0.0 : 1.0, 0};
            // The next part of (z + d)**n - z**n is (n - 1)/2 * d/z times as large as the first.
            one[i].most = CLOSE * size(z_[i]) * 2 / (power - 1);
            one[i].nearest = trap(gives_, z_[i + 1]);
        }
        levels_.push_back(std::move(one));
        while (levels_.back().size() > 1) {
            const std::vector<Jump>& half = levels_.back();
            std::vector<Jump> next(half.size() / 2);
            for (std::size_t i = 0; i < next.size(); i++) {
                const Jump &p = half[2 * i], &q = half[2 * i + 1];
                Jump& r = next[i];
                r.a = q.a * p.a;
                r.b = q.a * p.b + q.b;
                r.most = std::min(p.most, (q.most - size(p.b) * widest) / size(p.a));
                r.nearest = std::min(p.nearest, q.nearest);
                if (!(r.most > 0) || !std::isfinite(size(r.a)) || !std::isfinite(size(r.b))) r.most = 0;
            }
            levels_.push_back(std::move(next));
        }
    }

    Pair operator[](std::size_t i) const { return z_[i]; }
    std::size_t last() const { return z_.size() - 1; }

    // The longest jump from step i for a difference of this size, with at most `left` steps, or null.
    const Jump* jump(std::size_t i, double d, std::size_t left, std::size_t& steps) const {
        const Jump* found = nullptr;
        for (std::size_t k = 0; k < levels_.size(); k++) {
            std::size_t many = (std::size_t)1 << k;
            if (many > left || i % many || i / many >= levels_[k].size()) break;
            const Jump& one = levels_[k][i / many];
            if (!(d < one.most)) break;                // a longer one can't work either
            found = &one, steps = many;
        }
        return found;
    }

private:
    Fractal::Gives gives_;
    std::vector<Pair> z_;
    std::vector<std::vector<Jump>> levels_;
};

class DeepRunner {
public:
    DeepRunner(const Fractal& f, const Road& path, const Road& zero, Pair c, double pixel)
        : f_(f), path_(path), zero_(zero), c_(c), pixel_(pixel), power_((int)f.power),
          large_(std::max(2.0, flt::pow(2.0, 1 / (f.power - 1)))) {}

    void operator()(double x, double y, float* out) const {
        Pair at{x, y}, d = f_.fixed ? at : Pair{}, dc = f_.fixed ? Pair{} : at, c = c_ + dc;
        double limit = large_ * large_, other = size2(c), far = std::max(1e12, limit * 1e6);
        bool traps = f_.gives == Fractal::point || f_.gives == Fractal::cross || f_.gives == Fractal::circle;
        bool slopes = f_.gives == Fractal::distance;
        // How z changes with the place, counted in pixels. For x and y together, as these functions are smooth.
        Pair slope{f_.fixed ? pixel_ : 0.0, 0}, more{f_.fixed ? 0.0 : pixel_, 0};
        const Road* road = &path_;
        std::size_t i = 0, k = 0, check = 8;
        Pair old_z{NAN, NAN}, old_d;
        Pair z = (*road)[0] + d;
        double nearest = traps && f_.fixed ? trap(f_.gives, z) : INF, now;
        while (now = size2(z), !(now > limit && now >= other)) {
            if (k == f_.most) return inside(z, nearest, out);
            // The same number again, with all its digits: it goes around forever.
            if (!traps && z.x == old_z.x && z.y == old_z.y && d.x == old_d.x && d.y == old_d.y) return inside(z, nearest, out);
            if (k >= check) old_z = z, old_d = d, check = 2 * k;
            double away = size(d);
            // Close to 0, or without a path to follow, it goes on as a difference from the path of 0. Then
            // d has all of z's digits again.
            if (i == road->last() || (now < 1 && std::sqrt(now) < away)) road = &zero_, i = 0, d = z, away = size(d);
            std::size_t steps = 1;
            if (const Jump* jump = road->jump(i, away, f_.most - k, steps)) {
                d = jump->a * d + jump->b * dc;
                if (slopes) slope = jump->a * slope + jump->b * more;
                if (traps) nearest = std::min(nearest, jump->nearest);
            } else {
                if (slopes) slope = f_.power * raised(z, power_ - 1) * slope + more;
                d = change((*road)[i], z, d) + dc;
            }
            i += steps, k += steps;
            z = (*road)[i] + d;
            if (traps) nearest = std::min(nearest, trap(f_.gives, z));
        }
        out[0] = (float)k;
        if (f_.gives == Fractal::last) {
            out[1] = (float)z.x, out[2] = (float)z.y;
            return;
        }
        std::size_t count = k;
        for (std::size_t n = 0; n < MORE && now < far; n++) {
            Pair next = raised(z, power_) + c;
            double bigger = size2(next);
            if (!std::isfinite(bigger)) break;
            if (slopes) slope = f_.power * raised(z, power_ - 1) * slope + more;
            z = next, now = bigger, count++;
        }
        double logarithm = flt::log(now) / 2;
        out[1] = (float)((double)count - flt::log(logarithm / flt::log(2.0)) / flt::log(f_.power));
        if (traps) out[2] = (float)nearest;
        if (slopes) {
            double far_off = std::sqrt(now) * logarithm / size(slope);
            out[2] = far_off >= 0 ? (float)std::min(far_off, 1e30) : 0.0f;
        }
    }

private:
    // (w + d)**n - w**n, where z = w + d, without losing the digits of d.
    Pair change(Pair w, Pair z, Pair d) const {
        if (power_ == 2) return d * (w + z);
        Pair sum{1, 0}, power{1, 0};
        for (int n = 1; n < power_; n++) {
            power = power * w;
            sum = sum * z + power;
        }
        return d * sum;
    }

    void inside(Pair z, double nearest, float* out) const {
        out[0] = out[1] = -1;
        if (f_.gives == Fractal::last) out[1] = (float)z.x, out[2] = (float)z.y;
        else if (f_.gives == Fractal::distance) out[2] = 0;
        else if (f_.gives != Fractal::smooth) out[2] = (float)nearest;
    }

    const Fractal& f_;
    const Road &path_, &zero_;
    Pair c_;
    double pixel_;
    int power_;
    double large_;
};

}  // namespace

std::vector<float> escape_deep(const Fractal& f, const DeepFractal& paths, const std::vector<double>& xs,
                               const std::vector<double>& ys, double pixel) {
    if (!(f.power >= 2 && f.power <= 64) || f.power != std::floor(f.power) || f.fold || f.most < 1 || !(pixel > 0) ||
        paths.path.size() < 2 || paths.zero.size() == 1)
        throw std::invalid_argument("wrong numbers for a fractal");
    double widest = 0;
    if (!f.fixed) {
        double x = 0, y = 0;
        for (double v : xs) x = std::max(x, std::fabs(v));
        for (double v : ys) y = std::max(y, std::fabs(v));
        widest = flt::hypot(x, y);
    }
    Road path(paths.path, f, widest);
    std::vector<Road> other;
    if (!paths.zero.empty()) other.emplace_back(paths.zero, f, widest);
    DeepRunner one(f, path, other.empty() ? path : other[0], {paths.c.real(), paths.c.imag()}, pixel);
    std::size_t width = f.width();
    std::vector<float> out(xs.size() * ys.size() * width);
    in_parallel(ys.size(), (double)(xs.size() * ys.size()) * 1000, [&](std::size_t j) {
        for (std::size_t i = 0; i < xs.size(); i++) {
            if (i % 64 == 0) check_interrupt();
            one(xs[i], ys[j], &out[(j * xs.size() + i) * width]);
        }
    });
    return out;
}

}  // namespace ash
