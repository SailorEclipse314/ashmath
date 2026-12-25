#include "simulate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

#include "parallel.hpp"

namespace ash {
namespace {

constexpr double INFINITE = std::numeric_limits<double>::infinity();

// Counts the time that is left, and the seconds of work.
class Clock {
public:
    explicit Clock(const Run& run) : run_(run), start_(std::chrono::steady_clock::now()) {}

    // The next step, when the system would allow this one. 0 at the end.
    double step(double most) {
        check_interrupt();
        double left = run_.duration - done_;
        if (left <= 1e-12 * run_.duration) return 0;
        if (done_ > 0 && run_.budget > 0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count() > run_.budget)
            return 0;
        if (!(most > 1e-12 * run_.duration)) most = 1e-12 * run_.duration;
        last_ = most >= left;
        return last_ ? left : most < left / 2 ? most : left / 2;   // no tiny step at the end
    }
    void took(double step) { done_ = last_ ? run_.duration : done_ + step; }
    double done() const { return done_; }

private:
    const Run& run_;
    std::chrono::steady_clock::time_point start_;
    double done_ = 0;
    bool last_ = false;
};

// ---------------------------------------------------------------------------
// Gravity
// ---------------------------------------------------------------------------

// Bodies in boxes in boxes, after Barnes and Hut. The boxes are listed so that what is inside
// one comes right after it.
template <std::size_t D>
class Tree {
public:
    Tree(const double* places, const std::vector<double>& masses) : order_(masses.size()), places_(places), masses_(masses) {
        for (std::size_t i = 0; i < order_.size(); i++) order_[i] = i;
        std::array<double, D> low, high;
        low.fill(INFINITE), high.fill(-INFINITE);
        for (std::size_t i = 0; i < order_.size(); i++)
            for (std::size_t d = 0; d < D; d++) {
                double x = places[i * D + d];
                if (!std::isfinite(x)) throw std::range_error("a body got infinitely far away");
                low[d] = std::min(low[d], x), high[d] = std::max(high[d], x);
            }
        double size = 0;
        for (std::size_t d = 0; d < D; d++) size = std::max(size, high[d] - low[d]);
        std::array<double, D> middle;
        for (std::size_t d = 0; d < D; d++) middle[d] = (low[d] + high[d]) / 2;
        boxes_.reserve(order_.size());
        build(0, order_.size(), middle, size, 0);
    }

    // Calls pull(mass, way to it, square of the distance) for what acts on body i.
    template <class F>
    void visit(std::size_t i, double opening, F pull) const {
        const double* x = places_ + i * D;
        for (std::size_t k = 0; k < boxes_.size();) {
            const Box& box = boxes_[k];
            std::array<double, D> way;
            double far = 0;
            for (std::size_t d = 0; d < D; d++) way[d] = box.center[d] - x[d], far += way[d] * way[d];
            if (box.size * box.size < opening * opening * far) {
                pull(box.mass, way, far);
                k = box.next;
                continue;
            }
            if (box.leaf)
                for (std::size_t j = box.from; j < box.to; j++) {
                    std::size_t other = order_[j];
                    if (other == i) continue;
                    double r = 0;
                    for (std::size_t d = 0; d < D; d++) way[d] = places_[other * D + d] - x[d], r += way[d] * way[d];
                    pull(masses_[other], way, r);
                }
            k = box.leaf ? box.next : k + 1;
        }
    }

private:
    struct Box {
        std::array<double, D> center{};    // of mass
        double mass = 0, size = 0;
        std::size_t next = 0, from = 0, to = 0;
        bool leaf = false;
    };

    std::size_t build(std::size_t from, std::size_t to, std::array<double, D> middle, double size, int depth) {
        std::size_t me = boxes_.size();
        boxes_.emplace_back();
        Box box;
        box.size = size, box.from = from, box.to = to;
        box.leaf = to - from <= 8 || depth > 50;
        std::array<double, D> plain{};
        for (std::size_t j = from; j < to; j++) {
            std::size_t i = order_[j];
            box.mass += masses_[i];
            for (std::size_t d = 0; d < D; d++)
                box.center[d] += masses_[i] * places_[i * D + d], plain[d] += places_[i * D + d];
        }
        for (std::size_t d = 0; d < D; d++)
            box.center[d] = box.mass > 0 ? box.center[d] / box.mass : plain[d] / (double)std::max<std::size_t>(1, to - from);
        if (!box.leaf) {
            auto part = [&](std::size_t i) {
                std::size_t k = 0;
                for (std::size_t d = 0; d < D; d++) k |= (std::size_t)(places_[i * D + d] > middle[d]) << d;
                return k;
            };
            std::sort(order_.begin() + (std::ptrdiff_t)from, order_.begin() + (std::ptrdiff_t)to,
                      [&](std::size_t a, std::size_t b) { auto p = part(a), q = part(b); return p != q ? p < q : a < b; });
            for (std::size_t j = from; j < to;) {
                std::size_t k = part(order_[j]), end = j;
                while (end < to && part(order_[end]) == k) end++;
                std::array<double, D> inside = middle;
                for (std::size_t d = 0; d < D; d++) inside[d] += (k >> d & 1 ? 1 : -1) * size / 4;
                build(j, end, inside, size / 2, depth + 1);
                j = end;
            }
        }
        box.next = boxes_.size();
        boxes_[me] = box;
        return me;
    }

    std::vector<std::size_t> order_;
    const double* places_;
    const std::vector<double>& masses_;
    std::vector<Box> boxes_;
};

constexpr std::size_t MANY = 256;      // bodies, from where the work is shared between cores

template <std::size_t D>
class Attraction {
public:
    Attraction(const Gravity& g, const double* places) : g_(g), x_(places), n_(g.masses.size()), a(n_ * D), soft_(g.softening * g.softening) {}

    bool tree() const { return g_.opening > 0 && soft_ > 0 && n_ > MANY; }

    // Works out the accelerations, and returns the square of the shortest time in which much changes.
    double work_out() {
        std::fill(a.begin(), a.end(), 0.0);
        if (tree()) return with_tree();
        if (n_ > MANY) return shared();
        double fastest = INFINITE;
        for (std::size_t i = 0; i < n_; i++)
            for (std::size_t j = 0; j < i; j++) {
                double way[D], r = soft_;
                for (std::size_t d = 0; d < D; d++) way[d] = x_[j * D + d] - x_[i * D + d], r += way[d] * way[d];
                double pull = g_.masses[i] + g_.masses[j];
                if (!(pull > 0)) continue;
                double cube = r * std::sqrt(r), f = g_.G / cube;
                fastest = std::min(fastest, cube / (g_.G * pull));
                for (std::size_t d = 0; d < D; d++) {
                    a[i * D + d] += g_.masses[j] * f * way[d];
                    a[j * D + d] -= g_.masses[i] * f * way[d];
                }
            }
        return fastest;
    }

    double energy() {
        std::vector<double> parts(n_);
        std::unique_ptr<Tree<D>> tree_;
        if (tree()) tree_ = std::make_unique<Tree<D>>(x_, g_.masses);
        pieces(tree_ ? 2000.0 : 3.0 * (double)n_, [&](std::size_t i) {
            double sum = 0;
            if (tree_)
                tree_->visit(i, g_.opening, [&](double m, const std::array<double, D>&, double r) { sum += m / std::sqrt(r + soft_); });
            else
                for (std::size_t j = 0; j < i; j++) {
                    double r = soft_;
                    for (std::size_t d = 0; d < D; d++) { double w = x_[j * D + d] - x_[i * D + d]; r += w * w; }
                    sum += 2 * g_.masses[j] / std::sqrt(r);
                }
            parts[i] = g_.masses[i] > 0 ? -g_.G * g_.masses[i] * sum / 2 : 0;
        });
        double total = 0;
        for (double p : parts) total += p;
        return total;
    }

private:
    template <class F>
    void pieces(double nanoseconds, F f) {
        std::size_t jobs = (n_ + 63) / 64;
        in_parallel(jobs, nanoseconds * (double)n_, [&](std::size_t k) {
            for (std::size_t i = k * 64; i < std::min(n_, (k + 1) * 64); i++) f(i);
        });
    }

    double shared() {
        std::vector<double> fastest(n_, INFINITE);
        pieces(3.0 * (double)n_, [&](std::size_t i) {
            double sum[D] = {}, best = 0;
            for (std::size_t j = 0; j < n_; j++) {
                if (j == i) continue;
                double way[D], r = soft_;
                for (std::size_t d = 0; d < D; d++) way[d] = x_[j * D + d] - x_[i * D + d], r += way[d] * way[d];
                double f = 1 / (r * std::sqrt(r));
                best = std::max(best, f * (g_.masses[i] + g_.masses[j]));
                for (std::size_t d = 0; d < D; d++) sum[d] += g_.masses[j] * f * way[d];
            }
            for (std::size_t d = 0; d < D; d++) a[i * D + d] = g_.G * sum[d];
            fastest[i] = 1 / (g_.G * best);
        });
        return *std::min_element(fastest.begin(), fastest.end());
    }

    double with_tree() {
        Tree<D> tree(x_, g_.masses);
        std::vector<double> fastest(n_, INFINITE);
        pieces(3000, [&](std::size_t i) {
            double sum[D] = {}, size = 0;
            tree.visit(i, g_.opening, [&](double m, const std::array<double, D>& way, double r) {
                r += soft_;
                double f = m / (r * std::sqrt(r));
                for (std::size_t d = 0; d < D; d++) sum[d] += f * way[d];
            });
            for (std::size_t d = 0; d < D; d++) a[i * D + d] = g_.G * sum[d], size += sum[d] * sum[d];
            fastest[i] = g_.softening / (g_.G * std::sqrt(size));
        });
        return *std::min_element(fastest.begin(), fastest.end());
    }

    const Gravity& g_;
    const double* x_;
    std::size_t n_;

public:
    std::vector<double> a;

private:
    double soft_;
};

template <std::size_t D>
double gravity(const Gravity& g, std::vector<double>& state, const Run& run) {
    std::size_t n = g.masses.size() * D;
    double *x = state.data(), *v = x + n;
    Attraction<D> pull(g, x);
    // Yoshida's method of order 4: three leaps, the middle one backwards.
    const double c = std::cbrt(2.0), w1 = 1 / (2 - c), w0 = -c / (2 - c);
    const std::vector<double> leaps = pull.tree() ? std::vector<double>{1} : std::vector<double>{w1, w0, w1};
    auto kick = [&](double h) {
        for (std::size_t i = 0; i < n; i++)
            if (g.fixed[i / D] == 0) v[i] += h * pull.a[i];
    };
    Clock clock(run);
    double fastest = pull.work_out();
    while (double h = clock.step(run.accuracy * std::sqrt(fastest))) {
        for (double w : leaps) {
            kick(h * w / 2);
            for (std::size_t i = 0; i < n; i++) x[i] += h * w * v[i];
            fastest = pull.work_out();
            kick(h * w / 2);
        }
        clock.took(h);
    }
    return clock.done();
}

// ---------------------------------------------------------------------------
// Balls
// ---------------------------------------------------------------------------

// The pairs of balls that are closer than their radii and `room` allow.
void near_pairs(const Balls& b, const double* x, double room, std::vector<std::pair<std::uint32_t, std::uint32_t>>& pairs) {
    const std::size_t n = b.radii.size(), D = b.dimensions;
    pairs.clear();
    auto look = [&](std::size_t i, std::size_t j) {
        double far = 0, reach = b.radii[i] + b.radii[j] + room;
        for (std::size_t d = 0; d < D; d++) { double w = x[i * D + d] - x[j * D + d]; far += w * w; }
        if (far < reach * reach) pairs.emplace_back((std::uint32_t)std::min(i, j), (std::uint32_t)std::max(i, j));
    };
    if (n < 40) {
        for (std::size_t j = 1; j < n; j++) for (std::size_t i = 0; i < j; i++) look(i, j);
        std::sort(pairs.begin(), pairs.end());
        return;
    }
    // Cells as wide as the largest pair, so that only those next to each other count.
    double cell = 2 * *std::max_element(b.radii.begin(), b.radii.end()) + room;
    std::array<double, 3> low{};
    std::array<std::size_t, 3> counts{1, 1, 1};
    double all = 1;
    std::array<double, 3> size{};
    for (std::size_t d = 0; d < D; d++) {
        double high = -INFINITE;
        low[d] = INFINITE;
        for (std::size_t i = 0; i < n; i++) low[d] = std::min(low[d], x[i * D + d]), high = std::max(high, x[i * D + d]);
        if (!std::isfinite(high - low[d])) throw std::range_error("a ball got infinitely far away");
        size[d] = high - low[d];
    }
    for (;; cell *= 2) {
        all = 1;
        for (std::size_t d = 0; d < D; d++) all *= std::floor(size[d] / cell) + 1;
        if (all <= 8.0 * (double)n + 1000) break;
    }
    for (std::size_t d = 0; d < D; d++) counts[d] = (std::size_t)(size[d] / cell) + 1;
    auto place = [&](std::size_t i, std::size_t d) { return std::min(counts[d] - 1, (std::size_t)((x[i * D + d] - low[d]) / cell)); };
    std::vector<std::uint32_t> starts((std::size_t)all + 1), where(n), sorted(n);
    for (std::size_t i = 0; i < n; i++) {
        std::size_t k = 0;
        for (std::size_t d = D; d-- > 0;) k = k * counts[d] + place(i, d);
        where[i] = (std::uint32_t)k;
        starts[k + 1]++;
    }
    for (std::size_t k = 1; k < starts.size(); k++) starts[k] += starts[k - 1];
    std::vector<std::uint32_t> next(starts.begin(), starts.end() - 1);
    for (std::size_t i = 0; i < n; i++) sorted[next[where[i]]++] = (std::uint32_t)i;
    for (std::size_t i = 0; i < n; i++) {
        std::array<std::size_t, 3> from{}, to{};
        for (std::size_t d = 0; d < D; d++) {
            std::size_t p = place(i, d);
            from[d] = p ? p - 1 : 0, to[d] = std::min(counts[d] - 1, p + 1);
        }
        for (std::size_t c = from[2]; c <= to[2]; c++)
            for (std::size_t r = from[1]; r <= to[1]; r++)
                for (std::size_t k = (c * counts[1] + r) * counts[0] + from[0], end = k + to[0] - from[0]; k <= end; k++)
                    for (std::uint32_t s = starts[k]; s < starts[k + 1]; s++)
                        if (sorted[s] < i) look(sorted[s], i);
    }
    std::sort(pairs.begin(), pairs.end());
}

// A ball at x with speed v that may have gone through a wall at `wall` during the last step. All
// are measured towards the wall. Returns the speed that the wall took.
double at_wall(double& x, double& v, double wall, double pull, double bounce) {
    double deep = x - wall;
    if (deep <= 0 || v <= 0) return 0;
    // When it was there, and how fast it was then.
    double hit = std::sqrt(std::max(0.0, v * v - 2 * pull * deep)), since = 2 * deep / (v + hit);
    double back = bounce * hit;
    x = wall - std::max(0.0, back * since - pull * since * since / 2);
    double after = -back + pull * since;
    if (bounce < 1 && pull > 0 && after >= 0) x = wall, after = 0;     // it lies still
    v = after;
    return hit + back;
}

}  // namespace

double run_balls(Balls& b, std::vector<double>& state, const Run& run) {
    const std::size_t n = b.masses.size(), D = b.dimensions;
    double *x = state.data(), *v = x + n * D;
    std::vector<double> light(n);           // 1/mass, and 0 for what nothing can move
    for (std::size_t i = 0; i < n; i++) light[i] = b.fixed[i] != 0 ? 0 : 1 / b.masses[i];
    const double small = n ? *std::min_element(b.radii.begin(), b.radii.end()) : 1;
    double heavy = 0;
    for (double g : b.gravity) heavy += g * g;
    heavy = std::sqrt(heavy);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
    // Balls that lie on each other: pushes from the walls must get to all of them in each step.
    const bool piles = b.bounce < 1 && heavy > 0;
    auto stop_at_walls = [&](double h) {
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t d = 0; d < D && light[i] > 0; d++) {
                double place = x[i * D + d], &speed = v[i * D + d], near = 1e-3 * small;
                bool low = speed < 0 && place - b.radii[i] <= b.box[2 * d] + near;
                bool high = speed > 0 && place + b.radii[i] >= b.box[2 * d + 1] - near;
                if (low || high) speed *= std::abs(speed) < 4 * heavy * h ? 0 : -b.bounce;
            }
    };
    std::vector<double> height(n);
    std::vector<char> held(n);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> order;
    // From the bottom up, those that lie on others which can't fall may not move into them.
    auto settle = [&] {
        for (std::size_t i = 0; i < n; i++) {
            height[i] = 0, held[i] = light[i] == 0;
            for (std::size_t d = 0; d < D; d++) {
                const double g = b.gravity[d] / heavy, place = x[i * D + d];
                height[i] -= g * place;
                double away = g > 0 ? b.box[2 * d + 1] - place : place - b.box[2 * d];
                if (std::abs(g) > 0.5 && away - b.radii[i] <= 1e-3 * small) held[i] = 1;
            }
        }
        order = pairs;
        for (auto& [i, j] : order)
            if (height[j] < height[i]) std::swap(i, j);
        std::sort(order.begin(), order.end(), [&](const auto& p, const auto& q) {
            return height[p.first] != height[q.first] ? height[p.first] < height[q.first] : p < q;
        });
        for (auto [i, j] : order) {
            double way[3], far = 0, along = 0, reach = b.radii[i] + b.radii[j];
            for (std::size_t d = 0; d < D; d++) way[d] = x[j * D + d] - x[i * D + d], far += way[d] * way[d];
            far = std::sqrt(far);
            if (!held[i] || !(far > 0) || far > reach) continue;
            for (std::size_t d = 0; d < D; d++) way[d] /= far, along += way[d] * (v[j * D + d] - v[i * D + d]);
            const double deep = 0.2 * std::max(0.0, reach - far - 1e-3 * small);
            for (std::size_t d = 0; d < D && light[j] > 0; d++) {
                x[j * D + d] += deep * way[d];
                if (along < 0) v[j * D + d] -= along * way[d];
            }
            if (height[j] - height[i] > 0.1 * far) held[j] = 1;
        }
    };
    Clock clock(run);
    for (;;) {
        double fast = 0;
        for (std::size_t i = 0; i < n; i++) {
            double s = 0;
            for (std::size_t d = 0; d < D; d++) s += v[i * D + d] * v[i * D + d];
            fast = std::max(fast, s);
        }
        fast = std::sqrt(fast);
        double most = run.accuracy * small / (fast + std::sqrt(heavy * small) + 1e-300);
        double h = clock.step(most);
        if (h == 0) break;
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t d = 0; d < D; d++) {
                double g = light[i] > 0 ? b.gravity[d] : 0;
                x[i * D + d] += h * (v[i * D + d] + g * h / 2);
                v[i * D + d] += h * g;
            }
        auto walls = [&] {
            for (std::size_t i = 0; i < n; i++) {
                if (light[i] == 0) continue;
                for (std::size_t d = 0; d < D; d++) {
                    double &place = x[i * D + d], &speed = v[i * D + d];
                    // Seen from the wall, which may move.
                    const double low = b.moving[2 * d], high = b.moving[2 * d + 1];
                    double back = -place, away = low - speed;
                    double took = at_wall(back, away, -(b.box[2 * d] + b.radii[i]), -b.gravity[d], b.bounce);
                    if (took > 0) place = -back, speed = low - away;
                    double ahead = speed - high;
                    const double other = at_wall(place, ahead, b.box[2 * d + 1] - b.radii[i], b.gravity[d], b.bounce);
                    if (other > 0) speed = ahead + high, took += other;
                    b.push += took * b.masses[i];
                }
            }
        };
        for (std::size_t k = 0; k < 2 * D; k++) b.box[k] += b.moving[k] * h;
        walls();
        near_pairs(b, x, 2 * small * run.accuracy, pairs);
        // One hit may cause the next, as in a row of balls that touch.
        for (int round = 0; round < 20; round++) {
            bool any = false;
            for (auto [i, j] : pairs) {
                double both = light[i] + light[j];
                if (both == 0) continue;
                const double reach = b.radii[i] + b.radii[j];
                double way[3], speed[3], far = 0, along = 0, quick = 0;
                for (std::size_t d = 0; d < D; d++) {
                    way[d] = x[j * D + d] - x[i * D + d], speed[d] = v[j * D + d] - v[i * D + d];
                    far += way[d] * way[d], along += way[d] * speed[d], quick += speed[d] * speed[d];
                }
                if (far > reach * reach * (1 + 1e-12) || along >= 0) continue;
                // They touched `since` ago, when |way - speed*since| = reach.
                double root = along * along - quick * (far - reach * reach);
                double since = root > 0 ? (along + std::sqrt(root)) / quick : 0;
                since = since > 0 && since <= 1.01 * h ? since : 0;
                double size = 0, hit = 0;
                for (std::size_t d = 0; d < D; d++) way[d] -= speed[d] * since, size += way[d] * way[d];
                size = std::sqrt(size);
                if (!(size > 0)) continue;
                for (std::size_t d = 0; d < D; d++) way[d] /= size, hit -= way[d] * speed[d];
                if (!(hit > 0)) continue;
                double bounce = b.bounce < 1 && hit < 4 * heavy * h ? 0 : b.bounce;     // those that lie still
                double push = (1 + bounce) * hit / both;
                for (std::size_t d = 0; d < D; d++) {
                    double di = -push * light[i] * way[d], dj = push * light[j] * way[d];
                    v[i * D + d] += di, v[j * D + d] += dj;
                    x[i * D + d] += di * since, x[j * D + d] += dj * since;
                }
                any = true;
                b.hits += hit > (piles ? 4 * heavy * h : 1e-9 * fast);
            }
            if (piles) stop_at_walls(h);
            if (!any) break;
        }
        if (piles) settle();
        if (b.bounce < 1 || heavy > 0)         // balls that lie on each other may not sink in
            for (auto [i, j] : pairs) {
                double both = light[i] + light[j], far = 0;
                if (both == 0) continue;
                for (std::size_t d = 0; d < D; d++) { double w = x[j * D + d] - x[i * D + d]; far += w * w; }
                far = std::sqrt(far);
                double deep = b.radii[i] + b.radii[j] - far;
                if (!(deep > 1e-3 * small) || !(far > 0)) continue;
                for (std::size_t d = 0; d < D; d++) {
                    double w = (x[j * D + d] - x[i * D + d]) / far * 0.4 * (deep - 1e-3 * small) / both;
                    x[i * D + d] -= w * light[i], x[j * D + d] += w * light[j];
                }
            }
        for (std::size_t i = 0; i < n; i++)      // a push may have moved one into a wall
            for (std::size_t d = 0; d < D && light[i] > 0; d++) {
                double low = b.box[2 * d] + b.radii[i], high = b.box[2 * d + 1] - b.radii[i];
                if (v[i * D + d] == 0 || b.bounce < 1) x[i * D + d] = std::max(low, std::min(high, x[i * D + d]));
            }
        clock.took(h);
    }
    return clock.done();
}

double run_gravity(const Gravity& g, std::vector<double>& state, const Run& run) {
    return g.dimensions == 2 ? gravity<2>(g, state, run) : gravity<3>(g, state, run);
}

double gravity_energy(const Gravity& g, const std::vector<double>& state) {
    return g.dimensions == 2 ? Attraction<2>(g, state.data()).energy() : Attraction<3>(g, state.data()).energy();
}

// ---------------------------------------------------------------------------
// Springs
// ---------------------------------------------------------------------------

double run_springs(const Springs& s, std::vector<double>& state, const Run& run) {
    const std::size_t n = s.masses.size(), D = s.dimensions, many = s.lengths.size();
    double *x = state.data(), *v = x + n * D;
    std::vector<double> force(n * D), hard(n);
    std::vector<std::size_t> ends(s.ends.begin(), s.ends.end());
    for (std::size_t k = 0; k < many; k++)
        hard[ends[2 * k]] += s.stiffness[k], hard[ends[2 * k + 1]] += s.stiffness[k];
    double quick = 1e-300;                    // the square of the fastest frequency, and of the damping
    for (std::size_t i = 0; i < n; i++)
        if (s.fixed[i] == 0) quick = std::max(quick, 2 * hard[i] / s.masses[i]);
    const double slow = 1 / (std::sqrt(quick) + s.damping * quick);
    auto pull = [&] {
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t d = 0; d < D; d++) force[i * D + d] = s.gravity[d];
        for (std::size_t k = 0; k < many; k++) {
            std::size_t i = ends[2 * k], j = ends[2 * k + 1];
            double way[3], far = 0, along = 0;
            for (std::size_t d = 0; d < D; d++) way[d] = x[j * D + d] - x[i * D + d], far += way[d] * way[d];
            far = std::sqrt(far);
            if (!(far > 0)) continue;
            for (std::size_t d = 0; d < D; d++) way[d] /= far, along += way[d] * (v[j * D + d] - v[i * D + d]);
            double f = s.stiffness[k] * (far - s.lengths[k] + s.damping * along);
            for (std::size_t d = 0; d < D; d++) {
                force[i * D + d] += f * way[d] / s.masses[i];
                force[j * D + d] -= f * way[d] / s.masses[j];
            }
        }
    };
    auto kick = [&](double h) {
        double keep = std::exp(-s.drag * h);
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t d = 0; d < D && s.fixed[i] == 0; d++) v[i * D + d] = v[i * D + d] * keep + h * force[i * D + d];
    };
    Clock clock(run);
    pull();
    const double falls = std::isfinite(s.floor) ? 1 / 100.0 : INFINITE;     // so that it notices the floor
    while (double h = clock.step(std::min(run.accuracy * slow, falls))) {
        kick(h / 2);
        for (std::size_t i = 0; i < n * D; i++) x[i] += h * v[i];
        for (std::size_t i = 0; i < n; i++) {
            double &height = x[i * D + D - 1], &speed = v[i * D + D - 1];
            if (height >= s.floor || s.fixed[i] != 0) continue;
            height = s.floor;
            if (speed >= 0) continue;
            double push = -speed * (1 + s.bounce), across = 0;
            speed *= -s.bounce;
            for (std::size_t d = 0; d + 1 < D; d++) across += v[i * D + d] * v[i * D + d];
            double keep = across > 0 ? std::max(0.0, 1 - s.friction * push / std::sqrt(across)) : 0;
            for (std::size_t d = 0; d + 1 < D; d++) v[i * D + d] *= keep;
        }
        pull();
        kick(h / 2);
        clock.took(h);
    }
    return clock.done();
}

// ---------------------------------------------------------------------------
// Pendulums
// ---------------------------------------------------------------------------

namespace {

// How fast the angles and speeds of one pendulum change. below[i] is the mass from link i on.
void swing(const Pendulums& p, const std::vector<double>& below, const double* y, double* out, std::vector<double>& m) {
    const std::size_t n = p.lengths.size();
    const double *angle = y, *spin = y + n;
    m.resize(n * (n + 1));
    for (std::size_t i = 0; i < n; i++) {
        double right = -p.gravity * below[i] * std::sin(angle[i]);
        for (std::size_t j = 0; j < n; j++) {
            double mass = below[std::max(i, j)] * p.lengths[j], between = angle[i] - angle[j];
            m[i * (n + 1) + j] = mass * std::cos(between);
            right -= mass * std::sin(between) * spin[j] * spin[j];
        }
        m[i * (n + 1) + n] = right;
    }
    for (std::size_t k = 0; k < n; k++) {                 // Gauss, with the largest number first
        std::size_t best = k;
        for (std::size_t i = k + 1; i < n; i++)
            if (std::abs(m[i * (n + 1) + k]) > std::abs(m[best * (n + 1) + k])) best = i;
        if (best != k)
            for (std::size_t j = k; j <= n; j++) std::swap(m[k * (n + 1) + j], m[best * (n + 1) + j]);
        for (std::size_t i = k + 1; i < n; i++) {
            double f = m[i * (n + 1) + k] / m[k * (n + 1) + k];
            for (std::size_t j = k + 1; j <= n; j++) m[i * (n + 1) + j] -= f * m[k * (n + 1) + j];
        }
    }
    for (std::size_t i = n; i-- > 0;) {
        double sum = m[i * (n + 1) + n];
        for (std::size_t j = i + 1; j < n; j++) sum -= m[i * (n + 1) + j] * out[n + j];
        out[n + i] = sum / m[i * (n + 1) + i];
    }
    for (std::size_t i = 0; i < n; i++) out[i] = spin[i], out[n + i] -= p.friction * spin[i];
}

}  // namespace

double run_pendulums(const Pendulums& p, std::vector<double>& state, const Run& run) {
    const std::size_t n = p.lengths.size(), copies = state.size() / (2 * n);
    std::vector<double> below(n);
    for (std::size_t i = n; i-- > 0;) below[i] = p.masses[i] + (i + 1 < n ? below[i + 1] : 0);
    double shortest = *std::min_element(p.lengths.begin(), p.lengths.end()), heavy = 1;
    // A light link that holds heavy ones swings faster than on its own.
    for (std::size_t i = 0; i < n; i++) heavy = std::max(heavy, below[i] / p.masses[i]);
    Clock clock(run);
    for (;;) {
        double fast = 0;
        for (std::size_t k = 0; k < copies; k++)
            for (std::size_t i = 0; i < n; i++) fast = std::max(fast, std::abs(state[(2 * k + 1) * n + i]));
        if (!std::isfinite(fast)) throw std::range_error("the pendulum got infinitely fast");
        double h = clock.step(run.accuracy / (std::sqrt(std::abs(p.gravity) * heavy / shortest) + fast + p.friction + 1e-300));
        if (h == 0) break;
        const std::size_t jobs = (copies + 7) / 8;
        in_parallel(jobs, (double)copies * 200 * (double)(n * n), [&](std::size_t job) {
            std::vector<double> m, k1(2 * n), k2(2 * n), k3(2 * n), k4(2 * n), at(2 * n);
            for (std::size_t c = job * 8; c < std::min(copies, job * 8 + 8); c++) {
                double* y = state.data() + 2 * n * c;
                auto move = [&](const std::vector<double>& k, double t) {
                    for (std::size_t i = 0; i < 2 * n; i++) at[i] = y[i] + t * k[i];
                };
                swing(p, below, y, k1.data(), m);
                move(k1, h / 2), swing(p, below, at.data(), k2.data(), m);
                move(k2, h / 2), swing(p, below, at.data(), k3.data(), m);
                move(k3, h), swing(p, below, at.data(), k4.data(), m);
                for (std::size_t i = 0; i < 2 * n; i++) y[i] += h / 6 * (k1[i] + 2 * (k2[i] + k3[i]) + k4[i]);
            }
        });
        clock.took(h);
    }
    return clock.done();
}

// ---------------------------------------------------------------------------
// Heat
// ---------------------------------------------------------------------------

// Long steps made of many small ones, by the method RKL2 of Meyer, Balsara and Aslam (2014): s small ones
// go about s*s/4 times as far as one that is just stable. Here the accuracy is the longest step, as a time.
double run_heat(const Heat& h, std::vector<double>& u, const Run& run) {
    const std::size_t nx = h.columns, ny = h.rows, n = nx * ny;
    double quick = 0;                         // no eigenvalue is above this
    for (std::size_t j = 0, i = 0; j < ny; j++)
        for (std::size_t c = 0; c < nx; c++, i++) {
            if (h.capacity[i] == 0) continue;
            double all = h.loss[i] / 2;
            if (c > 0) all += h.across[i - 1];
            if (c + 1 < nx) all += h.across[i];
            if (j > 0) all += h.up[i - nx];
            if (j + 1 < ny) all += h.up[i];
            quick = std::max(quick, 2 * all / h.capacity[i]);
        }
    std::vector<double> back(n);
    for (std::size_t i = 0; i < n; i++) back[i] = h.capacity[i] > 0 ? 1 / h.capacity[i] : 0;
    auto rate = [&](const std::vector<double>& u, std::vector<double>& out) {
        in_parallel(ny, 4.0 * (double)n, [&](std::size_t j) {
            for (std::size_t c = 0, i = j * nx; c < nx; c++, i++) {
                double flow = h.source[i] + h.loss[i] * (h.outside - u[i]);
                if (c > 0) flow += h.across[i - 1] * (u[i - 1] - u[i]);
                if (c + 1 < nx) flow += h.across[i] * (u[i + 1] - u[i]);
                if (j > 0) flow += h.up[i - nx] * (u[i - nx] - u[i]);
                if (j + 1 < ny) flow += h.up[i] * (u[i + nx] - u[i]);
                out[i] = flow * back[i];
            }
        });
    };
    std::vector<double> first(n), now(n), before(n), last(n), next(n);
    Clock clock(run);
    const double stable = quick > 0 ? 2 / quick : INFINITE;
    // The steps that it takes for the time that is left, but at most 31 in one long one.
    while (double t = clock.step(std::min(run.accuracy, stable * (31 * 31 + 31 - 2) / 4.0))) {
        int s = 3;
        while (stable * (s * s + s - 2) / 4.0 < t * (1 - 1e-12)) s += 2;
        const double w = 4.0 / (s * s + s - 2);
        auto b = [](int j) { return j < 2 ? 1 / 3.0 : (j * j + j - 2.0) / (2.0 * j * (j + 1)); };
        rate(u, first);
        before = u;
        for (std::size_t i = 0; i < n; i++) last[i] = u[i] + w / 3 * t * first[i];
        for (int j = 2; j <= s; j++) {
            const double mu = (2.0 * j - 1) / j * b(j) / b(j - 1), nu = -(j - 1.0) / j * b(j) / b(j - 2);
            const double part = mu * w * t, old = -(1 - b(j - 1)) * part, rest = 1 - mu - nu;
            rate(last, now);
            for (std::size_t i = 0; i < n; i++)
                next[i] = mu * last[i] + nu * before[i] + rest * u[i] + part * now[i] + old * first[i];
            before.swap(last), last.swap(next);
        }
        u.swap(last);
        clock.took(t);
    }
    return clock.done();
}

}  // namespace ash
