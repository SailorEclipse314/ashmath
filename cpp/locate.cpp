// Finding every zero and pole in a rectangle, with proof.
//
// In the disc |t| <= r, f(c + t) is a[0] + a[1] t + a[2] t**2 + ... If one term
// is larger than all others together, say that of t**k, then f has exactly k
// zeros there, by Rouche's theorem (this is also called Pellet's test). The
// rectangle is cut into pieces. Those where f has no zeros are dropped, and
// neighbours that are left are put together. When the test gives the number of
// zeros near such a group, Newton's method closes in on them.

#include "analytic.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

constexpr long long TINY = -15;             // pieces this much smaller aren't cut
constexpr std::size_t MOST_LOOKS = 60000;   // pieces to look at before giving up
constexpr std::size_t MOST_LEFT = 12000;    // pieces of one size
constexpr std::size_t MOST_ROUGH = 500;     // those where f isn't analytic, as on a branch cut

Real from_log10(double x) {   // a bit more than 10**x
    double whole = std::floor(x);
    return Real::from_decimal((long long)(flt::pow(10, x - whole) * 1000) + 2,
                              (long long)whole - 3);
}

// The same discs, seen from a center that is this far from the old one.
Discs moved(const Discs& discs, const Real& distance) {
    Discs r;
    for (const auto& [R, M] : discs.known) {
        Real left = add(R, -distance, SHORT, Round::down);
        if (left.sign() > 0) r.known.emplace_back(std::move(left), M);
    }
    return r;
}

Real distance(const Complex& z, const Complex& w, long long p) {
    return largest(minus(Box::point(z), Box::point(w), p));
}

Real side(const Interval& x) { return add(x.upper, -x.lower, SHORT, Round::up); }

struct Piece {
    Complex center;
    Real radius;
};

Piece disc_around(const Box& z, const Real& scale) {
    long long size = std::max(top_gap(largest(z), scale), 0ll);
    Complex center = middle(z, SHORT + 2 + size);
    Real x = side({center.re, z.re.upper}), x2 = side({z.re.lower, center.re});
    Real y = side({center.im, z.im.upper}), y2 = side({z.im.lower, center.im});
    Real w = compare(x, x2) > 0 ? x : x2, h = compare(y, y2) > 0 ? y : y2;
    Real radius = largest({{w, w}, {h, h}});
    Real least = multiply(scale, power_of_ten(-18), SHORT);
    return {std::move(center), compare(radius, least) > 0 ? radius : least};
}

std::vector<Box> cut(const Box& z, const Real& scale) {
    Complex m = disc_around(z, scale).center;
    Real width = side(z.re), height = side(z.im);
    bool across = compare(multiply(width, 10, SHORT), multiply(height, 7, SHORT)) >= 0;
    bool up = compare(multiply(height, 10, SHORT), multiply(width, 7, SHORT)) >= 0;
    std::vector<Interval> xs{z.re}, ys{z.im};
    if (across) xs = {{z.re.lower, m.re}, {m.re, z.re.upper}};
    if (up) ys = {{z.im.lower, m.im}, {m.im, z.im.upper}};
    std::vector<Box> result;
    for (const Interval& x : xs)
        for (const Interval& y : ys) result.push_back({x, y});
    return result;
}

// Groups of boxes that touch each other, as lists of positions.
std::vector<std::vector<std::size_t>> groups(const std::vector<Box>& boxes) {
    std::vector<std::size_t> order(boxes.size()), parent(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::iota(parent.begin(), parent.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
        return compare(boxes[i].re.lower, boxes[j].re.lower) < 0;
    });
    auto find = [&](std::size_t i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    };
    for (std::size_t i = 0; i < order.size(); i++)
        for (std::size_t j = i + 1; j < order.size(); j++) {
            const Box &z = boxes[order[i]], &w = boxes[order[j]];
            if (compare(w.re.lower, z.re.upper) > 0) break;
            if (overlap(z.im, w.im)) parent[find(order[j])] = find(order[i]);
        }
    std::map<std::size_t, std::vector<std::size_t>> by_parent;
    for (std::size_t i = 0; i < boxes.size(); i++) by_parent[find(i)].push_back(i);
    std::vector<std::vector<std::size_t>> result;
    for (auto& group : by_parent) result.push_back(std::move(group.second));
    return result;
}

Box hull_of(const std::vector<Box>& boxes, const std::vector<std::size_t>& group) {
    Box r = boxes[group[0]];
    for (std::size_t i : group) r = hull(r, boxes[i]);
    return r;
}

// At most the distance from the center to the box.
Real distance_to(const Complex& center, const Box& z, long long p) {
    return smallest(minus(z, Box::point(center), p));
}

bool has_no_zero(const Evaluator& f, const Box& z, const Real& scale) {
    try {
        if (!f.value(z).has_zero()) return true;
    } catch (const std::logic_error&) {
    }
    constexpr std::size_t order = 6;
    Piece disc = disc_around(z, scale);
    try {
        BoxSeries series = f(Box::point(disc.center), order);
        auto test = [&](const std::vector<double>& ratios) {
            Discs discs = find_discs(f, disc.center, disc.radius, ratios);
            return count_in_disc(series, disc.radius, discs.remainder(disc.radius, order + 1)) == 0;
        };
        // Close to several zeros, f is far smaller than the bounds on it in tiny
        // discs. Large ones are better there.
        bool is_small = compare(multiply(disc.radius, 1000, SHORT), scale) < 0;
        return test({1.5, 2, 3, 5, 8}) || (is_small && test({100, 1e4, 1e6, 1e8}));
    } catch (const std::logic_error&) {
        return false;
    }
}

bool is_analytic(const Evaluator& f, const Box& z) {
    try {
        f.value(z);
        return true;
    } catch (const std::logic_error&) {
        return false;
    }
}

class Search {
public:
    Search(const Analytic& f, std::size_t root, const Box& region, long long digits, bool mirrored)
        : f_(f), root_(root), region_(region), digits_(digits), mirrored_(mirrored),
          is_exp_(f.nodes()[root].kind == Analytic::exp) {
        Real width = side(region.re), height = side(region.im);
        scale_ = compare(width, height) > 0 ? width : height;
        if (scale_.is_zero()) {
            Real size = largest(region);
            scale_ = multiply(size.is_zero() ? Real(1) : size, power_of_ten(-10), SHORT);
        }
        tiny_ = multiply(scale_, power_of_ten(TINY), SHORT);
        smallest_goal_ = multiply(scale_, power_of_ten(-2 * digits), SHORT);
    }

    void run() {
        std::vector<Box> pieces{region_};
        std::size_t looks = 0;
        Real size = largest(region_);
        long long away = size.is_zero() ? 0 : std::max(0ll, top_gap(size, scale_));
        for (int level = 0; !pieces.empty(); level++) {
            // exp is never 0, so there it's enough to look at what is inside.
            Evaluator f(f_, is_exp_ ? f_.nodes()[root_].a : root_,
                        30 + 2 * away + 2 * (long long)level);
            looks += pieces.size();
            enum { has_none, may_have, not_analytic };
            std::vector<char> kind(pieces.size());
            in_parallel(pieces.size(), 100e3 * (double)pieces.size(), [&](std::size_t i) {
                bool fine = is_analytic(f, pieces[i]);
                kind[i] = (is_exp_ ? fine : has_no_zero(f, pieces[i], scale_)) ? has_none
                          : fine ? may_have : not_analytic;
            });
            std::vector<Box> left, rough;
            for (std::size_t i = 0; i < pieces.size(); i++)
                if (kind[i] != has_none)
                    (kind[i] == may_have ? left : rough).push_back(std::move(pieces[i]));
            // A branch cut would go on forever, so stop when it's seen well enough.
            std::vector<Box>& place = rough.size() > MOST_ROUGH ? given_up_ : left;
            for (Box& piece : rough) place.push_back(std::move(piece));
            auto together = groups(left);
            if (left.size() > MOST_LEFT || looks > MOST_LOOKS) {
                for (const auto& group : together) unsettled.push_back(hull_of(left, group));
                break;
            }
            pieces.clear();
            enum { cut_up, no_zeros, settled, unknown };
            std::vector<int> outcome(together.size(), cut_up);
            std::vector<Zero> found(together.size());
            in_parallel(together.size(), 1e6 * (double)together.size(), [&](std::size_t i) {
                Box whole = hull_of(left, together[i]);
                bool is_tiny = compare(disc_around(whole, scale_).radius, tiny_) <= 0;
                long long count = settle(f, left, together[i], whole, is_tiny, found[i]);
                outcome[i] = count == 0 ? no_zeros : count > 0 ? settled : is_tiny ? unknown : cut_up;
            });
            for (std::size_t i = 0; i < together.size(); i++) {
                if (outcome[i] == unknown) unsettled.push_back(hull_of(left, together[i]));
                if (outcome[i] == settled && overlap(found[i].where, region_))
                    zeros.push_back(std::move(found[i]));
                if (outcome[i] == cut_up)
                    for (std::size_t j : together[i])
                        for (Box& piece : cut(left[j], scale_)) pieces.push_back(std::move(piece));
            }
        }
        for (const auto& group : groups(given_up_)) unsettled.push_back(hull_of(given_up_, group));
    }

    std::vector<Zero> zeros;
    std::vector<Box> unsettled;

private:
    // How many zeros there are in this group of pieces, or -1 if that isn't clear
    // or if they aren't in one place.
    long long settle(const Evaluator& f, const std::vector<Box>& left,
                     const std::vector<std::size_t>& group, const Box& whole, bool is_tiny,
                     Zero& result) const {
        if (is_exp_) return -1;
        Piece disc = disc_around(whole, scale_);
        Real room = -1;                          // the distance to the nearest other piece
        std::size_t next = 0;
        for (std::size_t i = 0; i < left.size(); i++) {
            if (next < group.size() && group[next] == i) {
                next++;
                continue;
            }
            Real d = distance_to(disc.center, left[i], f.precision());
            if (room.is_negative() || compare(d, room) < 0) room = std::move(d);
        }
        for (const Box& piece : given_up_) {
            Real d = distance_to(disc.center, piece, f.precision());
            if (room.is_negative() || compare(d, room) < 0) room = std::move(d);
        }
        try {
            Discs discs = find_discs(f, disc.center, disc.radius,
                                     {1.5, 2, 3, 4, 6, 8, 12, 16, 32, 64, 1e3, 1e6});
            if (discs.known.empty()) return -1;
            constexpr std::size_t order = 18;
            BoxSeries series = f(Box::point(disc.center), order);
            for (long long ratio : {10, 14, 20, 30, 45, 70}) {
                Real r = divide(multiply(disc.radius, ratio, SHORT), 10, SHORT, Round::up);
                if (!room.is_negative() && compare(r, room) >= 0) break;
                long long count = count_in_disc(series, r, discs.remainder(r, order + 1));
                if (count < 0) continue;
                if (count == 0) return 0;
                Cluster cluster{disc.center, r, count, discs};
                bool close = close_in(f_, root_, cluster, digits_, smallest_goal_);
                if (!close && !is_tiny) return -1;
                result = {around(cluster.center, cluster.exact ? Real() : cluster.radius), count,
                          cluster.exact};
                if (mirrored_ && !cluster.exact && count == 1) put_on_axis(cluster, result);
                return count;
            }
        } catch (const std::logic_error&) {
        }
        return -1;
    }

    // If conj(f(z)) = f(conj(z)), then zeros come in pairs, z and conj(z). So the
    // only zero in a disc around a real number is real.
    void put_on_axis(const Cluster& cluster, Zero& result) const {
        if (compare(cluster.center.im.abs(), cluster.radius) > 0) return;
        Complex center{cluster.center.re, Real()};
        Real r = multiply(cluster.radius, 2, SHORT, Round::up);
        Evaluator f(f_, root_, 2 * digits_ + 30);
        Discs discs = find_discs(f, center, r, {2, 4, 8, 1e3, 1e6});
        constexpr std::size_t order = 4;
        BoxSeries series = f(Box::point(center), order);
        if (count_in_disc(series, r, discs.remainder(r, order + 1)) == 1) {
            result.where = around(center, r);
            result.where.im = {};
        }
    }

    const Analytic& f_;
    std::size_t root_;
    Box region_;
    long long digits_;
    bool mirrored_, is_exp_;
    Real scale_, tiny_, smallest_goal_;
    std::vector<Box> given_up_;
};

}  // namespace

long long count_in_disc(const BoxSeries& series, const Real& r, const Real& remainder) {
    if (remainder.is_negative()) return -1;
    std::vector<Real> high(series.size());
    Real up = 1, down = 1, best;
    std::size_t k = 0;
    for (std::size_t i = 0; i < series.size(); i++) {
        high[i] = up_times(largest(series[i]), up);
        Real low = down_times(smallest(series[i]), down);
        if (compare(low, best) > 0) {
            best = std::move(low);
            k = i;
        }
        up = up_times(up, r);
        down = down_times(down, r);
    }
    Real others = remainder;
    for (std::size_t i = 0; i < series.size(); i++)
        if (i != k) others = up_plus(others, high[i]);
    return compare(best, others) > 0 ? (long long)k : -1;
}

bool close_in(const Analytic& f, std::size_t root, Cluster& cluster, long long digits,
              const Real& smallest_goal) {
    const Complex start = cluster.center;
    const std::size_t k = (std::size_t)cluster.count;
    const long long full = cluster.count * (digits + 10) + 40;
    long long p = std::min(full, 40 + 10 * cluster.count);
    auto goal = [&] {
        Real size = multiply(largest(Box::point(cluster.center)), power_of_ten(-digits - 2), SHORT);
        return compare(size, smallest_goal) > 0 ? size : smallest_goal;
    };
    while (compare(cluster.radius, goal()) > 0) {
        check_interrupt();
        const std::size_t order = k + 6;
        bool fine = false, hopeless = false;
        try {
            // For k zeros close together this step leads to their average.
            Evaluator g(f, root, p);
            BoxSeries a = g(Box::point(cluster.center), k);
            a.resize(k + 1);
            Box step = divide(a[k - 1], times(a[k], cluster.count, p), p);
            Complex next = middle(minus(Box::point(cluster.center), step, p), p);
            a = g(Box::point(next), order);
            a.resize(order + 1);
            // The radius where the term k must be the largest.
            Real least = multiply(goal(), Real::from_decimal(5, -1), SHORT), r = least;
            double low = log10_of(smallest(a[k])), room = flt::log10(2.0 * (double)k);
            for (std::size_t i = 0; i < k && !smallest(a[k]).is_zero(); i++) {
                Real size = largest(a[i]);
                if (size.is_zero()) continue;
                Real x = from_log10((log10_of(size) - low + room) / (double)(k - i));
                if (compare(x, r) > 0) {
                    r = std::move(x);
                    hopeless = !a[i].has_zero();   // more digits wouldn't change it
                }
            }
            Real moves = up_plus(distance(next, cluster.center, p), r);
            Discs discs = moved(cluster.discs, distance(next, start, p));
            fine = compare(moves, cluster.radius) <= 0 &&
                   compare(multiply(r, 2, SHORT), cluster.radius) <= 0 &&
                   count_in_disc(a, r, discs.remainder(r, order + 1)) == cluster.count;
            if (fine) {
                cluster.center = std::move(next);
                cluster.radius = std::move(r);
            }
        } catch (const std::logic_error&) {
        }
        if (!fine && (hopeless || p >= full)) return false;
        p = std::min(full, 2 * p);
    }
    // Is it exactly a short number? Then all the lower coefficients there are 0.
    long long last = cluster.radius.top() + 3;
    Real size = largest(Box::point(cluster.center));
    if (!size.is_zero()) last = std::max(last, size.top() - digits / 2);
    auto shortened = [last](const Real& x) {
        return x.is_zero() || x.top() < last ? Real() : round(x, x.top() - last + 1);
    };
    Complex guess{shortened(cluster.center.re), shortened(cluster.center.im)};
    if (compare(distance(guess, cluster.center, full), cluster.radius) <= 0) {
        try {
            BoxSeries a = Evaluator(f, root, full)(Box::point(guess), k - 1);
            if (std::all_of(a.begin(), a.end(), [](const Box& z) { return z.is_zero(); })) {
                cluster.center = std::move(guess);
                cluster.exact = true;
            }
        } catch (const std::logic_error&) {
        }
    }
    return true;
}

Located locate(const Analytic& f, const Box& region, long long digits, bool mirrored) {
    struct Point {
        Box where;
        long long order;
        bool exact, clear;   // clear: nothing here could cancel it
    };
    std::vector<Point> points;
    Located result;
    // Constants that turn out not to be real spoil the symmetry.
    for (std::size_t i = 0; i < f.nodes().size() && mirrored; i++) {
        const auto& node = f.nodes()[i];
        if (node.is_constant && (node.kind == Analytic::ln || node.kind == Analytic::sqrt))
            mirrored = Evaluator(f, i, 30).value({}).is_real();
    }
    for (auto [node, exponent] : f.factors()) {
        if (f.nodes()[node].is_constant) {
            if (Evaluator(f, node, digits + 20).value({}).has_zero()) {
                if (exponent < 0) throw DivideByZero();
                throw std::domain_error("f is 0 everywhere");
            }
            continue;
        }
        Search search(f, node, region, digits, mirrored);
        search.run();
        for (Zero& zero : search.zeros)
            points.push_back({std::move(zero.where), zero.count * exponent, zero.exact, true});
        for (Box& box : search.unsettled) result.unsettled.push_back(std::move(box));
    }
    // Put together what may be at the same place.
    for (bool changed = true; changed;) {
        changed = false;
        std::vector<Box> boxes;
        for (const Point& point : points) boxes.push_back(point.where);
        std::vector<Point> next;
        for (const auto& group : groups(boxes)) {
            Point sum = points[group[0]];
            for (std::size_t j = 1; j < group.size(); j++) {
                const Point& point = points[group[j]];
                changed = true;
                if (!(sum.exact && point.exact)) {
                    sum.exact = false;
                    sum.clear = sum.clear && point.clear && (sum.order > 0) == (point.order > 0);
                }
                sum.order += point.order;
                sum.where = hull(sum.where, point.where);
            }
            if (sum.order != 0 || !sum.clear) next.push_back(std::move(sum));
        }
        points = std::move(next);
    }
    for (Point& point : points) {
        for (const Box& box : result.unsettled)
            if (overlap(point.where, box)) point.clear = false;
        if (point.clear) result.points.emplace_back(std::move(point.where), point.order);
    }
    for (const Point& point : points)
        if (!point.clear) result.unsettled.push_back(point.where);
    return result;
}

}  // namespace ash
