// Contour integrals, Laurent series and residues, with proven error bounds.
//
// The path is cut into parts. A disc around each part shows that f is analytic
// there, so the integral over the part is the same as over a straight line
// between its ends. That one comes from the Taylor series at the center.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>

#include "analytic.hpp"
#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

constexpr std::size_t MOST_PARTS = 6000;
constexpr long long SMALLEST_PART = -13;   // as a power of ten, of the whole curve

double to_double(const Real& x) {
    if (x.is_zero()) return 0;
    double size = flt::pow(10, log10_of(x.abs()));
    return x.is_negative() ? -size : size;
}

std::string text(const Complex& z) {
    char buffer[80];
    double x = to_double(z.re), y = to_double(z.im);
    if (y == 0)
        std::snprintf(buffer, sizeof buffer, "%.6g", x);
    else
        std::snprintf(buffer, sizeof buffer, "%.6g%+.6gi", x, y);
    return buffer;
}

// z(t), where t goes from 0 to 1 along the curve.
class Place {
public:
    Place(const Curve& curve, long long p) : curve_(curve), p_(p) {
        Interval to = curve.to;
        if (curve.turns)
            to = plus(curve.from, times(pi_interval(p), {2 * curve.turns, 2 * curve.turns}, p), p);
        length_ = minus(to, curve.from, p);
        if (curve.z) z_.emplace(*curve.z, curve.z->direct(), p, Edge::ends);
    }

    Box operator()(const Interval& t) const {
        // Exactly the ends themselves at the ends.
        bool first = t.is_point() && t.lower.is_zero();
        bool last = t.is_point() && equal(t.lower, 1);
        if (curve_.kind == Curve::line) {
            if (first) return curve_.a;
            if (last) return curve_.b;
            return plus(curve_.a, times(minus(curve_.b, curve_.a, p_), {t, {}}, p_), p_);
        }
        Interval s = first ? curve_.from
                     : last && !curve_.turns ? curve_.to
                                             : plus(curve_.from, times(length_, t, p_), p_);
        if (curve_.kind == Curve::general) return z_->value({s, {}});
        if (last && curve_.turns) s = curve_.from;
        Box direction{cos(s, p_), sin(s, p_)};
        return plus(curve_.a, times(curve_.b, direction, p_), p_);
    }

private:
    const Curve& curve_;
    long long p_;
    Interval length_;
    std::optional<Evaluator> z_;
};

struct Part {
    std::size_t curve;
    Real from, to;
    Box value;
    Real width, size;
    bool known = false, rough = false;
    Complex center;
};

Box plus_minus(const Box& z, const Real& error, long long p) {
    Interval e{-error, error};
    return plus(z, {e, e}, p);
}

void integrate(const Evaluator& f, const Place& place, Part& part, long long digits) {
    const long long p = f.precision();
    Box z0 = place({part.from, part.from}), z1 = place({part.to, part.to});
    Box all = hull(hull(z0, z1), place({part.from, part.to}));
    Complex center = middle(hull(z0, z1), p);
    part.center = center;
    part.known = part.rough = false;
    const Box c = Box::point(center);
    Real reach = largest(minus(all, c, p));
    auto finish = [&](Box&& value) {
        part.known = true;
        part.value = std::move(value);
        const Box& v = part.value;
        part.width = largest({{Real(), add(v.re.upper, -v.re.lower, SHORT, Round::up)},
                              {Real(), add(v.im.upper, -v.im.lower, SHORT, Round::up)}});
        part.size = largest(v);
    };
    if (reach.is_zero()) return finish({});
    try {
        Box w0 = minus(z0, c, p), w1 = minus(z1, c, p), step = minus(z1, z0, p);
        Discs discs = find_discs(f, center, reach, {1.01, 1.5, 2, 3, 4, 6, 8, 12, 16, 32});
        if (discs.known.empty()) return;
        Real farthest = largest(w0), other = largest(w1), length = largest(step);
        if (compare(other, farthest) > 0) farthest = std::move(other);

        const Real& bound = discs.known.front().second;
        const std::size_t most = (std::size_t)(digits * 4 / 3 + 8);
        const Real enough = multiply(bound, power_of_ten(-digits - 4), SHORT);
        std::size_t order = 4;
        while (order < most && compare(discs.remainder(farthest, order + 1), enough) > 0) order += 2;
        Real rest = discs.remainder(farthest, order + 1);
        // Far too large? Then this part will be cut, and a rough answer will do.
        if (rest.is_negative() || compare(rest, multiply(enough, 1000, SHORT)) > 0) {
            part.rough = true;
            return finish(times(f.value(all), step, p));
        }

        BoxSeries a = f(c, order);
        Box high, low;
        for (std::size_t k = a.size(); k-- > 0;) {
            Box term = k ? divide(a[k], Box::whole((long long)k + 1), p) : a[k];
            high = times(plus(high, term, p), w1, p);
            low = times(plus(low, term, p), w0, p);
        }
        finish(plus_minus(minus(high, low, p), up_times(rest, length), p));
    } catch (const std::logic_error&) {
    }
}

// Zeros of a factor of f around a point.
std::optional<Cluster> zeros_near(const Analytic& f, std::size_t root, const Complex& center,
                                  const Real& within, long long digits) {
    Evaluator g(f, root, 60);
    constexpr std::size_t order = 24;
    BoxSeries series = g(Box::point(center), order);
    Real r = within;
    for (int i = 0; i < 12; i++, r = multiply(r, 3, SHORT)) {
        Discs discs = find_discs(g, center, r, {1.5, 2, 4, 8, 16, 64, 1024});
        if (discs.known.empty()) break;
        long long count = count_in_disc(series, r, discs.remainder(r, order + 1));
        if (count < 0) continue;
        if (count == 0) return {};
        Cluster cluster{center, r, count, std::move(discs)};
        close_in(f, root, cluster, digits, multiply(within, power_of_ten(-2 * digits), SHORT));
        Box gap = minus(Box::point(cluster.center), Box::point(center), 60);
        if (compare(smallest(gap), up_plus(within, cluster.radius)) > 0) return {};
        return cluster;
    }
    throw std::domain_error("can't tell if there is a pole near " + text(center));
}

Real reach_of(const Box& at, const Complex& center, const Real& within) {
    return up_plus(largest(minus(at, Box::point(center), 60)), within);
}

bool is_pole_factor(const Analytic& f, std::size_t node, long long exponent) {
    return exponent < 0 && !f.nodes()[node].is_constant;
}

// At least |f| in the ring from |z - c| = r/q to r*q, or a negative number if f
// may not be analytic there.
Real largest_in_ring(const Evaluator& f, const Complex& center, const Real& r, const Real& q) {
    Curve ring;
    ring.kind = Curve::arc;
    ring.a = Box::point(center);
    ring.b = {{divide(r, q, SHORT, Round::down), up_times(r, q)}, {}};
    ring.turns = 1;
    Place place(ring, f.precision());
    std::vector<Interval> todo;
    for (long long i = 0; i < 16; i++) todo.push_back({divide(i, 16, 5), divide(i + 1, 16, 5)});
    Real most;
    for (int level = 0; !todo.empty(); level++) {
        if (level > 12 || todo.size() > 4000) return -1;
        std::vector<Real> sizes(todo.size(), Real(-1));
        in_parallel(todo.size(), 50e3 * (double)todo.size(), [&](std::size_t i) {
            try {
                sizes[i] = largest(f.value(place(todo[i])));
            } catch (const std::logic_error&) {
            }
        });
        std::vector<Interval> next;
        for (std::size_t i = 0; i < todo.size(); i++) {
            if (!sizes[i].is_negative()) {
                if (compare(sizes[i], most) > 0) most = std::move(sizes[i]);
                continue;
            }
            Real m = divide(add(todo[i].lower, todo[i].upper, EXACT), 2, 40);
            next.push_back({todo[i].lower, m});
            next.push_back({m, todo[i].upper});
        }
        todo = std::move(next);
    }
    return most;
}

}  // namespace

Box contour_integral(const Analytic& f, std::size_t root, const std::vector<Curve>& path,
                     long long digits) {
    const long long p = digits + 20;
    Evaluator g(f, root, p);
    std::vector<Place> places;
    places.reserve(path.size());
    std::vector<Part> parts;
    auto add_part = [](std::vector<Part>& list, std::size_t curve, const Real& from, const Real& to) {
        Part part;
        part.curve = curve;
        part.from = from;
        part.to = to;
        list.push_back(std::move(part));
    };
    for (std::size_t i = 0; i < path.size(); i++) {
        places.emplace_back(path[i], p);
        long long count = path[i].kind == Curve::line ? 1 : 8;
        for (long long j = 0; j < count; j++)
            add_part(parts, i, divide(j, count, EXACT + 5), divide(j + 1, count, EXACT + 5));
    }
    std::size_t first = 0;   // the parts from here on are new
    const Real smallest_part = power_of_ten(SMALLEST_PART);
    Real best_width = -1;
    int stuck = 0;
    while (true) {
        in_parallel(parts.size() - first, 1e6 * (double)(parts.size() - first), [&](std::size_t i) {
            Part& part = parts[first + i];
            integrate(g, places[part.curve], part, digits);
        });
        Box total;
        Real width, size;
        std::size_t unknown = 0;
        bool rough = false;
        for (const Part& part : parts) {
            if (!part.known) {
                unknown++;
                if (compare(add(part.to, -part.from, SHORT), smallest_part) < 0 ||
                    parts.size() > MOST_PARTS)
                    throw std::domain_error(
                        "f may be infinite, jump or have no value on the path near " +
                        text(part.center));
                continue;
            }
            rough = rough || part.rough;
            total = plus(total, part.value, p);
            width = up_plus(width, part.width);
            size = up_plus(size, part.size);
        }
        if (!unknown) {
            if (compare(width, multiply(size, power_of_ten(-digits - 1), SHORT)) <= 0 ||
                parts.size() > MOST_PARTS)
                return total;
            // Numbers that aren't known well enough can't be helped by cutting.
            bool better = rough || best_width.is_negative() ||
                          compare(multiply(width, 10, SHORT), multiply(best_width, 9, SHORT)) < 0;
            stuck = better ? 0 : stuck + 1;
            if (better) best_width = width;
            if (stuck > 4) return total;
        }
        const Real limit = divide(width, (long long)(2 * parts.size()), SHORT);
        std::vector<Part> kept, cut;
        for (Part& part : parts) {
            // Settle where f is analytic before anything else.
            if (part.known && (unknown || compare(part.width, limit) <= 0)) {
                kept.push_back(std::move(part));
                continue;
            }
            Real m = divide(add(part.from, part.to, EXACT), 2, 60);
            add_part(cut, part.curve, part.from, m);
            add_part(cut, part.curve, m, part.to);
        }
        if (cut.empty()) return total;
        first = kept.size();
        for (Part& part : cut) kept.push_back(std::move(part));
        parts = std::move(kept);
    }
}

Laurent laurent(const Analytic& f, const Box& at, const Real& within, long long last,
                long long digits) {
    long long p = digits + 30;
    Laurent result{at, 0, {}};
    std::optional<std::size_t> zero_here;   // a factor whose simple zero is the center

    bool exact = false;
    if (at.is_point())
        for (auto [node, exponent] : f.factors())
            if (is_pole_factor(f, node, exponent))
                try {
                    exact = exact || Evaluator(f, node, p).value(at).is_zero();
                } catch (const std::logic_error&) {
                    throw std::domain_error("f isn't analytic around " + text(middle(at, 20)));
                }
    if (!exact && !within.is_negative()) {
        Complex center = middle(at, p);
        std::optional<Cluster> pole;
        for (auto [node, exponent] : f.factors()) {
            if (!is_pole_factor(f, node, exponent)) continue;
            auto found = zeros_near(f, node, center, reach_of(at, center, within), digits + 15);
            if (!found) continue;
            bool same = pole && pole->exact && found->exact &&
                        equal(pole->center.re, found->center.re) &&
                        equal(pole->center.im, found->center.im);
            if ((pole && !same) || (!found->exact && found->count > 1))
                throw Crowded("there may be several poles close together near " + text(center) +
                              ", or one of a higher order at a point that isn't known exactly");
            pole = std::move(found);
            if (!pole->exact) zero_here = node;
        }
        if (pole) result.center = around(pole->center, pole->exact ? Real() : pole->radius);
    }

    // How often each factor is 0 at the center.
    struct Factor {
        std::size_t node;
        long long exponent;
        std::size_t zeros;
    };
    std::vector<Factor> factors;
    for (auto [node, exponent] : f.factors()) {
        std::size_t zeros = zero_here == node ? 1 : 0;
        if (!zeros && result.center.is_point()) {
            for (std::size_t order = 4;; order *= 2) {
                BoxSeries a = Evaluator(f, node, p)(result.center, order);
                a.resize(order + 1);
                while (zeros < a.size() && a[zeros].is_zero()) zeros++;
                if (zeros < a.size()) break;
                if (order > 200) throw std::domain_error("f seems to be 0 everywhere");
            }
        }
        result.first += (long long)zeros * exponent;
        p += std::min(std::abs(exponent), 50ll);
        factors.push_back({node, exponent, zeros});
    }
    if (result.first > last) return result;
    const std::size_t order = (std::size_t)(last - result.first);
    result.c = {Box::whole(1)};
    for (const Factor& factor : factors) {
        BoxSeries a = Evaluator(f, factor.node, p)(result.center, order + factor.zeros);
        a.resize(std::max(a.size(), factor.zeros + 1));
        a.erase(a.begin(), a.begin() + (std::ptrdiff_t)factor.zeros);
        bool top = factor.exponent > 0;
        if (!top && a[0].has_zero())
            throw std::domain_error("can't tell if there is a pole near " +
                                    text(middle(result.center, 20)));
        a = whole_power(a, (unsigned long long)std::abs(factor.exponent), order, p);
        result.c = top ? product(result.c, a, order, p) : quotient(result.c, a, order, p);
    }
    result.c.resize(order + 1);
    return result;
}

// The average of f(z) * (z - c)**-k over n points spread evenly on the circle is
// a[k] plus a[k + n] * r**n, a[k - n] * r**-n, a[k + 2n] * r**(2n) and so on. If
// |f| <= M in the ring from r/q to r*q, then |a[k]| * r**k <= M * q**-|k| by
// Cauchy's estimate, so these are tiny for a large n.
BoxSeries laurent_on_circle(const Analytic& f, const Complex& center, const Real& r,
                            long long first, long long last, long long digits) {
    const long long highest = std::max(std::abs(first), std::abs(last));
    if (highest > 100000) throw std::invalid_argument("the exponents are too large");
    Real q, bound = -1;
    for (long long percent : {300, 200, 150, 125, 110, 105, 102, 101}) {
        q = Real::from_decimal(percent, -2);
        bound = largest_in_ring(Evaluator(f, f.reduced(), 40), center, r, q);
        if (!bound.is_negative()) break;
    }
    if (bound.is_negative())
        throw std::domain_error("f may be infinite, jump or have no value on the circle, or "
                                "very close to it");
    const double lost = bound.is_zero() ? 0 : std::max(0.0, log10_of(bound));
    const long long n =
        (long long)std::ceil(((double)digits + 6 + lost) / log10_of(q)) + 2 * highest + 1;
    const long long p = digits + 20;

    Curve circle;
    circle.kind = Curve::arc;
    circle.a = {};
    circle.b = Box::whole(1);
    circle.turns = 1;
    Place unit(circle, p);
    Evaluator g(f, f.reduced(), p);
    BoxSeries directions((std::size_t)n), values((std::size_t)n);
    in_parallel((std::size_t)n, 50e3 * (double)n, [&](std::size_t i) {
        const Real j = (long long)i;
        directions[i] = unit(divide(Interval{j, j}, Interval{n, n}, p));
        Box z = plus(Box::point(center), times(directions[i], {{r, r}, {}}, p), p);
        values[i] = g.value(z);
    });

    const Real shrink = up_over(1, q);
    BoxSeries c((std::size_t)(last - first + 1));
    std::vector<Real> errors(c.size());
    for (long long k = first; k <= last; k++) {
        // The sum is at most 2 M q**(|k| - n) / (1 - q**-n), and q**-n < 1/2.
        Real error = multiply(bound, 4, SHORT, Round::up), x = shrink;
        for (long long i = n - std::abs(k); i; i /= 2) {
            if (i % 2) error = up_times(error, x);
            x = up_times(x, x);
        }
        errors[(std::size_t)(k - first)] = std::move(error);
    }
    in_parallel(c.size(), 5e3 * (double)n * (double)c.size(), [&](std::size_t i) {
        const long long k = first + (long long)i;
        Box total;
        for (long long j = 0; j < n; j++) {
            long long turn = ((-k * j) % n + n) % n;
            total = plus(total, times(values[(std::size_t)j], directions[(std::size_t)turn], p), p);
        }
        total = plus_minus(divide(total, Box::whole(n), p), errors[i], p);
        Box scale = {{r, r}, {}};
        scale = whole_power({scale}, (unsigned long long)std::abs(k), 0, p)[0];
        c[i] = k > 0 ? divide(total, scale, p) : times(total, scale, p);
    });
    return c;
}

Box residue(const Analytic& f, const Box& at, const Real& within, long long digits) {
    try {
        Laurent series = laurent(f, at, within, -1, digits);
        return series.c.empty() ? Box() : series.c.back();
    } catch (const Crowded&) {
    }
    // Go around all of them, on a circle with no other poles inside.
    const Complex center = middle(at, digits + 30);
    const Real reach = reach_of(at, center, within);
    std::vector<std::pair<std::size_t, long long>> counts;
    for (auto [node, exponent] : f.factors())
        if (is_pole_factor(f, node, exponent)) {
            auto found = zeros_near(f, node, center, reach, digits);
            counts.emplace_back(node, found ? found->count : 0);
        }
    Real r = largest(Box::point(center));
    if (compare(r, 1) < 0) r = 1;
    for (; compare(r, multiply(reach, 4, SHORT)) > 0; r = divide(r, 2, SHORT)) {
        check_interrupt();
        try {
            constexpr std::size_t order = 40;
            bool alone = true;
            for (auto [node, count] : counts) {
                Evaluator g(f, node, 60);
                Discs discs = find_discs(g, center, r, {1.2, 1.5, 2, 3, 4, 8});
                alone = alone && count_in_disc(g(Box::point(center), order), r,
                                               discs.remainder(r, order + 1)) == count;
                if (!alone) break;
            }
            for (auto [node, exponent] : f.factors())
                if (alone && exponent > 0) Evaluator(f, node, 60).value(around(center, r));
            if (!alone) continue;
        } catch (const std::logic_error&) {
            continue;
        }
        Curve circle;
        circle.kind = Curve::arc;
        circle.a = Box::point(center);
        circle.b = {{r, r}, {}};
        circle.turns = 1;
        Box total = contour_integral(f, f.reduced(), {circle}, digits + 3);
        return divide(total, {{}, times(pi_interval(digits + 20), {2, 2}, digits + 20)},
                      digits + 20);
    }
    throw std::domain_error("the poles near " + text(center) + " are too close to other ones");
}

}  // namespace ash
