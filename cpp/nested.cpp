// Integrals inside each other. Each one is cut where the function isn't smooth, which may move with the variables outside, and each
// piece goes through the double exponential rule: the points get close to the ends so quickly that roots, logarithms and poles just
// outside do no harm, and half the step gives about twice as many correct digits. Where the function is smooth at the ends too, Fejer's
// rule needs fewer points, and is tried first. A piece is done when its digits have settled.

#include "nested.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>

namespace ash {
namespace nested {
namespace {

constexpr int MOST = 9;                 // the smallest step is 2**-MOST
constexpr int FEJER = 256;            // the most points for Fejer's rule
constexpr long long ROUGH = 4;         // digits that are enough to see how large an integral is
constexpr long long NONE = -Exponent::LIMIT;

long long top_of(const Real& x) { return x.is_zero() ? NONE : x.top(); }

// The places for one step. For a piece with two ends: x = low + length * share, and the same from the other end. For one that goes to
// infinity: x = low + share, where share is exp(t - exp(-t)): good for functions that die away like exp(-x) or faster.
struct Place {
    double t;
    Real share, weight;
};
struct Rule {
    std::vector<Place> down, up;        // away from the middle. down is towards low
};

Rule make_rule(bool endless, int level, long long p) {
    Rule rule;
    Real quarter_turn = divide(pi(p), 2, p), step = divide(1, 1ll << level, p);
    for (long long k = level ? 1 : 0; endless; k += level ? 2 : 1) {
        Real t = multiply(k, step, p), u = exp({t, Real()}, p).re, down = divide(1, u, p);
        double at = (double)k / (double)(1ll << level);
        Real above = exp({add(t, -down, p), Real()}, p).re, below = exp({add(-t, -u, p), Real()}, p).re;
        bool some = false;
        if (above.top() <= p) {
            some = true;
            Real weight = multiply(above, add(1, down, p), p);
            (k ? rule.up : rule.down).push_back({at, std::move(above), std::move(weight)});
        }
        if (k && below.top() >= -p) {
            some = true;
            Real weight = multiply(below, add(1, u, p), p);
            rule.down.push_back({at, std::move(below), std::move(weight)});
        }
        if (!some) return rule;
    }
    for (long long k = level ? 1 : 0;; k += level ? 2 : 1) {
        Real t = multiply(k, step, p), u = exp({t, Real()}, p).re, down = divide(1, u, p);
        Real s = multiply(quarter_turn, divide(add(u, -down, p), 2, p), p);
        Real slope = multiply(quarter_turn, divide(add(u, down, p), 2, p), p);
        Real grown = exp({s, Real()}, p).re, share = divide(1, add(multiply(grown, grown, p), 1, p), p);
        if (share.top() < -p) break;
        Real weight = multiply(multiply(multiply(share, add(1, -share, p), p), 2, p), slope, p);
        double at = (double)k / (double)(1ll << level);
        rule.down.push_back({at, share, weight});
        if (k) rule.up.push_back({at, std::move(share), std::move(weight)});
    }
    return rule;
}

// Hold on to what this gives for as long as the places are used: other threads can push it out of the list.
std::shared_ptr<const Rule> rule_for(bool endless, int level, long long p) {
    static std::mutex lock;
    static std::map<std::tuple<bool, int, long long>, std::shared_ptr<const Rule>> known;
    std::lock_guard<std::mutex> hold(lock);
    if (known.size() > 200 && !known.count({endless, level, p})) known.clear();
    auto& rule = known[{endless, level, p}];
    if (!rule) rule = std::make_shared<const Rule>(make_rule(endless, level, p));
    return rule;
}

// Fejer's second rule with n - 1 places for a piece of length 1, where n is a power of 2. Every second place is one of the rule for n/2.
const std::vector<Place>& fejer_rule(int n, long long p) {
    static std::mutex lock;
    static std::map<std::pair<int, long long>, std::unique_ptr<std::vector<Place>>> known;
    std::lock_guard<std::mutex> hold(lock);
    auto& rule = known[{n, p}];
    if (rule) return *rule;
    std::vector<Real> sines;                                    // sin(k pi/(2 n))
    Real turn = divide(pi(p), 2 * n, p);
    for (int k = 0; k <= n; k++) sines.push_back(sin({multiply(k, turn, p), Real()}, p).re);
    auto sine = [&](long long k) {                              // sin(k pi/n)
        k %= 2 * n;
        Real v = k <= n / 2 ? sines[(std::size_t)(2 * k)] : k <= n ? sines[(std::size_t)(2 * (n - k))]
               : k <= n + n / 2 ? -sines[(std::size_t)(2 * (k - n))] : -sines[(std::size_t)(2 * (2 * n - k))];
        return v;
    };
    rule = std::make_unique<std::vector<Place>>();
    for (int k = 1; k < n; k++) {
        Real sum;
        for (int j = 1; j < n; j += 2) sum = add(sum, divide(sine((long long)j * k), j, p), p);
        const Real& half = sines[(std::size_t)k];
        rule->push_back({0, multiply(half, half, p), divide(multiply(multiply(2, sine(k), p), sum, p), n, p)});
    }
    return *rule;
}

// The same for a function that is tiny at both ends, like exp(-x**2) between two places far out: places in equal steps are best there.
const std::vector<Place>& bell_rule(int n, long long p) {
    static std::mutex lock;
    static std::map<std::pair<int, long long>, std::unique_ptr<std::vector<Place>>> known;
    std::lock_guard<std::mutex> hold(lock);
    auto& rule = known[{n, p}];
    if (rule) return *rule;
    rule = std::make_unique<std::vector<Place>>();
    for (int k = 1; k < n; k++) rule->push_back({0, divide(k, n, p), divide(1, n, p)});
    return *rule;
}

struct Piece {
    std::optional<Real> low, high;      // at least one
    bool bell = false, tail = false;    // tiny at both ends, or all over

    Real length(long long p) const { return low && high ? add(*high, -*low, p) : Real(1); }
    bool endless() const { return !low || !high; }

    // The place, or nothing if it is an end after rounding.
    std::optional<Real> at(const Place& place, bool down, const Real& length, long long p) const {
        bool from_low = high && low ? down : (bool)low;
        const Real& end = from_low ? *low : *high;
        Real step = low && high ? multiply(length, place.share, p) : place.share;
        Real x = add(end, from_low ? step : -step, p);
        if (equal(x, end)) return std::nullopt;
        return x;
    }
};

Complex scaled(const Complex& v, const Real& w, long long p) { return {multiply(v.re, w, p), multiply(v.im, w, p)}; }
Real size_of(const Complex& z, long long p) { return z.is_real() ? z.re.abs() : abs(z, p); }

// One piece's sum while the steps get finer.
struct Running {
    Complex total, last;
    Real size;
    double far_down = 0, far_up = 0;    // up to where the terms count
    long long change = 0;               // power of ten of the last change, compared to the size
    bool cut = false, done = false;

    void take(const Complex& term, const Real& its_size, const Place& place, bool down, long long small, long long p) {
        total = plus(total, term, p);
        size = add(size, its_size, p);
        if (top_of(its_size) > small) {
            double& far = down ? far_down : far_up;
            far = std::max(far, place.t);
        }
    }
};

// Has it settled? enough is the power of ten of a change that doesn't matter.
bool settled(Running& r, int level, const Real& length, long long digits, long long enough, long long p, bool tail = false) {
    Real h = divide(length, 1ll << level, p);
    Complex now = scaled(r.total, h, p);
    if (r.size.is_zero()) return level >= 3;
    long long size = top_of(multiply(r.size, h, p));
    bool good = (level || tail) && enough != NONE && size < enough - (tail ? 1 : 6);
    if (level) {
        long long change = top_of(size_of(minus(now, r.last, p), p));
        long long ratio = std::max(change - size, -4 * digits), before = r.change;
        good |= level >= 3 && (ratio <= -digits || change <= enough || (level > 3 && 100 * ratio <= -65 * digits && 10 * ratio <= 17 * before));
        r.change = std::min(ratio, 0ll);
    }
    r.last = std::move(now);
    return good;
}

// The last change shows the error before. This is the power of ten of the error now, if it goes on like that. Twice the places give at most
// twice the digits in the end, even if the first steps look better.
long long foreseen(long long change, long long before) {
    if (change >= 0 || before >= 0) return change;
    double faster = std::min((double)change / (double)before, 2.0);
    return faster < 1 ? 0 : (long long)(0.8 * faster * (double)change);
}

// Fejer's rule for one piece, with more and more places as long as that goes well.
struct Fejer {
    Fejer(long long digits, long long enough, const Real& length, bool bell = false)
        : digits(digits), enough(enough), length(length), bell(bell) {}

    long long digits, enough;
    Real length;
    bool bell;                          // with places in equal steps instead
    int n = 8;
    bool done = false, failed = false;
    std::vector<Nested> known;
    Nested answer;
    long long change = 0;

    bool wants() const { return !done && !failed; }

    std::vector<Real> places(const Piece& piece, long long p) {
        const std::vector<Place>& rule = bell ? bell_rule(n, p) : fejer_rule(n, p);
        std::vector<Real> out;
        for (std::size_t k = 0; k < rule.size(); k += known.empty() ? 1 : 2)
            out.push_back(add(*piece.low, multiply(length, rule[k].share, p), p));
        return out;
    }

    void take(std::vector<Nested>&& values, long long p) {
        std::vector<Nested> all;
        for (std::size_t i = 0; i < values.size(); i++) {
            all.push_back(std::move(values[i]));
            if (i < known.size()) all.push_back(std::move(known[i]));
        }
        bool first = known.empty();
        known = std::move(all);
        const std::vector<Place>& rule = bell ? bell_rule(n, p) : fejer_rule(n, p);
        Nested now;
        for (std::size_t k = 0; k < rule.size(); k++) {
            Real weight = multiply(rule[k].weight, length, p);
            now.value = plus(now.value, scaled(known[k].value, weight, p), p);
            now.size = add(now.size, multiply(known[k].size, weight, p), p);
        }
        long long before = change, size = top_of(now.size);
        if (enough != NONE && size < enough - 6) done = true;
        if (!first) {
            long long gap = top_of(size_of(minus(now.value, answer.value, p), p));
            change = now.size.is_zero() ? 0 : std::max(gap - size, -4 * digits);
            if (n > 16 && (change <= -digits || gap <= enough || foreseen(change, before) <= -digits)) done = true;
            else if (bell ? n >= 64 && change > -3 : (n >= 32 && change > -1) || (n >= 64 && (-change * (FEJER / n) * 2 < digits + 5 || 10 * change > 13 * before)))
                failed = true;
        }
        answer = std::move(now);
        if (n == FEJER) failed = true;
        else n *= 2;
    }
};

class Worker {
public:
    Worker(const Inside& inside, long long digits, long long p)
        : f_(inside.f), axes_(inside.axes), digits_(digits), p_(p), most_(digits > ROUGH ? MOST : 5) {
        x_.resize(axes_.size() + 1);
        f_.start(p);
    }

    Nested run(const Real& first, long long enough) {
        x_[0] = {first, Real()};
        f_.fix(0, x_, p_);
        return integrate(0, enough);
    }

private:
    std::vector<Piece> pieces(Axis& axis, std::size_t level) {
        std::vector<std::pair<Real, bool>> places;              // is it an edge?
        for (const Real& v : axis.places) places.push_back({v, false});
        const Real near = axis.low && axis.high ? divide(add(*axis.high, -*axis.low, p_), 8, p_) : Real(2);
        for (bool edge : {false, true})
            for (Formula& f : edge ? axis.edges : axis.breaks) {
                try {
                    const Complex& v = f(x_, p_);
                    // Two zeros close to the line, one on each side, are nearly as bad as one on it.
                    if (v.is_real() || (!edge && compare(v.im.abs(), near) < 0)) places.push_back({v.re, edge});
                } catch (const std::domain_error&) {           // there is none for this place
                }
            }
        if (places.empty() && !axis.low && !axis.high) places.push_back({Real(), false});
        std::sort(places.begin(), places.end(), [](const auto& a, const auto& b) { return compare(a.first, b.first) < 0; });
        std::size_t edges = 0, all_edges = 0, before = 0;
        for (const auto& place : places) all_edges += place.second;
        if (all_edges > 2) {                                    // only the first and the last count
            std::size_t seen = 0, all = all_edges;
            for (auto& place : places)
                if (place.second && ++seen != 1 && seen != all) place.second = false, all_edges--;
        }
        bool last_edge = false;
        std::vector<Piece> out;
        std::optional<Real> last = axis.low;
        auto apart = [&](const Real& a, const Real& b) {        // is b really above a?
            Real gap = add(b, -a, p_);
            return gap.sign() > 0 && gap.top() > std::max(top_of(a), top_of(b)) - p_ + 6;
        };
        auto put = [&](std::optional<Real> low, std::optional<Real> high, bool edge) {
            for (Formula& f : axis.above) {                     // the sign is the same all over the piece
                Real middle = low && high ? divide(add(*low, *high, p_), 2, p_) : low ? add(*low, 1, p_) : add(*high, -1, p_);
                x_[level + 1] = {middle, Real()};
                try {
                    if (f(x_, p_).re.sign() <= 0) return;
                } catch (const std::domain_error&) {
                    return;
                }
            }
            out.push_back({std::move(low), std::move(high), last_edge && edge, all_edges == 2 && before != 1});
        };
        for (const auto& [v, edge] : places) {
            edges += edge;
            if ((last && !apart(*last, v)) || (axis.high && !apart(v, *axis.high))) {
                if (last && !apart(*last, v)) before = edges, last_edge &= edge;
                continue;
            }
            put(last, v, edge);
            last = v;
            last_edge = edge;
            before = edges;
        }
        put(last, axis.high, false);
        return out;
    }

    Nested integrate(std::size_t level, long long enough) {
        Nested all;
        for (const Piece& piece : pieces(axes_[level], level)) {
            Nested one = over(piece, level, enough);
            all.value = plus(all.value, one.value, p_);
            all.size = add(all.size, one.size, p_);
            all.cut |= one.cut;
            all.sure &= one.sure;
        }
        return all;
    }

    // What there is at a place: the function or the integral inside.
    Nested value(std::size_t level, Real x, long long enough) {
        x_[level + 1] = {std::move(x), Real()};
        Nested out;
        try {
            f_.fix(level + 1, x_, p_);
        } catch (const std::domain_error&) {
            out.cut = true;
            return out;
        }
        if (level + 1 < axes_.size()) return integrate(level + 1, enough);
        out.value = f_.result();
        out.size = size_of(out.value, p_);
        return out;
    }

    Nested over(const Piece& piece, std::size_t level, long long enough) {
        Running r;
        Nested out;
        Real length = piece.length(p_);
        long long long_top = top_of(length);
        if (piece.tail && digits_ <= ROUGH) return out;
        if (!piece.endless() && !piece.tail && digits_ > ROUGH) {
            for (bool bell : {true, false}) {
                if (bell && !piece.bell) continue;
                Fejer smooth(digits_, enough, length, bell);
                while (smooth.wants()) {
                    auto places = smooth.places(piece, p_);
                    std::vector<Nested> values;
                    for (Real& x : places) {
                        values.push_back(value(level, std::move(x), enough == NONE ? NONE : enough - long_top - 1));
                        if (values.back().cut || !values.back().sure) break;
                    }
                    if (values.size() < places.size() || (values.size() && (values.back().cut || !values.back().sure))) break;
                    smooth.take(std::move(values), p_);
                }
                if (smooth.done) return smooth.answer;
            }
        }
        for (int fine = 0; fine <= most_; fine++) {
            const std::shared_ptr<const Rule> found = rule_for(piece.endless(), fine, p_);
            const Rule& rule = *found;
            double down = fine > 2 ? r.far_down + 0.3 : 99, up = fine > 2 ? r.far_up + 0.3 : 99;
            for (bool side : {true, false}) {
                const std::vector<Place>& places = side ? rule.down : rule.up;
                Real last;
                bool ended = true;
                double quiet = -1;                              // since where nothing counts any more
                for (const Place& place : places) {
                    if (place.t > (side ? down : up)) {
                        ended = false;
                        break;
                    }
                    if (level == 0 && axes_.size() > 1) check_interrupt();
                    auto x = piece.at(place, side, length, p_);
                    if (!x) break;
                    long long weight = top_of(place.weight) + long_top;
                    Nested v = value(level, std::move(*x), enough == NONE ? NONE : enough - weight - 2);
                    out.cut |= v.cut;
                    out.sure &= v.sure;
                    last = multiply(v.size, place.weight, p_);
                    r.take(scaled(v.value, place.weight, p_), last, place, side,
                           std::max(top_of(r.size) - digits_, enough == NONE ? NONE : enough - long_top) - 4, p_);
                    if (!piece.endless() || side || r.size.is_zero() || r.far_up >= place.t) quiet = place.t;
                    else if (place.t > quiet + 3) {
                        ended = false;
                        break;
                    }
                }
                if (ended && fine > 2 && top_of(last) > std::max(top_of(r.size) - digits_, enough == NONE ? NONE : enough - long_top)) out.cut = true;
            }
            r.done = settled(r, fine, length, digits_, enough, p_, piece.tail);
            out.size = multiply(r.size, divide(length, 1ll << fine, p_), p_);
            if (r.done || (out.cut && fine > 3)) break;         // cut: it starts again with more digits
        }
        out.sure &= r.done;
        out.value = std::move(r.last);
        return out;
    }

    Formula f_;
    std::vector<Axis> axes_;
    std::vector<Complex> x_;
    long long digits_, p_;
    int most_;
};

// The function under the integral over the first variable.
class Outside {
public:
    Outside(const std::vector<Product>& sum, long long digits, long long p) : p_(p) {
        for (const Product& product : sum) {
            before_.push_back(product.before);
            workers_.emplace_back();
            rough_.emplace_back();
            for (const Inside& inside : product.parts) {
                workers_.back().emplace_back(inside, digits, p);
                if (product.parts.size() > 1) rough_.back().emplace_back(inside, ROUGH, p);
            }
        }
    }

    Nested at(const Real& x, long long enough) {
        Nested all;
        for (std::size_t i = 0; i < workers_.size(); i++) {
            Nested one;
            one.value = {1, Real()};
            one.size = 1;
            if (before_[i]) {
                try {
                    one.value = (*before_[i])({Complex{x, Real()}}, p_);
                } catch (const std::domain_error&) {
                    all.cut = true;
                    continue;
                }
                one.size = size_of(one.value, p_);
            }
            if (one.value.is_zero()) continue;
            // How large is each? Then it is known how good the others have to be.
            std::vector<long long> sizes(workers_[i].size());
            long long together = top_of(one.size);
            if (enough != NONE && sizes.size() > 1) {
                for (std::size_t j = 0; j < sizes.size(); j++) {
                    sizes[j] = top_of(rough_[i][j].run(x, NONE).size);
                    together += sizes[j];
                }
                if (together < enough - 5) continue;
            }
            for (std::size_t j = 0; j < sizes.size(); j++) {
                Nested v = workers_[i][j].run(x, enough == NONE ? NONE : enough - (together - sizes[j]) - (long long)sizes.size() - 2);
                one.value = times(one.value, v.value, p_);
                one.size = multiply(one.size, v.size, p_);
                one.cut |= v.cut;
                one.sure &= v.sure;
                if (v.size.is_zero()) break;
            }
            all.value = plus(all.value, one.value, p_);
            all.size = add(all.size, one.size, p_);
            all.cut |= one.cut;
            all.sure &= one.sure;
        }
        return all;
    }

private:
    std::vector<std::optional<Formula>> before_;
    std::vector<std::vector<Worker>> workers_, rough_;
    long long p_;
};

}  // namespace

Nested nested_integral(const Axis& first, const std::vector<Product>& sum, long long digits, long long p) {
    std::vector<Piece> pieces;
    std::optional<Real> last = first.low;
    for (const Real& v : first.places) {
        pieces.push_back({last, v, false, false});
        last = v;
    }
    pieces.push_back({last, first.high, false, false});
    std::vector<Running> runs(pieces.size());
    std::vector<Real> lengths;
    for (const Piece& piece : pieces) lengths.push_back(piece.length(p));

    struct Job {
        std::size_t piece;
        const Place* place;
        bool down, last;                // last: the rule has no more places
        Real x;
        Nested v;
    };
    Nested out;
    long long enough = NONE;
    const Outside outside(sum, digits + 2, p), rough(sum, ROUGH, p);
    auto work = [&](std::vector<Job>& jobs, const Outside& f) {
        in_parallel(jobs.size(), 1e6 * (double)jobs.size(), [&](std::size_t k) {
            Outside mine(f);
            Job& job = jobs[k];
            long long weight = top_of(lengths[job.piece]) + (job.place ? top_of(job.place->weight) + 2 : 1);
            job.v = mine.at(job.x, enough == NONE ? NONE : enough - weight);
        });
    };
    for (int i = 0; i <= 5; i++) rule_for(false, i, p), rule_for(true, i, p);   // so that the workers find them ready
    for (int n = 8; n <= FEJER / 2; n *= 2) fejer_rule(n, p);
    std::vector<std::shared_ptr<const Rule>> used;              // the jobs point to their places
    auto places_of = [&](std::size_t i, int fine, double far_down, double far_up, std::vector<Job>& jobs) {
        used.push_back(rule_for(pieces[i].endless(), fine, p));
        const Rule& rule = *used.back();
        for (bool side : {true, false}) {
            bool all = true;
            std::size_t before = jobs.size();
            for (const Place& place : side ? rule.down : rule.up) {
                if (place.t > (side ? far_down : far_up)) {
                    all = false;
                    break;
                }
                auto x = pieces[i].at(place, side, lengths[i], p);
                if (!x) break;
                jobs.push_back({i, &place, side, false, std::move(*x), {}});
            }
            if (all && jobs.size() > before) jobs.back().last = true;
        }
    };

    {                                                           // first roughly how large it is, and where
        std::vector<Job> jobs;
        for (std::size_t i = 0; i < pieces.size(); i++) places_of(i, 0, 1e9, 1e9, jobs);
        work(jobs, rough);
        Real size;
        for (const Job& job : jobs) size = add(size, multiply(multiply(job.v.size, job.place->weight, p), lengths[job.piece], p), p);
        if (!size.is_zero()) enough = top_of(size) - digits - 4;
        for (const Job& job : jobs) {
            double& far = job.down ? runs[job.piece].far_down : runs[job.piece].far_up;
            if (top_of(job.v.size) + top_of(job.place->weight) + top_of(lengths[job.piece]) > enough - 4) far = job.place->t + 1.1;
        }
    }
    std::vector<std::unique_ptr<Fejer>> smooth(pieces.size());
    for (std::size_t i = 0; i < pieces.size(); i++)
        if (!pieces[i].endless()) smooth[i] = std::make_unique<Fejer>(digits, enough, lengths[i]);
    for (;;) {
        std::vector<Job> jobs;
        for (std::size_t i = 0; i < pieces.size(); i++)
            if (smooth[i] && smooth[i]->wants())
                for (Real& x : smooth[i]->places(pieces[i], p)) jobs.push_back({i, nullptr, false, false, std::move(x), {}});
        if (jobs.empty()) break;
        work(jobs, outside);
        for (std::size_t k = 0; k < jobs.size();) {
            std::size_t i = jobs[k].piece;
            std::vector<Nested> values;
            bool fine = true;
            for (; k < jobs.size() && jobs[k].piece == i; k++) {
                fine &= !jobs[k].v.cut && jobs[k].v.sure;
                values.push_back(std::move(jobs[k].v));
            }
            if (fine) smooth[i]->take(std::move(values), p);
            else smooth[i]->failed = true;
            if (smooth[i]->done) {
                runs[i].done = true;
                runs[i].last = smooth[i]->answer.value;
                out.size = add(out.size, smooth[i]->answer.size, p);
            }
        }
    }
    for (int fine = 0; fine <= MOST; fine++) {
        rule_for(false, std::min(fine + 1, MOST), p), rule_for(true, std::min(fine + 1, MOST), p);
        std::vector<Job> jobs;
        for (std::size_t i = 0; i < pieces.size(); i++)
            if (!runs[i].done) places_of(i, fine, runs[i].far_down + 0.3, runs[i].far_up + 0.3, jobs);
        if (jobs.empty()) break;
        work(jobs, outside);
        for (const Job& job : jobs) {
            Running& r = runs[job.piece];
            Real size = multiply(job.v.size, job.place->weight, p);
            long long counts = enough == NONE ? NONE : enough - top_of(lengths[job.piece]);
            r.take(scaled(job.v.value, job.place->weight, p), size, *job.place, job.down, std::max(top_of(r.size) - digits, counts) - 4, p);
            out.cut |= job.v.cut;
            out.sure &= job.v.sure;
            if (job.last && fine > 2 && top_of(size) > std::max(top_of(r.size) - digits, counts)) out.cut = true;
        }
        if (out.cut) break;                                     // it starts again with more digits
        for (std::size_t i = 0; i < pieces.size(); i++) {
            if (runs[i].done) continue;
            runs[i].done = settled(runs[i], fine, lengths[i], digits, enough, p);
            if (runs[i].done) out.size = add(out.size, divide(multiply(runs[i].size, lengths[i], p), 1ll << fine, p), p);
        }
    }
    for (const Running& r : runs) out.sure &= r.done;
    for (const Running& r : runs) out.value = plus(out.value, r.last, p);
    return out;
}

}  // namespace nested
}  // namespace ash
