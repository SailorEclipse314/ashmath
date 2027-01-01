#include "copies.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>

#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

constexpr double FAR = 1e12;           // a dot that got this far won't come back
constexpr std::size_t GROUPS = 4;      // of dots. As many on every computer, so that the picture is the same

// Random numbers that are the same each time and on every computer (splitmix64).
class Random {
public:
    explicit Random(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        std::uint64_t z = state_ += 0x9e3779b97f4a7c15u;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return z ^ (z >> 31);
    }
    double part() { return (double)(next() >> 11) * 0x1p-53; }         // from 0 to 1

private:
    std::uint64_t state_;
};

struct Dot {
    double x, y;
};

bool good(Dot p) { return std::fabs(p.x) < FAR && std::fabs(p.y) < FAR; }    // false for NaN

void use(const Points& f, std::vector<Dot>& dots) {
    static_assert(sizeof(Dot) == 2 * sizeof(double), "a Dot must be two numbers");
    if (dots.empty()) return;
    std::vector<Dot> in(dots);
    f(dots.size(), &in[0].x, &dots[0].x);
}

struct Box {
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    void add(Dot p) {
        x0 = std::min(x0, p.x), x1 = std::max(x1, p.x);
        y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
    }
    double size() const { return std::max(x1 - x0, y1 - y0); }
    bool touches(const Box& b) const { return x0 <= b.x1 && b.x0 <= x1 && y0 <= b.y1 && b.y0 <= y1; }
};

Box around(const std::vector<Dot>& dots) {
    Box b;
    for (Dot p : dots) if (good(p)) b.add(p);
    return b;
}

[[noreturn]] void no_shape() {
    throw std::invalid_argument("these copies don't get smaller, so they make no shape");
}

// Dots of the shape: each one is taken by random functions again and again.
std::vector<Dot> wander(const Copies& c, const std::vector<double>& chances, std::size_t many, std::size_t steps,
                        std::uint64_t seed) {
    constexpr std::size_t BEFORE = 40;                // steps until it's on the shape
    Random random(seed);
    std::size_t n = c.functions.size(), lost = 0;
    auto start = [&] { return Dot{random.part(), random.part()}; };
    std::vector<Dot> now(many), found, moved;
    for (Dot& p : now) p = start();
    found.reserve(many * steps);
    std::vector<std::vector<std::size_t>> chosen(n);
    for (std::size_t k = 0; k < BEFORE + steps; k++) {
        check_interrupt();
        for (auto& list : chosen) list.clear();
        for (std::size_t i = 0; i < many; i++) {
            double left = random.part();
            std::size_t which = 0;
            while (which + 1 < n && left >= chances[which]) left -= chances[which++];
            while (chances[which] == 0) which--;      // after rounding
            chosen[which].push_back(i);
        }
        for (std::size_t f = 0; f < n; f++) {
            moved.clear();
            for (std::size_t i : chosen[f]) moved.push_back(now[i]);
            use(c.functions[f], moved);
            for (std::size_t j = 0; j < moved.size(); j++) now[chosen[f][j]] = moved[j];
        }
        for (Dot& p : now) {
            if (good(p)) continue;
            p = start();
            lost++;
        }
        if (k >= BEFORE) found.insert(found.end(), now.begin(), now.end());
    }
    if (lost * 400 > many * (BEFORE + steps)) no_shape();
    // If it's still growing, it has no size.
    std::size_t half = found.size() / 2;
    Box first = around({found.begin(), found.begin() + (std::ptrdiff_t)half});
    Box all = around(found);
    if (all.size() > 1e3 * first.size() && all.size() > 1e6) no_shape();
    return found;
}

// How often to use each function so that the dots are evenly apart. If a copy is s times as large as the
// whole, that's s**D, where D is the dimension of the shape.
std::vector<double> even(const Copies& c, const std::vector<Dot>& dots) {
    auto spread = [](const std::vector<Dot>& p, bool flat) {
        double n = 0, x = 0, y = 0, xx = 0, xy = 0, yy = 0;
        for (Dot d : p) if (good(d)) n++, x += d.x, y += d.y;
        if (n == 0) return 0.0;
        x /= n, y /= n;
        for (Dot d : p) {
            if (!good(d)) continue;
            xx += (d.x - x) * (d.x - x), xy += (d.x - x) * (d.y - y), yy += (d.y - y) * (d.y - y);
        }
        return flat ? std::sqrt((xx + yy) / n) : flt::pow(std::max(0.0, xx * yy - xy * xy) / (n * n), 0.25);
    };
    std::size_t n = c.functions.size();
    double lengths = spread(dots, true), whole = spread(dots, false);
    bool flat = whole < 1e-4 * lengths;               // it's all on a line
    if (flat) whole = lengths;
    std::vector<double> sizes, chances(n, 1.0 / (double)n);
    for (const Points& f : c.functions) {
        std::vector<Dot> copy(dots);
        use(f, copy);
        sizes.push_back(whole > 0 ? std::min(0.95, std::max(1e-6, spread(copy, flat) / whole)) : 0.5);
    }
    double low = 0, high = 100;
    for (int k = 0; k < 60; k++) {
        double middle = (low + high) / 2, sum = 0;
        for (double s : sizes) sum += flt::pow(s, middle);
        (sum > 1 ? low : high) = middle;
    }
    double sum = 0;
    for (std::size_t i = 0; i < n; i++) sum += chances[i] = std::max(0.01, flt::pow(sizes[i], low));
    for (double& p : chances) p /= sum;
    return chances;
}

struct Linear {                        // x, y -> a x + b y + e, c x + d y + f
    double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
    Dot operator()(Dot p) const { return {a * p.x + b * p.y + e, c * p.x + d * p.y + f}; }
    Linear after(const Linear& g) const {              // this one after g
        Dot at = (*this)({g.e, g.f});
        return {a * g.a + b * g.c, a * g.b + b * g.d, c * g.a + d * g.c, c * g.b + d * g.d, at.x, at.y};
    }
};

// Is f just that, for all these dots?
bool linear(const Points& f, const std::vector<Dot>& dots, const Box& box, Linear& found) {
    double size = std::max({box.size(), 1e-9, 1e-9 * std::fabs(box.x0), 1e-9 * std::fabs(box.y0)});
    std::vector<Dot> three{{box.x0, box.y0}, {box.x0 + size, box.y0}, {box.x0, box.y0 + size}};
    use(f, three);
    for (Dot p : three) if (!good(p)) return false;
    Dot at = three[0];
    found.a = (three[1].x - at.x) / size, found.c = (three[1].y - at.y) / size;
    found.b = (three[2].x - at.x) / size, found.d = (three[2].y - at.y) / size;
    found.e = at.x - found.a * box.x0 - found.b * box.y0;
    found.f = at.y - found.c * box.x0 - found.d * box.y0;
    std::vector<Dot> made(dots);
    use(f, made);
    double close = 1e-10 * std::max({size, std::fabs(box.x0), std::fabs(box.x1), std::fabs(box.y0), std::fabs(box.y1)});
    for (std::size_t i = 0; i < dots.size(); i++) {
        Dot p = found(dots[i]);
        if (!(std::fabs(p.x - made[i].x) <= close && std::fabs(p.y - made[i].y) <= close)) return false;
    }
    return true;
}

// A copy in a copy in a copy: the functions to use, the last one first.
struct Piece {
    std::vector<unsigned char> way;
    Linear whole;                      // all of them as one, if they are linear
    double chance = 1, size = INFINITY;                // the size is that in the picture, where 1 fills it
    bool operator<(const Piece& p) const { return size < p.size; }
};

// The pieces that can be seen, until they are small or many.
std::vector<Piece> pieces(const Copies& c, const std::vector<double>& chances, const std::vector<Linear>& lines,
                          const std::vector<Dot>& dots, const Box& known, const Box& seen) {
    const std::size_t most = c.alone && lines.empty() ? 100 : 4000, tested = c.alone ? 16 : 48;
    double left = c.alone ? 2e4 : 2e7;                 // how many times to use a function
    std::vector<Dot> some;
    for (std::size_t i = 0; i < tested; i++) some.push_back(dots[i * (dots.size() - 1) / (tested - 1)]);
    double more = 0.02 * known.size();                   // the dots may not be the very last ones
    const Box all{known.x0 - more, known.x1 + more, known.y0 - more, known.y1 + more};
    std::vector<Dot> corners{{all.x0, all.y0}, {all.x0, all.y1}, {all.x1, all.y0}, {all.x1, all.y1}};
    std::priority_queue<Piece> found;
    found.push({});
    while (!found.empty() && found.size() < most && found.top().size > 1.0 / 32 && left > 0) {
        check_interrupt();
        Piece old = found.top();
        found.pop();
        for (std::size_t f = 0; f < c.functions.size(); f++) {
            if (chances[f] == 0) continue;
            Piece piece = old;
            piece.way.push_back((unsigned char)f);
            piece.chance *= chances[f];
            Box box;
            if (!lines.empty()) {
                piece.whole = old.whole.after(lines[f]);
                for (Dot p : corners) box.add(piece.whole(p));
                left -= 40;
            } else {
                std::vector<Dot> image(some);
                for (std::size_t k = piece.way.size(); k-- > 0;) use(c.functions[piece.way[k]], image);
                left -= (double)(image.size() * piece.way.size());
                box = around(image);
                if (!(box.x0 <= box.x1)) continue;
                double room = 0.5 * box.size();        // these are only a few of its dots
                box.x0 -= room, box.x1 += room, box.y0 -= room, box.y1 += room;
            }
            if (!box.touches(seen)) continue;
            piece.size = std::max((box.x1 - box.x0) / (seen.x1 - seen.x0), (box.y1 - box.y0) / (seen.y1 - seen.y0));
            found.push(std::move(piece));
        }
    }
    std::vector<Piece> r;
    for (; !found.empty(); found.pop()) r.push_back(found.top());
    return r;
}

// Which column or row a number is in, or a large number if it's in none.
class Place {
public:
    Place(const std::vector<double>& edges, std::size_t count)
        : edges_(edges), count_(count), from_(edges.front()), scale_((double)count / (edges.back() - edges.front())) {}
    std::size_t operator()(double v) const {
        if (!(v >= edges_.front() && v < edges_.back())) return NONE;
        if (edges_.size() == 2) return std::min(count_ - 1, (std::size_t)((v - from_) * scale_));
        return (std::size_t)(std::upper_bound(edges_.begin(), edges_.end(), v) - edges_.begin()) - 1;
    }
    static constexpr std::size_t NONE = (std::size_t)-1;

private:
    const std::vector<double>& edges_;
    std::size_t count_;
    double from_, scale_;
};

// The dots in one place, and which copy has the most of them (as Boyer and Moore count votes).
struct Count {
    std::uint32_t dots = 0, lead = 0;
    std::uint32_t copy = 0;
    void add(std::uint32_t more, std::uint32_t votes, std::uint32_t which) {
        dots += more;
        if (which == copy) lead += votes;
        else if (lead >= votes) lead -= votes;
        else copy = which, lead = votes - lead;
    }
};

}  // namespace

CopiesPicture copies(const Copies& c) {
    std::size_t n = c.functions.size(), many = c.alone ? 64 : 256;
    if (n == 0 || n > 200) throw std::invalid_argument("there must be from 1 to 200 copies");
    std::vector<double> chances(n, 1.0 / (double)n);
    if (c.weights.empty()) {
        chances = even(c, wander(c, chances, many, c.alone ? 4 : 16, 1));
    } else {
        double sum = 0;
        for (double w : c.weights) sum += w;
        if (c.weights.size() != n || !(sum > 0) || !(sum < INFINITY)) throw std::invalid_argument("wrong weights");
        for (std::size_t i = 0; i < n; i++) chances[i] = c.weights[i] / sum;
    }
    std::vector<Dot> dots = wander(c, chances, many, c.alone ? 32 : 256, 2);
    Box all = around(dots);
    CopiesPicture r;
    r.range = {all.x0, all.x1, all.y0, all.y1};
    std::vector<double> x, y;
    for (Dot p : dots) x.push_back(p.x), y.push_back(p.y);
    for (int d = 0; d < 2; d++) {                      // a few dots may be very far out
        std::vector<double>& v = d ? y : x;
        std::sort(v.begin(), v.end());
        double low = v[v.size() / 100], high = v[v.size() - 1 - v.size() / 100], wide = high - low;
        if (wide > 0 && v.back() - v.front() > 5 * wide) r.range[2 * d] = low - wide / 2, r.range[2 * d + 1] = high + wide / 2;
    }
    if (c.columns == 0 || c.rows == 0) return r;

    std::vector<Linear> lines(n);
    for (std::size_t f = 0; f < n; f++) {
        if (linear(c.functions[f], dots, all, lines[f])) continue;
        lines.clear();
        break;
    }
    bool alone = c.alone && lines.empty();
    Box seen;
    seen.add({c.xs.front(), c.ys.front()}), seen.add({c.xs.back(), c.ys.back()});
    std::vector<Piece> parts = pieces(c, chances, lines, dots, all, seen);

    // How many dots each piece gets, in groups that are about equally large.
    std::vector<std::size_t> until{0};
    double sum = 0, now = 0;
    for (const Piece& p : parts) sum += p.chance;
    for (const Piece& p : parts) {
        now += p.chance;
        until.push_back(std::min(c.dots, (std::size_t)(now / sum * (double)c.dots + 0.5)));
    }
    Place across(c.xs, c.columns), up(c.ys, c.rows);
    std::vector<std::vector<Count>> counts(GROUPS);
    auto job = [&](std::size_t group) {
        std::vector<Count>& mine = counts[group];
        mine.resize(c.columns * c.rows);
        std::size_t from = c.dots * group / GROUPS, to = c.dots * (group + 1) / GROUPS;
        Random random(1000 + group);
        std::vector<Dot> batch;
        std::size_t k = (std::size_t)(std::upper_bound(until.begin(), until.end(), from) - until.begin());
        for (; from < to && k < until.size(); k++) {
            const Piece& piece = parts[k - 1];
            for (std::size_t end = std::min(to, until[k]); from < end;) {
                check_interrupt();
                std::size_t size = std::min<std::size_t>(end - from, 4096);
                batch.resize(size);
                for (Dot& p : batch) p = dots[random.next() % dots.size()];
                if (!lines.empty()) for (Dot& p : batch) p = piece.whole(p);
                else for (std::size_t i = piece.way.size(); i-- > 0;) use(c.functions[piece.way[i]], batch);
                std::uint32_t copy = piece.way.empty() ? 0 : piece.way[0];
                for (Dot p : batch) {
                    std::size_t i = across(p.x), j = up(p.y);
                    if (i != Place::NONE && j != Place::NONE) mine[j * c.columns + i].add(1, 1, copy);
                }
                from += size;
            }
        }
    };
    if (!parts.empty()) {
        if (alone) for (std::size_t g = 0; g < GROUPS; g++) job(g);
        else in_parallel(GROUPS, (double)c.dots * (lines.empty() ? 200 : 10), job);
    }

    std::vector<Count> whole(c.columns * c.rows);
    std::vector<std::uint32_t> some;
    for (std::size_t i = 0; i < whole.size(); i++) {
        for (const auto& count : counts) if (!count.empty()) whole[i].add(count[i].dots, count[i].lead, count[i].copy);
        if (whole[i].dots) some.push_back(whole[i].dots);
    }
    r.values.assign(whole.size(), -1.0f);
    if (some.empty()) return r;
    auto middle = some.begin() + (std::ptrdiff_t)(some.size() / 2);
    std::nth_element(some.begin(), middle, some.end());
    r.usual = *middle;
    r.most = *std::max_element(some.begin(), some.end());
    for (std::size_t i = 0; i < whole.size(); i++)
        if (whole[i].dots) r.values[i] = (float)(whole[i].copy + std::sqrt(whole[i].dots / (r.most + 1)));
    return r;
}

}  // namespace ash
