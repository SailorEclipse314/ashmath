#include "plot.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

#include "parallel.hpp"

namespace ash {
namespace {

using C = std::complex<double>;

constexpr double NONE = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t LANES = 64;       // points worked out together
constexpr double STEP_TIME = 8;         // nanoseconds for a step at one point, roughly

// -0i would put a number on the wrong side of a branch cut.
C tidy(C z) { return {z.real() + 0.0, z.imag() + 0.0}; }

template <class T>
T whole_power(T x, long long n) {
    if (n < 0) return T(1) / whole_power(x, -n);
    T r(1);
    for (; n; n >>= 1, x *= x)
        if (n & 1) r *= x;
    return r;
}

bool is_finite(C z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

C complex_power(C a, C b) {
    if (a == 0.0) return b.real() > 0 ? C(0) : b == 0.0 ? C(1) : C(NONE, NONE);
    return std::exp(b * std::log(a));
}

// The functions with a cut along the real axis, with the values ashmath has on it.
C complex_asin(C z) { return z.imag() == 0 && z.real() > 1 ? -std::asin(-z) : std::asin(z); }
C complex_atanh(C z) {
    return z.imag() == 0 && z.real() > 1 ? -std::atanh(-z) : std::atanh(z);
}

}  // namespace

FloatStep::Kind float_step_kind(const std::string& name) {
    using S = FloatStep;
    static const std::map<std::string, S::Kind> kinds = {
        {"var", S::variable}, {"c", S::constant}, {"neg", S::negate}, {"add", S::add},
        {"sub", S::subtract}, {"mul", S::multiply}, {"div", S::divide}, {"power", S::power},
        {"root", S::root}, {"real", S::real}, {"imag", S::imaginary},
        {"conjugate", S::conjugate}, {"abs", S::absolute}, {"arg", S::argument},
        {"sqrt", S::sqrt}, {"exp", S::exp}, {"ln", S::ln}, {"sin", S::sin}, {"cos", S::cos},
        {"tan", S::tan}, {"sec", S::sec}, {"csc", S::csc}, {"cot", S::cot}, {"asin", S::asin},
        {"acos", S::acos}, {"atan", S::atan}, {"sinh", S::sinh}, {"cosh", S::cosh},
        {"tanh", S::tanh}, {"asinh", S::asinh}, {"acosh", S::acosh}, {"atanh", S::atanh}};
    auto found = kinds.find(name);
    if (found == kinds.end()) throw std::invalid_argument("unknown step: " + name);
    return found->second;
}

FloatFormula::FloatFormula(std::vector<FloatStep> steps, std::vector<std::size_t> outputs,
                           std::size_t variables)
    : steps_(std::move(steps)), outputs_(std::move(outputs)), variables_(variables) {
    auto need = [](bool fine) {
        if (!fine) throw std::invalid_argument("a formula's steps are out of order");
    };
    need(!outputs_.empty());
    for (std::size_t o : outputs_) need(o < steps_.size());
    for (std::size_t i = 0; i < steps_.size(); i++) {
        FloatStep& s = steps_[i];
        switch (s.kind) {
            case FloatStep::variable: need(s.a < variables_); break;
            case FloatStep::constant: real_ = real_ && s.value.imag() == 0; break;
            case FloatStep::root: need(s.a < i && s.n > 0); break;
            case FloatStep::add:
            case FloatStep::subtract:
            case FloatStep::multiply:
            case FloatStep::divide:
            case FloatStep::power: need(s.a < i && s.b < i); break;
            default: need(s.a < i);
        }
        if (s.kind == FloatStep::power && steps_[s.b].kind == FloatStep::constant) {
            C n = steps_[s.b].value;
            if (n.imag() == 0 && std::fabs(n.real()) <= 64 && n.real() == std::floor(n.real())) {
                s.kind = FloatStep::whole_power;
                s.n = (long long)n.real();
            }
        }
    }
}

void FloatFormula::operator()(std::size_t count, const double* in,
                              const std::vector<double>& more, double* out) const {
    if (more.size() > variables_) throw std::invalid_argument("too many values");
    std::size_t given = variables_ - more.size(), pieces = (count + LANES - 1) / LANES;
    in_parallel(pieces, STEP_TIME * (double)count * (double)steps_.size(), [&](std::size_t i) {
        std::size_t start = i * LANES;
        some(std::min(LANES, count - start), in + start * given, more,
             out + start * outputs_.size());
    });
}

// Real numbers first, because they are much faster. A step that has no real
// answer gives NaN, and only those points are worked out again with complex ones.
void FloatFormula::some(std::size_t count, const double* in, const std::vector<double>& more,
                        double* out) const {
    std::size_t given = variables_ - more.size(), width = outputs_.size();
    thread_local std::vector<double> results;
    results.resize(steps_.size() * LANES);
    if (real_) {
        for (std::size_t i = 0; i < steps_.size(); i++) {
            const FloatStep& s = steps_[i];
            const double *a = &results[s.kind == FloatStep::variable ? 0 : s.a * LANES],
                         *b = &results[s.b * LANES];
            double* r = &results[i * LANES];
            auto each = [&](auto f) {
                for (std::size_t k = 0; k < count; k++) r[k] = f(a[k]);
            };
            auto both = [&](auto f) {
                for (std::size_t k = 0; k < count; k++) r[k] = f(a[k], b[k]);
            };
            switch (s.kind) {
                case FloatStep::variable:
                    for (std::size_t k = 0; k < count; k++)
                        r[k] = s.a < given ? in[k * given + s.a] : more[s.a - given];
                    break;
                case FloatStep::constant: std::fill(r, r + count, s.value.real()); break;
                case FloatStep::negate: each([](double x) { return -x; }); break;
                case FloatStep::add: both([](double x, double y) { return x + y; }); break;
                case FloatStep::subtract: both([](double x, double y) { return x - y; }); break;
                case FloatStep::multiply: both([](double x, double y) { return x * y; }); break;
                case FloatStep::divide: both([](double x, double y) { return x / y; }); break;
                case FloatStep::power:
                    both([](double x, double y) {
                        return std::isnan(x) || std::isnan(y) ? NONE : std::pow(x, y);
                    });
                    break;
                case FloatStep::whole_power:
                    if (s.n == 2) each([](double x) { return x * x; });
                    else each([&](double x) { return x == x ? whole_power(x, s.n) : NONE; });
                    break;
                case FloatStep::root:
                    each([&](double x) { return x < 0 ? NONE : std::pow(x, 1 / (double)s.n); });
                    break;
                case FloatStep::real:
                case FloatStep::conjugate: each([](double x) { return x; }); break;
                case FloatStep::imaginary: each([](double x) { return x == x ? 0 : NONE; }); break;
                case FloatStep::absolute: each([](double x) { return std::fabs(x); }); break;
                case FloatStep::argument:
                    each([](double x) { return x != x ? NONE : x < 0 ? std::acos(-1.0) : 0; });
                    break;
                case FloatStep::sqrt: each([](double x) { return std::sqrt(x); }); break;
                case FloatStep::exp: each([](double x) { return std::exp(x); }); break;
                case FloatStep::ln: each([](double x) { return std::log(x); }); break;
                case FloatStep::sin: each([](double x) { return std::sin(x); }); break;
                case FloatStep::cos: each([](double x) { return std::cos(x); }); break;
                case FloatStep::tan: each([](double x) { return std::tan(x); }); break;
                case FloatStep::sec: each([](double x) { return 1 / std::cos(x); }); break;
                case FloatStep::csc: each([](double x) { return 1 / std::sin(x); }); break;
                case FloatStep::cot: each([](double x) { return 1 / std::tan(x); }); break;
                case FloatStep::asin: each([](double x) { return std::asin(x); }); break;
                case FloatStep::acos: each([](double x) { return std::acos(x); }); break;
                case FloatStep::atan: each([](double x) { return std::atan(x); }); break;
                case FloatStep::sinh: each([](double x) { return std::sinh(x); }); break;
                case FloatStep::cosh: each([](double x) { return std::cosh(x); }); break;
                case FloatStep::tanh: each([](double x) { return std::tanh(x); }); break;
                case FloatStep::asinh: each([](double x) { return std::asinh(x); }); break;
                case FloatStep::acosh: each([](double x) { return std::acosh(x); }); break;
                case FloatStep::atanh: each([](double x) { return std::atanh(x); }); break;
            }
        }
        for (std::size_t j = 0; j < width; j++)
            for (std::size_t k = 0; k < count; k++)
                out[k * width + j] = results[outputs_[j] * LANES + k];
    }
    for (std::size_t k = 0; k < count; k++)
        for (std::size_t j = 0; j < width; j++) {
            double& r = out[k * width + j];
            if (real_ && r == r) {
                if (std::isinf(r)) r = NONE;
                continue;
            }
            C z = with_complex(j, in + k * given, more);
            bool real = is_finite(z) && std::fabs(z.imag()) <= 1e-12 * std::fabs(z.real());
            r = real ? z.real() : NONE;
        }
}

C FloatFormula::with_complex(std::size_t output, const double* in,
                             const std::vector<double>& more) const {
    std::size_t given = variables_ - more.size(), last = outputs_[output];
    thread_local std::vector<C> results;
    results.resize(steps_.size());
    for (std::size_t i = 0; i <= last; i++) {
        const FloatStep& s = steps_[i];
        C a, b, r;
        if (s.kind != FloatStep::variable) a = results[s.a], b = results[s.b];
        switch (s.kind) {
            case FloatStep::variable: r = s.a < given ? in[s.a] : more[s.a - given]; break;
            case FloatStep::constant: r = s.value; break;
            case FloatStep::negate: r = -a; break;
            case FloatStep::add: r = a + b; break;
            case FloatStep::subtract: r = a - b; break;
            case FloatStep::multiply: r = a * b; break;
            case FloatStep::divide: r = b == 0.0 ? C(NONE, NONE) : a / b; break;
            case FloatStep::power: r = complex_power(a, b); break;
            case FloatStep::whole_power:
                r = a == 0.0 && s.n < 0 ? C(NONE, NONE) : whole_power(a, s.n);
                break;
            case FloatStep::root: r = a == 0.0 ? C(0) : std::pow(a, 1 / (double)s.n); break;
            case FloatStep::real: r = a.real(); break;
            case FloatStep::imaginary: r = a.imag(); break;
            case FloatStep::conjugate: r = std::conj(a); break;
            case FloatStep::absolute: r = std::abs(a); break;
            case FloatStep::argument: r = std::arg(a); break;
            case FloatStep::sqrt: r = std::sqrt(a); break;
            case FloatStep::exp: r = std::exp(a); break;
            case FloatStep::ln: r = a == 0.0 ? C(NONE, NONE) : std::log(a); break;
            case FloatStep::sin: r = std::sin(a); break;
            case FloatStep::cos: r = std::cos(a); break;
            case FloatStep::tan: r = std::tan(a); break;
            case FloatStep::sec: r = 1.0 / std::cos(a); break;
            case FloatStep::csc: r = 1.0 / std::sin(a); break;
            case FloatStep::cot: r = 1.0 / std::tan(a); break;
            case FloatStep::asin: r = complex_asin(a); break;
            case FloatStep::acos: r = std::acos(-1.0) / 2 - complex_asin(a); break;
            case FloatStep::atan: r = std::atan(a); break;
            case FloatStep::sinh: r = std::sinh(a); break;
            case FloatStep::cosh: r = std::cosh(a); break;
            case FloatStep::tanh: r = std::tanh(a); break;
            case FloatStep::asinh: r = std::asinh(a); break;
            case FloatStep::acosh: r = std::acosh(a); break;
            case FloatStep::atanh: r = complex_atanh(a); break;
        }
        if (!is_finite(r)) return {NONE, NONE};
        results[i] = tidy(r);
    }
    return results[last];
}

// ---------------------------------------------------------------------------
// Curves
// ---------------------------------------------------------------------------

namespace {

constexpr double FAR = 1e6;    // nothing is put further out than this

struct Sample {
    double t;
    std::array<double, 3> at{};    // scaled
    bool exists = false;
};

// (x - center) * scale for each coordinate. False if the point doesn't exist.
bool place(const double* point, const View& view, std::array<double, 3>& at) {
    for (std::size_t d = 0; d < view.dimensions; d++) {
        if (!std::isfinite(point[d])) return false;
        at[d] = std::max(-FAR, std::min(FAR, (point[d] - view.center[d]) * view.scale[d]));
    }
    return true;
}

// Are both points out of view on the same side, so the piece between them is too?
bool unseen(const Sample& p, const Sample& q, const View& view) {
    for (std::size_t d = 0; d < view.dimensions; d++) {
        double limit = view.limit[d];
        if ((p.at[d] > limit && q.at[d] > limit) || (p.at[d] < -limit && q.at[d] < -limit))
            return true;
    }
    return false;
}

double distance(const Sample& p, const Sample& q, std::size_t dimensions) {
    double total = 0;
    for (std::size_t d = 0; d < dimensions; d++) {
        double gap = p.at[d] - q.at[d];
        total += gap * gap;
    }
    return std::sqrt(total);
}

}  // namespace

std::vector<float> curve_points(const Points& f, double a, double b, std::size_t count,
                                const View& view, std::size_t most) {
    // Not in the middle: there a jump could be missed, because sign(0) is halfway.
    constexpr double PART = 0.47;
    constexpr int DEEPEST = 24;
    constexpr double SMOOTH = 0.15, GAP = 2, BIG_GAP = 100;   // pixels

    if (count < 2) throw std::invalid_argument("a curve needs 2 points or more");
    std::vector<Sample> samples;
    std::vector<double> in, out;
    auto sample = [&](const std::vector<double>& ts) {
        out.resize(ts.size() * view.dimensions);
        f(ts.size(), ts.data(), out.data());
        for (std::size_t i = 0; i < ts.size(); i++) {
            Sample s;
            s.t = ts[i];
            s.exists = place(&out[i * view.dimensions], view, s.at);
            samples.push_back(s);
        }
    };
    for (std::size_t i = 0; i < count; i++)
        in.push_back(i + 1 == count ? b : a + (b - a) * ((double)i / (double)(count - 1)));
    sample(in);

    struct Piece {
        std::size_t from, to;
    };
    std::vector<Piece> pieces, next;
    for (std::size_t i = 0; i + 1 < count; i++) pieces.push_back({i, i + 1});
    std::vector<double> breaks;    // the t after which the line is broken

    for (int depth = 0; !pieces.empty(); depth++) {
        // Which pieces can be seen, or have one end where the curve stops?
        next.clear();
        in.clear();
        for (const Piece& piece : pieces) {
            const Sample &p = samples[piece.from], &q = samples[piece.to];
            if ((!p.exists && !q.exists) || (p.exists && q.exists && unseen(p, q, view))) continue;
            double t = p.t + (q.t - p.t) * PART;
            bool deep = depth >= DEEPEST || t == p.t || t == q.t;
            if (!deep && samples.size() + in.size() < most) {
                next.push_back(piece);
                in.push_back(t);
                continue;
            }
            // Out of points before it was clear? Then only a big gap counts as a jump.
            double gap = deep ? GAP : BIG_GAP;
            if (p.exists && q.exists && distance(p, q, view.dimensions) > gap)
                breaks.push_back(p.t);
        }
        pieces.clear();
        std::size_t first = samples.size();
        if (!in.empty()) sample(in);
        for (std::size_t i = 0; i < next.size(); i++) {
            std::size_t m = first + i;
            const Sample &p = samples[next[i].from], &q = samples[next[i].to], &s = samples[m];
            bool split = true;
            if (p.exists && q.exists && s.exists) {
                Sample straight;
                for (std::size_t d = 0; d < view.dimensions; d++)
                    straight.at[d] = p.at[d] + (q.at[d] - p.at[d]) * PART;
                double off = distance(s, straight, view.dimensions);
                double size = distance(p, q, view.dimensions);
                split = off > SMOOTH;
                // A bend this small is fine unless the curve is really in two places.
                if (off < 1 && size < GAP) split = false;
            }
            if (split) {
                pieces.push_back({next[i].from, m});
                pieces.push_back({m, next[i].to});
            }
        }
    }

    std::sort(samples.begin(), samples.end(),
              [](const Sample& p, const Sample& q) { return p.t < q.t; });
    std::sort(breaks.begin(), breaks.end());
    if (a > b) std::reverse(samples.begin(), samples.end());
    std::vector<float> points;
    points.reserve(samples.size() * view.dimensions);
    auto lift = [&] {
        for (std::size_t d = 0; d < view.dimensions; d++) points.push_back((float)NONE);
    };
    bool down = false;             // is the pen on the paper?
    for (const Sample& s : samples) {
        if (!s.exists) {
            if (down) lift();
            down = false;
            continue;
        }
        for (std::size_t d = 0; d < view.dimensions; d++) points.push_back((float)s.at[d]);
        down = true;
        if (std::binary_search(breaks.begin(), breaks.end(), s.t)) {
            lift();
            down = false;
        }
    }
    return points;
}

// ---------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------

Triangles surface_triangles(const Points& f, const std::array<double, 4>& range,
                            std::size_t columns, std::size_t rows, std::size_t mesh, bool graph,
                            const View& view) {
    if (columns < 1 || rows < 1) throw std::invalid_argument("a surface needs 1 cell or more");
    if (view.dimensions != 3) throw std::invalid_argument("a surface needs 3 dimensions");
    using Place = std::array<double, 3>;
    std::size_t wide = columns + 1, count = wide * (rows + 1);
    std::vector<double> in(2 * count), out(3 * count);
    std::vector<Place> at(count);
    std::vector<char> exists(count);
    for (std::size_t j = 0; j <= rows; j++)
        for (std::size_t i = 0; i <= columns; i++) {
            in[2 * (j * wide + i)] = range[0] + (range[1] - range[0]) * ((double)i / (double)columns);
            in[2 * (j * wide + i) + 1] = range[2] + (range[3] - range[2]) * ((double)j / (double)rows);
        }
    f(count, in.data(), out.data());
    for (std::size_t k = 0; k < count; k++) exists[k] = place(&out[3 * k], view, at[k]);

    // Where the surface stops, as at the rim of sqrt(1 - x**2 - y**2), the grid
    // points just outside are moved to the edge. Otherwise it would look torn.
    struct Edge {
        std::size_t outside;
        double u, v, u_out, v_out;     // a point that exists and one that doesn't
    };
    std::vector<Edge> edges;
    for (std::size_t j = 0; j <= rows; j++)
        for (std::size_t i = 0; i <= columns; i++) {
            std::size_t k = j * wide + i;
            if (exists[k]) continue;
            // Straight neighbours first, then the ones across a corner.
            static const int around[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                             {1, 1}, {-1, -1}, {1, -1}, {-1, 1}};
            for (const auto& way : around) {
                std::size_t x = i + (std::size_t)way[0], y = j + (std::size_t)way[1];
                if (x > columns || y > rows || !exists[y * wide + x]) continue;
                std::size_t n = y * wide + x;
                edges.push_back({k, in[2 * n], in[2 * n + 1], in[2 * k], in[2 * k + 1]});
                break;
            }
        }
    if (!edges.empty()) {
        std::vector<double> middle(2 * edges.size()), value(3 * edges.size());
        std::vector<Place> last(edges.size());
        std::vector<char> found(edges.size());
        for (int round = 0; round < 24; round++) {
            for (std::size_t e = 0; e < edges.size(); e++) {
                middle[2 * e] = (edges[e].u + edges[e].u_out) / 2;
                middle[2 * e + 1] = (edges[e].v + edges[e].v_out) / 2;
            }
            f(edges.size(), middle.data(), value.data());
            for (std::size_t e = 0; e < edges.size(); e++) {
                Place p{};
                if (place(&value[3 * e], view, p)) {
                    last[e] = p;
                    found[e] = 1;
                    edges[e].u = middle[2 * e], edges[e].v = middle[2 * e + 1];
                } else {
                    edges[e].u_out = middle[2 * e], edges[e].v_out = middle[2 * e + 1];
                }
            }
        }
        for (std::size_t e = 0; e < edges.size(); e++)
            if (found[e]) at[edges[e].outside] = last[e], exists[edges[e].outside] = 1;
    }

    Triangles r;
    std::vector<Place> normals(count);
    auto jumps = [&](std::size_t p, std::size_t q) {   // from above the view to below it
        double low = std::min(at[p][2], at[q][2]), high = std::max(at[p][2], at[q][2]);
        return graph && low < -view.limit[2] && high > view.limit[2];
    };
    auto triangle = [&](std::size_t p, std::size_t q, std::size_t s) {
        if (!exists[p] || !exists[q] || !exists[s] || jumps(p, q) || jumps(q, s) || jumps(p, s))
            return;
        Place a, b;
        for (std::size_t d = 0; d < 3; d++) a[d] = at[q][d] - at[p][d], b[d] = at[s][d] - at[p][d];
        Place n = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        for (std::size_t k : {p, q, s}) {
            r.corners.push_back((std::uint32_t)k);
            for (std::size_t d = 0; d < 3; d++) normals[k][d] += n[d];
        }
    };
    for (std::size_t j = 0; j < rows; j++)
        for (std::size_t i = 0; i < columns; i++) {
            std::size_t k = j * wide + i;
            // Cut each cell along the diagonal whose two ends exist.
            if (exists[k] && exists[k + wide + 1]) {
                triangle(k, k + 1, k + wide + 1);
                triangle(k, k + wide + 1, k + wide);
            } else {
                triangle(k, k + 1, k + wide);
                triangle(k + 1, k + wide + 1, k + wide);
            }
        }

    // Edges of the grid that are the same place in space, as on a ball or a tube,
    // share their normals, so that no seam shows.
    auto together = [&](std::size_t p, std::size_t q) {
        if (!exists[p] || !exists[q]) return false;
        double gap = 0;
        for (std::size_t d = 0; d < 3; d++) gap = std::max(gap, std::fabs(at[p][d] - at[q][d]));
        return gap < 1e-9 * (1 + std::fabs(at[p][0]) + std::fabs(at[p][1]) + std::fabs(at[p][2]));
    };
    auto share = [&](std::size_t start, std::size_t step, std::size_t number, std::size_t across) {
        bool one_point = true;
        for (std::size_t i = 1; i < number; i++)
            one_point = one_point && together(start, start + i * step);
        if (one_point) {
            Place total{};
            for (std::size_t i = 0; i < number; i++)
                for (std::size_t d = 0; d < 3; d++) total[d] += normals[start + i * step][d];
            for (std::size_t i = 0; i < number; i++) normals[start + i * step] = total;
        }
        if (!across) return;
        for (std::size_t i = 0; i < number; i++) {
            std::size_t p = start + i * step, q = p + across;
            if (!together(p, q)) continue;
            double same = 0;       // on a Moebius strip they point opposite ways
            for (std::size_t d = 0; d < 3; d++) same += normals[p][d] * normals[q][d];
            double sign = same < 0 ? -1 : 1;
            for (std::size_t d = 0; d < 3; d++) {
                normals[p][d] += sign * normals[q][d];
                normals[q][d] = sign * normals[p][d];
            }
        }
    };
    if (!graph) {
        share(0, wide, rows + 1, columns);
        share(columns, wide, rows + 1, 0);
        share(0, 1, wide, rows * wide);
        share(rows * wide, 1, wide, 0);
    }

    r.vertices.reserve(6 * count);
    for (std::size_t k = 0; k < count; k++) {
        const Place& n = normals[k];
        double size = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (std::size_t d = 0; d < 3; d++) r.vertices.push_back(exists[k] ? (float)at[k][d] : 0);
        for (std::size_t d = 0; d < 3; d++)
            r.vertices.push_back(size > 0 ? (float)(n[d] / size) : d == 2 ? 1.0f : 0.0f);
    }

    auto line = [&](std::size_t p, std::size_t q) {
        if (!exists[p] || !exists[q] || jumps(p, q)) return;
        r.lines.push_back((std::uint32_t)p);
        r.lines.push_back((std::uint32_t)q);
    };
    if (mesh)
        for (std::size_t m = 0; m <= mesh; m++) {
            std::size_t i = (m * columns + mesh / 2) / mesh, j = (m * rows + mesh / 2) / mesh;
            for (std::size_t k = 0; k < rows; k++) line(k * wide + i, (k + 1) * wide + i);
            for (std::size_t k = 0; k < columns; k++) line(j * wide + k, j * wide + k + 1);
        }
    return r;
}

}  // namespace ash
