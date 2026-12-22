#include "analytic.hpp"

#include "parallel.hpp"

namespace ash {
namespace {

const Box ONE = Box::whole(1);
const Box PLUS_I{{}, {1, 1}}, MINUS_I{{}, {-1, -1}};

bool same(const Box& z, const Box& w) {
    return equal(z.re.lower, w.re.lower) && equal(z.re.upper, w.re.upper) &&
           equal(z.im.lower, w.im.lower) && equal(z.im.upper, w.im.upper);
}

}  // namespace

// ---------------------------------------------------------------------------
// Reading the steps
// ---------------------------------------------------------------------------

std::size_t Analytic::make(Kind kind, std::size_t a, std::size_t b, long long n) {
    auto [place, is_new] = known_.try_emplace({(int)kind, a, b, n}, nodes_.size());
    if (is_new) {
        bool two = kind == add || kind == multiply || kind == divide;
        bool fixed = kind != variable && nodes_[a].is_constant && (!two || nodes_[b].is_constant);
        nodes_.push_back({kind, a, b, n, {}, fixed});
    }
    return place->second;
}

std::size_t Analytic::number(const Box& value) {
    for (std::size_t i = 0; i < nodes_.size(); i++)
        if (nodes_[i].kind == constant && same(nodes_[i].value, value)) return i;
    nodes_.push_back({constant, 0, 0, 0, value, true});
    return nodes_.size() - 1;
}

std::size_t Analytic::sum(std::size_t a, std::size_t b) {
    if (nodes_[a].kind == constant && nodes_[a].value.is_zero()) return b;
    if (nodes_[b].kind == constant && nodes_[b].value.is_zero()) return a;
    return make(add, std::min(a, b), std::max(a, b));
}

std::size_t Analytic::product(std::size_t a, std::size_t b) {
    if (a == b) return raised(a, 2);
    if (nodes_[a].kind == constant && same(nodes_[a].value, ONE)) return b;
    if (nodes_[b].kind == constant && same(nodes_[b].value, ONE)) return a;
    return make(multiply, std::min(a, b), std::max(a, b));
}

std::size_t Analytic::raised(std::size_t a, long long n) {
    if (n == 0) return number(ONE);
    if (n == 1) return a;
    if (n < 0) return make(divide, number(ONE), raised(a, -n));
    return make(power, a, 0, n);
}

std::size_t Analytic::called(const std::string& name, std::size_t a) {
    auto times_i = [&](std::size_t x) { return product(number(PLUS_I), x); };
    auto over_i = [&](std::size_t x) { return product(number(MINUS_I), x); };
    auto sin = [&](std::size_t x) { return make(sine, make(wave, x)); };
    auto cos = [&](std::size_t x) { return make(cosine, make(wave, x)); };
    auto log = [&](std::size_t x) { return make(ln, x); };
    auto shifted = [&](long long n, std::size_t x) { return sum(number(Box::whole(n)), x); };
    auto minus = [&](std::size_t x) { return product(number(Box::whole(-1)), x); };
    auto half = [&](std::size_t x) {
        Real h = Real::from_decimal(5, -1);
        return product(number({{h, h}, {}}), x);
    };

    if (name == "exp") return make(exp, a);
    if (name == "ln") return log(a);
    if (name == "sqrt") return make(sqrt, a);
    if (name == "sin") return sin(a);
    if (name == "cos") return cos(a);
    if (name == "sinh") return over_i(sin(times_i(a)));
    if (name == "cosh") return cos(times_i(a));
    if (name == "asin")
        return over_i(log(sum(times_i(a), make(sqrt, shifted(1, minus(raised(a, 2)))))));
    if (name == "asinh") return log(sum(a, make(sqrt, shifted(1, raised(a, 2)))));
    if (name == "acosh")
        return log(sum(a, product(make(sqrt, shifted(-1, a)), make(sqrt, shifted(1, a)))));
    if (name == "atanh") return half(sum(log(shifted(1, a)), minus(log(shifted(1, minus(a))))));
    if (name == "atan") {
        std::size_t up = log(shifted(1, times_i(a))), down = log(shifted(1, over_i(a)));
        return times_i(half(sum(down, minus(up))));
    }
    throw std::invalid_argument("unknown function: " + name);
}

std::size_t Analytic::applied(const SpecialFunction& f, std::size_t a) {
    auto equal_lists = [](const std::vector<Box>& x, const std::vector<Box>& y) {
        return x.size() == y.size() && std::equal(x.begin(), x.end(), y.begin(), same);
    };
    std::size_t n = 0;
    for (; n < specials_.size(); n++) {
        const SpecialFunction& g = specials_[n];
        if (f.kind == g.kind && f.derivative == g.derivative && equal_lists(f.a, g.a) &&
            equal_lists(f.b, g.b))
            break;
    }
    if (n == specials_.size()) specials_.push_back(f);
    return make(special, a, 0, (long long)n);
}

std::size_t Analytic::multiplied(const Factors& f) {
    std::size_t top = number(ONE), bottom = top;
    for (auto [node, n] : f) {
        std::size_t& side = n > 0 ? top : bottom;
        side = product(side, raised(node, n > 0 ? n : -n));
    }
    return nodes_[bottom].kind == constant && same(nodes_[bottom].value, ONE)
               ? top : make(divide, top, bottom);
}

static void include(Analytic::Factors& f, std::size_t node, long long n) {
    auto place = f.try_emplace(node, 0).first;
    place->second += n;
    if (place->second > 1000000 || place->second < -1000000)
        throw std::invalid_argument("this power is too high");
    if (place->second == 0) f.erase(place);
}

Analytic::Factors Analytic::factors_of_sum(const Factors& f, const Factors& g) {
    // Take out what they share, and every denominator.
    Factors shared, rest_f = f, rest_g = g;
    auto exponent = [](const Factors& x, std::size_t node) {
        auto place = x.find(node);
        return place == x.end() ? 0 : place->second;
    };
    for (const Factors* side : {&f, &g})
        for (auto [node, n] : *side) {
            long long least = std::min(exponent(f, node), exponent(g, node));
            if (least != 0) shared[node] = least;
        }
    for (auto [node, n] : shared) {
        include(rest_f, node, -n);
        include(rest_g, node, -n);
    }
    include(shared, sum(multiplied(rest_f), multiplied(rest_g)), 1);
    return shared;
}

Analytic::Analytic(const std::vector<AnalyticStep>& steps) {
    if (steps.empty()) throw std::invalid_argument("a function needs at least one step");
    std::vector<std::size_t> direct;
    std::vector<Factors> parts;
    auto divided = [&](std::size_t a, std::size_t b) { return make(divide, a, b); };

    for (std::size_t i = 0; i < steps.size(); i++) {
        const AnalyticStep& s = steps[i];
        if (s.kind != "var" && s.kind != "c" && (s.a >= i || s.b >= i))
            throw std::invalid_argument("steps must only look back");
        std::size_t d;
        Factors f;
        if (s.kind == "var" || s.kind == "c") {
            d = s.kind == "var" ? make(variable) : number(s.value);
            f[d] = 1;
        } else if (s.kind == "add") {
            d = sum(direct[s.a], direct[s.b]);
            f = factors_of_sum(parts[s.a], parts[s.b]);
        } else if (s.kind == "mul" || s.kind == "div") {
            bool times = s.kind == "mul";
            d = times ? product(direct[s.a], direct[s.b]) : divided(direct[s.a], direct[s.b]);
            f = parts[s.a];
            for (auto [node, n] : parts[s.b]) include(f, node, times ? n : -n);
        } else if (s.kind == "power") {
            d = raised(direct[s.a], s.n);
            if (s.n != 0)
                for (auto [node, n] : parts[s.a]) {
                    if (s.n > 1000000 || s.n < -1000000)
                        throw std::invalid_argument("this power is too high");
                    include(f, node, n * s.n);
                }
        } else if (s.kind == "special") {
            d = applied(s.function, direct[s.a]);
            f[applied(s.function, multiplied(parts[s.a]))] = 1;
        } else {
            std::size_t inner = multiplied(parts[s.a]);
            // The functions that can be infinite are fractions.
            const std::string& k = s.kind;
            bool hyperbolic = k == "tanh";
            if (k == "tan" || k == "cot" || k == "sec" || k == "csc" || hyperbolic) {
                std::string sin = hyperbolic ? "sinh" : "sin", cos = hyperbolic ? "cosh" : "cos";
                std::string top = k == "cot" ? cos : k == "tan" || hyperbolic ? sin : "";
                std::string bottom = k == "cot" || k == "csc" ? sin : cos;
                auto call = [&](const std::string& name, std::size_t a) {
                    return name.empty() ? number(ONE) : called(name, a);
                };
                d = divided(call(top, direct[s.a]), call(bottom, direct[s.a]));
                include(f, call(top, inner), 1);
                include(f, call(bottom, inner), -1);
            } else {
                d = called(k, direct[s.a]);
                f[called(k, inner)] = 1;
            }
        }
        direct.push_back(d);
        parts.push_back(std::move(f));
    }
    direct_ = direct.back();
    factors_ = std::move(parts.back());
    reduced_ = multiplied(factors_);
}

// ---------------------------------------------------------------------------
// Series
// ---------------------------------------------------------------------------

namespace {

// The sum of a[i] * b[k - i] * (i if weigh) for i from first to last.
Box convolution(const BoxSeries& a, const BoxSeries& b, std::size_t k, std::size_t first,
                std::size_t last, bool weigh, long long p) {
    Box total;
    if (k + 1 > b.size()) first = std::max(first, k + 1 - b.size());
    for (std::size_t i = first; i <= last && i < a.size(); i++) {
        if (a[i].is_zero() || b[k - i].is_zero()) continue;
        Box term = times(a[i], b[k - i], p);
        total = plus(total, weigh ? times(term, (long long)i, p) : term, p);
    }
    return total;
}

Box over(const Box& z, std::size_t n, long long p) {
    return n == 1 ? z : divide(z, Box::whole((long long)n), p);
}

const Box& at(const BoxSeries& a, std::size_t k) {
    static const Box nothing{};
    return k < a.size() ? a[k] : nothing;
}

// a**n where a[0] isn't 0: b = a**n has a b' = n b a'.
BoxSeries smooth_power(const BoxSeries& a, long long n, std::size_t order, long long p) {
    Box first = ONE, x = a[0];
    for (long long i = n; i; i /= 2) {
        if (i % 2) first = times(first, x, p);
        if (i > 1) x = square(x, p);
    }
    BoxSeries b{std::move(first)};
    for (std::size_t k = 1; k <= order; k++) {
        Box total;
        for (std::size_t j = 1; j <= k && j < a.size(); j++) {
            long long weight = (n + 1) * (long long)j - (long long)k;
            if (weight == 0 || a[j].is_zero()) continue;
            total = plus(total, times(times(a[j], b[k - j], p), weight, p), p);
        }
        b.push_back(over(divide(total, a[0], p), k, p));
    }
    return b;
}

BoxSeries sqrt_series(const BoxSeries& a, std::size_t order, long long p, Edge edge) {
    BoxSeries b{sqrt(a[0], p, edge)};
    if (a.size() > 1 && order > 0) {
        Box twice = times(b[0], 2, p);
        for (std::size_t k = 1; k <= order; k++)
            b.push_back(divide(minus(at(a, k), convolution(b, b, k, 1, k - 1, false, p), p),
                               twice, p));
    }
    return b;
}

std::pair<BoxSeries, BoxSeries> wave_series(const BoxSeries& a, std::size_t order, long long p) {
    auto [s0, c0] = sin_cos(a[0], p);
    BoxSeries s{std::move(s0)}, c{std::move(c0)};
    if (a.size() > 1)
        for (std::size_t k = 1; k <= order; k++) {
            Box up = over(convolution(a, c, k, 1, k, true, p), k, p);
            Box down = over(convolution(a, s, k, 1, k, true, p), k, p);
            s.push_back(std::move(up));
            c.push_back(negative(down));
        }
    return {std::move(s), std::move(c)};
}

// The sum of f[k] * (a - a[0])**k, which is the series of f(a) if f holds the
// coefficients at a[0].
BoxSeries composed(const BoxSeries& f, const BoxSeries& a, std::size_t order, long long p) {
    if (a.size() == 1) return {f[0]};
    if (a.size() == 2) {
        BoxSeries r = f;
        Box power = a[1];
        for (std::size_t k = 1; k < r.size(); k++) {
            r[k] = times(r[k], power, p);
            if (k + 1 < r.size()) power = times(power, a[1], p);
        }
        return r;
    }
    BoxSeries step = a, r{f.back()};
    step[0] = {};
    for (std::size_t k = f.size() - 1; k-- > 0;) {
        r = product(r, step, order, p);
        r[0] = plus(r[0], f[k], p);
    }
    return r;
}

}  // namespace

BoxSeries exp_series(const BoxSeries& a, std::size_t order, long long p) {
    BoxSeries b{exp(a[0], p)};
    if (a.size() > 1)
        for (std::size_t k = 1; k <= order; k++)
            b.push_back(over(convolution(a, b, k, 1, k, true, p), k, p));
    return b;
}

BoxSeries ln_series(const BoxSeries& a, std::size_t order, long long p, Edge edge) {
    BoxSeries b{ln(a[0], p, edge)};
    if (a.size() > 1)
        for (std::size_t k = 1; k <= order; k++) {
            Box known = over(convolution(b, a, k, 1, k - 1, true, p), k, p);
            b.push_back(divide(minus(at(a, k), known, p), a[0], p));
        }
    return b;
}

BoxSeries product(const BoxSeries& a, const BoxSeries& b, std::size_t order, long long p) {
    BoxSeries r(std::min(order + 1, a.size() + b.size() - 1));
    for (std::size_t k = 0; k < r.size(); k++)
        r[k] = convolution(a, b, k, 0, k, false, p);
    return r;
}

BoxSeries quotient(const BoxSeries& a, const BoxSeries& b, std::size_t order, long long p) {
    BoxSeries q;
    std::size_t last = b.size() == 1 ? std::min(order, a.size() - 1) : order;
    for (std::size_t k = 0; k <= last; k++) {
        Box known = k ? convolution(q, b, k, 0, k - 1, false, p) : Box();
        q.push_back(divide(minus(at(a, k), known, p), b[0], p));
    }
    return q;
}

BoxSeries whole_power(const BoxSeries& a, unsigned long long n, std::size_t order, long long p) {
    if (n == 0) return {ONE};
    if (n > 2 && order > 0 && a.size() > 1 && !a[0].has_zero())
        return smooth_power(a, (long long)n, order, p);
    BoxSeries result, x = a;
    bool started = false;
    for (;; n /= 2) {
        if (n % 2) {
            result = started ? product(result, x, order, p) : x;
            started = true;
        }
        if (n <= 1) return result;
        if (x.size() == 1)
            x[0] = square(x[0], p);
        else
            x = product(x, x, order, p);
    }
}

Evaluator::Evaluator(const Analytic& f, std::size_t root, long long p, Edge edge)
    : f_(f), root_(root), p_(p), edge_(edge), constants_(f.nodes().size()) {
    const auto& nodes = f.nodes();
    std::vector<bool> used(root + 1, false);
    used[root] = true;
    for (std::size_t i = root + 1; i-- > 0;) {
        if (!used[i]) continue;
        needed_.push_back(i);
        const auto& node = nodes[i];
        if (node.kind == Analytic::variable || node.kind == Analytic::constant) continue;
        used[node.a] = true;
        if (node.kind <= Analytic::divide) used[node.b] = true;
    }
    std::reverse(needed_.begin(), needed_.end());
    // Work out the constants once. The two series of a wave are kept as one,
    // sine first.
    std::vector<std::size_t> rest;
    for (std::size_t i : needed_) {
        const auto& node = nodes[i];
        if (!node.is_constant) {
            rest.push_back(i);
            continue;
        }
        const auto one = [&](std::size_t j) -> const Box& { return constants_[j][0]; };
        switch (node.kind) {
            case Analytic::constant: constants_[i] = {rounded(node.value, p)}; break;
            case Analytic::add: constants_[i] = {plus(one(node.a), one(node.b), p)}; break;
            case Analytic::multiply: constants_[i] = {times(one(node.a), one(node.b), p)}; break;
            case Analytic::divide: constants_[i] = {ash::divide(one(node.a), one(node.b), p)}; break;
            case Analytic::power:
                constants_[i] = whole_power(constants_[node.a], (unsigned long long)node.n, 0, p);
                break;
            case Analytic::exp: constants_[i] = {ash::exp(one(node.a), p)}; break;
            case Analytic::ln: constants_[i] = {ash::ln(one(node.a), p, Edge::constant)}; break;
            case Analytic::sqrt: constants_[i] = {ash::sqrt(one(node.a), p, Edge::constant)}; break;
            case Analytic::wave: {
                auto both = sin_cos(one(node.a), p);
                constants_[i] = {both.first, both.second};
                break;
            }
            case Analytic::special:
                constants_[i] = special_series(f.special_function(node.n), one(node.a), 0, p);
                break;
            case Analytic::sine: constants_[i] = {constants_[node.a][0]}; break;
            case Analytic::cosine: constants_[i] = {constants_[node.a][1]}; break;
            default: break;
        }
    }
    needed_ = std::move(rest);
}

BoxSeries Evaluator::operator()(const Box& x, std::size_t order) const {
    if (needed_.empty()) return constants_[root_];
    const auto& nodes = f_.nodes();
    std::vector<BoxSeries> done(root_ + 1), cosines(root_ + 1);
    auto get = [&](std::size_t i) -> const BoxSeries& {
        return nodes[i].is_constant ? constants_[i] : done[i];
    };
    for (std::size_t i : needed_) {
        const auto& node = nodes[i];
        BoxSeries& r = done[i];
        switch (node.kind) {
            case Analytic::variable:
                r = {x};
                if (order > 0) r.push_back(ONE);
                break;
            case Analytic::add: {
                const BoxSeries &a = get(node.a), &b = get(node.b);
                const BoxSeries &longer = a.size() >= b.size() ? a : b,
                                &shorter = a.size() >= b.size() ? b : a;
                r = longer;
                for (std::size_t k = 0; k < shorter.size(); k++) r[k] = plus(r[k], shorter[k], p_);
                break;
            }
            case Analytic::multiply: r = product(get(node.a), get(node.b), order, p_); break;
            case Analytic::divide: r = quotient(get(node.a), get(node.b), order, p_); break;
            case Analytic::power:
                r = whole_power(get(node.a), (unsigned long long)node.n, order, p_);
                break;
            case Analytic::exp: r = exp_series(get(node.a), order, p_); break;
            case Analytic::ln: r = ln_series(get(node.a), order, p_, edge_); break;
            case Analytic::sqrt: r = sqrt_series(get(node.a), order, p_, edge_); break;
            case Analytic::wave:
                std::tie(r, cosines[i]) = wave_series(get(node.a), order, p_);
                break;
            case Analytic::special: {
                const BoxSeries& a = get(node.a);
                r = composed(special_series(f_.special_function(node.n), a[0],
                                            a.size() == 1 ? 0 : order, p_), a, order, p_);
                break;
            }
            case Analytic::sine: r = done[node.a]; break;
            case Analytic::cosine: r = cosines[node.a]; break;
            default: break;
        }
    }
    return std::move(done[root_]);
}

Box Evaluator::value(const Box& x) const { return (*this)(x, 0)[0]; }

// ---------------------------------------------------------------------------
// Bounds on discs
// ---------------------------------------------------------------------------

Real Discs::remainder(const Real& r, std::size_t m) const {
    if (r.is_zero()) return known.empty() ? Real(-1) : Real();
    Real best = -1;
    for (const auto& [R, M] : known) {
        Real ratio = up_over(r, R);
        Real gap = add(1, -ratio, SHORT, Round::down);
        if (gap.sign() <= 0) continue;
        Real bound = M, x = ratio;
        for (std::size_t i = m; i; i /= 2) {
            if (i % 2) bound = up_times(bound, x);
            x = up_times(x, x);
        }
        bound = up_over(bound, gap);
        if (best.is_negative() || compare(bound, best) < 0) best = std::move(bound);
    }
    return best;
}

Discs find_discs(const Evaluator& f, const Complex& center, const Real& r,
                 const std::vector<double>& ratios) {
    Discs result;
    for (double ratio : ratios) {
        Real R = divide(multiply(r, (long long)(ratio * 100), SHORT), 100, SHORT);
        try {
            Real M = largest(f.value(around(center, R)));
            result.known.emplace_back(std::move(R), std::move(M));
        } catch (const std::logic_error&) {   // not analytic there, or far too large
            break;
        }
    }
    return result;
}

}  // namespace ash
