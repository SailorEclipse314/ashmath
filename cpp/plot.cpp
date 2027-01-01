#include "plot.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

#include "float_special.hpp"
#include "parallel.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

using C = std::complex<double>;

constexpr double NONE = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t LANES = FloatFormula::TOGETHER;    // points worked out together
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
    return flt::exp(b * flt::log(a));
}

// The functions with a cut along the real axis, with the values ashmath has on it.
C complex_asin(C z) { return z.imag() == 0 && z.real() > 1 ? -flt::asin(-z) : flt::asin(z); }
C complex_atanh(C z) {
    return z.imag() == 0 && z.real() > 1 ? -flt::atanh(-z) : flt::atanh(z);
}


}  // namespace

FloatStep::Kind float_step_kind(const std::string& name) {
    using S = FloatStep;
    static const std::map<std::string, S::Kind> kinds = {
        {"var", S::variable}, {"c", S::constant}, {"neg", S::negate}, {"add", S::add},
        {"sub", S::subtract}, {"mul", S::multiply}, {"div", S::divide}, {"power", S::power},
        {"root", S::root}, {"real", S::real}, {"imag", S::imaginary},
        {"conjugate", S::conjugate}, {"abs", S::absolute}, {"arg", S::argument},
        {"atan2", S::atan2}, {"gamma", S::gamma}, {"zeta", S::zeta},
        {"loggamma", S::log_gamma}, {"erf", S::erf}, {"erfc", S::erfc},
        {"gamma_part", S::gamma_part}, {"beta_part", S::beta_part},
        {"floor", S::floor}, {"ceil", S::ceil}, {"sign", S::sign},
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
            case FloatStep::atan2:
            case FloatStep::gamma_part:
            case FloatStep::power: need(s.a < i && s.b < i); break;
            case FloatStep::beta_part:
                need(s.a < i && s.b < i && s.n >= 0 && (std::size_t)s.n < i);
                break;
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

void FloatFormula::only_real(std::size_t count, const double* in, double* out) const {
    if (!real_ || outputs_.size() != 1) throw std::invalid_argument("this formula has complex numbers");
    some(count, in, {}, out, false);
}

// Real numbers first, because they are much faster. A step that has no real
// answer gives NaN, and only those points are worked out again with complex ones.
void FloatFormula::some(std::size_t count, const double* in, const std::vector<double>& more,
                        double* out, bool complex_too) const {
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
                        return std::isnan(x) || std::isnan(y) ? NONE : flt::pow(x, y);
                    });
                    break;
                case FloatStep::whole_power:
                    if (s.n == 2) each([](double x) { return x * x; });
                    else each([&](double x) { return x == x ? whole_power(x, s.n) : NONE; });
                    break;
                case FloatStep::root:
                    each([&](double x) { return x < 0 ? NONE : flt::pow(x, 1 / (double)s.n); });
                    break;
                case FloatStep::real:
                case FloatStep::conjugate: each([](double x) { return x; }); break;
                case FloatStep::imaginary: each([](double x) { return x == x ? 0 : NONE; }); break;
                case FloatStep::absolute: each([](double x) { return std::fabs(x); }); break;
                case FloatStep::argument:
                    each([](double x) { return x != x ? NONE : x < 0 ? flt::acos(-1.0) : 0; });
                    break;
                case FloatStep::atan2:             // +0 because -0 has another angle
                    both([](double y, double x) { return flt::atan2(y + 0.0, x + 0.0); });
                    break;
                case FloatStep::gamma: each([](double x) { return real_gamma(x); }); break;
                case FloatStep::zeta:
                    each([](double x) { return x == x ? complex_zeta(x).real() : NONE; });
                    break;
                case FloatStep::log_gamma:
                    each([](double x) { return x > 0 ? flt::lgamma(x) : NONE; });
                    break;
                case FloatStep::erf: each([](double x) { return flt::erf(x); }); break;
                case FloatStep::erfc: each([](double x) { return flt::erfc(x); }); break;
                case FloatStep::gamma_part: both(gamma_part); break;
                case FloatStep::beta_part:
                    for (std::size_t k = 0; k < count; k++)
                        r[k] = beta_part(a[k], b[k], results[(std::size_t)s.n * LANES + k]);
                    break;
                case FloatStep::floor: each([](double x) { return std::floor(x); }); break;
                case FloatStep::ceil: each([](double x) { return std::ceil(x); }); break;
                case FloatStep::sign:
                    each([](double x) { return x != x ? NONE : (double)((x > 0) - (x < 0)); });
                    break;
                case FloatStep::sqrt: each([](double x) { return flt::sqrt(x); }); break;
                case FloatStep::exp: each([](double x) { return flt::exp(x); }); break;
                case FloatStep::ln: each([](double x) { return flt::log(x); }); break;
                case FloatStep::sin: each([](double x) { return flt::sin(x); }); break;
                case FloatStep::cos: each([](double x) { return flt::cos(x); }); break;
                case FloatStep::tan: each([](double x) { return flt::tan(x); }); break;
                case FloatStep::sec: each([](double x) { return 1 / flt::cos(x); }); break;
                case FloatStep::csc: each([](double x) { return 1 / flt::sin(x); }); break;
                case FloatStep::cot: each([](double x) { return 1 / flt::tan(x); }); break;
                case FloatStep::asin: each([](double x) { return flt::asin(x); }); break;
                case FloatStep::acos: each([](double x) { return flt::acos(x); }); break;
                case FloatStep::atan: each([](double x) { return flt::atan(x); }); break;
                case FloatStep::sinh: each([](double x) { return flt::sinh(x); }); break;
                case FloatStep::cosh: each([](double x) { return flt::cosh(x); }); break;
                case FloatStep::tanh: each([](double x) { return flt::tanh(x); }); break;
                case FloatStep::asinh: each([](double x) { return flt::asinh(x); }); break;
                case FloatStep::acosh: each([](double x) { return flt::acosh(x); }); break;
                case FloatStep::atanh: each([](double x) { return flt::atanh(x); }); break;
            }
        }
        for (std::size_t j = 0; j < width; j++)
            for (std::size_t k = 0; k < count; k++)
                out[k * width + j] = results[outputs_[j] * LANES + k];
    }
    for (std::size_t k = 0; k < count; k++) {
        const C* complex = nullptr;
        for (std::size_t j = 0; j < width; j++) {
            double& r = out[k * width + j];
            if (real_ && r == r) {
                if (std::isinf(r)) r = NONE;
                continue;
            }
            if (!complex_too) continue;
            if (!complex) complex = with_complex(in + k * given, more);
            C z = complex[outputs_[j]];
            bool real = is_finite(z) && std::fabs(z.imag()) <= 1e-12 * std::fabs(z.real());
            r = real ? z.real() : NONE;
        }
    }
}

// The result of one step from those that it uses. c is only for beta_part.
C complex_result(const FloatStep& s, C a, C b, C c) {
    C r;
    switch (s.kind) {
        case FloatStep::variable:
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
        case FloatStep::root: r = a == 0.0 ? C(0) : flt::pow(a, 1 / (double)s.n); break;
        case FloatStep::real: r = a.real(); break;
        case FloatStep::imaginary: r = a.imag(); break;
        case FloatStep::conjugate: r = std::conj(a); break;
        case FloatStep::absolute: r = flt::abs(a); break;
        case FloatStep::argument: r = flt::arg(a); break;
        case FloatStep::atan2: r = flt::arg(tidy(b + C(0, 1) * a)); break;
        case FloatStep::gamma: r = complex_gamma(a); break;
        case FloatStep::zeta: r = complex_zeta(a); break;
        case FloatStep::log_gamma: r = complex_log_gamma(a); break;
        case FloatStep::erf: r = complex_erf(a); break;
        case FloatStep::erfc: r = complex_erfc(a); break;
        case FloatStep::gamma_part:
            r = a.imag() == 0 && b.imag() == 0 ? gamma_part(a.real(), b.real()) : NONE;
            break;
        case FloatStep::beta_part: {
            bool real = a.imag() == 0 && b.imag() == 0 && c.imag() == 0;
            r = real ? beta_part(a.real(), b.real(), c.real()) : NONE;
            break;
        }
        case FloatStep::floor: r = a.imag() == 0 ? std::floor(a.real()) : NONE; break;
        case FloatStep::ceil: r = a.imag() == 0 ? std::ceil(a.real()) : NONE; break;
        case FloatStep::sign: r = a == 0.0 ? C(0) : a / flt::abs(a); break;
        case FloatStep::sqrt: r = flt::sqrt(a); break;
        case FloatStep::exp: r = flt::exp(a); break;
        case FloatStep::ln: r = a == 0.0 ? C(NONE, NONE) : flt::log(a); break;
        case FloatStep::sin: r = flt::sin(a); break;
        case FloatStep::cos: r = flt::cos(a); break;
        case FloatStep::tan: r = flt::tan(a); break;
        case FloatStep::sec: r = 1.0 / flt::cos(a); break;
        case FloatStep::csc: r = 1.0 / flt::sin(a); break;
        case FloatStep::cot: r = 1.0 / flt::tan(a); break;
        case FloatStep::asin: r = complex_asin(a); break;
        case FloatStep::acos: r = flt::acos(-1.0) / 2 - complex_asin(a); break;
        case FloatStep::atan: r = flt::atan(a); break;
        case FloatStep::sinh: r = flt::sinh(a); break;
        case FloatStep::cosh: r = flt::cosh(a); break;
        case FloatStep::tanh: r = flt::tanh(a); break;
        case FloatStep::asinh: r = flt::asinh(a); break;
        case FloatStep::acosh: r = flt::acosh(a); break;
        case FloatStep::atanh: r = complex_atanh(a); break;
    }
    return r;
}

// The results of all steps at one point.
const C* FloatFormula::with_complex(const double* in, const std::vector<double>& more) const {
    std::size_t given = variables_ - more.size();
    thread_local std::vector<C> results;
    results.resize(steps_.size());
    for (std::size_t i = 0; i < steps_.size(); i++) {
        const FloatStep& s = steps_[i];
        C r;
        if (s.kind == FloatStep::variable) {
            r = s.a < given ? in[s.a] : more[s.a - given];
        } else if (s.kind == FloatStep::constant) {
            r = s.value;
        } else {
            C a = results[s.a], b = results[s.b];    // b is the first step if it isn't needed
            r = is_finite(a) ? complex_result(s, a, b, s.kind == FloatStep::beta_part ? results[(std::size_t)s.n] : C())
                             : C(NONE, NONE);
        }
        results[i] = is_finite(r) ? tidy(r) : C(NONE, NONE);
    }
    return results.data();
}

void FloatFormula::with_complex(std::size_t count, const C* in, const std::vector<double>& more,
                                C* out) const {
    if (more.size() > variables_) throw std::invalid_argument("too many values");
    std::size_t given = variables_ - more.size(), pieces = (count + LANES - 1) / LANES;
    in_parallel(pieces, 2 * STEP_TIME * (double)count * (double)steps_.size(), [&](std::size_t piece) {
        std::size_t first = piece * LANES, many = std::min(LANES, count - first);
        const C* here = in + first * given;
        thread_local std::vector<C> results;
        results.resize(steps_.size() * LANES);
        for (std::size_t i = 0; i < steps_.size(); i++) {
            const FloatStep& s = steps_[i];
            C* r = &results[i * LANES];
            if (s.kind == FloatStep::variable) {
                for (std::size_t k = 0; k < many; k++) r[k] = s.a < given ? here[k * given + s.a] : more[s.a - given];
                continue;
            }
            if (s.kind == FloatStep::constant) {
                std::fill(r, r + many, s.value);
                continue;
            }
            const C *a = &results[s.a * LANES], *b = &results[s.b * LANES];
            auto each = [&](auto f) {
                for (std::size_t k = 0; k < many; k++) r[k] = f(a[k], b[k]);
            };
            // The products of std::complex look for infinity each time, which is slow.
            auto product = [](C x, C y) {
                return C(x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real());
            };
            switch (s.kind) {
                case FloatStep::add: each([](C x, C y) { return x + y; }); break;
                case FloatStep::subtract: each([](C x, C y) { return x - y; }); break;
                case FloatStep::multiply: each(product); break;
                case FloatStep::negate: each([](C x, C) { return -x; }); break;
                case FloatStep::real: each([](C x, C) { return C(x.real()); }); break;
                case FloatStep::imaginary: each([](C x, C) { return C(x.imag()); }); break;
                default: {
                    if (s.kind == FloatStep::whole_power && s.n >= 1 && s.n <= 8) {
                        each([&](C x, C) {
                            C p = x;
                            for (long long n = 1; n < s.n; n++) p = product(p, x);
                            return p;
                        });
                        break;
                    }
                    const C* c = s.kind == FloatStep::beta_part ? &results[(std::size_t)s.n * LANES] : a;
                    for (std::size_t k = 0; k < many; k++)
                        r[k] = is_finite(a[k]) ? tidy(complex_result(s, a[k], b[k], c[k])) : C(NONE, NONE);
                }
            }
        }
        const C* last = &results[outputs_[0] * LANES];
        for (std::size_t k = 0; k < many; k++) out[first + k] = is_finite(last[k]) ? last[k] : C(NONE, NONE);
    });
}

// ---------------------------------------------------------------------------
// Tables and axes
// ---------------------------------------------------------------------------

void Table::operator()(std::size_t count, const double* in, double* all) const {
    auto value = [&](std::size_t i, std::size_t j) { return values[j * columns + i]; };
    std::size_t before = graph ? inputs : 0, width = before + 1;
    for (std::size_t k = 0; k < count; k++) {
        const double* place = in + k * inputs;
        std::copy(place, place + before, all + k * width);
        double* out = all + k * width + before - k;            // so that out[k] is the value
        double x = (place[0] - range[0]) / (range[1] - range[0]) * (double)columns;
        double y = ((inputs > 1 ? place[1] : (range[2] + range[3]) / 2) - range[2]) / (range[3] - range[2]) * (double)rows;
        if (!(x >= 0 && x <= (double)columns && y >= 0 && y <= (double)rows)) {
            out[k] = NONE;
            continue;
        }
        if (!smooth) {
            out[k] = value(std::min((std::size_t)x, columns - 1), std::min((std::size_t)y, rows - 1));
            continue;
        }
        // Each value belongs to the middle of its cell.
        x = std::max(0.0, std::min(x - 0.5, (double)(columns - 1)));
        y = std::max(0.0, std::min(y - 0.5, (double)(rows - 1)));
        std::size_t i = (std::size_t)x, j = (std::size_t)y;
        std::size_t i1 = std::min(i + 1, columns - 1), j1 = std::min(j + 1, rows - 1);
        double s = x - (double)i, t = y - (double)j, sum = 0, weights = 0;
        auto add = [&](double v, double weight) {
            if (v == v) sum += v * weight, weights += weight;
        };
        add(value(i, j), (1 - s) * (1 - t));
        add(value(i1, j), s * (1 - t));
        add(value(i, j1), (1 - s) * t);
        add(value(i1, j1), s * t);
        double nearest = value(s < 0.5 ? i : i1, t < 0.5 ? j : j1);
        out[k] = nearest == nearest ? sum / weights : NONE;     // nothing where data is missing
    }
}

namespace {

// Floats in order as whole numbers, so that a bisection takes at most 64 steps.
std::int64_t to_order(double x) {
    std::int64_t n;
    std::memcpy(&n, &x, sizeof n);
    return n < 0 ? std::numeric_limits<std::int64_t>::min() - n : n;
}

double from_order(std::int64_t n) {
    if (n < 0) n = std::numeric_limits<std::int64_t>::min() - n;
    double x;
    std::memcpy(&x, &n, sizeof x);
    return x;
}

}  // namespace

double Axis::inverse(double shown) const {
    if (!std::isfinite(shown)) return NONE;
    auto at = [&](double x) {
        double y;
        f(1, &x, &y);
        return y;
    };
    if (!(at(low) <= shown && shown <= at(high))) return NONE;
    std::int64_t a = to_order(low), b = to_order(high);
    while (a < b) {
        // The distance can be too large for a signed number.
        std::uint64_t apart = (std::uint64_t)b - (std::uint64_t)a;
        if (apart == 1) break;
        std::int64_t m = (std::int64_t)((std::uint64_t)a + apart / 2);
        (at(from_order(m)) <= shown ? a : b) = m;
    }
    double x = from_order(a), y = from_order(b);
    return std::fabs(at(y) - shown) < std::fabs(at(x) - shown) ? y : x;
}

Points on_axes(Points f, const std::vector<std::optional<Axis>>& axes, std::size_t given,
               std::size_t inputs, std::size_t outputs, bool places) {
    if (std::none_of(axes.begin(), axes.end(), [](const auto& a) { return a.has_value(); })) return f;
    return [=](std::size_t count, const double* in, double* out) {
        std::vector<double> own(in, in + count * given);
        for (std::size_t d = 0; d < std::min(inputs, axes.size()); d++) {
            if (!axes[d]) continue;
            std::unordered_map<double, double> known;    // on a grid the same ones come back
            for (std::size_t k = 0; k < count; k++) {
                double shown = in[k * given + d];
                auto found = known.find(shown);
                if (found == known.end()) found = known.emplace(shown, axes[d]->inverse(shown)).first;
                own[k * given + d] = found->second;
            }
        }
        f(count, own.data(), out);
        std::vector<double> column(count), changed(count);
        for (std::size_t d = 0; places && d < std::min(outputs, axes.size()); d++) {
            if (!axes[d]) continue;
            for (std::size_t k = 0; k < count; k++) column[k] = out[k * outputs + d];
            axes[d]->f(count, column.data(), changed.data());
            for (std::size_t k = 0; k < count; k++) {
                double x = column[k];
                bool shown = x >= axes[d]->low && x <= axes[d]->high;
                // Where the place was given, it stays exactly that.
                out[k * outputs + d] = !shown ? NONE : d < inputs ? in[k * given + d] : changed[k];
            }
        }
    };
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
    return flt::sqrt(total);
}

}  // namespace

std::vector<float> curve_points(const Points& f, double a, double b, std::size_t count,
                                const View& view, std::size_t most, std::vector<double>* jumps) {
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
            if (p.exists && q.exists && distance(p, q, view.dimensions) > gap) {
                breaks.push_back(p.t);
                if (jumps && deep) jumps->insert(jumps->end(), {p.t, q.t});
            }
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
            if (found[e]) {
                std::size_t k = edges[e].outside;
                at[k] = last[e], exists[k] = 1;
                in[2 * k] = edges[e].u, in[2 * k + 1] = edges[e].v;
            }
    }

    // Where z jumps: an edge of the grid that is much steeper than the ones beside it, and
    // stays so however small it is made. The number is 1 for an edge in u and 2 for one in v.
    std::vector<char> torn(count);
    if (graph) {
        struct Step {
            std::size_t place;
            char way;
            double u, v, z, u1, v1, z1, first;
        };
        std::vector<Step> steps;
        auto look = [&](std::size_t i, std::size_t j, std::size_t next, std::size_t place,
                        std::size_t last, char way) {
            std::size_t k = j * wide + i;
            if (place >= last || !exists[k] || !exists[k + next]) return;
            double rise = std::fabs(at[k + next][2] - at[k][2]), beside = 0;
            if (place > 0 && exists[k - next]) beside = std::fabs(at[k][2] - at[k - next][2]);
            if (place + 1 < last && exists[k + 2 * next])
                beside = std::max(beside, std::fabs(at[k + 2 * next][2] - at[k + next][2]));
            if (rise > 0.02 && rise > 2 * beside)
                steps.push_back({k, way, in[2 * k], in[2 * k + 1], at[k][2], in[2 * (k + next)],
                                 in[2 * (k + next) + 1], at[k + next][2], rise});
        };
        for (std::size_t j = 0; j <= rows; j++)
            for (std::size_t i = 0; i <= columns; i++) {
                look(i, j, 1, i, columns, 1);
                look(i, j, wide, j, rows, 2);
            }
        std::vector<double> middle(2 * steps.size()), value(3 * steps.size());
        for (int round = 0; round < 16 && !steps.empty(); round++) {
            for (std::size_t e = 0; e < steps.size(); e++) {
                middle[2 * e] = steps[e].u + (steps[e].u1 - steps[e].u) * 0.47;
                middle[2 * e + 1] = steps[e].v + (steps[e].v1 - steps[e].v) * 0.47;
            }
            f(steps.size(), middle.data(), value.data());
            for (std::size_t e = 0; e < steps.size(); e++) {
                Place p{};
                Step& s = steps[e];
                if (!place(&value[3 * e], view, p)) continue;
                if (std::fabs(p[2] - s.z) > std::fabs(s.z1 - p[2]))
                    s.u1 = middle[2 * e], s.v1 = middle[2 * e + 1], s.z1 = p[2];
                else
                    s.u = middle[2 * e], s.v = middle[2 * e + 1], s.z = p[2];
            }
        }
        for (const Step& s : steps)
            if (std::fabs(s.z1 - s.z) > 0.3 * s.first) torn[s.place] |= s.way;
    }

    Triangles r;
    std::vector<Place> normals(count);
    auto jumps = [&](std::size_t p, std::size_t q) {
        if (!graph) return false;
        // From above the view to below it, as beside a pole.
        double low = std::min(at[p][2], at[q][2]), high = std::max(at[p][2], at[q][2]);
        if (low < -view.limit[2] && high > view.limit[2]) return true;
        std::size_t first = std::min(p, q), gap = std::max(p, q) - first;
        return (gap == 1 && (torn[first] & 1)) || (gap == wide && (torn[first] & 2));
    };
    auto whole = [&](std::size_t k) {   // is no edge of this cell torn?
        return !((torn[k] & 3) || (torn[k + 1] & 2) || (torn[k + wide] & 1));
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
            if (!whole(k)) continue;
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
        double size = flt::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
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
    r.inputs = std::move(in);
    return r;
}

// ---------------------------------------------------------------------------
// Where a function has a given value
// ---------------------------------------------------------------------------

namespace {

using Spot = std::array<double, 3>;

// An edge of the grid with f on both sides of the level.
struct Crossing {
    Spot a, b;
    double low, high;      // f - level at a and b
    double level;
    std::uint32_t point;   // its number
    Spot found{};
    bool fine = false;     // is it really there, and not a jump or a pole?
};

// Finds the places, for all edges at once. inputs is 2 or 3.
void find_crossings(const Points& f, std::size_t inputs, std::vector<Crossing>& edges) {
    std::vector<std::size_t> busy(edges.size()), left;
    std::vector<double> size(edges.size()), in, out;
    for (std::size_t e = 0; e < edges.size(); e++) {
        busy[e] = e;
        size[e] = std::max(std::fabs(edges[e].low), std::fabs(edges[e].high));
    }
    // First guesses with a straight line between the ends, then halves, for what is steep.
    // 16 of those make an edge smaller than anyone can see.
    for (int round = 0; round < 20 && !busy.empty(); round++) {
        in.resize(busy.size() * inputs);
        out.resize(busy.size());
        for (std::size_t i = 0; i < busy.size(); i++) {
            Crossing& c = edges[busy[i]];
            double part = round < 4 ? c.low / (c.low - c.high) : 0.5;
            if (!(part > 0 && part < 1)) part = 0.5;
            for (std::size_t d = 0; d < inputs; d++)
                in[i * inputs + d] = c.found[d] = c.a[d] + (c.b[d] - c.a[d]) * part;
        }
        f(busy.size(), in.data(), out.data());
        left.clear();
        for (std::size_t i = 0; i < busy.size(); i++) {
            Crossing& c = edges[busy[i]];
            double value = out[i] - c.level;
            if (!std::isfinite(value)) continue;            // a pole, or a hole
            if (std::fabs(value) <= 1e-4 * size[busy[i]]) {
                c.fine = true;
                continue;
            }
            if ((value > 0) == (c.low > 0)) c.a = c.found, c.low = value;
            else c.b = c.found, c.high = value;
            left.push_back(busy[i]);
        }
        busy.swap(left);
    }
    // f gets smaller there where it is continuous, but not at a jump or a pole.
    for (std::size_t e : busy)
        edges[e].fine = std::max(std::fabs(edges[e].low), std::fabs(edges[e].high)) < 0.2 * size[e];
}

// Lines of the grid that don't go through round numbers, because at those a function is
// often exactly 0 or symmetric. The first and last stay where they are.
std::vector<double> grid_lines(double a, double b, std::size_t cells) {
    std::vector<double> lines(cells + 1);
    for (std::size_t i = 0; i <= cells; i++) {
        double s = (double)i / (double)cells;
        lines[i] = i == cells ? b : a + (b - a) * (s + 0.0137 * s * (1 - s));
    }
    return lines;
}

constexpr std::uint32_t NO_POINT = 0xffffffff;

}  // namespace

std::vector<std::vector<float>> level_curves(const Points& f, const std::array<double, 4>& range,
                                             std::size_t columns, std::size_t rows,
                                             const std::vector<double>& levels, bool touching,
                                             const View& view) {
    if (columns < 1 || rows < 1) throw std::invalid_argument("a grid needs 1 cell or more");
    std::size_t wide = columns + 1, count = wide * (rows + 1);
    std::vector<double> xs = grid_lines(range[0], range[1], columns),
                        ys = grid_lines(range[2], range[3], rows), in(2 * count), values(count);
    for (std::size_t j = 0; j <= rows; j++)
        for (std::size_t i = 0; i <= columns; i++)
            in[2 * (j * wide + i)] = xs[i], in[2 * (j * wide + i) + 1] = ys[j];
    f(count, in.data(), values.data());
    auto spot = [&](std::size_t k) { return Spot{in[2 * k], in[2 * k + 1], 0}; };

    std::vector<std::vector<float>> all;
    for (double level : levels) {
        // The points where the curve crosses the edges: 2k is from k to the right, 2k + 1 up.
        std::vector<std::uint32_t> on(2 * count, NO_POINT);
        std::vector<Crossing> edges;
        auto above = [&](std::size_t k) { return values[k] > level; };
        auto edge = [&](std::size_t k, std::size_t next, std::size_t name) {
            if (!std::isfinite(values[k]) || !std::isfinite(values[k + next])) return;
            if (above(k) == above(k + next)) return;
            on[name] = (std::uint32_t)edges.size();
            edges.push_back({spot(k), spot(k + next), values[k] - level, values[k + next] - level,
                             level, (std::uint32_t)name});
        };
        for (std::size_t j = 0; j <= rows; j++)
            for (std::size_t i = 0; i <= columns; i++) {
                std::size_t k = j * wide + i;
                if (i < columns) edge(k, 1, 2 * k);
                if (j < rows) edge(k, wide, 2 * k + 1);
            }
        find_crossings(f, 2, edges);

        if (touching) {
            // Lowest points of |f - level| along the lines of the grid that go down to 0.
            struct Dip {
                std::size_t k, next, name;
                double a, b, most;     // from the point before k to the one after it
            };
            std::vector<Dip> dips;
            auto look = [&](std::size_t k, std::size_t next, std::size_t way) {
                double p = values[k - next] - level, q = values[k] - level, r = values[k + next] - level;
                if (!std::isfinite(p + q + r) || (p > 0) != (q > 0) || (q > 0) != (r > 0)) return;
                p = std::fabs(p), q = std::fabs(q), r = std::fabs(r);
                if (q > p || q > r || q > 0.4 * std::max(p, r)) return;
                dips.push_back({k, next, way, 0, 1, std::max(p, r)});
            };
            for (std::size_t j = 0; j <= rows; j++)
                for (std::size_t i = 0; i <= columns; i++) {
                    std::size_t k = j * wide + i;
                    if (i > 0 && i < columns) look(k, 1, 0);
                    if (j > 0 && j < rows) look(k, wide, 1);
                }
            constexpr double GOLD = 0.6180339887498949;
            std::vector<double> places(4 * dips.size()), sizes(2 * dips.size());
            auto between = [&](const Dip& d, double t, double* place) {
                Spot a = spot(d.k - d.next), b = spot(d.k + d.next);
                for (std::size_t n = 0; n < 2; n++) place[n] = a[n] + (b[n] - a[n]) * t;
            };
            for (int round = 0; round < 44 && !dips.empty(); round++) {
                for (std::size_t e = 0; e < dips.size(); e++) {
                    double width = dips[e].b - dips[e].a;
                    between(dips[e], dips[e].b - GOLD * width, &places[4 * e]);
                    between(dips[e], dips[e].a + GOLD * width, &places[4 * e + 2]);
                }
                f(2 * dips.size(), places.data(), sizes.data());
                for (std::size_t e = 0; e < dips.size(); e++) {
                    double width = dips[e].b - dips[e].a;
                    double one = std::fabs(sizes[2 * e] - level), two = std::fabs(sizes[2 * e + 1] - level);
                    if (one < two) dips[e].b = dips[e].a + GOLD * width;
                    else dips[e].a = dips[e].b - GOLD * width;
                }
            }
            for (std::size_t e = 0; e < dips.size(); e++) {
                const Dip& d = dips[e];
                double low = std::min(std::fabs(sizes[2 * e] - level), std::fabs(sizes[2 * e + 1] - level));
                if (!(low < 1e-5 * d.most)) continue;
                double place[2];
                between(d, (d.a + d.b) / 2, place);
                std::size_t n = d.name;      // along x or along y
                std::size_t from = place[n] < in[2 * d.k + n] ? d.k - d.next : d.k;
                std::size_t name = 2 * from + n;
                if (on[name] != NO_POINT) continue;
                on[name] = (std::uint32_t)edges.size();
                Crossing c{};
                c.found = {place[0], place[1], 0};
                c.point = (std::uint32_t)name;
                c.fine = true;
                edges.push_back(c);
            }
        }

        // Join the points of each cell, and then the pieces to long lines.
        std::vector<std::array<std::uint32_t, 2>> beside(edges.size(), {NO_POINT, NO_POINT});
        auto join = [&](std::uint32_t p, std::uint32_t q) {
            beside[p][beside[p][0] != NO_POINT] = q;
            beside[q][beside[q][0] != NO_POINT] = p;
        };
        for (std::size_t j = 0; j < rows; j++)
            for (std::size_t i = 0; i < columns; i++) {
                std::size_t k = j * wide + i;
                std::uint32_t around[4] = {on[2 * k], on[2 * (k + 1) + 1], on[2 * (k + wide)],
                                           on[2 * k + 1]};      // below, right, above, left
                std::uint32_t here[4];
                std::size_t n = 0;
                for (std::uint32_t p : around)
                    if (p != NO_POINT && edges[p].fine) here[n++] = p;
                if (n == 2) {
                    join(here[0], here[1]);
                } else if (n == 4) {
                    double middle = (values[k] + values[k + 1] + values[k + wide] + values[k + wide + 1]) / 4;
                    if ((middle > level) == above(k)) join(here[0], here[1]), join(here[2], here[3]);
                    else join(here[0], here[3]), join(here[1], here[2]);
                }
            }
        std::vector<float> points;
        std::vector<char> done(edges.size());
        auto draw = [&](std::uint32_t start) {
            std::uint32_t before = NO_POINT, now = start;
            while (now != NO_POINT) {
                double place_of[2];
                for (std::size_t d = 0; d < 2; d++)
                    place_of[d] = (edges[now].found[d] - view.center[d]) * view.scale[d];
                points.push_back((float)place_of[0]);
                points.push_back((float)place_of[1]);
                if (done[now]) break;                  // back at the start of a loop
                done[now] = 1;
                std::uint32_t next = beside[now][0] == before ? beside[now][1] : beside[now][0];
                before = now;
                now = next;
            }
            points.push_back((float)NONE);
            points.push_back((float)NONE);
        };
        for (int loops = 0; loops < 2; loops++)        // lines with ends first
            for (std::uint32_t p = 0; p < edges.size(); p++)
                if (!done[p] && beside[p][0] != NO_POINT && (loops || beside[p][1] == NO_POINT)) draw(p);
        all.push_back(std::move(points));
    }
    return all;
}

Triangles level_surfaces(const Points& f, const std::array<double, 6>& range, std::size_t cells,
                         const std::vector<double>& levels, const View& view) {
    if (cells < 1 || cells > 400) throw std::invalid_argument("the grid needs 1 to 400 cells");
    std::size_t wide = cells + 1, flat = wide * wide, count = flat * wide;
    std::array<std::vector<double>, 3> lines;
    for (std::size_t d = 0; d < 3; d++) lines[d] = grid_lines(range[2 * d], range[2 * d + 1], cells);
    std::vector<double> in(3 * count), values(count);
    auto spot = [&](std::size_t k) {
        return Spot{lines[0][k % wide], lines[1][k / wide % wide], lines[2][k / flat]};
    };
    for (std::size_t k = 0; k < count; k++) {
        Spot p = spot(k);
        std::copy(p.begin(), p.end(), &in[3 * k]);
    }
    f(count, in.data(), values.data());

    // Each cube is cut into 6 tetrahedra, one for each way from its lowest corner to its
    // highest. Their edges go from a grid point k to the one at k + step(way).
    static const int paths[6][2] = {{1, 3}, {1, 5}, {2, 3}, {2, 6}, {4, 5}, {4, 6}};
    auto step = [&](int way) {
        return (std::size_t)(way & 1) + (way & 2 ? wide : 0) + (way & 4 ? flat : 0);
    };
    Triangles r;
    for (double level : levels) {
        std::vector<Crossing> edges;
        std::unordered_map<std::uint64_t, std::uint32_t> on;
        std::vector<std::uint32_t> corners;
        auto cross = [&](std::size_t p, int from, int to) {     // corners of the cube at p
            if (from > to) std::swap(from, to);
            std::size_t a = p + step(from), b = p + step(to);
            auto added = on.emplace((std::uint64_t)a * 8 + (std::uint64_t)(to - from),
                                    (std::uint32_t)edges.size());
            if (added.second)
                edges.push_back({spot(a), spot(b), values[a] - level, values[b] - level, level, 0});
            return added.first->second;
        };
        for (std::size_t z = 0; z < cells; z++) {
            check_interrupt();
            for (std::size_t y = 0; y < cells; y++)
                for (std::size_t x = 0; x < cells; x++) {
                    std::size_t k = z * flat + y * wide + x;
                    int above = 0;
                    bool whole = true;
                    for (int c = 0; c < 8; c++) {
                        double v = values[k + step(c)];
                        whole = whole && std::isfinite(v);
                        above += v > level;
                    }
                    if (!whole || above == 0 || above == 8) continue;
                    for (const auto& path : paths) {
                        const int four[4] = {0, path[0], path[1], 7};
                        int up[4], down[4], n = 0, m = 0;
                        for (int c : four) (values[k + step(c)] > level ? up[n++] : down[m++]) = c;
                        if (n == 1 || m == 1) {
                            int one = n == 1 ? up[0] : down[0];
                            const int* three = n == 1 ? down : up;
                            for (int c = 0; c < 3; c++) corners.push_back(cross(k, one, three[c]));
                        } else if (n == 2) {
                            std::uint32_t p = cross(k, up[0], down[0]), q = cross(k, up[0], down[1]),
                                          s = cross(k, up[1], down[1]), t = cross(k, up[1], down[0]);
                            corners.insert(corners.end(), {p, q, s, p, s, t});
                        }
                    }
                }
        }
        find_crossings(f, 3, edges);

        // The normal is the direction in which f changes most, as seen in the view.
        std::vector<double> near(18 * edges.size()), change(6 * edges.size());
        Spot small{};
        for (std::size_t d = 0; d < 3; d++) small[d] = (range[2 * d + 1] - range[2 * d]) * 1e-4;
        for (std::size_t e = 0; e < edges.size(); e++)
            for (std::size_t n = 0; n < 6; n++)
                for (std::size_t d = 0; d < 3; d++)
                    near[18 * e + 3 * n + d] =
                        edges[e].found[d] + (d != n / 2 ? 0 : n % 2 ? small[d] : -small[d]);
        f(6 * edges.size(), near.data(), change.data());
        std::uint32_t first = (std::uint32_t)(r.vertices.size() / 6);
        for (std::size_t e = 0; e < edges.size(); e++) {
            Spot n{};
            for (std::size_t d = 0; d < 3; d++)
                n[d] = (change[6 * e + 2 * d + 1] - change[6 * e + 2 * d]) / (small[d] * view.scale[d]);
            double size = flt::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            for (std::size_t d = 0; d < 3; d++)
                r.vertices.push_back((float)((edges[e].found[d] - view.center[d]) * view.scale[d]));
            for (std::size_t d = 0; d < 3; d++)
                r.vertices.push_back(size > 0 && std::isfinite(size) ? (float)(n[d] / size)
                                                                     : d == 2 ? 1.0f : 0.0f);
            r.levels.push_back((float)level);
        }
        for (std::size_t c = 0; c < corners.size(); c += 3) {
            std::uint32_t p = corners[c], q = corners[c + 1], s = corners[c + 2];
            if (edges[p].fine && edges[q].fine && edges[s].fine)
                r.corners.insert(r.corners.end(), {first + p, first + q, first + s});
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Differential equations
// ---------------------------------------------------------------------------

void Solution::at(double time, double* out) const {
    std::size_t size = width(), low = 0, high = steps.size() / size;
    if (!high || !(time >= from && time <= to)) {
        std::fill(out, out + values, NONE);
        return;
    }
    while (high - low > 1) {
        std::size_t m = (low + high) / 2;
        const double* s = &steps[m * size];
        (std::min(s[0], s[0] + s[1]) <= time ? low : high) = m;
    }
    const double* s = &steps[low * size];
    double part = (time - s[0]) / s[1], rest = 1 - part;
    for (std::size_t i = 0; i < values; i++) {
        const double* c = s + 2 + 5 * i;
        out[i] = c[0] + part * (c[1] + rest * (c[2] + part * (c[3] + rest * c[4])));
    }
}

// Dormand and Prince's method of order 5, which also gives the values between its steps.
Solution solve(const Points& f, bool timed, std::size_t unknowns, const std::vector<double>& start,
               double time, double from, double to, double accuracy, std::size_t most) {
    static const double WHEN[7] = {0, 1. / 5, 3. / 10, 4. / 5, 8. / 9, 1, 1};
    static const double PARTS[7][6] = {
        {},
        {1. / 5},
        {3. / 40, 9. / 40},
        {44. / 45, -56. / 15, 32. / 9},
        {19372. / 6561, -25360. / 2187, 64448. / 6561, -212. / 729},
        {9017. / 3168, -355. / 33, 46732. / 5247, 49. / 176, -5103. / 18656},
        {35. / 384, 0, 500. / 1113, 125. / 192, -2187. / 6784, 11. / 84}};
    static const double WRONG[7] = {71. / 57600, 0, -71. / 16695, 71. / 1920, -17253. / 339200,
                                    22. / 525, -1. / 40};
    static const double BETWEEN[7] = {
        -12715105075. / 11282082432., 0, 87487479700. / 32700410799., -10690763975. / 1880347072.,
        701980252875. / 199316789632., -1453857185. / 822651844., 69997945. / 29380423.};

    std::size_t n = start.size(), size = 2 + 5 * n;
    if (!unknowns || !n || n % unknowns) throw std::invalid_argument("wrong number of starting values");
    Solution r;
    r.values = n;
    r.from = r.to = time;
    std::vector<double> given(n + timed), change(unknowns);
    auto slope = [&](double t, const std::vector<double>& y, std::vector<double>& out) {
        if (timed) given[0] = t;
        std::copy(y.begin(), y.end(), given.begin() + timed);
        f(1, given.data(), change.data());
        std::copy(y.begin() + (std::ptrdiff_t)unknowns, y.end(), out.begin());
        std::copy(change.begin(), change.end(), out.end() - (std::ptrdiff_t)unknowns);
        return std::all_of(out.begin(), out.end(), [](double v) { return std::isfinite(v); });
    };

    std::vector<double> back;             // steps to lower times, turned around at the end
    for (double end : {from, to}) {
        double t = time, way = end < time ? -1 : 1, left = std::fabs(end - time);
        if (!(left > 0)) continue;
        std::vector<double> y = start, next(n), most_seen(n);
        std::vector<std::vector<double>> k(7, std::vector<double>(n));
        for (std::size_t i = 0; i < n; i++) most_seen[i] = std::fabs(y[i]);
        if (!slope(t, y, k[0])) continue;
        double speed = 0, scale = 0;
        for (std::size_t i = 0; i < n; i++)
            speed = std::max(speed, std::fabs(k[0][i])), scale = std::max(scale, std::fabs(y[i]));
        double h = std::min(left, speed > 0 ? 0.01 * std::max(scale, 0.01) / speed : left / 100);
        bool failed = false;
        for (std::size_t tries = 0;; tries++) {
            if (tries % 1000 == 999) check_interrupt();
            if (tries >= most) {
                r.tired = true;
                break;
            }
            left = std::fabs(end - t);
            bool last = h >= left;
            if (last) h = left;
            bool exists = true;
            for (int stage = 1; stage < 7 && exists; stage++) {
                for (std::size_t i = 0; i < n; i++) {
                    double sum = 0;
                    for (int j = 0; j < stage; j++) sum += PARTS[stage][j] * k[j][i];
                    next[i] = y[i] + way * h * sum;
                }
                exists = slope(t + way * h * WHEN[stage], next, k[stage]);
            }
            double error = 0;
            for (std::size_t i = 0; i < n && exists; i++) {
                double sum = 0;
                for (int j = 0; j < 7; j++) sum += WRONG[j] * k[j][i];
                double size_here = std::max({most_seen[i], std::fabs(next[i]), 1e-6 * scale, 1e-100});
                error = std::max(error, std::fabs(h * sum) / (accuracy * size_here));
            }
            if (exists && error <= 1) {
                std::vector<double>& all = way < 0 ? back : r.steps;
                std::size_t place = all.size();
                all.resize(place + size);
                double* s = &all[place];
                s[0] = t, s[1] = way * h;
                for (std::size_t i = 0; i < n; i++) {
                    double sum = 0, rise = next[i] - y[i], first = way * h * k[0][i] - rise;
                    for (int j = 0; j < 7; j++) sum += BETWEEN[j] * k[j][i];
                    double* c = s + 2 + 5 * i;
                    c[0] = y[i], c[1] = rise, c[2] = first;
                    c[3] = rise - way * h * k[6][i] - first, c[4] = way * h * sum;
                    most_seen[i] = std::max(most_seen[i], std::fabs(next[i]));
                    scale = std::max(scale, std::fabs(next[i]));
                }
                t = last ? end : t + way * h;
                s[1] = t - s[0];
                (way < 0 ? r.from : r.to) = t;
                y = next;
                k[0].swap(k[6]);
                if (last || scale > 1e100) break;
            }
            // After a step that didn't work the next one mustn't be longer.
            double factor = !exists ? 0.25 : std::min(failed ? 1.0 : 5.0, std::max(0.2, 0.9 * flt::pow(std::max(error, 1e-10), -0.2)));
            failed = !exists || error > 1;
            h *= factor;
            if (h < 1e-14 * std::max(std::fabs(t), 1e-300) || t + way * h == t) break;
        }
    }
    std::vector<double> all;
    for (std::size_t s = back.size(); s; s -= size)
        all.insert(all.end(), back.begin() + (std::ptrdiff_t)(s - size), back.begin() + (std::ptrdiff_t)s);
    all.insert(all.end(), r.steps.begin(), r.steps.end());
    r.steps.swap(all);
    return r;
}

std::vector<float> grid_values(const Points& f, const std::vector<double>& range,
                               const std::vector<std::size_t>& counts, std::size_t outputs) {
    std::size_t inputs = counts.size(), count = 1;
    for (std::size_t n : counts) {
        if (n < 1) throw std::invalid_argument("a grid needs 1 point or more");
        count *= n;
    }
    std::vector<double> in(count * inputs), out(count * outputs);
    for (std::size_t k = 0; k < count; k++) {
        std::size_t rest = k;
        for (std::size_t d = 0; d < inputs; d++) {
            std::size_t i = rest % counts[d];
            rest /= counts[d];
            double a = range[2 * d], b = range[2 * d + 1];
            in[k * inputs + d] = counts[d] == 1 ? a : a + (b - a) * ((double)i / (double)(counts[d] - 1));
        }
    }
    f(count, in.data(), out.data());
    return std::vector<float>(out.begin(), out.end());
}

}  // namespace ash
