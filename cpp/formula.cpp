#include "formula.hpp"

#include <algorithm>
#include <chrono>
#include <map>

namespace ash {
namespace {

const Complex ONE{1, Real()};

Complex square_root(const Complex& z, long long p) { return sqrt(z, p); }
Complex sec(const Complex& z, long long p) { return divide(ONE, cos(z, p), p); }
Complex csc(const Complex& z, long long p) { return divide(ONE, sin(z, p), p); }
Complex cot(const Complex& z, long long p) { return divide(cos(z, p), sin(z, p), p); }

Complex size_of(const Complex& z, long long p) {
    return {z.is_real() ? z.re.abs() : abs(z, p), Real()};
}

// total + z * w, rounding once.
void add_product(Complex& total, const Complex& z, const Complex& w, long long p) {
    if (total.is_real() && z.is_real() && w.is_real())
        total.re = add(total.re, multiply(z.re, w.re, EXACT), p);
    else
        total = plus(total, times(z, w, p), p);
}

Complex over(const Complex& z, std::size_t k, long long p) {
    return divide(z, {(long long)k, Real()}, p);
}

}  // namespace

Step::Kind step_kind(const std::string& name) {
    static const std::map<std::string, Step::Kind> kinds = {
        {"var", Step::variable}, {"c", Step::constant}, {"pi", Step::pi}, {"e", Step::e},
        {"neg", Step::negate}, {"add", Step::add}, {"sub", Step::subtract},
        {"mul", Step::multiply}, {"div", Step::divide}, {"power", Step::power},
        {"root", Step::root}, {"call", Step::call}, {"real", Step::real},
        {"imag", Step::imaginary}, {"conjugate", Step::conjugate}, {"abs", Step::absolute},
        {"exp", Step::exp}, {"ln", Step::ln}, {"sincos", Step::sin_cos}, {"pick", Step::pick},
        {"pow", Step::constant_power}, {"integ", Step::integrate}};
    auto found = kinds.find(name);
    if (found == kinds.end()) throw std::invalid_argument("unknown step: " + name);
    return found->second;
}

Function find_function(const std::string& name) {
    static const std::map<std::string, Function> functions = {
        {"sqrt", square_root}, {"exp", exp}, {"ln", ln}, {"sin", sin}, {"cos", cos},
        {"tan", tan}, {"sec", sec}, {"csc", csc}, {"cot", cot}, {"asin", asin}, {"acos", acos},
        {"atan", atan}, {"sinh", sinh}, {"cosh", cosh}, {"tanh", tanh}, {"asinh", asinh},
        {"acosh", acosh}, {"atanh", atanh}, {"arg", arg}};
    auto found = functions.find(name);
    if (found == functions.end()) throw std::invalid_argument("unknown function: " + name);
    return found->second;
}

Formula::Formula(std::vector<Step> steps, std::vector<std::size_t> outputs,
                 std::size_t variables)
    : steps_(std::move(steps)), outputs_(std::move(outputs)), variables_(variables),
      results_(steps_.size()) {
    auto need = [](bool fine) {
        if (!fine) throw std::invalid_argument("a formula's steps are out of order");
    };
    need(!outputs_.empty());
    for (std::size_t o : outputs_) need(o < steps_.size());
    for (std::size_t i = 0; i < steps_.size(); i++) {
        const Step& s = steps_[i];
        switch (s.kind) {
            case Step::variable:
                need(s.a < variables_);
                break;
            case Step::constant:
                results_[i] = s.value;
                break;
            case Step::pi:
            case Step::e:
                break;
            case Step::pick:
                need(s.a < i && steps_[s.a].kind == Step::sin_cos && s.b < 2);
                break;
            case Step::add:
            case Step::subtract:
            case Step::multiply:
            case Step::divide:
            case Step::power:
            case Step::integrate:
                need(s.b < i);
                [[fallthrough]];
            default:
                need(s.a < i);
        }
        need((s.kind != Step::call && s.kind != Step::integrate) || s.function);
    }
}

void Formula::work_out(std::size_t i, const std::vector<Complex>& x, long long p) {
    const Step& s = steps_[i];
    const Complex &a = results_[s.a], &b = results_[s.b];
    Complex& r = results_[i];
    switch (s.kind) {
        case Step::variable: r = x[s.a]; break;
        case Step::constant: break;
        case Step::pi:
            if (ready_for_ != p) r = {pi(p), Real()};
            break;
        case Step::e:
            if (ready_for_ != p) r = exp(ONE, p);
            break;
        case Step::negate: r = negative(a); break;
        case Step::add: r = plus(a, b, p); break;
        case Step::subtract: r = minus(a, b, p); break;
        case Step::multiply: r = times(a, b, p); break;
        case Step::divide: r = divide(a, b, p); break;
        case Step::power: r = power(a, b, p); break;
        case Step::root: r = root(a, s.n, p); break;
        case Step::call: r = s.function(a, p); break;
        case Step::real: r = {a.re, Real()}; break;
        case Step::imaginary: r = {a.im, Real()}; break;
        case Step::conjugate: r = {a.re, -a.im}; break;
        case Step::absolute: r = size_of(a, p); break;
        default: throw std::invalid_argument("this formula is only for Taylor series");
    }
}

const Complex& Formula::operator()(const std::vector<Complex>& x, long long p) {
    for (std::size_t i = 0; i < steps_.size(); i++) work_out(i, x, p);
    ready_for_ = p;
    return results_[outputs_[0]];
}

void Formula::start(long long p) {
    std::vector<std::size_t> needs(steps_.size());           // 1 + the last variable that a step needs
    stages_.assign(variables_, {});
    for (std::size_t i = 0; i < steps_.size(); i++) {
        const Step& s = steps_[i];
        switch (s.kind) {
            case Step::variable: needs[i] = s.a + 1; break;
            case Step::constant:
            case Step::pi:
            case Step::e: break;
            case Step::add:
            case Step::subtract:
            case Step::multiply:
            case Step::divide:
            case Step::power: needs[i] = std::max(needs[s.a], needs[s.b]); break;
            default: needs[i] = needs[s.a];
        }
        if (needs[i]) stages_[needs[i] - 1].push_back(i);
        else work_out(i, {}, p);
    }
    ready_for_ = p;
}

void Formula::fix(std::size_t variable, const std::vector<Complex>& x, long long p) {
    for (std::size_t i : stages_[variable]) work_out(i, x, p);
}

// ---------------------------------------------------------------------------
// Taylor series: every step's k-th coefficient from the earlier ones. The rules
// are those of _Program.coefficients in differential_equations/ode_engines.py.
// ---------------------------------------------------------------------------

void Formula::next_coefficient(std::size_t i, std::size_t k, long long p) {
    const Step& s = steps_[i];
    Work& w = work_[i];
    const Series &u = work_[s.a].c, &v = work_[s.b].c;
    Series& c = w.c;

    // The sum of j * u[j] * other[k - j] for j = 1 ... last.
    auto chain = [&](const Series& inner, const Series& other, std::size_t last) {
        while (w.scaled.size() < inner.size())
            w.scaled.push_back(
                times({(long long)w.scaled.size(), Real()}, inner[w.scaled.size()], p));
        Complex total;
        for (std::size_t j = 1; j <= last; j++) add_product(total, w.scaled[j], other[k - j], p);
        return total;
    };

    switch (s.kind) {
        case Step::variable: break;   // filled in by taylor
        case Step::constant: c.push_back(k ? Complex() : s.value); break;
        case Step::negate: c.push_back(negative(u[k])); break;
        case Step::add: c.push_back(plus(u[k], v[k], p)); break;
        case Step::subtract: c.push_back(minus(u[k], v[k], p)); break;
        case Step::multiply: {
            Complex total;
            for (std::size_t j = 0; j <= k; j++) add_product(total, u[j], v[k - j], p);
            c.push_back(std::move(total));
            break;
        }
        case Step::divide: {
            if (v[0].is_zero()) throw DivideByZero("division by zero in the equation");
            Complex total = negative(u[k]);
            for (std::size_t j = 1; j <= k; j++) add_product(total, v[j], c[k - j], p);
            c.push_back(divide(negative(total), v[0], p));
            break;
        }
        case Step::exp:
            c.push_back(k ? over(chain(u, c, k), k, p) : exp(u[0], p));
            break;
        case Step::ln:
            if (k)
                c.push_back(divide(minus(u[k], over(chain(c, u, k - 1), k, p), p), u[0], p));
            else
                c.push_back(ln(u[0], p));
            break;
        case Step::sin_cos:   // c is the sine and extra the cosine
            if (k) {
                Complex next = over(chain(u, w.extra, k), k, p);
                w.extra.push_back(negative(over(chain(u, c, k), k, p)));
                c.push_back(std::move(next));
            } else {
                c.push_back(sin(u[0], p));
                w.extra.push_back(cos(u[0], p));
            }
            break;
        case Step::pick: c.push_back(s.b ? work_[s.a].extra[k] : u[k]); break;
        case Step::constant_power: {
            if (u[0].is_zero()) throw DivideByZero("a non-whole power of 0 isn't smooth");
            if (k == 0) {
                c.push_back(power(u[0], s.value, p));
                break;
            }
            Complex total;
            for (std::size_t j = 1; j <= k; j++) {
                if (u[j].is_zero()) continue;
                Complex factor = minus(times(s.value, {(long long)j, Real()}, p),
                                       {(long long)(k - j), Real()}, p);
                add_product(total, times(factor, u[j], p), c[k - j], p);
            }
            c.push_back(divide(total, times({(long long)k, Real()}, u[0], p), p));
            break;
        }
        case Step::integrate:
            c.push_back(k ? over(chain(u, v, k), k, p) : s.function(u[0], p));
            break;
        case Step::real: c.push_back({u[k].re, Real()}); break;
        case Step::imaginary: c.push_back({u[k].im, Real()}); break;
        case Step::conjugate: c.push_back({u[k].re, -u[k].im}); break;
        case Step::absolute:
            if (!u[0].is_real() || u[0].is_zero()) throw DivideByZero("abs isn't smooth here");
            c.push_back(u[0].re.is_negative() ? negative(u[k]) : u[k]);
            break;
        default: throw std::invalid_argument("this formula isn't for Taylor series");
    }
}

std::vector<Series> Formula::taylor(const Complex& t, const std::vector<Complex>& y,
                                    std::size_t order, long long p) {
    std::size_t size = y.size(), m = outputs_.size();
    bool fine = variables_ == size + 1 && m <= size && steps_.size() >= variables_;
    for (std::size_t i = 0; fine && i < variables_; i++)
        fine = steps_[i].kind == Step::variable && steps_[i].a == i;
    if (!fine) throw std::invalid_argument("this formula doesn't fit the equation");

    work_.assign(steps_.size(), Work());
    work_[0].c.push_back(t);
    for (std::size_t i = 0; i < size; i++) work_[i + 1].c.push_back(y[i]);
    for (std::size_t k = 0;; k++) {
        check_interrupt();
        for (std::size_t i = variables_; i < steps_.size(); i++) next_coefficient(i, k, p);
        if (k == order) break;
        work_[0].c.push_back(k ? Complex() : ONE);
        for (std::size_t i = 0; i < size; i++) {   // the slope of y[i] is y[i + m] or an output
            std::size_t slope = i + m < size ? i + m + 1 : outputs_[i + m - size];
            work_[i + 1].c.push_back(over(work_[slope].c[k], k + 1, p));
        }
    }
    std::vector<Series> result;
    for (std::size_t i = 0; i < size; i++) result.push_back(std::move(work_[i + 1].c));
    work_.clear();
    return result;
}

namespace {

double nanoseconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

std::vector<Complex> values_at(const Formula& f, const std::vector<std::vector<Complex>>& points,
                               long long p) {
    std::vector<Complex> values(points.size());
    if (points.empty()) return values;
    auto start = std::chrono::steady_clock::now();
    values[0] = Formula(f)(points[0], p);
    double each = nanoseconds_since(start);
    std::size_t rest = points.size() - 1;
    std::size_t size = (std::size_t)std::min(64.0, std::max(1.0, 100e3 / each));   // enough for each copy of f
    in_parallel((rest + size - 1) / size, each * (double)rest, [&](std::size_t piece) {
        Formula mine(f);
        std::size_t from = 1 + piece * size, to = std::min(points.size(), from + size);
        for (std::size_t i = from; i < to; i++) values[i] = mine(points[i], p);
    });
    return values;
}

Complex sum_of(const Formula& f, long long first, std::size_t count, long long p) {
    constexpr std::size_t SIZE = 256;
    std::size_t pieces = (count + SIZE - 1) / SIZE;
    std::vector<Complex> sums(pieces);
    auto piece = [&](std::size_t i) {
        Formula mine(f);
        std::vector<Complex> x(1);
        std::size_t to = std::min(count, (i + 1) * SIZE);
        for (std::size_t k = i * SIZE; k < to; k++) {
            x[0] = Complex{Real(BigInt(first + (long long)k), 0), Real()};
            sums[i] = plus(sums[i], mine(x, p), p);
        }
    };
    if (!pieces) return {};
    auto start = std::chrono::steady_clock::now();
    piece(0);
    double each = nanoseconds_since(start);
    in_parallel(pieces - 1, each * (double)(pieces - 1), [&](std::size_t i) { piece(i + 1); });
    Complex total;
    for (const Complex& s : sums) total = plus(total, s, p);
    return total;
}

}  // namespace ash
