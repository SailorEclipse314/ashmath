// Simulations from equations that the user wrote. They come as a list of small steps on numbers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "simulate_clock.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

enum Op { ADD, SUB, MUL, DIV, POW, NEG, SQRT, EXP, LN, LOG, SIN, COS, TAN, ASIN, ACOS, ATAN, SINH, COSH, TANH, ASINH, ACOSH, ATANH,
          ABS, SIGN, FLOOR, ATAN2, MIN, MAX, LESS, CHOOSE, ERF, OPS };

// Works out the steps from `from` to `to`. All numbers are in v: first the inputs, and then what each step gives.
void work_out(const Rules& r, std::size_t inputs, std::size_t from, std::size_t to, double* v) {
    for (std::size_t k = from; k < to; k++) {
        const RuleStep& s = r.steps[k];
        const double a = v[s.a], b = v[s.b];
        double& out = v[inputs + k];
        switch (s.op) {
            case ADD: out = a + b; break;
            case SUB: out = a - b; break;
            case MUL: out = a * b; break;
            case DIV: out = a / b; break;
            case POW: out = flt::pow(a, b); break;
            case NEG: out = -a; break;
            case SQRT: out = std::sqrt(a); break;
            case EXP: out = flt::exp(a); break;
            case LN: out = flt::log(a); break;
            case LOG: out = flt::log10(a); break;
            case SIN: out = flt::sin(a); break;
            case COS: out = flt::cos(a); break;
            case TAN: out = flt::tan(a); break;
            case ASIN: out = flt::asin(a); break;
            case ACOS: out = flt::acos(a); break;
            case ATAN: out = flt::atan(a); break;
            case SINH: out = flt::sinh(a); break;
            case COSH: out = flt::cosh(a); break;
            case TANH: out = flt::tanh(a); break;
            case ASINH: out = flt::asinh(a); break;
            case ACOSH: out = flt::acosh(a); break;
            case ATANH: out = flt::atanh(a); break;
            case ABS: out = std::fabs(a); break;
            case SIGN: out = (a > 0) - (a < 0); break;
            case FLOOR: out = std::floor(a); break;
            case ATAN2: out = flt::atan2(a, b); break;
            case MIN: out = b < a ? b : a; break;
            case MAX: out = b > a ? b : a; break;
            case LESS: out = a < b ? 1 : 0; break;
            case CHOOSE: out = a != 0 ? b : v[s.c]; break;
            case ERF: out = flt::erf(a); break;
            default: break;
        }
    }
}

// Dormand and Prince's method of order 5.
constexpr int STAGES = 7;
constexpr double AT[STAGES] = {0, 1.0 / 5, 3.0 / 10, 4.0 / 5, 8.0 / 9, 1, 1};
constexpr double PART[STAGES][STAGES - 1] = {
    {}, {1.0 / 5}, {3.0 / 40, 9.0 / 40}, {44.0 / 45, -56.0 / 15, 32.0 / 9},
    {19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
    {9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
    {35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84}};
constexpr double WRONG[STAGES] = {71.0 / 57600, 0, -71.0 / 16695, 71.0 / 1920, -17253.0 / 339200, 22.0 / 525, -1.0 / 40};

}  // namespace

bool rules_fit(const Rules& r, std::size_t inputs) {
    if (r.still > r.steps.size()) return false;
    for (std::size_t k = 0; k < r.steps.size(); k++) {
        const RuleStep& s = r.steps[k];
        if (s.op >= OPS || s.a >= inputs + k || s.b >= inputs + k || s.c >= inputs + k) return false;
    }
    return std::all_of(r.outputs.begin(), r.outputs.end(), [&](std::size_t k) { return k < inputs + r.steps.size(); });
}

std::vector<double> rule_values(const Rules& r, double time, const std::vector<double>& state) {
    const std::size_t inputs = 1 + state.size() + r.values.size();
    std::vector<double> v(inputs + r.steps.size()), out;
    v[0] = time;
    std::copy(state.begin(), state.end(), v.begin() + 1);
    std::copy(r.values.begin(), r.values.end(), v.begin() + 1 + (std::ptrdiff_t)state.size());
    work_out(r, inputs, 0, r.steps.size(), v.data());
    for (std::size_t k : r.outputs) out.push_back(v[k]);
    return out;
}

double run_rules(const Rules& r, double time, std::vector<double>& y, std::vector<double>& flags, long& fired, const Run& run) {
    const std::size_t n = y.size(), events = r.outputs.size() - n, inputs = 1 + n + r.values.size();
    std::vector<double> v(inputs + r.steps.size()), slopes[STAGES], next(n), was(events), is(events), kept;
    for (auto& s : slopes) s.resize(n);
    std::copy(r.values.begin(), r.values.end(), v.begin() + 1 + (std::ptrdiff_t)n);
    work_out(r, inputs, 0, r.still, v.data());
    // How fast everything changes, and what the events look at.
    auto rates = [&](double at, const std::vector<double>& y, std::vector<double>& slope, std::vector<double>* seen) {
        v[0] = at;
        std::copy(y.begin(), y.end(), v.begin() + 1);
        work_out(r, inputs, r.still, r.steps.size(), v.data());
        for (std::size_t k = 0; k < n; k++) slope[k] = v[r.outputs[k]];
        if (seen)
            for (std::size_t k = 0; k < events; k++) (*seen)[k] = v[r.outputs[n + k]];
    };
    // One step. It gives how wrong it is, where 1 is just good enough.
    auto step = [&](double at, double h) {
        for (int s = 1; s < STAGES; s++) {
            for (std::size_t k = 0; k < n; k++) {
                double sum = 0;
                for (int p = 0; p < s; p++) sum += PART[s][p] * slopes[p][k];
                next[k] = y[k] + h * sum;
            }
            rates(at + AT[s] * h, next, slopes[s], s == STAGES - 1 ? &is : nullptr);
        }
        double worst = 0;
        for (std::size_t from = 0, g = 0; g < r.groups.size(); from = r.groups[g++]) {     // numbers of one kind share a scale
            double size = 0, error = 0;
            for (std::size_t k = from; k < r.groups[g]; k++) {
                double sum = 0;
                for (int p = 0; p < STAGES; p++) sum += WRONG[p] * slopes[p][k];
                if (!std::isfinite(next[k]) || !std::isfinite(sum)) return INFINITE;
                size = std::max({size, std::fabs(y[k]), std::fabs(next[k])}), error = std::max(error, std::fabs(h * sum));
            }
            if (error > 0) worst = std::max(worst, error / (run.accuracy * size + 1e-300));
        }
        return worst;
    };
    fired = -1;
    if (n == 0) return run.duration;
    rates(time, y, slopes[0], &was);
    double done = 0, h = r.first > 0 ? std::min(r.first, run.duration) : run.duration;
    const auto start = std::chrono::steady_clock::now();
    long count = 0;
    while (done < run.duration * (1 - 1e-13)) {
        if (++count % 64 == 0) check_interrupt();
        if (done > 0 && run.budget > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > run.budget) break;
        h = std::min(h, run.duration - done);
        const double wrong = step(time + done, h);
        if (!(wrong <= 1)) {
            h *= std::isfinite(wrong) ? std::max(0.1, 0.9 * flt::pow(wrong, -0.2)) : 0.1;
            if (h < 1e-15 * std::max(run.duration, std::fabs(time + done))) throw std::domain_error("stuck");
            continue;
        }
        long hit = -1;
        for (std::size_t k = 0; k < events; k++)
            if (is[k] < 0 && (flags[k] == 0 || (flags[k] == 1 && is[k] < was[k]))) {
                hit = (long)k;
                if (flags[k] == 0) break;
            }
        if (hit >= 0) {
            bool found = false;
            for (std::size_t k = 0; k < events; k++) found |= is[k] < 0 && flags[k] == 0;
            if (found) {                                     // the first moment when one of them is true
                double low = 0, high = h;
                for (int half = 0; half < 60 && high - low > 1e-15 * h; half++) {
                    const double middle = (low + high) / 2;
                    step(time + done, middle);
                    bool any = false;
                    for (std::size_t k = 0; k < events; k++) any |= is[k] < 0 && flags[k] == 0;
                    (any ? high : low) = middle;
                }
                h = high;
                step(time + done, h);
                for (std::size_t k = 0; k < events; k++)
                    if (is[k] < 0 && flags[k] == 0) hit = (long)k;
            }
            y = next, done = std::min(run.duration, done + h), fired = hit;
            for (std::size_t k = 0; k < events; k++)
                if (!(is[k] < 0)) flags[k] = 0;
            flags[(std::size_t)hit] = 1;
            return done;
        }
        for (std::size_t k = 0; k < events; k++)
            if (!(is[k] < 0)) flags[k] = 0;
        done = h >= run.duration - done ? run.duration : done + h;
        std::swap(y, next), std::swap(slopes[0], slopes[STAGES - 1]), std::swap(was, is);
        h *= std::min(5.0, 0.9 * flt::pow(std::max(wrong, 1e-10), -0.2));
    }
    return done;
}

}  // namespace ash
