// Circuits: the voltages at the nodes and some of the currents, by Kirchhoff's rules.
#include <algorithm>
#include <cmath>
#include <limits>

#include "simulate.hpp"
#include "simulate_clock.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

const double HEAT = 0.025852;                   // the voltage k*T/e at 300 K
const double GAMMA = 1 - std::sqrt(0.5);        // of the method: Alexander 1977, two stages, and it damps what is too fast for the steps
const double PI = 3.141592653589793;
enum Kind { RESISTOR, CAPACITOR, COIL, VOLTAGE, CURRENT, DIODE, TRANSISTOR, FIELD, AMPLIFIER, SWITCH };
using Row = const double*;
using Numbers = std::vector<double>;

// The voltage or current of a source. Jumps come from the middle of the step, so that they don't fall inside.
double wave(Row p, double now, double middle) {
    const double low = p[4], size = p[5], frequency = p[6], phase = p[7];
    if (size == 0) return low;
    if (p[8] == 0) return low + size * flt::sin(2 * PI * (frequency * now + phase));
    double turn = frequency * (p[8] == 1 ? middle : now) + phase;
    turn -= std::floor(turn);
    if (p[8] == 1) return low + (turn < 0.5 ? size : -size);
    return low + size * (turn < 0.25 ? 4 * turn : turn < 0.75 ? 2 - 4 * turn : 4 * turn - 4);
}

// A step of the voltage at a junction that isn't too long, as in SPICE.
double junction(double v, double before, double heat, double small) {
    const double critical = heat * flt::log(heat / (std::sqrt(2.0) * small));
    if (v > critical && std::fabs(v - before) > 2 * heat) {
        if (before > 0) {
            const double grown = 1 + (v - before) / heat;
            return grown > 0 ? before + heat * flt::log(grown) : critical;
        }
        return heat * flt::log(std::max(v / heat, 1e-300));
    }
    return v;
}

// A current, and how it changes with one or two voltages.
struct Bent {
    double i, g, h;
};

Bent diode(Row p, double v) {
    const double small = p[4], heat = p[5], limit = p[6];
    double e = small * flt::exp(v / heat);
    Bent out{e - small + 1e-9 * v, e / heat + 1e-9, 0};
    if (limit != 0) {
        e = small * flt::exp(-(v + limit) / heat);
        out.i -= e, out.g += e / heat;
    }
    return out;
}

// Through a field effect transistor: g is for the gate, and h for the voltage along the channel.
Bent channel(double gate, double along, double strong, double start) {
    const double over = gate - start;
    if (over <= 0) return {1e-9 * along, 0, 1e-9};
    if (along < over) return {strong * (over - along / 2) * along + 1e-9 * along, strong * along, strong * (over - along) + 1e-9};
    return {strong * over * over / 2 + 1e-9 * along, strong * over, 1e-9};
}

class Solver {
public:
    explicit Solver(const Circuit& c)
        : c_(c), many_(c.parts.size() / Circuit::PART), size_(c.nodes + c.branches), modes(many_, 0), a_(size_ * size_), order_(size_), b_(size_),
          guess_(2 * many_) {
        for (std::size_t k = 0; k < many_; k++) bent_ = bent_ || (part(k)[0] >= DIODE && part(k)[0] <= AMPLIFIER);
    }

    Row part(std::size_t k) const { return &c_.parts[k * Circuit::PART]; }

    // The voltages and currents after a step gh, where memories were `old`. z has a guess. False if that isn't found.
    bool stage(Numbers& z, const Numbers& old, double now, double middle, double gh) {
        for (std::size_t k = 0; k < many_; k++) {
            Row p = part(k);
            guess_[2 * k] = across(p, z), guess_[2 * k + 1] = 0;
            if (p[0] == TRANSISTOR) {
                const double b = at(z, p[1]), c = at(z, p[2]), e = at(z, p[3]);
                guess_[2 * k] = p[4] * (b - e), guess_[2 * k + 1] = p[4] * (b - c);
            }
        }
        for (int turn = 0; turn < 80; turn++) {
            fresh_ = bent_ || kept_ != gh;
            if (fresh_) std::fill(a_.begin(), a_.end(), 0.0);
            std::fill(b_.begin(), b_.end(), 0.0);
            bool settled = true;
            for (std::size_t k = 0; k < many_; k++) settled = put(k, z, old, now, middle, gh) && settled;
            if (fresh_) factors(), kept_ = bent_ ? 0 : gh;
            solve();
            double highest = 0;
            bool near = true;
            for (double v : new_)
                if (v != v) return false;
            for (std::size_t i = 0; i < c_.nodes; i++) highest = std::max(highest, std::fabs(new_[i]));
            for (std::size_t i = 0; i < c_.nodes; i++) near = near && std::fabs(new_[i] - z[i]) <= 1e-6 * highest + 1e-9;
            z = new_;
            if (!bent_ || (near && settled && turn)) return true;
        }
        return false;
    }

    // What the parts keep: voltages of capacitors, currents of coils, and voltages after amplifiers.
    Numbers memories(const Numbers& z, const Numbers& old) const {
        Numbers out = old;
        for (std::size_t k = 0; k < many_; k++) {
            Row p = part(k);
            if (p[0] == CAPACITOR) out[k] = across(p, z);
            if (p[0] == COIL) out[k] = z[branch(p)];
            if (p[0] == AMPLIFIER) out[k] = at(z, p[3]);
        }
        return out;
    }

    // Two for each part: from its first to its second node, or into the first and the second of a transistor.
    void currents(double* out, const Numbers& z, const Numbers& old, double gh, double now, double middle) const {
        for (std::size_t k = 0; k < many_; k++) {
            Row p = part(k);
            const double v = across(p, z);
            double one = 0, two = 0;
            switch ((int)p[0]) {
                case RESISTOR: one = v / p[4]; break;
                case CAPACITOR: one = p[4] * (v - old[k]) / gh; break;
                case CURRENT: one = wave(p, now, middle); break;
                case DIODE: one = diode(p, v).i; break;
                case TRANSISTOR: {
                    const double b = at(z, p[1]), c = at(z, p[2]), e = at(z, p[3]);
                    const double f = p[5] * (flt::exp(p[4] * (b - e) / HEAT) - 1), r = p[5] * (flt::exp(p[4] * (b - c) / HEAT) - 1);
                    one = p[4] * (f / p[6] + r / p[7]), two = p[4] * (f - r * (1 + 1 / p[7]));
                    break;
                }
                case FIELD: {
                    const double g = p[4] * at(z, p[1]), d = p[4] * at(z, p[2]), s = p[4] * at(z, p[3]);
                    const double i = channel(g - std::min(d, s), std::fabs(d - s), p[5], p[6]).i;
                    two = p[4] * (d >= s ? i : -i);
                    break;
                }
                default: one = z[branch(p)];
            }
            out[2 * k] = one, out[2 * k + 1] = two;
        }
    }

private:
    const Circuit& c_;
    std::size_t many_, size_;

public:
    std::vector<int> modes;       // of amplifiers: at the highest voltage, the lowest, or between

private:
    Numbers a_;
    std::vector<std::size_t> order_;
    Numbers b_, guess_, new_;
    bool bent_ = false, fresh_ = true;      // bent: not linear
    double kept_ = 0;             // the step of the factors, when they can be used again

    std::size_t branch(Row p) const { return c_.nodes + (std::size_t)p[10]; }
    static double at(const Numbers& z, double node) { return node >= 0 ? z[(std::size_t)node] : 0.0; }
    static double across(Row p, const Numbers& z) { return at(z, p[1]) - at(z, p[2]); }

    void add(int i, int j, double v) {
        if (fresh_ && i >= 0 && j >= 0) a_[(std::size_t)i * size_ + (std::size_t)j] += v;
    }
    // A current from node i to node j, inside of a part.
    void flow(int i, int j, double v) {
        if (i >= 0) b_[i] -= v;
        if (j >= 0) b_[j] += v;
    }
    void leads(int i, int j, double g) { add(i, i, g), add(j, j, g), add(i, j, -g), add(j, i, -g); }

    // The equations of one part. False if its guess was too far away.
    bool put(std::size_t k, const Numbers& z, const Numbers& old, double now, double middle, double gh) {
        Row p = part(k);
        int i = (int)p[1], j = (int)p[2], m = (int)p[3];
        const int kind = (int)p[0], row = p[10] >= 0 ? (int)branch(p) : -1;
        if (row >= 0 && kind != AMPLIFIER) add(i, row, 1), add(j, row, -1);      // its current is unknown
        switch (kind) {
            case RESISTOR: leads(i, j, 1 / p[4]); return true;
            case CAPACITOR: leads(i, j, p[4] / gh), flow(i, j, -p[4] / gh * old[k]); return true;
            case COIL:
                add(row, i, 1), add(row, j, -1), add(row, row, -p[4] / gh);
                b_[row] -= p[4] / gh * old[k];
                if (m >= 0) {
                    add(row, (int)branch(part((std::size_t)m)), -p[5] / gh);
                    b_[row] -= p[5] / gh * old[m];
                }
                return true;
            case VOLTAGE:
                add(row, j, 1), add(row, i, -1), add(row, row, p[9]);
                b_[row] += wave(p, now, middle);
                return true;
            case CURRENT: flow(i, j, wave(p, now, middle)); return true;
            case DIODE: {
                const double small = p[4], heat = p[5], limit = p[6], want = across(p, z);
                double& guess = guess_[2 * k];
                double v = junction(want, guess, heat, small);
                if (limit != 0) v = -limit - junction(-limit - v, -limit - guess, heat, small);     // it breaks through at -limit
                guess = v;
                const Bent now_ = diode(p, v);
                leads(i, j, now_.g), flow(i, j, now_.i - now_.g * v);
                return std::fabs(v - want) < 1e-6;
            }
            case TRANSISTOR: {
                const double sign = p[4], small = p[5], forward = p[6], back = p[7];
                const double base = at(z, p[1]), want_be = sign * (base - at(z, p[3])), want_bc = sign * (base - at(z, p[2]));
                const double be = junction(want_be, guess_[2 * k], HEAT, small), bc = junction(want_bc, guess_[2 * k + 1], HEAT, small);
                guess_[2 * k] = be, guess_[2 * k + 1] = bc;
                double f = small * flt::exp(be / HEAT), r = small * flt::exp(bc / HEAT);
                const double gf = f / HEAT + 1e-12, gr = r / HEAT + 1e-12;
                f = f - small + 1e-12 * be, r = r - small + 1e-12 * bc;
                // How both change with the voltages from base to emitter and from base to collector.
                auto into = [&](int n, double current, double x, double y) {
                    add(n, i, x + y), add(n, m, -x), add(n, j, -y), add(m, i, -x - y), add(m, m, x), add(m, j, y);
                    flow(n, m, sign * (current - x * be - y * bc));
                };
                into(i, f / forward + r / back, gf / forward, gr / back);
                into(j, f - r * (1 + 1 / back), gf, -gr * (1 + 1 / back));
                return std::fabs(be - want_be) < 1e-6 && std::fabs(bc - want_bc) < 1e-6;
            }
            case FIELD: {
                const double sign = p[4], gate = at(z, p[1]);
                double d = at(z, p[2]), s = at(z, p[3]);
                if (sign * (d - s) < 0) std::swap(j, m), std::swap(d, s);
                const Bent now_ = channel(sign * (gate - s), sign * (d - s), p[5], p[6]);
                leads(j, m, now_.h), add(j, i, now_.g), add(j, m, -now_.g), add(m, i, -now_.g), add(m, m, now_.g);
                flow(j, m, sign * (now_.i - now_.g * sign * (gate - s) - now_.h * sign * (d - s)));
                return true;
            }
            case AMPLIFIER: {
                const double quick = p[4], slew = p[5], limit = p[6];
                double apart = at(z, p[1]) - at(z, p[2]), f = flt::tanh(std::max(-20.0, std::min(20.0, quick * apart / slew)));
                double there = old[k] + gh * slew * f;
                int mode = there > limit ? 1 : there < -limit ? -1 : 0;
                if (mode * modes[k] < 0) mode = 0, apart = 0, there = old[k], f = 0;      // not from one end to the other at once
                const bool same = mode == modes[k];
                modes[k] = mode;
                add(m, row, -1), add(row, m, 1);
                if (mode) {
                    b_[row] += mode * limit;
                } else {
                    const double g = gh * quick * (1 - f * f);
                    add(row, i, -g), add(row, j, g);
                    b_[row] += there - g * apart;
                }
                return same;
            }
            default:              // a switch
                if (p[4] != 0) add(row, i, 1), add(row, j, -1), add(row, row, -1e-3);
                else add(row, i, -1e-9), add(row, j, 1e-9), add(row, row, 1);
                return true;
        }
    }

    // LU with pivots, in place.
    void factors() {
        const std::size_t n = size_;
        for (std::size_t k = 0; k < n; k++) order_[k] = k;
        for (std::size_t k = 0; k < n; k++) {
            std::size_t best = k;
            for (std::size_t i = k + 1; i < n; i++)
                if (std::fabs(a_[i * n + k]) > std::fabs(a_[best * n + k])) best = i;
            if (best != k) std::swap_ranges(&a_[k * n], &a_[k * n] + n, &a_[best * n]), std::swap(order_[k], order_[best]);
            if (a_[k * n + k] == 0) a_[k * n + k] = 1e-300;
            for (std::size_t i = k + 1; i < n; i++) {
                if (a_[i * n + k] == 0) continue;
                const double f = a_[i * n + k] /= a_[k * n + k];
                for (std::size_t j = k + 1; j < n; j++) a_[i * n + j] -= f * a_[k * n + j];
            }
        }
    }

    void solve() {
        const std::size_t n = size_;
        new_.resize(n);
        for (std::size_t i = 0; i < n; i++) {
            double v = b_[order_[i]];
            for (std::size_t j = 0; j < i; j++) v -= a_[i * n + j] * new_[j];
            new_[i] = v;
        }
        for (std::size_t i = n; i-- > 0;) {
            double v = new_[i];
            for (std::size_t j = i + 1; j < n; j++) v -= a_[i * n + j] * new_[j];
            new_[i] = v / a_[i * n + i];
        }
    }
};

// When the next square wave jumps or triangle turns.
double next_jump(const Circuit& c, double now) {
    double soon = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < c.parts.size(); k += Circuit::PART) {
        Row p = &c.parts[k];
        if ((p[0] != VOLTAGE && p[0] != CURRENT) || p[5] == 0 || !(p[6] > 0) || p[8] == 0) continue;
        const double shift = p[8] == 2 ? 0.5 : 0, count = std::floor(2 * (p[6] * now + p[7]) + shift + 1e-9) + 1;
        soon = std::min(soon, ((count - shift) / 2 - p[7]) / p[6] - now);
    }
    return soon;
}

}  // namespace

double run_circuit(const Circuit& c, std::vector<double>& state, const Run& run) {
    Solver circuit(c);
    const std::size_t size = c.nodes + c.branches, many = c.parts.size() / Circuit::PART;
    Numbers z(state.begin(), state.begin() + size), old(state.begin() + size, state.begin() + size + many);
    for (std::size_t k = 0; k < many; k++) {
        Row p = circuit.part(k);
        if (p[0] == AMPLIFIER) circuit.modes[k] = old[k] >= p[6] ? 1 : old[k] <= -p[6] ? -1 : 0;
    }
    Clock clock(run);
    const double shortest = 1e-9 * c.longest, again = (1 - GAMMA) / GAMMA;
    int level = 0;
    if (state.back() > 0) level = std::max(0, std::min(30, (int)std::nearbyint(flt::log2(c.longest / state.back()))));
    auto step_of = [&](int l) { return std::ldexp(c.longest, -l); };
    Numbers one, two, first, half = old, last;
    for (;;) {
        const double now = c.start + clock.done();
        double h = clock.step(std::min(step_of(level), std::max(next_jump(c, now), 1e-12 * c.longest))), factor = 0;
        if (h == 0) break;
        const double whole = h;
        bool halved = false, found = false;
        for (;;) {
            const double gh = GAMMA * h, middle = now + h / 2;
            factor = 0, found = false;
            one = z;
            if (circuit.stage(one, old, now + gh, middle, gh)) {
                first = circuit.memories(one, old);
                for (std::size_t k = 0; k < many; k++) half[k] = old[k] + again * (first[k] - old[k]);
                two = one;
                found = circuit.stage(two, half, now + h, middle, gh);
            }
            if (found) {
                last = circuit.memories(two, old);
                double high = 0, strong = 0;
                for (std::size_t i = 0; i < c.nodes; i++) high = std::max({high, std::fabs(two[i]), std::fabs(z[i])});
                for (std::size_t k = 0; k < many; k++)
                    if (circuit.part(k)[0] == COIL) strong = std::max({strong, std::fabs(old[k]), std::fabs(last[k])});
                for (std::size_t k = 0; k < many; k++) {
                    const int kind = (int)circuit.part(k)[0];
                    const double e = std::fabs(last[k] - old[k] - (first[k] - old[k]) / GAMMA);
                    if ((kind == CAPACITOR || kind == COIL) && e != 0) factor = std::max(factor, e / (run.accuracy * (kind == COIL ? strong : high)));
                }
                if (factor <= 1 || h <= shortest) break;
            } else if (h <= shortest) {           // there is no answer, so it stays as it was
                last = old, two = z;
                break;
            }
            h /= 2, halved = true;
        }
        circuit.currents(&state[size + many], two, found ? half : old, GAMMA * h, now + h, now + h / 2);
        z = two, old = last;
        clock.took(h, h < whole);
        if (halved) level = std::max(level, (int)std::ceil(flt::log2(c.longest / h) - 1e-9));
        else if (factor < 0.2 && level > 0) level--;
    }
    std::copy(z.begin(), z.end(), state.begin()), std::copy(old.begin(), old.end(), state.begin() + size);
    state.back() = step_of(level);
    return clock.done();
}

}  // namespace ash
