// The tape of a Turing machine that runs. It can go to any step, also back, and keeps only some moments of the past.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>

#include "parallel.hpp"
#include "python.hpp"

namespace ash {
namespace {

using Step = long long;
using Sign = std::uint16_t;

struct Rule {
    std::int32_t write, move, next;      // write is -1 if there is none. next is state * signs
};

struct Moment {
    Step step, low, high, head;          // low and high: the cells that were used so far
    std::int32_t state;
    std::vector<Sign> cells;             // from low to high
};

const Step LONGEST = 100'000'000;        // cells of the tape, 2 bytes each
const std::size_t KEPT = 32'000'000;     // cells of all moments together

class Tape {
public:
    Tape(std::vector<Rule> table, std::int32_t signs, std::vector<Sign> cells, std::int32_t state)
        : table_(std::move(table)), signs_(signs), cells_(std::move(cells)), state_(state) {
        if (cells_.empty()) cells_.push_back(0);
        high_ = (Step)cells_.size() - 1;
        keep();
    }

    Step step() const { return step_; }
    Step low() const { return low_; }
    Step high() const { return high_; }
    Step head() const { return head_; }
    std::int32_t state() const { return state_ / signs_; }
    Sign at(Step place) const { return place < low_ || place > high_ ? Sign(0) : cells_[(std::size_t)(place - first_)]; }
    bool full() const { return full_; }      // did it stop because the tape got too long?
    bool halted() const { return table_[(std::size_t)(state_ + at(head_))].write < 0; }

    // Go to a step, or as far as seconds of work allow. Below 0 there is no limit.
    void go(Step target, double seconds) {
        auto start = std::chrono::steady_clock::now();
        auto later = std::upper_bound(kept_.begin(), kept_.end(), target, [](Step t, const Moment& m) { return t < m.step; });
        const Moment& near = *(later - 1);
        if (target < step_ || near.step > step_) restore(near);
        while (step_ < target && !halted() && !full_) {
            run(std::min({target, step_ + (Step(1) << 22), std::max(step_, kept_.back().step) + gap_}));
            if (step_ >= kept_.back().step + gap_) keep();
            check_interrupt();
            if (seconds >= 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > seconds) break;
        }
    }

    // (from, to, sign) for the cells from a to b that aren't blank. It only looks at multiples of every.
    std::vector<double> runs(Step a, Step b, Step every) const {
        std::vector<double> found;
        a = std::max(a, low_), b = std::min(b, high_);
        Step k = a / every * every;
        if (k < a) k += every;
        for (Sign last = 0; k <= b; k += every) {
            Sign sign = at(k);
            if (sign && sign == last) found[found.size() - 2] = (double)k;
            else if (sign) found.insert(found.end(), {(double)k, (double)k, (double)sign});
            last = sign;
        }
        return found;
    }

private:
    std::vector<Rule> table_;
    std::int32_t signs_;
    std::vector<Sign> cells_;            // the first is at the place first_
    std::int32_t state_;
    Step step_ = 0, first_ = 0, low_ = 0, high_ = 0, head_ = 0, gap_ = 4096;
    bool full_ = false;
    std::vector<Moment> kept_;

    void keep() {
        auto from = cells_.begin() + (std::ptrdiff_t)(low_ - first_);
        kept_.push_back({step_, low_, high_, head_, state_, std::vector<Sign>(from, from + (std::ptrdiff_t)(high_ - low_ + 1))});
        std::size_t all = 0;
        for (const Moment& m : kept_) all += m.cells.size();
        if (kept_.size() > 256 || (all > KEPT && kept_.size() > 2)) {      // every second one, but always the start
            std::size_t n = 0;
            for (std::size_t i = 0; i < kept_.size(); i += 2, n++)
                if (i != n) kept_[n] = std::move(kept_[i]);
            kept_.erase(kept_.begin() + (std::ptrdiff_t)n, kept_.end());
            gap_ *= 2;
        }
    }

    void restore(const Moment& m) {
        cells_ = m.cells;
        first_ = low_ = m.low, high_ = m.high, head_ = m.head, step_ = m.step, state_ = m.state, full_ = false;
    }

    // Room for more cells on one side, as many as there are already. False if that is too much.
    bool grow(bool left) {
        Step size = (Step)cells_.size(), more = std::min(std::max(size, Step(64)), LONGEST - size);
        if (more <= 0) return false;
        cells_.insert(left ? cells_.begin() : cells_.end(), (std::size_t)more, Sign(0));
        if (left) first_ -= more;
        return true;
    }

    void run(Step until) {
        const Rule* table = table_.data();
        Sign* cells = cells_.data();
        Step head = head_ - first_, low = low_ - first_, high = high_ - first_, step = step_;
        std::int32_t state = state_;
        while (step < until) {
            const Rule& rule = table[state + cells[head]];
            if (rule.write < 0) break;
            cells[head] = (Sign)rule.write;
            head += rule.move;
            state = rule.next;
            step++;
            if (head >= low && head <= high) continue;
            if (head < 0 || head >= (Step)cells_.size()) {
                Step before = first_;
                if (!grow(head < 0)) {              // take this step back
                    std::int32_t was = (std::int32_t)(&rule - table);
                    head -= rule.move, step--, state = was - was % signs_;
                    cells[head] = (Sign)(was % signs_);
                    full_ = true;
                    break;
                }
                cells = cells_.data();
                head += before - first_, low += before - first_, high += before - first_;
            }
            low = std::min(low, head), high = std::max(high, head);
        }
        head_ = head + first_, low_ = low + first_, high_ = high + first_, step_ = step, state_ = state;
    }
};

struct Object {
    PyObject_HEAD
    Tape* tape;
};

PyTypeObject* tape_type = nullptr;

Tape& self_of(PyObject* o) { return *reinterpret_cast<Object*>(o)->tape; }

// Whole numbers of some type from their bytes.
template <class T>
std::vector<T> whole(PyObject* o) {
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(o, &data, &size)) throw PythonError();
    if ((std::size_t)size % sizeof(T)) throw std::invalid_argument("wrong number of bytes");
    std::vector<T> r((std::size_t)size / sizeof(T));
    if (size) std::memcpy(r.data(), data, (std::size_t)size);
    return r;
}

// the rules as (write, move, next state) in 32-bit numbers, how many signs, the cells in 16-bit numbers, the state
PyObject* create(PyTypeObject* type, PyObject* args, PyObject*) {
    return guard([&]() -> PyObject* {
        PyObject *rules, *given;
        int signs, state;
        if (!PyArg_ParseTuple(args, "OiOi", &rules, &signs, &given, &state)) return nullptr;
        std::vector<std::int32_t> numbers = whole<std::int32_t>(rules);
        std::vector<Sign> cells = whole<Sign>(given);
        if (signs < 1 || signs > 65535 || numbers.empty() || numbers.size() % (3 * (std::size_t)signs))
            throw std::invalid_argument("a machine can have up to 65535 signs");
        int states = (int)(numbers.size() / 3 / (std::size_t)signs);
        std::vector<Rule> table;
        for (std::size_t i = 0; i < numbers.size(); i += 3) {
            Rule r{numbers[i], numbers[i + 1], numbers[i + 2] * signs};
            if (r.write >= signs || r.move < -1 || r.move > 1 || numbers[i + 2] < 0 || numbers[i + 2] >= states)
                throw std::invalid_argument("wrong rule");
            table.push_back(r);
        }
        if (state < 0 || state >= states || std::any_of(cells.begin(), cells.end(), [&](Sign s) { return s >= signs; }))
            throw std::invalid_argument("wrong start");
        auto made = std::make_unique<Tape>(std::move(table), signs, std::move(cells), state * signs);
        auto alloc = reinterpret_cast<allocfunc>(PyType_GetSlot(type, Py_tp_alloc));
        PyObject* o = check(alloc(type, 0));
        reinterpret_cast<Object*>(o)->tape = made.release();
        return o;
    });
}

void destroy(PyObject* o) {
    PyTypeObject* type = Py_TYPE(o);
    delete reinterpret_cast<Object*>(o)->tape;
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(o);
    Py_DECREF(type);
}

PyObject* go(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        Step target;
        double seconds;
        if (!PyArg_ParseTuple(args, "Ld", &target, &seconds)) return nullptr;
        if (target < 0) throw std::invalid_argument("there is no step before 0");
        Tape& t = self_of(self);
        t.go(target, seconds);
        return Py_BuildValue("LiLLLiOO", t.step(), t.state(), t.head(), t.low(), t.high(), (int)t.at(t.head()),
                             t.halted() ? Py_True : Py_False, t.full() ? Py_True : Py_False);
    });
}

PyObject* runs(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        Step a, b, every;
        if (!PyArg_ParseTuple(args, "LLL", &a, &b, &every)) return nullptr;
        if (every < 1) throw std::invalid_argument("every must be 1 or more");
        return bytes_of(self_of(self).runs(a, b, every));
    });
}

PyMethodDef methods[] = {
    {"go", go, METH_VARARGS, "Go to a step, or as far as some seconds allow: (step, state, head, low, high, what it reads, has it halted?, is the tape too long to go on?)."},
    {"runs", runs, METH_VARARGS, "(from, to, sign) for equal cells in a row, as bytes of floats."},
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"The tape of a Turing machine that runs. Made by ashmath/plotting/tapes.py."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_methods, methods},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.Tape", sizeof(Object), 0, Py_TPFLAGS_DEFAULT, slots};

}  // namespace

bool add_tape(PyObject* module) { return add_type(module, "Tape", &spec, &tape_type); }

}  // namespace ash
