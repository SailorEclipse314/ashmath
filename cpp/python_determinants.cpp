// Electrons spread over many ways to fill orbitals (configuration interaction): the energy operator times a vector.
// ashmath/molecular_quantum_chemistry/determinants.py uses these, and has the same in Python.
//
// A way to fill the orbitals is a pair of strings, bits that say which orbitals have an electron with spin up and which with spin down.
// The operator moves at most two electrons, so each string needs only the lists of strings that are one or two moves away.

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "parallel.hpp"
#include "python.hpp"

namespace ash {
namespace {

using Bits = std::uint64_t;

template <class T>
struct Look {                            // the numbers in a bytes object, which stays alive meanwhile
    const T* data;
    std::size_t size;
    const T& operator[](std::size_t k) const { return data[k]; }
};

template <class T = double>
Look<T> look(PyObject* o) {
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(o, &data, &size)) throw PythonError();
    if ((std::size_t)size % sizeof(T)) throw std::invalid_argument("needs bytes of numbers with 8 bytes each");
    return {reinterpret_cast<const T*>(data), (std::size_t)size / sizeof(T)};
}

int ones(Bits x) {
    int count = 0;
    for (; x; x &= x - 1) count++;
    return count;
}

std::vector<std::size_t> orbitals_in(Bits x, std::size_t m) {
    std::vector<std::size_t> out;
    for (std::size_t k = 0; k < m; k++)
        if (x >> k & 1) out.push_back(k);
    return out;
}

double sign_between(Bits x, std::size_t p, std::size_t q) {   // of a move from p to q: one for each electron that is passed
    const std::size_t low = std::min(p, q), high = std::max(p, q);
    const Bits between = (((Bits)1 << high) - 1) & ~((((Bits)1 << low) << 1) - 1);
    return ones(x & between) % 2 ? -1 : 1;
}

struct Move { std::size_t to, from_orbital, to_orbital; double sign; };
struct TwoMoves { std::size_t to, p, q, a, b; double sign; };

class Space {
public:
    Space(PyObject* given, std::size_t m) : m(m), pairs_(look<Bits>(given)) {
        if (!m || m > 63 || pairs_.size % 2 || !pairs_.size) throw std::invalid_argument("not a list of determinants");
        count = pairs_.size / 2;
        for (int s = 0; s < 2; s++) {
            number[s].resize(count);
            for (std::size_t k = 0; k < count; k++) {
                const Bits x = pairs_[2 * k + (std::size_t)s];
                if (x >> m) throw std::invalid_argument("an electron has no orbital");
                const auto found = places_[s].emplace(x, strings[s].size());
                if (found.second) strings[s].push_back(x), members[s].emplace_back();
                number[s][k] = found.first->second;
                members[s][number[s][k]].push_back(k);
            }
        }
        const std::size_t wide = strings[0].size() * strings[1].size();
        if (wide <= std::max<std::size_t>(1 << 22, 64 * count)) {
            table_.assign(wide, -1);
            for (std::size_t k = 0; k < count; k++) table_[number[0][k] * strings[1].size() + number[1][k]] = (std::int64_t)k;
        } else {
            map_.reserve(2 * count);
            for (std::size_t k = 0; k < count; k++) map_.emplace(number[0][k] * strings[1].size() + number[1][k], (std::int64_t)k);
        }
    }

    std::int64_t find(std::size_t up, std::size_t down) const {   // which determinant this is, or -1
        const std::size_t k = up * strings[1].size() + down;
        if (!table_.empty()) return table_[k];
        const auto found = map_.find(k);
        return found == map_.end() ? -1 : found->second;
    }

    std::vector<Move> moves(int spin, std::size_t k) const {
        const Bits x = strings[spin][k];
        std::vector<Move> out;
        for (std::size_t p = 0; p < m; p++)
            if (x >> p & 1)
                for (std::size_t a = 0; a < m; a++)
                    if (!(x >> a & 1)) {
                        const auto found = places_[spin].find(x ^ (Bits)1 << p ^ (Bits)1 << a);
                        if (found != places_[spin].end()) out.push_back({found->second, p, a, sign_between(x, p, a)});
                    }
        return out;
    }

    std::vector<TwoMoves> two_moves(int spin, std::size_t k) const {
        const Bits x = strings[spin][k];
        const std::vector<std::size_t> full = orbitals_in(x, m), free = orbitals_in(~x & (((Bits)1 << m) - 1), m);
        std::vector<TwoMoves> out;
        for (std::size_t i = 0; i < full.size(); i++)
            for (std::size_t j = 0; j < i; j++)
                for (std::size_t c = 0; c < free.size(); c++)
                    for (std::size_t d = 0; d < c; d++) {
                        const std::size_t p = full[i], q = full[j], a = free[c], b = free[d];
                        const Bits half = x ^ (Bits)1 << p ^ (Bits)1 << a;
                        const auto found = places_[spin].find(half ^ (Bits)1 << q ^ (Bits)1 << b);
                        if (found != places_[spin].end()) out.push_back({found->second, p, q, a, b, sign_between(x, p, a) * sign_between(half, q, b)});
                    }
        return out;
    }

    std::size_t m, count;
    std::vector<Bits> strings[2];
    std::vector<std::vector<std::size_t>> members[2];     // the determinants with each string
    std::vector<std::size_t> number[2];

private:
    Look<Bits> pairs_;
    std::unordered_map<Bits, std::size_t> places_[2];
    std::vector<std::int64_t> table_;
    std::unordered_map<std::size_t, std::int64_t> map_;
};

struct Integrals {                       // h for each spin, and (pq|rs) for up-up, up-down and down-down
    Integrals(PyObject* given, std::size_t m) : m(m), wide(m * (m + 1) / 2), pair(m * m) {
        Ref all(PySequence_Tuple(given));
        if (PyTuple_Size(all.get()) != 5) throw std::invalid_argument("needs five lists of integrals");
        for (int k = 0; k < 5; k++) {
            lists[k] = look(PyTuple_GetItem(all.get(), k));
            if (lists[k].size != (k < 2 ? m * m : wide * wide)) throw std::invalid_argument("the sizes don't fit");
        }
        for (std::size_t p = 0; p < m; p++)
            for (std::size_t q = 0; q < m; q++) pair[p * m + q] = p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p;
    }
    double h(int spin, std::size_t p, std::size_t q) const { return lists[spin][p * m + q]; }
    double same(int spin, std::size_t p, std::size_t q, std::size_t r, std::size_t s) const { return lists[spin ? 4 : 2][pair[p * m + q] * wide + pair[r * m + s]]; }
    double mixed(std::size_t p, std::size_t q, std::size_t r, std::size_t s) const { return lists[3][pair[p * m + q] * wide + pair[r * m + s]]; }   // p and q up

    std::size_t m, wide;
    Look<double> lists[5];
    std::vector<std::size_t> pair;
};

PyObject* run_diagonal(PyObject*, PyObject* args) {   // determinants, orbitals, integrals: the energy of each
    return guard([&]() -> PyObject* {
        PyObject *first, *second;
        Py_ssize_t m;
        if (!PyArg_ParseTuple(args, "OnO", &first, &m, &second)) return nullptr;
        const Space space(first, (std::size_t)m);
        const Integrals V(second, space.m);
        std::vector<double> own[2];                                             // the energy of each string alone
        for (int s = 0; s < 2; s++)
            for (Bits x : space.strings[s]) {
                const std::vector<std::size_t> full = orbitals_in(x, space.m);
                double E = 0;
                for (std::size_t i = 0; i < full.size(); i++) {
                    const std::size_t p = full[i];
                    E += V.h(s, p, p);
                    for (std::size_t j = 0; j < i; j++) E += V.same(s, p, p, full[j], full[j]) - V.same(s, p, full[j], p, full[j]);
                }
                own[s].push_back(E);
            }
        std::vector<double> out(space.count);
        in_parallel(space.strings[0].size(), 50.0 * (double)space.count, [&](std::size_t k) {
            const std::vector<std::size_t> up = orbitals_in(space.strings[0][k], space.m);
            for (std::size_t I : space.members[0][k]) {
                double E = own[0][k] + own[1][space.number[1][I]];
                for (std::size_t q : orbitals_in(space.strings[1][space.number[1][I]], space.m))
                    for (std::size_t p : up) E += V.mixed(p, p, q, q);
                out[I] = E;
            }
        });
        return bytes_of(out);
    });
}

PyObject* run_times(PyObject*, PyObject* args) {   // determinants, orbitals, integrals, the diagonal, vector
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third, *fourth;
        Py_ssize_t m;
        if (!PyArg_ParseTuple(args, "OnOOO", &first, &m, &second, &third, &fourth)) return nullptr;
        const Space space(first, (std::size_t)m);
        const Integrals V(second, space.m);
        const Look<double> diagonal = look(third), x = look(fourth);
        if (diagonal.size != space.count || x.size != space.count) throw std::invalid_argument("the sizes don't fit");
        std::vector<std::vector<Move>> down(space.strings[1].size());
        in_parallel(down.size(), 1e4 * (double)down.size(), [&](std::size_t k) { down[k] = space.moves(1, k); });
        std::vector<double> out(space.count);
        for (std::size_t k = 0; k < space.count; k++) out[k] = diagonal[k] * x[k];
        for (int spin = 0; spin < 2; spin++) {
            const auto& strings = space.strings[spin];
            in_parallel(strings.size(), 1e3 * (double)space.count, [&](std::size_t k) {
                check_interrupt();
                const std::vector<Move> ones_here = spin ? down[k] : space.moves(0, k);
                const std::vector<TwoMoves> twos = space.two_moves(spin, k);
                const std::vector<std::size_t> full = orbitals_in(strings[k], space.m);
                std::vector<double> alone, both;                                 // what each move gives, without the electrons of the other spin
                for (const Move& move : ones_here) {
                    const std::size_t p = move.from_orbital, a = move.to_orbital;
                    double sum = V.h(spin, p, a);
                    for (std::size_t q : full) sum += V.same(spin, p, a, q, q) - V.same(spin, p, q, q, a);
                    alone.push_back(move.sign * sum);
                }
                for (const TwoMoves& t : twos) both.push_back(t.sign * (V.same(spin, t.p, t.a, t.q, t.b) - V.same(spin, t.p, t.b, t.q, t.a)));
                for (std::size_t I : space.members[spin][k]) {
                    const std::size_t other = space.number[1 - spin][I];
                    const auto at = [&](std::size_t to) { return spin ? space.find(other, to) : space.find(to, other); };
                    const std::vector<std::size_t> rest = orbitals_in(space.strings[1 - spin][other], space.m);
                    double sum = 0;
                    for (std::size_t i = 0; i < ones_here.size(); i++) {
                        const Move& move = ones_here[i];
                        const std::size_t p = move.from_orbital, a = move.to_orbital;
                        if (const std::int64_t J = at(move.to); J >= 0) {
                            double value = alone[i];
                            for (std::size_t q : rest) value += move.sign * (spin ? V.mixed(q, q, p, a) : V.mixed(p, a, q, q));
                            sum += value * x[(std::size_t)J];
                        }
                        if (!spin) {
                            const double* row = V.lists[3].data + V.pair[p * space.m + a] * V.wide;
                            double part = 0;
                            for (const Move& second_move : down[other])
                                if (const std::int64_t J = space.find(move.to, second_move.to); J >= 0)
                                    part += second_move.sign * row[V.pair[second_move.from_orbital * space.m + second_move.to_orbital]] * x[(std::size_t)J];
                            sum += move.sign * part;
                        }
                    }
                    for (std::size_t i = 0; i < twos.size(); i++)
                        if (const std::int64_t J = at(twos[i].to); J >= 0) sum += both[i] * x[(std::size_t)J];
                    out[I] += sum;
                }
            });
        }
        return bytes_of(out);
    });
}

PyObject* run_moved(PyObject*, PyObject* args) {   // determinants, orbitals, left, right: <left| a+_p a_q |right> for each spin
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third;
        Py_ssize_t given;
        if (!PyArg_ParseTuple(args, "OnOO", &first, &given, &second, &third)) return nullptr;
        const Space space(first, (std::size_t)given);
        const Look<double> left = look(second), right = look(third);
        if (left.size != space.count || right.size != space.count) throw std::invalid_argument("the sizes don't fit");
        const std::size_t m = space.m;
        std::vector<std::vector<double>> out(2, std::vector<double>(m * m));
        for (int spin = 0; spin < 2; spin++)
            for (std::size_t k = 0; k < space.strings[spin].size(); k++) {
                check_interrupt();
                double whole = 0;
                for (std::size_t I : space.members[spin][k]) whole += left[I] * right[I];
                for (std::size_t p : orbitals_in(space.strings[spin][k], m)) out[(std::size_t)spin][p * m + p] += whole;
                for (const Move& move : space.moves(spin, k)) {                  // from the right one at k to the left one
                    double sum = 0;
                    for (std::size_t I : space.members[spin][k]) {
                        const std::size_t other = space.number[1 - spin][I];
                        const std::int64_t J = spin ? space.find(other, move.to) : space.find(move.to, other);
                        if (J >= 0) sum += left[(std::size_t)J] * right[I];
                    }
                    out[(std::size_t)spin][move.to_orbital * m + move.from_orbital] += move.sign * sum;
                }
            }
        return list_of(out, [](const std::vector<double>& x) { return bytes_of(x); });
    });
}

PyMethodDef functions[] = {
    {"determinants_diagonal", run_diagonal, METH_VARARGS, "The energy of each determinant."},
    {"determinants_times", run_times, METH_VARARGS, "The energy operator times a vector."},
    {"determinants_moved", run_moved, METH_VARARGS, "The density matrices between two vectors."},
    {nullptr, nullptr, 0, nullptr}};

}  // namespace

bool add_determinants(PyObject* module) { return add_functions(module, functions); }

}  // namespace ash
