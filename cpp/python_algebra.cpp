// Functions of abstract algebra: large gcds, factoring modulo a prime, subgroups, cosets and Groebner
// bases. They expect sensible arguments; the files in ashmath/abstract_algebra check them.

#include <algorithm>
#include <cstring>

#include "gcd.hpp"
#include "groebner.hpp"
#include "groups.hpp"
#include "prime.hpp"
#include "python.hpp"

namespace ash {
namespace {

std::uint64_t word_from(PyObject* o) {
    if (!PyLong_Check(o)) wrong_type("needs a whole number");
    std::uint64_t n = PyLong_AsUnsignedLongLong(o);
    if (PyErr_Occurred()) throw PythonError();
    return n;
}

std::uint32_t place_from(PyObject* o, std::size_t below) {
    std::uint64_t n = word_from(o);
    if (n >= below) throw std::invalid_argument("a number is too large");
    return (std::uint32_t)n;
}

// The items of a list or tuple, each through read.
template <class F>
auto read_all(PyObject* o, F read) {
    Ref items(PySequence_Tuple(o));
    std::vector<decltype(read(o))> out;
    for (Py_ssize_t i = 0; i < PyTuple_Size(items.get()); i++)
        out.push_back(read(PyTuple_GetItem(items.get(), i)));
    return out;
}

List coefficients_from(PyObject* o, limb p) {
    return read_all(o, [&](PyObject* x) {
        limb c = word_from(x);
        if (c >= p) throw std::invalid_argument("the coefficients must be below p");
        return (limb)c;
    });
}

PyObject* coefficients_list(List& a) {
    return list_of(a, [](limb c) { return PyLong_FromUnsignedLongLong(c); });
}

limb prime_from(PyObject* o) {
    limb p = word_from(o);
    if (p < 2 || p >> 62 || (p != 2 && p % 2 == 0))
        throw std::invalid_argument("p must be a prime below 2**62");
    return p;
}

PyObject* run_factor(PyObject*, PyObject* args) {
    return guard([&] {
        PyObject *a, *p;
        if (!PyArg_ParseTuple(args, "OO", &a, &p)) throw PythonError();
        limb prime = prime_from(p);
        auto parts = factor_modulo(coefficients_from(a, prime), prime);
        return list_of(parts, [](std::pair<List, std::size_t>& part) {
            Ref f(coefficients_list(part.first));
            return Py_BuildValue("(On)", f.get(), (Py_ssize_t)part.second);
        });
    });
}

PyObject* run_gcd(PyObject*, PyObject* args) {
    return guard([&] {
        PyObject *a, *b, *p;
        if (!PyArg_ParseTuple(args, "OOO", &a, &b, &p)) throw PythonError();
        limb prime = prime_from(p);
        if (prime == 2) throw std::invalid_argument("p must be odd");
        List g = gcd_modulo(coefficients_from(a, prime), coefficients_from(b, prime), prime);
        return coefficients_list(g);
    });
}

std::vector<Places> columns_from(PyObject* o, std::size_t n) {
    return read_all(o, [&](PyObject* column) {
        Places c = read_all(column, [&](PyObject* x) { return place_from(x, n); });
        if (c.size() != n) throw std::invalid_argument("a column has the wrong length");
        return c;
    });
}

PyObject* run_subgroups(PyObject*, PyObject* args) {
    return guard([&] {
        Py_ssize_t size;
        PyObject *columns, *reached, *conjugations;
        if (!PyArg_ParseTuple(args, "nOOO", &size, &columns, &reached, &conjugations))
            throw PythonError();
        if (size < 1) throw std::invalid_argument("a group has at least one element");
        std::size_t n = (std::size_t)size;
        auto steps = columns_from(columns, n), moves = columns_from(conjugations, n);
        auto ways = read_all(reached, [&](PyObject* pair) {
            Places p = read_all(pair, [&](PyObject* x) { return place_from(x, n); });
            if (p.size() != 2) throw std::invalid_argument("needs pairs");
            return std::pair(p[0], p[1]);
        });
        if (ways.size() != n) throw std::invalid_argument("needs a pair for each element");
        for (std::size_t i = 1; i < n; i++)
            if (ways[i].first >= i || ways[i].second >= steps.size())
                throw std::invalid_argument("an element is reached from a later one");
        auto found = subgroup_classes(n, steps, ways, moves);
        return list_of(found, [](Bits& bits) {
            std::vector<char> bytes;
            for (std::uint64_t w : bits)
                for (int k = 0; k < 8; k++) bytes.push_back((char)(w >> (8 * k) & 0xff));
            return PyBytes_FromStringAndSize(bytes.data(), (Py_ssize_t)bytes.size());
        });
    });
}

PyObject* run_cosets(PyObject*, PyObject* args) {
    return guard([&] {
        Py_ssize_t letters, most;
        PyObject *relations, *subgroup;
        if (!PyArg_ParseTuple(args, "nOOn", &letters, &relations, &subgroup, &most))
            throw PythonError();
        if (letters < 0 || letters % 2 || letters > 2000 || most < 1)
            throw std::invalid_argument("needs an even number of letters and most >= 1");
        auto word = [&](PyObject* w) {
            return read_all(w, [&](PyObject* x) { return place_from(x, (std::size_t)letters); });
        };
        auto table = coset_table((std::size_t)letters, read_all(relations, word),
                                 read_all(subgroup, word), (std::size_t)most);
        return list_of(table, [](Places& column) {
            return list_of(column, [](std::uint32_t c) { return PyLong_FromUnsignedLong(c); });
        });
    });
}

PyObject* run_groebner(PyObject*, PyObject* args) {
    return guard([&] {
        PyObject *polynomials, *p;
        Py_ssize_t variables;
        int order;
        if (!PyArg_ParseTuple(args, "OniO", &polynomials, &variables, &order, &p))
            throw PythonError();
        if (variables < 1 || order < 0 || order - 2 > variables)
            throw std::invalid_argument("needs variables, and an order from 0 to 2 plus their number");
        // 2 is grevlex, and 2 + k the same with a first block of k variables
        const std::size_t block = order > 2 ? (std::size_t)order - 2 : 0;
        order = std::min(order, 2);
        limb prime = word_from(p);
        if (prime) prime = prime_from(p);
        auto given = read_all(polynomials, [&](PyObject* f) {
            return read_all(f, [&](PyObject* term) {
                Ref t(PySequence_Tuple(term));
                if (PyTuple_Size(t.get()) != 2) throw std::invalid_argument("needs pairs");
                Powers m = read_all(PyTuple_GetItem(t.get(), 0),
                                    [&](PyObject* x) { return place_from(x, 1u << 24); });
                if (m.size() != (std::size_t)variables)
                    throw std::invalid_argument("needs a power for each variable");
                PyObject* c = PyTuple_GetItem(t.get(), 1);
                if (!PyLong_Check(c)) wrong_type("needs whole coefficients");
                return std::pair(m, from_int(c));
            });
        });
        auto basis = groebner_basis(given, (std::size_t)variables, (Order)order, prime, block);
        return list_of(basis, [&](Terms& terms) {
            return list_of(terms, [&](std::pair<Powers, BigInt>& term) {
                Ref m(PyTuple_New((Py_ssize_t)term.first.size())), c(to_int(term.second));
                for (std::size_t i = 0; i < term.first.size(); i++)
                    PyTuple_SetItem(m.get(), (Py_ssize_t)i,
                                    check(PyLong_FromUnsignedLong(term.first[i])));
                return PyTuple_Pack(2, m.get(), c.get());
            });
        });
    });
}

// Takes and gives numbers as bytes, the lowest first and a multiple of 8 of them.
PyObject* run_gcd_bytes(PyObject*, PyObject* args) {
    return guard([&] {
        const char *a, *b;
        Py_ssize_t m, n;
        if (!PyArg_ParseTuple(args, "y#y#", &a, &m, &b, &n)) throw PythonError();
        if (m % 8 || n % 8) throw std::invalid_argument("needs a multiple of 8 bytes");
        auto words = [](const char* data, Py_ssize_t size) {
            std::vector<std::uint64_t> w((std::size_t)size / 8);
            if (size) std::memcpy(w.data(), data, (std::size_t)size);
            return w;
        };
        auto g = gcd_words(words(a, m), words(b, n));
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(g.data()),
                                         (Py_ssize_t)(8 * g.size()));
    });
}

PyMethodDef methods[] = {
    {"gcd_bytes", run_gcd_bytes, METH_VARARGS, "The gcd of two numbers given as bytes."},
    {"factor_mod_p", run_factor, METH_VARARGS,
     "[(irreducible factor, how often), ...] of a polynomial modulo a prime p < 2**62."},
    {"gcd_mod_p", run_gcd, METH_VARARGS, "The gcd of two polynomials modulo an odd prime."},
    {"subgroup_classes", run_subgroups, METH_VARARGS,
     "One subgroup from each class of conjugate ones, as bytes with a bit for each element."},
    {"coset_table", run_cosets, METH_VARARGS, "Where each letter takes each coset."},
    {"groebner_basis", run_groebner, METH_VARARGS,
     "The reduced Groebner basis over the fractions (p = 0) or modulo a prime."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_algebra(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
