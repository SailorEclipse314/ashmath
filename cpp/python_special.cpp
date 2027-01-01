// The special function parts for Python. They work at Num.precision.

#include "python.hpp"
#include "special.hpp"

namespace ash {
namespace {

List list_from(PyObject* o) {
    Ref all(PySequence_Tuple(o));
    List r;
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++)
        r.push_back(number(PyTuple_GetItem(all.get(), i)));
    return r;
}

PyObject* pair(Ref&& a, Ref&& b) { return PyTuple_Pack(2, a.get(), b.get()); }

PyObject* pack(Sum&& sum) {
    Ref value(wrap(std::move(sum.value)));
    return pair(std::move(value), Ref(wrap(std::move(sum.size))));
}

template <Complex (*F)(const Complex&, long long)>
PyObject* one(PyObject*, PyObject* z) {
    return guard([&] {
        if (number(z).re.sign() <= 0) throw std::invalid_argument("needs Re z > 0");
        return wrap(F(number(z), precision()));
    });
}

PyObject* run_hypergeometric(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b, *z;
        long long limit;
        if (!PyArg_ParseTuple(args, "OOOL", &a, &b, &z, &limit)) return nullptr;
        return pack(hypergeometric(list_from(a), list_from(b), number(z), limit, precision()));
    });
}

PyObject* run_add(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b, *z, *total, *term;
        long long first, last;
        if (!PyArg_ParseTuple(args, "OOOLLOO", &a, &b, &z, &first, &last, &total, &term))
            return nullptr;
        Complex sum = number(total), next = number(term);
        add_hypergeometric(list_from(a), list_from(b), number(z), first, last, sum, next,
                           precision());
        Ref value(wrap(std::move(sum)));
        return pair(std::move(value), Ref(wrap(std::move(next))));
    });
}

PyObject* run_zeta(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *s, *a;
        if (!PyArg_ParseTuple(args, "OO", &s, &a)) return nullptr;
        return pack(zeta(number(s), number(a), precision()));
    });
}

PyObject* run_gamma_fraction(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *s, *x;
        if (!PyArg_ParseTuple(args, "OO", &s, &x)) return nullptr;
        return wrap(gamma_fraction(number(s), number(x), precision()));
    });
}

PyObject* run_beta_fraction(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b, *x;
        if (!PyArg_ParseTuple(args, "OOO", &a, &b, &x)) return nullptr;
        return wrap(beta_fraction(number(a), number(b), number(x), precision()));
    });
}

PyObject* run_lerch(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *z, *s, *a;
        if (!PyArg_ParseTuple(args, "OOO", &z, &s, &a)) return nullptr;
        return pack(lerch(number(z), number(s), number(a), precision()));
    });
}

PyObject* run_tangent_numbers(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        Py_ssize_t n;
        if (!PyArg_ParseTuple(args, "n", &n)) return nullptr;
        if (n < 0) throw std::invalid_argument("n must be 0 or more");
        auto numbers = tangent_numbers((std::size_t)n);
        return list_of(numbers, [](BigInt& t) { return to_int(t); });
    });
}

const Real& real(PyObject* x) {
    if (!number(x).is_real()) throw std::invalid_argument("needs a real number");
    return number(x).re;
}

PyObject* run_polygamma(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        int m;
        PyObject* z;
        if (!PyArg_ParseTuple(args, "iO", &m, &z)) return nullptr;
        if (m < 0 || real(z).sign() <= 0) throw std::invalid_argument("needs m >= 0 and z > 0");
        return wrap({polygamma(m, real(z), precision()), Real()});
    });
}

PyObject* run_agm(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
        if (real(a).sign() <= 0 || real(b).sign() <= 0) throw std::invalid_argument("needs a, b > 0");
        return wrap({fast_agm(real(a), real(b), precision()), Real()});
    });
}

PyObject* run_elliptic(PyObject*, PyObject* m) {
    return guard([&]() -> PyObject* {
        if (compare(real(m), 1) >= 0) throw std::invalid_argument("needs m < 1");
        auto [K, E] = elliptic_K_and_E(real(m), precision());
        Ref first(wrap({std::move(K), Real()}));
        return pair(std::move(first), Ref(wrap({std::move(E), Real()})));
    });
}

PyObject* run_bessel_second(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        long long order;
        PyObject* z;
        int modified;
        if (!PyArg_ParseTuple(args, "LOp", &order, &z, &modified)) return nullptr;
        if (order < 0 || real(z).sign() <= 0) throw std::invalid_argument("needs order >= 0 and z > 0");
        return wrap({bessel_second(order, real(z), modified, precision()), Real()});
    });
}

std::vector<Real> reals_from(PyObject* o) {
    std::vector<Real> r;
    for (Complex& z : list_from(o)) r.push_back(std::move(z.re));
    return r;
}

PyObject* run_exercise(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *pieces, *rule, *times, *numbers;
        if (!PyArg_ParseTuple(args, "O!O!O!O", &PyTuple_Type, &pieces, &PyTuple_Type, &rule, &PyTuple_Type, &times,
                              &numbers))
            return nullptr;
        ExerciseSums s;
        for (Py_ssize_t i = 0; i < PyTuple_Size(pieces); i++) s.pieces.push_back(reals_from(PyTuple_GetItem(pieces, i)));
        if (PyTuple_Size(rule) != 5 || PyTuple_Size(times) != 3) throw std::invalid_argument("needs 5 and 3 lists");
        std::vector<Real>* parts[] = {&s.ends, &s.y, &s.weights, &s.logs, &s.roots, &s.log_times, &s.root_times, &s.a};
        for (int i = 0; i < 8; i++)
            *parts[i] = reals_from(i < 5 ? PyTuple_GetItem(rule, i) : PyTuple_GetItem(times, i - 5));
        std::vector<Real> more = reals_from(numbers);
        std::size_t n = s.y.size(), m = s.a.size();
        if (more.size() != 5 || s.pieces.empty() || s.ends.size() != s.pieces.size() + 1 || s.weights.size() != n ||
            s.logs.size() != n || s.roots.size() != n || s.log_times.size() != m || s.root_times.size() != m)
            throw std::invalid_argument("the lists don't fit together");
        Real* out[] = {&s.volatility, &s.drift, &s.dividend, &s.fixed, &s.above};
        for (int i = 0; i < 5; i++) *out[i] = more[i];
        auto sums = exercise_sums(s, precision());
        return list_of(sums, [](std::pair<Real, Real>& x) {
            Ref first(wrap({std::move(x.first), Real()}));
            return pair(std::move(first), Ref(wrap({std::move(x.second), Real()})));
        });
    });
}

std::vector<double> floats_from(PyObject* o) {
    Ref all(PySequence_Tuple(o));
    std::vector<double> r;
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
        r.push_back(PyFloat_AsDouble(PyTuple_GetItem(all.get(), i)));
        if (r.back() == -1 && PyErr_Occurred()) throw PythonError();
    }
    return r;
}

PyObject* run_exercise_slopes(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *pieces, *rule, *places, *numbers;
        if (!PyArg_ParseTuple(args, "O!O!OO", &PyTuple_Type, &pieces, &PyTuple_Type, &rule, &places, &numbers))
            return nullptr;
        ExerciseSlopes e;
        for (Py_ssize_t i = 0; i < PyTuple_Size(pieces); i++)
            e.pieces.push_back(floats_from(PyTuple_GetItem(pieces, i)));
        if (PyTuple_Size(rule) != 5) throw std::invalid_argument("needs 5 lists");
        std::vector<double>* parts[] = {&e.ends, &e.y, &e.weights, &e.logs, &e.roots};
        for (int i = 0; i < 5; i++) *parts[i] = floats_from(PyTuple_GetItem(rule, i));
        e.places = floats_from(places);
        std::vector<double> more = floats_from(numbers);
        std::size_t n = e.y.size();
        if (more.size() != 7 || e.pieces.empty() || e.ends.size() != e.pieces.size() + 1 || e.weights.size() != n ||
            e.logs.size() != n || e.roots.size() != n)
            throw std::invalid_argument("the lists don't fit together");
        for (const auto& piece : e.pieces)
            if (piece.empty()) throw std::invalid_argument("needs factors");
        double* out[] = {&e.volatility, &e.drift, &e.dividend, &e.fixed, &e.above, &e.gap, &e.log_time};
        for (int i = 0; i < 7; i++) *out[i] = more[i];
        std::vector<double> rows = exercise_slopes(e);
        return list_of(rows, [](double x) { return PyFloat_FromDouble(x); });
    });
}

PyObject* run_chebyshev(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *c, *at;
        if (!PyArg_ParseTuple(args, "OO", &c, &at)) return nullptr;
        std::vector<Real> factors = reals_from(c), places = reals_from(at);
        if (factors.empty()) throw std::invalid_argument("needs a factor");
        auto sums = chebyshev_sums(factors, places, precision());
        return list_of(sums, [](Real& x) { return wrap({std::move(x), Real()}); });
    });
}

PyMethodDef methods[] = {
    {"exercise_slopes", run_exercise_slopes, METH_VARARGS, "The slopes of that equation, with floats."},
    {"exercise_sums", run_exercise, METH_VARARGS, "The integrals of ashmath/stochastic_calculus/early_exercise.py."},
    {"chebyshev_sums", run_chebyshev, METH_VARARGS, "(factors, places) -> the sums, for real numbers"},
    {"polygamma", run_polygamma, METH_VARARGS, "(m, z) for real z > 0"},
    {"agm", run_agm, METH_VARARGS, "(a, b) for real a, b > 0"},
    {"elliptic_K_and_E", run_elliptic, METH_O, "K(m) and E(m) for real m < 1."},
    {"bessel_second", run_bessel_second, METH_VARARGS,
     "(order, z, modified) -> Y or K of a whole order, for real z > 0"},
    {"tangent_numbers", run_tangent_numbers, METH_VARARGS, "The first n tangent numbers."},
    {"gamma", one<gamma>, METH_O, "Gamma(z) for Re z > 0."},
    {"log_gamma", one<log_gamma>, METH_O, "log Gamma(z) for Re z > 0."},
    {"hypergeometric", run_hypergeometric, METH_VARARGS,
     "(a, b, z, limit) -> (sum, size of the biggest term)"},
    {"add_hypergeometric", run_add, METH_VARARGS,
     "(a, b, z, first, last, total, term) -> (total, next term)"},
    {"gamma_fraction", run_gamma_fraction, METH_VARARGS, "(s, x)"},
    {"beta_fraction", run_beta_fraction, METH_VARARGS, "(a, b, x)"},
    {"zeta", run_zeta, METH_VARARGS, "(s, a) -> (value, size of the terms)"},
    {"lerch", run_lerch, METH_VARARGS, "(z, s, a) -> (sum, size of the biggest term)"},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_special(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
