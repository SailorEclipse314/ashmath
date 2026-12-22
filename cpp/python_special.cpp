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

PyMethodDef methods[] = {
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
