// The zeros of zeta and the functions around them, for Python. They work at
// Num.precision; ashmath/special/zeta_zeros.py checks the arguments.

#include "python.hpp"
#include "zeros.hpp"

namespace ash {
namespace {

const Real& real_number(PyObject* o) {
    const Complex& z = number(o);
    if (!z.is_real()) throw std::invalid_argument("needs a real number");
    return z.re;
}

// f(x, w) has an error below about 10**-w. Returns it to p significant digits,
// with more digits where it is small.
template <class F>
Real significant(F f, long long p) {
    long long w = p + 3;
    Real value;
    for (int i = 0; i < 6; i++) {
        value = f(w);
        if (value.is_zero() || w + value.top() >= p + 2) break;
        w = p + 4 - value.top();
    }
    return round(std::move(value), p);
}

PyObject* run_siegelz_rs(PyObject*, PyObject* t) {
    return guard([&] {
        const Real& x = real_number(t);
        return wrap(significant([&](long long w) { return siegel_z(x, w); }, precision()));
    });
}

PyObject* run_theta_prime(PyObject*, PyObject* t) {
    return guard([&] {
        const Real& x = real_number(t);
        return wrap(significant([&](long long w) { return siegel_theta_slope(x, w); }, precision()));
    });
}

PyObject* run_gram_point(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        long long n;
        if (!PyArg_ParseTuple(args, "L", &n)) return nullptr;
        return wrap(gram_point(n, precision()));
    });
}

PyObject* run_zeta_zeros(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        double T;
        long long digits;
        if (!PyArg_ParseTuple(args, "dL", &T, &digits)) return nullptr;
        std::vector<Real> zeros = zeta_zeros(T, digits);
        return list_of(zeros, [](Real& x) { return wrap(std::move(x)); });
    });
}

PyObject* run_count(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        double T;
        if (!PyArg_ParseTuple(args, "d", &T)) return nullptr;
        return PyLong_FromLongLong(count_zeta_zeros(T));
    });
}

PyObject* run_siegelz_fast(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        double t;
        if (!PyArg_ParseTuple(args, "d", &t)) return nullptr;
        return PyFloat_FromDouble(siegel_z_fast(t));
    });
}

PyObject* run_used_rs(PyObject*, PyObject*) {
    return PyBool_FromLong(siegel_z_used_riemann_siegel());
}

PyMethodDef methods[] = {
    {"siegelz_rs", run_siegelz_rs, METH_O, "Z(t) by the Riemann-Siegel formula where it is accurate."},
    {"theta_prime", run_theta_prime, METH_O, "theta'(t) for real t."},
    {"gram_point", run_gram_point, METH_VARARGS, "(n) -> the n-th Gram point"},
    {"zeta_zeros", run_zeta_zeros, METH_VARARGS, "(T, digits) -> the zeros of zeta up to height T"},
    {"count_zeta_zeros", run_count, METH_VARARGS, "(T) -> how many zeros zeta has up to height T"},
    {"siegelz_fast", run_siegelz_fast, METH_VARARGS, "(t) -> Z(t) as a float"},
    {"siegelz_used_rs", run_used_rs, METH_NOARGS, "Did the last Z(t) use the Riemann-Siegel formula?"},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_zeros(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
