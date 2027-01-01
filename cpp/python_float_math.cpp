// ashmath's own sqrt, exp, sin, ... for ordinary floats, for ashmath/core/float_functions.py.
// They raise the errors that Python's users expect: ValueError where there is no answer, OverflowError if it is too large.

#include <vector>

#include "float_math.hpp"
#include "python.hpp"

namespace ash {
namespace {

double value(PyObject* o) {
    double x = PyFloat_AsDouble(o);
    if (x == -1 && PyErr_Occurred()) throw PythonError();
    return x;
}

PyObject* answer(double y, bool usual) {   // usual: are all arguments finite?
    if (usual && !flt::is_finite(y)) {
        if (flt::is_nan(y)) throw std::invalid_argument("there is no real answer here");
        throw std::length_error("the answer is too large for a float");
    }
    return PyFloat_FromDouble(y);
}

template <double (*F)(double)>
PyObject* one(PyObject*, PyObject* o) {
    return guard([&] {
        double x = value(o), y = F(x);
        // sin(infinity) has no answer either, while exp(infinity) has
        return answer(y, flt::is_finite(x) || (flt::is_nan(y) && !flt::is_nan(x)));
    });
}

template <double (*F)(double, double)>
PyObject* two(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        double x, y;
        if (!PyArg_ParseTuple(args, "dd", &x, &y)) return nullptr;
        return answer(F(x, y), flt::is_finite(x) && flt::is_finite(y));
    });
}

double ln(double x) {
    if (x == 0) throw std::invalid_argument("0 has no logarithm");
    return flt::log(x);
}
double ln1p(double x) {
    if (x == -1) throw std::invalid_argument("0 has no logarithm");
    return flt::log1p(x);
}
double binary_log(double x) {
    if (x == 0) throw std::invalid_argument("0 has no logarithm");
    return flt::log2(x);
}
double decimal_log(double x) {
    if (x == 0) throw std::invalid_argument("0 has no logarithm");
    return flt::log10(x);
}
double gamma_function(double x) {
    if (x == 0) throw std::invalid_argument("gamma is infinite here");
    return flt::gamma(x);
}
double ln_gamma(double x) {
    if (x <= 0 && flt::floor(x) == x) throw std::invalid_argument("gamma is infinite here");
    return flt::lgamma(x);
}
double inverse_tanh(double x) { return x == 1 || x == -1 ? flt::NAN_ : flt::atanh(x); }
double root(double x) { return flt::sqrt(x); }
double power(double x, double y) {
    if (x == 0 && y < 0) throw std::invalid_argument("0 has no negative power");
    return flt::pow(x, y);
}

PyObject* is_finite(PyObject*, PyObject* o) {
    return guard([&] { return PyBool_FromLong(flt::is_finite(value(o))); });
}

double length(const std::vector<double>& parts) {
    double most = 0, sum = 0, rest = 0;
    for (double x : parts) {
        x = flt::fabs(x);
        if (x == flt::INF) return x;
        if (!(x <= most)) most = x;
    }
    if (most == 0 || flt::is_nan(most)) return most;
    int e;
    flt::split_power(most, e);
    double unit = flt::scaled(1, -e);
    for (double x : parts) {
        flt::Two p = flt::times(x * unit, x * unit), s = flt::sum(sum, p.hi);
        sum = s.hi;
        rest += s.lo + p.lo;
    }
    double h = flt::sqrt(sum);
    flt::Two c = flt::times(h, h);
    return flt::scaled(h + ((sum - c.hi) - c.lo + rest) / (2 * h), e);
}

PyObject* run_hypot(PyObject*, PyObject* args) {   // of any number of floats
    return guard([&] {
        Py_ssize_t n = PyTuple_Size(args);
        if (n == 2) {
            double x = value(PyTuple_GetItem(args, 0)), y = value(PyTuple_GetItem(args, 1));
            return answer(flt::hypot(x, y), flt::is_finite(x) && flt::is_finite(y));
        }
        std::vector<double> parts = doubles(args);
        bool usual = true;
        for (double x : parts) usual = usual && flt::is_finite(x);
        return answer(length(parts), usual);
    });
}

PyObject* run_distance(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
        std::vector<double> p = doubles(a), q = doubles(b);
        if (p.size() != q.size()) throw std::invalid_argument("both places need the same number of coordinates");
        for (std::size_t i = 0; i < p.size(); i++) p[i] -= q[i];
        return PyFloat_FromDouble(p.size() == 2 ? flt::hypot(p[0], p[1]) : length(p));
    });
}

// The sum of all, rounded only once at the end (J. R. Shewchuk, 1997).
PyObject* run_sum(PyObject*, PyObject* list) {
    return guard([&] {
        Ref items(PyObject_GetIter(list));
        std::vector<double> parts;
        double special = 0;
        bool usual = true;
        while (PyObject* o = PyIter_Next(items.get())) {
            Ref item(o);
            double x = value(o);
            if (!flt::is_finite(x)) {
                usual = false;
                special += x;
                continue;
            }
            std::size_t used = 0;
            for (double y : parts) {
                flt::Two s = flt::sum(x, y);
                if (!flt::is_finite(s.hi)) throw std::length_error("the sum is too large for a float");
                if (s.lo != 0) parts[used++] = s.lo;
                x = s.hi;
            }
            parts.resize(used);
            parts.push_back(x);
        }
        if (PyErr_Occurred()) throw PythonError();
        if (!usual) {
            if (flt::is_nan(special)) throw std::invalid_argument("infinity minus infinity has no value");
            return PyFloat_FromDouble(special);
        }
        if (parts.empty()) return PyFloat_FromDouble(0);
        std::size_t n = parts.size();
        double high = parts[--n], low = 0;
        while (n > 0) {
            double x = high, y = parts[--n];
            high = x + y;
            low = y - (high - x);
            if (low != 0) break;
        }
        // exactly between two floats: the rest says which one is closer
        if (n > 0 && ((low < 0 && parts[n - 1] < 0) || (low > 0 && parts[n - 1] > 0))) {
            double y = low * 2, x = high + y;
            if (y == x - high) high = x;
        }
        return PyFloat_FromDouble(high);
    });
}

// ---- complex numbers ----

template <flt::C (*F)(flt::C)>
PyObject* complex_one(PyObject*, PyObject* o) {
    return guard([&] {
        flt::C z(PyComplex_RealAsDouble(o), PyComplex_ImagAsDouble(o));
        if (PyErr_Occurred()) throw PythonError();
        flt::C w = F(z);
        if (flt::is_finite(z.real()) && flt::is_finite(z.imag())) {
            if (flt::is_nan(w.real()) || flt::is_nan(w.imag())) throw std::invalid_argument("there is no answer here");
            if (!flt::is_finite(w.real()) || !flt::is_finite(w.imag()))
                throw std::length_error("the answer is too large for floats");
        }
        return PyComplex_FromDoubles(w.real(), w.imag());
    });
}
flt::C complex_ln(flt::C z) {
    if (z == flt::C(0)) throw std::invalid_argument("0 has no logarithm");
    return flt::log(z);
}
flt::C complex_inverse_tanh(flt::C z) {
    if (z == flt::C(1) || z == flt::C(-1)) throw std::invalid_argument("atanh is infinite here");
    return flt::atanh(z);
}
flt::C complex_inverse_tan(flt::C z) {
    if (z == flt::C(0, 1) || z == flt::C(0, -1)) throw std::invalid_argument("atan is infinite here");
    return flt::atan(z);
}
PyObject* complex_angle(PyObject*, PyObject* o) {
    return guard([&] {
        flt::C z(PyComplex_RealAsDouble(o), PyComplex_ImagAsDouble(o));
        if (PyErr_Occurred()) throw PythonError();
        return PyFloat_FromDouble(flt::arg(z));
    });
}

PyMethodDef methods[] = {
    {"float_sqrt", one<root>, METH_O, nullptr},
    {"float_exp", one<flt::exp>, METH_O, nullptr},
    {"float_expm1", one<flt::expm1>, METH_O, nullptr},
    {"float_log", one<ln>, METH_O, nullptr},
    {"float_log1p", one<ln1p>, METH_O, nullptr},
    {"float_log2", one<binary_log>, METH_O, nullptr},
    {"float_log10", one<decimal_log>, METH_O, nullptr},
    {"float_sin", one<flt::sin>, METH_O, nullptr},
    {"float_cos", one<flt::cos>, METH_O, nullptr},
    {"float_tan", one<flt::tan>, METH_O, nullptr},
    {"float_asin", one<flt::asin>, METH_O, nullptr},
    {"float_acos", one<flt::acos>, METH_O, nullptr},
    {"float_atan", one<flt::atan>, METH_O, nullptr},
    {"float_sinh", one<flt::sinh>, METH_O, nullptr},
    {"float_cosh", one<flt::cosh>, METH_O, nullptr},
    {"float_tanh", one<flt::tanh>, METH_O, nullptr},
    {"float_asinh", one<flt::asinh>, METH_O, nullptr},
    {"float_acosh", one<flt::acosh>, METH_O, nullptr},
    {"float_atanh", one<inverse_tanh>, METH_O, nullptr},
    {"float_cbrt", one<flt::cbrt>, METH_O, nullptr},
    {"float_erf", one<flt::erf>, METH_O, nullptr},
    {"float_erfc", one<flt::erfc>, METH_O, nullptr},
    {"float_gamma", one<gamma_function>, METH_O, nullptr},
    {"float_lgamma", one<ln_gamma>, METH_O, nullptr},
    {"float_isfinite", is_finite, METH_O, nullptr},
    {"float_atan2", two<flt::atan2>, METH_VARARGS, nullptr},
    {"float_pow", two<power>, METH_VARARGS, nullptr},
    {"float_hypot", run_hypot, METH_VARARGS, nullptr},
    {"float_dist", run_distance, METH_VARARGS, nullptr},
    {"float_fsum", run_sum, METH_O, nullptr},
    {"complex_exp", complex_one<flt::exp>, METH_O, nullptr},
    {"complex_log", complex_one<complex_ln>, METH_O, nullptr},
    {"complex_sqrt", complex_one<flt::sqrt>, METH_O, nullptr},
    {"complex_sin", complex_one<flt::sin>, METH_O, nullptr},
    {"complex_cos", complex_one<flt::cos>, METH_O, nullptr},
    {"complex_tan", complex_one<flt::tan>, METH_O, nullptr},
    {"complex_asin", complex_one<flt::asin>, METH_O, nullptr},
    {"complex_acos", complex_one<flt::acos>, METH_O, nullptr},
    {"complex_atan", complex_one<complex_inverse_tan>, METH_O, nullptr},
    {"complex_sinh", complex_one<flt::sinh>, METH_O, nullptr},
    {"complex_cosh", complex_one<flt::cosh>, METH_O, nullptr},
    {"complex_tanh", complex_one<flt::tanh>, METH_O, nullptr},
    {"complex_asinh", complex_one<flt::asinh>, METH_O, nullptr},
    {"complex_acosh", complex_one<flt::acosh>, METH_O, nullptr},
    {"complex_atanh", complex_one<complex_inverse_tanh>, METH_O, nullptr},
    {"complex_phase", complex_angle, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_float_math(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
