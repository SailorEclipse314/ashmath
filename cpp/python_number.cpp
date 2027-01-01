// The Python type Number: the arithmetic and functions behind ashmath's Num.
//
// ashmath/core/number.py holds the same class in Python, which is used when
// this one isn't built. The two must behave the same.

#include "functions.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    Complex value;
};

PyTypeObject* number_type = nullptr;
PyObject* num_class = nullptr;        // Num, which is what every result is
PyObject* precision_name = nullptr;   // "precision"

}  // namespace

bool is_number(PyObject* o) {
    return reinterpret_cast<PyObject*>(Py_TYPE(o)) == num_class ||
           PyType_IsSubtype(Py_TYPE(o), number_type);
}
const Complex& number_value(PyObject* o) { return reinterpret_cast<Object*>(o)->value; }

const Complex& number(PyObject* o) {
    if (!o || !is_number(o)) wrong_type("needs a Num");
    return number_value(o);
}

PyObject* wrap(Complex&& z) {
    PyObject* o = check(PyType_GenericAlloc(reinterpret_cast<PyTypeObject*>(num_class), 0));
    new (&reinterpret_cast<Object*>(o)->value) Complex(std::move(z));
    return o;
}
PyObject* wrap(Real&& x) { return wrap(Complex{std::move(x), Real()}); }

long long precision() {   // Num.precision
    Ref value(PyObject_GetAttr(num_class, precision_name));
    int overflow = 0;
    long long p = PyLong_Check(value.get()) ? PyLong_AsLongLongAndOverflow(value.get(), &overflow)
                                            : 0;
    if (overflow < 0 || (!overflow && p < 1))
        throw std::invalid_argument("Num.precision must be a whole number, 1 or more");
    constexpr long long MOST = 1ll << 50;
    return overflow || p > MOST ? MOST : p;
}

// ---------------------------------------------------------------------------
// Converting to and from pairs (m, e) of ints, meaning m * 10**e
// ---------------------------------------------------------------------------

Real from_pair(PyObject* pair) {
    PyObject *m, *e;
    if (!PyTuple_Check(pair) || PyTuple_Size(pair) != 2 ||
        !PyLong_Check(m = PyTuple_GetItem(pair, 0)) || !PyLong_Check(e = PyTuple_GetItem(pair, 1))) {
        PyErr_SetString(PyExc_TypeError, "needs a pair of ints");
        throw PythonError();
    }
    return Real::from_decimal(from_int(m), from_int(e));
}

PyObject* to_pair(const Real& x) {
    auto [m, e] = x.decimal();
    Ref first(to_int(m)), second(to_int(e));
    return check(PyTuple_Pack(2, first.get(), second.get()));
}

namespace {

PyObject* make(PyObject*, PyObject* parts) {   // Num._make(((m, e), (m, e)))
    return guard([&] {
        if (!PyTuple_Check(parts) || PyTuple_Size(parts) != 2) {
            PyErr_SetString(PyExc_TypeError, "needs a pair of parts");
            throw PythonError();
        }
        return wrap(Complex{from_pair(PyTuple_GetItem(parts, 0)),
                            from_pair(PyTuple_GetItem(parts, 1))});
    });
}

PyObject* get_re(PyObject* self, void*) {
    return guard([&] { return to_pair(number_value(self).re); });
}
PyObject* get_im(PyObject* self, void*) {
    return guard([&] { return to_pair(number_value(self).im); });
}
PyObject* get_z(PyObject* self, void*) {
    return guard([&] {
        Ref re(to_pair(number_value(self).re)), im(to_pair(number_value(self).im));
        return PyTuple_Pack(2, re.get(), im.get());
    });
}

// For printing: (is it negative, digits, e) for each part.
PyObject* digit_parts(PyObject* self, PyObject*) {
    return guard([&] {
        auto part = [](const Real& x) {
            auto [m, e] = x.decimal();
            std::string s = m.abs().str();
            Ref power(to_int(e));
            return Ref(Py_BuildValue("(Os#O)", x.is_negative() ? Py_True : Py_False, s.data(),
                                     (Py_ssize_t)s.size(), power.get()));
        };
        Ref re = part(number_value(self).re), im = part(number_value(self).im);
        return PyTuple_Pack(2, re.get(), im.get());
    });
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

// One side of an operator as a Complex. Holds nothing if it isn't a number.
class Operand {
public:
    explicit Operand(PyObject* o) {
        if (is_number(o)) {
            value_ = &number_value(o);
        } else if (PyLong_Check(o)) {
            own_.re = Real(from_int(o), 0);
            value_ = &own_;
        } else if (PyFloat_Check(o) || PyComplex_Check(o) || PyObject_HasAttrString(o, "limit_denominator")) {   // or a Fraction
            Ref num(PyObject_CallMethod(num_class, "_other", "O", o));
            if (num.get() == Py_None) return;   // inf or nan
            own_ = number_value(num.get());
            value_ = &own_;
        }
    }
    Operand(const Operand&) = delete;
    Operand& operator=(const Operand&) = delete;
    explicit operator bool() const { return value_ != nullptr; }
    const Complex& operator*() const { return *value_; }

private:
    Complex own_;
    const Complex* value_ = nullptr;
};

template <class F>
PyObject* binary(PyObject* a, PyObject* b, F f) {
    return guard([&]() -> PyObject* {
        Operand x(a);
        if (!x) return not_implemented();
        Operand y(b);
        return y ? f(*x, *y) : not_implemented();
    });
}

// The precision is only looked up when it matters.
Real sum(const Real& x, const Real& y) {
    return add(x, y, adds_exactly(x, y) ? EXACT : precision());
}

PyObject* add_numbers(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Complex& z, const Complex& w) {
        return wrap(Complex{sum(z.re, w.re), sum(z.im, w.im)});
    });
}

PyObject* subtract(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Complex& z, const Complex& w) {
        return wrap(Complex{sum(z.re, -w.re), sum(z.im, -w.im)});
    });
}

PyObject* multiply_numbers(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Complex& z, const Complex& w) {
        return wrap(multiply(z, w, multiplies_exactly(z, w) ? EXACT : precision()));
    });
}

PyObject* true_divide(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Complex& z, const Complex& w) {
        return wrap(divide(z, w, precision()));
    });
}

std::pair<Real, Real> whole_divide(const Complex& z, const Complex& w) {
    if (!z.is_real() || !w.is_real()) {
        PyErr_SetString(PyExc_TypeError, "// and % only work on real numbers");
        throw PythonError();
    }
    return divmod(z.re, w.re);
}

PyObject* floor_divide(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Complex& z, const Complex& w) {
        return wrap(whole_divide(z, w).first);
    });
}
PyObject* remainder(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Complex& z, const Complex& w) {
        return wrap(whole_divide(z, w).second);
    });
}
PyObject* divmod_numbers(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Complex& z, const Complex& w) {
        auto qr = whole_divide(z, w);
        Ref q(wrap(std::move(qr.first))), r(wrap(std::move(qr.second)));
        return PyTuple_Pack(2, q.get(), r.get());
    });
}

PyObject* power_numbers(PyObject* a, PyObject* b, PyObject* modulus) {
    if (modulus != Py_None) return not_implemented();
    return binary(a, b, [](const Complex& z, const Complex& w) {
        return wrap(power(z, w, precision()));
    });
}

PyObject* negative(PyObject* self) {
    return guard([&] { return wrap(Complex{-number_value(self).re, -number_value(self).im}); });
}
PyObject* positive(PyObject* self) {
    Py_INCREF(self);
    return self;
}
PyObject* absolute(PyObject* self) {
    return guard([&] {
        const Complex& z = number_value(self);
        return wrap(z.is_real() ? z.re.abs() : abs(z, precision()));
    });
}
int nonzero(PyObject* self) { return !number_value(self).is_zero(); }

PyObject* compare_numbers(PyObject* a, PyObject* b, int op) {
    return binary(a, b, [op](const Complex& z, const Complex& w) {
        if (op == Py_EQ || op == Py_NE)
            return PyBool_FromLong((equal(z.re, w.re) && equal(z.im, w.im)) == (op == Py_EQ));
        if (!z.is_real() || !w.is_real()) {
            PyErr_SetString(PyExc_TypeError,
                            "complex numbers have no order; compare abs() instead");
            throw PythonError();
        }
        int c = compare(z.re, w.re);
        return PyBool_FromLong(op == Py_LT   ? c < 0
                               : op == Py_LE ? c <= 0
                               : op == Py_GT ? c > 0
                                             : c >= 0);
    });
}

Py_hash_t hash(PyObject* self) {   // equal to the hash of the same int, float or complex
    return guard([&]() -> Py_hash_t {
        const Complex& z = number_value(self);
        if (z.is_real() && z.re.is_whole() && z.re.top() <= MAX_EXACT) {
            Py_hash_t h = (Py_hash_t)z.re.whole().hash_magnitude();
            if (z.re.is_negative()) h = -h;
            return h == -1 ? -2 : h;
        }
        Ref other(PyObject_CallMethod(self, z.is_real() ? "__float__" : "__complex__", nullptr));
        return PyObject_Hash(other.get());
    }, (Py_hash_t)-1);
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

PyObject* get_real(PyObject* self, void*) {
    return guard([&] { return wrap(Real(number_value(self).re)); });
}
PyObject* get_imag(PyObject* self, void*) {
    return guard([&] { return wrap(Real(number_value(self).im)); });
}
PyObject* is_real(PyObject* self, PyObject*) {
    return PyBool_FromLong(number_value(self).is_real());
}
PyObject* is_integer(PyObject* self, PyObject*) {
    return PyBool_FromLong(number_value(self).is_real() && number_value(self).re.is_whole());
}
PyObject* conjugate(PyObject* self, PyObject*) {
    return guard([&] { return wrap(Complex{number_value(self).re, -number_value(self).im}); });
}
PyObject* times_i(PyObject* self, PyObject*) {
    return guard([&] { return wrap(Complex{-number_value(self).im, number_value(self).re}); });
}
PyObject* over_i(PyObject* self, PyObject*) {
    return guard([&] { return wrap(Complex{number_value(self).im, -number_value(self).re}); });
}
// A method without arguments, from a function of a number and a precision.
template <Complex (*F)(const Complex&, long long)>
PyObject* method(PyObject* self, PyObject*) {
    return guard([&] { return wrap(F(number_value(self), precision())); });
}

PyObject* logarithm(PyObject* self, PyObject* args, PyObject* keywords) {
    return guard([&]() -> PyObject* {
        static const char* names[] = {"base", nullptr};
        PyObject* o = nullptr;
        if (!PyArg_ParseTupleAndKeywords(args, keywords, "|O:log", const_cast<char**>(names), &o))
            return nullptr;
        if (!o) return wrap(log(number_value(self), {10, Real()}, precision()));
        Operand base(o);
        if (base) return wrap(log(number_value(self), *base, precision()));
        PyErr_SetString(PyExc_TypeError, "base must be a number");
        return nullptr;
    });
}

PyObject* nth_root(PyObject* self, PyObject* o) {
    return guard([&] {
        BigInt n = PyLong_Check(o) ? from_int(o) : BigInt();
        if (n.is_zero() || n.is_negative())
            throw std::invalid_argument("n must be a whole number, 1 or more");
        return wrap(root(number_value(self), n, precision()));
    });
}

PyObject* get_pi(PyObject*, PyObject*) {
    return guard([&] { return wrap(pi(precision())); });
}

// Num(x) for a Num or an int. Num._create does the rest.
PyObject* create(PyTypeObject* type, PyObject* args, PyObject* keywords) {
    return guard([&]() -> PyObject* {
        if (num_class && PyTuple_Size(args) == 1 && !(keywords && PyDict_Size(keywords))) {
            PyObject* o = PyTuple_GetItem(args, 0);
            if (reinterpret_cast<PyObject*>(Py_TYPE(o)) == num_class) return positive(o);
            if (PyLong_Check(o)) return wrap(Real(from_int(o), 0));
        }
        Ref f(PyObject_GetAttrString(reinterpret_cast<PyObject*>(type), "_create"));
        return PyObject_Call(f.get(), args, keywords);
    });
}

void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    reinterpret_cast<Object*>(self)->value.~Complex();
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

// Number._results_are(Num): which class to use for results.
PyObject* results_are(PyObject*, PyObject* type) {
    if (!PyType_Check(type) ||
        !PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(type), number_type)) {
        PyErr_SetString(PyExc_TypeError, "needs a subclass of Number");
        return nullptr;
    }
    Py_INCREF(type);
    Py_XDECREF(num_class);
    num_class = type;
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"_results_are", results_are, METH_O | METH_STATIC, nullptr},
    {"_make", make, METH_O | METH_STATIC, nullptr},
    {"_digit_parts", digit_parts, METH_NOARGS, nullptr},
    {"_times_i", times_i, METH_NOARGS, "self * i, done exactly (no rounding)."},
    {"_over_i", over_i, METH_NOARGS, "self / i, done exactly."},
    {"is_real", is_real, METH_NOARGS, "Is the imaginary part 0?"},
    {"is_integer", is_integer, METH_NOARGS, "Is this a real whole number?"},
    {"conjugate", conjugate, METH_NOARGS, "The number with its imaginary part negated."},
    {"sqrt", method<sqrt>, METH_NOARGS, "The principal square root."},
    {"exp", method<exp>, METH_NOARGS, "e to this power."},
    {"ln", method<ln>, METH_NOARGS, "The natural log."},
    {"sin", method<sin>, METH_NOARGS, "The sine, in radians."},
    {"cos", method<cos>, METH_NOARGS, "The cosine, in radians."},
    {"tan", method<tan>, METH_NOARGS, "The tangent, in radians."},
    {"sinh", method<sinh>, METH_NOARGS, "The hyperbolic sine."},
    {"cosh", method<cosh>, METH_NOARGS, "The hyperbolic cosine."},
    {"tanh", method<tanh>, METH_NOARGS, "The hyperbolic tangent."},
    {"asin", method<asin>, METH_NOARGS, "The inverse sine."},
    {"acos", method<acos>, METH_NOARGS, "The inverse cosine."},
    {"atan", method<atan>, METH_NOARGS, "The inverse tangent."},
    {"asinh", method<asinh>, METH_NOARGS, "The inverse hyperbolic sine."},
    {"acosh", method<acosh>, METH_NOARGS, "The inverse hyperbolic cosine."},
    {"atanh", method<atanh>, METH_NOARGS, "The inverse hyperbolic tangent."},
    {"arg", method<arg>, METH_NOARGS, "Angle in radians, from -pi to pi."},
    {"log", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(logarithm)),
     METH_VARARGS | METH_KEYWORDS, "The log in any base, 10 if left out."},
    {"root", nth_root, METH_O, "The principal n-th root, e.g. Num(8).root(3) is 2."},
    {"pi", get_pi, METH_NOARGS | METH_STATIC, "Pi to the current precision."},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef properties[] = {
    {"real", get_real, nullptr, "The real part.", nullptr},
    {"imag", get_imag, nullptr, "The imaginary part.", nullptr},
    {"_re", get_re, nullptr, nullptr, nullptr},
    {"_im", get_im, nullptr, nullptr, nullptr},
    {"_z", get_z, nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"The arithmetic behind Num."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_hash, slot(hash)},
    {Py_tp_richcompare, slot(compare_numbers)},
    {Py_tp_methods, methods},
    {Py_tp_getset, properties},
    {Py_nb_add, slot(add_numbers)},
    {Py_nb_subtract, slot(subtract)},
    {Py_nb_multiply, slot(multiply_numbers)},
    {Py_nb_true_divide, slot(true_divide)},
    {Py_nb_floor_divide, slot(floor_divide)},
    {Py_nb_remainder, slot(remainder)},
    {Py_nb_divmod, slot(divmod_numbers)},
    {Py_nb_power, slot(power_numbers)},
    {Py_nb_negative, slot(negative)},
    {Py_nb_positive, slot(positive)},
    {Py_nb_absolute, slot(absolute)},
    {Py_nb_bool, slot(nonzero)},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.Number", sizeof(Object), 0,
                    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, slots};

}  // namespace

bool add_number(PyObject* module) {
    precision_name = PyUnicode_InternFromString("precision");
    return precision_name && add_type(module, "Number", &spec, &number_type);
}

}  // namespace ash
