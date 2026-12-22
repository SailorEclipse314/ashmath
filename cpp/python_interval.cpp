// The Python type IntervalNumber: the arithmetic and functions behind Interval.
//
// ashmath/core/interval.py holds the same class in Python, which is used when
// this one isn't built. The two must behave the same.

#include "interval.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    Interval value;
};

PyTypeObject* interval_type = nullptr;
PyObject* interval_class = nullptr;   // Interval, which is what every result is

bool is_interval(PyObject* o) {
    return reinterpret_cast<PyObject*>(Py_TYPE(o)) == interval_class ||
           PyType_IsSubtype(Py_TYPE(o), interval_type);
}
const Interval& value_of(PyObject* o) { return reinterpret_cast<Object*>(o)->value; }

PyObject* wrap(Interval&& x) {
    if (!interval_class) wrong_type("use Interval, not IntervalNumber");
    PyObject* o =
        check(PyType_GenericAlloc(reinterpret_cast<PyTypeObject*>(interval_class), 0));
    new (&reinterpret_cast<Object*>(o)->value) Interval(std::move(x));
    return o;
}

// One side of an operator as an Interval. Holds nothing if it isn't a number.
class Operand {
public:
    explicit Operand(PyObject* o) {
        if (is_interval(o)) {
            value_ = &value_of(o);
        } else if (PyLong_Check(o)) {
            set(Real(from_int(o), 0));
        } else if (is_number(o) && number_value(o).is_real()) {
            set(number_value(o).re);
        } else if (is_number(o) || PyFloat_Check(o) || PyComplex_Check(o)) {
            Ref made(PyObject_CallMethod(interval_class, "_other", "O", o));
            if (made.get() == Py_None) return;   // inf or nan
            own_ = value_of(made.get());
            value_ = &own_;
        }
    }
    Operand(const Operand&) = delete;
    Operand& operator=(const Operand&) = delete;
    explicit operator bool() const { return value_ != nullptr; }
    const Interval& operator*() const { return *value_; }

private:
    void set(Real x) {
        own_.lower = x;
        own_.upper = std::move(x);
        value_ = &own_;
    }

    Interval own_;
    const Interval* value_ = nullptr;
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

template <Interval (*F)(const Interval&, const Interval&, long long)>
PyObject* operation(PyObject* a, PyObject* b) {
    return binary(a, b, [](const Interval& x, const Interval& y) {
        return wrap(F(x, y, precision()));
    });
}

PyObject* raise_to(PyObject* a, PyObject* b, PyObject* modulus) {
    return modulus == Py_None ? operation<power>(a, b) : not_implemented();
}

PyObject* negated(PyObject* self) {
    return guard([&] { return wrap(negative(value_of(self))); });
}
PyObject* positive(PyObject* self) {
    Py_INCREF(self);
    return self;
}
PyObject* absolute(PyObject* self) {
    return guard([&] { return wrap(abs(value_of(self))); });
}

int nonzero(PyObject* self) {
    return guard([&] {
        const Interval& x = value_of(self);
        if (x.has_zero() && !x.is_point())
            throw std::domain_error("can't tell if this is zero, because the interval contains 0");
        return x.has_zero() ? 0 : 1;
    }, -1);
}

PyObject* compare_intervals(PyObject* a, PyObject* b, int op) {
    return binary(a, b, [op](const Interval& x, const Interval& y) {
        bool answer = false;
        switch (op) {
            case Py_LT: answer = certainly_less(x, y); break;
            case Py_LE: answer = certainly_at_most(x, y); break;
            case Py_GT: answer = certainly_less(y, x); break;
            case Py_GE: answer = certainly_at_most(y, x); break;
            default:
                answer = (equal(x.lower, y.lower) && equal(x.upper, y.upper)) == (op == Py_EQ);
        }
        return PyBool_FromLong(answer);
    });
}

// A method without arguments, from a function of an interval and a precision.
template <Interval (*F)(const Interval&, long long)>
PyObject* method(PyObject* self, PyObject*) {
    return guard([&] { return wrap(F(value_of(self), precision())); });
}

PyObject* logarithm(PyObject* self, PyObject* args, PyObject* keywords) {
    return guard([&]() -> PyObject* {
        static const char* names[] = {"base", nullptr};
        PyObject* o = nullptr;
        if (!PyArg_ParseTupleAndKeywords(args, keywords, "|O:log", const_cast<char**>(names), &o))
            return nullptr;
        if (!o) return wrap(log(value_of(self), {10, 10}, precision()));
        Operand base(o);
        if (!base) wrong_type("base must be a number");
        return wrap(log(value_of(self), *base, precision()));
    });
}

PyObject* nth_root(PyObject* self, PyObject* o) {
    return guard([&] {
        BigInt n = PyLong_Check(o) ? from_int(o) : BigInt();
        if (n.is_zero() || n.is_negative())
            throw std::invalid_argument("n must be a whole number, 1 or more");
        return wrap(root(value_of(self), n, precision()));
    });
}

PyObject* get_pi(PyObject*, PyObject*) {
    return guard([&] { return wrap(pi_interval(precision())); });
}

PyObject* get_lower(PyObject* self, void*) {
    return guard([&] { return wrap(Real(value_of(self).lower)); });
}
PyObject* get_upper(PyObject* self, void*) {
    return guard([&] { return wrap(Real(value_of(self).upper)); });
}
PyObject* get_ends(PyObject* self, void*) {
    return guard([&] {
        Ref lower(to_pair(value_of(self).lower)), upper(to_pair(value_of(self).upper));
        return PyTuple_Pack(2, lower.get(), upper.get());
    });
}

PyObject* make(PyObject*, PyObject* ends) {   // Interval._make(((m, e), (m, e)))
    return guard([&] {
        if (!PyTuple_Check(ends) || PyTuple_Size(ends) != 2) wrong_type("needs a pair of ends");
        Interval x{from_pair(PyTuple_GetItem(ends, 0)), from_pair(PyTuple_GetItem(ends, 1))};
        if (compare(x.lower, x.upper) > 0)
            throw std::domain_error("the lower end is above the upper end");
        return wrap(std::move(x));
    });
}

PyObject* create(PyTypeObject* type, PyObject* args, PyObject* keywords) {
    return guard([&] {
        Ref f(PyObject_GetAttrString(reinterpret_cast<PyObject*>(type), "_create"));
        return PyObject_Call(f.get(), args, keywords);
    });
}

void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    reinterpret_cast<Object*>(self)->value.~Interval();
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

// IntervalNumber._results_are(Interval): which class to use for results.
PyObject* results_are(PyObject*, PyObject* type) {
    return guard([&]() -> PyObject* {
        if (!PyType_Check(type) ||
            !PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(type), interval_type))
            wrong_type("needs a subclass of IntervalNumber");
        Py_INCREF(type);
        Py_XDECREF(interval_class);
        interval_class = type;
        Py_RETURN_NONE;
    });
}

PyMethodDef methods[] = {
    {"_results_are", results_are, METH_O | METH_STATIC, nullptr},
    {"_make", make, METH_O | METH_STATIC, nullptr},
    {"sqrt", method<sqrt>, METH_NOARGS, "The square root."},
    {"exp", method<exp>, METH_NOARGS, "e to this power."},
    {"ln", method<ln>, METH_NOARGS, "The natural log."},
    {"sin", method<sin>, METH_NOARGS, "The sine, in radians."},
    {"cos", method<cos>, METH_NOARGS, "The cosine, in radians."},
    {"tan", method<tan>, METH_NOARGS, "The tangent, in radians."},
    {"cot", method<cot>, METH_NOARGS, "The cotangent, in radians."},
    {"sinh", method<sinh>, METH_NOARGS, "The hyperbolic sine."},
    {"cosh", method<cosh>, METH_NOARGS, "The hyperbolic cosine."},
    {"tanh", method<tanh>, METH_NOARGS, "The hyperbolic tangent."},
    {"asin", method<asin>, METH_NOARGS, "The inverse sine."},
    {"acos", method<acos>, METH_NOARGS, "The inverse cosine."},
    {"atan", method<atan>, METH_NOARGS, "The inverse tangent."},
    {"asinh", method<asinh>, METH_NOARGS, "The inverse hyperbolic sine."},
    {"acosh", method<acosh>, METH_NOARGS, "The inverse hyperbolic cosine."},
    {"atanh", method<atanh>, METH_NOARGS, "The inverse hyperbolic tangent."},
    {"log", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(logarithm)),
     METH_VARARGS | METH_KEYWORDS, "The log in any base, 10 if left out."},
    {"root", nth_root, METH_O, "The n-th root, e.g. Interval(8).root(3) is 2."},
    {"pi", get_pi, METH_NOARGS | METH_STATIC, "An interval that is sure to hold pi."},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef properties[] = {
    {"lower", get_lower, nullptr, "The lower end, a Num.", nullptr},
    {"upper", get_upper, nullptr, "The upper end, a Num.", nullptr},
    {"_ends", get_ends, nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"The arithmetic behind Interval."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_richcompare, slot(compare_intervals)},
    {Py_tp_methods, methods},
    {Py_tp_getset, properties},
    {Py_nb_add, slot(operation<plus>)},
    {Py_nb_subtract, slot(operation<minus>)},
    {Py_nb_multiply, slot(operation<times>)},
    {Py_nb_true_divide, slot(operation<divide>)},
    {Py_nb_power, slot(raise_to)},
    {Py_nb_negative, slot(negated)},
    {Py_nb_positive, slot(positive)},
    {Py_nb_absolute, slot(absolute)},
    {Py_nb_bool, slot(nonzero)},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.IntervalNumber", sizeof(Object), 0,
                    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, slots};

}  // namespace

bool add_interval(PyObject* module) {
    return add_type(module, "IntervalNumber", &spec, &interval_type);
}

}  // namespace ash
