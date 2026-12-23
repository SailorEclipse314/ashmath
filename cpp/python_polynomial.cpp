// The Python type Polynomial, and the functions of ashmath/tensors/polynomials.py on it.

#include "polynomial.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    Polynomial value;
};

PyTypeObject* polynomial_type = nullptr;

bool is_polynomial(PyObject* o) { return Py_TYPE(o) == polynomial_type; }

const Polynomial& value_of(PyObject* o) {
    if (!is_polynomial(o)) wrong_type("expected a Polynomial");
    return reinterpret_cast<Object*>(o)->value;
}

PyObject* wrap(Polynomial&& p) {
    PyObject* o = check(PyType_GenericAlloc(polynomial_type, 0));
    new (&reinterpret_cast<Object*>(o)->value) Polynomial(std::move(p));
    return o;
}

void destroy(PyObject* o) {
    PyTypeObject* type = Py_TYPE(o);
    reinterpret_cast<Object*>(o)->value.~Polynomial();
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(o);
    Py_DECREF(type);
}

PyObject* powers_tuple(const std::vector<unsigned>& powers) {
    Ref t(PyTuple_New((Py_ssize_t)powers.size()));
    for (std::size_t v = 0; v < powers.size(); v++)
        PyTuple_SetItem(t.get(), (Py_ssize_t)v, check(PyLong_FromUnsignedLong(powers[v])));
    return t.release();
}

std::vector<unsigned> powers_from(PyObject* o, std::size_t variables) {
    Ref t(PySequence_Tuple(o));
    if ((std::size_t)PyTuple_Size(t.get()) != variables)
        throw std::invalid_argument("needs a power for each variable");
    std::vector<unsigned> powers;
    for (std::size_t v = 0; v < variables; v++) {
        long long k = PyLong_AsLongLong(PyTuple_GetItem(t.get(), (Py_ssize_t)v));
        if (k == -1 && PyErr_Occurred()) throw PythonError();
        if (k < 0) throw std::invalid_argument("the powers can't be negative");
        if (k > 32767) throw std::length_error("a power in this formula is too large (above 32767)");
        powers.push_back((unsigned)k);
    }
    return powers;
}

BigInt whole(PyObject* o) {
    if (!PyLong_Check(o)) wrong_type("expected a whole number");
    return from_int(o);
}

std::size_t variable(const Polynomial& p, long long v) {
    if (v < 0 || (std::size_t)v >= p.variables()) throw std::invalid_argument("no such variable");
    return (std::size_t)v;
}

PyObject* pack(PyObject* a, PyObject* b) {   // takes both references
    Ref x(a), y(b);
    return check(PyTuple_Pack(2, x.get(), y.get()));
}

// ---------------------------------------------------------------------------
// The functions
// ---------------------------------------------------------------------------

PyObject* run_make(PyObject*, PyObject* args) {   // {powers: coefficient}, variables
    return guard([&]() -> PyObject* {
        PyObject* terms;
        Py_ssize_t variables;
        if (!PyArg_ParseTuple(args, "O!n", &PyDict_Type, &terms, &variables)) return nullptr;
        if (variables < 0) throw std::invalid_argument("variables must be 0 or more");
        Collector sum((std::size_t)variables);
        Polynomial one = Polynomial::constant((std::size_t)variables, 1);
        PyObject *key, *c;
        for (Py_ssize_t at = 0; PyDict_Next(terms, &at, &key, &c);)
            sum.add(shifted(one, powers_from(key, (std::size_t)variables)).powers(0), whole(c));
        return wrap(sum.finish());
    });
}

PyObject* run_terms(PyObject*, PyObject* o) {
    return guard([&]() -> PyObject* {
        const Polynomial& p = value_of(o);
        Ref terms(PyDict_New());
        std::vector<unsigned> powers(p.variables());
        for (std::size_t i = 0; i < p.size(); i++) {
            for (std::size_t v = 0; v < powers.size(); v++) powers[v] = p.power(i, v);
            Ref key(powers_tuple(powers)), c(to_int(p.coefficient(i)));
            if (PyDict_SetItem(terms.get(), key.get(), c.get())) throw PythonError();
        }
        return terms.release();
    });
}

PyObject* run_key(PyObject*, PyObject* o) {   // the same for equal polynomials only
    return guard([&]() -> PyObject* {
        const Polynomial& p = value_of(o);
        std::string text(reinterpret_cast<const char*>(p.powers(0)),
                         p.size() * p.width() * sizeof(Polynomial::word));
        for (std::size_t i = 0; i < p.size(); i++) text += p.coefficient(i).str() + " ";
        return PyBytes_FromStringAndSize(text.data(), (Py_ssize_t)text.size());
    });
}

PyObject* run_add(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        int sign = 1;
        if (!PyArg_ParseTuple(args, "OO|i", &a, &b, &sign)) return nullptr;
        return wrap(add(value_of(a), value_of(b), sign < 0));
    });
}

PyObject* run_multiply(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
        return wrap(multiply(value_of(a), value_of(b)));
    });
}

PyObject* run_power(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* a;
        long long n;
        if (!PyArg_ParseTuple(args, "OL", &a, &n)) return nullptr;
        if (n < 0) throw std::invalid_argument("the power can't be negative");
        return wrap(power(value_of(a), (unsigned long long)n));
    });
}

PyObject* run_times(PyObject*, PyObject* args) {   // p, n, d
    return guard([&]() -> PyObject* {
        PyObject *a, *n, *d = nullptr;
        if (!PyArg_ParseTuple(args, "OO|O", &a, &n, &d)) return nullptr;
        return wrap(times(value_of(a), whole(n), d ? whole(d) : BigInt(1)));
    });
}

PyObject* run_shift(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *by;
        if (!PyArg_ParseTuple(args, "OO", &a, &by)) return nullptr;
        const Polynomial& p = value_of(a);
        return wrap(shifted(p, powers_from(by, p.variables())));
    });
}

PyObject* run_constant(PyObject*, PyObject* o) {
    return guard([&]() -> PyObject* {
        const Polynomial& p = value_of(o);
        if (!p.is_constant()) Py_RETURN_NONE;
        return p.is_zero() ? PyLong_FromLong(0) : to_int(p.coefficient(0));
    });
}

PyObject* run_leading(PyObject*, PyObject* o) {
    return guard([&]() -> PyObject* {
        const Polynomial& p = value_of(o);
        return p.is_zero() ? PyLong_FromLong(0) : to_int(p.coefficient(0));
    });
}

PyObject* run_degree(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* a;
        long long v;
        if (!PyArg_ParseTuple(args, "OL", &a, &v)) return nullptr;
        const Polynomial& p = value_of(a);
        return PyLong_FromUnsignedLong(p.degree(variable(p, v)));
    });
}

PyObject* run_slope(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* a;
        long long v;
        if (!PyArg_ParseTuple(args, "OL", &a, &v)) return nullptr;
        const Polynomial& p = value_of(a);
        return wrap(slope(p, variable(p, v)));
    });
}

PyObject* run_strip(PyObject*, PyObject* o) {
    return guard([&]() -> PyObject* {
        Stripped s = strip(value_of(o));
        Ref g(to_int(s.content)), powers(powers_tuple(s.powers)), rest(wrap(std::move(s.rest)));
        return PyTuple_Pack(3, g.get(), powers.get(), rest.get());
    });
}

PyObject* run_positive(PyObject*, PyObject* o) {
    return guard([&] { return wrap(positive(value_of(o))); });
}

PyObject* run_divide(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
        auto r = divide(value_of(a), value_of(b));
        if (!r) Py_RETURN_NONE;
        return wrap(std::move(*r));
    });
}

PyObject* run_gcd(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
        return wrap(gcd(value_of(a), value_of(b)));
    });
}

PyObject* run_repeats(PyObject*, PyObject* o) {
    return guard([&]() -> PyObject* {
        const Polynomial& p = value_of(o);
        if (p.is_zero()) throw std::invalid_argument("0 has no factors");
        auto all = repeats(p);
        return list_of(all, [](std::pair<Polynomial, long long>& f) {
            PyObject* power = check(PyLong_FromLongLong(f.second));
            return pack(wrap(std::move(f.first)), power);
        });
    });
}

std::vector<Rule> rules_from(PyObject* o, const Polynomial& like) {   // (variable, degree, top, bottom)s
    std::vector<Rule> rules;
    Ref all(PySequence_Tuple(o));
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
        PyObject *top, *bottom;
        long long v, degree;
        if (!PyArg_ParseTuple(PyTuple_GetItem(all.get(), i), "LLOO", &v, &degree, &top, &bottom))
            throw PythonError();
        if (degree < 1 || degree > 32767) throw std::invalid_argument("no such degree");
        Rule rule{variable(like, v), (unsigned)degree, std::nullopt, std::nullopt};
        if (top != Py_None) {
            rule.top = value_of(top);
            rule.bottom = value_of(bottom);
        }
        rules.push_back(std::move(rule));
    }
    return rules;
}

template <class F>
PyObject* with_rules(F f) {   // the pair f() gives, or the variable whose rule it needs
    try {
        std::pair<Polynomial, Polynomial> r = f();
        PyObject* second = wrap(std::move(r.second));
        return pack(wrap(std::move(r.first)), second);
    } catch (const UnknownRule& rule) {
        return PyLong_FromSize_t(rule.variable);
    }
}

PyObject* run_reduce(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *rules;
        if (!PyArg_ParseTuple(args, "OO", &a, &rules)) return nullptr;
        const Polynomial& p = value_of(a);
        std::vector<Rule> list = rules_from(rules, p);
        return with_rules([&] { return reduce(p, list); });
    });
}

PyObject* run_lowest(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *top, *bottom, *rules;
        Py_ssize_t most;
        if (!PyArg_ParseTuple(args, "OOOn", &top, &bottom, &rules, &most)) return nullptr;
        const Polynomial &p = value_of(top), &q = value_of(bottom);
        std::vector<Rule> list = rules_from(rules, p);
        return with_rules([&] { return lowest_terms(p, q, list, (std::size_t)most); });
    });
}

// ---------------------------------------------------------------------------
// The type
// ---------------------------------------------------------------------------

int is_nonzero(PyObject* o) { return !reinterpret_cast<Object*>(o)->value.is_zero(); }

Py_ssize_t length(PyObject* o) { return (Py_ssize_t)reinterpret_cast<Object*>(o)->value.size(); }

PyObject* compare(PyObject* a, PyObject* b, int how) {
    return guard([&]() -> PyObject* {
        if (!is_polynomial(a) || !is_polynomial(b) || (how != Py_EQ && how != Py_NE))
            return not_implemented();
        return PyBool_FromLong((value_of(a) == value_of(b)) == (how == Py_EQ));
    });
}

PyObject* no_new(PyTypeObject*, PyObject*, PyObject*) {
    PyErr_SetString(PyExc_TypeError, "make one with p_make");
    return nullptr;
}

PyMethodDef methods[] = {
    {"p_make", run_make, METH_VARARGS, "({powers: coefficient}, variables) -> Polynomial"},
    {"p_terms", run_terms, METH_O, "Polynomial -> {powers: coefficient}"},
    {"p_key", run_key, METH_O, "Bytes that are the same for equal polynomials only."},
    {"p_add", run_add, METH_VARARGS, "(a, b, sign=1) -> a + sign * b"},
    {"p_mul", run_multiply, METH_VARARGS, "(a, b) -> a * b"},
    {"p_pow", run_power, METH_VARARGS, "(a, n) -> a ** n"},
    {"p_times", run_times, METH_VARARGS, "(a, n, d=1) -> a * n / d, exactly"},
    {"p_shift", run_shift, METH_VARARGS, "(a, powers) -> a * variables ** powers"},
    {"p_constant", run_constant, METH_O, "The value if it holds no variables, else None."},
    {"p_leading", run_leading, METH_O, "The first coefficient."},
    {"p_degree", run_degree, METH_VARARGS, "(a, variable) -> its highest power"},
    {"p_slope", run_slope, METH_VARARGS, "(a, variable) -> derivative"},
    {"p_strip", run_strip, METH_O, "a -> (content, powers, rest)"},
    {"p_positive", run_positive, METH_O, "a or -a"},
    {"p_divide", run_divide, METH_VARARGS, "(a, b) -> a / b if that is exact, else None"},
    {"p_gcd", run_gcd, METH_VARARGS, "(a, b) -> gcd"},
    {"p_repeats", run_repeats, METH_O, "a -> [(factor, power)]"},
    {"p_reduce", run_reduce, METH_VARARGS, "(a, rules) -> (top, bottom)"},
    {"p_lowest", run_lowest, METH_VARARGS, "(top, bottom, rules, most) -> (top, bottom)"},
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"A polynomial in several variables. Used by ashmath/tensors."},
    {Py_tp_new, slot(no_new)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_richcompare, slot(compare)},
    {Py_tp_hash, slot(PyObject_HashNotImplemented)},
    {Py_nb_bool, slot(is_nonzero)},
    {Py_mp_length, slot(length)},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.Polynomial", sizeof(Object), 0, Py_TPFLAGS_DEFAULT, slots};

}  // namespace

bool add_polynomial(PyObject* module) {
    return add_type(module, "Polynomial", &spec, &polynomial_type) && add_functions(module, methods);
}

}  // namespace ash
