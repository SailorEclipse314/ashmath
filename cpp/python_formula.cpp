// The Python type Formula: a function that runs entirely in C++.

#include "nested.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    Formula* formula;
};

PyTypeObject* formula_type = nullptr;

Formula& formula_of(PyObject* o) { return *reinterpret_cast<Object*>(o)->formula; }

std::size_t index(PyObject* o) {
    if (!PyLong_Check(o)) wrong_type("needs a whole number");
    std::size_t n = PyLong_AsSize_t(o);
    if (PyErr_Occurred()) throw PythonError();
    return n;
}

std::string text(PyObject* o) {
    if (!PyUnicode_Check(o)) wrong_type("needs a string");
    Ref bytes(PyUnicode_AsUTF8String(o));
    return PyBytes_AsString(bytes.get());
}

std::vector<Complex> numbers(PyObject* list, std::size_t room = 0) {
    Ref tuple(PySequence_Tuple(list));
    std::vector<Complex> r;
    r.reserve((std::size_t)PyTuple_Size(tuple.get()) + room);
    for (Py_ssize_t i = 0; i < PyTuple_Size(tuple.get()); i++)
        r.push_back(number(PyTuple_GetItem(tuple.get(), i)));
    return r;
}

// A step is (kind, a, b, extra), where unused parts are None.
Step step_from(PyObject* o) {
    if (!PyTuple_Check(o) || PyTuple_Size(o) != 4) wrong_type("a step is a tuple of 4");
    PyObject *a = PyTuple_GetItem(o, 1), *b = PyTuple_GetItem(o, 2),
             *extra = PyTuple_GetItem(o, 3);
    Step s;
    s.kind = step_kind(text(PyTuple_GetItem(o, 0)));
    if (s.kind == Step::constant) {
        s.value = number(a);
        return s;
    }
    if (a != Py_None) s.a = index(a);
    if (b != Py_None) s.b = index(b);
    switch (s.kind) {
        case Step::pick: s.b = index(extra); break;
        case Step::constant_power: s.value = number(extra); break;
        case Step::call:
        case Step::integrate: s.function = find_function(text(extra)); break;
        case Step::root:
            if (!PyLong_Check(extra)) wrong_type("needs a whole number");
            s.n = from_int(extra);
            if (s.n.is_zero() || s.n.is_negative())
                throw std::invalid_argument("n must be a whole number, 1 or more");
            break;
        default: break;
    }
    return s;
}

PyObject* create(PyTypeObject* type, PyObject* args, PyObject*) {   // steps, outputs, variables
    return guard([&]() -> PyObject* {
        PyObject *steps, *outputs;
        Py_ssize_t variables;
        if (!PyArg_ParseTuple(args, "OOn:Formula", &steps, &outputs, &variables)) return nullptr;
        Ref all(PySequence_Tuple(steps)), out(PySequence_Tuple(outputs));
        std::vector<Step> list;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++)
            list.push_back(step_from(PyTuple_GetItem(all.get(), i)));
        std::vector<std::size_t> ends;
        for (Py_ssize_t i = 0; i < PyTuple_Size(out.get()); i++)
            ends.push_back(index(PyTuple_GetItem(out.get(), i)));
        auto made = std::make_unique<Formula>(std::move(list), std::move(ends),
                                              (std::size_t)std::max<Py_ssize_t>(variables, 0));
        Ref o(PyType_GenericAlloc(type, 0));
        reinterpret_cast<Object*>(o.get())->formula = made.release();
        return o.release();
    });
}

void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    delete reinterpret_cast<Object*>(self)->formula;
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

PyObject* call(PyObject* self, PyObject* args, PyObject*) {
    return guard([&] {
        Formula& f = formula_of(self);
        std::vector<Complex> x = numbers(args);
        if (x.size() != f.variables()) wrong_type("wrong number of values for this formula");
        return wrap(Complex(f(x, precision())));
    });
}

// All variables but the last are given, and the last is added.
std::vector<Complex> with_outside(Formula& f, PyObject* outside) {
    std::vector<Complex> x = numbers(outside, 1);
    x.emplace_back();
    if (x.size() != f.variables()) wrong_type("wrong number of values for this formula");
    return x;
}

PyObject* pack(Estimate&& e) {
    Ref value(wrap(std::move(e.value))), size(wrap(std::move(e.size)));
    return PyTuple_Pack(2, value.get(), size.get());
}

PyObject* run_many(PyObject* self, PyObject* list) {   // [(x, y, ...), ...]
    return guard([&] {
        Formula& f = formula_of(self);
        Ref all(PySequence_Tuple(list));
        std::vector<std::vector<Complex>> points;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
            points.push_back(numbers(PyTuple_GetItem(all.get(), i)));
            if (points.back().size() != f.variables()) wrong_type("wrong number of values for this formula");
        }
        auto values = values_at(f, points, precision());
        return list_of(values, [](Complex& z) { return wrap(std::move(z)); });
    });
}

PyObject* run_sum(PyObject* self, PyObject* args) {   // the first number, how many
    return guard([&]() -> PyObject* {
        long long first;
        Py_ssize_t count;
        if (!PyArg_ParseTuple(args, "Ln", &first, &count)) return nullptr;
        if (count < 0) throw std::invalid_argument("count must be 0 or more");
        if (formula_of(self).variables() != 1) wrong_type("wrong number of values for this formula");
        return wrap(sum_of(formula_of(self), first, (std::size_t)count, precision()));
    });
}

PyObject* run_gauss(PyObject* self, PyObject* args) {   // outside, a, b, [(t, w), ...]
    return guard([&]() -> PyObject* {
        PyObject *outside, *a, *b, *nodes;
        if (!PyArg_ParseTuple(args, "OOOO", &outside, &a, &b, &nodes)) return nullptr;
        std::vector<Complex> x = with_outside(formula_of(self), outside);
        Ref pairs(PySequence_Tuple(nodes));
        std::vector<const Complex*> points;
        for (Py_ssize_t i = 0; i < PyTuple_Size(pairs.get()); i++) {
            PyObject* pair = PyTuple_GetItem(pairs.get(), i);
            if (!PyTuple_Check(pair) || PyTuple_Size(pair) != 2) wrong_type("needs pairs");
            points.push_back(&number(PyTuple_GetItem(pair, 0)));
            points.push_back(&number(PyTuple_GetItem(pair, 1)));
        }
        return pack(gauss(formula_of(self), x, number(a), number(b), points, precision()));
    });
}

PyObject* run_tanh_sinh(PyObject* self, PyObject* args) {   // outside, a, b, digits
    return guard([&]() -> PyObject* {
        PyObject *outside, *a, *b;
        long long digits;
        if (!PyArg_ParseTuple(args, "OOOL", &outside, &a, &b, &digits)) return nullptr;
        std::vector<Complex> x = with_outside(formula_of(self), outside);
        auto r = tanh_sinh(formula_of(self), x, number(a), number(b), digits, precision());
        if (r) return pack(std::move(*r));
        Py_RETURN_NONE;
    });
}

PyObject* run_taylor(PyObject* self, PyObject* args) {   // t, y, order
    return guard([&]() -> PyObject* {
        PyObject *t, *y;
        Py_ssize_t order;
        if (!PyArg_ParseTuple(args, "OOn", &t, &y, &order)) return nullptr;
        if (order < 0) throw std::invalid_argument("order must be 0 or more");
        auto all = formula_of(self).taylor(number(t), numbers(y), (std::size_t)order, precision());
        return list_of(all, [](Series& s) {
            return list_of(s, [](Complex& z) { return wrap(std::move(z)); });
        });
    });
}

PyObject* make_nodes(PyObject*, PyObject* args) {   // m, digits
    return guard([&]() -> PyObject* {
        long long m, digits;
        if (!PyArg_ParseTuple(args, "LL", &m, &digits)) return nullptr;
        if (m < 1 || digits < 1) throw std::invalid_argument("needs numbers from 1 up");
        auto nodes = gauss_nodes(m, digits);
        return list_of(nodes, [](Node& node) {
            Ref t(wrap(std::move(node.t))), weight(wrap(std::move(node.weight)));
            return PyTuple_Pack(2, t.get(), weight.get());
        });
    });
}

Formula formula_from(PyObject* o) {
    if (Py_TYPE(o) != formula_type) wrong_type("needs a Formula");
    return formula_of(o);
}

std::vector<Formula> formulas(PyObject* list) {
    Ref all(PySequence_Tuple(list));
    std::vector<Formula> r;
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) r.push_back(formula_from(PyTuple_GetItem(all.get(), i)));
    return r;
}

std::optional<Real> end_from(PyObject* o) {
    if (o == Py_None) return std::nullopt;
    return number(o).re;
}

nested::Axis axis_from(PyObject* o) {   // (low, high, places, breaks, edges, above)
    PyObject *low, *high, *places, *breaks, *edges, *above;
    if (!PyTuple_Check(o)) wrong_type("needs a tuple");
    if (!PyArg_ParseTuple(o, "OOOOOO", &low, &high, &places, &breaks, &edges, &above)) throw PythonError();
    nested::Axis axis{end_from(low), end_from(high), {}, formulas(breaks), formulas(edges), formulas(above)};
    for (Complex& v : numbers(places)) axis.places.push_back(std::move(v.re));
    return axis;
}

PyObject* run_nested(PyObject*, PyObject* args) {   // the first axis, [(before, [(formula, axes), ...]), ...], digits, working precision
    return guard([&]() -> PyObject* {
        PyObject *first, *list;
        long long digits, p;
        if (!PyArg_ParseTuple(args, "OOLL", &first, &list, &digits, &p)) return nullptr;
        Ref all(PySequence_Tuple(list));
        std::vector<nested::Product> sum;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
            PyObject *before, *inside;
            if (!PyArg_ParseTuple(PyTuple_GetItem(all.get(), i), "OO", &before, &inside)) return nullptr;
            nested::Product product;
            if (before != Py_None) product.before = formula_from(before);
            Ref parts(PySequence_Tuple(inside));
            for (Py_ssize_t j = 0; j < PyTuple_Size(parts.get()); j++) {
                PyObject *f, *axes;
                if (!PyArg_ParseTuple(PyTuple_GetItem(parts.get(), j), "OO", &f, &axes)) return nullptr;
                nested::Inside part{formula_from(f), {}};
                Ref some(PySequence_Tuple(axes));
                for (Py_ssize_t k = 0; k < PyTuple_Size(some.get()); k++) part.axes.push_back(axis_from(PyTuple_GetItem(some.get(), k)));
                if (part.axes.empty() || part.f.variables() != part.axes.size() + 1) wrong_type("wrong number of variables");
                product.parts.push_back(std::move(part));
            }
            sum.push_back(std::move(product));
        }
        nested::Nested r = nested::nested_integral(axis_from(first), sum, digits, p);
        Ref value(wrap(std::move(r.value))), size(wrap(std::move(r.size)));
        return check(Py_BuildValue("OOii", value.get(), size.get(), (int)r.cut, (int)r.sure));
    });
}

PyMethodDef methods[] = {
    {"many", run_many, METH_O, "The values at many points, on all cores."},
    {"sum", run_sum, METH_VARARGS, "The sum over whole numbers in a row, on all cores."},
    {"gauss", run_gauss, METH_VARARGS, "Gauss-Legendre quadrature over the last variable."},
    {"tanh_sinh", run_tanh_sinh, METH_VARARGS, "Tanh-sinh quadrature over the last variable."},
    {"taylor", run_taylor, METH_VARARGS, "Taylor series of an ODE's solution."},
    {"gauss_nodes", make_nodes, METH_VARARGS | METH_STATIC, "Points and weights on -1..1."},
    {"nested", run_nested, METH_VARARGS | METH_STATIC, "Integrals inside each other. See distribution_theory/nested.py."},
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"A function that runs in C++. Made by ashmath/core/compiled.py."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_call, slot(call)},
    {Py_tp_methods, methods},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.Formula", sizeof(Object), 0, Py_TPFLAGS_DEFAULT, slots};

}  // namespace

bool add_formula(PyObject* module) {
    return add_type(module, "Formula", &spec, &formula_type);
}

}  // namespace ash
