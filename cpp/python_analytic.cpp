// The Python type Analytic: a function for proofs in the complex plane. Made by
// ashmath/calculus/complex_analysis.py, which checks the arguments.

#include <memory>

#include "analytic.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    Analytic* f;
};

PyTypeObject* analytic_type = nullptr;

const Analytic& value_of(PyObject* o) { return *reinterpret_cast<Object*>(o)->f; }

PyObject* item(PyObject* o, Py_ssize_t i, Py_ssize_t size) {
    if (!PyTuple_Check(o) || PyTuple_Size(o) != size) wrong_type("needs a tuple of another length");
    return PyTuple_GetItem(o, i);
}

// An interval is ((m, e), (m, e)), and a box a pair of those.
Interval interval_from(PyObject* o) {
    return {from_pair(item(o, 0, 2)), from_pair(item(o, 1, 2))};
}
Box box_from(PyObject* o) { return {interval_from(item(o, 0, 2)), interval_from(item(o, 1, 2))}; }

PyObject* to_python(const Interval& x) {
    Ref lower(to_pair(x.lower)), upper(to_pair(x.upper));
    return PyTuple_Pack(2, lower.get(), upper.get());
}
PyObject* to_python(const Box& z) {
    Ref re(to_python(z.re)), im(to_python(z.im));
    return PyTuple_Pack(2, re.get(), im.get());
}

long long whole(PyObject* o) {
    if (!PyLong_Check(o)) wrong_type("needs a whole number");
    long long n = PyLong_AsLongLong(o);
    if (PyErr_Occurred()) throw PythonError();
    return n;
}

std::string text(PyObject* o) {
    if (!PyUnicode_Check(o)) wrong_type("needs a string");
    Ref bytes(PyUnicode_AsUTF8String(o));
    return PyBytes_AsString(bytes.get());
}

std::vector<Box> boxes_from(PyObject* o) {
    Ref all(PySequence_Tuple(o));
    std::vector<Box> r;
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++)
        r.push_back(box_from(PyTuple_GetItem(all.get(), i)));
    return r;
}

SpecialFunction special_from(PyObject* o) {   // (name, a, b, derivative)
    SpecialFunction f;
    std::string name = text(item(o, 0, 4));
    if (name == "rgamma") f.kind = SpecialFunction::reciprocal_gamma;
    else if (name == "loggamma") f.kind = SpecialFunction::loggamma;
    else if (name == "zeta") f.kind = SpecialFunction::zeta;
    else if (name == "zeta_without_pole") f.kind = SpecialFunction::zeta_without_pole;
    else if (name == "hyper") f.kind = SpecialFunction::hyper;
    else throw std::invalid_argument("unknown special function: " + name);
    f.a = boxes_from(item(o, 1, 4));
    f.b = boxes_from(item(o, 2, 4));
    f.derivative = whole(item(o, 3, 4));
    if (f.derivative < 0 || f.derivative > 1000 || (name.substr(0, 4) == "zeta" && f.a.size() != 1))
        throw std::invalid_argument("bad numbers for a special function");
    return f;
}

// A step is (kind, a, b, extra), where unused parts are None.
AnalyticStep step_from(PyObject* o) {
    AnalyticStep s;
    s.kind = text(item(o, 0, 4));
    PyObject *a = item(o, 1, 4), *b = item(o, 2, 4), *extra = item(o, 3, 4);
    if (a != Py_None) s.a = (std::size_t)whole(a);
    if (b != Py_None) s.b = (std::size_t)whole(b);
    if (s.kind == "c") s.value = box_from(extra);
    if (s.kind == "power") s.n = whole(extra);
    if (s.kind == "special") s.function = special_from(extra);
    return s;
}

PyObject* create(PyTypeObject* type, PyObject* args, PyObject*) {   // steps
    return guard([&]() -> PyObject* {
        PyObject* steps;
        if (!PyArg_ParseTuple(args, "O:Analytic", &steps)) return nullptr;
        Ref all(PySequence_Tuple(steps));
        std::vector<AnalyticStep> list;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++)
            list.push_back(step_from(PyTuple_GetItem(all.get(), i)));
        auto made = std::make_unique<Analytic>(list);
        Ref o(PyType_GenericAlloc(type, 0));
        reinterpret_cast<Object*>(o.get())->f = made.release();
        return o.release();
    });
}

void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    delete reinterpret_cast<Object*>(self)->f;
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

PyObject* run_locate(PyObject* self, PyObject* args) {   // region, digits, mirrored
    return guard([&]() -> PyObject* {
        PyObject* region;
        long long digits;
        int mirrored;
        if (!PyArg_ParseTuple(args, "OLp", &region, &digits, &mirrored)) return nullptr;
        Located r = locate(value_of(self), box_from(region), digits, mirrored != 0);
        Ref points(list_of(r.points, [](std::pair<Box, long long>& point) {
            Ref where(to_python(point.first)), order(PyLong_FromLongLong(point.second));
            return PyTuple_Pack(2, where.get(), order.get());
        }));
        Ref unsettled(list_of(r.unsettled, [](Box& z) { return to_python(z); }));
        return PyTuple_Pack(2, points.get(), unsettled.get());
    });
}

// ("line", a, b), ("arc", center, radius, from, to), ("circle", center, radius,
// from, turns) or ("curve", Analytic, from, to)
Curve curve_from(PyObject* o) {
    if (!PyTuple_Check(o) || PyTuple_Size(o) < 1) wrong_type("needs a tuple");
    std::string kind = text(PyTuple_GetItem(o, 0));
    Curve c;
    if (kind == "line") {
        c.kind = Curve::line;
        c.a = box_from(item(o, 1, 3));
        c.b = box_from(item(o, 2, 3));
    } else if (kind == "arc" || kind == "circle") {
        c.kind = Curve::arc;
        c.a = box_from(item(o, 1, 5));
        c.b = {interval_from(item(o, 2, 5)), {}};
        c.from = interval_from(item(o, 3, 5));
        if (kind == "arc")
            c.to = interval_from(item(o, 4, 5));
        else
            c.turns = whole(item(o, 4, 5));
    } else {
        c.kind = Curve::general;
        PyObject* z = item(o, 1, 4);
        if (!PyType_IsSubtype(Py_TYPE(z), analytic_type)) wrong_type("needs an Analytic");
        c.z = &value_of(z);
        c.from = interval_from(item(o, 2, 4));
        c.to = interval_from(item(o, 3, 4));
    }
    return c;
}

PyObject* run_integral(PyObject* self, PyObject* args) {   // path, digits
    return guard([&]() -> PyObject* {
        PyObject* path;
        long long digits;
        if (!PyArg_ParseTuple(args, "OL", &path, &digits)) return nullptr;
        Ref all(PySequence_Tuple(path));
        std::vector<Curve> curves;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++)
            curves.push_back(curve_from(PyTuple_GetItem(all.get(), i)));
        const Analytic& f = value_of(self);
        return to_python(contour_integral(f, f.direct(), curves, digits));
    });
}

PyObject* run_laurent(PyObject* self, PyObject* args) {   // at, within, last, digits
    return guard([&]() -> PyObject* {
        PyObject *at, *within;
        long long last, digits;
        if (!PyArg_ParseTuple(args, "OOLL", &at, &within, &last, &digits)) return nullptr;
        Laurent r = laurent(value_of(self), box_from(at), from_pair(within), last, digits);
        Ref center(to_python(r.center)), first(PyLong_FromLongLong(r.first));
        Ref c(list_of(r.c, [](Box& z) { return to_python(z); }));
        return PyTuple_Pack(3, center.get(), first.get(), c.get());
    });
}

PyObject* run_on_circle(PyObject* self, PyObject* args) {   // center, r, first, last, digits
    return guard([&]() -> PyObject* {
        PyObject *center, *r;
        long long first, last, digits;
        if (!PyArg_ParseTuple(args, "OOLLL", &center, &r, &first, &last, &digits)) return nullptr;
        if (last < first) throw std::invalid_argument("the last exponent is below the first");
        BoxSeries c = laurent_on_circle(value_of(self), number(center), from_pair(r), first, last,
                                        digits);
        return list_of(c, [](Box& z) { return to_python(z); });
    });
}

PyObject* run_residue(PyObject* self, PyObject* args) {   // at, within, digits
    return guard([&]() -> PyObject* {
        PyObject *at, *within;
        long long digits;
        if (!PyArg_ParseTuple(args, "OOL", &at, &within, &digits)) return nullptr;
        return to_python(residue(value_of(self), box_from(at), from_pair(within), digits));
    });
}

PyObject* run_series(PyObject* self, PyObject* args) {   // z, order, digits
    return guard([&]() -> PyObject* {
        PyObject* z;
        Py_ssize_t order;
        long long digits;
        if (!PyArg_ParseTuple(args, "OnL", &z, &order, &digits)) return nullptr;
        if (order < 0 || digits < 1) throw std::invalid_argument("needs numbers from 1 up");
        const Analytic& f = value_of(self);
        BoxSeries r = Evaluator(f, f.direct(), digits)(box_from(z), (std::size_t)order);
        r.resize((std::size_t)order + 1);
        return list_of(r, [](Box& c) { return to_python(c); });
    });
}

PyMethodDef methods[] = {
    {"locate", run_locate, METH_VARARGS, "All zeros and poles in a rectangle."},
    {"integral", run_integral, METH_VARARGS, "The integral along a path."},
    {"laurent", run_laurent, METH_VARARGS, "The center, first exponent and coefficients."},
    {"laurent_on_circle", run_on_circle, METH_VARARGS, "The coefficients from first to last."},
    {"residue", run_residue, METH_VARARGS, "The residue at a pole."},
    {"series", run_series, METH_VARARGS, "Taylor coefficients that hold for all of a box."},
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"A function for proofs. Made by ashmath/calculus/complex_analysis.py."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_methods, methods},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.Analytic", sizeof(Object), 0, Py_TPFLAGS_DEFAULT, slots};

}  // namespace

bool add_analytic(PyObject* module) {
    return add_type(module, "Analytic", &spec, &analytic_type);
}

}  // namespace ash
