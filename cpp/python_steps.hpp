// Reading the steps of a formula in floats, as ashmath/plotting/drawing.py writes them.
#pragma once

#include "plot.hpp"
#include "python.hpp"

namespace ash {

inline std::size_t index(PyObject* o) {
    std::size_t n = PyLong_AsSize_t(o);
    if (PyErr_Occurred()) throw PythonError();
    return n;
}

inline std::string text(PyObject* o) {
    if (!PyUnicode_Check(o)) wrong_type("needs a string");
    Ref bytes(PyUnicode_AsUTF8String(o));
    return PyBytes_AsString(bytes.get());
}

// A step is (kind, a, b, extra). extra is the value of a constant, or a whole number.
inline FloatStep step_from(PyObject* o) {
    if (!PyTuple_Check(o) || PyTuple_Size(o) != 4) wrong_type("a step is a tuple of 4");
    PyObject *a = PyTuple_GetItem(o, 1), *b = PyTuple_GetItem(o, 2),
             *extra = PyTuple_GetItem(o, 3);
    FloatStep s;
    s.kind = float_step_kind(text(PyTuple_GetItem(o, 0)));
    if (a != Py_None) s.a = index(a);
    if (b != Py_None) s.b = index(b);
    if (s.kind == FloatStep::constant)
        s.value = {PyComplex_RealAsDouble(extra), PyComplex_ImagAsDouble(extra)};
    else if (extra != Py_None)
        s.n = PyLong_AsLongLong(extra);
    if (PyErr_Occurred()) throw PythonError();
    return s;
}

inline std::vector<FloatStep> steps_from(PyObject* list) {
    Ref all(PySequence_Tuple(list));
    std::vector<FloatStep> steps;
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++)
        steps.push_back(step_from(PyTuple_GetItem(all.get(), i)));
    return steps;
}

}  // namespace ash
