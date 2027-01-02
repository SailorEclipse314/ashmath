// Shared by the files that make up the bridge to Python.
//
// Only Python's stable interface is used, so one build runs on Python 3.8 and
// every later version.
#pragma once

#ifndef Py_GIL_DISABLED
#define Py_LIMITED_API 0x03080000
#endif
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

#include "number.hpp"

namespace ash {

struct PythonError {};   // a Python exception is already set

inline PyObject* check(PyObject* o) {
    if (!o) throw PythonError();
    return o;
}

class Ref {   // owns one reference
public:
    explicit Ref(PyObject* o) : o_(check(o)) {}
    Ref(Ref&& other) noexcept : o_(other.o_) { other.o_ = nullptr; }
    Ref(const Ref&) = delete;
    Ref& operator=(const Ref&) = delete;
    ~Ref() { Py_XDECREF(o_); }
    PyObject* get() const { return o_; }
    PyObject* release() {
        PyObject* o = o_;
        o_ = nullptr;
        return o;
    }

private:
    PyObject* o_;
};

// Run f, turning C++ exceptions into Python ones. No exception may leave C++.
template <class F, class R = PyObject*>
R guard(F f, R failed = nullptr) {
    try {
        return f();
    } catch (const PythonError&) {
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
    } catch (const DivideByZero& e) {
        PyErr_SetString(PyExc_ZeroDivisionError, e.what());
    } catch (const std::length_error& e) {
        PyErr_SetString(PyExc_OverflowError, e.what());
    } catch (const std::range_error& e) {
        PyErr_SetString(PyExc_ArithmeticError, e.what());
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    }
    return failed;
}

[[noreturn]] inline void wrong_type(const char* text) {
    PyErr_SetString(PyExc_TypeError, text);
    throw PythonError();
}

// The list [make(items[0]), make(items[1]), ...].
template <class T, class F>
PyObject* list_of(std::vector<T>& items, F make) {
    Ref list(PyList_New((Py_ssize_t)items.size()));
    for (std::size_t i = 0; i < items.size(); i++)
        PyList_SetItem(list.get(), (Py_ssize_t)i, check(make(items[i])));
    return list.release();
}

// The numbers in a list or tuple.
inline std::vector<double> doubles(PyObject* list) {
    Ref tuple(PySequence_Tuple(list));
    std::vector<double> r;
    for (Py_ssize_t i = 0; i < PyTuple_Size(tuple.get()); i++)
        r.push_back(PyFloat_AsDouble(PyTuple_GetItem(tuple.get(), i)));
    if (PyErr_Occurred()) throw PythonError();
    return r;
}

// Numbers as Python bytes, and bytes as numbers.
template <class T>
PyObject* bytes_of(const std::vector<T>& items) {
    return check(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(items.data()),
                                           (Py_ssize_t)(items.size() * sizeof(T))));
}

inline std::vector<double> from_bytes(PyObject* o) {
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(o, &data, &size)) throw PythonError();
    if ((std::size_t)size % sizeof(double)) throw std::invalid_argument("needs bytes of floats");
    std::vector<double> r((std::size_t)size / sizeof(double));
    if (size) std::memcpy(r.data(), data, (std::size_t)size);
    return r;
}

inline PyObject* not_implemented() {
    Py_INCREF(Py_NotImplemented);
    return Py_NotImplemented;
}

template <class F>
void* slot(F* f) { return reinterpret_cast<void*>(f); }

BigInt from_int(PyObject* o);         // o is an int
PyObject* to_int(const BigInt& x);    // a new reference

// For Num. wrap makes a new one.
bool is_number(PyObject* o);
const Complex& number_value(PyObject* o);
const Complex& number(PyObject* o);    // number_value, or a TypeError
PyObject* wrap(Complex&& z);
PyObject* wrap(Real&& x);
long long precision();                // Num.precision

// Pairs (m, e) of ints, meaning m * 10**e.
Real from_pair(PyObject* pair);
PyObject* to_pair(const Real& x);     // a new reference

// Make the types and add them to the module. False if that failed.
bool add_bigint(PyObject* module);
bool add_number(PyObject* module);
bool add_interval(PyObject* module);
bool add_formula(PyObject* module);
bool add_analytic(PyObject* module);
bool add_matrix(PyObject* module);
bool add_floats(PyObject* module);
bool add_primes(PyObject* module);
bool add_special(PyObject* module);
bool add_zeros(PyObject* module);
bool add_polynomial(PyObject* module);
bool add_algebra(PyObject* module);
bool add_plot(PyObject* module);
bool add_simulations(PyObject* module);
bool add_tape(PyObject* module);
bool add_arrays(PyObject* module);
bool add_float_math(PyObject* module);
bool add_random(PyObject* module);
bool add_waves(PyObject* module);
bool add_chemistry(PyObject* module);
bool add_determinants(PyObject* module);

bool add_functions(PyObject* module, PyMethodDef* methods);
bool add_type(PyObject* module, const char* name, PyType_Spec* spec, PyTypeObject** type);

}  // namespace ash
