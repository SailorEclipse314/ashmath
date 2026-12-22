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

#include <new>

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
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    }
    return failed;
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
PyObject* wrap(Complex&& z);
PyObject* wrap(Real&& x);
long long precision();                // Num.precision

// Make the types and add them to the module. False if that failed.
bool add_bigint(PyObject* module);
bool add_number(PyObject* module);
bool add_formula(PyObject* module);

bool add_type(PyObject* module, const char* name, PyType_Spec* spec, PyTypeObject** type);

}  // namespace ash
