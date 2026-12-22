// The bridge to Python: the module ashmath._native.
//
// Only Python's stable interface is used, so one build runs on Python 3.8 and
// every later version.

#ifndef Py_GIL_DISABLED
#define Py_LIMITED_API 0x03080000
#endif
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <new>
#include <vector>

#include "bigint.hpp"

using ash::BigInt;
using ash::limb;
using ash::Method;

namespace {

struct Object {
    PyObject_HEAD
    BigInt value;
};

PyTypeObject* bigint_type = nullptr;

struct PythonError {};   // a Python exception is already set

PyObject* check(PyObject* o) {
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
    } catch (const ash::DivideByZero& e) {
        PyErr_SetString(PyExc_ZeroDivisionError, e.what());
    } catch (const std::length_error& e) {
        PyErr_SetString(PyExc_OverflowError, e.what());
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    }
    return failed;
}

bool is_bigint(PyObject* o) { return Py_TYPE(o) == bigint_type; }
const BigInt& value_of(PyObject* o) { return reinterpret_cast<Object*>(o)->value; }

PyObject* wrap(BigInt&& x) {
    PyObject* o = check(PyType_GenericAlloc(bigint_type, 0));
    new (&reinterpret_cast<Object*>(o)->value) BigInt(std::move(x));
    return o;
}

// ---------------------------------------------------------------------------
// Converting to and from Python's int
// ---------------------------------------------------------------------------

BigInt from_int(PyObject* o) {
    int overflow;
    long long small = PyLong_AsLongLongAndOverflow(o, &overflow);
    if (!overflow) {
        if (small == -1 && PyErr_Occurred()) throw PythonError();
        return BigInt(small);
    }
    Ref positive(PyNumber_Absolute(o));
    Ref bits(PyObject_CallMethod(positive.get(), "bit_length", nullptr));
    std::size_t n = PyLong_AsSize_t(bits.get()) / 64 + 1;
    Ref bytes(PyObject_CallMethod(positive.get(), "to_bytes", "ns", (Py_ssize_t)(8 * n), "little"));
    const char* data = PyBytes_AsString(bytes.get());
    if (!data) throw PythonError();
    std::vector<std::uint64_t> words(n);
    std::memcpy(words.data(), data, 8 * n);   // every supported computer is little-endian
    BigInt r = BigInt::from_words(words.data(), n);
    return overflow < 0 ? -std::move(r) : r;
}

// Limbs [from, to) of x as an int. powers[k] is 10**(19 * DIRECT * 2**k).
constexpr std::size_t DIRECT = 32;

PyObject* limbs_to_int(const BigInt& x, std::size_t from, std::size_t to,
                       const std::vector<Ref>& powers) {
    if (to - from <= DIRECT) {
        std::uint64_t words[DIRECT + 1] = {};
        std::size_t used = 0;
        for (std::size_t i = to; i-- > from;) {
            limb carry = x[i];
            for (std::size_t j = 0; j < used; j++) {
                ash::Wide t = ash::add_wide(ash::mul_wide(words[j], ash::BASE), carry);
                words[j] = t.lo;
                carry = t.hi;
            }
            if (carry) words[used++] = carry;
        }
        return PyObject_CallMethod(reinterpret_cast<PyObject*>(&PyLong_Type), "from_bytes", "y#s",
                                   reinterpret_cast<const char*>(words), (Py_ssize_t)(8 * used),
                                   "little");
    }
    std::size_t k = 0;
    while ((DIRECT << (k + 1)) < to - from) k++;
    std::size_t middle = from + (DIRECT << k);
    Ref high(limbs_to_int(x, middle, to, powers)), low(limbs_to_int(x, from, middle, powers));
    Ref raised(PyNumber_Multiply(high.get(), powers[k].get()));
    return PyNumber_Add(raised.get(), low.get());
}

PyObject* to_int(PyObject* self) {
    return guard([&] {
        const BigInt& x = value_of(self);
        std::vector<Ref> powers;
        for (std::size_t n = DIRECT; n < x.size(); n *= 2) {
            if (powers.empty()) {
                Ref ten(PyLong_FromLong(10)), exponent(PyLong_FromSize_t(19 * DIRECT));
                powers.emplace_back(PyNumber_Power(ten.get(), exponent.get(), Py_None));
            } else {
                PyObject* last = powers.back().get();
                powers.emplace_back(PyNumber_Multiply(last, last));
            }
        }
        Ref r(limbs_to_int(x, 0, x.size(), powers));
        return x.is_negative() ? PyNumber_Negative(r.get()) : r.release();
    });
}

// A borrowed BigInt, or one converted from an int. Holds neither for other types.
class Operand {
public:
    explicit Operand(PyObject* o) {
        if (is_bigint(o)) {
            value_ = &value_of(o);
        } else if (PyLong_Check(o)) {
            own_ = from_int(o);
            value_ = &own_;
        }
    }
    Operand(const Operand&) = delete;
    Operand& operator=(const Operand&) = delete;
    explicit operator bool() const { return value_ != nullptr; }
    const BigInt& operator*() const { return *value_; }

private:
    BigInt own_;
    const BigInt* value_ = nullptr;
};

PyObject* not_implemented() {
    Py_INCREF(Py_NotImplemented);
    return Py_NotImplemented;
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

template <class F>
PyObject* binary(PyObject* a, PyObject* b, F f) {
    return guard([&]() -> PyObject* {
        Operand x(a), y(b);
        return x && y ? f(*x, *y) : not_implemented();
    });
}

PyObject* add(PyObject* a, PyObject* b) {
    return binary(a, b, [](const BigInt& x, const BigInt& y) { return wrap(x + y); });
}
PyObject* subtract(PyObject* a, PyObject* b) {
    return binary(a, b, [](const BigInt& x, const BigInt& y) { return wrap(x - y); });
}
PyObject* multiply(PyObject* a, PyObject* b) {
    return binary(a, b, [](const BigInt& x, const BigInt& y) { return wrap(x * y); });
}
PyObject* floor_divide(PyObject* a, PyObject* b) {
    return binary(a, b, [](const BigInt& x, const BigInt& y) {
        return wrap(BigInt::divmod(x, y).first);
    });
}
PyObject* remainder(PyObject* a, PyObject* b) {
    return binary(a, b, [](const BigInt& x, const BigInt& y) {
        return wrap(BigInt::divmod(x, y).second);
    });
}
PyObject* divmod(PyObject* a, PyObject* b) {
    return binary(a, b, [](const BigInt& x, const BigInt& y) {
        auto qr = BigInt::divmod(x, y);
        Ref q(wrap(std::move(qr.first))), r(wrap(std::move(qr.second)));
        return PyTuple_Pack(2, q.get(), r.get());
    });
}

PyObject* power(PyObject* a, PyObject* b, PyObject* modulus) {
    if (modulus != Py_None) return not_implemented();
    return binary(a, b, [](const BigInt& x, const BigInt& n) {
        if (n.is_negative()) throw std::invalid_argument("negative power of a BigInt");
        if (x.size() == 0 || (x.size() == 1 && x[0] == 1))   // 0, 1 or -1
            return wrap(n.is_zero() || (x.is_negative() && !n.is_odd()) ? BigInt(1) : BigInt(x));
        if (n.size() > 1 || n.digits() > 12) throw std::length_error("power is too large");
        return wrap(x.power(n.is_zero() ? 0 : n[0]));
    });
}

PyObject* negative(PyObject* self) {
    return guard([&] { return wrap(-value_of(self)); });
}
PyObject* positive(PyObject* self) {
    Py_INCREF(self);
    return self;
}
PyObject* absolute(PyObject* self) {
    return guard([&] { return wrap(value_of(self).abs()); });
}
int nonzero(PyObject* self) { return !value_of(self).is_zero(); }

PyObject* compare(PyObject* a, PyObject* b, int op) {
    return binary(a, b, [op](const BigInt& x, const BigInt& y) {
        int c = BigInt::compare(x, y);
        bool r = op == Py_LT   ? c < 0
                 : op == Py_LE ? c <= 0
                 : op == Py_EQ ? c == 0
                 : op == Py_NE ? c != 0
                 : op == Py_GT ? c > 0
                               : c >= 0;
        return PyBool_FromLong(r);
    });
}

Py_hash_t hash(PyObject* self) {   // equal to the hash of the same int
    const BigInt& x = value_of(self);
    Py_hash_t h = (Py_hash_t)x.hash_magnitude();
    if (x.is_negative()) h = -h;
    return h == -1 ? -2 : h;
}

PyObject* text(PyObject* self) {
    return guard([&] {
        std::string s = value_of(self).str();
        return PyUnicode_FromStringAndSize(s.data(), (Py_ssize_t)s.size());
    });
}

// ---------------------------------------------------------------------------
// The type and the module
// ---------------------------------------------------------------------------

PyObject* create(PyTypeObject*, PyObject* args, PyObject* keywords) {
    return guard([&]() -> PyObject* {
        if (keywords && PyDict_Size(keywords)) {
            PyErr_SetString(PyExc_TypeError, "BigInt() takes no keyword arguments");
            return nullptr;
        }
        PyObject* o = nullptr;
        if (!PyArg_ParseTuple(args, "|O:BigInt", &o)) return nullptr;
        if (!o) return wrap(BigInt());
        if (PyUnicode_Check(o)) {
            Ref stripped(PyObject_CallMethod(o, "strip", nullptr));
            Ref bytes(PyUnicode_AsUTF8String(stripped.get()));
            return wrap(BigInt::parse(PyBytes_AsString(bytes.get()),
                                      (std::size_t)PyBytes_Size(bytes.get())));
        }
        Operand x(o);
        if (x) return wrap(BigInt(*x));
        PyErr_SetString(PyExc_TypeError, "BigInt() needs a whole number or a string of digits");
        return nullptr;
    });
}

void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    reinterpret_cast<Object*>(self)->value.~BigInt();
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

PyObject* isqrt(PyObject* self, PyObject*) {
    return guard([&] { return wrap(value_of(self).isqrt()); });
}

PyObject* digits(PyObject* self, PyObject*) {
    std::size_t n = value_of(self).digits();
    return PyLong_FromSize_t(n ? n : 1);
}

PyObject* reduce(PyObject* self, PyObject*) {   // for pickle and copy
    return guard([&] {
        Ref s(text(self));
        return Py_BuildValue("(O(O))", bigint_type, s.get());
    });
}

// For tests and timing: multiply with a method of your choice.
PyObject* multiply_with(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        int method;
        if (!PyArg_ParseTuple(args, "OOi", &a, &b, &method)) return nullptr;
        Operand x(a), y(b);
        if (!x || !y || method < 0 || method > 3) {
            PyErr_SetString(PyExc_TypeError, "needs two whole numbers and a method from 0 to 3");
            return nullptr;
        }
        return wrap(BigInt::multiply(*x, *y, (Method)method));
    });
}

PyMethodDef methods[] = {
    {"isqrt", isqrt, METH_NOARGS, "The square root, rounded down."},
    {"digits", digits, METH_NOARGS, "How many decimal digits the number has."},
    {"__reduce__", reduce, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

template <class F>
void* slot(F* f) { return reinterpret_cast<void*>(f); }

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"BigInt(x)\n--\n\nA whole number of any size, from an int or a string."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_repr, slot(text)},
    {Py_tp_str, slot(text)},
    {Py_tp_hash, slot(hash)},
    {Py_tp_richcompare, slot(compare)},
    {Py_tp_methods, methods},
    {Py_nb_add, slot(add)},
    {Py_nb_subtract, slot(subtract)},
    {Py_nb_multiply, slot(multiply)},
    {Py_nb_floor_divide, slot(floor_divide)},
    {Py_nb_remainder, slot(remainder)},
    {Py_nb_divmod, slot(divmod)},
    {Py_nb_power, slot(power)},
    {Py_nb_negative, slot(negative)},
    {Py_nb_positive, slot(positive)},
    {Py_nb_absolute, slot(absolute)},
    {Py_nb_bool, slot(nonzero)},
    {Py_nb_int, slot(to_int)},
    {Py_nb_index, slot(to_int)},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.BigInt", sizeof(Object), 0, Py_TPFLAGS_DEFAULT, slots};

PyMethodDef functions[] = {
    {"_multiply_with", multiply_with, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef definition = {PyModuleDef_HEAD_INIT, "ashmath._native",
                          "The compiled core of ashmath.", -1, functions,
                          nullptr, nullptr, nullptr, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__native() {
    PyObject* module = PyModule_Create(&definition);
    if (!module) return nullptr;
    PyObject* type = PyType_FromSpec(&spec);
    if (!type) {
        Py_DECREF(module);
        return nullptr;
    }
    bigint_type = reinterpret_cast<PyTypeObject*>(type);
    Py_INCREF(type);   // one reference for bigint_type, one for the module
    if (PyModule_AddObject(module, "BigInt", type) < 0) {
        Py_DECREF(type);
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
