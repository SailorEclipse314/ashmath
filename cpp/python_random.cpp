// Random numbers for ashmath/core/randomness.py: the Mersenne Twister of M. Matsumoto and T. Nishimura (1998),
// which gives the same numbers for the same seed on every computer. And the greatest common divisor of small ints.

#include <vector>

#include "float_math.hpp"
#include "python.hpp"

namespace ash {
namespace {

constexpr int N = 624, M = 397;

struct Twister {
    std::uint32_t state[N];
    int at;
    double waiting;        // the second of two normal numbers
    bool has_waiting;

    void start(std::uint32_t s) {
        state[0] = s;
        for (int i = 1; i < N; i++) state[i] = 1812433253u * (state[i - 1] ^ state[i - 1] >> 30) + (std::uint32_t)i;
        at = N;
        has_waiting = false;
    }
    void start(const std::uint32_t* key, std::size_t length) {
        start(19650218u);
        std::size_t i = 1, j = 0;
        for (std::size_t k = length > N ? length : N; k; k--) {
            state[i] = (state[i] ^ (state[i - 1] ^ state[i - 1] >> 30) * 1664525u) + key[j] + (std::uint32_t)j;
            if (++i >= N) state[0] = state[N - 1], i = 1;
            if (++j >= length) j = 0;
        }
        for (int k = N - 1; k; k--) {
            state[i] = (state[i] ^ (state[i - 1] ^ state[i - 1] >> 30) * 1566083941u) - (std::uint32_t)i;
            if (++i >= N) state[0] = state[N - 1], i = 1;
        }
        state[0] = 0x80000000u;
    }
    std::uint32_t next() {
        if (at >= N) {
            for (int k = 0; k < N; k++) {
                std::uint32_t y = (state[k] & 0x80000000u) | (state[(k + 1) % N] & 0x7fffffffu);
                state[k] = state[(k + M) % N] ^ y >> 1 ^ (y & 1 ? 0x9908b0dfu : 0u);
            }
            at = 0;
        }
        std::uint32_t y = state[at++];
        y ^= y >> 11;
        y ^= y << 7 & 0x9d2c5680u;
        y ^= y << 15 & 0xefc60000u;
        return y ^ y >> 18;
    }
    double part() {        // from 0 to 1, without 1
        std::uint32_t a = next() >> 5, b = next() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }
    double normal() {      // two at a time, by G. Box and M. Muller (1958)
        if (has_waiting) {
            has_waiting = false;
            return waiting;
        }
        double turn = part() * 2 * flt::PI, size = flt::sqrt(-2 * flt::log(1 - part())), s, c;
        flt::sin_cos(turn, s, c);
        waiting = s * size;
        has_waiting = true;
        return c * size;
    }
};

struct Object {
    PyObject_HEAD
    Twister twister;
};

PyTypeObject* twister_type = nullptr;
Twister& of(PyObject* self) { return reinterpret_cast<Object*>(self)->twister; }

PyObject* create(PyTypeObject* type, PyObject*, PyObject*) {
    return guard([&] {
        PyObject* o = check(PyType_GenericAlloc(type, 0));
        of(o).start(5489u);
        return o;
    });
}
void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

PyObject* start(PyObject* self, PyObject* o) {   // from bytes, 4 for each number
    return guard([&]() -> PyObject* {
        char* data;
        Py_ssize_t size;
        if (PyBytes_AsStringAndSize(o, &data, &size)) return nullptr;
        std::vector<std::uint32_t> key((std::size_t)size / 4);
        if (key.empty()) throw std::invalid_argument("the key needs at least 4 bytes");
        std::memcpy(key.data(), data, key.size() * 4);
        of(self).start(key.data(), key.size());
        Py_RETURN_NONE;
    });
}
PyObject* get_state(PyObject* self, PyObject*) {
    return check(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(&of(self)), sizeof(Twister)));
}
PyObject* set_state(PyObject* self, PyObject* o) {
    return guard([&]() -> PyObject* {
        char* data;
        Py_ssize_t size;
        if (PyBytes_AsStringAndSize(o, &data, &size)) return nullptr;
        if (size != sizeof(Twister)) throw std::invalid_argument("this isn't the state of a generator");
        Twister t;
        std::memcpy(&t, data, sizeof t);
        if (t.at < 0 || t.at > N) throw std::invalid_argument("this isn't the state of a generator");
        of(self) = t;
        Py_RETURN_NONE;
    });
}
PyObject* random(PyObject* self, PyObject*) { return PyFloat_FromDouble(of(self).part()); }

PyObject* random_bits(PyObject* self, PyObject* o) {
    return guard([&]() -> PyObject* {
        long long k = PyLong_AsLongLong(o);
        if (k == -1 && PyErr_Occurred()) return nullptr;
        if (k < 0) throw std::invalid_argument("the number of bits must be 0 or more");
        if (k == 0) return PyLong_FromLong(0);
        Twister& t = of(self);
        if (k <= 32) return PyLong_FromUnsignedLong(t.next() >> (32 - k));
        std::vector<std::uint32_t> words((std::size_t)((k + 31) / 32));
        for (auto& w : words) {
            w = t.next();
            if (k < 32) w >>= 32 - k;
            k -= 32;
        }
        return PyObject_CallMethod(reinterpret_cast<PyObject*>(&PyLong_Type), "from_bytes", "y#s",
                                   reinterpret_cast<const char*>(words.data()), (Py_ssize_t)(4 * words.size()), "little");
    });
}

PyObject* gauss(PyObject* self, PyObject* args, PyObject* keywords) {
    static const char* names[] = {"mu", "sigma", nullptr};
    double mean = 0, spread = 1;
    if (!PyArg_ParseTupleAndKeywords(args, keywords, "|dd:gauss", const_cast<char**>(names), &mean, &spread)) return nullptr;
    return PyFloat_FromDouble(mean + of(self).normal() * spread);
}
PyObject* uniform(PyObject* self, PyObject* args) {
    double a, b;
    if (!PyArg_ParseTuple(args, "dd:uniform", &a, &b)) return nullptr;
    return PyFloat_FromDouble(a + (b - a) * of(self).part());
}

PyMethodDef methods[] = {
    {"_start", start, METH_O, nullptr},
    {"_state", get_state, METH_NOARGS, nullptr},
    {"_set_state", set_state, METH_O, nullptr},
    {"random", random, METH_NOARGS, "A float from 0 to 1, without 1."},
    {"getrandbits", random_bits, METH_O, "A whole number with this many random bits."},
    {"gauss", reinterpret_cast<PyCFunction>(slot(gauss)), METH_VARARGS | METH_KEYWORDS, "A normal number with this mean and standard deviation."},
    {"uniform", uniform, METH_VARARGS, "A float between a and b."},
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"Random numbers, without a seed yet."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_methods, methods},
    {0, nullptr},
};
PyType_Spec spec = {"ashmath._native.Twister", sizeof(Object), 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, slots};

// The greatest common divisor of two ints below 2**64, or None if one is larger.
PyObject* small_gcd(PyObject*, PyObject* args) {
    PyObject *x, *y;
    if (!PyArg_ParseTuple(args, "OO", &x, &y)) return nullptr;
    unsigned long long n[2];
    for (int i = 0; i < 2; i++) {
        PyObject* o = i ? y : x;
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (overflow > 0) {
            n[i] = PyLong_AsUnsignedLongLong(o);
            if (n[i] == (unsigned long long)-1 && PyErr_Occurred()) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
        } else if (overflow < 0) {
            Py_RETURN_NONE;
        } else {
            if (v == -1 && PyErr_Occurred()) return nullptr;
            n[i] = v < 0 ? 0 - (unsigned long long)v : (unsigned long long)v;
        }
    }
    while (n[1]) {
        unsigned long long r = n[0] % n[1];
        n[0] = n[1];
        n[1] = r;
    }
    return PyLong_FromUnsignedLongLong(n[0]);
}

PyMethodDef functions[] = {
    {"small_gcd", small_gcd, METH_VARARGS, "The greatest common divisor of two ints below 2**64, or None."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_random(PyObject* module) {
    return add_type(module, "Twister", &spec, &twister_type) && add_functions(module, functions);
}

}  // namespace ash
