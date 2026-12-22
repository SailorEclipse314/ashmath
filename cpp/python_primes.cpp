// Prime number functions for Python ints. They expect sensible arguments;
// ashmath/number_theory/primes.py checks them.

#include "primes.hpp"
#include "python.hpp"

namespace ash {
namespace {

std::uint64_t small_int(PyObject* o) {
    if (!PyLong_Check(o)) wrong_type("needs a whole number");
    std::uint64_t n = PyLong_AsUnsignedLongLong(o);
    if (PyErr_Occurred()) throw PythonError();
    return n;
}

BigInt any_int(PyObject* o) {
    if (!PyLong_Check(o)) wrong_type("needs a whole number");
    return from_int(o);
}

PyObject* run_sieve(PyObject*, PyObject* limit) {
    return guard([&] {
        auto primes = primes_up_to(small_int(limit));
        return list_of(primes, [](std::uint64_t p) { return PyLong_FromUnsignedLongLong(p); });
    });
}

PyObject* run_count(PyObject*, PyObject* o) {
    return guard([&] {
        std::uint64_t n = small_int(o);
        if (n >> 62) throw std::invalid_argument("n must be below 2**62");
        return PyLong_FromUnsignedLongLong(count_primes(n));
    });
}

PyObject* run_is_prime(PyObject*, PyObject* o) {
    return guard([&] {
        BigInt n = any_int(o);
        if (n.digits() > 25) throw std::invalid_argument("n is too big for this test");
        return PyBool_FromLong(is_prime(n));
    });
}

PyObject* run_find_factor(PyObject*, PyObject* o) {
    return guard([&] {
        BigInt n = any_int(o);
        if (n.is_negative() || !n.is_odd() || n.digits() > 77)
            throw std::invalid_argument("n must be odd and have at most 77 digits");
        return to_int(find_factor(n));
    });
}

PyMethodDef methods[] = {
    {"sieve", run_sieve, METH_O, "All primes up to n."},
    {"count_primes", run_count, METH_O, "How many primes there are up to n < 2**62."},
    {"is_prime", run_is_prime, METH_O, "Is n < 3.3 * 10**24 prime?"},
    {"find_factor", run_find_factor, METH_O, "A factor of an odd composite n below 10**77."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_primes(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
