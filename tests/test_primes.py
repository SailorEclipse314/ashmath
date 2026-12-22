"""Checks the prime functions in C++ against the Python versions.

Run: python tests/test_primes.py [names of tests]
"""

import random
import sys

from test_number import BUILT, compiled, in_python, python

a = compiled


def both(name, n):
    ours = getattr(a, name)(n)
    right = in_python(getattr(python, name), n)
    assert ours == right, f"{name}({n}): C++ gives {ours}, Python gives {right}"
    return ours


def test_sieve():
    for n in list(range(-2, 300)) + [65535, 65536, 65537, 65538, 131073, 10**6, 3_000_017]:
        both("sieve", n)


def test_counting():
    rng = random.Random(1)
    for n in list(range(-1, 1500)) + [p * p + d for p in (97, 101, 997) for d in (-1, 0, 1)]:
        both("primepi", n)
    for _ in range(300):
        both("primepi", rng.randrange(10 ** rng.randint(4, 7)))
    both("primepi", 123_456_789)
    for n, count in [(10**9, 50847534), (10**10, 455052511), (10**11, 4118054813),
                     (10**12, 37607912018), (2**40, 41203088796)]:
        assert a.primepi(n) == count


def test_testing():
    rng = random.Random(2)
    for n in list(range(-5, 50_000)) + [3215031751, 3825123056546413051, 2**61 - 1, 2**64 - 59,
                                        2**64 + 13, 318665857834031151167461, 10**24 + 7,
                                        3317044064679887385961980, 3317044064679887385961981]:
        both("isprime", n)
    for _ in range(5000):
        both("isprime", rng.randrange(10 ** rng.randint(5, 26)) | 1)
    for _ in range(300):                       # products of two primes of the same size
        size = rng.randint(3, 12)
        p, q = a.nextprime(rng.randrange(10**size)), a.nextprime(rng.randrange(10**size))
        assert not a.isprime(p * q) and a.isprime(p) and a.isprime(q)


def test_factoring():
    rng = random.Random(3)
    for n in range(-3, 3000):
        both("factorint", n)
    for _ in range(200):
        primes = [a.nextprime(rng.randrange(10 ** rng.randint(1, 9))) for _ in range(rng.randint(1, 7))]
        n, right = 1, {}
        for p in primes:
            n *= p
            right[p] = right.get(p, 0) + 1
        ours = a.factorint(n)
        assert ours == right and list(ours) == sorted(ours), n
    p, q = 1_000_000_007, 2_147_483_647
    for n, right in [(p**2, {p: 2}), (p**3 * q, {p: 3, q: 1}), (p**5, {p: 5}),
                     (1_000_000_000_039 * 999_999_999_989, {999_999_999_989: 1, 1_000_000_000_039: 1})]:
        assert a.factorint(n) == right


def test_bad_arguments():
    native = compiled._native
    for f in [lambda: native.sieve(-1), lambda: native.sieve(2**64), lambda: native.sieve("5"),
              lambda: native.count_primes(2**62), lambda: native.is_prime(10**25),
              lambda: native.is_prime(2.0), lambda: native.find_factor(10),
              lambda: native.find_factor(-9), lambda: native.find_factor(10**77 + 1)]:
        try:
            f()
        except (TypeError, ValueError, OverflowError):
            continue
        raise AssertionError("bad arguments went through")


if __name__ == "__main__":
    if not BUILT:
        sys.exit("The C++ core is not built. Run: pip install -e .")
    for name, test in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) == 1 or name in sys.argv):
            test()
            print("ok", name, flush=True)
