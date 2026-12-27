"""Exact matrices over a field, as tuples of rows of the field's own values, and sums of roots of unity.

The matrices here have many zeros, so products leave them out.
"""

from functools import lru_cache

from ..abstract_algebra.fields import _Cyclotomic, CyclotomicField
from ..abstract_algebra.rings import QQ, ZZ
from ..core.integers import _gcd
from ..core.functions import cos, pi, sin
from ..core.num import Num
from ..core.polynomial import _Q

__all__ = []


def _identity(K, n):
    return tuple(tuple(K._one if i == j else K._zero for j in range(n)) for i in range(n))


def _multiply(K, a, b):
    add, mul, zero, width = K._add, K._mul, K._zero, len(b[0]) if b else 0
    rows = [[(j, y) for j, y in enumerate(row) if y != zero] for row in b]
    out = []
    for row in a:
        new = [zero] * width
        for k, x in enumerate(row):
            if x != zero:
                for j, y in rows[k]:
                    new[j] = add(new[j], mul(x, y))
        out.append(tuple(new))
    return tuple(out)


def _plus(K, a, b):
    return tuple(tuple(K._add(x, y) for x, y in zip(r, s)) for r, s in zip(a, b))


def _scaled(K, a, c):
    return tuple(tuple(K._mul(c, x) if x != K._zero else x for x in r) for r in a)


def _transposed(a):
    return tuple(zip(*a))


def _reduced(K, rows):
    """(the reduced rows that aren't 0, the place of the first 1 in each)"""
    zero, rows, places = K._zero, [list(r) for r in rows], []
    width, done = len(rows[0]) if rows else 0, 0
    for c in range(width):
        k = next((i for i in range(done, len(rows)) if rows[i][c] != zero), None)
        if k is None:
            continue
        rows[done], rows[k] = rows[k], rows[done]
        back = K._inverse(rows[done][c])
        top = rows[done] = [K._mul(back, x) if x != zero else x for x in rows[done]]
        used = [(j, x) for j, x in enumerate(top) if x != zero]
        for i, row in enumerate(rows):
            f = row[c]
            if i != done and f != zero:
                f = K._neg(f)
                for j, x in used:
                    row[j] = K._add(row[j], K._mul(f, x))
        places.append(c)
        done += 1
        if done == len(rows):
            break
    return rows[:done], places


def _kernel(K, rows, width):
    """A basis of the vectors v with rows v = 0."""
    rows, places = _reduced(K, rows)
    out = []
    for c in range(width):
        if c not in places:
            v = [K._zero] * width
            v[c] = K._one
            for row, p in zip(rows, places):
                v[p] = K._neg(row[c])
            out.append(tuple(v))
    return out


def _inverse(K, a):
    """The inverse, or None."""
    n = len(a)
    rows, places = _reduced(K, [tuple(r) + tuple(s) for r, s in zip(a, _identity(K, n))])
    return tuple(tuple(r[n:]) for r in rows) if places == list(range(n)) else None


# ---------------------------------------------------------------------------
# The field with the n-th roots of unity. n is never 2 modulo 4, as Q(z_2m) = Q(z_m) for an odd m, and n = 1 is QQ.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _cyclotomic_field(n):
    if n % 4 == 2:
        n //= 2
    return QQ if n == 1 else CyclotomicField(n)


def _level(K):
    """The n for this field, or None if it is another one."""
    return 1 if K is QQ else K.n if isinstance(K, _Cyclotomic) else None


def _root(K, n, k):
    """exp(2 pi i k/n) in the field K, which must have it."""
    m = _level(K)
    k, sign = k % n, 1
    common = _gcd(n, k) if k else n
    n, k = n // common, k // common
    if m % n:                                            # n is twice an odd number, and m is odd: -exp(...) is a root of 1 of order n/2
        n //= 2
        k, sign = k * (n + 1) // 2, -1
    if m == 1:
        return sign
    x = K._power(K._multiple(1), k * (m // n) % m)
    return x if sign == 1 else K._neg(x)


def _from_powers(K, n, powers):
    """The sum of c * exp(2 pi i k/n) for {k: c}, in K."""
    total = K._zero
    for k, c in powers.items():
        if c:
            total = K._add(total, K._mul(K._read(c), _root(K, n, k)))
    return total


def _lifted(K, L, a):
    """The value a of K in the bigger field L."""
    if K == L:
        return a
    if K is QQ:
        return L._read(a)
    return _from_powers(L, _level(K), dict(enumerate(a)))


@lru_cache(maxsize=256)
def _coordinates_in(n, m):
    """How to write elements of Q(z_n) with those of Q(z_m), for m that divides n: (rows, places) for `_descended`."""
    L, K = _cyclotomic_field(n), _cyclotomic_field(m)
    size, small = 1 if L is QQ else L.degree, 1 if K is QQ else K.degree

    def full(a):
        return [a] if L is QQ else list(a) + [0] * (size - len(a))
    columns = [full(_root(L, _level(K), k)) for k in range(small)]
    rows = [[columns[j][i] for j in range(small)] + [int(i == k) for k in range(size)] for i in range(size)]
    return [r[small:] for r in _reduced(QQ, rows)[0]], small


def _descended(L, K, a):
    """The value a of L in the smaller field K, or None if it isn't in there."""
    if K == L:
        return a
    rows, small = _coordinates_in(_level(L), _level(K))
    size = 1 if L is QQ else L.degree
    a = [a] if L is QQ else list(a) + [0] * (size - len(a))
    out = []
    for row in rows:
        total = 0
        for x, y in zip(row, a):
            if x and y:
                total = QQ._add(total, QQ._mul(x, y))
        out.append(total)
    if any(out[small:]):
        return None
    return out[0] if K is QQ else K.polynomials._trim(out[:small])


def _smallest_field(values):
    """The smallest cyclotomic field with these sums of roots of unity, each (n, tuple of coefficients), and what they are in it."""
    n = 1
    for m, _ in values:
        n = n * m // _gcd(n, m)
    L = _cyclotomic_field(n)
    n = _level(L)
    found = [_from_powers(L, m, dict(enumerate(v))) for m, v in values]
    for m in range(1, n + 1):
        if n % m == 0 and m % 4 != 2:
            K = _cyclotomic_field(m)
            small = []
            for a in found:
                b = _descended(L, K, a)
                if b is None:
                    break
                small.append(b)
            else:
                return K, small


def _joined(K, L):
    """The smallest field that has both."""
    if K == L:
        return K
    m, n = _level(K), _level(L)
    if m and n:
        return _cyclotomic_field(m * n // _gcd(m, n))
    if K is QQ and L.characteristic() == 0:
        return L
    if L is QQ and K.characteristic() == 0:
        return K
    raise ValueError(f"no field is known that has both {K} and {L}")


def _to_num(K, a):
    """The value as a Num."""
    if K is QQ or K is ZZ:
        return Num(a) if isinstance(a, int) else _Q.of(a).num()
    n = _level(K)
    if n is None:
        if not hasattr(K, "roots"):
            raise ValueError(f"the elements of {K} aren't ordinary numbers")
        return K(a).num()
    old = Num.precision
    Num.precision = old + 10
    try:
        total = Num(0)
        for k, c in enumerate(a):
            if c:
                total += _Q.of(c).num() * _unit(n, k, Num.precision)
    finally:
        Num.precision = old
    small = Num(10) ** (-old - 5)
    return Num(total.real if abs(total.real) > small else 0, total.imag if abs(total.imag) > small else 0) + 0


@lru_cache(maxsize=1024)
def _unit(n, k, digits):
    """exp(2 pi i k/n) with this many digits, which must be Num.precision."""
    angle = 2 * pi() * k / n
    return Num(cos(angle), sin(angle))
