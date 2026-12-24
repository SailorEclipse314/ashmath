"""Whole numbers of quadratic fields, such as the Gaussian integers a + b*i."""

from ..core.integers import _gcd, _isqrt
from ..core.precision import _whole_number
from ..number_theory.primes import factorint
from .modular import sqrt_mod
from .polynomial_rings import _join
from .rings import QQ, ZZ, Ring, RingElement

__all__ = ["QuadraticIntegers", "fundamental_unit", "class_number"]

# The d where the norm makes division with remainder work
_EUCLIDEAN = (-11, -7, -3, -2, -1, 2, 3, 5, 6, 7, 11, 13, 17, 19, 21, 29, 33, 37, 41, 57, 73)


def _squarefree_part(d):
    """d without its square factors: 12 becomes 3."""
    if d == 0:
        return 0
    out = 1
    for p, e in factorint(d).items():
        if e % 2:
            out *= p
    return out


class QuadraticIntegers(Ring):
    """The algebraic integers of the field with sqrt(d) in it.

    Parameters
    ----------
    d : int
        A whole number that isn't a square.

    Raises
    ------
    ValueError
        If d is a square.

    See Also
    --------
    QuadraticField : The field.
    class_number, fundamental_unit : Two numbers that describe it.

    Notes
    -----
    .generator is sqrt(d), or (1 + sqrt(d))/2 if d leaves remainder 1 when divided by 4.
    QuadraticIntegers(-1) are the Gaussian integers and QuadraticIntegers(-3) the Eisenstein
    integers.

    Factoring and gcd work for the d where the norm gives a division with remainder. is_euclidean()
    says if it does.

    Examples
    --------
    >>> Z = QuadraticIntegers(-1)
    >>> i = Z.generator
    >>> (2 + i) * (2 - i)
    5
    >>> (3 + 4*i).norm()
    25
    >>> Z(5).factor()
    (-i, [(1 + 2*i, 1), (2 + i, 1)])
    >>> Z.units()
    [1, -1, i, -i]
    """

    _zero, _one = (0, 0), (1, 0)

    def __init__(self, d):
        self.d = _squarefree_part(_whole_number(d, "QuadraticIntegers"))
        if self.d in (0, 1):
            raise ValueError(f"the square root of {d} is a whole number already")
        self._half = self.d % 4 == 1
        self._constant = (self.d - 1) // 4 if self._half else self.d     # w**2 = this (+ w)
        self.name = "i" if self.d == -1 else "w" if self._half else f"sqrt({self.d})"

    def _key(self):
        return self.d

    @property
    def generator(self):
        """The number that makes the others: sqrt(d) or (1 + sqrt(d))/2."""
        return RingElement(self, (0, 1))

    def _read(self, x):
        if isinstance(x, RingElement):
            if x.ring == self:
                return x.value
            if getattr(x.ring, "d", None) == self.d and not isinstance(x.ring, QuadraticIntegers):
                a, b = (tuple(x.value) + (0, 0))[:2]          # from QuadraticField
                if self._half:
                    a, b = QQ._sub(a, b), QQ._mul(2, b)
                return ZZ._read(a), ZZ._read(b)
        if isinstance(x, (tuple, list)):
            if len(x) != 2:
                raise ValueError("this needs two parts")
            return ZZ._read(x[0]), ZZ._read(x[1])
        return ZZ._read(x), 0

    def _add(self, a, b):
        return a[0] + b[0], a[1] + b[1]

    def _neg(self, a):
        return -a[0], -a[1]

    def _mul(self, a, b):
        both = a[1] * b[1]
        return (a[0] * b[0] + both * self._constant,
                a[0] * b[1] + a[1] * b[0] + (both if self._half else 0))

    def _bar(self, a):
        return (a[0] + a[1], -a[1]) if self._half else (a[0], -a[1])

    def _norm(self, a):
        return self._mul(a, self._bar(a))[0]

    def _inverse(self, a):
        n = self._norm(a)
        if n not in (1, -1):
            raise ZeroDivisionError(f"{self._text(a)} has no inverse in {self}")
        c = self._bar(a)
        return c[0] * n, c[1] * n

    def _divide(self, a, b):
        n = self._norm(b)
        c = self._mul(a, self._bar(b))
        if not n or c[0] % n or c[1] % n:
            raise ZeroDivisionError(f"{self._text(a)} is not a multiple of {self._text(b)}")
        return c[0] // n, c[1] // n

    def _divmod(self, a, b):
        n = self._norm(b)
        if not n:
            raise ZeroDivisionError("division by zero")
        if self.d not in _EUCLIDEAN:
            raise TypeError(f"{self} has no division with remainder by the norm")
        c = self._mul(a, self._bar(b))
        if n < 0:
            c, m = self._neg(c), -n
        else:
            m = n
        near = (2 * c[0] + m) // (2 * m), (2 * c[1] + m) // (2 * m)
        best = None
        reach = 0
        while best is None:                          # go outwards until one is good enough
            for i in range(-reach, reach + 1):
                for j in range(-reach, reach + 1):
                    if max(abs(i), abs(j)) == reach:
                        q = near[0] + i, near[1] + j
                        r = self._sub(a, self._mul(q, b))
                        size = abs(self._norm(r))
                        if size < m and (best is None or size < best[0]):
                            best = size, q, r
            reach += 1
        return best[1], best[2]

    def _nice_unit(self, a):
        """Among the few numbers that differ by a unit, a favorite."""
        if a == self._zero:
            return self._one
        if self.d > 0:
            return self._one if a > (0, 0) else self._neg(self._one)
        # the one with the biggest first part, and a second part not below 0
        def rank(u):
            x = self._mul(a, u)
            return x[1] >= 0 and x[0] > 0, x[0]
        return max((u.value for u in self.units()), key=rank)

    def _factor(self, a):
        if a == self._zero:
            raise ValueError("0 has no factorization")
        if self.d not in _EUCLIDEAN:
            raise TypeError(f"can't factor in {self}: factors need not be unique there")
        out = []
        for p in factorint(abs(self._norm(a))):
            for f in self._over(p):
                k = 0
                while True:
                    try:
                        a = self._divide(a, f)
                    except ZeroDivisionError:
                        break
                    k += 1
                if k:
                    out.append((f, k))
        return a, sorted(out, key=lambda t: (abs(self._norm(t[0])), t[0]))

    def _over(self, p):
        """The primes of the ring that divide the prime number p."""
        # a root of the polynomial of w modulo p, if there is one
        t = 1 if self._half else 0
        if p == 2:
            r = next((r for r in (0, 1) if (r * r - t * r - self._constant) % 2 == 0), None)
        else:
            try:
                r = (t + sqrt_mod(t + 4 * self._constant, p)) * (p + 1) // 2 % p
            except ValueError:
                r = None
        if r is None:
            return [(p, 0)]
        f = self._xgcd((p, 0), (-r, 1))[0]
        g = self._bar(f)
        g = self._mul(g, self._nice_unit(g))
        try:                                        # the same but for a unit?
            self._inverse(self._divide(f, g))
            return [f]
        except ZeroDivisionError:
            return [f, g]

    def _order_of(self, a):
        x, n = a, 1
        while x != self._one:
            x, n = self._mul(x, a), n + 1
            if n > 6:
                raise ValueError(f"no power of {self._text(a)} is 1")
        return n

    def _as_int(self, a):
        if a[1]:
            raise TypeError(f"{self._text(a)} is not a whole number")
        return a[0]

    def _part(self, a, k):
        return RingElement(ZZ, a[k])

    def _text(self, a):
        parts = [str(a[0])] if a[0] or not a[1] else []
        if a[1]:
            parts.append({1: "", -1: "-"}.get(a[1], f"{a[1]}*") + self.name)
        return _join(parts)

    def _element_norm(self, a):
        """The product of it and its conjugate."""
        return RingElement(ZZ, self._norm(a))

    def _element_trace(self, a):
        """The sum of it and its conjugate."""
        return RingElement(ZZ, self._add(a, self._bar(a))[0])

    def _element_conjugate(self, a):
        """The same with -sqrt(d) in place of sqrt(d)."""
        return RingElement(self, self._bar(a))

    def _element_num(self, a):
        """Its value as a Num."""
        from ..core.functions import sqrt
        from ..core.num import Num
        root = sqrt(Num(self.d))
        return a[0] + a[1] * ((1 + root) / 2 if self._half else root)

    def units(self):
        """The numbers with an inverse, for d < 0. For d > 0 there are infinitely
        many: 1, -1 and those times powers of the fundamental_unit()."""
        if self.d > 0:
            raise ValueError("there are infinitely many units: fundamental_unit() makes them")
        one = [(1, 0), (-1, 0)]
        if self.d == -1:
            one += [(0, 1), (0, -1)]
        if self.d == -3:
            one += [(0, 1), (0, -1), (1, -1), (-1, 1)]
        return [RingElement(self, u) for u in one]

    def fundamental_unit(self):
        """For d > 0, the smallest unit above 1."""
        if self.d < 0:
            raise ValueError("this is for d > 0")
        t, u, half = _unit(self.d)
        if self._half:                                # (t + u sqrt(d))/2
            t, u = (t, u) if half else (2 * t, 2 * u)
            return RingElement(self, ((t - u) // 2, u))
        return RingElement(self, (t, u))

    def discriminant(self):
        """The discriminant of the field: d or 4*d."""
        return self.d if self._half else 4 * self.d

    def class_number(self):
        """How far factoring is from being unique: 1 means that it is."""
        return class_number(self.d)

    def is_euclidean(self):
        """Is there a division with remainder that uses the norm?"""
        return self.d in _EUCLIDEAN

    def is_integral_domain(self):
        return True

    def is_principal(self):
        """Is every ideal made by one element? Then factoring is unique."""
        return self.class_number() == 1

    def characteristic(self):
        """How often you add 1 to get 0. That never happens here, so it is 0."""
        return 0

    def __repr__(self):
        return {-1: "ZZ[i]"}.get(self.d, f"ZZ[{self.name}]" if not self._half
                                 else f"ZZ[(1 + sqrt({self.d}))/2]")


def _unit(d):
    """(t, u, half): the smallest unit above 1 of QQ(sqrt(d)) is t + u*sqrt(d),
    or half of that. From the continued fraction."""
    # that of (P + sqrt(D))/Q, where D = d, with w = (1 + sqrt(d))/2 if d = 1 mod 4
    half = d % 4 == 1
    P, Q = (1, 2) if half else (0, 1)
    first = Q
    root = _isqrt(d)
    p0, p1, q0, q1 = 0, 1, 1, 0
    while True:
        a = (P + root) // Q
        p0, p1 = p1, a * p1 + p0
        q0, q1 = q1, a * q1 + q0
        P = a * Q - P
        Q = (d - P * P) // Q
        if Q == first:
            break
    # p1 - q1*w has norm 1 or -1, so its conjugate is the unit
    if half:
        return 2 * p1 - q1, q1, True
    return p1, q1, False


def fundamental_unit(d):
    """The smallest unit above 1 of the ring QuadraticIntegers(d).

    Parameters
    ----------
    d : int
        A whole number above 0 that isn't a square.

    Returns
    -------
    RingElement
        The unit.

    Raises
    ------
    ValueError
        If d is negative or a square.

    See Also
    --------
    pell : Solves ``x**2 - d*y**2 = n``.

    Notes
    -----
    Its powers give all solutions of ``x**2 - d*y**2 = 1`` and of ``x**2 - d*y**2 = -1``.

    Examples
    --------
    >>> fundamental_unit(2)
    1 + sqrt(2)
    >>> fundamental_unit(7)
    8 + 3*sqrt(7)
    """
    return QuadraticIntegers(d).fundamental_unit()


def class_number(d):
    """The class number of the field with sqrt(d) in it.

    Parameters
    ----------
    d : int
        A whole number that isn't a square.

    Returns
    -------
    int
        1 if its whole numbers factor in only one way. The larger it is, the further they are
        from that.

    Raises
    ------
    ValueError
        If d is a square.

    See Also
    --------
    QuadraticIntegers : Those whole numbers.

    Notes
    -----
    It is found by counting quadratic forms.

    Examples
    --------
    >>> class_number(-5)
    2
    >>> class_number(-163)
    1
    """
    d = _squarefree_part(_whole_number(d, "class_number"))
    if d in (0, 1):
        raise ValueError("class_number needs a d that is not a square")
    D = d if d % 4 == 1 else 4 * d
    if D < 0:
        # the reduced forms a x**2 + b x y + c y**2: |b| <= a <= c
        count, b = 0, D % 2
        while 3 * b * b <= -D:
            ac = (b * b - D) // 4
            a = max(b, 1)
            while a * a <= ac:
                if ac % a == 0:
                    c = ac // a
                    count += 1 if b == 0 or b == a or a == c else 2
                a += 1
            b += 2
        return count                                 # D is fundamental: all are primitive
    root = _isqrt(D)
    forms = set()
    for b in range(1 if D % 2 else 2, root + 1, 2):
        ac = (D - b * b) // 4
        for a in range(1, ac + 1):
            if ac % a == 0 and root - b < 2 * a <= root + b:
                forms.add((a, b, -ac // a))
                forms.add((-a, b, ac // a))
    cycles = 0
    while forms:
        cycles += 1
        a, b, c = start = forms.pop()
        while True:                                  # to the next form of the cycle
            size = 2 * abs(c)
            b = root - (root + b) % size
            a, c = c, (b * b - D) // (4 * c)
            if (a, b, c) == start:
                break
            forms.discard((a, b, c))
    # forms can tell a unit of norm -1 from its absence, fields can't
    t, u, half = _unit(d)
    return cycles if t * t - d * u * u < 0 else cycles // 2
