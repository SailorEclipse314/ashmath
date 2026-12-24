"""Finite fields and number fields."""

from ..core.integers import _gcd, _isqrt
from ..core.num import Num
from ..core.polynomial import _Q
from ..core.precision import _whole_number
from ..number_theory.arithmetic_functions import divisors
from ..number_theory.primes import factorint, nextprime
from .factoring import is_irreducible_finite, primitive
from .modular import _log, _order_from, primitive_root
from .polynomial_rings import _OneVariable, cyclotomic_polynomial
from .rings import QQ, ZZ, IntegersMod, Ring, RingElement, _simplify

__all__ = ["GF", "NumberField", "QuadraticField", "CyclotomicField", "splitting_field",
           "minimal_polynomial"]

_MOST_FOR_TABLES = 2 ** 16


# ---------------------------------------------------------------------------
# Finite fields. An element of GF(p**n) is the int whose digits in base p are
# its coefficients. In fields that aren't too big, a table of the powers of a
# generator g turns products into sums, and sums into a look at the table of
# the k with g**k = 1 + g**i (Zech's logarithms).
# ---------------------------------------------------------------------------

_fields = {}


def GF(q, name="a", modulus=None):
    """The finite field with q elements.

    Parameters
    ----------
    q : int
        A power of a prime.
    name : str, optional
        The name of the generator.
    modulus : function or RingElement, optional
        The polynomial that the generator is a root of. It must have the right degree and no
        factors.

    Returns
    -------
    Ring
        The field. .generator is its generator and .modulus the polynomial.

    Raises
    ------
    ValueError
        If q isn't a power of a prime, or modulus can't be used.

    See Also
    --------
    IntegersMod : The same if q is a prime.
    NumberField : Fields with infinitely many elements.

    Notes
    -----
    An element has minimal_polynomial(), trace(), norm(), frobenius() and log(). Up to 65536
    elements, the powers of the generator are all elements but 0.

    Examples
    --------
    >>> F = GF(9)
    >>> a = F.generator
    >>> F.modulus
    x**2 + x + 2
    >>> a**2
    2*a + 1
    >>> a.order()
    8
    >>> F.elements()
    [0, 1, 2, a, a + 1, a + 2, 2*a, 2*a + 1, 2*a + 2]
    """
    q = _whole_number(q, "GF")
    parts = factorint(q) if q > 1 else {}
    if len(parts) != 1:
        raise ValueError(f"there is no field with {q} elements: it must be a power of a prime")
    (p, n), = parts.items()
    base = _OneVariable(IntegersMod(p), "x")
    chosen = None if modulus is None else base(modulus).value
    key = q, name, chosen
    if key not in _fields:
        if n == 1 and modulus is None:
            _fields[key] = _PrimeField(p)
        else:
            if chosen is not None and (len(chosen) != n + 1 or
                                       not is_irreducible_finite(base, chosen)):
                raise ValueError(f"the modulus must have degree {n} and no factors modulo {p}")
            _fields[key] = _FiniteField(p, n, name, chosen or _find_modulus(base, p, n))
    return _fields[key]


def _find_modulus(P, p, n):
    """The first polynomial that will do, in the order of its values at p."""
    q = p ** n
    primes = list(factorint(q - 1)) if q <= _MOST_FOR_TABLES else []
    k = 0
    while True:
        k += 1
        digits, rest = [], k
        for _ in range(n):
            rest, d = divmod(rest, p)
            digits.append(d)
        if not digits[0]:
            continue
        f = tuple(digits) + (1,)
        if is_irreducible_finite(P, f) and not any(
                P._power_mod((0, 1), (q - 1) // r, f) == (1,) for r in primes):
            return f


class _FieldMethods:
    """What both kinds of finite field have."""

    def primitive_element(self):
        """An element whose powers are all the others but 0."""
        if self._primitive is None:
            q = self.order()
            primes = list(factorint(q - 1)) if q > 2 else []
            k = self.p if self.degree > 1 else 1
            while any(self._power(self._from_number(k), (q - 1) // r) == self._one
                      for r in primes):
                k += 1
            self._primitive = self._from_number(k)
        return RingElement(self, self._primitive)

    def _element_log(self, a, base=None):
        """The k with base**k = self. base is the primitive element unless
        given."""
        g = self.primitive_element().value if base is None else self._read(base)
        if a == self._zero or g == self._zero:
            raise ValueError("0 has no logarithm")
        k = _log(g, a, self._order_of(g), self._one, self._mul, self._power)
        if k is None:
            raise ValueError("it is not a power of the base")
        return k

    def _order_of(self, a):
        self._inverse_or_error(a)
        return _order_from(lambda k: self._power(a, k) == self._one, self.order() - 1) \
            if self.order() > 2 else 1

    def _element_frobenius(self, a, times=1):
        """self**p, where p is the characteristic. This map is an automorphism,
        and its powers are all there are."""
        return RingElement(self, self._power(a, self.p ** (times % self.degree)))

    def _element_conjugates(self, a):
        """self, self**p, self**(p**2), ...: the roots of its minimal polynomial."""
        out, x = [a], self._power(a, self.p)
        while x != a:
            out.append(x)
            x = self._power(x, self.p)
        return [RingElement(self, x) for x in out]

    def _element_minimal_polynomial(self, a, name="x"):
        """The polynomial over GF(p) of lowest degree with this root."""
        P = _OneVariable(self, name)
        f = P._one
        for c in self._element_conjugates(a):
            f = P._mul(f, P._trim([self._neg(c.value), self._one]))
        return RingElement(_OneVariable(GF(self.p), name), tuple(self._as_int(c) for c in f))

    def _element_trace(self, a):
        """The sum of the images under all automorphisms, in GF(p)."""
        total, x = self._zero, a
        for _ in range(self.degree):
            total, x = self._add(total, x), self._power(x, self.p)
        return GF(self.p)(self._as_int(total))

    def _element_norm(self, a):
        """The product of the images under all automorphisms, in GF(p)."""
        return GF(self.p)(self._as_int(self._power(a, (self.order() - 1) // (self.p - 1))))

    def _element_is_square(self, a):
        q = self.order()
        return q % 2 == 0 or a == self._zero or self._power(a, (q - 1) // 2) == self._one

    def _element_sqrt(self, a):
        """One of the square roots. ValueError if there are none."""
        if self.order() % 2 == 0:
            return RingElement(self, self._power(a, self.order() // 2))
        P = _OneVariable(self, "x")
        roots = RingElement(P, P._trim([self._neg(a), self._zero, self._one])).roots()
        if not roots:
            raise ValueError(f"{self._text(a)} is not a square in {self}")
        return min(roots, key=lambda r: r.value)

    def subfields(self):
        """The orders of the fields inside: p**d for the divisors d of n."""
        return [self.p ** d for d in divisors(self.degree)]

    def irreducible_polynomials(self, n, name="x"):
        """The polynomials of degree n with first coefficient 1 that can't be
        factored."""
        n = _whole_number(n, "irreducible_polynomials")
        q, P = self.order(), _OneVariable(self, name)
        if n < 1:
            raise ValueError("the degree must be 1 or more")
        if q ** n > 10 ** 6:
            raise ValueError("there are too many to list: count_irreducible(n) counts them")
        out = []
        for k in range(q ** n):
            digits = []
            for _ in range(n):
                k, d = divmod(k, q)
                digits.append(self._from_number(d))
            f = tuple(digits) + (self._one,)
            if is_irreducible_finite(P, f):
                out.append(RingElement(P, f))
        return out

    def count_irreducible(self, n):
        """How many polynomials irreducible_polynomials(n) would list (Gauss)."""
        from ..number_theory.arithmetic_functions import mobius
        n = _whole_number(n, "count_irreducible")
        q = self.order()
        return sum(mobius(d) * q ** (n // d) for d in divisors(n)) // n

    def is_field(self):
        return True

    def unit_group(self):
        """The group of all elements but 0. It is always cyclic."""
        from .groups import Group
        g = self.primitive_element()
        return Group(g, identity=self.one, name=f"units of {self}")


class _PrimeField(_FieldMethods, IntegersMod):
    """GF(p) for a prime p: the same as IntegersMod(p)."""

    def __init__(self, p):
        IntegersMod.__init__(self, p)
        self.p, self._prime = p, True
        self._primitive = None

    @property
    def generator(self):
        return self.one

    def primitive_element(self):
        if self._primitive is None:
            self._primitive = primitive_root(self.p)
        return RingElement(self, self._primitive)

    def __eq__(self, other):                              # GF(p) is Z/p
        return isinstance(other, IntegersMod) and other.n == self.n

    def __hash__(self):
        return IntegersMod.__hash__(self)

    def __repr__(self):
        return f"GF({self.p})"


class _FiniteField(_FieldMethods, Ring):
    """GF(p**n) with elements that are polynomials in a root of the modulus."""

    def __init__(self, p, n, name, modulus):
        self.p, self.degree, self.name = p, n, name
        self._modulus = modulus
        self._polynomials = _OneVariable(IntegersMod(p), "x")
        self._size = p ** n
        self._primitive = None
        self._logs = self._powers = None
        self._waiting = self._size <= _MOST_FOR_TABLES

    def _key(self):
        return self._size, self.name, self._modulus

    @property
    def modulus(self):
        """The polynomial over GF(p) that the generator is a root of."""
        return RingElement(_OneVariable(GF(self.p), "x"), self._modulus)

    @property
    def generator(self):
        """The root of the modulus."""
        return RingElement(self, self._code(self._polynomials._divmod(
            (0, 1), self._modulus)[1]))

    def _digits(self, a):
        out = []
        while a:
            a, d = divmod(a, self.p)
            out.append(d)
        return tuple(out)

    def _code(self, digits):
        total = 0
        for d in reversed(digits):
            total = total * self.p + d
        return total

    def _from_number(self, k):
        return k

    def _read(self, x):
        if isinstance(x, RingElement):
            if x.ring == self:
                return x.value
            if isinstance(x.ring, _FiniteField):
                if x.ring.p != self.p or self.degree % x.ring.degree:
                    raise TypeError(f"{x!r} is not in {self}")
                return self._embed(x)
            if isinstance(x.ring, _OneVariable):
                raise TypeError(f"{x!r} is not in {self}")
            if isinstance(x.ring, IntegersMod) and x.ring.n % self.p:
                raise TypeError(f"{x!r} is not in {self}")
            return x.value % self.p if isinstance(x.value, int) \
                else self._polynomials.base._read(x)
        if isinstance(x, (list, tuple)):
            f = self._polynomials._read(x)
            return self._code(self._polynomials._divmod(f, self._modulus)[1])
        if callable(x) and not isinstance(x, Num):
            return self._read(x(self.generator))
        return self._polynomials.base._read(x)

    def _embed(self, x):
        """x from a smaller field, by a root of its modulus here."""
        f = x.ring._modulus
        roots = self.__dict__.setdefault("_roots", {})
        if f not in roots:
            found = RingElement(_OneVariable(self, "x"), f).roots()
            roots[f] = min(r.value for r in found)
        total = 0
        for d in reversed(x.ring._digits(x.value)):
            total = self._add(self._mul(total, roots[f]), d)
        return total

    def _tables(self):
        """Powers and logarithms of a primitive element."""
        self._waiting = False
        g = self.primitive_element().value
        P, m, q = self._polynomials, self._modulus, self._size
        powers, x, step = [], (1,), self._digits(g)
        for _ in range(q - 1):
            powers.append(self._code(x))
            x = P._divmod(P._mul(x, step), m)[1]
        logs = [0] * q
        for k, x in enumerate(powers):
            logs[x] = k
        p = self.p
        # 1 + x only changes the last digit
        self._zech = [logs[y] if y else None for y in
                      [x - x % p + (x + 1) % p for x in powers]]
        self._logs, self._powers = logs, powers + powers

    def _add(self, a, b):
        if self.p == 2:
            return a ^ b
        if not a or not b:
            return a or b
        if self._waiting:
            self._tables()
        if self._logs:
            i, j = self._logs[a], self._logs[b]
            z = self._zech[j - i]                         # a (1 + b/a)
            return 0 if z is None else self._powers[i + z]
        p, total, place = self.p, 0, 1
        while a or b:
            a, x = divmod(a, p)
            b, y = divmod(b, p)
            total += (x + y) % p * place
            place *= p
        return total

    def _neg(self, a):
        if self.p == 2 or not a:
            return a
        total, place, p = 0, 1, self.p
        while a:
            a, x = divmod(a, p)
            total += -x % p * place
            place *= p
        return total

    def _mul(self, a, b):
        if not a or not b:
            return 0
        if self._waiting:
            self._tables()
        if self._logs:
            return self._powers[self._logs[a] + self._logs[b]]
        P = self._polynomials
        return self._code(P._divmod(P._mul(self._digits(a), self._digits(b)), self._modulus)[1])

    def _power(self, a, n):
        if a and n:
            if self._waiting and self._primitive is not None:
                self._tables()
            if self._logs:
                return self._powers[self._logs[a] * n % (self._size - 1)]
        return super()._power(a, n)

    def _inverse(self, a):
        if not a:
            raise ZeroDivisionError("division by zero")
        if self._logs:
            return self._powers[-self._logs[a] % (self._size - 1)]
        P = self._polynomials
        return self._code(P._xgcd(self._digits(a), self._modulus)[1])

    def _as_int(self, a):
        if a >= self.p:
            raise TypeError(f"{self._text(a)} is not in GF({self.p})")
        return a

    def _element_coefficients(self, a):
        """The numbers c0, c1, ... with self = c0 + c1*a + c2*a**2 + ..."""
        digits = self._digits(a)
        return [GF(self.p)(d) for d in digits + (0,) * (self.degree - len(digits))]

    def _text(self, a):
        P = _OneVariable(self._polynomials.base, self.name)
        return P._text(self._digits(a))

    def _values(self):
        return range(self._size)

    def is_finite(self):
        return True

    def order(self):
        return self._size

    def characteristic(self):
        return self.p

    def automorphisms(self):
        """The Galois group over GF(p): cyclic, made by x to x**p."""
        from .named_groups import cyclic_group
        return cyclic_group(self.degree)

    def __repr__(self):
        return f"GF({self._size})"


# ---------------------------------------------------------------------------
# Number fields. A value is the tuple of the coefficients of the powers of the
# generator, without zeros at the end: a polynomial modulo the minimal one.
# ---------------------------------------------------------------------------

def _fractions(values, n):
    """(top, bottom) with values = top / bottom modulo n, where all are at most the
    square root of n/2 in size, or None."""
    most, bottom = _isqrt(n // 2), 1
    for v in values:
        # what is left of v after multiplying by the bottom so far
        a, b, s, t = n, v * bottom % n, 0, 1
        while b > most:
            q = a // b
            a, b, s, t = b, a - q * b, t, s - q * t
        bottom *= abs(t)
        if not t or bottom > most:
            return None
    top = [v * bottom % n for v in values]
    top = [v - n if 2 * v > n else v for v in top]
    return (tuple(top), bottom) if all(abs(v) <= most for v in top) else None


class NumberField(Ring):
    """The fractions with a root of a polynomial added.

    Parameters
    ----------
    polynomial : function, Polynomial or RingElement
        A polynomial that has no factors over the fractions.
    name : str, optional
        What to call the root.

    Raises
    ------
    ValueError
        If the polynomial has factors.

    See Also
    --------
    QuadraticField, CyclotomicField : Special cases.
    splitting_field : A field with all the roots.
    minimal_polynomial : The polynomial of any element.

    Notes
    -----
    .generator is the root and .degree the degree. An element has norm(), trace() and
    minimal_polynomial().

    discriminant() is the one of the polynomial with whole coefficients. That isn't always the one
    of the field itself.

    Examples
    --------
    The cube root of 2:

    >>> K = NumberField(lambda x: x**3 - 2)
    >>> a = K.generator
    >>> 1 / (1 + a)
    (a**2 - a + 1)/3
    >>> (1 + a).norm()
    3
    >>> (1 + a).minimal_polynomial()
    x**3 - 3*x**2 + 3*x - 3
    >>> K.is_galois()
    False
    """

    _zero, _one = (), (1,)

    def __init__(self, polynomial, name="a"):
        if not isinstance(name, str):
            raise TypeError(f"the name of the generator must be a str, not {name!r}")
        P = _OneVariable(QQ, "x")
        f = P(polynomial)
        if f.degree() < 1 or not f.is_irreducible():
            raise ValueError(f"{f!r} has factors over QQ, so this would not be a field")
        self.name = name
        self.polynomials = P
        self._modulus = f.monic().value
        self.degree = f.degree()
        self._cache = {}

    def _key(self):
        return self._modulus, self.name

    @property
    def modulus(self):
        """The minimal polynomial of the generator."""
        return RingElement(self.polynomials, self._modulus)

    @property
    def generator(self):
        """The root that was added."""
        return RingElement(self, self._multiple(1))

    def _multiple(self, s):
        return self.polynomials._divmod(self.polynomials._trim([0, s]), self._modulus)[1]

    def _read(self, x):
        P = self.polynomials
        if isinstance(x, RingElement):
            if x.ring == self:
                return x.value
            if isinstance(x.ring, NumberField):
                return self._embed(x)
            return P._trim([QQ._read(x)])
        if isinstance(x, (list, tuple)):
            return P._divmod(P._read(x), self._modulus)[1]
        if callable(x) and not isinstance(x, Num):
            return self._read(x(self.generator))
        return P._trim([QQ._read(x)])

    def _embed(self, x):
        """x from another number field, if this one has a root of its polynomial."""
        images = self._cache.setdefault("images", {})
        f = x.ring._modulus
        if f not in images:
            images[f] = None
            if self.degree % x.ring.degree == 0:
                roots = RingElement(self.polynomials, f).roots(self)
                if roots:
                    images[f] = min(roots, key=lambda r: (len(r.value), "-" in repr(r)[:1])).value
        if images[f] is None:
            raise TypeError(f"{x!r} is not in {self}")
        total = ()
        for c in reversed(x.value):
            total = self._add(self._mul(total, images[f]), self._read(c))
        return total

    def _add(self, a, b):
        return self.polynomials._add(a, b)

    def _neg(self, a):
        return self.polynomials._neg(a)

    def _mul(self, a, b):
        c = self.polynomials._mul(a, b)
        return c if len(c) <= self.degree else self.polynomials._divmod(c, self._modulus)[1]

    def _inverse(self, a):
        if not a:
            raise ZeroDivisionError("division by zero")
        if len(a) == 1:
            return (QQ._inverse(a[0]),)
        if self.degree < 5 or not all(type(c) is int for c in self._modulus):
            return self.polynomials._xgcd(a, self._modulus)[1]
        # Euclid's method makes huge fractions on the way. Instead: the inverse modulo a
        # prime, then modulo p**2, p**4, ... until it can be read off as fractions.
        bottom, whole = primitive(a)
        Z = _OneVariable(ZZ, "x")
        p = 2 ** 61
        while True:
            p = nextprime(p)
            P = _OneVariable(IntegersMod(p), "x")
            m = tuple(c % p for c in self._modulus)
            g, s, _ = P._xgcd(P._trim([c % p for c in whole]), m)
            if len(g) == 1:
                break
        n = p
        while True:
            n *= n
            P = _OneVariable(IntegersMod(n), "x")
            m = tuple(c % n for c in self._modulus)

            def times(x, y):
                return P._divmod(P._mul(x, y), m)[1]
            image = P._trim([c % n for c in whole])
            s = times(s, P._sub((2,), times(image, s)))
            parts = _fractions(s, n)
            if parts is not None:
                top, below = parts
                if Z._divmod(Z._mul(whole, top), self._modulus)[1] == (below,):
                    size = QQ._inverse(QQ._mul(bottom, below))
                    return tuple(QQ._mul(size, c) for c in top)

    def _matrix(self, a):
        """The matrix of multiplication by a, as rows."""
        out, x = [], a
        for _ in range(self.degree):
            out.append(x + (0,) * (self.degree - len(x)))
            x = self._mul(x, self._multiple(1)) if self.degree > 1 else x
        return out

    def _norm(self, a):
        """The norm as an int or fraction: the resultant with the modulus."""
        if not a:
            return 0
        return self.polynomials._resultant(self._modulus, a)

    def _as_int(self, a):
        if len(a) > 1:
            raise TypeError(f"{self._text(a)} is not a whole number")
        return QQ._as_int(a[0]) if a else 0

    def _part(self, a, k):
        return RingElement(QQ, a[k] if 0 <= k < len(a) else 0)

    def _text(self, a):
        if not a:
            return "0"
        bottom = 1
        for c in a:
            if isinstance(c, _Q):
                bottom = bottom * c.q // ZZ._xgcd(bottom, c.q)[0]
        top = [_simplify(_Q.of(c) * bottom) for c in a]
        text = _OneVariable(ZZ, self.name)._text(tuple(top))
        if bottom == 1:
            return text
        return f"({text})/{bottom}" if sum(1 for c in top if c) > 1 else f"{text}/{bottom}"

    def _simple(self, a):
        return sum(1 for c in a if c) <= 1 and "/" not in self._text(a)

    # -- methods of the elements --
    def _element_coefficients(self, a):
        """The fractions c0, c1, ... with self = c0 + c1*a + c2*a**2 + ..."""
        return [RingElement(QQ, c) for c in a + (0,) * (self.degree - len(a))]

    def _element_norm(self, a):
        """The product of all its conjugates, a fraction."""
        return RingElement(QQ, self._norm(a))

    def _element_trace(self, a):
        """The sum of all its conjugates, a fraction."""
        total = 0
        for i, row in enumerate(self._matrix(a)):
            total = QQ._add(total, row[i])
        return RingElement(QQ, total)

    def _element_charpoly(self, a, name="x"):
        """The product of x minus each conjugate."""
        from .rings import MatrixRing
        M = MatrixRing(QQ, self.degree)
        return RingElement(_OneVariable(QQ, name), M._charpoly(tuple(self._matrix(a))))

    def _element_minimal_polynomial(self, a, name="x"):
        """The polynomial over QQ of lowest degree with this root."""
        return self._element_charpoly(a, name).factor()[1][0][0]

    def _element_is_integral(self, a):
        """Is it an algebraic integer: are all the coefficients of its minimal
        polynomial whole?"""
        return all(isinstance(c, int) for c in self._element_charpoly(a).value)

    def _element_num(self, a, place=0):
        """Its value as a Num, where the generator is K.roots()[place]."""
        return self.polynomials._evaluate(a, self.roots()[place])

    def _is_nilpotent(self, a):
        return not a

    def _order_of(self, a):
        n, x = 1, a
        self._inverse_or_error(a)
        most = 6 * self.degree ** 2 + 6                  # phi(n) can't be above the degree
        while x != self._one:
            x, n = self._mul(x, a), n + 1
            if n > most or not all(isinstance(c, int) for c in x) and n == 2 \
                    and not self._element_is_integral(a):
                raise ValueError(f"no power of {self._text(a)} is 1")
        return n

    # -- the field --
    def roots(self):
        """The numbers that the generator can stand for, as Num."""
        return self.modulus.polynomial().roots()

    def signature(self):
        """(r, s): how many roots are real, and how many pairs are complex."""
        r = sum(1 for x in self.roots() if x.is_real())
        return r, (self.degree - r) // 2

    def discriminant(self):
        """The discriminant of the minimal polynomial of the generator (times a
        whole number, if it has fractions as coefficients)."""
        bottom = 1
        for c in self._modulus:
            if isinstance(c, _Q):
                bottom = bottom * c.q // ZZ._xgcd(bottom, c.q)[0]
        n = self.degree
        whole = tuple(QQ._mul(c, bottom ** (n - k)) for k, c in enumerate(self._modulus))
        return int(RingElement(self.polynomials, whole).discriminant())

    def automorphisms(self):
        """The images of the generator under all automorphisms of the field."""
        if "automorphisms" not in self._cache:
            self._cache["automorphisms"] = sorted(
                self.modulus.roots(self), key=lambda r: (r != self.generator, repr(r)))
        return self._cache["automorphisms"][:]

    def is_galois(self):
        """Does the minimal polynomial have all its roots in the field?"""
        return len(self.automorphisms()) == self.degree

    def galois_group(self):
        """The group of the automorphisms, as permutations of the list
        automorphisms(). For a field that is not Galois, see the function
        galois_group."""
        from .permutation_groups import PermutationGroup
        from .permutations import Permutation
        images = self.automorphisms()
        if len(images) < self.degree:
            raise ValueError("this field is not Galois: galois_group(polynomial) gives the "
                             "group of its Galois closure")
        places = {r.value: i for i, r in enumerate(images)}
        P = _OneVariable(self, "x")
        out = []
        for r in images[1:]:
            out.append(Permutation._of(tuple(places[P._evaluate(
                tuple(self._read(c) for c in s.value), r).value] for s in images)))
        G = PermutationGroup()
        for g in out:
            if g not in G:
                G = PermutationGroup(*G.generators, g)
        return G

    def is_field(self):
        return True

    def characteristic(self):
        """How often you add 1 to get 0. That never happens here, so it is 0."""
        return 0

    def __repr__(self):
        return f"QQ({self.name}) with {self.modulus!r} = 0".replace(
            "x", self.name) if self.name != "x" else f"NumberField({self.modulus!r})"


class _Quadratic(NumberField):
    def _element_conjugate(self, a):
        """a + b*sqrt(d) becomes a - b*sqrt(d)."""
        return RingElement(self, a if len(a) < 2 else (a[0], QQ._neg(a[1])))

    def __repr__(self):
        return f"QQ({self.name})"


def QuadraticField(d):
    """The fractions with the square root of d added.

    Parameters
    ----------
    d : int
        A whole number that isn't a square.

    Returns
    -------
    NumberField
        The field. Its generator is sqrt(d).

    Raises
    ------
    ValueError
        If d is a square.

    See Also
    --------
    QuadraticIntegers : The whole numbers of this field.
    class_number : Whether they factor in only one way.

    Examples
    --------
    The golden ratio:

    >>> K = QuadraticField(5)
    >>> phi = (1 + K.generator) / 2
    >>> phi**2 == phi + 1
    True
    >>> phi.norm()
    -1
    """
    from .quadratic import _squarefree_part
    d = _whole_number(d, "QuadraticField")
    core = _squarefree_part(d)
    if core in (0, 1):
        raise ValueError(f"the square root of {d} is a whole number already")
    K = _Quadratic([-core, 0, 1], f"sqrt({core})")
    K.d = core
    return K


class _Cyclotomic(NumberField):
    def _element_conjugate(self, a):
        """The complex conjugate."""
        back = self._power(self._multiple(1), -1)
        total = ()
        for c in reversed(a):
            total = self._add(self._mul(total, back), self._read(c))
        return RingElement(self, total)

    def __repr__(self):
        return f"QQ({self.name})"


def CyclotomicField(n, name=None):
    """The fractions with ``e**(2 pi i/n)`` added.

    Parameters
    ----------
    n : int
        Which root of unity.
    name : str, optional
        What to call it.

    Returns
    -------
    NumberField
        The field.

    See Also
    --------
    cyclotomic_polynomial : The polynomial of the generator.
    roots_of_unity : The numbers themselves.

    Examples
    --------
    >>> K = CyclotomicField(5)
    >>> z = K.generator
    >>> z**5
    1
    >>> z + z**4
    -z5**3 - z5**2 - 1
    >>> K.degree
    4
    """
    n = _whole_number(n, "CyclotomicField")
    K = _Cyclotomic(cyclotomic_polynomial(n), name or f"z{n}")
    K.n = n
    return K


def splitting_field(f, field=None, name="a"):
    """The smallest field where a polynomial has all its roots.

    Parameters
    ----------
    f : function, Polynomial or RingElement
        The polynomial.
    field : Ring, optional
        Where its coefficients are: the fractions if you leave it out, or a finite field.
    name : str, optional
        What to call the generator.

    Returns
    -------
    (Ring, list)
        The field, and the roots in it, each as often as it is a root.

    Raises
    ------
    ValueError
        If the degree is 0, or the field is something else.

    See Also
    --------
    galois_group : The symmetries of the roots.
    factor : Factors it without a larger field.

    Notes
    -----
    Number fields of a degree above about 20 take long.

    Examples
    --------
    >>> K, roots = splitting_field(lambda x: x**3 - 2)
    >>> K.degree
    6
    >>> roots[0]**3
    2
    >>> splitting_field(lambda x: x**3 + x + 1, GF(2))[0]
    GF(8)
    """
    if field is None:
        field = f.ring.base if isinstance(f, RingElement) and isinstance(f.ring, _OneVariable) \
            and f.ring.base.is_finite() else QQ
    if field is not QQ and not (field.is_finite() and field.is_field()):
        raise ValueError("splitting_field needs a polynomial over QQ or a finite field")
    f = _OneVariable(field, "x")(f)
    if f.degree() < 1:
        raise ValueError("splitting_field needs a polynomial of degree 1 or more")
    if field is not QQ:
        degree = 1
        for g, _ in f.factor()[1]:
            degree = degree * g.degree() // _gcd(degree, g.degree())
        K = field if degree == 1 else GF(field.order() ** degree)
        f = _OneVariable(K, "x")([K(RingElement(field, c)) for c in f.value])
        return K, [-g[0] for g, k in f.factor()[1] for _ in range(k)]
    K, a = None, None
    todo = []                                       # [factor over K, how often]
    roots = []                                      # [root in K, how often]
    for g, k in f.factor()[1]:
        if g.degree() == 1:
            roots.append((QQ._neg(g.value[0]), k))
        else:
            todo.append((g.value, k))
    if not todo:
        K = NumberField([0, 1], name)
        return K, [K(r) for r, k in roots for _ in range(k)]
    todo.sort(key=lambda t: -len(t[0]))
    g, k = todo.pop(0)
    K = NumberField(g, name)
    roots = [(K._read(r), k) for r, k in roots]
    todo = [(tuple(K._read(c) for c in g), k)] + [(tuple(K._read(c) for c in h), j)
                                                  for h, j in todo]
    todo[0] = (_OneVariable(K, "x")._divide(todo[0][0], (K._neg(K._multiple(1)), K._one)), k)
    roots.append((K._multiple(1), k))
    while True:
        # factor what is left over the field so far
        P = _OneVariable(K, "x")
        waiting = []
        for g, k in todo:
            for h, _ in P._factor(g)[1] if len(g) > 1 else []:
                if len(h) == 2:
                    roots.append((K._neg(h[0]), k))
                else:
                    waiting.append((h, k))
        if not waiting:
            break
        waiting.sort(key=lambda t: -len(t[0]))
        h, k = waiting.pop(0)
        K, old, new = _extend(K, h, name)

        def lift(c, K=K, old=old):
            total = ()
            for x in reversed(c):
                total = K._add(K._mul(total, old), K._read(x))
            return total
        roots = [(lift(r), j) for r, j in roots] + [(new, k)]
        P = _OneVariable(K, "x")
        rest = P._divide(tuple(lift(c) for c in h), (K._neg(new), K._one))
        todo = [(rest, k)] + [(tuple(lift(c) for c in g), j) for g, j in waiting]
    return K, [RingElement(K, r) for r, k in roots for _ in range(k)]


def _extend(K, h, name):
    """The field K(b) for a root b of h, irreducible over K, as a NumberField
    with one generator: (field, the old generator in it, b in it)."""
    from .factoring import _norm_shifted
    Q, s = K.polynomials, 1
    while True:                                      # c = b + s*a generates everything
        N = _norm_shifted(K, h, s)
        if len(Q._gcd(N, Q._derivative(N))) == 1:
            break
        s = -s if s > 0 else 1 - s
    # make the coefficients whole
    bottom = 1
    for c in N:
        if isinstance(c, _Q):
            bottom = bottom * c.q // ZZ._xgcd(bottom, c.q)[0]
    n = len(N) - 1
    N = tuple(QQ._mul(c, bottom ** (n - k)) for k, c in enumerate(N))
    L = NumberField.__new__(NumberField)
    L.name, L.polynomials, L._modulus, L.degree, L._cache = name, Q, N, n, {}
    c = L._read(QQ._divide(1, bottom))
    c = L._mul(c, L._multiple(1))
    # a is the only common root of its polynomial and h(c - s*x)
    P = _OneVariable(L, "x")
    first = tuple(L._read(x) for x in K._modulus)
    line = P._trim([c, L._read(-s)])
    second = ()
    for coefficient in reversed(h):
        at = P._trim([L._read(x) for x in coefficient])
        second = P._add(P._divmod(P._mul(second, line), first)[1], at)
    common = P._gcd(first, second)
    a = L._neg(common[0])
    return L, a, L._sub(c, L._mul(L._read(s), a))


def minimal_polynomial(x, name="x"):
    """The polynomial of the lowest degree that has a given root.

    Parameters
    ----------
    x : RingElement
        An element of a number field or a finite field.
    name : str, optional
        The name of the variable.

    Returns
    -------
    RingElement
        The polynomial, over QQ or GF(p). Its first coefficient is 1.

    Raises
    ------
    TypeError
        If x is something else.

    See Also
    --------
    NumberField : Makes a field from such a polynomial.

    Examples
    --------
    >>> K = QuadraticField(2)
    >>> minimal_polynomial(K.generator + 1)
    x**2 - 2*x - 1
    """
    if isinstance(x, RingElement) and hasattr(type(x.ring), "_element_minimal_polynomial"):
        return x.minimal_polynomial(name)
    if isinstance(x, RingElement) and x.ring in (QQ, ZZ):
        return _OneVariable(QQ, name)([-x, 1])
    raise TypeError("minimal_polynomial needs an element of a number field or a finite field")
