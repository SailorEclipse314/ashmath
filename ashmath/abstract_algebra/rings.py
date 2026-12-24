"""Rings and their elements: whole numbers, fractions, numbers modulo n, matrices."""

from ..core.dual import _Dual
from ..core.expressions import Expr
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.polynomial import _Q
from ..core.precision import _whole_number
from ..number_theory.arithmetic_functions import carmichael, gcd, totient
from ..number_theory.primes import factorint, isprime
from .modular import _inverse_mod, _order_from, _xgcd

__all__ = ["Ring", "RingElement", "ZZ", "QQ", "IntegersMod", "MatrixRing", "ProductRing"]

_MOST_ELEMENTS = 10 ** 6


# ---------------------------------------------------------------------------
# A ring works on plain Python values: ints for ZZ and Z/n, ints or fractions
# for QQ, tuples of coefficients for polynomials, ... Its methods _add, _mul,
# _neg and _inverse take and return these. What you hold in your hands is a
# RingElement: a value together with its ring. Equal elements must have equal
# values, so every ring keeps its values in one standard form.
# ---------------------------------------------------------------------------

class RingElement:
    """An element of a ring. You get one when you call the ring.

    Parameters
    ----------
    ring : Ring
        The ring.
    value : object
        How the ring stores it.

    See Also
    --------
    Ring : The rings.

    Notes
    -----
    ``+ - * /``, whole powers and == work, also with ordinary whole numbers. Where the ring has
    division with remainder, so do ``//``, ``%`` and divmod. Elements of some rings can do more,
    like roots() for polynomials and norm() in number fields.

    Examples
    --------
    >>> a = GF(7)(3)
    >>> a + 5, a * 5, a**-1
    (1, 1, 5)
    >>> a.order()
    6
    >>> ZZ(60).factor()
    (1, [(2, 2), (3, 1), (5, 1)])
    """

    __slots__ = {"ring": "The ring that this is an element of.", "value": "How the ring stores it."}

    def __init__(self, ring, value):
        self.ring, self.value = ring, value

    def _with(self, other):
        """(ring, my value, other's value) in a ring that holds both."""
        R = self.ring
        if isinstance(other, RingElement):
            S = other.ring
            if S is R or S == R:
                return R, self.value, other.value
            try:
                return R, self.value, R._read(other)
            except (TypeError, ValueError, ZeroDivisionError):
                return S, S._read(self), other.value
        return R, self.value, R._read(other)

    def _do(self, other, what, swap=False):
        if isinstance(other, (_Dual, Expr, Matrix, str, list, tuple, dict)) \
                or callable(other) and not isinstance(other, RingElement):
            return NotImplemented
        try:
            R, a, b = self._with(other)
        except (TypeError, ValueError, ZeroDivisionError):
            if isinstance(other, (RingElement, int, Num, float)):
                raise TypeError(f"can't combine an element of {self.ring} with {other!r}") from None
            return NotImplemented
        return RingElement(R, getattr(R, what)(b, a) if swap else getattr(R, what)(a, b))

    def __add__(self, other):
        return self._do(other, "_add")
    __radd__ = __add__

    def __sub__(self, other):
        return self._do(other, "_sub")

    def __rsub__(self, other):
        return self._do(other, "_sub", True)

    def __mul__(self, other):
        return self._do(other, "_mul")

    def __rmul__(self, other):
        return self._do(other, "_mul", True)

    def __truediv__(self, other):
        return self._do(other, "_divide")

    def __rtruediv__(self, other):
        return self._do(other, "_divide", True)

    def __divmod__(self, other):
        R, a, b = self._with(other)
        q, r = R._divmod(a, b)
        return RingElement(R, q), RingElement(R, r)

    def __rdivmod__(self, other):
        return divmod(self.ring(other), self)

    def __floordiv__(self, other):
        return divmod(self, other)[0]

    def __rfloordiv__(self, other):
        return divmod(self.ring(other), self)[0]

    def __mod__(self, other):
        return divmod(self, other)[1]

    def __rmod__(self, other):
        return divmod(self.ring(other), self)[1]

    def __neg__(self):
        return RingElement(self.ring, self.ring._neg(self.value))

    def __pos__(self):
        return self

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, Num)):
            return NotImplemented
        return RingElement(self.ring, self.ring._power(self.value, _whole_number(n, "**")))

    def __eq__(self, other):
        if isinstance(other, RingElement) and (other.ring is self.ring or other.ring == self.ring):
            return self.value == other.value
        if isinstance(other, (str, list, tuple, dict, set)) or other is None \
                or callable(other) and not isinstance(other, RingElement):
            return NotImplemented
        try:
            _, a, b = self._with(other)
        except (TypeError, ValueError, ZeroDivisionError):
            return False
        return a == b

    def __hash__(self):
        return hash(self.value)

    def _sign_of_difference(self, other):
        """1, 0 or -1: the sign of self - other, for whole numbers and fractions."""
        difference = self._do(other, "_sub")
        if difference is NotImplemented:
            return None
        if difference.ring is not ZZ and difference.ring is not QQ:
            raise TypeError(f"the elements of {difference.ring} have no order")
        x = difference.value
        x = x if isinstance(x, int) else x.p
        return (x > 0) - (x < 0)

    def __lt__(self, other):
        sign = self._sign_of_difference(other)
        return NotImplemented if sign is None else sign < 0

    def __le__(self, other):
        sign = self._sign_of_difference(other)
        return NotImplemented if sign is None else sign <= 0

    def __gt__(self, other):
        sign = self._sign_of_difference(other)
        return NotImplemented if sign is None else sign > 0

    def __ge__(self, other):
        sign = self._sign_of_difference(other)
        return NotImplemented if sign is None else sign >= 0

    def __abs__(self):
        return -self if self < 0 else self

    def __bool__(self):
        return self.value != self.ring._zero

    def __call__(self, *x):
        return self.ring._evaluate(self.value, *x)

    def __getitem__(self, index):
        return self.ring._part(self.value, index)

    def __int__(self):
        return self.ring._as_int(self.value)
    __index__ = __int__

    def __repr__(self):
        return self.ring._text(self.value)

    def __getattr__(self, name):
        # What only elements of this kind of ring have, such as x.trace()
        if name.startswith("_"):
            raise AttributeError(name)
        own = getattr(type(self.ring), "_element_" + name, None)
        if own is None:
            raise AttributeError(f"an element of {self.ring} has no {name}")
        ring, value = self.ring, self.value
        return lambda *args, **options: own(ring, value, *args, **options)

    def __dir__(self):
        return list(object.__dir__(self)) + [
            n[9:] for n in dir(type(self.ring)) if n.startswith("_element_")]

    def is_zero(self):
        """Is it the 0 of its ring?"""
        return not self

    def is_one(self):
        """Is it the 1 of its ring?"""
        return self.value == self.ring._one

    def is_unit(self):
        """Has it an inverse in the ring?"""
        try:
            self.ring._inverse(self.value)
        except ZeroDivisionError:
            return False
        return True

    def inverse(self):
        """The b with self * b = 1. ZeroDivisionError if there is none."""
        return RingElement(self.ring, self.ring._inverse(self.value))

    def is_nilpotent(self):
        """Is some power of it 0?"""
        return self.ring._is_nilpotent(self.value)

    def is_idempotent(self):
        """Is its square itself?"""
        return self * self == self

    def order(self):
        """The smallest n > 0 with self**n = 1. ValueError if there is none."""
        return self.ring._order_of(self.value)

    def additive_order(self):
        """The smallest n > 0 with n * self = 0, or 0 if there is none."""
        return self.ring._additive_order(self.value)

    def gcd(self, other):
        """The greatest common divisor, in a Euclidean ring."""
        R, a, b = self._with(other)
        return RingElement(R, R._gcd(a, b))

    def xgcd(self, other):
        """(g, s, t) with g = gcd(self, other) = s*self + t*other."""
        R, a, b = self._with(other)
        return tuple(RingElement(R, x) for x in R._xgcd(a, b))

    def lcm(self, other):
        """The least common multiple, in a Euclidean ring."""
        return self * other // self.gcd(other) if self and other else self.ring(0)

    def divides(self, other):
        """Is other a multiple of it?"""
        R, a, b = self._with(other)
        if a == R._zero:
            return b == R._zero
        try:
            R._divide(b, a)
        except ZeroDivisionError:
            return False
        return True

    def factor(self):
        """(unit, [(irreducible element, power), ...])"""
        unit, parts = self.ring._factor(self.value)
        return RingElement(self.ring, unit), [(RingElement(self.ring, p), e) for p, e in parts]

    def is_irreducible(self):
        """Is it neither 0 nor a unit, nor a product of two that aren't units?"""
        if not self or self.is_unit():
            return False
        return sum(e for _, e in self.factor()[1]) == 1


class Ring:
    """What all rings in ashmath have in common.

    See Also
    --------
    IntegersMod, GF, PolynomialRing, QuotientRing, NumberField : Rings you can make.
    MatrixRing, ProductRing, QuadraticIntegers : More of them.
    RingElement : What you can do with an element.

    Notes
    -----
    You don't make a Ring itself, but one of the kinds listed below. ZZ (the whole numbers) and QQ
    (the fractions) are ready to use.

    Call a ring to get an element: ``R(5)``. A finite ring can also list its elements, units, ideals
    and so on.

    Examples
    --------
    >>> R = IntegersMod(12)
    >>> R(5) * R(7)
    11
    >>> R.units()
    [1, 5, 7, 11]
    >>> R.zero_divisors()
    [2, 3, 4, 6, 8, 9, 10]
    >>> R.is_field()
    False
    >>> R.ideals()
    [[0], [0, 6], [0, 4, 8], [0, 3, 6, 9], [0, 2, 4, 6, 8, 10], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
    """

    _zero, _one = 0, 1

    # -- what the others build on. a and b are values, not elements --
    def _sub(self, a, b):
        return self._add(a, self._neg(b))

    def _divide(self, a, b):
        return self._mul(a, self._inverse(b))

    def _inverse(self, a):
        raise ZeroDivisionError(f"{self._text(a)} has no inverse in {self}")

    def _divmod(self, a, b):
        if self.is_field():
            return self._divide(a, b), self._zero
        raise TypeError(f"{self} has no division with remainder")

    def _power(self, a, n):
        if n < 0:
            a, n = self._inverse(a), -n
        out = None
        while n:
            if n & 1:
                out = a if out is None else self._mul(out, a)
            n >>= 1
            if n:
                a = self._mul(a, a)
        return self._one if out is None else out

    def _xgcd(self, a, b):
        s, t, u, v = self._one, self._zero, self._zero, self._one
        while b != self._zero:
            q, r = self._divmod(a, b)
            a, b = b, r
            s, t = t, self._sub(s, self._mul(q, t))
            u, v = v, self._sub(u, self._mul(q, v))
        unit = self._nice_unit(a)
        return self._mul(a, unit), self._mul(s, unit), self._mul(u, unit)

    def _gcd(self, a, b):
        return self._xgcd(a, b)[0]

    def _nice_unit(self, a):
        """The unit to multiply a by, to choose one of the equally good gcds."""
        return self._inverse(a) if self.is_field() and a != self._zero else self._one

    def _factor(self, a):
        if self.is_field() and a != self._zero:
            return a, []
        raise TypeError(f"can't factor in {self}")

    def _evaluate(self, a, *x):
        raise TypeError(f"an element of {self} is not a function")

    def _part(self, a, index):
        raise TypeError(f"an element of {self} has no parts")

    def _as_int(self, a):
        raise TypeError(f"{self._text(a)} is not a whole number")

    def _is_nilpotent(self, a):
        return a == self._zero

    def _additive_order(self, a):
        return 1 if a == self._zero else self.characteristic()

    def _order_of(self, a):
        n, x = 1, a
        self._inverse_or_error(a)
        most = self.order() if self.is_finite() else 1000
        while x != self._one:
            x, n = self._mul(x, a), n + 1
            if n > most:
                raise ValueError(f"no small power of {self._text(a)} is 1")
        return n

    def _inverse_or_error(self, a):
        try:
            return self._inverse(a)
        except ZeroDivisionError:
            raise ValueError(f"no power of {self._text(a)} is 1") from None

    def _simple(self, a):
        """Can the text of a stand in a product without brackets?"""
        text = self._text(a)
        return not any(c in text[1:] for c in "+- /")

    # -- for everyone --
    def __call__(self, x):
        if isinstance(x, RingElement) and x.ring is self:
            return x
        return RingElement(self, self._read(x))

    @property
    def zero(self):
        """The 0 of the ring: adding it changes nothing."""
        return RingElement(self, self._zero)

    @property
    def one(self):
        """The 1 of the ring: multiplying by it changes nothing."""
        return RingElement(self, self._one)

    def __contains__(self, x):
        return isinstance(x, RingElement) and (x.ring is self or x.ring == self)

    def __eq__(self, other):
        return self is other or type(self) is type(other) and self._key() == other._key()

    def __hash__(self):
        return hash((type(self).__name__, self._key()))

    def _key(self):
        return ()

    def is_commutative(self):
        """Is a*b = b*a for all a and b?"""
        return True

    def is_field(self):
        """Is it commutative, and has everything but 0 an inverse?"""
        return False

    def is_integral_domain(self):
        """Is it commutative, and is a product 0 only if one of the two is 0?"""
        return self.is_field()

    def is_finite(self):
        """Does the ring have finitely many elements?"""
        return False

    def order(self):
        """How many elements it has. ValueError if there are infinitely many."""
        raise ValueError(f"{self} has infinitely many elements")

    def __len__(self):
        return self.order()

    def __bool__(self):
        return True

    def __iter__(self):
        return iter(self.elements())

    def elements(self):
        """All its elements, for a finite ring."""
        if self.order() > _MOST_ELEMENTS:
            raise ValueError(f"{self} has too many elements to list")
        return [RingElement(self, a) for a in self._values()]

    def units(self):
        """The elements that have an inverse, for a finite ring."""
        return [a for a in self.elements() if a.is_unit()]

    def unit_group(self):
        """The group of the units, with multiplication."""
        from .groups import Group
        G = Group(identity=self.one)
        have = {self.one}
        for a in self.units():
            if a not in have:
                G = Group(*G.generators, a, identity=self.one)
                have = set(G.elements())
        G.name = f"units of {self}"
        return G

    def zero_divisors(self):
        """The a, not 0, with a*b = 0 or b*a = 0 for some b that is not 0. In a
        finite ring these are the ones without an inverse."""
        return [a for a in self.elements() if a and not a.is_unit()]

    def nilpotents(self):
        """The elements that have a power that is 0."""
        return [a for a in self.elements() if a.is_nilpotent()]

    def idempotents(self):
        """The elements with a*a = a."""
        return [a for a in self.elements() if a.is_idempotent()]

    def ideals(self):
        """All the ideals of a finite commutative ring, as lists of elements,
        smallest first."""
        if not self.is_commutative():
            raise TypeError("this is for commutative rings")
        n = self.order()
        if n > 1000:
            raise ValueError("this is for rings with up to 1000 elements")
        values = [a.value for a in self.elements()]
        single = {frozenset([self._mul(a, b) for b in values]) for a in values}
        found, pending = set(single), list(single)
        while pending:
            I = pending.pop()
            for J in single:
                if not J <= I:
                    both = frozenset([self._add(a, b) for a in I for b in J])
                    if both not in found:
                        found.add(both)
                        pending.append(both)
        places = {a: i for i, a in enumerate(values)}
        return [[RingElement(self, a) for a in sorted(I, key=places.get)]
                for I in sorted(found, key=lambda I: (len(I), sorted(places[a] for a in I)))]

    def addition_table(self):
        """The table of a + b, as rows of elements."""
        every = self.elements()
        return [[a + b for b in every] for a in every]

    def multiplication_table(self):
        """The table of a * b, as rows of elements."""
        every = self.elements()
        return [[a * b for b in every] for a in every]


class _Integers(Ring):
    """The whole numbers."""

    def _read(self, x):
        if isinstance(x, RingElement):
            if isinstance(x.ring, _Integers):
                return x.value
            if isinstance(x.ring, _Rationals) and isinstance(x.value, int):
                return x.value
            raise TypeError(f"{x!r} is not in ZZ")
        if isinstance(x, str):
            x = QQ._read(x)
        if isinstance(x, _Q) and x.q == 1:
            return x.p
        return _whole_number(x, "ZZ")

    def _add(self, a, b):
        return a + b

    def _sub(self, a, b):
        return a - b

    def _neg(self, a):
        return -a

    def _mul(self, a, b):
        return a * b

    def _inverse(self, a):
        if a in (1, -1):
            return a
        raise ZeroDivisionError(f"{a} has no inverse in ZZ")

    def _divide(self, a, b):
        if not b or a % b:
            raise ZeroDivisionError(f"{a}/{b} is not in ZZ")
        return a // b

    def _divmod(self, a, b):
        return divmod(a, b)

    def _xgcd(self, a, b):
        return _xgcd(a, b)

    def _factor(self, a):
        if not a:
            raise ValueError("0 has no factorization")
        return (1 if a > 0 else -1), [(p, e) for p, e in factorint(abs(a)).items()]

    def _as_int(self, a):
        return a

    def _order_of(self, a):
        if a in (1, -1):
            return 1 if a == 1 else 2
        raise ValueError(f"no power of {a} is 1")

    def _text(self, a):
        return str(a)

    def is_integral_domain(self):
        return True

    def characteristic(self):
        return 0

    def ideal(self, *generators):
        from .ideals import Ideal
        return Ideal(self, *generators)

    def __repr__(self):
        return "ZZ"


def _fraction(p, q=1):
    """p/q as an int if it is one, else as a _Q."""
    x = _Q(p, q)
    return x.p if x.q == 1 else x


def _simplify(x):
    return x.p if x.q == 1 else x


class _Rationals(Ring):
    """The fractions. QQ(3), QQ(1, 3) and QQ("1/3") are elements."""

    def __call__(self, x, q=1):
        if q == 1:
            return super().__call__(x)
        return super().__call__(x) / q

    def _read(self, x):
        if isinstance(x, bool):
            raise TypeError("QQ needs a number")
        if isinstance(x, int):
            return x
        if isinstance(x, _Q):
            return _simplify(x)
        if isinstance(x, RingElement):
            if isinstance(x.ring, (_Rationals, _Integers)):
                return x.value
            raise TypeError(f"{x!r} is not in QQ")
        if isinstance(x, str) and "/" in x:
            top, bottom = (_Q.of(Num(s.strip())) for s in x.split("/"))
            return _simplify(top / bottom)
        return _simplify(_Q.of(Num(x)))

    def _add(self, a, b):
        if type(a) is int and type(b) is int:
            return a + b
        return _simplify(_Q.of(a) + b)

    def _sub(self, a, b):
        if type(a) is int and type(b) is int:
            return a - b
        return _simplify(_Q.of(a) - b)

    def _neg(self, a):
        return -a

    def _mul(self, a, b):
        if type(a) is int and type(b) is int:
            return a * b
        return _simplify(_Q.of(a) * b)

    def _divide(self, a, b):
        if not b:
            raise ZeroDivisionError("division by zero")
        if type(a) is int and type(b) is int and not a % b:
            return a // b
        return _simplify(_Q.of(a) / b)

    def _inverse(self, a):
        return self._divide(1, a)

    def _as_int(self, a):
        if isinstance(a, int):
            return a
        raise ValueError(f"{self._text(a)} is not a whole number")

    def _order_of(self, a):
        return ZZ._order_of(a)

    def _element_num(self, a):
        """The number as a Num."""
        return _Q.of(a).num()

    def _element_numerator(self, a):
        return _Q.of(a).p

    def _element_denominator(self, a):
        return _Q.of(a).q

    def _text(self, a):
        return str(a) if isinstance(a, int) else f"{a.p}/{a.q}"

    def _simple(self, a):
        return isinstance(a, int)

    def is_field(self):
        return True

    def characteristic(self):
        return 0

    def __repr__(self):
        return "QQ"


ZZ = _Integers()
QQ = _Rationals()


class IntegersMod(Ring):
    """The whole numbers modulo n.

    Parameters
    ----------
    n : int
        The modulus, 1 or more.

    Raises
    ------
    ValueError
        If n isn't 1 or more.

    See Also
    --------
    GF : Fields with ``p**k`` elements.
    units_group : The group of the numbers with an inverse.
    Ring : What all rings can do.

    Notes
    -----
    It is a field if n is a prime.

    Examples
    --------
    >>> R = IntegersMod(12)
    >>> R(5) * R(7)
    11
    >>> R(5)**-1
    5
    >>> R.units()
    [1, 5, 7, 11]
    >>> IntegersMod(7).is_field()
    True
    """

    def __init__(self, n):
        self.n = _whole_number(n, "IntegersMod")
        if self.n < 1:
            raise ValueError("IntegersMod needs n >= 1")
        self._one = 1 % self.n
        self._prime = None

    def _key(self):
        return self.n

    def _read(self, x):
        if isinstance(x, RingElement):
            if isinstance(x.ring, IntegersMod) and x.ring.n % self.n == 0:
                return x.value % self.n
            if x.ring is not ZZ and x.ring is not QQ:
                raise TypeError(f"{x!r} is not in {self}")
            x = x.value
        if isinstance(x, str):
            x = QQ._read(x)
        if isinstance(x, _Q):
            return x.p * _inverse_mod(x.q, self.n) % self.n
        return _whole_number(x, "IntegersMod") % self.n

    def _add(self, a, b):
        return (a + b) % self.n

    def _sub(self, a, b):
        return (a - b) % self.n

    def _neg(self, a):
        return -a % self.n

    def _mul(self, a, b):
        return a * b % self.n

    def _power(self, a, n):
        return pow(a, n, self.n) if n >= 0 else pow(self._inverse(a), -n, self.n)

    def _inverse(self, a):
        return _inverse_mod(a, self.n)

    def _divide(self, a, b):
        """Also where b has no inverse, if there is an answer."""
        g, s, _ = _xgcd(b, self.n)
        if a % g:
            raise ZeroDivisionError(f"{a} is not a multiple of {b} modulo {self.n}")
        return a // g * s % (self.n // g)

    def _is_nilpotent(self, a):
        return pow(a, self.n.bit_length(), self.n) == 0

    def _order_of(self, a):
        self._inverse_or_error(a)
        return _order_from(lambda k: pow(a, k, self.n) == self._one, carmichael(self.n))

    def _additive_order(self, a):
        return self.n // gcd(a, self.n)

    def _as_int(self, a):
        return a

    def _text(self, a):
        return str(a)

    def _values(self):
        return range(self.n)

    def is_field(self):
        if self._prime is None:
            self._prime = isprime(self.n)
        return self._prime

    def _from_number(self, k):
        return k

    def is_finite(self):
        return True

    def order(self):
        return self.n

    def characteristic(self):
        """How often you add 1 to get 0, which is n."""
        return self.n

    def unit_group(self):
        """The group of the numbers that have an inverse."""
        from .named_groups import units_group
        return units_group(self.n)

    def count_units(self):
        """How many elements have an inverse: totient(n)."""
        return totient(self.n)

    # what a finite field also has, so that Z/p can be used like GF(p)
    @property
    def degree(self):
        """The degree as a finite field, which is 1."""
        return 1

    def __repr__(self):
        return f"Z/{self.n}"


class MatrixRing(Ring):
    """The square matrices with entries in a ring.

    Parameters
    ----------
    base : Ring
        The ring of the entries.
    n : int
        How many rows and columns.

    Raises
    ------
    TypeError
        If base isn't a commutative ring.
    ValueError
        If n is below 1.

    See Also
    --------
    Matrix : Matrices of real or complex numbers.
    general_linear_group : The matrices with an inverse.

    Notes
    -----
    An element also has det(), trace() and rows(), and ``A[0, 1]`` is an entry. You can use the
    elements to make a Group.

    Examples
    --------
    >>> M = MatrixRing(IntegersMod(5), 2)
    >>> A = M([[1, 2], [3, 4]])
    >>> A.det()
    3
    >>> A * A**-1
    [[1, 0], [0, 1]]
    >>> M.order()
    625
    """

    def __init__(self, base, n):
        if not isinstance(base, Ring) or not base.is_commutative():
            raise TypeError("MatrixRing needs a commutative ring for the entries")
        self.base, self.n = base, _whole_number(n, "MatrixRing")
        if self.n < 1:
            raise ValueError("MatrixRing needs n >= 1")
        self._zero = ((base._zero,) * n,) * n
        self._one = tuple(tuple(base._one if i == j else base._zero for j in range(n))
                          for i in range(n))

    def _key(self):
        return self.base, self.n

    def _read(self, x):
        if isinstance(x, RingElement) and isinstance(x.ring, MatrixRing) \
                and x.ring.n == self.n:
            x = [[RingElement(x.ring.base, c) for c in r] for r in x.value]
        if isinstance(x, Matrix):
            x = x.entries
        if isinstance(x, (list, tuple)):
            if len(x) != self.n or any(len(r) != self.n for r in x):
                raise ValueError(f"this needs {self.n} rows of {self.n}")
            return tuple(tuple(self.base._read(c) for c in r) for r in x)
        x = self.base._read(x)                               # a number: times 1
        return tuple(tuple(x if i == j else self.base._zero for j in range(self.n))
                     for i in range(self.n))

    def _add(self, a, b):
        add = self.base._add
        return tuple([tuple([add(x, y) for x, y in zip(r, s)]) for r, s in zip(a, b)])

    def _neg(self, a):
        return tuple(tuple(self.base._neg(x) for x in r) for r in a)

    def _mul(self, a, b):
        columns = list(zip(*b))
        if isinstance(self.base, IntegersMod):
            n = self.base.n
            return tuple([tuple([sum([x * y for x, y in zip(r, c)]) % n for c in columns])
                          for r in a])
        add, mul = self.base._add, self.base._mul
        out = []
        for r in a:
            row = []
            for c in columns:
                total = mul(r[0], c[0])
                for x, y in zip(r[1:], c[1:]):
                    total = add(total, mul(x, y))
                row.append(total)
            out.append(tuple(row))
        return tuple(out)

    def _element_charpoly(self, a):
        """The characteristic polynomial det(x - self), by a method without
        division, so that it works over every ring."""
        from .polynomial_rings import PolynomialRing
        return RingElement(PolynomialRing(self.base, "x"), self._charpoly(a))

    def _charpoly(self, a):
        # Berkowitz: from the characteristic polynomial of each corner of the
        # matrix to the next one. Here the highest power is first.
        R, n = self.base, self.n
        poly = [R._one]
        for k in range(n):
            row, column = a[k][:k], [a[i][k] for i in range(k)]
            step = [R._one, R._neg(a[k][k])]
            v = column
            for _ in range(k):
                step.append(R._neg(_dot(R, row, v)))
                v = [_dot(R, a[i][:k], v) for i in range(k)]
            poly = [_dot(R, [step[i - j] for j in range(len(poly)) if 0 <= i - j < len(step)],
                         [poly[j] for j in range(len(poly)) if 0 <= i - j < len(step)])
                    for i in range(k + 2)]
        return tuple(reversed(poly))

    def _det(self, a):
        c = self._charpoly(a)[0]
        return c if self.n % 2 == 0 else self.base._neg(c)

    def _element_det(self, a):
        """The determinant, in the ring of the entries."""
        return RingElement(self.base, self._det(a))

    def _element_trace(self, a):
        """The sum of the diagonal."""
        total = self.base._zero
        for i in range(self.n):
            total = self.base._add(total, a[i][i])
        return RingElement(self.base, total)

    def _element_transpose(self, a):
        return RingElement(self, tuple(zip(*a)))

    def _element_rows(self, a):
        """The entries, as lists."""
        return [[RingElement(self.base, x) for x in r] for r in a]

    def _inverse(self, a):
        try:
            unit = self.base._inverse(self._det(a))
        except ZeroDivisionError:
            raise ZeroDivisionError("this matrix has no inverse") from None
        # Cayley-Hamilton: the characteristic polynomial of a is 0 at a
        poly = self._charpoly(a)
        total = self._zero
        for c in reversed(poly[1:]):
            total = self._mul(total, a)
            total = tuple(tuple(self.base._add(x, c) if i == j else x for j, x in enumerate(r))
                          for i, r in enumerate(total))
        if self.n % 2 == 0:
            unit = self.base._neg(unit)
        return tuple(tuple(self.base._mul(unit, x) for x in r) for r in total)

    def _is_nilpotent(self, a):
        return all(self.base._is_nilpotent(c) for c in self._charpoly(a)[:-1])

    def _part(self, a, index):
        if isinstance(index, tuple):
            return RingElement(self.base, a[index[0]][index[1]])
        return [RingElement(self.base, x) for x in a[index]]

    def _text(self, a):
        return "[" + ", ".join("[" + ", ".join(self.base._text(x) for x in r) + "]"
                               for r in a) + "]"

    def _values(self):
        rows = [()]
        base = [x.value for x in self.base.elements()]
        for _ in range(self.n):
            rows = [r + (x,) for r in rows for x in base]
        out = [()]
        for _ in range(self.n):
            out = [a + (r,) for a in out for r in rows]
        return out

    def is_commutative(self):
        return self.n == 1 or self.base._one == self.base._zero

    def is_field(self):
        return self.n == 1 and self.base.is_field()

    def is_integral_domain(self):
        return self.n == 1 and self.base.is_integral_domain()

    def is_finite(self):
        return self.base.is_finite()

    def order(self):
        return self.base.order() ** self.n ** 2

    def characteristic(self):
        """How often you add 1 to get 0, or 0 if that never happens."""
        return self.base.characteristic()

    def __repr__(self):
        return f"{self.n} x {self.n} matrices over {self.base}"


def _dot(R, a, b):
    total = R._zero
    for x, y in zip(a, b):
        total = R._add(total, R._mul(x, y))
    return total


class ProductRing(Ring):
    """The product of rings: lists with one element from each.

    Parameters
    ----------
    *rings : Ring
        The rings.

    Raises
    ------
    TypeError
        If something isn't a ring.

    See Also
    --------
    direct_product : The same for groups.

    Notes
    -----
    The elements are added and multiplied part by part.

    Examples
    --------
    >>> R = ProductRing(ZZ, IntegersMod(4))
    >>> R((3, 2)) * R((5, 3))
    (15, 2)
    """

    def __init__(self, *rings):
        if not rings or not all(isinstance(R, Ring) for R in rings):
            raise TypeError("ProductRing needs rings")
        self.rings = rings
        self._zero = tuple(R._zero for R in rings)
        self._one = tuple(R._one for R in rings)

    def _key(self):
        return self.rings

    def _read(self, x):
        if isinstance(x, (tuple, list)):
            if len(x) != len(self.rings):
                raise ValueError(f"this needs {len(self.rings)} parts")
            return tuple(R._read(c) for R, c in zip(self.rings, x))
        return tuple(R._read(x) for R in self.rings)

    def _add(self, a, b):
        return tuple([R._add(x, y) for R, x, y in zip(self.rings, a, b)])

    def _neg(self, a):
        return tuple([R._neg(x) for R, x in zip(self.rings, a)])

    def _mul(self, a, b):
        return tuple([R._mul(x, y) for R, x, y in zip(self.rings, a, b)])

    def _inverse(self, a):
        return tuple([R._inverse(x) for R, x in zip(self.rings, a)])

    def _divide(self, a, b):
        return tuple([R._divide(x, y) for R, x, y in zip(self.rings, a, b)])

    def _is_nilpotent(self, a):
        return all(R._is_nilpotent(x) for R, x in zip(self.rings, a))

    def _additive_order(self, a):
        out = 1
        for R, x in zip(self.rings, a):
            n = R._additive_order(x)
            out = out * n // (gcd(out, n) or 1)
        return out

    def _part(self, a, index):
        return RingElement(self.rings[index], a[index])

    def _text(self, a):
        return "(" + ", ".join(R._text(x) for R, x in zip(self.rings, a)) + ")"

    def _values(self):
        out = [()]
        for R in self.rings:
            out = [a + (x.value,) for a in out for x in R.elements()]
        return out

    def is_commutative(self):
        return all(R.is_commutative() for R in self.rings)

    def is_field(self):
        return len(self.rings) == 1 and self.rings[0].is_field()

    def is_integral_domain(self):
        return len(self.rings) == 1 and self.rings[0].is_integral_domain()

    def is_finite(self):
        return all(R.is_finite() for R in self.rings)

    def order(self):
        n = 1
        for R in self.rings:
            n *= R.order()
        return n

    def characteristic(self):
        """How often you add 1 to get 0, or 0 if that never happens."""
        out = 1
        for R in self.rings:
            n = R.characteristic()
            if not n:
                return 0
            out = out * n // gcd(out, n)
        return out

    def __repr__(self):
        return " x ".join(map(repr, self.rings))
