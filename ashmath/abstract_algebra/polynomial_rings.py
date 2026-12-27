"""Polynomials in one or several variables, with coefficients in any ring."""

from ..core.matrix import Matrix
from ..core.num import Num
from ..core.polynomial import Polynomial, _Q
from ..core.precision import _whole_number
from .rings import QQ, ZZ, IntegersMod, Ring, RingElement, _fraction, _simplify

__all__ = ["PolynomialRing", "factor", "cyclotomic_polynomial"]


def PolynomialRing(base, *names, order="grevlex"):
    """The polynomials in some variables, with coefficients in a ring.

    Parameters
    ----------
    base : Ring
        The ring of the coefficients. It must be commutative.
    *names : str
        The names of the variables.
    order : {"grevlex", "lex", "grlex"}, optional
        Which term of a polynomial in several variables comes first.

    Returns
    -------
    Ring
        The ring. Its variables are in .variables, and R.x is the one that is called x.

    Raises
    ------
    TypeError
        If base isn't a commutative ring.
    ValueError
        If two variables have the same name.

    See Also
    --------
    Polynomial : Polynomials with ordinary numbers.
    Ideal : Ideals and Groebner bases.
    factor : Factors a polynomial.

    Notes
    -----
    A polynomial f in one variable has f.factor(), f.gcd(g), f.roots(), f.degree(), f.derivative(),
    f.discriminant() and f.resultant(g), and divmod(f, g) divides with remainder.
    In several variables f.factor() needs coefficients from a field.

    Examples
    --------
    >>> R = PolynomialRing(QQ, "x")
    >>> x = R.x
    >>> f = x**4 - 1
    >>> f.factor()
    (1, [(x - 1, 1), (x + 1, 1), (x**2 + 1, 1)])
    >>> f.gcd(x**3 - 1)
    x - 1
    >>> divmod(f, x**2 + 2)
    (x**2 - 2, 3)

    Two variables over the field with 7 elements:

    >>> R = PolynomialRing(GF(7), "x", "y")
    >>> x, y = R.variables
    >>> (x + y)**7
    x**7 + y**7
    """
    if not isinstance(base, Ring) or not base.is_commutative():
        raise TypeError("the coefficients must be in a commutative ring, such as QQ or GF(7)")
    if len(names) == 1 and isinstance(names[0], (list, tuple)):
        names = tuple(names[0])
    names = tuple(n.strip() for name in names for n in name.split(",")) or ("x",)
    if any(not n.isidentifier() for n in names) or len(set(names)) < len(names):
        raise ValueError("the variables need different names, like \"x\", \"y\"")
    if len(names) == 1:
        return _OneVariable(base, names[0])
    from .many_variables import ManyVariables
    return ManyVariables(base, names, order)


def _join(parts):
    """The text of a sum from its terms."""
    text = parts[0] if parts else "0"
    for p in parts[1:]:
        text += f" - {p[1:]}" if p[0] == "-" else f" + {p}"
    return text


def _term(R, c, power):
    """The text of c * power."""
    if not power:
        text = R._text(c)
        return text if R._simple(c) or isinstance(c, _Q) else f"({text})"
    if c == R._one:
        return power
    if not isinstance(R, IntegersMod) and c == R._neg(R._one):
        return "-" + power
    text = R._text(c)
    return f"{text}*{power}" if R._simple(c) or isinstance(c, _Q) else f"({text})*{power}"


def _pack_multiply(a, b):
    """The product of two lists of ints as polynomials, by one product of big
    ints: a and b at a power of 2 so large that the coefficients can't mix."""
    signed = min(a) < 0 or min(b) < 0
    most = max(map(abs, a)) * max(map(abs, b)) * min(len(a), len(b))
    size = most.bit_length() // 8 + 1 + signed

    def pack(c):
        if signed:
            up = b"".join([(x if x > 0 else 0).to_bytes(size, "little") for x in c])
            down = b"".join([(-x if x < 0 else 0).to_bytes(size, "little") for x in c])
            return int.from_bytes(up, "little") - int.from_bytes(down, "little")
        return int.from_bytes(b"".join([x.to_bytes(size, "little") for x in c]), "little")
    n = len(a) + len(b) - 1
    product = pack(a) * pack(b)
    if signed:
        half = 1 << (8 * size - 1)                    # add this to each, so none is negative
        product += int.from_bytes(half.to_bytes(size, "little") * n, "little")
        data = product.to_bytes(size * (n + 1), "little")
        return [int.from_bytes(data[i:i + size], "little") - half
                for i in range(0, size * n, size)]
    data = product.to_bytes(size * (n + 1), "little")
    return [int.from_bytes(data[i:i + size], "little") for i in range(0, size * n, size)]


class _OneVariable(Ring):
    """Polynomials in one variable. A value is the tuple of the coefficients,
    the constant first and without zeros at the end."""

    _zero = ()

    def __init__(self, base, name):
        self.base, self.name = base, name
        self._one = self._trim([base._one])

    def _key(self):
        return self.base, self.name

    @property
    def _field(self):
        return self.base.is_field()

    def _trim(self, c):
        zero, n = self.base._zero, len(c)
        while n and c[n - 1] == zero:
            n -= 1
        return tuple(c[:n])

    @property
    def x(self):
        """The variable, whatever its name is."""
        return RingElement(self, self._trim([self.base._zero, self.base._one]))
    generator = x

    @property
    def variables(self):
        return (self.x,)

    def __getattr__(self, name):                      # PolynomialRing(QQ, "t").t
        if name.startswith("_") or name != self.name:
            raise AttributeError(f"{type(self).__name__} has no {name}")
        return self.x

    def __call__(self, x):
        if isinstance(x, _OneVariable):
            raise TypeError("this is a ring, not an element")
        return super().__call__(x)

    def _read(self, x):
        if isinstance(x, RingElement):
            if x.ring == self:
                return x.value
            if isinstance(x.ring, _OneVariable):
                if x.ring.name != self.name:
                    if isinstance(self.base, _OneVariable):
                        return self._trim([self.base._read(x)])
                    raise TypeError(f"{x!r} is not in {self}")
                return self._trim([self.base._read(RingElement(x.ring.base, c))
                                   for c in x.value])
            return self._trim([self.base._read(x)])
        if isinstance(x, Polynomial):
            return self._trim([self.base._read(c) for c in x._c])
        if isinstance(x, (list, tuple)):
            return self._trim([self.base._read(c) for c in x])
        if callable(x) and not isinstance(x, Num):
            return self._read(x(self.x))
        return self._trim([self.base._read(x)])

    def _add(self, a, b):
        if len(a) < len(b):
            a, b = b, a
        add = self.base._add
        out = [add(x, y) for x, y in zip(a, b)]
        return self._trim(out) if len(a) == len(b) else tuple(out) + a[len(b):]

    def _neg(self, a):
        return tuple([self.base._neg(x) for x in a])

    def _scale(self, a, c):
        mul = self.base._mul
        return self._trim([mul(x, c) for x in a])

    def _mul(self, a, b):
        if not a or not b:
            return ()
        R = self.base
        if R is QQ and len(a) > 1 and len(b) > 1 \
                and not all([type(x) is int for x in a + b]):
            from .factoring import primitive
            (c, a), (d, b) = primitive(a), primitive(b)
            c = QQ._mul(c, d)
            top, bottom = (c, 1) if type(c) is int else (c.p, c.q)
            return tuple([_fraction(x * top, bottom) for x in self._mul(a, b)])
        if len(a) > 8 and len(b) > 8 and (isinstance(R, IntegersMod) or R is ZZ or R is QQ):
            out = _pack_multiply(a, b)
            return self._trim([x % R.n for x in out] if isinstance(R, IntegersMod) else out)
        if isinstance(R, IntegersMod):
            out = [0] * (len(a) + len(b) - 1)
            for i, x in enumerate(a):
                if x:
                    for j, y in enumerate(b):
                        out[i + j] += x * y
            return self._trim([x % R.n for x in out])
        add, mul, zero = R._add, R._mul, R._zero
        out = [zero] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            if x != zero:
                for j, y in enumerate(b):
                    out[i + j] = add(out[i + j], mul(x, y))
        return self._trim(out)

    def _divmod(self, a, b):
        if not b:
            raise ZeroDivisionError("division by zero")
        if len(a) < len(b):
            return (), a
        R, n = self.base, len(b) - 1
        if R is QQ and b[-1] == 1 and all([type(x) is int for x in b]) \
                and not all([type(x) is int for x in a]):
            from .factoring import primitive
            c, a = primitive(a)                         # fractions are slow
            return tuple(self._scale(x, c) for x in self._divmod(a, b))
        rest, out = list(a), [self.base._zero] * (len(a) - n)
        lead, zero = b[-1], R._zero
        inverse = R._one if lead == R._one else None
        if inverse is None:
            try:
                inverse = R._inverse(lead)
            except ZeroDivisionError:
                pass                                    # it may still divide each one
        low = [(j, y) for j, y in enumerate(b[:-1]) if y != zero]
        mod = R.n if isinstance(R, IntegersMod) else 0
        for i in range(len(a) - n - 1, -1, -1):
            c = rest[i + n] % mod if mod else rest[i + n]
            if c == zero:
                continue
            if inverse is None:
                c = R._divide(c, lead)
            elif inverse != R._one:
                c = R._mul(c, inverse)
            out[i] = c
            if mod:
                for j, y in low:
                    rest[i + j] -= c * y
            else:
                for j, y in low:
                    rest[i + j] = R._sub(rest[i + j], R._mul(c, y))
        return self._trim(out), self._trim([x % mod for x in rest[:n]] if mod else rest[:n])

    def _inverse(self, a):
        if len(a) == 1:
            return self._trim([self.base._inverse(a[0])])
        raise ZeroDivisionError(f"{self._text(a)} has no inverse in {self}")

    def _divide(self, a, b):
        q, r = self._divmod(a, b)
        if r:
            raise ZeroDivisionError(f"{self._text(a)} is not a multiple of {self._text(b)}")
        return q

    def _nice_unit(self, a):
        """1 / the first coefficient."""
        if not a:
            return self._one
        try:
            return self._trim([self.base._inverse(a[-1])])
        except ZeroDivisionError:
            return self._one

    def _xgcd(self, a, b):
        if not self._field:
            raise TypeError(f"xgcd needs coefficients in a field, not {self.base}")
        return super()._xgcd(a, b)

    def _gcd(self, a, b):
        """The gcd with first coefficient 1 (over ZZ, positive)."""
        if self.base is ZZ or self.base is QQ:
            from .factoring import gcd_over_integers, primitive
            if not a or not b:
                a = a or b
                return self._mul(a, self._nice_unit(a)) if self.base is QQ or not a or a[-1] > 0 \
                    else self._neg(a)
            (c, a), (d, b) = primitive(a), primitive(b)
            g = gcd_over_integers(a, b)
            if self.base is QQ:
                return tuple(_simplify(_Q(x, g[-1])) for x in g)
            c = ZZ._xgcd(c, d)[0]
            return tuple(c * x for x in g)
        if not self._field:
            raise TypeError(f"gcd needs coefficients in a field or ZZ, not {self.base}")
        while b:
            a, b = b, self._divmod(a, b)[1]
        return self._mul(a, self._nice_unit(a))

    def _power_mod(self, a, n, m):
        """a**n modulo the polynomial m."""
        out = self._divmod(self._one, m)[1]
        a = self._divmod(a, m)[1]
        for bit in bin(n)[2:]:
            out = self._divmod(self._mul(out, out), m)[1]
            if bit == "1":
                out = self._divmod(self._mul(out, a), m)[1]
        return out

    def _factor(self, a):
        from .factoring import factor_polynomial
        return factor_polynomial(self, a)

    def _derivative(self, a):
        R = self.base
        return self._trim([R._mul(R._read(k), x) for k, x in enumerate(a)][1:])

    def _evaluate(self, a, x):
        if isinstance(x, RingElement):
            if x.ring == self.base:
                x, total, add, mul = x.value, self.base._zero, self.base._add, self.base._mul
                for c in reversed(a):
                    total = add(mul(total, x), c)
                return RingElement(self.base, total)
            total = x.ring.zero
        elif isinstance(x, Matrix):
            total, one = Matrix.zeros(x.shape[0]), Matrix.identity(x.shape[0])
            for c in reversed(a):
                total = total @ x + one * _Q.of(c).num()
            return total
        elif self.base is QQ or self.base is ZZ:
            if isinstance(x, int):
                return self._evaluate(a, self.base(x))
            return Polynomial([_Q.of(c) for c in a] or [0])(x)
        else:
            return self._evaluate(a, self.base(x))
        for c in reversed(a):
            total = total * x + RingElement(self.base, c)
        return total

    def _part(self, a, k):
        return RingElement(self.base, a[k] if 0 <= k < len(a) else self.base._zero)

    def _as_int(self, a):
        if len(a) > 1:
            raise TypeError(f"{self._text(a)} is not a whole number")
        return self.base._as_int(a[0]) if a else 0

    def _text(self, a):
        x = self.name
        return _join([_term(self.base, c, "" if not k else x if k == 1 else f"{x}**{k}")
                      for k, c in reversed(list(enumerate(a))) if c != self.base._zero])

    def _is_nilpotent(self, a):
        return all(self.base._is_nilpotent(c) for c in a)

    def _order_of(self, a):
        if len(a) == 1:
            return self.base._order_of(a[0])
        raise ValueError(f"no power of {self._text(a)} is 1")

    def _resultant(self, a, b):
        R = self.base
        if not a or not b:
            return R._zero
        if self._field:
            total = R._one
            while len(b) > 1:
                r = self._divmod(a, b)[1]
                if not r:
                    return R._zero
                total = R._mul(total, R._power(b[-1], len(a) - len(r)))
                if (len(a) - 1) * (len(b) - 1) % 2:
                    total = R._neg(total)
                a, b = b, r
            return R._mul(total, R._power(b[0], len(a) - 1))
        if R is ZZ:
            return _OneVariable(QQ, self.name)._resultant(a, b)
        # Sylvester's determinant works in every ring
        from .rings import MatrixRing
        m, n = len(a) - 1, len(b) - 1
        if m + n == 0:
            return R._one
        rows = [[R._zero] * i + list(reversed(a)) + [R._zero] * (n - 1 - i) for i in range(n)] \
            + [[R._zero] * i + list(reversed(b)) + [R._zero] * (m - 1 - i) for i in range(m)]
        return MatrixRing(R, m + n)._det(tuple(map(tuple, rows)))

    # -- methods of the elements --
    def _element_degree(self, a):
        """The highest power, or -1 for 0."""
        return len(a) - 1

    def _element_coefficients(self, a):
        """The coefficients, lowest power first."""
        return [RingElement(self.base, c) for c in a]

    def _element_leading_coefficient(self, a):
        return RingElement(self.base, a[-1] if a else self.base._zero)

    def _element_is_monic(self, a):
        """Is the first coefficient 1?"""
        return bool(a) and a[-1] == self.base._one

    def _element_monic(self, a):
        """It divided by its first coefficient."""
        return RingElement(self, self._scale(a, self.base._inverse(a[-1])) if a else a)

    def _element_derivative(self, a):
        return RingElement(self, self._derivative(a))

    def _element_resultant(self, a, b):
        """0 exactly if the two have a root in common, in some bigger field."""
        return RingElement(self.base, self._resultant(a, self._read(b)))

    def _element_discriminant(self, a):
        """0 exactly if it has a double root, in some bigger field."""
        n = len(a) - 1
        if n < 1:
            raise ValueError("a discriminant needs a polynomial of degree 1 or more")
        R, d = self.base, self._derivative(a)
        r = self._resultant(a, d)
        # the formula is for a derivative of degree n - 1
        r = R._mul(r, R._power(a[-1], n - len(d))) if d else R._zero
        r = R._divide(r, a[-1])
        return RingElement(R, R._neg(r) if n * (n - 1) // 2 % 2 else r)

    def _element_roots(self, a, ring=None):
        """Its roots in the ring of the coefficients (or in a bigger ring), as
        {root: how often}."""
        if ring is not None:
            return PolynomialRing(ring, self.name)(RingElement(self, a)).roots()
        if not a:
            raise ValueError("every element is a root of 0")
        R = self.base
        if R.is_finite() and not self._field:
            out = {}
            for r in R.elements():
                k, rest = 0, a
                while rest:
                    q, left = self._divmod(rest, self._trim([R._neg(r.value), R._one]))
                    if left:
                        break
                    rest, k = q, k + 1
                if k:
                    out[r] = k
            return out
        out = {}
        for f, k in self._factor(a)[1]:
            if len(f) == 2:
                try:
                    out[RingElement(R, R._divide(R._neg(f[0]), f[1]))] = k
                except ZeroDivisionError:
                    pass
        return out

    def _element_is_squarefree(self, a):
        """Has it no factor twice?"""
        return bool(a) and len(self._gcd(a, self._derivative(a))) <= 1

    def _element_power_mod(self, a, n, m):
        """self**n modulo the polynomial m."""
        return RingElement(self, self._power_mod(a, _whole_number(n, "power_mod"),
                                                 self._read(m)))

    def _element_content(self, a):
        """The gcd of the coefficients, over ZZ."""
        from .factoring import primitive
        return RingElement(self.base, primitive(a)[0] if a else 0)

    def _element_is_eisenstein(self, a, p):
        """Does Eisenstein's criterion with the prime p show that it can't be
        factored over QQ? (If not, that says nothing.)"""
        from .factoring import primitive
        c = primitive(a)[1] if a else ()
        return len(c) > 1 and c[-1] % p != 0 and all(x % p == 0 for x in c[:-1]) \
            and c[0] % (p * p) != 0

    def _element_polynomial(self, a):
        """The same as a Polynomial, which works with derivative, integral, ..."""
        return Polynomial([_Q.of(c) for c in a] or [0], self.name)

    def is_integral_domain(self):
        return self.base.is_integral_domain()

    def characteristic(self):
        return self.base.characteristic()

    def ideal(self, *generators):
        """The ideal of all sums of multiples of these."""
        from .ideals import Ideal
        return Ideal(self, *generators)

    def quotient(self, *generators):
        """The quotient ring by the ideal of these."""
        from .ideals import QuotientRing
        return QuotientRing(self, self.ideal(*generators))

    def __repr__(self):
        return f"{self.base}[{self.name}]" if len(repr(self.base)) < 20 \
            else f"polynomials in {self.name} over {self.base}"


def factor(f, field=None):
    """Factor a polynomial.

    Parameters
    ----------
    f : function, Polynomial or RingElement
        What to factor.
    field : Ring, optional
        Over which field. The fractions if you leave it out.

    Returns
    -------
    (constant, list)
        The constant, and a list of (factor, power). The factors can't be factored any further.

    Raises
    ------
    TypeError
        If f is just a number, or the ring has no factoring.

    See Also
    --------
    factorint : For whole numbers.
    polyroots : The roots as numbers.

    Examples
    --------
    >>> factor(lambda x: x**4 - 1)
    (1, [(x - 1, 1), (x + 1, 1), (x**2 + 1, 1)])

    More factors in a larger field:

    >>> factor(lambda x: x**4 + 1, GF(5))
    (1, [(x**2 + 2, 1), (x**2 + 3, 1)])
    >>> factor(lambda x: x**4 - 4, QuadraticField(2))
    (1, [(x - sqrt(2), 1), (x + sqrt(2), 1), (x**2 + 2, 1)])

    Several variables:

    >>> x, y = PolynomialRing(QQ, "x", "y").variables
    >>> factor(x**4 + 4*y**4)
    (1, [(x**2 + 2*x*y + 2*y**2, 1), (x**2 - 2*x*y + 2*y**2, 1)])
    """
    if isinstance(f, RingElement):
        if field is None:
            return f.factor()
        names = getattr(f.ring, "names", None) or (getattr(f.ring, "name", "x"),)
        return PolynomialRing(field, *names)(f).factor()
    name = "x"
    if isinstance(f, Polynomial):
        name = f.var
    elif getattr(f, "__code__", None) is not None and f.__code__.co_argcount == 1:
        name = f.__code__.co_varnames[0]
    elif not callable(f) and not isinstance(f, (list, tuple)):
        raise TypeError("factor needs a polynomial: use factorint for numbers")
    return PolynomialRing(field or QQ, name)(f).factor()


def cyclotomic_polynomial(n, name="x"):
    """The n-th cyclotomic polynomial.

    Parameters
    ----------
    n : int
        Which one, 1 or more.
    name : str, optional
        The name of the variable.

    Returns
    -------
    RingElement
        The polynomial with whole coefficients whose roots are the ``e**(2 pi i k/n)`` where k
        and n share no factor.

    Raises
    ------
    ValueError
        If n is below 1.

    See Also
    --------
    roots_of_unity : The roots.
    CyclotomicField : The field with one of these roots.

    Notes
    -----
    ``x**n - 1`` is the product of these for all divisors of n.

    Examples
    --------
    >>> cyclotomic_polynomial(6)
    x**2 - x + 1
    >>> cyclotomic_polynomial(12)
    x**4 - x**2 + 1
    """
    from .characters import _cyclotomic
    n = _whole_number(n, "cyclotomic_polynomial")
    if n < 1:
        raise ValueError("cyclotomic_polynomial needs n >= 1")
    return RingElement(_OneVariable(ZZ, name), tuple(_cyclotomic(n)))
