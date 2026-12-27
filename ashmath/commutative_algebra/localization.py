"""Rings with fractions: rational functions, and fractions whose denominators aren't 0 at a point or on a curve."""

from ..abstract_algebra.ideals import Ideal
from ..abstract_algebra.many_variables import ManyVariables
from ..abstract_algebra.polynomial_rings import _OneVariable
from ..abstract_algebra.rings import QQ, Ring, RingElement, ZZ

__all__ = ["Localization", "FractionField"]


class Localization(Ring):
    """The fractions a/b of a ring where only some b are allowed.

    Parameters
    ----------
    ring : Ring
        ZZ, or polynomials over a field, in one or several variables.
    prime : Ideal or RingElement, optional
        A prime ideal P, or an element that makes one. Then b can be everything outside of P: the functions that are defined at a point or along a curve.
    powers_of : RingElement, optional
        Instead of a prime, an element f. Then b can be 1, f, f^2, ... and their factors.

    Raises
    ------
    TypeError
        If it is another ring, or you give neither or both.
    ValueError
        If P isn't prime, or f is 0.

    See Also
    --------
    FractionField : All fractions.
    QuotientRing : The opposite, in a way: it leaves only what happens on the set of zeros.
    Ideal.primary_decomposition : Finds prime ideals.

    Notes
    -----
    Fractions are kept in lowest terms. An element x has x.numerator() and x.denominator(). At a prime with one generator p, x.valuation() is the number of times that p is in x.

    Examples
    --------
    The whole numbers with all odd denominators:

    >>> R = Localization(ZZ, 2)
    >>> R(4) / 6
    2/3
    >>> R(3).is_unit(), R(6).is_unit(), R(40).valuation()
    (True, False, 3)

    Functions that are defined at the point (0, 0):

    >>> P = PolynomialRing(QQ, "x", "y")
    >>> x, y = P.variables
    >>> R = Localization(P, P.ideal(x, y))
    >>> 1/R(1 + x) - 1/R(1 + y)
    (-x + y)/(x*y + x + y + 1)
    >>> R(x).is_unit()
    False
    """

    def __init__(self, ring, prime=None, powers_of=None):
        if ring is not ZZ and not (isinstance(ring, (ManyVariables, _OneVariable)) and ring.base.is_field()):
            raise TypeError("fractions need ZZ or polynomials over a field")
        if (prime is None) == (powers_of is None):
            raise TypeError("give a prime ideal, or powers_of=f")
        self.over, self.prime, self.powers_of = ring, None, None
        if prime is not None:
            self.prime = prime if isinstance(prime, Ideal) else Ideal(ring, *prime) if isinstance(prime, (list, tuple)) else Ideal(ring, prime)
            if self.prime.ring != ring or not self.prime.is_prime():
                raise ValueError(f"{self.prime} is not a prime ideal of {ring}")
        else:
            self.powers_of = ring(powers_of)
            if not self.powers_of:
                raise ValueError("0 can't be a denominator")
        self._zero, self._one = (ring._zero, ring._one), (ring._one, ring._one)

    def _key(self):
        return self.over, self.prime and tuple(g.value for g in self.prime.groebner_basis()), self.powers_of and self.powers_of.value

    def _below(self, b):
        """Can this value be a denominator?"""
        b = RingElement(self.over, b)
        if self.prime is not None:
            return bool(b) and (self.prime.is_zero() or b not in self.prime)
        while b and not b.is_unit():
            common = b.gcd(self.powers_of)
            if common.is_unit():
                return False
            b = b / common
        return bool(b)

    def _lowest(self, a, b):
        R = self.over
        if a == R._zero:
            return self._zero
        if b != R._one:
            g = R._gcd(a, b)
            if g != R._one:
                a, b = R._divide(a, g), R._divide(b, g)
            unit = R._one if R is ZZ and b > 0 else -1 if R is ZZ else self._scale_for(b)
            if unit != R._one:
                a, b = R._mul(a, unit), R._mul(b, unit)
        return a, b

    def _scale_for(self, b):
        """The number that makes the first coefficient 1."""
        R = self.over
        lead = R.base._inverse(b[0][1] if isinstance(R, ManyVariables) else b[-1])
        return ((R._one[0][0], lead),) if isinstance(R, ManyVariables) else (lead,)

    def _checked(self, a, b):
        a, b = self._lowest(a, b)
        if not self._below(b):
            raise ZeroDivisionError(f"{self.over._text(b)} can't be a denominator in {self}")
        return a, b

    def _read(self, x):
        if isinstance(x, RingElement):
            if x.ring == self:
                return x.value
            if isinstance(x.ring, Localization) and x.ring.over == self.over:
                return self._checked(*x.value)
            if self.over is ZZ and x.ring is QQ:
                return self._checked(int(x.numerator()), int(x.denominator()))
        elif self.over is ZZ and not isinstance(x, int):
            return self._read(QQ(x))
        return self.over._read(x), self.over._one

    def _add(self, a, b):
        R = self.over
        if a[1] == b[1]:
            return self._lowest(R._add(a[0], b[0]), a[1])
        return self._lowest(R._add(R._mul(a[0], b[1]), R._mul(b[0], a[1])), R._mul(a[1], b[1]))

    def _neg(self, a):
        return self.over._neg(a[0]), a[1]

    def _mul(self, a, b):
        return self._lowest(self.over._mul(a[0], b[0]), self.over._mul(a[1], b[1]))

    def _inverse(self, a):
        if a[0] == self.over._zero:
            raise ZeroDivisionError("division by zero")
        return self._checked(a[1], a[0])

    def _divide(self, a, b):
        if b[0] == self.over._zero:
            raise ZeroDivisionError("division by zero")
        return self._checked(self.over._mul(a[0], b[1]), self.over._mul(a[1], b[0]))

    def _evaluate(self, a, *x):
        if self.over is ZZ:
            return super()._evaluate(a, *x)
        return self.over._evaluate(a[0], *x) / self.over._evaluate(a[1], *x)

    def _as_int(self, a):
        if a[1] != self.over._one:
            raise ValueError(f"{self._text(a)} is not a whole number")
        return self.over._as_int(a[0])

    def _text(self, a):
        R = self.over
        if a[1] == R._one:
            return R._text(a[0])
        top, bottom = R._text(a[0]), R._text(a[1])
        if R is not ZZ and not R._simple(a[0]):
            top = f"({top})"
        if not (R is ZZ or bottom.isidentifier()):
            bottom = f"({bottom})"
        return f"{top}/{bottom}"

    def _simple(self, a):
        return self.over._simple(a[0])                       # a/b*x is (a/b)*x

    def _factor(self, a):
        if a == self._zero:
            raise ValueError("0 has no factorization")
        out, unit = [], a
        for f, k in RingElement(self.over, a[0]).factor()[1]:
            p = f.value, self.over._one
            if not self._below(f.value):
                out.append((p, k))
                unit = self._lowest(self.over._divide(unit[0], self.over._power(f.value, k)), unit[1])
        return unit, out

    # -- methods of the elements --
    def _element_numerator(self, a):
        """What is above the line, in the ring."""
        return RingElement(self.over, a[0])

    def _element_denominator(self, a):
        """What is below the line, in the ring."""
        return RingElement(self.over, a[1])

    def _element_valuation(self, a):
        """How often the generator of the prime ideal is in it. A ValueError for 0."""
        if self.prime is None or len(self.prime.generators) != 1:
            raise TypeError("this needs a localization at a prime with one generator")
        if a == self._zero:
            raise ValueError("0 can be divided by the prime forever")
        p, x, k = self.prime.generators[0], RingElement(self.over, a[0]), 0
        while p.divides(x):
            x, k = x / p, k + 1
        return k

    def _element_derivative(self, a, *variable):
        """The derivative, by a variable if there are several."""
        if self.over is ZZ:
            raise TypeError("whole numbers have no derivative")
        top, bottom = (RingElement(self.over, x) for x in a)
        return RingElement(self, self._lowest((top.derivative(*variable) * bottom - top * bottom.derivative(*variable)).value, (bottom * bottom).value))

    # -- the ring --
    @property
    def variables(self):
        """The variables, as elements."""
        if self.over is ZZ:
            raise TypeError("the whole numbers have no variables")
        return tuple(self(x) for x in self.over.variables)

    def is_local(self):
        """Is there only one maximal ideal? Then everything outside of it has an inverse."""
        return self.prime is not None

    def is_field(self):
        """Is there an inverse for everything but 0?"""
        return self.prime is not None and self.prime.is_zero()

    def is_integral_domain(self):
        """Is no product 0 unless a factor is? Yes."""
        return True

    def characteristic(self):
        """How many ones have the sum 0. It is 0 if none do."""
        return self.over.characteristic()

    def factor_polynomial(self, P, a):
        """(unit, [(factor, power), ...]) for a value of a polynomial ring P in one variable over this field of fractions."""
        R = self.over
        names = R.names if isinstance(R, ManyVariables) else (R.name,)
        name = P.name
        while name in names:
            name += "_"
        S = ManyVariables(R.base, (name,) + tuple(names), "block 1")
        bottom = RingElement(R, R._one)
        for _, b in a:
            b = RingElement(R, b)
            bottom = bottom * (b / bottom.gcd(b))
        total, t = S(0), S.variables[0]
        for k, (top, b) in enumerate(a):
            if top != R._zero:
                total = total + S(RingElement(R, top) * (bottom / RingElement(R, b))) * t ** k
        out = []
        for f, k in total.factor()[1]:
            d = f.degree(name)
            if d:
                rows = [{} for _ in range(d + 1)]
                for m, c in f.value:
                    rows[m[0]][m[1:]] = c
                if isinstance(R, ManyVariables):
                    line = [(R._make(r), R._one) for r in rows]
                else:
                    line = [(tuple(r.get((i,), R.base._zero) for i in range(1 + max([m[0] for m in r], default=-1))), R._one) for r in rows]
                out.append((P._scale(P._trim(line), self._inverse(line[-1])), k))
        return (a[-1],), out

    def __repr__(self):
        if self.powers_of is not None:
            return f"Localization({self.over}, powers_of={self.powers_of})"
        return f"FractionField({self.over})" if self.prime.is_zero() else f"Localization({self.over}, {self.prime})"


def FractionField(ring):
    """The field of all fractions of a ring, like the rational functions.

    Parameters
    ----------
    ring : Ring
        ZZ, or polynomials over a field, in one or several variables.

    Returns
    -------
    Ring
        The field. For ZZ it is QQ.

    Raises
    ------
    TypeError
        If it is another ring.

    See Also
    --------
    Localization : Only some denominators.
    MatrixRing : Works with these entries, so you can solve equations with letters.

    Notes
    -----
    Everything that works for a field works here: matrices, polynomials with such coefficients and their factors, and so on. The sum of two fractions is always in lowest terms.

    Examples
    --------
    >>> K = FractionField(PolynomialRing(QQ, "a", "b"))
    >>> a, b = K.variables
    >>> 1/(a - b) - 1/(a + b)
    2*b/(a**2 - b**2)
    >>> MatrixRing(K, 2)([[a, b], [b, a]]).inverse()
    [[a/(a**2 - b**2), -b/(a**2 - b**2)], [-b/(a**2 - b**2), a/(a**2 - b**2)]]
    >>> factor(lambda t: t**2 - a**2/b**2, K)
    (1, [(t - a/b, 1), (t + a/b, 1)])
    """
    if ring is ZZ or ring is QQ:
        return QQ
    return Localization(ring, Ideal(ring)) if isinstance(ring, Ring) else Localization(ring, 0)
