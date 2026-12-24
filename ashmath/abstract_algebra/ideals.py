"""Ideals, and the quotient rings that they make."""

from .many_variables import ManyVariables, _divides, _work, groebner
from .polynomial_rings import _OneVariable
from .rings import ZZ, IntegersMod, Ring, RingElement

__all__ = ["Ideal", "QuotientRing"]


class Ideal:
    """The ideal that some elements make: all sums of their multiples.

    Parameters
    ----------
    ring : Ring
        ZZ, polynomials over a field, or QuadraticIntegers with division with remainder.
    *generators : RingElement
        The elements.

    See Also
    --------
    QuotientRing : Divide by an ideal.
    Ideal.groebner_basis : How it works for several variables.

    Notes
    -----
    You can also write ``R.ideal(f, g)``. ``x in I`` says if x is in it. ``I + J``, ``I * J``, ``I &
    J`` and ``I == J`` work. .generators has the generators, made as simple as possible.

    Examples
    --------
    >>> I = Ideal(ZZ, 12, 18)
    >>> I.generators
    [6]
    >>> 24 in I
    True

    Where does the circle cross the line x = y?

    >>> R = PolynomialRing(QQ, "x", "y")
    >>> x, y = R.variables
    >>> I = R.ideal(x**2 + y**2 - 1, x - y)
    >>> I.groebner_basis("lex")
    [x - y, y**2 - 1/2]
    >>> I.dimension()
    0
    """

    def __init__(self, ring, *generators):
        if len(generators) == 1 and isinstance(generators[0], (list, tuple)):
            generators = tuple(generators[0])
        self.ring = ring
        values = [ring(g).value for g in generators]
        self._basis = None
        if isinstance(ring, ManyVariables):
            self.generators = [RingElement(ring, v) for v in values if v]
        else:
            g = ring._zero                           # one element is enough
            for v in values:
                g = ring._gcd(g, v) if isinstance(ring, _OneVariable) and ring._field \
                    else ring._xgcd(g, v)[0]          # which refuses the rings that need more
            self.generators = [RingElement(ring, g)] if g != ring._zero else []

    @property
    def _many(self):
        return isinstance(self.ring, ManyVariables)

    def groebner_basis(self, order=None):
        """The reduced Groebner basis: it depends only on the ideal and the order
        ("lex", "grlex" or "grevlex") of the terms."""
        if order is not None and self._many and order != self.ring.order_name:
            R = self.ring.with_order(order)
            return Ideal(R, *self.generators).groebner_basis()
        if self._basis is None:
            self._basis = [RingElement(self.ring, v) for v in groebner(
                self.ring, [g.value for g in self.generators])] if self._many \
                else self.generators
        return self._basis[:]

    def reduce(self, x):
        """The remainder of x: the same for all elements that differ by one of
        the ideal."""
        x = self.ring(x)
        basis = self.groebner_basis()
        if not basis:
            return x
        return x.reduce(basis) if self._many else x % basis[0]

    def __contains__(self, x):
        return not self.reduce(x)

    def __eq__(self, other):
        return isinstance(other, Ideal) and self.ring == other.ring \
            and self.contains(other) and other.contains(self)

    def __hash__(self):
        return hash(tuple(g.value for g in self.groebner_basis())) if self._many \
            else hash(self.ring)

    def contains(self, other):
        """Is the other ideal inside this one?"""
        return all(g in self for g in other.generators)

    def is_zero(self):
        """Does it only have 0 in it?"""
        return not self.generators

    def is_everything(self):
        """Is it the whole ring?"""
        return self.ring.one in self

    def __add__(self, other):
        if not isinstance(other, Ideal):
            return NotImplemented
        return Ideal(self.ring, *self.generators, *other.generators)

    def __mul__(self, other):
        if not isinstance(other, Ideal):
            return NotImplemented
        return Ideal(self.ring, *[a * b for a in self.generators for b in other.generators])

    def __pow__(self, n):
        out = Ideal(self.ring, 1)
        for _ in range(n):
            out = out * self
        return out

    def intersection(self, other):
        """What is in both. Also written I & J."""
        if self.is_zero() or other.is_zero():
            return Ideal(self.ring)
        if not self._many:
            return Ideal(self.ring, self.generators[0].lcm(other.generators[0]))
        # t*I + (1 - t)*J, without the new variable t
        R = self.ring
        t = "t"
        while t in R.names:
            t += "_"
        S = ManyVariables(R.base, (t,) + R.names, "lex")
        t = S.variables[0]
        both = Ideal(S, *[t * S(g) for g in self.generators],
                     *[(1 - t) * S(g) for g in other.generators])
        return Ideal(R, *_without_first(R, both))

    def __and__(self, other):
        return self.intersection(other) if isinstance(other, Ideal) else NotImplemented

    def quotient(self, other):
        """I : J, the elements whose products with all of J are in I."""
        out = None
        for g in other.generators:
            if self._many:
                part = Ideal(self.ring, *[
                    RingElement(self.ring, self.ring._divide(h.value, g.value))
                    for h in (self & Ideal(self.ring, g)).generators])
            else:
                f = self.generators[0] if self.generators else self.ring.zero
                part = Ideal(self.ring, f // f.gcd(g) if f else f)
            out = part if out is None else out & part
        return Ideal(self.ring, 1) if out is None else out

    def eliminate(self, *names):
        """The ideal of its elements without these variables."""
        if not self._many:
            raise TypeError("this needs polynomials in several variables")
        R = self.ring
        names = [str(n) for n in names]
        if not set(names) <= set(R.names):
            raise ValueError(f"the variables are {', '.join(R.names)}")
        S = ManyVariables(R.base, tuple(names) + tuple(n for n in R.names if n not in names),
                          "lex")
        k = len(names)
        return Ideal(R, *[R(g) for g in Ideal(S, *self.generators).groebner_basis()
                          if not any(any(m[:k]) for m, _ in g.value)])

    def radical_contains(self, x):
        """Is some power of x in the ideal? For polynomials this means that x is
        0 wherever the whole ideal is (Hilbert's Nullstellensatz)."""
        x = self.ring(x)
        if not self._many:
            if self.is_zero():
                return not x
            g = self.generators[0]
            while True:                                # take out all that x has in common
                d = g.gcd(x)
                if d.is_unit():
                    return g.is_unit()
                g = g // d
        R = self.ring
        t = "t"
        while t in R.names:
            t += "_"
        S = ManyVariables(R.base, (t,) + R.names, R.order_name)
        return Ideal(S, *[S(g) for g in self.generators],
                     1 - S.variables[0] * S(x)).is_everything()

    def is_prime(self):
        """If a*b is in it, is a or b too? (And is it not the whole ring?)"""
        if self._many:
            raise TypeError("is_prime is not there for polynomials in several variables")
        return self.is_zero() and self.ring.is_integral_domain() \
            or bool(self.generators) and self.generators[0].is_irreducible()

    def is_maximal(self):
        """Is no other ideal between it and the whole ring?"""
        if self._many:
            raise TypeError("is_maximal is not there for polynomials in several variables")
        return bool(self.generators) and self.generators[0].is_irreducible()

    def _leads(self):
        return [g.value[0][0] for g in self.groebner_basis()]

    def dimension(self):
        """The dimension of the set where all its polynomials are 0: 0 for
        points, 1 for curves, ..., and -1 if it is empty."""
        if not self._many:
            raise TypeError("this needs polynomials in several variables")
        if self.is_everything():
            return -1
        leads = [{i for i, k in enumerate(m) if k} for m in self._leads()]
        n, best = len(self.ring.names), 0
        for chosen in range(2 ** n):                   # variables that no lead is made of
            free = {i for i in range(n) if chosen >> i & 1}
            if len(free) > best and not any(lead <= free for lead in leads):
                best = len(free)
        return best

    def monomial_basis(self):
        """The products of powers of the variables that are a basis of the
        quotient ring, if there are finitely many. How many there are is the
        number of common zeros, counted with multiplicity."""
        if self.dimension() > 0:
            raise ValueError("there are infinitely many")
        R, leads = self.ring, self._leads()
        found, pending = [], [(0,) * len(R.names)]
        seen = set(pending)
        for m in pending:
            if any(_divides(lead, m) for lead in leads):
                continue
            found.append(m)
            for i in range(len(m)):
                k = m[:i] + (m[i] + 1,) + m[i + 1:]
                if k not in seen:
                    seen.add(k)
                    pending.append(k)
        return [RingElement(R, ((m, R.base._one),)) for m in sorted(found, key=R._rank)]

    def __repr__(self):
        return f"({', '.join(map(repr, self.generators)) or '0'})"


def _without_first(R, ideal):
    """The part of a lex Groebner basis without the first variable, in R."""
    return [RingElement(R, R._make({m[1:]: c for m, c in g.value}))
            for g in ideal.groebner_basis() if not any(m[0] for m, _ in g.value)]


def QuotientRing(ring, *ideal):
    """A ring divided by an ideal: elements that differ by one of the ideal are the same.

    Parameters
    ----------
    ring : Ring
        The ring.
    *ideal : Ideal or RingElement
        The ideal, or elements that make it.

    Returns
    -------
    Ring
        The quotient ring. For ZZ it is IntegersMod(n).

    See Also
    --------
    Ideal : The ideal.
    GF, NumberField : Fields that are made this way.

    Examples
    --------
    >>> R = PolynomialRing(GF(2), "x")
    >>> x = R.x
    >>> Q = QuotientRing(R, x**2 + 1)
    >>> Q.elements()
    [0, 1, x, x + 1]
    >>> Q(x)**2
    1
    >>> Q.is_field()
    False
    """
    if len(ideal) == 1 and isinstance(ideal[0], Ideal):
        ideal = ideal[0]
        if ideal.ring != ring:
            raise ValueError("the ideal must belong to this ring")
    else:
        ideal = Ideal(ring, *ideal)
    if ideal.is_zero():
        return ring
    if ring is ZZ:
        return IntegersMod(int(ideal.generators[0]))
    return _Quotient(ring, ideal)


class _Quotient(Ring):
    def __init__(self, over, ideal):
        self.over, self.ideal = over, ideal
        self._basis = ideal.groebner_basis()
        if isinstance(over, ManyVariables):
            work = _work(over)
            self._reducers = [work.start(g.value) for g in self._basis]
        self._zero = self._reduce(over._zero)
        self._one = self._reduce(over._one)

    def _key(self):
        return self.over, tuple(g.value for g in self._basis)

    def _reduce(self, a):
        if isinstance(self.over, ManyVariables):
            work = _work(self.over)
            return work.back(work.reduce(work.start(a), self._reducers, True), a)
        return self.over._divmod(a, self._basis[0].value)[1]

    def _read(self, x):
        if isinstance(x, RingElement) and x.ring == self:
            return x.value
        return self._reduce(self.over._read(x))

    @property
    def generators(self):
        """The variables, as elements of the quotient."""
        return tuple(self(x) for x in self.over.variables)

    def _add(self, a, b):
        return self._reduce(self.over._add(a, b))

    def _neg(self, a):
        return self._reduce(self.over._neg(a))

    def _mul(self, a, b):
        return self._reduce(self.over._mul(a, b))

    def _inverse(self, a):
        if isinstance(self.over, ManyVariables):
            return self._inverse_many(a)
        g, s, _ = self.over._xgcd(a, self._basis[0].value)
        unit = self.over._inverse(g)                  # ZeroDivisionError if it isn't one
        return self._reduce(self.over._mul(s, unit))

    def _inverse_many(self, a):
        """Solve a * x = 1 in the finite basis of the quotient."""
        R = self.over
        try:
            basis = [m.value for m in self.ideal.monomial_basis()]
        except ValueError:
            raise TypeError("can't look for an inverse: the quotient is not "
                            "finite-dimensional") from None
        K, places = R.base, {b[0][0]: i for i, b in enumerate(basis)}
        n = len(basis)
        rows = [[K._zero] * (n + 1) for _ in range(n)]
        for j, b in enumerate(basis):
            for m, c in self._mul(a, b):
                rows[places[m]][j] = c
        for m, c in self._one:
            rows[places[m]][n] = c
        solution = _solve(K, rows, n)
        if solution is None:
            raise ZeroDivisionError(f"{self._text(a)} has no inverse in {self}")
        return R._make({b[0][0]: c for b, c in zip(basis, solution)})

    def _divide(self, a, b):
        return self._mul(a, self._inverse(b))

    def _is_nilpotent(self, a):
        return self.ideal.radical_contains(RingElement(self.over, a))

    def _part(self, a, index):
        return self.over._part(a, index)

    def _as_int(self, a):
        return self.over._as_int(a)

    def _text(self, a):
        return self.over._text(a)

    def _simple(self, a):
        return self.over._simple(a)

    def _monomials(self):
        if isinstance(self.over, ManyVariables):
            return [m.value for m in self.ideal.monomial_basis()]
        base = self.over.base
        return [(base._zero,) * k + (base._one,) for k in range(len(self._basis[0].value) - 1)]

    def dimension(self):
        """Its dimension as a vector space over the coefficients."""
        if not isinstance(self.over, (ManyVariables, _OneVariable)):
            raise TypeError("this is for quotients of polynomial rings")
        return len(self._monomials())

    def is_finite(self):
        if not isinstance(self.over, (ManyVariables, _OneVariable)):
            return True                              # quadratic integers modulo something
        return self.over.base.is_finite() and (
            isinstance(self.over, _OneVariable) or self.ideal.dimension() <= 0)

    def order(self):
        if not self.is_finite():
            return super().order()
        if not isinstance(self.over, (ManyVariables, _OneVariable)):
            return abs(self.over._norm(self._basis[0].value))
        return self.over.base.order() ** self.dimension()

    def _values(self):
        R = self.over
        if not isinstance(R, (ManyVariables, _OneVariable)):
            found, pending = {self._zero}, [self._zero]
            for a in pending:
                for step in (R._one, (0, 1)):
                    b = self._reduce(R._add(a, step))
                    if b not in found:
                        found.add(b)
                        pending.append(b)
            return pending
        out = [R._zero]
        for m in self._monomials():
            parts = [R._mul(m, R._read(c)) for c in R.base.elements()]
            out = [R._add(a, p) for p in parts for a in out]
        return out

    def is_field(self):
        if isinstance(self.over, ManyVariables):
            if self.is_finite():
                return self.order() > 1 and all(a.is_unit() for a in self.elements() if a)
            raise TypeError("can't tell if this quotient is a field")
        return self.ideal.is_maximal()

    def is_integral_domain(self):
        return self.is_field()

    def characteristic(self):
        if self._one == self._zero:
            return 1
        if isinstance(self.over, (ManyVariables, _OneVariable)):
            return self.over.characteristic()
        n, x = 1, self._one
        while x != self._zero:
            x, n = self._add(x, self._one), n + 1
        return n

    def __repr__(self):
        return f"{self.over} / {self.ideal}"


def _solve(K, rows, n):
    """The solution of n linear equations given as rows with the right side
    last, or None if there isn't exactly one. rows is changed."""
    for c in range(n):
        k = next((i for i in range(c, n) if rows[i][c] != K._zero), None)
        if k is None:
            return None
        rows[c], rows[k] = rows[k], rows[c]
        inverse = K._inverse(rows[c][c])
        rows[c] = [K._mul(inverse, x) for x in rows[c]]
        for i in range(n):
            f = rows[i][c]
            if i != c and f != K._zero:
                rows[i] = [K._sub(x, K._mul(f, y)) for x, y in zip(rows[i], rows[c])]
    return [r[n] for r in rows]
