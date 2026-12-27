"""Grassmann numbers.

A number is a dictionary {set of generators: coefficient}, where a set is a whole number with one bit for each generator. Bit 0 is
the first generator, and in a product the generators always stand in their order.
"""

import re

from ..calculus.taylor_series import taylor
from ..core.functions import cos, exp, ln, sin, sqrt
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector

__all__ = ["GrassmannAlgebra", "GrassmannNumber"]


def _ones(bits):
    return bin(bits).count("1")


def _sign(a, b):
    """1 or -1: the swaps that bring the generators of a and then those of b in order."""
    swaps, a = 0, a >> 1
    while a:
        swaps += _ones(a & b)
        a >>= 1
    return -1 if swaps % 2 else 1


class GrassmannAlgebra:
    """An algebra of numbers that change sign when you swap them: a b = -b a, and so a a = 0.

    Parameters
    ----------
    generators : str, list of str or int
        The names of the numbers it starts from, like "a b c", or how many there are. Then they are e1, e2, ...
    over : Ring, optional
        Where the coefficients come from, like ``PolynomialRing(QQ, "x")``. Without it they are ordinary numbers, real or complex.

    Raises
    ------
    ValueError
        If there are no names, or two are the same.

    See Also
    --------
    GrassmannNumber : What you can do with its numbers.
    wedge : The same product for differential forms.
    HypercomplexSystem : Units with your own rules.

    Notes
    -----
    Everything in it is a sum of products of different generators, so n generators give 2^n of them. Physicists describe electrons with such numbers, as
    two electrons can't be in the same state. In geometry the generators are directions, and a product of k vectors is the
    piece of a line, plane or space that they span. The name "exterior algebra" means the same.

    Examples
    --------
    >>> G = GrassmannAlgebra("a b c")
    >>> a, b, c = G.generators()
    >>> b * a
    -a*b
    >>> (a + 2*b) * (3*a + c)
    -6*a*b + a*c + 2*b*c
    >>> (a + b)**2
    0

    A product of three vectors has their determinant:

    >>> G.vector(1, 2, 0) * G.vector(0, 1, 3) * G.vector(4, 0, 1)
    25*a*b*c
    """

    def __init__(self, generators, over=None):
        if isinstance(generators, int) and not isinstance(generators, bool):
            generators = [f"e{i + 1}" for i in range(_whole_number(generators, "the number of generators"))]
        elif isinstance(generators, str):
            generators = re.split(r"[\s,]+", generators.strip())
        self.names = tuple(str(s) for s in generators)
        if not self.names or "" in self.names or len(set(self.names)) < len(self.names):
            raise ValueError("a Grassmann algebra needs different names, like GrassmannAlgebra('a b c')")
        self.over = over

    def __repr__(self):
        return f"GrassmannAlgebra({' '.join(self.names)!r}{f', over={self.over!r}' if self.over is not None else ''})"

    def __eq__(self, other):
        return isinstance(other, GrassmannAlgebra) and self.names == other.names and self.over == other.over

    def __hash__(self):
        return hash(self.names)

    @property
    def dimension(self):
        """2^n for n generators: how many products of different generators there are, with the empty one, 1."""
        return 2 ** len(self.names)

    def _read(self, c):
        return Num(c) if self.over is None else self.over(c)

    def _make(self, parts):
        return GrassmannNumber(self, {k: c for k, c in parts.items() if c})

    def __call__(self, x):
        """An ordinary number as an element of this algebra. Elements stay what they are."""
        if isinstance(x, GrassmannNumber):
            if x.algebra != self:
                raise ValueError("this number is from another Grassmann algebra")
            return x
        return self._make({0: self._read(x)})

    def generators(self):
        """Its generators, as a tuple."""
        one = self._read(1)
        return tuple(self._make({1 << i: one}) for i in range(len(self.names)))

    def basis(self, k=None):
        """The products of different generators, or only those of k of them."""
        sets = sorted(range(self.dimension), key=lambda s: (_ones(s), self._order(s)))
        return [self._make({s: self._read(1)}) for s in sets if k is None or _ones(s) == k]

    def _order(self, s):
        return [i for i in range(len(self.names)) if s >> i & 1]

    def vector(self, *parts):
        """The sum of the generators times these numbers. A Vector or a list works too."""
        if len(parts) == 1 and isinstance(parts[0], (Vector, list, tuple)):
            parts = tuple(parts[0])
        if len(parts) != len(self.names):
            raise ValueError(f"this needs {len(self.names)} numbers, one for each generator")
        return self._make({1 << i: self._read(c) for i, c in enumerate(parts)})

    def volume(self):
        """The product of all generators."""
        return self._make({self.dimension - 1: self._read(1)})

    def _place(self, x):
        """The number of a generator, from its name or from itself."""
        if isinstance(x, GrassmannNumber) and x.algebra == self and len(x._parts) == 1:
            (s, c), = x._parts.items()
            if _ones(s) == 1 and c == self._read(1):
                return s.bit_length() - 1
        if isinstance(x, str) and x in self.names:
            return self.names.index(x)
        raise ValueError(f"{x!r} is not a generator. There are {', '.join(self.names)}")


class GrassmannNumber:
    """A number from a GrassmannAlgebra: a sum of products of generators that change sign when you swap them.

    Parameters
    ----------
    algebra : GrassmannAlgebra
        Where it is from.
    parts : dict
        {set of generators: coefficient}, where a set is a whole number with one bit for each generator. You don't need this: calculate with
        ``algebra.generators()``.

    See Also
    --------
    GrassmannAlgebra : Makes them.
    berezin_integral : Integrals over several generators.
    Supermatrix : Matrices of them.

    Notes
    -----
    You can use + - * / and ``**``. The ordinary number in x is x.body, and the rest, x.soul, gives 0 if you multiply it with itself often enough.
    So a power series of x stops, and every function has an exact value: f(body + soul) = f(body) + f'(body) soul + ... For that, use
    ``x.apply(f)`` or x.exp(), x.ln(), x.sqrt(), x.sin() and x.cos().

    Terms with an even number of generators commute with everything. Numbers with only those are even, and those with none of them odd.

    ``x[a, b]`` or ``x["a", "b"]`` is the coefficient of a b.

    Examples
    --------
    >>> G = GrassmannAlgebra("a b c d")
    >>> a, b, c, d = G.generators()
    >>> x = 2 + a*b + 3*c*d
    >>> x.body, x.soul
    (Num('2'), a*b + 3*c*d)
    >>> x**2
    4 + 4*a*b + 12*c*d + 6*a*b*c*d
    >>> 1/x
    0.5 - 0.25*a*b - 0.75*c*d + 0.75*a*b*c*d
    >>> (a*b + c*d).exp()
    1 + a*b + c*d + a*b*c*d

    Derivatives take a generator away, and integrals do the same:

    >>> (a*b).derivative(a), (a*b).derivative(b)
    (b, -a)
    >>> (5 + 7*a).integral(a)
    7
    """

    __slots__ = {"algebra": "The GrassmannAlgebra that it is from.", "_parts": ""}

    def __init__(self, algebra, parts):
        self.algebra, self._parts = algebra, parts

    # ---- arithmetic ----

    def _other(self, x):
        """x as an element of the same algebra, or None if it can't be one."""
        if isinstance(x, GrassmannNumber):
            if x.algebra != self.algebra:
                raise ValueError("these numbers are from different Grassmann algebras")
            return x
        try:
            return self.algebra(x)
        except (TypeError, ValueError):
            return None

    def _plus(self, other, sign):
        out = dict(self._parts)
        for s, c in other._parts.items():
            c = c if sign > 0 else -c
            out[s] = out[s] + c if s in out else c
        return self.algebra._make(out)

    def __add__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._plus(other, 1)
    __radd__ = __add__

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._plus(other, -1)

    def __rsub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other._plus(self, -1)

    def __neg__(self):
        return self.algebra._make({s: -c for s, c in self._parts.items()})

    def __pos__(self):
        return self

    def _product(self, other):
        out = {}
        for s, x in self._parts.items():
            for t, y in other._parts.items():
                if not s & t:
                    c = x * y if _sign(s, t) > 0 else -(x * y)
                    out[s | t] = out[s | t] + c if s | t in out else c
        return self.algebra._make(out)

    def __mul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._product(other)

    def __rmul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other._product(self)

    def inverse(self):
        """1 over this number. A ZeroDivisionError if its body is 0."""
        if not self.body:
            raise ZeroDivisionError("a Grassmann number without a body has no inverse")
        one = self.algebra._read(1)
        back = one / self.body
        step, total = self.soul * -back, self.algebra(1)
        power = step
        while power._parts:
            total, power = total + power, power * step
        return total * back

    def __truediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._product(other.inverse())

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other._product(self.inverse())

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int):
            if self.algebra.over is not None or isinstance(n, GrassmannNumber):
                return NotImplemented
            n = Num(n)
            if not n.is_integer():
                return self.apply(lambda x: x**n)
            n = int(n)
        base, out = self if n >= 0 else self.inverse(), self.algebra(1)
        n = abs(n)
        while n:
            if n & 1:
                out = out * base
            n >>= 1
            if n:
                base = base * base
        return out

    def __eq__(self, other):
        if isinstance(other, GrassmannNumber) and other.algebra != self.algebra:
            return False
        other = self._other(other)
        return NotImplemented if other is None else self._parts == other._parts

    __hash__ = None

    def __bool__(self):
        return bool(self._parts)

    def __repr__(self):
        shown = []
        for s in sorted(self._parts, key=lambda s: (_ones(s), self.algebra._order(s))):
            c, name = self._parts[s], "*".join(self.algebra.names[i] for i in self.algebra._order(s))
            text = str(c)
            if name:
                if re.search(r"(?<!e)[ +]|(?<=.)(?<!e)-|/", text):
                    text = f"({text})"
                text = {"1": "", "-1": "-"}.get(text, text + "*") + name
            shown.append(text)
        out = shown[0] if shown else "0"
        for text in shown[1:]:
            out += f" - {text[1:]}" if text[0] == "-" else f" + {text}"
        return out

    # ---- parts ----

    def __getitem__(self, names):
        names = names if isinstance(names, tuple) else (names,)
        s, sign = 0, 1
        for x in names:
            bit = 1 << self.algebra._place(x)
            if s & bit:
                return self.algebra._read(0)
            sign *= _sign(s, bit)
            s |= bit
        c = self._parts.get(s, self.algebra._read(0))
        return c if sign > 0 else -c

    @property
    def body(self):
        """The part without generators, an ordinary number."""
        return self._parts.get(0, self.algebra._read(0))

    @property
    def soul(self):
        """Everything but the body."""
        return self.algebra._make({s: c for s, c in self._parts.items() if s})

    def _filtered(self, keep):
        return self.algebra._make({s: c for s, c in self._parts.items() if keep(_ones(s))})

    @property
    def even(self):
        """The terms with an even number of generators."""
        return self._filtered(lambda k: k % 2 == 0)

    @property
    def odd(self):
        """The terms with an odd number of generators."""
        return self._filtered(lambda k: k % 2 == 1)

    def grade(self, k):
        """The terms with k generators."""
        return self._filtered(lambda j: j == k)

    def is_even(self):
        """Has every term an even number of generators? Then it commutes with everything."""
        return all(_ones(s) % 2 == 0 for s in self._parts)

    def is_odd(self):
        """Has every term an odd number of generators? Two such numbers change sign when you swap them."""
        return all(_ones(s) % 2 for s in self._parts)

    def is_zero(self):
        """Is it 0?"""
        return not self._parts

    def reverse(self):
        """The same with the generators of every product in the opposite order."""
        return self.algebra._make({s: -c if _ones(s) % 4 in (2, 3) else c for s, c in self._parts.items()})

    # ---- functions ----

    def apply(self, f):
        """f of this number, for a function f of ordinary numbers that has derivatives at the body:

            (x + a*b).apply(gamma)       # gamma(x) + gamma'(x)*a*b
        """
        if self.algebra.over is not None:
            raise TypeError("functions need numbers as coefficients. exp() works if the body is 0")
        soul, powers = self.soul, []
        power = soul
        while power._parts:
            powers.append(power)
            power = power * soul
        if not powers:
            return self.algebra(f(self.body))
        t = taylor(f, self.body, len(powers))
        total = self.algebra(t[0])
        for k, power in enumerate(powers):
            total = total + power * t[k + 1]
        return total

    def exp(self):
        """e to the power of this."""
        if self.algebra.over is None:
            return self._series(exp(self.body))
        if self.body:
            raise TypeError("over a ring, exp needs a number with the body 0")
        return self._series(self.algebra._read(1))

    def _series(self, first):
        soul, total, term, k = self.soul, self.algebra(1), self.algebra(1), 1
        while True:
            term = term * soul * (self.algebra._read(1) / self.algebra._read(k))
            if not term._parts:
                return total * first
            total, k = total + term, k + 1

    def ln(self):
        """The natural logarithm. The body can't be 0."""
        return self.apply(ln)

    def sqrt(self):
        """The square root whose body is the usual one. The body can't be 0."""
        if not self.body:
            raise ValueError("a Grassmann number without a body has no square root")
        return self.apply(sqrt)

    def sin(self):
        """The sine."""
        return self.apply(sin)

    def cos(self):
        """The cosine."""
        return self.apply(cos)

    def replace(self, **values):
        """Put other numbers in place of generators, by name: ``x.replace(a=b + c)``. Put odd ones in for the rules to stay the same."""
        G = self.algebra
        images = list(G.generators())
        for name, x in values.items():
            images[G._place(name)] = G(x)
        if any(not x.is_odd() for x in images):
            raise ValueError("only an odd number can take the place of a generator")
        total = G(0)
        for s, c in self._parts.items():
            term = G(1)
            for i in G._order(s):
                term = term * images[i]
            total = total + term * c
        return total

    # ---- calculus ----

    def derivative(self, *generators, right=False):
        """The derivative by a generator: bring it to the front of each term and take it away. Terms without it give 0.

        With several, it takes the one by the last first, so x.derivative(a, b) is d/da (d/db x), and that is minus the other order. With right=True
        the generator goes to the end of each term before it is taken away."""
        if not generators:
            raise ValueError("this needs a generator, like x.derivative(a)")
        G, out = self.algebra, self._parts
        for x in generators if right else reversed(generators):
            bit = 1 << G._place(x)
            out = {s ^ bit: c if (_sign(s ^ bit, bit) if right else _sign(bit, s ^ bit)) > 0 else -c
                   for s, c in out.items() if s & bit}
        return G._make(out)

    def integral(self, *generators):
        """The Berezin integral over generators. It is the same as derivative(): the integral of 1 da is 0 and that of a da is 1.

        x.integral(a, b) is the integral da of the integral db of x, so the last one is done first, and a*b gives -1."""
        return self.derivative(*generators)

    # ---- geometry ----

    def dual(self):
        """The product of the other directions: x * x.dual() is the volume for each product x of generators. For the usual dot product this is the
        Hodge star."""
        G, everything = self.algebra, self.algebra.dimension - 1
        return G._make({everything ^ s: c if _sign(s, everything ^ s) > 0 else -c for s, c in self._parts.items()})

    def _undual(self):
        G, everything = self.algebra, self.algebra.dimension - 1
        return G._make({everything ^ s: c if _sign(everything ^ s, s) > 0 else -c for s, c in self._parts.items()})

    def meet(self, other):
        """What two pieces of space have in common: the plane a*b*c and the line d*e of space give their point, if all are made of vectors with an
        extra 1 as the last part. It is 0 if together they don't fill everything."""
        other = self._other(other)
        if other is None:
            raise TypeError("this needs two numbers from the same Grassmann algebra")
        return (self.dual() * other.dual())._undual()

    def contract(self, other):
        """Take the directions of this number out of another one. For the generators this is the derivative, and for two vectors the dot product."""
        other = self._other(other)
        if other is None:
            raise TypeError("this needs two numbers from the same Grassmann algebra")
        G, total = self.algebra, self.algebra(0)
        for s, c in self._parts.items():
            part = other.derivative(*[G.generators()[i] for i in reversed(G._order(s))]) if s else other
            total = total + part * c
        return total

    def _grade(self):
        found = {_ones(s) for s in self._parts}
        return found.pop() if len(found) == 1 else None

    def factors(self):
        """Vectors whose product this is, as a list of Vector, or None if it is no product of vectors. The first one holds the size."""
        G, k = self.algebra, self._grade()
        n = len(G.names)
        if not k:                                   # terms of different sizes, 0, or an ordinary number
            return None
        if k > 1 and G.over is not None and not G.over.is_field():
            raise ValueError("factors needs coefficients from a field")
        # contracting with all but one direction of the largest term gives vectors in the space
        top = max(self._parts, key=lambda s: abs(self._parts[s])) if G.over is None else next(iter(self._parts))
        size, vectors = self._parts[top] if k > 1 else G._read(1), []
        for i in G._order(top):
            rest = [G.generators()[j] for j in G._order(top) if j != i]
            v = self.derivative(*rest) if rest else self
            vectors.append(v * (G._read(1) / v._parts[1 << i]) if k > 1 else v)
        product = G(size)
        for v in vectors:
            product = product * v
        gap = (product - self)._parts
        if G.over is None:
            allowed = max(abs(c) for c in self._parts.values()) * Num(10) ** (5 - Num.precision)
            if any(abs(c) > allowed for c in gap.values()):
                return None
        elif gap:
            return None
        vectors[0] = vectors[0] * size
        if G.over is not None:
            return [[v._parts.get(1 << i, G._read(0)) for i in range(n)] for v in vectors]
        return [v.vector() for v in vectors]

    def is_blade(self):
        """Is it a product of vectors, or an ordinary number? Then it stands for one line, plane or larger flat space."""
        return self._grade() == 0 or self.factors() is not None

    def vector(self):
        """The coefficients of the generators, as a Vector. A ValueError if it has other terms."""
        if any(_ones(s) != 1 for s in self._parts):
            raise ValueError("this number isn't a sum of generators")
        return Vector([self._parts.get(1 << i, 0) for i in range(len(self.algebra.names))])
