"""Clifford algebras.

A number is a dictionary {set of generators: coefficient}, like a Grassmann number: a set is a whole number with one bit for each
generator, and in a product the generators stand in their order. The only difference is that a generator times itself is not 0 but
its square, an ordinary number.
"""

import re
from functools import wraps

from ..core.functions import cos, cosh, exp, ln, sin, sinh, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector
from ..grassmann_algebra.anticommuting import GrassmannAlgebra, _ones, _sign
from ..linear_algebra.decompositions import expm
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.matrix_functions import logm, sqrtm

__all__ = ["CliffordAlgebra", "CliffordNumber"]


def _careful(f):
    """Decorator: 20 more digits inside, and parts that are only rounding errors become 0."""
    @wraps(f)
    def inner(self, *args, **kwargs):
        old = Num.precision
        Num.precision = old + 20
        try:
            x = f(self, *args, **kwargs)
        finally:
            Num.precision = old
        return x._cleaned() if isinstance(x, CliffordNumber) else x
    return inner


class CliffordAlgebra:
    """A Clifford algebra: numbers made of directions, where v v is the square of the length of v.

    Parameters
    ----------
    p : int
        How many of its directions have the square 1.
    q : int, optional
        How many have the square -1. They come after the others.
    r : int, optional
        How many have the square 0. They come last.
    names : str or list of str, optional
        What to call the directions, like "x y z". Without it they are e1, e2, ...
    over : Ring, optional
        Where the coefficients come from, like ``PolynomialRing(QQ, "a", "b")``. Without it they are ordinary numbers, real or complex.

    Raises
    ------
    ValueError
        If there are no directions, or the names don't fit.

    See Also
    --------
    CliffordNumber : What you can do with its numbers.
    GrassmannAlgebra : The case where all squares are 0.
    gamma_matrices : The same directions as matrices.
    quaternion : The even numbers of three-dimensional space.

    Notes
    -----
    Different directions change sign when you swap them, a b = -b a, as in a Grassmann algebra. The product of any two vectors holds both their dot
    product and the area between them: a b = a·b + a∧b. So you can divide by vectors, and rotations are products. The name "geometric
    algebra" means the same.

    Spacetime is CliffordAlgebra(1, 3) or (3, 1). `CliffordAlgebra.with_squares` takes any other squares.

    Examples
    --------
    >>> A = CliffordAlgebra(3, names="x y z")
    >>> x, y, z = A.generators()
    >>> x*x, y*x
    (1, -x*y)
    >>> a, b = A.vector(1, 2, 2), A.vector(3, 0, 4)
    >>> a*b
    11 - 6*x*y - 2*x*z + 8*y*z
    >>> a*a, 1/a
    (9, 0.11111111111111111111111111111111111111111111111111*x + 0.22222222222222222222222222222222222222222222222222*y + 0.22222222222222222222222222222222222222222222222222*z)

    A quarter turn that takes x to y:

    >>> R = A.rotor(x, y)
    >>> R.turn(x + 5*z)
    y + 5*z

    As an algebra it is the same as that of these matrices:

    >>> A.describe(), CliffordAlgebra(1, 3).describe(), CliffordAlgebra(0, 2).describe()
    ('M2(C)', 'M2(H)', 'H')
    """

    def __init__(self, p, q=0, r=0, names=None, over=None):
        sizes = [_whole_number(n, "CliffordAlgebra") for n in (p, q, r)]
        if min(sizes) < 0:
            raise ValueError("the numbers of directions can't be negative")
        self._fill([1] * sizes[0] + [-1] * sizes[1] + [0] * sizes[2], names, over)

    def _fill(self, squares, names, over):
        if not squares:
            raise ValueError("a Clifford algebra needs at least one direction")
        if names is None:
            names = [f"e{i + 1}" for i in range(len(squares))]
        elif isinstance(names, str):
            names = re.split(r"[\s,]+", names.strip())
        self.names, self.over = tuple(str(s) for s in names), over
        if len(self.names) != len(squares) or "" in self.names or len(set(self.names)) < len(self.names):
            raise ValueError(f"this needs {len(squares)} different names")
        self.squares = tuple(self._read(s) for s in squares)
        self._known = {}

    @classmethod
    def with_squares(cls, squares, names=None, over=None):
        """The one where the directions have these squares, any numbers.

        >>> i, j = CliffordAlgebra.with_squares([2, -3], "i j").generators()
        >>> (i + j)**2
        -1
        """
        A = object.__new__(cls)
        A._fill(list(squares), names, over)
        return A

    def __repr__(self):
        end = "" if self.names == tuple(f"e{i + 1}" for i in range(len(self.names))) else f", names={' '.join(self.names)!r}"
        end += f", over={self.over!r}" if self.over is not None else ""
        try:
            p, q, r = self.signature
            if self.squares == tuple(self._read(s) for s in [1] * p + [-1] * q + [0] * r):
                return "CliffordAlgebra(" + ", ".join(map(str, (p, q, r) if r else (p, q) if q else (p,))) + end + ")"
        except TypeError:
            pass
        return f"CliffordAlgebra.with_squares([{', '.join(map(str, self.squares))}]{end})"

    def __eq__(self, other):
        return isinstance(other, CliffordAlgebra) and self.names == other.names and self.squares == other.squares \
            and self.over == other.over

    def __hash__(self):
        return hash(self.names)

    @property
    def dimension(self):
        """2^n for n directions: how many products of different ones there are, with the empty one, 1."""
        return 2 ** len(self.names)

    @property
    def signature(self):
        """(p, q, r): how many squares are positive, negative and 0."""
        found = [0, 0, 0]
        for s in self.squares:
            if self.over is None and not s.is_real():
                raise TypeError("a complex square has no sign")
            if self.over is not None and s and s not in (1, -1):
                raise TypeError("squares from this ring have no sign")
            found[2 if not s else 0 if (s > 0 if self.over is None else s == 1) else 1] += 1
        return tuple(found)

    # what GrassmannAlgebra has too
    _read = GrassmannAlgebra._read
    _order = GrassmannAlgebra._order

    def _make(self, parts):
        return CliffordNumber(self, {k: c for k, c in parts.items() if c})

    def __call__(self, x):
        """An ordinary number as an element of this algebra. Elements stay what they are."""
        if isinstance(x, CliffordNumber):
            if x.algebra != self:
                raise ValueError("this number is from another Clifford algebra")
            return x
        return self._make({0: self._read(x)})

    def generators(self):
        """Its directions, as a tuple."""
        return tuple(self._make({1 << i: self._read(1)}) for i in range(len(self.names)))

    def basis(self, k=None):
        """The products of different directions, or only those of k of them."""
        sets = sorted(range(self.dimension), key=lambda s: (_ones(s), self._order(s)))
        return [self._make({s: self._read(1)}) for s in sets if k is None or _ones(s) == k]

    def vector(self, *parts):
        """The sum of the directions times these numbers. A Vector or a list works too."""
        if len(parts) == 1 and isinstance(parts[0], (Vector, list, tuple)):
            parts = tuple(parts[0])
        if len(parts) != len(self.names):
            raise ValueError(f"this needs {len(self.names)} numbers, one for each direction")
        return self._make({1 << i: self._read(c) for i, c in enumerate(parts)})

    def pseudoscalar(self):
        """The product of all directions. In space with an odd number of directions it commutes with everything."""
        return self._make({self.dimension - 1: self._read(1)})

    def _times(self, s, t):
        """The coefficient in front of the product of the sets s and t."""
        key = s, t
        if key not in self._known:
            c, both, i = self._read(_sign(s, t)), s & t, 0
            while both:
                if both & 1:
                    c = c * self.squares[i]
                both, i = both >> 1, i + 1
            self._known[key] = c
        return self._known[key]

    # ---- rotors ----

    def _vector(self, v):
        v = v if isinstance(v, CliffordNumber) else self.vector(v)
        if v.algebra != self or any(_ones(s) != 1 for s in v._parts):
            raise ValueError("this needs vectors of this algebra")
        return v

    @_careful
    def rotor(self, a, b):
        """The rotor R that takes the direction of a to that of b, in their plane: R.turn(a) = b if both have the same length.

        >>> A = CliffordAlgebra(1, 1, names="t x")
        >>> R = A.rotor([1, 0], [2.125, 1.875])                          # a boost to 15/17 of the speed of light
        >>> R
        1.25 - 0.75*t*x
        >>> R.rotation_matrix()
        Matrix([[2.125, 1.875],
                [1.875, 2.125]])
        """
        a, b = self._vector(a), self._vector(b)
        s, t = (a * a).scalar, (b * b).scalar
        if self.over is not None or not s or not t or not (s / t).is_real() or s / t < 0:
            raise ValueError("this needs two vectors whose squares have the same sign")
        c = a + b * sqrt(s / t)                              # halfway between them
        size = (c * c).scalar / s
        if abs(size) <= Num(10) ** (30 - Num.precision):
            raise ValueError("these are opposite, so there are many ways to turn")
        if size < 0:
            raise ValueError("no rotation takes one to the other")
        return c * a / (s * sqrt(size))

    @_careful
    def rotor_from_matrix(self, M):
        """The number R with R.turn(v) = M v for all vectors v, for a matrix that keeps the squares of vectors. -R does the same.

        It is a product of vectors, one for each reflection that M is made of. If det(M) is 1, it is a rotor.

        >>> CliffordAlgebra(3).rotor_from_matrix([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])          # half a turn
        e1*e2
        """
        M, n = _matrix_of(M), len(self.names)
        if self.over is not None or not all(self.squares):
            raise ValueError("this needs ordinary numbers, and no direction with the square 0")
        G = Matrix.diagonal(self.squares)
        size = max([Num(1)] + [abs(c) for row in M.entries for c in row])
        if M.shape != (n, n) or any(abs(c) > size ** 2 * Num(10) ** (48 - Num.precision) for row in (M.T @ G @ M - G).entries for c in row):
            raise ValueError("this matrix doesn't keep the squares of vectors")
        images = [self.vector(M.column(j)) for j in range(n)]
        out = self(1)
        for i, e in enumerate(self.generators()):
            a, s = images[i], self.squares[i]
            minus, plus = a - e, a + e                       # their squares add up to 4 s, so one of them isn't 0
            if abs((minus * minus).scalar) > abs((plus * plus).scalar):
                mirrors = [minus]
            else:
                mirrors = [plus, e]
            for v in mirrors:
                v = v / sqrt(abs((v * v).scalar))
                images = [v.turn(x) for x in images]
                out = out * v
            images[i] = self(0) + e
        return -out if out.scalar.real < 0 else out

    # ---- as matrices ----

    def _gammas(self):
        """A matrix for each direction, such that the products of different directions are independent."""
        if "gammas" not in self._known:
            from .gamma_matrices import _hermitian_gammas
            if self.over is not None or not all(self.squares):
                raise ValueError("this needs ordinary numbers, and no direction with the square 0")
            n = len(self.names)
            self._known["gammas"] = _hermitian_gammas(n + n % 2)[:n]
        return [g * sqrt(s) for g, s in zip(self._known["gammas"], self.squares)]

    def _matrices(self):
        """{set: matrix} for all products of directions."""
        if "matrices" in self._known:
            return self._known["matrices"]
        gammas = self._gammas()
        out = {0: Matrix.identity(gammas[0].shape[0])}
        for s in range(1, self.dimension):
            top = s.bit_length() - 1
            out[s] = out[s ^ (1 << top)] @ gammas[top]
        if all(abs(s) == 1 for s in self.squares):           # no roots that depend on the precision
            self._known["matrices"] = out
        return out

    def from_matrix(self, M):
        """The number with this matrix: the opposite of x.matrix(). Its coefficients can be complex."""
        M, found = _matrix_of(M), self._matrices()
        n = found[0].shape[0]
        if M.shape != (n, n):
            raise ValueError(f"this needs a {n} x {n} matrix")
        parts = {}
        for s, B in found.items():                           # B @ B is a number, and the trace of B @ C is 0 for the others
            square = self._times(s, s)
            parts[s] = sum((x * y for row, column in zip(B.entries, zip(*M.entries)) for x, y in zip(row, column) if x and y), Num(0)) / (n * square)
        x = self._make(parts)
        size = Num(10) ** (12 - Num.precision) * max([Num(1)] + [abs(c) for row in M.entries for c in row])
        if any(abs(c) > size for row in (x.matrix() - M).entries for c in row):
            raise ValueError("no number of this algebra has this matrix")
        return x._cleaned()

    # ---- which algebra it is ----

    def describe(self, even=False):
        """The matrices that it is the same as: Mk(R), Mk(C) or Mk(H), with real, complex or quaternion entries, or two of those. With even=True only the
        products of an even number of directions count, which hold the rotors.

        >>> [CliffordAlgebra(n).describe(even=True) for n in (2, 3, 4, 5, 6)]
        ['C', 'H', 'H + H', 'M2(H)', 'M4(C)']
        """
        p, q, r = self.signature
        if even:
            if r:
                raise ValueError("with a direction whose square is 0, there is no such name for the even part")
            p, q = (p, q - 1) if q else (0, p - 1)
        text = _matrices_name(p, q)
        return text if not r else f"{text} with {r} more direction{'s' * (r > 1)} of square 0"


def _matrix_kind(p, q):
    """(k, "R", "C" or "H", how many): the algebra with p squares 1 and q squares -1 is that many times the k x k matrices."""
    kind, n = (p - q) % 8, p + q
    letter = "RRRCHHHC"[kind]
    count = 2 if kind % 4 == 1 else 1
    size = {"R": 1, "C": 2, "H": 4}[letter]
    k = 1
    while k * k * size * count < 2 ** n:
        k *= 2
    return k, letter, count


def _matrices_name(p, q):
    k, letter, count = _matrix_kind(p, q)
    return " + ".join([f"M{k}({letter})" if k > 1 else letter] * count)


class CliffordNumber:
    """A number from a CliffordAlgebra: a sum of products of directions.

    Parameters
    ----------
    algebra : CliffordAlgebra
        Where it is from.
    parts : dict
        {set of directions: coefficient}, where a set is a whole number with one bit for each direction. You don't need this: calculate with
        ``algebra.generators()``.

    See Also
    --------
    CliffordAlgebra : Makes them.
    GrassmannNumber : The same without lengths.
    QuaternionMatrix, DualQuaternion : Other ways to write rotations and motions.

    Notes
    -----
    You can use + - * / and ``**``. Division is from the right: x/y is ``x * y.inverse()``. ``a ^ b`` is the wedge product, which leaves out all dot
    products, and ``a | b`` the opposite: only the terms where everything in the smaller one is used up. Python does ^ and | after + and -, so write
    ``(a ^ b) + c``.

    A product of vectors turns or mirrors others: ``R.turn(x)``. exp of a plane is a rotor, and ln of a rotor its plane times half the angle, with a
    minus sign: ``(-t/2*x*y).exp()`` turns by t from x to y.

    ``x[a, b]`` or ``x["a", "b"]`` is the coefficient of a b.

    Examples
    --------
    >>> A = CliffordAlgebra(3, names="x y z")
    >>> x, y, z = A.generators()
    >>> a, b = x + 2*y, 3*x + z
    >>> a*b, a | b, a ^ b
    (3 - 6*x*y + x*z + 2*y*z, 3, -6*x*y + x*z + 2*y*z)
    >>> (1 + a) * (1 + a).inverse()
    1

    Two half turns, around x and around y, are one around z:

    >>> R = (-pi()/2*y*z).exp() * (-pi()/2*z*x).exp()
    >>> R
    -x*y
    >>> R.turn(x + y + z)
    -x - y + z
    """

    __slots__ = {"algebra": "The CliffordAlgebra that it is from.", "_parts": ""}

    def __init__(self, algebra, parts):
        self.algebra, self._parts = algebra, parts

    def _cleaned(self):
        """Rounded to Num.precision, where parts that are tiny next to the largest one become 0."""
        if self.algebra.over is not None or not self._parts:
            return self
        small = max(abs(c) for c in self._parts.values()) * Num(10) ** (3 - Num.precision)

        def clean(c):
            c = c + 0
            if c.imag:
                c = Num(c.real if abs(c.real) > small else 0, c.imag if abs(c.imag) > small else 0)
            return c if abs(c) > small else Num(0)
        return self.algebra._make({s: clean(c) for s, c in self._parts.items()})

    # ---- arithmetic ----

    def _other(self, x):
        """x as an element of the same algebra, or None if it can't be one."""
        if isinstance(x, CliffordNumber):
            if x.algebra != self.algebra:
                raise ValueError("these numbers are from different Clifford algebras")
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

    def _product(self, other, keep=None):
        """The product, or only the parts of it where keep(s, t) for the sets of the two factors."""
        out, times = {}, self.algebra._times
        for s, x in self._parts.items():
            for t, y in other._parts.items():
                if keep is None or keep(s, t):
                    c = times(s, t)
                    if c:
                        c = x * y * c
                        out[s ^ t] = out[s ^ t] + c if s ^ t in out else c
        return self.algebra._make(out)

    def __mul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._product(other)

    def __rmul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other._product(self)

    def __xor__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._product(other, lambda s, t: not s & t)

    def __rxor__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ^ self

    def __or__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._product(other, lambda s, t: s & t in (s, t))

    def __ror__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other | self

    def contract(self, other):
        """Take the directions of this number out of another one, from the left. The part of ``self | other`` where this is the smaller one."""
        other = self._other(other)
        if other is None:
            raise TypeError("this needs two numbers from the same Clifford algebra")
        return self._product(other, lambda s, t: s & t == s)

    def _adjugate(self):
        """(y, d) with x y = d, an ordinary number that is the determinant of x as a matrix (Faddeev and LeVerrier's method)."""
        A = self.algebra
        size = 2 ** ((len(A.names) + 1) // 2)
        y = A(1)
        for k in range(1, size):
            x = self * y
            y = x - x.scalar * A._read(size) / A._read(k)
        d = (self * y).scalar
        return -y, -d

    @_careful
    def inverse(self):
        """1 over this number. A ZeroDivisionError if there is none, as for 1 + x if x*x is 1."""
        back = self.reverse()
        square = self * back                                 # an ordinary number for vectors and rotors
        if set(square._parts) <= {0}:
            y, d = back, square.scalar
        else:
            y, d = self._adjugate()
        small = 0
        if self.algebra.over is None and self._parts:
            size = 2 ** ((len(self.algebra.names) + 1) // 2) if y is not back else 2
            small = max(abs(c) for c in self._parts.values()) ** size * Num(10) ** (30 - Num.precision)
        if not d or small and abs(d) <= small:
            raise ZeroDivisionError(f"{self!r} has no inverse")
        return y * (self.algebra._read(1) / d)

    def det(self):
        """The determinant of this number as a matrix. It has an inverse if that isn't 0, and det(x y) = det(x) det(y).

        >>> x, y = CliffordAlgebra(2).generators()
        >>> (3 + x).det(), (1 + y).det()
        (Num('8'), Num('0'))
        """
        return self._adjugate()[1]

    def __truediv__(self, other):
        if self.algebra.over is None and not isinstance(other, CliffordNumber):
            other = self._other(other)
            if other is None:
                return NotImplemented
            if not other:
                raise ZeroDivisionError("division by zero")
            c = other.scalar
            return self.algebra._make({s: x / c for s, x in self._parts.items()})
        other = self._other(other)
        return NotImplemented if other is None else self._product(other.inverse())

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other._product(self.inverse())

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int):
            if self.algebra.over is not None or isinstance(n, CliffordNumber):
                return NotImplemented
            n = Num(n)
            if not n.is_integer():
                return (self.ln() * n).exp()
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
        if isinstance(other, CliffordNumber) and other.algebra != self.algebra:
            return False
        other = self._other(other)
        return NotImplemented if other is None else self._parts == other._parts

    __hash__ = None

    def __bool__(self):
        return bool(self._parts)

    def __repr__(self):
        return repr(self._flat())

    def _flat(self):
        """The same parts as a Grassmann number: what is shown, and flat spaces, don't depend on the squares."""
        A = self.algebra
        if "flat" not in A._known:
            A._known["flat"] = GrassmannAlgebra(A.names, over=A.over)
        return A._known["flat"]._make(self._parts)

    # ---- parts ----

    def __getitem__(self, names):
        return self._flat()[names if not isinstance(names, tuple) else tuple(self._name(x) for x in names)] \
            if not isinstance(names, CliffordNumber) else self._flat()[self._name(names)]

    def _name(self, x):
        if isinstance(x, CliffordNumber) and len(x._parts) == 1:
            (s, _), = x._parts.items()
            if _ones(s) == 1:
                return self.algebra.names[s.bit_length() - 1]
        return x

    @property
    def scalar(self):
        """The part without directions, an ordinary number."""
        return self._parts.get(0, self.algebra._read(0))

    def _filtered(self, keep):
        return self.algebra._make({s: c for s, c in self._parts.items() if keep(_ones(s))})

    @property
    def even(self):
        """The terms with an even number of directions."""
        return self._filtered(lambda k: k % 2 == 0)

    @property
    def odd(self):
        """The terms with an odd number of directions."""
        return self._filtered(lambda k: k % 2 == 1)

    def grade(self, k):
        """The terms with k directions: 1 for the vector in it, 2 for planes, ..."""
        return self._filtered(lambda j: j == k)

    def is_zero(self):
        """Is it 0?"""
        return not self._parts

    def vector(self):
        """The coefficients of the directions, as a Vector. A ValueError if it has other terms."""
        if any(_ones(s) != 1 for s in self._parts):
            raise ValueError("this number isn't a vector")
        return Vector([self._parts.get(1 << i, 0) for i in range(len(self.algebra.names))])

    def _signed(self, minus):
        return self.algebra._make({s: -c if _ones(s) % 4 in minus else c for s, c in self._parts.items()})

    def reverse(self):
        """The same with the directions of every product in the opposite order. For a rotor this is the inverse."""
        return self._signed((2, 3))

    def involution(self):
        """The same with a minus for every direction, so odd terms change their sign."""
        return self._signed((1, 3))

    def conjugate(self):
        """Both of these: reverse() and involution(). For complex numbers and quaternions it is the usual one."""
        return self._signed((1, 2))

    def norm(self):
        """The square root of the size of the ordinary number in ``x * x.reverse()``. For a vector this is its length."""
        return sqrt(abs((self * self.reverse()).scalar))

    def unit(self):
        """It divided by its norm."""
        size = self.norm()
        if not size:
            raise ZeroDivisionError("the norm is 0")
        return self / size

    # ---- functions ----

    def _split(self):
        """(a, B, s) where x = a + B and B B is the ordinary number s, or None."""
        if self.algebra.over is not None:
            raise TypeError("functions need numbers as coefficients")
        a, B = self.scalar, self - self.scalar
        square = B * B
        s = square.scalar
        small = max([abs(c) for c in B._parts.values()] + [Num(0)]) ** 2 * Num(10) ** (30 - Num.precision)
        if any(abs(c) > small for t, c in square._parts.items() if t):
            return None
        return a, B, s if abs(s) > small else Num(0)

    def _function(self, at_two, on_matrix):
        """at_two(a, r) gives (f(a + r) + f(a - r))/2 and (f(a + r) - f(a - r))/(2 r)."""
        parts = self._split()
        if parts is None:
            return self.algebra.from_matrix(on_matrix(self.matrix()))
        a, B, s = parts
        first, second = at_two(a, sqrt(s))
        return first + B * second

    @_careful
    def exp(self):
        """e to the power of this. For a plane it is a rotor."""
        parts = self._split()
        if parts is None:
            if all(self.algebra.squares):
                return self.algebra.from_matrix(expm(self.matrix()))
            return self._long_exp()
        a, B, s = parts
        if not s:
            return exp(a) * (1 + B)
        if s.is_real() and s < 0:
            r = sqrt(-s)
            return exp(a) * (cos(r) + B * (sin(r) / r))
        r = sqrt(s)
        return exp(a) * (cosh(r) + B * (sinh(r) / r))

    def _long_exp(self):
        x, halves = self, 0
        while sum((abs(c) for c in x._parts.values()), Num(0)) > Num("0.5"):
            x, halves = x / 2, halves + 1
        total = term = self.algebra(1)
        k = 1
        while term and max(abs(c) for c in term._parts.values()) > Num(10) ** (-Num.precision - halves):
            term = term * x / k
            total, k = total + term, k + 1
        for _ in range(halves):
            total = total * total
        return total

    @_careful
    def ln(self):
        """The logarithm: exp(x.ln()) = x. For a rotor it is a plane, times half the angle. Some numbers have only one with complex coefficients, like
        those below 0."""
        def at_two(a, r):
            if not r:
                return ln(a), 1 / a
            return (ln(a + r) + ln(a - r)) / 2, (ln(a + r) - ln(a - r)) / (2 * r)
        return self._function(at_two, logm)

    @_careful
    def sqrt(self):
        """A square root. For a rotor it is the one with half the angle."""
        def at_two(a, r):
            if not r:
                return sqrt(a), 1 / (2 * sqrt(a))
            return (sqrt(a + r) + sqrt(a - r)) / 2, (sqrt(a + r) - sqrt(a - r)) / (2 * r)
        return self._function(at_two, sqrtm)

    # ---- geometry ----

    def turn(self, x):
        """What this product of vectors does to another number: R x R^-1, for a rotor R. A single vector n takes its own direction to minus itself, like a mirror.

        >>> x, y, z = CliffordAlgebra(3, names="x y z").generators()
        >>> (x + y).turn(x + 5*z)
        -y + 5*z
        """
        A = self.algebra
        x = x if isinstance(x, CliffordNumber) else A.vector(x) if isinstance(x, (Vector, list, tuple)) else A(x)
        if self.odd:
            if self.even:
                raise ValueError("only a product of vectors can turn others, and that is even or odd")
            x = x.involution()
        y = self * x * self.inverse()
        if A.over is None and y:                             # a vector stays a vector, so other terms are rounding errors
            kinds = {_ones(s) for s in x._parts}
            small = max(abs(c) for c in y._parts.values()) * Num(10) ** (15 - Num.precision)
            y = A._make({s: c for s, c in y._parts.items() if _ones(s) in kinds or abs(c) > small})
        return y

    def is_versor(self):
        """Is it a product of vectors that have inverses? Those turn vectors into vectors."""
        if self.even and self.odd:
            return False
        try:
            back = self.inverse()
        except ZeroDivisionError:
            return False
        for e in self.algebra.generators():
            y = self * e * back
            if any(_ones(s) != 1 and (self.algebra.over is not None or abs(c) > Num(10) ** (10 - Num.precision)) for s, c in y._parts.items()):
                return False
        return True

    def rotation_matrix(self):
        """The Matrix of what ``turn`` does to vectors. Over a ring it is a list of rows."""
        if not self.is_versor():
            raise ValueError("only a product of vectors turns vectors into vectors")
        A, n = self.algebra, len(self.algebra.names)
        images = [self.turn(e) for e in A.generators()]
        if A.over is not None:
            return [[v._parts.get(1 << i, A._read(0)) for v in images] for i in range(n)]
        return Matrix([[v._cleaned()._parts.get(1 << i, Num(0)) for v in images] for i in range(n)])

    def dual(self):
        """It divided by the product of all directions: a plane in space becomes the direction that is orthogonal to it."""
        if not all(self.algebra.squares):
            raise ValueError("with a direction whose square is 0, the product of all directions has no inverse")
        return self * self.algebra.pseudoscalar().inverse()

    def meet(self, other):
        """What two flat spaces have in common, as for `GrassmannNumber.meet`: two planes in space give a line."""
        other = self._other(other)
        if other is None:
            raise TypeError("this needs two numbers from the same Clifford algebra")
        return self.algebra._make(self._flat().meet(other._flat())._parts)

    def project(self, space):
        """The part of this inside of a flat space, which is a wedge product of vectors: the shadow of a vector on a plane."""
        space = self._other(space)
        return self.contract(space) * space.inverse()

    def reject(self, space):
        """The part of this that is orthogonal to a flat space: what ``project`` leaves over."""
        return self - self.project(space)

    def is_blade(self):
        """Is it a wedge product of vectors, or an ordinary number? Then it stands for one line, plane or larger flat space."""
        return self._flat().is_blade()

    def factors(self):
        """Vectors whose wedge product this is, as a list of Vector, or None if it is no such product."""
        return self._flat().factors()

    # ---- matrices ----

    def matrix(self):
        """A complex Matrix for this number. Sums and products of numbers become those of matrices.

        >>> x, y = CliffordAlgebra(2).generators()
        >>> x.matrix() @ y.matrix() == (x*y).matrix()
        True
        """
        found = self.algebra._matrices()
        total = Matrix.zeros(found[0].shape[0])
        for s, c in self._parts.items():
            total = total + found[s] * c
        return total
