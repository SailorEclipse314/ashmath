"""Hypercomplex numbers: split-complex, dual, dual complex, bicomplex, or with your own units."""

from ..core.functions import sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..linear_algebra.decompositions import expm
from ..linear_algebra.matrix_functions import logm, sqrtm
from ..linear_algebra.row_reduction import _guarded, rank
from .cayley_dickson import _table

__all__ = ["HypercomplexSystem", "Hypercomplex", "split_complex", "dual_number", "dual_complex",
           "bicomplex", "split_quaternion", "split_octonion"]


# ---------------------------------------------------------------------------
# The first unit is 1. table[i][j] is the product of the units i and j, as a
# list of (k, c) for the sum of c * (unit k). x -> a*x is a matrix, and if the
# brackets in a product don't matter, products of numbers are products of these
# matrices. So exp, ln and sqrt of a number are those of its matrix, whose
# first column is the number again.
# ---------------------------------------------------------------------------

class Hypercomplex:
    """A number a + b*u + c*v + ... with some units u, v, ...

    Parameters
    ----------
    system : HypercomplexSystem
        The units and their products.
    parts : list of number
        The real part, and then one real number for each unit. What you leave out is 0.

    Raises
    ------
    ValueError
        If there are too many parts, or they aren't real.

    See Also
    --------
    HypercomplexSystem : Choose the units and their products.
    split_complex, dual_number, dual_complex, bicomplex : Ready-made kinds.
    CayleyDickson : Quaternions, octonions and so on.

    Notes
    -----
    ``+ - * /``, powers, abs and == work, also with ordinary real numbers. ``x / y`` is x times the
    inverse of y. .parts has all the parts, .real is the first, and ``x[1]`` is one of them.

    exp(), ln() and sqrt() need units for which the brackets in a product don't matter. ln() and
    sqrt() give the principal value, and a ValueError if it isn't in the system.

    Examples
    --------
    >>> x = split_complex(3, 1)
    >>> x * x, x.conjugate(), x.norm()
    (10 + 6j, 3 - j, Num('8'))
    >>> x.inverse()
    0.375 - 0.125j
    >>> dual_number(4, 1).sqrt()
    2 + 0.25e
    """

    __slots__ = {"system": "The units and their products.",
                 "parts": "The parts, a tuple of Nums. The real one comes first."}

    def __init__(self, system, parts):
        parts = [Num(x) for x in parts]
        if len(parts) > system.dimension:
            raise ValueError(f"these numbers have {system.dimension} parts, not {len(parts)}")
        if any(not x.is_real() for x in parts):
            raise ValueError("the parts must be real numbers")
        self.system = system
        self.parts = tuple(parts + [Num(0)] * (system.dimension - len(parts)))

    def _other(self, x):
        """x as a number of the same system, or None."""
        if isinstance(x, Hypercomplex):
            if x.system != self.system:
                raise ValueError("these two numbers have different units")
            return x
        if isinstance(x, bool) or not isinstance(x, (int, float, Num)) or not Num(x).is_real():
            return None
        return Hypercomplex(self.system, [x])

    @property
    def dimension(self):
        """How many parts it has."""
        return len(self.parts)

    @property
    def real(self):
        """The part without a unit."""
        return self.parts[0]

    def is_real(self):
        """Are all the other parts 0?"""
        return not any(self.parts[1:])

    def __getitem__(self, i):
        return self.parts[i]

    def __len__(self):
        return self.dimension

    def __iter__(self):
        return iter(self.parts)

    def __bool__(self):
        return any(bool(x) for x in self.parts)

    # -- arithmetic --
    def __add__(self, other):
        y = self._other(other)
        if y is None:
            return NotImplemented
        return Hypercomplex(self.system, [a + b for a, b in zip(self.parts, y.parts)])
    __radd__ = __add__

    def __neg__(self):
        return Hypercomplex(self.system, [-a for a in self.parts])

    def __pos__(self):
        return self

    def __sub__(self, other):
        y = self._other(other)
        return NotImplemented if y is None else self + -y

    def __rsub__(self, other):
        y = self._other(other)
        return NotImplemented if y is None else y + -self

    def _times(self, other):
        out = [Num(0)] * self.dimension
        for a, row in zip(self.parts, self.system._table):
            if a:
                for b, product in zip(other.parts, row):
                    if b:
                        for k, c in product:
                            out[k] += a * b * c
        return Hypercomplex(self.system, out)

    def __mul__(self, other):
        y = self._other(other)
        return NotImplemented if y is None else self._times(y)

    def __rmul__(self, other):
        y = self._other(other)
        return NotImplemented if y is None else y._times(self)

    def __truediv__(self, other):
        y = self._other(other)
        return NotImplemented if y is None else self._times(y.inverse())

    def __rtruediv__(self, other):
        y = self._other(other)
        return NotImplemented if y is None else y._times(self.inverse())

    def __pow__(self, n):
        if isinstance(n, Num) and n.is_integer():
            n = int(n)
        if isinstance(n, bool) or not isinstance(n, (int, float, Num)):
            return NotImplemented
        if not isinstance(n, int):
            return (self.ln() * n).exp()
        x, n = self if n >= 0 else self.inverse(), abs(n)
        out = Hypercomplex(self.system, [1])
        if not self.system.is_associative():
            for _ in range(n):                           # ((x*x)*x)*x
                out = out * x
            return out
        while n:
            if n & 1:
                out = out * x
            n >>= 1
            if n:
                x = x * x
        return out

    def __eq__(self, other):
        try:
            y = self._other(other)
        except ValueError:
            return False
        return NotImplemented if y is None else self.parts == y.parts

    def __hash__(self):
        return hash(self.real) if self.is_real() else hash(self.parts)

    def conjugate(self):
        """The same, with the sign of everything but the real part changed."""
        return Hypercomplex(self.system, [self.real] + [-a for a in self.parts[1:]])

    def norm(self):
        """self times its conjugate, such as a**2 - b**2 for a + b*j with j*j = 1. A ValueError if
        that isn't a real number."""
        n = self * self.conjugate()
        if not n.is_real():
            raise ValueError(f"{self} times its conjugate is {n}, which isn't real")
        return n.real

    def __abs__(self):
        """The square root of norm()."""
        return sqrt(self.norm())

    def left_matrix(self):
        """The matrix of x -> self * x."""
        columns = [(self * u).parts for u in self.system._every()]
        return Matrix([list(r) for r in zip(*columns)])

    def right_matrix(self):
        """The matrix of x -> x * self."""
        columns = [(u * self).parts for u in self.system._every()]
        return Matrix([list(r) for r in zip(*columns)])

    def is_zero_divisor(self):
        """Is it not 0, but gives 0 with some other number that isn't 0?"""
        n = self.dimension
        return bool(self) and (rank(self.left_matrix()) < n or rank(self.right_matrix()) < n)

    def inverse(self):
        """The number that gives 1 when you multiply by it, on either side. ZeroDivisionError if
        there is none."""
        one = [1] + [0] * (self.dimension - 1)
        try:
            left = _solution(self.left_matrix(), one)
            right = _solution(self.right_matrix(), one)
        except (ZeroDivisionError, ValueError):
            left = None
        if left is None or any(abs(a - b) > max(abs(a), Num(1)) * Num(10) ** (10 - Num.precision)
                               for a, b in zip(left, right)):
            raise ZeroDivisionError(f"{self} has no inverse")
        return Hypercomplex(self.system, left)

    # -- functions --
    def _by_matrix(self, f, name):
        if not self.system.is_associative():
            raise ValueError(f"{name} needs units for which the brackets in a product don't matter")
        try:
            column = [row[0] for row in f(self.left_matrix()).entries]
        except ValueError:
            column = None
        if column is None or any(not x.is_real() for x in column):
            raise ValueError(f"{self} has no principal {name} in this system")
        return Hypercomplex(self.system, column)

    def exp(self):
        """e to the power of this."""
        return self._by_matrix(expm, "exp")

    def ln(self):
        """The principal logarithm: exp of it is this number."""
        return self._by_matrix(logm, "ln")

    def sqrt(self):
        """The principal square root."""
        return self._by_matrix(sqrtm, "sqrt")

    def __repr__(self):
        names = ("",) + self.system.units
        long = any(len(name) > 1 for name in names)
        text = ""
        for x, name in zip(self.parts, names):
            if not x:
                continue
            size = "" if name and abs(x) == 1 else str(abs(x))
            if text:
                text += " - " if x < 0 else " + "
            elif x < 0:
                text = "-"
            text += size + ("*" if size and name and long else "") + name
        return text or "0"


@_guarded()
def _solution(A, b):
    return solve(A, b)


class HypercomplexSystem:
    """Numbers with your own units, such as j with ``j*j = 1``.

    Parameters
    ----------
    units : str or list of str
        The names of the units apart from 1, like ``"i j k"``.
    products : dict
        What each two units give: ``{("i", "j"): "k", ("j", "i"): "-k", ("i", "i"): -1, ...}``. An
        answer is a number, a unit with or without a minus sign, or for a sum a dict like
        ``{1: 2, "k": 3}``, which is 2 + 3k. If only one order of two units is there, the
        other gives the same.

    Raises
    ------
    ValueError
        If a product is missing or has an unknown unit, or a name can't be used.

    See Also
    --------
    split_complex, dual_number, dual_complex, bicomplex : Ready-made kinds.
    split_quaternion, split_octonion : More of them.
    NumberSystem : Your own rules for + and ``*``, for any kind of elements.

    Notes
    -----
    Call the system with the parts to get a `Hypercomplex` number, like ``S(1, 2)``. S.basis() gives
    the units as numbers.

    is_commutative() and is_associative() are proven, because it is enough to try the units.

    Examples
    --------
    >>> S = HypercomplexSystem("w", {("w", "w"): {1: 1, "w": 1}})
    >>> S(0, 1)**10
    34 + 55w
    >>> S = HypercomplexSystem("i j k", {
    ...     ("i", "i"): 1, ("j", "j"): 1, ("k", "k"): 1, ("i", "j"): "k", ("j", "i"): "-k",
    ...     ("j", "k"): "i", ("k", "j"): "-i", ("k", "i"): "j", ("i", "k"): "-j"})
    >>> i, j, k = S.basis()
    >>> (i * i) * j, i * (i * j)
    (j, -j)
    >>> S.is_associative()
    False
    """

    def __init__(self, units, products):
        units = units.replace(",", " ").split() if isinstance(units, str) else list(units)
        for name in units:
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f"{name!r} can't be the name of a unit")
        if not units or len(set(units)) < len(units):
            raise ValueError("give at least one unit, and each only once")
        self.units = tuple(units)
        places = {name: i for i, name in enumerate(units, 1)}
        for pair in products:
            if not isinstance(pair, tuple) or len(pair) != 2 or any(u not in places for u in pair):
                raise ValueError(f"{pair!r} is not a pair of units")

        def place(name):
            if isinstance(name, str) and name in places:
                return places[name]
            if not isinstance(name, str) and name == 1:
                return 0
            raise ValueError(f"{name!r} is not a unit")

        def read(x):
            if isinstance(x, str):
                minus = x.strip().startswith("-")
                name = x.strip()[minus:].strip()
                pairs = [(place(1 if name == "1" else name), -1 if minus else 1)]
            else:
                pairs = [(place(u), c) for u, c in x.items()] if isinstance(x, dict) else [(0, x)]
            pairs = [(k, c if isinstance(c, int) else Num(c)) for k, c in pairs]
            if any(isinstance(c, Num) and not c.is_real() for _, c in pairs):
                raise ValueError("a product of units needs real numbers")
            return tuple(sorted((k, c) for k, c in pairs if c))
        table = [[((j, 1),) for j in range(len(units) + 1)]]
        for i, u in enumerate(units, 1):
            row = [((i, 1),)]
            for v in units:
                if (u, v) not in products and (v, u) not in products:
                    raise ValueError(f"the product of {u} and {v} is missing")
                row.append(read(products[(u, v) if (u, v) in products else (v, u)]))
            table.append(row)
        self._table = tuple(map(tuple, table))
        self._associative = None

    @property
    def dimension(self):
        """How many parts the numbers have: one more than there are units."""
        return len(self._table)

    def __call__(self, *parts):
        if len(parts) == 1 and isinstance(parts[0], Hypercomplex):
            if parts[0].system != self:
                raise ValueError("this number has other units")
            return parts[0]
        return Hypercomplex(self, parts)

    def _every(self):
        n = self.dimension
        return [Hypercomplex(self, [int(i == j) for j in range(n)]) for i in range(n)]

    def basis(self):
        """The units as numbers, without the 1."""
        return self._every()[1:]

    def is_commutative(self):
        """Is x*y = y*x for all numbers?"""
        return self._table == tuple(zip(*self._table))

    def is_associative(self):
        """Is (x*y)*z = x*(y*z) for all numbers?"""
        if self._associative is None:
            units = self.basis()
            self._associative = all((a * b) * c == a * (b * c)
                                    for a in units for b in units for c in units)
        return self._associative

    def multiplication_table(self):
        """The products of 1 and the units, as rows of numbers."""
        every = self._every()
        return [[a * b for b in every] for a in every]

    def __eq__(self, other):
        return isinstance(other, HypercomplexSystem) and self.units == other.units \
            and self._table == other._table

    def __hash__(self):
        return hash(self.units)

    def __repr__(self):
        return f"HypercomplexSystem({' '.join(self.units)!r})"


def _doubled(names, squares):
    """The system of CayleyDickson numbers with these squares."""
    names, table = names.split(), _table(squares)
    every = [1] + names
    return HypercomplexSystem(names, {
        (every[i], every[j]): {every[i ^ j]: table[i][j]}
        for i in range(1, len(every)) for j in range(1, len(every))})


_SPLIT = HypercomplexSystem("j", {("j", "j"): 1})
_DUAL = HypercomplexSystem("e", {("e", "e"): 0})
_IN_PLANE = _doubled("i ej ek", (-1, 0))
_DUAL_COMPLEX = HypercomplexSystem("i e ie", {
    ("i", "i"): -1, ("i", "e"): "ie", ("i", "ie"): "-e",
    ("e", "e"): 0, ("e", "ie"): 0, ("ie", "ie"): 0})
_BICOMPLEX = HypercomplexSystem("i j k", {
    ("i", "i"): -1, ("j", "j"): -1, ("k", "k"): 1,
    ("i", "j"): "k", ("i", "k"): "-j", ("j", "k"): "-i"})
_SPLIT_QUATERNIONS = _doubled("i j k", (-1, 1))
_SPLIT_OCTONIONS = _doubled("e1 e2 e3 e4 e5 e6 e7", (-1, -1, 1))


def split_complex(a, b=0):
    """The split-complex number a + b j, where ``j*j = 1``.

    Parameters
    ----------
    a, b : number
        The two parts, real numbers.

    Returns
    -------
    Hypercomplex
        The number.

    See Also
    --------
    dual_number : With a unit whose square is 0.
    split_quaternion, split_octonion : With more units.

    Notes
    -----
    They are also called hyperbolic or perplex numbers. The norm is a**2 - b**2, and numbers with
    norm 0, such as 1 + j, have no inverse.

    Examples
    --------
    >>> split_complex(1, 2) * split_complex(3, 4)
    11 + 10j
    >>> split_complex(1, 1) * split_complex(1, -1)
    0
    >>> split_complex(2, 1).norm()
    Num('3')
    """
    return _SPLIT(a, b)


def dual_number(a, b=0):
    """The dual number a + b e, where ``e*e = 0``.

    Parameters
    ----------
    a, b : number
        The two parts, real numbers.

    Returns
    -------
    Hypercomplex
        The number.

    See Also
    --------
    dual_complex : With complex parts.
    DualQuaternion : With quaternions as parts.
    derivative : Derivatives of any function.

    Notes
    -----
    f(a + e) is f(a) + f'(a) e, so the second part is the slope.

    Examples
    --------
    The slope of x**3 at 2 is 12:

    >>> dual_number(2, 1)**3
    8 + 12e
    >>> 1 / dual_number(2, 1)
    0.5 - 0.25e
    """
    return _DUAL(a, b)


def dual_complex(a, b=0, c=0, d=0, commutative=False):
    """The dual complex number with these 4 parts.

    Parameters
    ----------
    a, b, c, d : number
        The parts, real numbers.
    commutative : bool, optional
        Two kinds of numbers have this name. If False, it is a + b i + c ej + d ek, where i and ej
        give ek in one order and -ek in the other. They describe motions in the plane. If True, it
        is (a + b i) + (c + d i) e, a dual number with complex parts, where the order doesn't
        matter.

    Returns
    -------
    Hypercomplex
        The number.

    See Also
    --------
    dual_number : With real parts.
    DualQuaternion : The same for motions in space.

    Examples
    --------
    >>> i, ej = dual_complex(0, 1), dual_complex(0, 0, 1)
    >>> i * ej, ej * i, ej * ej
    (ek, -ek, 0)
    >>> i, e = dual_complex(0, 1, commutative=True), dual_complex(0, 0, 1, commutative=True)
    >>> i * e, e * i, e * e
    (ie, ie, 0)
    """
    return (_DUAL_COMPLEX if commutative else _IN_PLANE)(a, b, c, d)


def bicomplex(a, b=0, c=0, d=0):
    """The bicomplex number a + b i + c j + d k.

    Parameters
    ----------
    a, b, c, d : number
        The parts, real numbers.

    Returns
    -------
    Hypercomplex
        The number.

    See Also
    --------
    quaternion : Where i and j don't commute.

    Notes
    -----
    i and j are both roots of -1, and k = i*j = j*i, so ``k*k = 1``. They are also called tessarines.

    Examples
    --------
    >>> bicomplex(0, 1) * bicomplex(0, 0, 1)
    k
    >>> bicomplex(1, 0, 0, 1) * bicomplex(1, 0, 0, -1)
    0
    """
    return _BICOMPLEX(a, b, c, d)


def split_quaternion(a, b=0, c=0, d=0):
    """The split-quaternion a + b i + c j + d k, where ``i*i = -1`` and ``j*j = k*k = 1``.

    Parameters
    ----------
    a, b, c, d : number
        The parts, real numbers.

    Returns
    -------
    Hypercomplex
        The number.

    See Also
    --------
    quaternion : Where all three squares are -1.
    split_complex : With one unit.

    Notes
    -----
    They multiply like the real 2 x 2 matrices, and the norm is the determinant.

    Examples
    --------
    >>> i, j = split_quaternion(0, 1), split_quaternion(0, 0, 1)
    >>> i * j, j * i, j * j
    (k, -k, 1)
    >>> split_quaternion(1, 2, 3, 4).norm()
    Num('-20')
    """
    return _SPLIT_QUATERNIONS(a, b, c, d)


def split_octonion(*parts):
    """The split-octonion with these 8 parts.

    Parameters
    ----------
    *parts : number
        Up to 8 real numbers, for 1, e1, ..., e7. What you leave out is 0.

    Returns
    -------
    Hypercomplex
        The number.

    Raises
    ------
    ValueError
        If there are more than 8 parts, or they aren't real.

    See Also
    --------
    octonion : Where all the squares are -1.

    Notes
    -----
    The squares of e1, e2 and e3 are -1, and those of e4 to e7 are 1.

    Examples
    --------
    >>> e1, e4 = split_octonion(0, 1), split_octonion(0, 0, 0, 0, 1)
    >>> e1 * e1, e4 * e4, e1 * e4
    (-1, 1, e5)
    """
    return _SPLIT_OCTONIONS(*parts)
