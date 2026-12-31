"""Vectors, and vectors of functions of one variable."""

from .state import LIBRARY, _WithUnits, _tracing
from .num import Num
from .functions import sqrt
from .dual import _Dual
from .expressions import Expr, _arity, _Formula, _simplify, _text, _trace, _var_names

__all__ = ["Vector", "VectorFunction", "dot", "cross"]


# ---------------------------------------------------------------------------
# Vectors
#
# Vector(1, 2, 3) is a vector of Nums. Put functions in instead, like
# Vector(cos, sin, lambda t: t), and you get a VectorFunction: a vector
# whose parts are functions of one variable. derivative() and integral()
# work on those part by part.
# ---------------------------------------------------------------------------

def _is_function(c):
    return callable(c) and not isinstance(c, (Num, Vector))


class Vector:
    """A vector of numbers.

    If any part is a function of one variable, like in Vector(cos, sin), you get a VectorFunction
    instead, and with functions of several variables a VectorField.

    Parameters
    ----------
    *parts : number
        The parts of the vector, or one list or tuple of them.

    Raises
    ------
    ValueError
        If there are no parts.

    See Also
    --------
    dot, cross : The two products of vectors.
    norm : Other ways to measure the length.
    VectorFunction : A vector whose parts are functions.
    Matrix : A matrix of numbers.

    Notes
    -----
    For vectors v and w and a number k, ``v + w``, ``v - w``, ``k*v``, ``v/k`` and ``-v`` work part
    by part. abs(v) is the length. ``v*w`` is an error, because it could mean dot or cross.

    v[0] is the first part, len(v) says how many there are, and you can loop over them.

    Examples
    --------
    >>> v, w = Vector(1, 2, 3), Vector(4, 5, 6)
    >>> v + w
    Vector(5, 7, 9)
    >>> 2*v
    Vector(2, 4, 6)
    >>> v.dot(w)
    32
    >>> v.cross(w)
    Vector(-3, 6, -3)
    >>> abs(Vector(3, 4))
    5
    >>> Vector(3, 4).unit()
    Vector(0.6, 0.8)
    """

    __slots__ = {"parts": "The parts, a tuple of Nums."}

    def __new__(cls, *parts):
        from ..calculus.vector_calculus import VectorField
        if len(parts) == 1 and isinstance(parts[0], (list, tuple)):
            parts = tuple(parts[0])
        if any(isinstance(c, _WithUnits) for c in parts):
            return next(c for c in parts if isinstance(c, _WithUnits))._vector_of(parts)
        if any(_is_function(c) and _arity(c) >= 2 for c in parts):
            return VectorField(*parts)       # functions of several variables
        if any(_is_function(c) for c in parts):
            return VectorFunction(*parts)
        self = object.__new__(cls)
        if not parts:
            raise ValueError("a vector needs at least one part")
        self.parts = tuple(c if isinstance(c, (Num, _Dual, Expr)) else Num(c)
                           for c in parts)
        return self

    def __reduce__(self):      # for pickle and copy
        return Vector, self.parts

    # ---- looking inside ----

    def __len__(self):
        return len(self.parts)

    def __iter__(self):
        return iter(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def __repr__(self):
        return "Vector(" + ", ".join(str(c) for c in self.parts) + ")"

    __str__ = __repr__

    def __eq__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None

    # ---- arithmetic ----

    def _match(self, other, what):
        if isinstance(other, VectorFunction):
            return None
        if not isinstance(other, Vector):
            raise TypeError(f"can only {what} a Vector and a Vector")
        if len(other) != len(self):
            raise ValueError(f"can't {what} vectors of different sizes "
                             f"({len(self)} and {len(other)})")
        return other

    def __add__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        other = self._match(other, "add")
        if other is None:
            return NotImplemented
        return Vector([a + b for a, b in zip(self, other)])

    def __sub__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        other = self._match(other, "subtract")
        if other is None:
            return NotImplemented
        return Vector([a - b for a, b in zip(self, other)])

    def __neg__(self):
        return Vector([-a for a in self])

    def __pos__(self):
        return self

    def __mul__(self, k):
        if isinstance(k, (Vector, VectorFunction)):
            raise TypeError("use dot(v, w) or cross(v, w) to multiply two vectors")
        if _is_function(k) or isinstance(k, _WithUnits):
            return NotImplemented
        return Vector([a * k for a in self])

    def __rmul__(self, k):
        if _is_function(k) or isinstance(k, _WithUnits):
            return NotImplemented
        return Vector([k * a for a in self])

    def __truediv__(self, k):
        if isinstance(k, (Vector, VectorFunction)):
            raise TypeError("can't divide by a vector")
        if _is_function(k) or isinstance(k, _WithUnits):
            return NotImplemented
        return Vector([a / k for a in self])

    def dot(self, other):
        """The dot product with another vector, the same as dot(v, w)."""
        return dot(self, other)

    def cross(self, other):
        """The cross product with another vector, for 3 or 7 parts. The same as cross(v, w)."""
        return cross(self, other)

    def conjugate(self):
        """The Vector of the conjugates of its parts."""
        return Vector([c.conjugate() for c in self.parts])

    def __abs__(self):
        """The length (complex parts count by their size)."""
        if all(isinstance(c, Num) for c in self):
            return sqrt(sum((c * c.conjugate()).real for c in self))
        return sqrt(sum(c * c for c in self))        # inside derivative()

    def unit(self):
        """The vector of length 1 that points the same way. The zero vector has none, so that
        raises a ZeroDivisionError.
        """
        size = abs(self)
        if not size:
            raise ZeroDivisionError("the zero vector has no direction")
        return self / size


# The 7-dimensional cross product uses these 7 triples (each one works like
# x, y, z do in 3 dimensions: e1 x e2 = e4, e2 x e4 = e1, e4 x e1 = e2, ...).
_SEVEN = ((0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 0), (5, 6, 1), (6, 0, 2))


def dot(v, w):
    """The dot product of two vectors.

    Parameters
    ----------
    v, w : Vector, VectorFunction or VectorField
        Two vectors of the same size.

    Returns
    -------
    Num
        ``v[0]*w[0] + v[1]*w[1] + ...``. For vectors of functions, a function.

    Raises
    ------
    ValueError
        If they have different sizes.
    TypeError
        If one of them isn't a vector.

    See Also
    --------
    cross : The cross product.
    inner : The inner product, also for complex vectors.
    angle : The angle between two vectors.

    Notes
    -----
    Two real vectors are perpendicular when this is 0. With complex parts nothing is conjugated.

    Examples
    --------
    >>> dot(Vector(1, 2, 3), Vector(4, 5, 6))
    32
    >>> dot(Vector(1, 0), Vector(0, 1))
    0
    >>> dot(Vector(cos, sin), Vector(1, 2))
    lambda t: cos(t) + 2*sin(t)
    """
    from ..calculus.vector_calculus import VectorField
    if isinstance(v, VectorField) or isinstance(w, VectorField):
        return (v if isinstance(v, VectorField) else w).dot(w if isinstance(v, VectorField) else v)
    if isinstance(v, VectorFunction) or isinstance(w, VectorFunction):
        return VectorFunction._lift(v).dot(w)
    if not (isinstance(v, Vector) and isinstance(w, Vector)):
        raise TypeError("dot needs two vectors")
    if len(v) != len(w):
        raise ValueError(f"can't dot vectors of different sizes ({len(v)} and {len(w)})")
    total = v[0] * w[0]
    for a, b in zip(v.parts[1:], w.parts[1:]):
        total = total + a * b
    return total


def cross(v, w):
    """The cross product of two vectors with 3 or 7 parts.

    Parameters
    ----------
    v, w : Vector, VectorFunction or VectorField
        Two vectors of the same size, 3 or 7.

    Returns
    -------
    Vector
        A vector perpendicular to both. Its length is the area of the parallelogram they make.
        For vectors of functions, a VectorFunction or VectorField.

    Raises
    ------
    ValueError
        If they don't both have 3 parts or both have 7.
    TypeError
        If one of them isn't a vector.

    See Also
    --------
    dot : The dot product.

    Notes
    -----
    The order matters: cross(w, v) is -cross(v, w).

    Examples
    --------
    >>> cross(Vector(1, 0, 0), Vector(0, 1, 0))
    Vector(0, 0, 1)
    >>> cross(Vector(1, 2, 3), Vector(4, 5, 6))
    Vector(-3, 6, -3)
    """
    from ..calculus.vector_calculus import VectorField
    if isinstance(v, VectorField):
        return v.cross(w)
    if isinstance(w, VectorField):
        return -w.cross(v)
    if isinstance(v, VectorFunction) or isinstance(w, VectorFunction):
        return VectorFunction._lift(v).cross(w)
    if not (isinstance(v, Vector) and isinstance(w, Vector)):
        raise TypeError("cross needs two vectors")
    if len(v) != len(w):
        raise ValueError(f"can't cross vectors of different sizes ({len(v)} and {len(w)})")
    if len(v) == 3:
        triples = ((0, 1, 2),)
    elif len(v) == 7:
        triples = _SEVEN
    else:
        raise ValueError(f"the cross product only exists for 3 or 7 parts, "
                         f"not {len(v)}")
    out = [0] * len(v)
    for a, b, c in triples:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            out[k] = out[k] + v[i] * w[j] - v[j] * w[i]
    return Vector(out)


def _part(g):
    """A part of a vector function, as a function of exactly one variable t
    (g may carry extra keyword defaults, which this hides)."""
    def part(t):
        return g(t)
    part._part = True
    return part


def _constant_part(c):
    def part(t):
        return c
    part._part = True
    return part


class VectorFunction:
    """A vector whose parts are functions of one variable, such as a curve in space.

    Vector(cos, sin) makes one too.

    Parameters
    ----------
    *parts : function or number
        The parts, or one list or tuple of them. Numbers stay constant.

    Raises
    ------
    ValueError
        If there are no parts.

    See Also
    --------
    Vector : A vector of numbers.
    VectorField : Parts that are functions of several variables.
    Curve : The curvature, torsion and length of a curve.

    Notes
    -----
    Call it to get its Vector at a point. ``+ - * /`` work like for a Vector, and you can also
    multiply or divide by a function.

    A Python function that returns a Vector works anywhere a VectorFunction does.

    Examples
    --------
    >>> r = Vector(cos, sin, lambda t: t)
    >>> r(0)
    Vector(1, 0, 0)
    >>> derivative(r)
    lambda t: Vector(-sin(t), cos(t), 1)
    >>> dot(r, derivative(r))
    lambda t: t
    >>> integral(0, pi(), r)
    Vector(0, 2, 4.93480220054468)
    """

    def __init__(self, *parts):
        if len(parts) == 1 and isinstance(parts[0], (list, tuple)):
            parts = tuple(parts[0])
        if not parts:
            raise ValueError("a vector function needs at least one part")
        self.parts = tuple(c if _is_function(c) else _constant_part(Num(c))
                           for c in parts)

    @staticmethod
    def _lift(x):
        """A VectorFunction for x: Vectors become constant ones."""
        if isinstance(x, VectorFunction):
            return x
        if isinstance(x, Vector):
            return VectorFunction(*x.parts)
        raise TypeError("expected a vector or a vector function")

    def __call__(self, t):
        return Vector([c(t) for c in self.parts])

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def __iter__(self):
        return iter(self.parts)

    def __repr__(self):
        names = [_var_names(c)[0] for c in self.parts
                 if getattr(c, "_part", False) is False and not isinstance(c, _Formula)
                 and LIBRARY.get(getattr(c, "__name__", None)) is not c]
        names += [c.vars[0] for c in self.parts if isinstance(c, _Formula)]
        others = [n for n in names if n != "x"]   # "x" may just be from sin, cos...
        name = others[0] if others else names[0] if names else "t"
        texts = []
        for c in self.parts:
            tree, var = _trace(c)
            if tree is None:
                label = getattr(c, "__name__", "function")
                texts.append(label if label.startswith("<") else f"<{label}>")
            else:
                texts.append(_text(_simplify(tree), [name])[0])
        return f"lambda {name}: Vector({', '.join(texts)})"

    __str__ = __repr__

    # ---- arithmetic: everything becomes a new function of t ----

    def _combine(self, other, how):
        other = VectorFunction._lift(other)
        if len(other) != len(self):
            raise ValueError(f"vector functions have different sizes "
                             f"({len(self)} and {len(other)})")
        return VectorFunction(*[_part(lambda t, f=f, g=g: how(f(t), g(t)))
                                for f, g in zip(self, other)])

    def __add__(self, other):
        return self._combine(other, lambda a, b: a + b)

    __radd__ = __add__

    def __sub__(self, other):
        return self._combine(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return VectorFunction._lift(other)._combine(self, lambda a, b: a - b)

    def __neg__(self):
        return VectorFunction(*[_part(lambda t, f=f: -f(t)) for f in self])

    def __mul__(self, k):
        if isinstance(k, (Vector, VectorFunction)):
            raise TypeError("use dot() or cross() to multiply two vectors")
        if _is_function(k):              # times a function of t
            return VectorFunction(*[_part(lambda t, f=f: k(t) * f(t)) for f in self])
        return VectorFunction(*[_part(lambda t, f=f: k * f(t)) for f in self])

    __rmul__ = __mul__

    def __truediv__(self, k):
        if _is_function(k):
            return VectorFunction(*[_part(lambda t, f=f: f(t) / k(t)) for f in self])
        return VectorFunction(*[_part(lambda t, f=f: f(t) / k) for f in self])

    def dot(self, other):
        """The dot product with another vector or vector function, as a function of t."""
        other = VectorFunction._lift(other)
        result = lambda t: dot(self(t), other(t))
        return _as_formula(result)

    def cross(self, other):
        """The cross product with another vector or vector function, for 3 or 7 parts."""
        other = VectorFunction._lift(other)
        if len(other) != len(self) or len(self) not in (3, 7):
            raise ValueError("the cross product needs 3 or 7 parts on both sides")
        both = lambda t: cross(self(t), other(t))
        return VectorFunction(*[_part(lambda t, i=i: both(t)[i]) for i in range(len(self))])

    def __abs__(self):
        """The length, as a function of t (assumes the parts are real)."""
        return _as_formula(lambda t: abs(self(t)))

    def derivative(self, n=1):
        """The n-th derivative, part by part. The same as derivative(r, n)."""
        from ..calculus.derivatives import derivative
        return VectorFunction(*[derivative(f, n) for f in self])

    def integral(self, lower, upper, precision=15):
        """The integral from lower to upper, part by part. The same as integral(lower, upper, r)."""
        from ..calculus.integrals import integral
        return Vector([integral(lower, upper, f, precision=precision) for f in self])


def _as_formula(f):
    """f as a printable formula when possible, else f itself."""
    tree, var = _trace(f)
    return _Formula(_simplify(tree), ["t"]) if tree is not None else f


def _vector_function_of(f, probe=None):
    """f as a VectorFunction if it's one or returns a Vector, else None.
    probe is a number to try f at, if writing f out as a formula fails."""
    if isinstance(f, VectorFunction):
        return f
    if isinstance(f, (Vector, Num, _Formula)) or not callable(f):
        return None
    code = getattr(f, "__code__", None)
    if code is None or code.co_argcount != 1:
        return None
    _tracing[0] += 1
    try:
        sample = f(Expr("x", 0))
    except Exception:
        sample = None
    finally:
        _tracing[0] -= 1
    if sample is None and probe is not None:
        try:
            sample = f(Num(probe))
        except Exception:
            sample = None
    if not isinstance(sample, Vector):
        return None
    return VectorFunction(*[_part(lambda t, i=i: f(t)[i]) for i in range(len(sample))])
