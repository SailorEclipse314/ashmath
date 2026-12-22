"""Vector fields, gradient, divergence, curl and line integrals."""

from ..core.state import _tracing, _wanted
from ..core.num import Num
from ..core.functions import sqrt
from ..core.expressions import (
    Expr, _arity, _Formula, _NAMES_IN_ORDER, _simplify, _text, _trace, _var_names)
from ..core.precision import _round_to
from ..core.vector import (
    cross, dot, Vector, VectorFunction, _is_function, _part, _vector_function_of)
from .derivatives import partial, _derivative_once, _Unprintable
from .integrals import _integrate_1d, _NoConvergence

__all__ = ["VectorField", "gradient", "divergence", "curl", "line_integral", "laplacian",
           "directional_derivative"]


# ---------------------------------------------------------------------------
# Vector fields and line integrals
#
# A VectorField is a vector whose parts are functions of n variables, one
# part per variable: VectorField(lambda x, y: -y, lambda x, y: x) in 2D.
# line_integral() integrates a scalar field (f ds) or a vector field
# (F . dr) along a path given as a vector function or a list of points.
# ---------------------------------------------------------------------------

def _n_part(g, names):
    """g(*x) as a function of exactly these variables, for printing."""
    def part(*x):
        if len(x) != len(names):
            raise TypeError(f"this takes {len(names)} numbers, not {len(x)}")
        return g(*x)
    part._names = list(names)
    part._part = True
    return part


class VectorField:
    """A vector field: n parts, each a function of n variables.

        F = VectorField(lambda x, y: -y, lambda x, y: x)    # 2D swirl
        F(1, 2)  or  F(Vector(1, 2))      # Vector(-2, 1)
        F + G, F - G, 2 * F, F * f        # f a function of x, y
        dot(F, G), cross(F, G)            # cross for 3 or 7 parts
        divergence(F), curl(F)            # curl in 3D

    Vector(...) with functions of two or more variables also makes one.
    Parts can be plain numbers (constant).
    """

    def __init__(self, *parts):
        if len(parts) == 1 and isinstance(parts[0], (list, tuple)):
            parts = tuple(parts[0])
        n = len(parts)
        if n < 1:
            raise ValueError("a vector field needs at least one part")
        names = None
        for c in parts:
            if _is_function(c):
                if _arity(c) != n:
                    raise ValueError(f"each part of a {n}D field must be a "
                                     f"function of {n} variables")
                if names is None and not getattr(c, "_part", False):
                    try:
                        names = _var_names(c)
                    except TypeError:
                        pass
        self.names = names if names and len(names) == n else _NAMES_IN_ORDER[:n]
        self.parts = tuple(c if _is_function(c) else
                           _n_part(lambda *x, c=Num(c): c, self.names)
                           for c in parts)

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def __iter__(self):
        return iter(self.parts)

    def __call__(self, *x):
        if len(x) == 1 and isinstance(x[0], Vector):
            x = tuple(x[0])
        if len(x) != len(self):
            raise TypeError(f"this field takes {len(self)} numbers, not {len(x)}")
        return Vector([c(*x) for c in self.parts])

    def __repr__(self):
        texts = []
        for c in self.parts:
            tree, var = _trace(c)
            if tree is None:
                label = getattr(c, "__name__", "function")
                texts.append(label if label.startswith("<") else f"<{label}>")
            else:
                texts.append(_text(_simplify(tree), self.names)[0])
        return f"lambda {', '.join(self.names)}: Vector({', '.join(texts)})"

    __str__ = __repr__

    @staticmethod
    def _lift(x, n):
        if isinstance(x, VectorField):
            return x
        if isinstance(x, Vector):
            return VectorField(*x.parts)
        raise TypeError("expected a vector field or a vector")

    def _combine(self, other, how):
        other = VectorField._lift(other, len(self))
        if len(other) != len(self):
            raise ValueError(f"fields have different sizes ({len(self)} and {len(other)})")
        return VectorField(*[_n_part(lambda *x, f=f, g=g: how(f(*x), g(*x)), self.names)
                             for f, g in zip(self, other)])

    def __add__(self, other):
        return self._combine(other, lambda a, b: a + b)

    __radd__ = __add__

    def __sub__(self, other):
        return self._combine(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return VectorField._lift(other, len(self))._combine(self, lambda a, b: a - b)

    def __neg__(self):
        return VectorField(*[_n_part(lambda *x, f=f: -f(*x), self.names) for f in self])

    def __mul__(self, k):
        if isinstance(k, (Vector, VectorFunction, VectorField)):
            raise TypeError("use dot() or cross() to multiply two vectors")
        if _is_function(k):
            return VectorField(*[_n_part(lambda *x, f=f: k(*x) * f(*x), self.names)
                                 for f in self])
        return VectorField(*[_n_part(lambda *x, f=f: k * f(*x), self.names) for f in self])

    __rmul__ = __mul__

    def __truediv__(self, k):
        if _is_function(k):
            return VectorField(*[_n_part(lambda *x, f=f: f(*x) / k(*x), self.names)
                                 for f in self])
        return VectorField(*[_n_part(lambda *x, f=f: f(*x) / k, self.names) for f in self])

    def dot(self, other):
        other = VectorField._lift(other, len(self))
        return _formula_n(_n_part(lambda *x: dot(self(*x), other(*x)), self.names))

    def cross(self, other):
        other = VectorField._lift(other, len(self))
        both = lambda *x: cross(self(*x), other(*x))
        return VectorField(*[_n_part(lambda *x, i=i: both(*x)[i], self.names)
                             for i in range(len(self))])


def _formula_n(f):
    """f (with ._names) as a printable formula when possible, else f."""
    tree, var = _trace(f)
    return _Formula(_simplify(tree), var) if tree is not None else f


def _vector_field_of(f):
    """f as a VectorField if it is one or returns a Vector, else None."""
    if isinstance(f, VectorField):
        return f
    if not _is_function(f) or isinstance(f, (VectorFunction, _Formula)):
        return None
    n = _arity(f)
    if n < 1:
        return None
    _tracing[0] += 1
    try:
        sample = f(*[Expr("x", k) for k in range(n)])
    except Exception:
        sample = None
    finally:
        _tracing[0] -= 1
    if not isinstance(sample, Vector) or len(sample) != n:
        return None
    names = _var_names(f)
    return VectorField(*[_n_part(lambda *x, i=i: f(*x)[i], names) for i in range(n)])


def gradient(f):
    """The gradient of a function of n variables, as a VectorField:
    gradient(lambda x, y: x**2 * y) is lambda x, y: Vector(2*x*y, x**2)."""
    if not _is_function(f):
        raise TypeError("gradient needs a function, like gradient(lambda x, y: x*y)")
    n = _arity(f)
    names = _var_names(f) if not getattr(f, "_part", False) else f._names
    parts = [partial(f, k) for k in range(n)]
    return VectorField(*[p if isinstance(p, _Formula) else _n_part(p, names)
                         for p in parts])


def divergence(F):
    """The divergence of a vector field: dF1/dx + dF2/dy + ..."""
    F = _vector_field_of(F) or F
    if not isinstance(F, VectorField):
        raise TypeError("divergence needs a vector field")
    parts = [partial(_n_part(F[k], F.names), k) for k in range(len(F))]
    return _formula_n(_n_part(lambda *x: sum(p(*x) for p in parts), F.names))


def curl(F):
    """The curl of a 3D vector field."""
    F = _vector_field_of(F) or F
    if not isinstance(F, VectorField) or len(F) != 3:
        raise TypeError("curl needs a 3D vector field")
    d = [[partial(_n_part(F[i], F.names), j) for j in range(3)] for i in range(3)]
    pieces = [lambda *x: d[2][1](*x) - d[1][2](*x),
              lambda *x: d[0][2](*x) - d[2][0](*x),
              lambda *x: d[1][0](*x) - d[0][1](*x)]
    return VectorField(*[_formula_n(_n_part(p, F.names)) for p in pieces])


def _result(g, names, label, f):
    """g (a function of `names`) as a formula if possible."""
    g = _n_part(g, names)
    out = _formula_n(g)
    if isinstance(out, _Formula):
        return out
    result = _Unprintable(g, getattr(f, "__name__", "f"), label, _trace.why)
    result._names = list(names)
    return result


def laplacian(f):
    """The Laplace operator: d2f/dx2 + d2f/dy2 + ... for a function of any
    number of variables. For a vector field, it's taken part by part.

        laplacian(lambda x, y: x**2 + y**2)      # lambda x, y: 4
        laplacian(lambda x, y, z: 1/sqrt(x**2 + y**2 + z**2))   # 0
    """
    F = _vector_field_of(f)
    if F is not None:
        return VectorField(*[laplacian(_n_part(c, F.names)) for c in F])
    if not _is_function(f):
        raise TypeError("laplacian needs a function or a vector field")
    names = _var_names(f)
    parts = [partial(f, k, k) for k in range(len(names))]
    return _result(lambda *x: sum(p(*x) for p in parts), names, "laplacian", f)


def directional_derivative(f, direction, normalize=True):
    """The rate of change of f in a direction: the gradient of f dotted with
    the direction, scaled to length 1 (pass normalize=False to skip that).

        f = lambda x, y: x**2 * y
        directional_derivative(f, Vector(3, 4))         # lambda x, y: 0.4*(2*x**2 + 3*x*y)
        directional_derivative(f, Vector(3, 4))(1, 2)   # its value at (1, 2)

    For a vector field it's taken part by part.
    """
    u = direction if isinstance(direction, Vector) else Vector(direction)
    F = _vector_field_of(f)
    if F is not None:
        if len(u) != len(F):
            raise ValueError(f"the direction has {len(u)} parts but the field "
                             f"is in {len(F)}D")
        return VectorField(*[directional_derivative(_n_part(c, F.names), u, normalize)
                             for c in F])
    if not _is_function(f):
        raise TypeError("directional_derivative needs a function or a vector field")
    names = _var_names(f)
    if len(u) != len(names):
        raise ValueError(f"the direction has {len(u)} parts but f has "
                         f"{len(names)} variables")
    size2 = sum((c * c.conjugate()).real for c in u)
    if not size2:
        raise ValueError("the zero vector has no direction")
    parts = [partial(f, k) for k in range(len(names))]

    def rate(*x):
        total = sum(p(*x) * c for p, c in zip(parts, u))
        return total / sqrt(size2) if normalize else total
    return _result(rate, names, "directional derivative", f)


def line_integral(field, path, start=None, end=None, precision=15):
    """A line integral along a path.

    For a scalar field f (a function of n variables) this is the integral
    of f ds, ds being arc length. For a vector field F it is the integral
    of F . dr, the work done along the path.

    The path is either a vector function with its start and end values,
    or a list of points joined by straight lines:

        f = lambda x, y: x * y
        circle_path = Vector(cos, sin)
        line_integral(f, circle_path, 0, pi()/2)               # 1/2

        F = VectorField(lambda x, y: -y, lambda x, y: x)
        line_integral(F, circle_path, 0, 2*pi())               # 2*pi
        line_integral(F, [(0, 0), (1, 0), (1, 1)])             # 1

    The answer has `precision` correct digits.
    """
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    # the path as pieces (r, t0, t1)
    if isinstance(path, (list, tuple)) and path and isinstance(path[0], (list, tuple, Vector)):
        if start is not None or end is not None:
            raise ValueError("a path of points doesn't take start and end values")
        points = [Vector(p) if not isinstance(p, Vector) else p for p in path]
        if len(points) < 2:
            raise ValueError("a path of points needs at least two points")
        pieces = []
        for a, b in zip(points, points[1:]):
            if len(a) != len(b):
                raise ValueError("all the points need the same number of parts")
            pieces.append((VectorFunction(*[_part(lambda t, p=p, q=q: p + (q - p) * t)
                                            for p, q in zip(a, b)]), Num(0), Num(1)))
    else:
        r = _vector_function_of(path)
        if r is None:
            raise TypeError("the path must be a vector function, like Vector(cos, sin), "
                            "or a list of points")
        if start is None or end is None:
            raise ValueError("give the start and end values of t for the path")
        pieces = [(r, Num(start), Num(end))]
    n = len(pieces[0][0])
    F = _vector_field_of(field)
    if F is None and not _is_function(field):
        raise TypeError("the field must be a function of the path's variables "
                        "or a vector field")
    if F is not None and len(F) != n:
        raise ValueError(f"the field has {len(F)} parts but the path is in {n}D")
    if F is None and _arity(field) != n:
        raise ValueError(f"the field must take {n} variables, to match the path")
    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, precision + 5)   # digits asked of solutions inside
    old = Num.precision
    Num.precision = precision + 15
    try:
        total, size = Num(0), Num(0)
        for r, t0, t1 in pieces:
            slopes = [_derivative_once(c) for c in r]

            def g(t, r=r, slopes=slopes):
                point = r(t)
                velocity = Vector([s(t) for s in slopes])
                if F is not None:
                    return dot(F(*point), velocity)             # F . dr
                return field(*point) * abs(velocity)            # f ds
            value, s = _integrate_1d(g, t0, t1, precision + 5)
            total, size = total + value, size + s
    except (_NoConvergence, ZeroDivisionError):
        raise ArithmeticError(
            f"couldn't get the line integral to {precision} digits: the field "
            f"may blow up on the path, or the path or field may have a sharp "
            f"corner or jump. Split the path at that point.") from None
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(total, size, precision)
