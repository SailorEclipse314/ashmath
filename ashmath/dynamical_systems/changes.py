"""What happens to fixed points when a number in the equations changes: bifurcations."""

from cmath import sqrt as _croot

from ..calculus.float_code import _all_digits, _float_function, _from_floats, _NoCode, _outputs, _solved, _TROUBLE, _Unsettled
from ..core.expressions import _arity, _evaluate, _var_names
from ..core.functions import atan2, cos, sin
from ..core.matrix import det, Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from ..linear_algebra.eigen import eigenvalues
from .resting_points import _Bends, _hopf_number, _paired, _pair_of_vectors, _place_text, _turning_number

__all__ = ["follow_fixed_points", "FixedPointBranch", "Bifurcation"]


class Bifurcation:
    """A place where the number or the stability of fixed points changes, as follow_fixed_points finds them.

    Parameters
    ----------
    kind : str
        "fold", "transcritical", "pitchfork", "hopf", or for maps also "flip" and "neimark-sacker".
    parameter : Num
        For which value of the parameter it happens.
    x : Num or Vector
        Where.
    coefficients : (Num, Num)
        The numbers a and b of the normal form, see Notes.
    frequency : Num, optional
        For "hopf", how fast the new cycle turns at first. For "neimark-sacker", the angle of each step.

    See Also
    --------
    follow_fixed_points : Finds them.

    Notes
    -----
    Close to it, everything else dies out, and what is left looks like the normal form. Here s is the change of the parameter, y the distance along the
    direction that decides, and z a complex number:

    * fold: ``y' = a*s + b*y**2``. Two fixed points meet and disappear.
    * transcritical: ``y' = a*s*y + b*y**2``. Two of them cross and swap their stability.
    * pitchfork: ``y' = a*s*y + b*y**3``. One becomes three.
    * hopf: ``z' = (I*frequency + a*s)*z + b*z*abs(z)**2``. A spiral starts to swing. This is the real part of the last number.
    * flip: ``y -> -(1 + a*s)*y + b*y**3``. The period doubles.
    * neimark-sacker: ``abs(z) -> abs(z)*(1 + a*s + b*abs(z)**2)``. A closed curve appears around the point.

    For maps, the first three are ``y -> y + ...``. If what appears attracts, it is .supercritical: it starts small and grows. If not, the system jumps far away
    as soon as the point loses its stability.

    Examples
    --------
    >>> branch = follow_fixed_points(lambda r, x: r*x - x**3, 0, (-1, 1))
    >>> branch.bifurcations
    [<supercritical pitchfork at 0, x = 0>]
    >>> branch.bifurcations[0].coefficients
    (Num('1'), Num('-1'))
    """

    def __init__(self, kind, parameter, x, coefficients, frequency=None):
        self.kind, self.parameter, self.x, self.coefficients, self.frequency = kind, parameter, x, coefficients, frequency

    @property
    def supercritical(self):
        """Does what appears attract? None for a fold or a transcritical bifurcation, or if it can't be told."""
        b = self.coefficients[1]
        if self.kind in ("fold", "transcritical") or b is None or abs(b) < Num("1e-12"):
            return None
        return b > 0 if self.kind == "flip" else b < 0

    def __repr__(self):
        kind = {True: "supercritical ", False: "subcritical ", None: ""}[self.supercritical]
        return f"<{kind}{self.kind} at {_place_text(self.parameter)}, x = {_place_text(self.x)}>"


class FixedPointBranch:
    """How a fixed point moves when a parameter changes, as follow_fixed_points gives it.

    Parameters
    ----------
    parameters : list of Num
        The values of the parameter, one after the other. They can turn around at a fold.
    points : list of Num or Vector
        The fixed point for each, to about 12 digits.
    stable : list of bool
        Is it stable there?
    bifurcations : list of Bifurcation
        Where something changes, with all digits.

    See Also
    --------
    follow_fixed_points : Makes it.

    Examples
    --------
    >>> branch = follow_fixed_points(lambda r, x: r + x**2, -1, (-1, 1))
    >>> branch
    <branch of fixed points with 1 bifurcation>
    >>> [stable for stable, line in branch.pieces()]
    [True, False]
    """

    def __init__(self, parameters, points, stable, bifurcations):
        self.parameters, self.points, self.stable, self.bifurcations = parameters, points, stable, bifurcations

    def pieces(self, coordinate=0):
        """The curve for a plot, cut where the stability changes: a list of (stable, places), where a place is (parameter, x). With several
        unknowns, coordinate is the number of the one to use."""
        out = []
        for r, x, stable in zip(self.parameters, self.points, self.stable):
            place = Vector(r, x[coordinate] if isinstance(x, Vector) else x)
            if not out or out[-1][0] != stable:
                if out:
                    out[-1][1].append(place)
                out.append((stable, []))
            out[-1][1].append(place)
        return out

    def __repr__(self):
        n = len(self.bifurcations)
        return f"<branch of fixed points with {n or 'no'} bifurcation{'s' * (n != 1)}>"


# ---------------------------------------------------------------------------
# Following the curve
#
# The fixed points for all values of the parameter are a curve in (r, x). It is followed by going along its tangent and back to it with
# Newton's method, so it doesn't matter if it turns around. Some numbers change their sign at a bifurcation:
#     the determinant of J              an eigenvalue is 0: fold, transcritical or pitchfork
#     the product of all v + w          for pairs of eigenvalues: two of them are +- i omega
# and for maps the same with J - 1, J + 1 and v w - 1.
# ---------------------------------------------------------------------------

def _float_eigenvalues(J):
    if len(J) == 1:
        return [complex(J[0][0])]
    if len(J) == 2:
        (a, b), (c, d) = J
        root = _croot(((a - d) / 2) ** 2 + b * c)
        return [(a + d) / 2 + root, (a + d) / 2 - root]
    return [complex(float(Num(v).real), float(Num(v).imag)) for v in eigenvalues(Matrix(J, fast=True))]


class _Family:
    """Equations with a parameter, f(r, x, ...) = 0 or = x."""

    def __init__(self, f, is_map):
        if not _is_function(f):
            raise TypeError("f must be a function")
        self.n, self.is_map = _arity(f) - 1, is_map
        n = self.n
        self.trees = _outputs(f, n + 1)
        if n < 1 or self.trees is None or len(self.trees) != n:
            raise ValueError("f must take the parameter first and then the unknowns, and return as many formulas as there are unknowns, like "
                             "lambda r, x: r*x - x**3")
        self.bends = _Bends(self.trees, n + 1)
        self.names = _var_names(f)
        try:
            self.fast = _float_function(self.trees, n + 1)
            self.fast_slopes = _float_function([t for row in self.bends.first for t in row], n + 1)
        except _NoCode:
            raise ValueError("f has a function that this can't work with, or complex numbers") from None

    # floats

    def off(self, u):
        v = self.fast(*u)
        return [a - b for a, b in zip(v, u[1:])] if self.is_map else list(v)

    def slopes(self, u):
        """(slopes by the parameter, the matrix J for x)"""
        s, m = self.fast_slopes(*u), self.n + 1
        return [s[i * m] for i in range(self.n)], [list(s[i * m + 1:(i + 1) * m]) for i in range(self.n)]

    def tangent(self, u, before):
        """The unit direction of the curve that points the same way as before."""
        first, J = self.slopes(u)
        rows = [[a] + [v - (self.is_map and i == j) for j, v in enumerate(row)] for i, (a, row) in enumerate(zip(first, J))]
        way = _solved(rows + [before], [0.0] * self.n + [1.0])
        if way is None:
            return before
        size = sum(v * v for v in way) ** 0.5
        return [v / size for v in way]

    def corrected(self, u, way):
        """Back to the curve, at a right angle to way. None if that fails."""
        start = list(u)
        for _ in range(12):
            first, J = self.slopes(u)
            rows = [[a] + [v - (self.is_map and i == j) for j, v in enumerate(row)] for i, (a, row) in enumerate(zip(first, J))]
            side = sum((a - b) * w for a, b, w in zip(u, start, way))
            step = _solved(rows + [way], self.off(u) + [side])
            if step is None:
                return None
            u = [a - d for a, d in zip(u, step)]
            if max(map(abs, step)) <= 1e-13 * max(1.0, max(map(abs, u))):
                return u
        return u if max(map(abs, step)) <= 1e-9 * max(1.0, max(map(abs, u))) else None

    def signs(self, u):
        """({kind: number that changes its sign}, stable)"""
        _, J = self.slopes(u)
        values = _float_eigenvalues(J)
        pairs = [(v, w) for i, v in enumerate(values) for w in values[i + 1:]]

        def product(parts):
            out = 1 + 0j
            for p in parts:
                out *= p
            return out.real
        if self.is_map:
            return ({"one": product(v - 1 for v in values), "minus": product(v + 1 for v in values), "turn": product(v * w - 1 for v, w in pairs)},
                    all(abs(v) < 1 for v in values))
        return {"one": product(values), "turn": product(v + w for v, w in pairs)}, all(v.real < 0 for v in values)

    # all digits

    def numbers(self, u):
        memo = {}
        v = [Num(_evaluate(t, u, memo)) for t in self.trees]
        return [a - b for a, b in zip(v, u[1:])] if self.is_map else v

    def exact(self, kind, u, p):
        """The Bifurcation close to u, or None if it's something else."""
        n, first = self.n, Num(1)

        def split(u):
            M = self.bends.matrix(u)
            return [row[0] for row in M], [row[1:] for row in M]

        def shifted(J, v):
            return [[c - (v if i == j else 0) for j, c in enumerate(row)] for i, row in enumerate(J)]
        base = Num(1) if self.is_map else Num(0)
        if kind in ("one", "minus"):
            value = base if kind == "one" else Num(-1)
            _, J = split([Num(v) for v in u])
            q, left = _nulls(shifted(J, value))
            i, j = [max(range(n), key=lambda k: abs(v[k])) for v in (left, q)]
            if kind == "one":                          # do two curves cross there? b is 0 if they do
                def crossing(y):
                    v, b = y[:-1], y[-1]
                    side, J = split(v)
                    J = shifted(J, value)
                    other = [row[:j] + [s] + row[j + 1:] for row, s in zip(J, side)]
                    return [a + (b if k == i else 0) for k, a in enumerate(self.numbers(v))] + [det(Matrix(J)), det(Matrix(other))]
                try:
                    y = _all_digits(crossing, u + [0.0], p)
                    if abs(y[-1]) < Num(10) ** -(p // 2) and _near(y[:-1], u):
                        return self.described("crossing", y[:-1], value, None, p)
                except (_Unsettled, ArithmeticError, ValueError):
                    pass

            def edge(v):
                return self.numbers(v) + [det(Matrix(shifted(split(v)[1], value)))]
            y = _all_digits(edge, u, p)
            return self.described("fold" if kind == "one" else "flip", y, value, None, p) if _near(y, u) else None
        values = _float_eigenvalues(self.slopes(u)[1])
        best = min(((abs(v * w - 1) if self.is_map else abs(v + w), v) for i, v in enumerate(values) for w in values[i + 1:]), key=lambda t: t[0])[1]
        if abs(best.imag) < 1e-6 * max(abs(best), 1e-3):
            return None                                # two real ones, like 2 and -2: nothing happens there
        angle = abs(best.imag) if not self.is_map else float(atan2(Num(abs(best.imag)), Num(best.real)))

        def turning(y):
            v, w = y[:-1], y[-1]
            c = det(Matrix(shifted(split(v)[1], Num(cos(w), sin(w)) if self.is_map else Num(0, w))))
            return self.numbers(v) + [Num(c).real, Num(c).imag]
        y = _all_digits(turning, u + [angle], p)
        if not _near(y[:-1], u) or not y[-1]:
            return None
        w = abs(y[-1])
        old = Num.precision
        try:
            Num.precision = p + 10
            value = Num(cos(w), sin(w)) if self.is_map else Num(0, w)
        finally:
            Num.precision = old
        return self.described("neimark-sacker" if self.is_map else "hopf", y[:-1], value, w, p)

    def described(self, kind, u, value, turn, p):
        n, old, small = self.n, Num.precision, Num(10) ** -(p // 2)
        try:
            Num.precision = p + 10
            M = self.bends.matrix(u)
            side, J = [row[0] for row in M], [row[1:] for row in M]
            fullB, fullC = self.bends.at(u)

            def B(v, w):
                return fullB([Num(0)] + v, [Num(0)] + w)

            def C(v, w, t):
                return fullC([Num(0)] + v, [Num(0)] + w, [Num(0)] + t)
            q, left = _pair_of_vectors(J, value, small)
            big = max(q, key=abs)
            if value.is_real() and big.real < 0:
                q, left = [-v for v in q], [-v for v in left]
            K = [[c - (1 if self.is_map and i == j else 0) for j, c in enumerate(row)] for i, row in enumerate(J)]

            level = kind in ("crossing", "fold")

            def back(right):
                """v with K v = right, up to the direction q, where K has no inverse."""
                if level:
                    rows = [K[i] + [q[i]] for i in range(n)] + [[c.conjugate() for c in left] + [Num(0)]]
                    return list(solve(Matrix(rows), Vector(right + [Num(0)])))[:n]
                return list(solve(Matrix(K), Vector(right)))
            b2 = _paired(left, B(q, q)) / 2
            if kind == "fold":
                a, b = _paired(left, side), b2
                if abs(a) <= small:
                    raise _Unsettled("two curves of fixed points touch there")
            else:
                moved = back([-v for v in side])       # how the fixed point moves with the parameter
                by_r = fullB([Num(1)] + [Num(0)] * n, [Num(0)] + q)
                a = _paired(left, [v + w for v, w in zip(by_r, B(moved, q))])
                if kind == "crossing":
                    kind, b = "transcritical", b2
                    if abs(b2) <= small:
                        half = back([-v / 2 for v in B(q, q)])
                        kind, b = "pitchfork", _paired(left, C(q, q, q)) / 6 + _paired(left, B(q, half))
                elif kind == "flip":
                    half = list(solve(Matrix([[int(i == j) - J[i][j] for j in range(n)] for i in range(n)]), Vector(B(q, q))))
                    a, b = -a, _paired(left, C(q, q, q)) / 6 + _paired(left, B(q, half)) / 2
                else:
                    a = (a / value).real if self.is_map else a.real
                    try:
                        b = (_turning_number(_Here(B, C), u, J, value, small) if self.is_map else _hopf_number(_Here(B, C), u, J, turn, small)).real
                    except ZeroDivisionError:          # a map that is back after 1, 2 or 3 steps
                        b = None
        finally:
            Num.precision = old
        size = max([abs(v) for v in u] + [Num(1)])

        def tidy(v, scale=Num(1)):
            return None if v is None else _round_to(Num(v).real, max(abs(v), scale * small), p)
        x = [tidy(v, size) for v in u[1:]]
        return Bifurcation(kind, tidy(u[0], size), x[0] if n == 1 else Vector(x), (tidy(a), tidy(b)), tidy(turn))


class _Here:
    """Second and third derivatives that are already known, for the functions that ask for them at a place."""

    def __init__(self, B, C):
        self.pair = B, C

    def at(self, x):
        return self.pair


def _near(y, u):
    size = max(1.0, *map(abs, u))
    return all(abs(float(a) - b) < 0.05 * size for a, b in zip(y, u))


def _nulls(rows):
    """Right and left vectors that a matrix with a determinant close to 0 makes smallest."""
    from .resting_points import _null_vector
    n, small = len(rows), Num(10) ** -Num.precision
    return _null_vector(rows, small), _null_vector([[rows[i][j] for i in range(n)] for j in range(n)], small)


def follow_fixed_points(f, start, parameter, is_map=False, steps=400):
    """Follow a fixed point while a number in the equations changes, and find all bifurcations on the way.

    Parameters
    ----------
    f : function
        It takes the parameter first and then the unknowns, and returns the speeds ``x'``, or for a map the next values. It must be made of formulas.
    start : number, list or Vector
        A guess for the fixed point at the first value of the parameter.
    parameter : (number, number)
        From where to where the parameter goes. It can go down.
    is_map : bool, optional
        Is it a map ``x -> f(r, x)`` instead of ``x' = f(r, x)``?
    steps : int, optional
        About how many steps to take from one end to the other. More finds bifurcations that are close together.

    Returns
    -------
    FixedPointBranch
        With .bifurcations, .parameters, .points, .stable and .pieces() for a plot.

    Raises
    ------
    ArithmeticError
        If there is no fixed point close to the start.
    ValueError
        If f isn't made of formulas, or the numbers of unknowns don't fit.

    See Also
    --------
    Bifurcation : The kinds, and what their numbers mean.
    DynamicalSystem.fixed_points, IteratedMap.fixed_points : All of them, for one value of the parameter.
    Plot.bifurcation : A picture of where a map ends up.

    Notes
    -----
    It goes around folds, where the parameter turns back, and ends when the parameter leaves the range. At a pitchfork or a transcritical bifurcation
    it goes straight on. To see the other branch, start on it.

    Examples
    --------
    The logistic map loses its fixed point 0 at r = 1, and the other one doubles its period at r = 3:

    >>> logistic = lambda r, x: r*x*(1 - x)
    >>> follow_fixed_points(logistic, 0, (0, 2), is_map=True).bifurcations
    [<transcritical at 1, x = 0>]
    >>> follow_fixed_points(logistic, "0.5", (2, 4), is_map=True).bifurcations
    [<supercritical flip at 3, x = 0.666667>]

    A chemical reaction starts to swing at b = 2:

    >>> brusselator = lambda b, x, y: [1 + x**2*y - (b + 1)*x, b*x - x**2*y]
    >>> hopf, = follow_fixed_points(brusselator, [1, 1], (1, 3)).bifurcations
    >>> hopf, hopf.frequency, hopf.coefficients[0]
    (<supercritical hopf at 2, x = (1, 2)>, Num('1'), Num('0.5'))
    """
    F = _Family(f, is_map)
    x = [float(Num(v).real) for v in (start if isinstance(start, (list, tuple, Vector)) else [start])]
    if len(x) != F.n:
        raise ValueError(f"start needs {F.n} number{'s' * (F.n > 1)}, one for each unknown")
    a, b = [float(Num(v).real) for v in parameter]
    if a == b:
        raise ValueError("the range of the parameter is empty")
    try:
        u = F.corrected([a] + x, [1.0] + [0.0] * F.n)
    except _TROUBLE:
        u = None
    if u is None:
        raise ArithmeticError("there is no fixed point close to the start")
    way = F.tangent(u, [1.0 if b > a else -1.0] + [0.0] * F.n)
    most = abs(b - a) / steps
    h, low, high = most, min(a, b), max(a, b)
    line, tests = [u], [F.signs(u)]
    found, p = [], Num.precision
    while len(line) < 10 * steps:
        try:
            new = F.corrected([v + h * w for v, w in zip(u, way)], way)
            turned = F.tangent(new, way) if new is not None else None
            if new is None or sum(v * w for v, w in zip(turned, way)) < 0.98 and h > most / 1000 or \
                    max(abs(v - w) for v, w in zip(new, u)) > 3 * h:
                if h < most / 10**6:
                    break
                h /= 2
                continue
            test = F.signs(new)
        except _TROUBLE:
            if h < most / 10**6:
                break
            h /= 2
            continue
        for kind, after in test[0].items():
            before = tests[-1][0][kind]
            if before * after < 0 or not after and before:
                t = before / (before - after)
                near = [v + t * (w - v) for v, w in zip(u, new)]
                try:
                    place = F.exact(kind, near, p)
                except (_Unsettled, ArithmeticError, ValueError):
                    continue
                if place is not None and low - most <= place.parameter <= high + most and \
                        not any(o.kind == place.kind and abs(o.parameter - place.parameter) < Num("1e-9") for o in found[-2:]):
                    found.append(place)
        if not low <= new[0] <= high:                  # stop exactly at the end
            end = low if new[0] < low else high
            t = (end - u[0]) / (new[0] - u[0])
            last = F.corrected([end] + [v + t * (w - v) for v, w in zip(u[1:], new[1:])], [1.0] + [0.0] * F.n)
            if last is not None:
                line.append(last)
                tests.append(F.signs(last))
            break
        u, way = new, turned
        line.append(u)
        tests.append(test)
        if max(map(abs, u)) > 1e9:
            break
        h = min(2 * h, most * max(1.0, max(map(abs, u[1:])) / max(abs(b - a), 1e-9)))
        if len(line) > 10 and max(abs(v - w) for v, w in zip(u, line[0])) < h / 2:
            break                                      # a closed curve
    found = [c for c in found if Num(low) <= c.parameter <= Num(high)]
    return FixedPointBranch([_from_floats(u[0], 12) for u in line],
                            [_from_floats(u[1], 12) if F.n == 1 else Vector([_from_floats(v, 12) for v in u[1:]]) for u in line],
                            [t[1] for t in tests], found)
