"""Going downhill step by step, in several ways, so that one can watch and compare them."""

from ..calculus.float_code import _outputs, _slopes_of
from ..core.compiled import _compiled
from ..core.expressions import _arity, _Formula
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.randomness import Random
from ..core.vector import _is_function, Vector

__all__ = ["descend", "DescentPath", "global_minimum"]

_METHODS = ("gradient", "momentum", "nesterov", "adam", "conjugate", "bfgs", "newton", "nelder-mead")


class DescentPath:
    """The way that descend went.

    Parameters
    ----------
    points : list of Vector
        All places, the start first.
    values : list of Num
        The value of the function at each.
    converged : bool
        Did it stop because it had arrived?
    method : str
        How it went.

    See Also
    --------
    descend : Makes it.

    Notes
    -----
    points can go right into a plot: ``plot.points(path.points, line=True)``.

    Examples
    --------
    >>> path = descend(lambda x, y: x**2 + 10*y**2, [10, 1], method="newton")
    >>> path
    <newton: value 0 after 1 step>
    >>> path.points
    [Vector(10, 1), Vector(0, 0)]
    """

    def __init__(self, points, values, converged, method):
        self.points, self.values, self.converged, self.method = points, values, converged, method

    @property
    def x(self):
        """The last place."""
        return self.points[-1]

    @property
    def value(self):
        """The value of the function there."""
        return self.values[-1]

    @property
    def steps(self):
        """How many steps it took."""
        return len(self.points) - 1

    def __repr__(self):
        return f"<{self.method}: value {self.value:.6} after {self.steps} step{'s' * (self.steps != 1)}{'' if self.converged else ', not there yet'}>"


def _dot(a, b):
    return sum((u * v for u, v in zip(a, b)), Num(0))


def descend(f, start, method="bfgs", step=None, steps=1000, precision=8):
    """Go downhill from a place, step by step, and remember the way.

    Parameters
    ----------
    f : function
        A function of one or more variables. All methods but "nelder-mead" need it to be one formula.
    start : number, list or Vector
        Where to begin.
    method : str, optional
        * "gradient" goes straight down the slope.
        * "momentum" is like a heavy ball, and "nesterov" looks ahead before it steers.
        * "adam" has its own step size for each variable, as is usual for neural networks.
        * "conjugate" and "bfgs" remember the way so far to learn the shape of the valley.
        * "newton" uses the second derivatives.
        * "nelder-mead" moves a triangle (or what that is in more dimensions) and needs no slopes.
    step : number, optional
        How far to go, as a factor for the slope. Without it, "gradient", "conjugate", "bfgs" and "newton" look for a good one each time.
        The next three take 0.01, and "nelder-mead" uses it as the size of the first triangle.
    steps : int, optional
        It gives up after so many.
    precision : int, optional
        It stops when all slopes are below ``10**-precision``, or the triangle is that small.

    Returns
    -------
    DescentPath
        With .points, .values, .x, .value, .steps and .converged.

    Raises
    ------
    ValueError
        If there is no such method, f isn't a formula, or f has no value at the start.

    See Also
    --------
    minimize : Finds the lowest point to all digits.
    global_minimum : Looks at a whole box.
    conjugate_gradient : For large systems of linear equations.

    Notes
    -----
    This is for seeing how the methods differ. If you only want the answer, use minimize.

    Examples
    --------
    Rosenbrock's banana valley is steep on both sides and almost level along the bottom:

    >>> def banana(x, y):
    ...     return (1 - x)**2 + 100*(y - x**2)**2
    >>> for method in ("gradient", "bfgs", "newton"):
    ...     path = descend(banana, [-1, 1], method)
    ...     print(method, path.steps, path.converged)
    gradient 1000 False
    bfgs 38 True
    newton 20 True
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(map(repr, _METHODS))}")
    if not _is_function(f):
        raise TypeError("f must be a function")
    x = [Num(v) for v in start] if isinstance(start, (list, tuple, Vector)) else [Num(start)]
    n = len(x)
    if _arity(f) not in (0, n):
        raise ValueError(f"f has {_arity(f)} variables, but start has {n} numbers")
    steps, goal = _whole_number(steps, "steps"), Num(10) ** -_whole_number(precision, "precision")
    h = None if step is None else Num(step)
    if h is not None and not h > 0:
        raise ValueError("step must be above 0")
    old = Num.precision
    try:
        Num.precision = max(2 * precision, 20)
        value = _compiled(f, n)

        def at(x):
            try:
                v = Num(value(*x))
                return v if v.is_real() else None
            except (ArithmeticError, ValueError):
                return None
        if at(x) is None:
            raise ValueError(f"f has no real value at {Vector(x)}")
        if method == "nelder-mead":
            points, converged = _triangles(at, x, h or max([abs(v) for v in x] + [Num(1)]) / 10, steps, goal)
        else:
            trees = _outputs(f, n)
            if trees is None or len(trees) != 1:
                raise ValueError('f must be one formula, without if statements. "nelder-mead" also takes others')
            names = [f"x{k}" for k in range(n)]
            first = _slopes_of(trees, n)[0]
            slopes = [_compiled(_Formula(t, names), n) for t in first]
            bends = [[_compiled(_Formula(t, names), n) for t in row] for row in _slopes_of(first, n)] if method == "newton" else None

            def slope(x):
                return [Num(s(*x)).real for s in slopes]
            if method in ("momentum", "nesterov", "adam"):
                points, converged = _heavy(slope, x, method, h or Num("0.01"), steps, goal)
            else:
                points, converged = _along_lines(at, slope, bends, x, method, h, steps, goal)
        values = [at(x) for x in points]
    finally:
        Num.precision = old
    return DescentPath([Vector([v + 0 for v in x]) for x in points], [v if v is None else v + 0 for v in values], converged, method)


def _heavy(slope, x, method, h, steps, goal):
    points, n = [x], len(x)
    speed, spread = [Num(0)] * n, [Num(0)] * n
    a, b, small = Num("0.9"), Num("0.999"), Num("1e-8")
    for k in range(1, steps + 1):
        try:
            g = slope([p + a * v for p, v in zip(x, speed)] if method == "nesterov" else x)
            if max(map(abs, slope(x))) <= goal:
                return points, True
        except (ArithmeticError, ValueError):
            break
        if method == "adam":
            speed = [a * v + (1 - a) * s for v, s in zip(speed, g)]
            spread = [b * v + (1 - b) * s * s for v, s in zip(spread, g)]
            x = [p - h * v / (1 - a ** k) / ((w / (1 - b ** k)).sqrt() + small) for p, v, w in zip(x, speed, spread)]
        else:
            speed = [a * v - h * s for v, s in zip(speed, g)]
            x = [p + v for p, v in zip(x, speed)]
        if max(map(abs, x)) > Num(10) ** 30:           # it flew away
            break
        points.append(x)
    return points, False


def _along_lines(at, slope, bends, x, method, h, steps, goal):
    points, n = [x], len(x)
    fx, g = at(x), slope(x)
    way = H = None
    last, length = None, None
    for _ in range(steps):
        if max(map(abs, g)) <= goal:
            return points, True
        if method == "newton":
            way, shift = None, Num(0)
            B = [[Num(b(*x)).real for b in row] for row in bends]
            big = max(abs(v) for row in B for v in row) or Num(1)
            while way is None:                         # more and more of a bowl, until the way goes down
                try:
                    d = list(solve(Matrix([[v + (shift if i == j else 0) for j, v in enumerate(row)] for i, row in enumerate(B)]),
                                   Vector([-v for v in g])))
                    if _dot(d, g) < 0:
                        way = d
                except ZeroDivisionError:
                    pass
                shift = shift * 4 if shift else big / 1000
        elif method == "bfgs":
            H = H or [[Num(int(i == j)) for j in range(n)] for i in range(n)]
            way = [-_dot(row, g) for row in H]
        elif method == "conjugate" and way is not None:
            turn = max(_dot(g, [a - b for a, b in zip(g, last)]) / _dot(last, last), Num(0))
            way = [turn * w - s for w, s in zip(way, g)]
        else:
            way = [-s for s in g]
        fall = _dot(way, g)
        if fall >= 0:
            way, H, fall = [-s for s in g], None, -_dot(g, g)
        if h is not None:
            t = h
        else:
            t = Num(1) if method in ("newton", "bfgs") and length is not None or method == "newton" else \
                2 * length if length is not None else 1 / max(Num(1), max(map(abs, g)))
            t = _good_step(at, slope, x, fx, way, fall, t, exact=method == "conjugate")
            if t is None:
                return points, max(map(abs, g)) <= goal.sqrt()
        new = [a + t * w for a, w in zip(x, way)]
        value = at(new)
        if value is None or max(map(abs, new)) > Num(10) ** 30:
            break
        last, g = g, slope(new)
        length = t
        if method == "bfgs" and H is not None:
            s, y = [a - b for a, b in zip(new, x)], [a - b for a, b in zip(g, last)]
            sy = _dot(s, y)
            if sy > 0:
                if len(points) == 1:                   # the first guess gets the right size
                    c = sy / _dot(y, y)
                    H = [[c * v for v in row] for row in H]
                Hy = [_dot(row, y) for row in H]
                more = (1 + _dot(y, Hy) / sy) / sy
                H = [[H[i][j] + more * s[i] * s[j] - (Hy[i] * s[j] + s[i] * Hy[j]) / sy for j in range(n)] for i in range(n)]
        x, fx = new, value
        points.append(x)
    return points, max(map(abs, g)) <= goal


def _good_step(at, slope, x, fx, way, fall, t, exact):
    """How far to go: enough lower, and no longer steep (Wolfe's conditions)."""
    low, high = Num(0), None
    flat = Num("0.1") if exact else Num("0.9")
    found = None
    for _ in range(80):
        new = [a + t * w for a, w in zip(x, way)]
        value = at(new)
        if value is None or value > fx + Num("1e-4") * t * fall:
            high = t
        else:
            found = t
            rest = _dot(slope(new), way)
            if rest < flat * fall:
                low = t
            elif exact and rest > -flat * fall:
                high = t
            else:
                return t
        t = (low + high) / 2 if high is not None else 2 * t
    return found


def _triangles(at, x, size, steps, goal):
    n = len(x)
    corners = [(at(x), x)]
    for i in range(n):
        new = list(x)
        new[i] = new[i] + size
        corners.append((at(new), new))

    def key(corner):
        return corner[0] is None, corner[0] if corner[0] is not None else 0
    points = [x]
    for _ in range(steps):
        corners.sort(key=key)
        best = corners[0]
        points += [best[1]] if best[1] is not points[-1] else []
        if max(abs(a - b) for _, c in corners[1:] for a, b in zip(c, best[1])) <= goal:
            return points, True
        middle = [sum((c[i] for _, c in corners[:-1]), Num(0)) / n for i in range(n)]

        def out(t):
            new = [m + t * (m - w) for m, w in zip(middle, corners[-1][1])]
            return at(new), new
        new = out(Num(1))
        if key(new) < key(best):
            further = out(Num(2))
            corners[-1] = min(new, further, key=key)
        elif key(new) < key(corners[-2]):
            corners[-1] = new
        else:
            new = out(Num("0.5")) if key(new) < key(corners[-1]) else out(Num("-0.5"))
            if key(new) < key(corners[-1]):
                corners[-1] = new
            else:
                for k in range(1, n + 1):
                    c = [(a + b) / 2 for a, b in zip(corners[k][1], best[1])]
                    corners[k] = at(c), c
    return points, False


def global_minimum(f, *ranges, seed=None, precision=None):
    """Look for the lowest point of all in a box, for functions with many dips.

    Parameters
    ----------
    f : function
        A function of one or more variables.
    *ranges : (number, number)
        The box: the ends for each variable.
    seed : int, optional
        The same seed gives the same way.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    Extremum
        x, a Num or a Vector, and value, which is f(x).

    Raises
    ------
    ValueError
        If the ranges don't fit f, or f has no real values there.

    See Also
    --------
    minimize : The closest dip.
    proven_minimum : With proof, for one variable.
    critical_points : All dips, tops and saddles.

    Notes
    -----
    Many points spread in the box and learn from each other (differential evolution). Then minimize goes down from the best one. It
    usually finds the lowest point, but there is no proof. If that is at the edge, or f isn't smooth there, only about 10 digits are right.

    Examples
    --------
    Rastrigin's function has a dip near every pair of whole numbers:

    >>> def bumpy(x, y):
    ...     return 20 + x**2 + y**2 - 10*cos(2*pi()*x) - 10*cos(2*pi()*y)
    >>> minimize(bumpy, [3, 2]).value > 12
    True
    >>> global_minimum(bumpy, (-5, 4), (-5, 4), seed=1)
    Extremum(x=Vector(0, 0), value=0)
    """
    from ..calculus.float_code import _float_function, _NoCode, _TROUBLE
    from ..calculus.optimization import Extremum, minimize
    n = len(ranges)
    if not n or _arity(f) not in (0, n):
        raise ValueError(f"f has {_arity(f)} variables, so global_minimum needs as many pairs like (-1, 1)")
    box = [tuple(float(Num(v).real) for v in r) for r in ranges]
    if any(not a < b for a, b in box):
        raise ValueError("each range needs a lower and a higher number")
    trees = _outputs(f, n)
    try:
        fast = _float_function(trees, n) if trees is not None and len(trees) == 1 else None
    except _NoCode:
        fast = None

    def value(x):
        try:
            v = fast(*x)[0] if fast else float(Num(f(*map(Num, x))))
            return v if v == v else float("inf")
        except (*_TROUBLE, TypeError):
            return float("inf")
    rng = Random(seed)
    many = min(15 * n + 10, 200)
    crowd = [[a + (b - a) * rng.random() for a, b in box] for _ in range(many)]
    heights = [value(x) for x in crowd]
    for _ in range(400 if fast else 60):
        best = min(range(many), key=heights.__getitem__)
        for i in range(many):
            a, b, c = rng.sample(crowd, 3)
            base = crowd[best] if rng.random() < 0.1 else a
            much, sure = 0.4 + 0.5 * rng.random(), rng.randrange(n)
            new = [u + much * (v - w) if j == sure or rng.random() < 0.8 else old for j, (u, v, w, old) in enumerate(zip(base, b, c, crowd[i]))]
            new = [v if low <= v <= high else low + (high - low) * rng.random() for v, (low, high) in zip(new, box)]
            height = value(new)
            if height <= heights[i]:
                crowd[i], heights[i] = new, height
        if max(heights) - min(heights) <= 1e-13 * max(1.0, abs(min(heights))):
            break
    height, x = min(zip(heights, crowd))
    if height == float("inf"):
        raise ValueError("f has no real values in this box")
    try:
        if n == 1:
            width = (box[0][1] - box[0][0]) / 1000
            low, high = max(box[0][0], x[0] - width), min(box[0][1], x[0] + width)
            found = minimize(f, (low, high), precision)
        else:
            found = minimize(f, x, precision)
        inside = all(a <= float(v) <= b for v, (a, b) in zip(found.x if n > 1 else [found.x], box))
        if inside and float(found.value) <= height + 1e-9 * max(1.0, abs(height)):
            return found
    except (ArithmeticError, ValueError):
        pass
    for i, ends in enumerate(box):                     # exactly at the edge?
        for v in ends:
            moved = x[:i] + [v] + x[i + 1:]
            if abs(x[i] - v) <= 1e-8 * (ends[1] - ends[0]) and value(moved) <= height:
                x, height = moved, value(moved)
    place = [Num(f"{v:.10g}") for v in x]
    place = [min(max(v, Num(a)), Num(b)) for v, (a, b) in zip(place, box)]
    return Extremum(Vector(place) if n > 1 else place[0], Num(f(*place)))
