"""Equations with a small number in them: roots, differential equations and slow changes of vibrations."""

from ..calculus.integrals import integral
from ..calculus.roots import polyroots
from ..core.expressions import _diff, _evaluate, _Formula, _K, _put, _simplify, _text, _trace, Expr
from ..core.functions import atan2, cos, exp, sin, sqrt
from ..core.num import Num
from ..core.polynomial import _Q
from ..core.precision import _round_to, _whole_number
from ..core.state import LIBRARY
from ..core.vector import _is_function, Vector
from ..differential_equations.ode import solve_ode
from .expansions import _At, _count, _short, _tree, AsymptoticSeries
from .growth_series import _0, _depends, _expand, _More, _ONE, _Sum, _TooHard, _Work

__all__ = ["perturbed_roots", "perturbed_ode", "PerturbedSolution", "lindstedt_series", "LindstedtSeries", "multiple_scales", "SlowVibration"]


# ---------------------------------------------------------------------------
# Roots
#
# A root begins like c*eps**g. Put into a[0] + a[1]*x + a[2]*x**2 + ..., the largest terms must cancel, so at least two are equally
# large. This gives the possible g (they are the slopes of Newton's polygon), and then a polynomial for c. After that x = c*eps**g + y, and y
# is found in the same way, where only larger g count.
# ---------------------------------------------------------------------------

def _coefficients_in(t, k, memo):
    """{power: formula} for a formula that is a polynomial in the variable number k, or a ValueError."""
    def depends(t):
        if id(t) not in memo:
            memo[id(t)] = t, t.op == "x" and t.args[0] == k or any(depends(a) for a in t.args if isinstance(a, Expr))
        return memo[id(t)][1]

    def times(a, b):
        out = {}
        for i, v in a.items():
            for j, w in b.items():
                out[i + j] = out[i + j] + v * w if i + j in out else v * w
        return out

    def read(t):
        if not depends(t):
            return {0: t}
        if t.op == "x":
            return {1: _K(1)}
        if t.op == "neg":
            return {i: -v for i, v in read(t.args[0]).items()}
        if t.op in "+-":
            out = read(t.args[0])
            for i, v in read(t.args[1]).items():
                v = v if t.op == "+" else -v
                out[i] = out[i] + v if i in out else v
            return out
        if t.op == "*":
            return times(read(t.args[0]), read(t.args[1]))
        if t.op == "/" and not depends(t.args[1]):
            return {i: v / t.args[1] for i, v in read(t.args[0]).items()}
        if t.op == "**" and t.args[1].op == "c" and t.args[1].args[0].is_integer() and 0 <= t.args[1].args[0] <= 60:
            out, base = {0: _K(1)}, read(t.args[0])
            for _ in range(int(t.args[1].args[0])):
                out = times(out, base)
            return out
        raise ValueError("the equation must be a polynomial in x")
    return read(t)


def _clusters(c):
    """[(root, how often)] of the polynomial with these coefficients, the lowest power first."""
    out = []
    for z in polyroots(c[::-1]):
        for group in out:
            if abs(group[0] - z) <= Num("1e-8") * abs(z):
                group.append(z)
                break
        else:
            out.append([z])
    found = []
    for group in out:
        m, z = len(group), sum(group, Num(0)) / len(group)
        if m > 1:                                             # a simple root of the (m - 1)th derivative
            slopes = list(c)
            for _ in range(m - 1):
                slopes = [k * v for k, v in enumerate(slopes)][1:]
            for _ in range(8):
                value = slope = Num(0)
                for v in reversed(slopes):
                    value, slope = value * z + v, slope * z + value
                z = z - value / slope
        least = abs(z) * Num(10) ** (12 - Num.precision)
        found.append((Num(*[p if abs(p) > least else 0 for p in (z.real, z.imag)]), m))
    return found


def _branches(work, a, above, steps, count=None):
    """The roots of the polynomial with the sums a[0], a[1], ... for coefficients that are smaller than eps**above, each as
    ([(power, number)], power of the first term that is left out or None). There should be ``count`` of them."""
    if count == 1 and not a[0].terms and a[0].cut is not None and a[1].terms:
        g = a[0].cut[1][0] - a[1].terms[0][1][0]              # a simple root, and nothing more is known about the next term
        if not above < g:
            raise _More
        return [([], g)]
    points = []
    for k, s in enumerate(a):
        if s.terms:
            (S, key, _) = s.terms[0]
            if S or key[1] or key[2]:
                raise _TooHard("the coefficients must be made of powers of eps")
            points.append((k, key[0]))
        elif s.cut is not None:
            raise _More
    out = [([], None)] * points[0][0]                         # roots that are exactly 0
    i = 0
    while i < len(points) - 1:
        k, p = points[i]
        slopes = [((p - q) / (j - k), j, n) for n, (j, q) in enumerate(points) if n > i]
        g = max((s[0] for s in slopes), key=lambda q: q.num())
        end = max(n for s, _, n in slopes if s == g)
        if above is not None and not above < g:
            break
        side = [Num(0)] * (points[end][0] - k + 1)
        for j, q in points[i:end + 1]:
            if p - q == g * (j - k):
                side[j - k] = a[j].terms[0][2]
        for c, m in _clusters(side):
            step = work.term(c, (g, _0, _0))
            shifted, binomial = [], LIBRARY["binomial"]
            powers = [work.number(Num(1))]
            while len(powers) < len(a):
                powers.append(work.multiply(powers[-1], step))
            for j in range(len(a)):
                total = _Sum([])
                for n in range(j, len(a)):
                    total = work.add(total, work.scale(work.multiply(a[n], powers[n - j]), Num(binomial(n, j))))
                shifted.append(total)
            rest = [([], g)] * m if steps == 1 else _branches(work, shifted, g, steps - 1, m)
            for terms, cut in rest[:m]:
                out.append(([(g, c)] + terms, cut))
        i = end
    return out


def perturbed_roots(f, terms=4):
    """The roots of a polynomial with a small number in it, as series in that number.

    Parameters
    ----------
    f : function
        A formula f(x, eps) that is a polynomial in x. The roots of f(x, eps) = 0 are wanted for eps close to 0, from above.
    terms : int, optional
        How many terms you want of each.

    Returns
    -------
    list of AsymptoticSeries
        One for each root, the largest first. Double ones come twice.

    Raises
    ------
    ValueError
        If f isn't a polynomial in x, or its coefficients aren't made of powers of eps.

    See Also
    --------
    polyroots : The roots for one eps.
    perturbation_series : The same for eigenvalues of matrices.
    asymptotic_series : For formulas.

    Notes
    -----
    Roots can go to infinity, if the highest power has a factor eps, and there can be powers like sqrt(eps), where two roots come together
    at eps = 0. Newton's polygon finds which powers there are.

    Examples
    --------
    >>> perturbed_roots(lambda x, eps: x**2 + eps*x - 1, terms=3)
    [-1 - eps/2 - eps**2/8 + O(eps**4), 1 - eps/2 + eps**2/8 + O(eps**4)]

    One of these goes to infinity:

    >>> perturbed_roots(lambda x, eps: eps*x**2 + x - 1, terms=3)
    [-1/eps - 1 + eps + O(eps**2), 1 - eps + 2*eps**2 + O(eps**3)]

    A double root that splits:

    >>> perturbed_roots(lambda x, eps: (x - 1)**2 - eps*x, terms=3)
    [1 - sqrt(eps) + eps/2 + O(eps**(3/2)), 1 + sqrt(eps) + eps/2 + O(eps**(3/2))]
    """
    terms = _count(terms)
    tree, var = _tree(f, 2)
    parts = _coefficients_in(tree, 0, {})
    top = max(parts)
    place, known = _At(Num(0), Num(1), var[1]), {}

    def roots(work):
        """All of them as sums, always in the same order."""
        key = work.most, Num.precision
        if key not in known:
            x = [None, place.sum(work)]
            a = [_expand(work, parts[k], x, {}, {}) if k in parts else _Sum([]) for k in range(top + 1)]
            while a and not a[-1].terms:
                if a[-1].cut is not None:
                    raise _More
                a.pop()
            if len(a) < 2:
                raise ValueError("there is no x in this equation")
            found = _branches(work, a, None, work.most)
            sums = [_Sum([((), (g, _0, _0), c) for g, c in one], None if cut is None else ((), (cut, _0, _0))) for one, cut in found]
            sums.sort(key=lambda s: [(t[1][0].num(), round(t[2].real, 12), round(t[2].imag, 12)) for t in s.terms[:4]])
            known[key] = sums
        return known[key]
    Num.precision += 40
    try:
        count = len(roots(_Work(terms + 1)))
    except _TooHard as problem:
        raise ValueError(str(problem)) from None
    except _More:
        count = top
    finally:
        Num.precision -= 40

    def one(k):
        return AsymptoticSeries(lambda work: roots(_Work(min(work.most, 25)))[k], place, terms)
    return [one(k) for k in range(count)]


# ---------------------------------------------------------------------------
# Differential equations
# ---------------------------------------------------------------------------

class _System:
    """A function with a given list of variables that returns a Vector of formulas."""

    def __init__(self, trees, names):
        self._trees, self._names = trees, names

    def __call__(self, *x):
        memo = {}
        x = [v if isinstance(v, Expr) or not isinstance(v, (int, float)) else Num(v) for v in x]
        values = [_evaluate(t, x, memo) for t in self._trees]
        return Vector(values) if len(values) > 1 else values[0]


class PerturbedSolution:
    """The solution of a differential equation as a series in a small number, as perturbed_ode finds it.

    See Also
    --------
    perturbed_ode : How to get one.

    Notes
    -----
    ``s(t, eps)`` adds up the terms. ``s.parts`` is the list y0, y1, ... of functions of t with y = y0 + eps*y1 + eps**2*y2 + ... They are
    formulas if there are any.

    Examples
    --------
    >>> s = perturbed_ode(lambda t, y, eps: -y + eps*y**2, 0, 1, order=1)
    >>> s.parts
    [lambda t: exp(-t), lambda t: exp(-t) - exp(-2*t)]
    >>> round(s(1, 0.01), 5), round(1/(0.01 + 0.99*exp(1)), 5)         # the second one is exact
    (Num('0.3702'), Num('0.37022'))
    """

    def __init__(self, parts, names):
        self.parts, self._names = parts, names

    def __call__(self, t, eps):
        eps = Num(eps)
        return sum((part(t) * eps**k for k, part in enumerate(self.parts)), Num(0))

    def __repr__(self):
        if any(getattr(p, "tree", None) is None for p in self.parts):
            return f"<solution as a series in {self._names[-1]} up to the power {len(self.parts) - 1}>"
        out = []
        for k, p in enumerate(self.parts):
            text, level = _text(p.tree, p.vars)
            if text != "0":
                eps = "" if not k else self._names[-1] if k == 1 else f"{self._names[-1]}**{k}"
                out.append(text if not k else eps if text == "1" else f"{eps}*{text if level >= 2 else f'({text})'}")
        return _short(f"{' + '.join(out) or '0'} + O({self._names[-1]}**{len(self.parts)})")


def perturbed_ode(f, t0, initial, order=2, precision=15):
    """Solve a differential equation as a series in a small number.

    Parameters
    ----------
    f : function
        The equation, with the highest derivative on the left, as for solve_ode, but with eps as one more variable at the end: for y'' = -y -
        eps*y**3 it is ``lambda t, y, dy, eps: -y - eps*y**3``.
    t0 : number
        Where the starting values are.
    initial : number or list of number
        The values of y, y' and so on at t0.
    order : int, optional
        The highest power of eps.
    precision : int, optional
        How many significant digits the terms have, where they have no formulas.

    Returns
    -------
    PerturbedSolution
        The solution y0(t) + eps*y1(t) + ...

    Raises
    ------
    ValueError
        If f isn't a formula, or doesn't fit the number of starting values.

    See Also
    --------
    solve_ode : The solution for one eps.
    lindstedt_series, multiple_scales : For vibrations, over long times.
    boundary_layer_solution : If eps stands in front of the highest derivative.

    Notes
    -----
    y1, y2, ... solve linear equations. For vibrations they often grow with t, though the true solution doesn't. Then the series is only good as
    long as eps*t is small.

    Examples
    --------
    A ball thrown up with a little friction from the air. The terms solve y0'' = -1, y1'' = -y0' and so on:

    >>> perturbed_ode(lambda t, y, v, eps: -1 - eps*v, 0, [0, 1], order=1)
    t - t**2/2 + eps*(t**3/6 - t**2/2) + O(eps**2)
    """
    order = _whole_number(order, "order")
    if not 0 <= order <= 12:
        raise ValueError("order must be from 0 to 12")
    initial = [Num(v) for v in (initial if isinstance(initial, (list, tuple, Vector)) else [initial])]
    s, n = len(initial), order + 1
    if not _is_function(f):
        raise TypeError("f must be a function, like lambda t, y, eps: -y + eps*y**2")
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"f can't be written as one formula: {_trace.why}")
    if len(var) != s + 2:
        raise ValueError(f"f must take t, {s} value{'s' * (s > 1)} (one per starting value) and eps, but it takes {len(var)}")
    # the unknowns are y0, ..., yn, then their first derivatives and so on
    eps = Expr("x", 1 + s * n)
    inside = [Expr("x", 0)]
    for d in range(s):
        total = Expr("x", 1 + d * n)
        for k in range(1, n):
            total = total + eps**k * Expr("x", 1 + d * n + k)
        inside.append(total)
    now, trees, size = _put(tree, inside + [eps], {}), [], 1
    at_zero = [Expr("x", j) for j in range(1 + s * n)] + [_K(0)]
    for k in range(n):
        size *= max(k, 1)
        try:
            trees.append(_simplify(_put(now, at_zero, {}) / size))
        except ZeroDivisionError:
            raise ValueError("the equation has no solution like this at eps = 0. If eps stands at the highest derivative, use "
                             "boundary_layer_solution") from None
        now = _simplify(_diff(now, {}, 1 + s * n)) if k < order else now
    parts = _one_by_one(trees, var[0], Num(t0), initial, n, precision)
    if parts is None:
        names = [var[0]] + [f"y{k}_{d}" for d in range(s) for k in range(n)]
        start = [v if not k else Num(0) for v in initial for k in range(n)]
        solution = solve_ode(_System(trees, names), t0, start, precision=precision)
        parts = [(lambda t, k=k: solution(t)[k] if n > 1 else solution(t)) for k in range(n)]
    return PerturbedSolution(parts, var)


def _one_by_one(trees, name, t0, initial, n, precision):
    """The terms as formulas, each found with those before it. None if there aren't any."""
    s, found = len(initial), []                               # found: the formula and its derivatives, for each term
    for k, tree in enumerate(trees):
        inside = [Expr("x", 0)]
        for d in range(s):
            inside += [found[j][d] if j < k else Expr("x", 1 + d) for j in range(n)]
        now = _simplify(_put(tree, inside, {}))
        try:
            solution = solve_ode(_Formula(now, [name] + [f"y{d}" for d in range(s)]), t0, initial if not k else [0] * s, precision=max(precision, 30))
        except (ArithmeticError, ValueError):
            return None
        f = solution.formula
        if f is None:
            return None
        slopes = [f.tree]
        while len(slopes) < s:
            slopes.append(_simplify(_diff(slopes[-1], {})))
        found.append(slopes)
    return [_Formula(slopes[0], [name]) for slopes in found]


# ---------------------------------------------------------------------------
# Vibrations: x'' + w**2*x + eps*f(x) = 0 with exact fractions
#
# Polynomials in the amplitude a are dicts {power: _Q}, and sums of cosines are dicts {n: polynomial} for cos(n*w*t).
# ---------------------------------------------------------------------------

def _p_add(p, q, c=None):
    out = dict(p)
    for k, v in q.items():
        v = out.get(k, _0) + (v if c is None else v * c)
        if v:
            out[k] = v
        else:
            out.pop(k, None)
    return out


def _p_mul(p, q):
    out = {}
    for i, v in p.items():
        for j, w in q.items():
            out[i + j] = out.get(i + j, _0) + v * w
    return {k: v for k, v in out.items() if v}


def _w_add(x, y, c=None):
    out = dict(x)
    for n, p in y.items():
        p = _p_add(out.get(n, {}), p, c)
        if p:
            out[n] = p
        else:
            out.pop(n, None)
    return out


def _w_mul(x, y):
    """cos(m)*cos(n) = (cos(m + n) + cos(m - n))/2"""
    out, half = {}, _Q(1, 2)
    for m, p in x.items():
        for n, q in y.items():
            r = {k: v * half for k, v in _p_mul(p, q).items()}
            for k in (m + n, abs(m - n)):
                out[k] = _p_add(out.get(k, {}), r)
    return {n: p for n, p in out.items() if p}


def _exact(t, what):
    from ..calculus.power_series import _as_fraction
    return _as_fraction(Num(_evaluate(t, [], {})), what)


def _p_tree(p, a):
    """A polynomial in a as a formula, the lowest power first, as (sign, formula) for each term."""
    out = []
    for k, v in sorted(p.items()):
        power = _K(1) if not k else a if k == 1 else Expr("**", a, _K(k))
        top = power if abs(v.p) == 1 else _K(abs(v.p)) if not k else Expr("*", _K(abs(v.p)), power)
        out.append((1 if v.p > 0 else -1, top if v.q == 1 else Expr("/", top, _K(v.q))))
    return out


def _add_up(signed):
    out = None
    for sign, t in signed:
        if out is None:
            out = t if sign > 0 else Expr("neg", t)
        else:
            out = Expr("+" if sign > 0 else "-", out, t)
    return _K(0) if out is None else out


class LindstedtSeries:
    """A vibration that repeats, with its frequency, as lindstedt_series finds it.

    See Also
    --------
    lindstedt_series : How to get one.

    Notes
    -----
    ``s.frequency(a, eps)`` is the angular frequency for the amplitude a, and ``s.period(a, eps)`` the time for one vibration. ``s(t, a, eps)`` is
    where it is at the time t. It starts at a, with the speed 0. ``s.solution`` is the formula with theta for frequency*t.

    Examples
    --------
    >>> s = lindstedt_series(lambda x: x**3, order=1)
    >>> s.solution
    lambda theta, a, eps: a*cos(theta) - eps*(a**3*cos(theta)/32 - a**3*cos(3*theta)/32)
    >>> round(s(1, 1, 0.01), 5), round(solve_ode(lambda t, x, v: -x - 0.01*x**3, 0, [1, 0])(1), 5)
    (Num('0.53667'), Num('0.53668'))
    """

    def __init__(self, frequency, solution):
        self.frequency, self.solution = frequency, solution

    def period(self, a, eps):
        """The time for one vibration."""
        return 2 * Num.pi() / self.frequency(a, eps)

    def __call__(self, t, a, eps):
        return self.solution(self.frequency(a, eps) * Num(t), a, eps)

    def __repr__(self):
        return f"<vibration with the frequency {_short(self.frequency.text)}>"


def lindstedt_series(f, order=2, omega=1):
    """The frequency of a vibration that isn't quite harmonic, as a series: x'' + omega**2*x + eps*f(x) = 0.

    Parameters
    ----------
    f : function
        A polynomial in x with fractions in it.
    order : int, optional
        The highest power of eps.
    omega : number, optional
        The angular frequency without f. It must be a fraction.

    Returns
    -------
    LindstedtSeries
        The frequency and the solution, as formulas in the amplitude a and eps.

    Raises
    ------
    ValueError
        If f isn't such a polynomial.

    See Also
    --------
    multiple_scales : If f has the speed in it too, so that the amplitude changes.
    perturbed_ode : The plain series, where terms like t*sin(t) grow without an end.

    Notes
    -----
    This is the method of Lindstedt and Poincare. The numbers are exact. a is where the vibration starts, at rest. If f has even powers, it goes less or
    more far to the other side.

    Examples
    --------
    A spring that gets harder (Duffing's equation), and a pendulum, where sin(x) is about x - x**3/6:

    >>> lindstedt_series(lambda x: x**3).frequency
    lambda a, eps: 1 + 3*a**2*eps/8 - 21*a**4*eps**2/256
    >>> lindstedt_series(lambda x: -x**3/6, order=1).frequency
    lambda a, eps: 1 - a**2*eps/16
    """
    from ..calculus.power_series import _as_fraction
    order = _whole_number(order, "order")
    if not 1 <= order <= 20:
        raise ValueError("order must be from 1 to 20")
    w0 = _as_fraction(Num(omega) if not isinstance(omega, (str, tuple)) else omega, "omega")
    if not _0 < w0:
        raise ValueError("omega must be above 0")
    tree, _ = _tree(f)
    memo = {}
    try:
        f = {k: _exact(t, "a number in f") for k, t in _coefficients_in(tree, 0, memo).items()}
    except ValueError:
        raise ValueError("f must be a polynomial in x with fractions in it") from None
    square = w0 * w0
    f = {k: v / square for k, v in f.items() if v}
    if f.get(0):
        raise ValueError("f(0) must be 0, so that x = 0 is where it can rest")
    x, w = [{1: {1: _Q(1)}}], [{0: _Q(1)}]                    # x = x0 + eps*x1 + ..., (frequency/omega)**2 = 1 + eps*w1 + ...
    powers = {}

    def power(k, j):
        """The part of x**k with eps**j."""
        if k == 1:
            return x[j]
        if (k, j) not in powers:
            total = {}
            for i in range(j + 1):
                total = _w_add(total, _w_mul(x[i], power(k - 1, j - i)))
            powers[k, j] = total
        return powers[k, j]
    for j in range(1, order + 1):
        right = {}
        for k, c in f.items():
            right = _w_add(right, power(k, j - 1), -c)
        for i in range(1, j):                                 # - w_i * x'' of the others
            for n, p in x[j - i].items():
                if n:
                    right = _w_add(right, {n: _p_mul(p, w[i])}, _Q(n * n))
        first = right.pop(1, {})                              # w_j*a must take this away, or the solution would grow
        w.append({k - 1: -v for k, v in first.items()})
        new = {n: {k: v / (1 - n * n) for k, v in p.items()} for n, p in right.items()}
        start = {}
        for p in new.values():
            start = _p_add(start, p)
        x.append(_w_add(new, {1: start}, _Q(-1)))
    root = [{0: _Q(1)}]                                       # the square root of w
    for j in range(1, order + 1):
        total = w[j]
        for i in range(1, j):
            total = _p_add(total, _p_mul(root[i], root[j - i]), _Q(-1))
        root.append({k: v / 2 for k, v in total.items()})
    a, eps = Expr("x", 0), Expr("x", 1)
    parts = []
    for j, p in enumerate(root):
        for sign, t in _p_tree({k: v * w0 for k, v in p.items()}, a):
            parts.append((sign, _with_factor(t, None if not j else eps if j == 1 else Expr("**", eps, _K(j)))))
    frequency = _Formula(_add_up(parts), ["a", "eps"])
    theta, a, eps = (Expr("x", k) for k in range(3))
    parts = []
    for j, waves in enumerate(x):
        inner = []
        for n, p in sorted(waves.items()):
            wave = None if not n else Expr("f", "cos", theta if n == 1 else Expr("*", _K(n), theta))
            inner += [(sign, _with_factor(t, wave)) for sign, t in _p_tree(p, a)]
        if not inner:
            continue
        sign = inner[0][0]
        body = _add_up([(s * sign, t) for s, t in inner]) if j else _add_up(inner)
        parts.append((sign, Expr("*", eps if j == 1 else Expr("**", eps, _K(j)), body)) if j else (1, body))
    return LindstedtSeries(frequency, _Formula(_add_up(parts), ["theta", "a", "eps"]))


def _with_factor(t, factor):
    """t*factor, with the factor above the line."""
    if factor is None:
        return t
    if t.op == "/":
        return Expr("/", _with_factor(t.args[0], factor), t.args[1])
    return factor if t.op == "c" and t.args[0] == 1 else Expr("*", t, factor)


# ---------------------------------------------------------------------------
# Two times: the vibration itself, and slow changes of its size and phase
# ---------------------------------------------------------------------------

class SlowVibration:
    """A vibration whose size and phase change slowly, as multiple_scales finds it.

    See Also
    --------
    multiple_scales : How to get one.

    Notes
    -----
    The solution is about ``A*cos(omega*t + phase)``, where A changes with the speed ``eps*amplitude_rate(A)`` and the phase with ``eps*phase_rate(A)``. Both
    are formulas if f is a polynomial.

    Examples
    --------
    >>> v = multiple_scales(lambda x, dx: dx)               # friction
    >>> v.amplitude_rate
    lambda a: -a/2
    >>> x = v.solution(1, 0, 0.1)
    >>> round(x(10), 2), round(solve_ode(lambda t, x, v: -x - 0.1*v, 0, [1, 0])(10), 2)
    (Num('-0.51'), Num('-0.53'))
    """

    def __init__(self, omega, amplitude_rate, phase_rate):
        self.omega, self.amplitude_rate, self.phase_rate = omega, amplitude_rate, phase_rate

    def __repr__(self):
        texts = [getattr(f, "text", None) for f in (self.amplitude_rate, self.phase_rate)]
        if None in texts:
            return "<vibration that changes slowly>"
        rates = ["0" if t == "0" else f"eps*({_short(t)})" for t in texts]
        return f"<vibration that changes slowly: a' = {rates[0]}, phase' = {rates[1]}>"

    def limit_cycles(self, largest=100):
        """The amplitudes above 0, up to ``largest``, that stay the same: [(amplitude, stable)]. The others come closer to the stable ones."""
        rate, found = self.amplitude_rate, []
        if hasattr(self, "_polynomial"):
            p = self._polynomial
            if not p:
                return []
            c = [p[k].num() if k in p else Num(0) for k in range(max(p), -1, -1)]
            tiny = Num(10) ** (10 - Num.precision)
            places = sorted(z.real for z in polyroots(c) if abs(z.imag) <= tiny * abs(z) and z.real > tiny)
        else:
            places, n = [], 400
            grid = [Num(largest) * (Num(k) / n) ** 3 for k in range(1, n + 1)]
            values = [rate(a) for a in grid]
            for k in range(n - 1):
                if values[k] * values[k + 1] < 0:
                    places.append(_crossing(rate, grid[k], grid[k + 1], values[k], values[k + 1], Num("1e-13")))
        for a in places:
            if a <= largest and not any(abs(a - b) < Num("1e-9") * a for b, _ in found):
                h = a * Num("1e-6")
                found.append((a, bool(rate(a + h) < 0 < rate(a - h))))
        return [(_round_to(a, a, 12) if not hasattr(self, "_polynomial") else a, stable) for a, stable in found]

    def solution(self, x0, v0, eps):
        """The solution that starts at x0 with the speed v0, as a function of t. It is off by about eps, for times up to about 1/eps."""
        x0, v0, eps, w = Num(x0), Num(v0), Num(eps), self.omega
        size, start = sqrt(x0**2 + (v0 / w) ** 2), atan2(-v0 / w, x0)
        if not size:
            return lambda t: Num(0)
        slow = solve_ode(lambda s, a, p: Vector(self.amplitude_rate(a), self.phase_rate(a)), 0, [size, start], precision=12)

        def x(t):
            a, p = slow(eps * Num(t))
            return a * cos(w * Num(t) + p)
        return x


def multiple_scales(f, omega=1):
    """How the size and the phase of a vibration change slowly: x'' + omega**2*x + eps*f(x, x') = 0.

    Parameters
    ----------
    f : function
        A function of x and the speed x'.
    omega : number, optional
        The angular frequency without f.

    Returns
    -------
    SlowVibration
        The equations for the amplitude and the phase, with ``limit_cycles`` and ``solution``.

    Raises
    ------
    TypeError
        If f isn't a function of two variables.

    See Also
    --------
    lindstedt_series : More terms, if f doesn't have the speed in it.
    solve_ode : The solution for one eps.

    Notes
    -----
    There are two times: t for the vibration, and eps*t for the slow changes. What is left after taking the average over one vibration are the equations
    for A and the phase. This is the first term of the method of multiple scales, and also what Krylov and Bogoliubov's averaging gives.

    Examples
    --------
    Van der Pol's equation x'' + x = eps*(1 - x**2)*x'. Small vibrations grow and large ones shrink, until the amplitude is 2:

    >>> v = multiple_scales(lambda x, dx: (x**2 - 1)*dx)
    >>> v
    <vibration that changes slowly: a' = eps*(a/2 - a**3/8), phase' = 0>
    >>> v.limit_cycles()
    [(Num('2'), True)]
    """
    omega = Num(omega)
    if not omega.is_real() or omega <= 0:
        raise ValueError("omega must be above 0")
    if not _is_function(f):
        raise TypeError("f must be a function of x and the speed, like lambda x, dx: (x**2 - 1)*dx")
    tree, var = _trace(f)
    if len(var) != 2:
        raise TypeError("f must be a function of two variables, x and the speed")
    try:
        if tree is None:
            raise ValueError
        a_rate, p_rate = {}, {}
        w = _exact(_K(omega), "omega")
        for i, part in _coefficients_in(tree, 0, {}).items():
            for j, c in _coefficients_in(part, 1, {}).items():
                c = _exact(c, "a number")
                # f has c * x**i * dx**j, with x = a*cos(u) and dx = -a*w*sin(u)
                sign, scale = (-1) ** j, _Q(1)
                for _ in range(j):
                    scale = scale * w
                for rate, s, k in ((a_rate, j + 1, i), (p_rate, j, i + 1)):
                    mean = _mean(s, k) * c * scale * sign / w
                    at = i + j - (rate is p_rate)
                    if mean:
                        rate[at] = rate.get(at, _0) + mean
        a = Expr("x", 0)
        rates = [{k: v for k, v in r.items() if v} for r in (a_rate, p_rate)]
        out = SlowVibration(omega, *[_Formula(_rate_tree(r, a), ["a"]) for r in rates])
        out._polynomial = rates[0]
        return out
    except ValueError:
        pass
    turn = 2 * Num.pi()

    def rate(a, wave, below):
        a = Num(a)
        v = sum((integral(turn * k / 4, turn * (k + 1) / 4, lambda u: Num(f(a * cos(u), -a * omega * sin(u))) * wave(u), precision=18)
                 for k in range(4)), Num(0)) / (turn * below(a))      # x and x' change their signs at these places
        return _round_to(v, max(abs(v), Num("1e-3")), 15)
    return SlowVibration(omega, lambda a: rate(a, sin, lambda a: omega), lambda a: rate(a, cos, lambda a: omega * a))


def _crossing(f, a, b, fa, fb, near):
    """Where f goes through 0 between a and b, from its values alone: the secant method, kept between the ends (Illinois)."""
    for _ in range(100):
        c = b - fb * (b - a) / (fb - fa)
        fc = f(c)
        if abs(fc) <= near * max(abs(fa), abs(fb), near) or not fc:
            return c
        if fc * fb < 0:
            a, fa = b, fb
        else:
            fa = fa / 2
        if abs(c - b) <= near * abs(c):
            return c
        b, fb = c, fc
    return c


def _rate_tree(p, a):
    below = [(1 if v.p > 0 else -1, Expr("/", _K(abs(v.p)), a if v.q == 1 else Expr("*", _K(v.q), a))) for k, v in p.items() if k == -1]
    return _add_up(below + _p_tree({k: v for k, v in p.items() if k >= 0}, a))


def _mean(s, c):
    """The average of sin(u)**s * cos(u)**c."""
    if s % 2 or c % 2:
        return _0
    double = LIBRARY["double_factorial"]

    def odd(n):
        return int(double(n - 1)) if n else 1
    return _Q(odd(s) * odd(c), int(double(s + c)) if s + c else 1)
