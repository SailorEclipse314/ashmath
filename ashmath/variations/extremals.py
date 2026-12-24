"""Finding the function that makes an integral smallest, as numbers."""

from ..core.state import _wanted
from ..core.num import Num
from ..core.dual import _Dual, _primal
from ..core.expressions import Expr, _evaluate, _K, _unknown_names
from ..core.precision import _round_to
from ..core.vector import Vector
from ..core.matrix import Matrix
from ..calculus.derivatives import derivative
from ..calculus.quadrature import gauss_rule
from ..differential_equations.bvp import solve_bvp
from ..linear_algebra.decompositions import least_squares
from ..tensors.fields import _constant_values
from ..tensors.quotients import _Ring
from .euler_lagrange import _formula_of, _renamed, _swapped, _with_multipliers
from .symmetries import _momenta

__all__ = ["extremal", "Extremal"]


# ---------------------------------------------------------------------------
# The Euler-Lagrange equations are solved for the highest derivatives, which they are
# always linear in, and handed to solve_bvp. Where an end is free, what must be 0 there
# is dL/dy' (or its likes for higher derivatives): the change of the integral
# when that end moves.
#
# With fixed integrals, the unknowns are y, y', ..., each multiplier mu with mu' = 0,
# and each integral so far, w' = G, which is 0 at the start and the given value at the end.
# ---------------------------------------------------------------------------

_BENDS = [Num(v) for v in (0, "0.5", "-0.5", "0.2", "-0.2", 1, -1, 2, -2, 4, -4)]
_MORE = 3                    # digits, so that the value of the integral is right too
_ROUGH = 4                   # digits of the first try
_SPOTS = 12                  # where guesses are looked at
_TRIES = 5                   # how many of them are used, with fixed integrals


class Extremal:
    """The function that extremal found.

    See Also
    --------
    extremal : How to get one.

    Notes
    -----
    ``best(x)`` is its value, or a Vector for several functions. .multipliers has the multipliers of
    the fixed integrals. You can also give it to integral, find_root and derivative.

    Examples
    --------
    >>> y = UnknownFunction("y")
    >>> best = extremal(lambda x: derivative(y)(x)**2, 0, 1, left=0, right=3)
    >>> best(0.5)
    Num('1.5')
    >>> best.state(0.5)
    [Num('1.5'), Num('3')]
    >>> best.value
    Num('9')
    """

    def __init__(self, solution, names, inside, size, count, a, b, precision):
        self.solution, self.names, self.precision = solution, tuple(names), precision
        self.a, self.b = a, b
        self._inside, self._size, self._value = inside, size, None
        self.multipliers = [_round_to(v, abs(v), precision) for v in solution.state(a)[size:size + count]]

    def state(self, x):
        """The functions at x and then their derivatives, in the order [y, z, y', z']."""
        state = self.solution.state(x if isinstance(x, (_Dual, Expr)) else Num(x))[:self._size]
        if (_wanted[0] or 0) > self.precision:             # integral() and others ask for more
            return state
        size = max([abs(_primal(v)) for v in state] + [Num(10) ** -self.precision])
        return [_round_to(v, size, self.precision) if isinstance(v, Num) else v for v in state]

    def __call__(self, x):
        y = self.state(x)
        return y[0] if len(self.names) == 1 else Vector(y[:len(self.names)])

    @property
    def value(self):
        """The integral of L along this function."""
        if self._value is None:
            self._value = self._integral()
        return self._value

    def _integral(self):
        """The integral of L, from points where the solution is known well enough."""
        middle, half = (self.a + self.b) / 2, (self.b - self.a) / 2
        old, last = Num.precision, None
        Num.precision = self.precision + 15
        try:
            for n in (16, 32, 64, 128):
                nodes, weights = gauss_rule("legendre", n)
                values = [_evaluate(self._inside, [middle + half * x] + self.solution.state(middle + half * x), {})
                          for x in nodes]
                value = half * sum(w * v for w, v in zip(weights, values))
                size = abs(half) * sum(w * abs(v) for w, v in zip(weights, values))
                if last is not None and abs(value - last) <= size * Num(10) ** -self.precision:
                    return _round_to(value, size, self.precision)
                last = value
        finally:
            Num.precision = old
        raise ArithmeticError(f"couldn't get the integral to {self.precision} digits")

    def __repr__(self):
        return f"<{', '.join(self.names)} from {self.a} to {self.b}, found by extremal()>"


def extremal(L, a, b, left=None, right=None, constants=(), fixed=None, vary=None, guess=None, precision=15):
    """Find the function that makes the integral of L smallest or largest.

    Parameters
    ----------
    L : function
        As for euler_lagrange, with one variable.
    a, b : number
        Where the integral starts and stops.
    left, right : number or list, optional
        The values at a and b. For several functions, or if L has higher derivatives, a list in
        the order [y, z, y', z']. What you leave out or give as None is free.
    constants : dict, optional
        The values of the other variables of L, like {"m": 1}.
    fixed : dict or list of tuple, optional
        Integrals that are given: {function: value}.
    vary : str, optional
        Which functions to look for, as for euler_lagrange.
    guess : function, optional
        A first guess. With several functions, one that returns a list.
    precision : int, optional
        How many significant digits you want.

    Returns
    -------
    Extremal
        The function. You can call it, and .value is the integral.

    Raises
    ------
    ValueError
        If the parts don't fit together.
    TypeError
        If fixed isn't a dict or a list of pairs.
    ArithmeticError
        If no such function was found. There may be none, or it needs a guess.

    See Also
    --------
    euler_lagrange : The equation it obeys, as a formula.
    solve_bvp : How it is solved.
    minimize : Finds a number instead of a function.

    Notes
    -----
    The answer obeys the Euler-Lagrange equations. Every smallest or largest integral does that, but
    some others do too, like the height of a saddle. So check it if you aren't sure.

    Examples
    --------
    The shortest path between two points is a straight line:

    >>> y = UnknownFunction("y")
    >>> length = lambda x: sqrt(1 + derivative(y)(x)**2)
    >>> best = extremal(length, 0, 1, left=0, right=2)
    >>> best(0.5)
    Num('1')
    >>> best.value
    Num('2.23606797749979')

    The most area under a rope of length 1.2:

    >>> rope = extremal(y, 0, 1, left=0, right=0, fixed={length: 1.2}, precision=6)
    >>> rope.value
    Num('0.199385')
    """
    pairs = list(fixed.items() if isinstance(fixed, dict) else fixed or [])
    if not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pairs):
        raise TypeError("fixed needs the integrals with their values, like {function: 2}")
    action, _, multipliers = _with_multipliers(L, vary, None, [f for f, _ in pairs])
    if len(action.places) != 1:
        raise ValueError("extremal() is for functions of one variable; solve_pde() can solve some "
                         "of the equations that euler_lagrange() gives for more")
    x, known = action.places[0], action.names[:len(action.names) - len(multipliers)]
    names = [name for k, name in enumerate(known) if k != x]
    values = _constant_values(names, dict(constants) if isinstance(constants, dict) else constants, "integral")
    values = dict(zip(names, values))
    trees = [_formula_of(L, "L")[0]] + [_renamed(f, known, "a constraint", [x]) for f, _ in pairs]
    unknown = _unknown_names([action.tree]) - set(action.functions)
    if unknown:
        raise ValueError(f"{', '.join(sorted(unknown))} must be known here, so use the function itself, "
                         f"or formula(L).replace({min(unknown)}=...)")
    order, m = action.order(action.tree), len(action.functions)
    size = 2 * order * m

    # x, then y, z, y', z', ..., then the multipliers
    places = {}
    for n in range(2 * order + 1):
        for i, name in enumerate(action.functions):
            places[action.piece(name, (n,)).key] = Expr("x", 1 + n * m + i)

    def numbered(t):
        def find(s):
            if s.op == "u":
                return places[s.key]
            if s.op == "x":
                k = s.args[0]
                return Expr("x", 0) if k == x else Expr("x", 1 + size + k - len(known)) if k >= len(known) \
                    else _K(values[known[k]])
        return _swapped(t, find, {})

    highest = [numbered(t) for t in _highest(action, 2 * order)]
    trees = [numbered(t) for t in trees]
    momenta = [[numbered(p) for p in _momenta(action, action.tree, name)] for name in action.functions]
    left, right = (_end_values(v, order * m, side) for v, side in ((left, "left"), (right, "right")))
    count, totals = len(pairs), [Num(g) for _, g in pairs]

    def free_ends(state, end, given, more):
        """What must be 0 at an end: y minus its value, or what goes with y if it is free."""
        out = []
        for j, v in enumerate(given):
            if v is not None:
                out.append(state[j] - v)
            else:
                out.append(_evaluate(momenta[j % m][j // m], [end] + state + more, {}))
        return out

    a, b = Num(a), Num(b)
    if a == b or not (a.is_real() and b.is_real()):
        raise ValueError("the ends must be two different real numbers")

    def ends(ya, yb):
        out = free_ends(ya[:size], a, left, ya[size:]) + free_ends(yb[:size], b, right, yb[size:])
        return out + ya[size + count:] + [w - g for w, g in zip(yb[size + count:], totals)]

    def highest_at(t, state):
        memo = {}
        return [_evaluate(h, [t] + state, memo) for h in highest]

    def slopes(t, *state):                 # y' = .., y'' = .., mu' = 0, w' = G
        memo, state = {}, list(state)
        return Vector(state[m:size] + highest_at(t, state) + [Num(0)] * count
                      + [_evaluate(G, [t] + state, memo) for G in trees[1:]])

    def top(t, *state):
        out = highest_at(t, list(state))
        return out[0] if m == 1 else Vector(out)
    slopes._names = top._names = [f"x{i}" for i in range(size + 2 * count + 1)]
    f = slopes if count else top

    if guess is None:
        starts = _guesses(left, right, m, a, b)
    else:
        starts = [lambda t: Vector(_listed(guess(t)))]
    if count:
        gaps = [[numbered(action.equation(t, name)) for name in action.functions]
                for t in [_formula_of(L, "L")[0]] + [_renamed(g, known, "a constraint", [x]) for g, _ in pairs]]
        starts = _with_first_multipliers(starts, guess is None, gaps, trees[1:], totals, 2 * order, a, b)
    problem, digits = None, precision + _MORE
    for start in starts:
        try:
            rough = solve_bvp(f, a, b, precision=_ROUGH, guess=start, conditions=ends)
            if not all(v.is_real() for v in rough.state((2 * a + b) / 3)):
                continue
            try:
                solution = solve_bvp(f, a, b, precision=digits, guess=rough, conditions=ends)
            except ArithmeticError:        # too steep somewhere for one polynomial: step by step
                solution = solve_bvp(slopes, a, b, precision=digits, conditions=ends, method="shooting",
                                     guess=lambda t: Vector(rough.state(t)))
            return Extremal(solution, action.functions, trees[0], size, count, a, b, precision)
        except (ArithmeticError, ValueError) as error:
            problem = problem or error
    raise ArithmeticError("no such function was found. There may be none, or it isn't smooth up to the "
                          "ends, or it needs a better guess=" + (f" ({problem})" if problem else ""))


def _listed(y):
    return list(y) if isinstance(y, (list, tuple, Vector)) else [Num(y)]


def _end_values(values, count, side):
    """The count values at one end, with None for those that are free."""
    values = list(values) if isinstance(values, (list, tuple, Vector)) else [values]
    if len(values) > count:
        raise ValueError(f"{side} has {len(values)} values, but there can only be {count}")
    return [None if v is None else Num(v) for v in values] + [None] * (count - len(values))


def _highest(action, n):
    """Formulas for the derivatives of order n of all functions, from their equations."""
    pieces = [action.piece(name, (n,)) for name in action.functions]
    keys = {p.key for p in pieces}
    rows = []
    for name in action.functions:
        E = action.equation(action.tree, name)
        rest = _swapped(E, lambda s: _K(0) if s.op == "u" and s.key in keys else None, {})
        rows.append([action.by(E, p) for p in pieces] + [-rest])
    ring = _Ring(action.count, [t for row in rows for t in row], slopes=0)
    rows = [[ring.quotient(t) for t in row] for row in rows]
    for j in range(len(rows)):
        k = next((k for k in range(j, len(rows)) if rows[k][j]), None)
        if k is None:
            raise ValueError("the Euler-Lagrange equations of this L don't give all the highest derivatives, "
                             "so its ends can't be chosen freely. euler_lagrange(L) shows them")
        rows[j], rows[k] = rows[k], rows[j]
        rows[j] = [q / rows[j][j] for q in rows[j]]
        for i, row in enumerate(rows):
            if i != j and row[j]:
                rows[i] = [p - row[j] * q for p, q in zip(row, rows[j])]
    return [ring.formula(row[-1]) for row in rows]


def _guesses(left, right, m, a, b):
    """First guesses: straight lines between the ends, then bent up and down."""
    def bent(size):
        def start(t):
            s = (t - a) / (b - a)
            out = []
            for u, v in zip(left[:m], right[:m]):
                u, v = (v if u is None else u), (u if v is None else v)
                line = Num(0) if u is None else u + (v - u) * s
                out.append(line + size * 4 * s * (1 - s))
            return Vector(out)
        return start
    return [bent(size * abs(b - a)) for size in _BENDS]


def _with_first_multipliers(starts, choose, gaps, rules, totals, order, a, b):
    """These guesses, with one for each multiplier and for the integrals so far. With
    choose, first those that come closest to the given integrals."""
    found = []
    ts = [a + (b - a) * (2 * k + 1) / (2 * _SPOTS) for k in range(_SPOTS)]
    for start in starts:
        slopes = [start] + [derivative(start, n) for n in range(1, order + 1)]
        states = [[t] + [v for g in slopes for v in g(t)] for t in ts]
        try:
            so_far = [[_evaluate(G, state, {}) * (b - a) / _SPOTS for state in states] for G in rules]
            miss = sum(abs(sum(w) - g) / (abs(g) + 1) for w, g in zip(so_far, totals))
            first = [[_evaluate(e, state, {}) for state in states for e in gap] for gap in gaps]
            mu = least_squares(Matrix([list(row) for row in zip(*first[1:])]), Vector([-v for v in first[0]]))
        except (ArithmeticError, ValueError):
            continue
        found.append((miss, slopes, mu))
    if choose:
        found.sort(key=lambda one: one[0])

    def complete(slopes, mu):
        return lambda t: Vector([v for g in slopes[:-1] for v in g(t)] + list(mu)
                                + [g * (t - a) / (b - a) for g in totals])
    return [complete(slopes, mu) for _, slopes, mu in found[:_TRIES]]
