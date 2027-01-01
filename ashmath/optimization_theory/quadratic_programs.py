"""Goals with squares, and pairs of numbers of which one must be 0, solved exactly."""

from ..core.float_functions import lcm
from ..core.fraction import Fraction
from .linear_programs import _Standard, _Tableau, LinearProgram, OptimalSolution
from .reading import _exact, _Reader, _shown

__all__ = ["quadratic_program", "linear_complementarity"]


# ---------------------------------------------------------------------------
# Lemke's method for w = M z + q with w, z >= 0 and w z = 0
#
# One more unknown z0 is added to every w, large enough to make all of them positive. Then one of each pair is always 0, and each
# step lets the partner of the one that just became 0 grow. When z0 becomes 0, that's the answer. Ties are broken by looking at
# further columns (the lexicographic rule), so it can't go in circles.
# ---------------------------------------------------------------------------

def _lemke(M, q):
    """The list z, or None if the method ends without an answer. All numbers are Fractions."""
    n = len(q)
    if all(v >= 0 for v in q):
        return [Fraction(0)] * n
    scales = [lcm(v.denominator, *(c.denominator for c in row)) for row, v in zip(M, q)]
    # columns: w (n), z (n), z0
    rows = [[int(i == j) for j in range(n)] + [int(-c * s) for c in row] + [-1] for i, (row, s) in enumerate(zip(M, scales))]
    t = _Tableau(rows, [int(v * s) for v, s in zip(q, scales)], 2 * n + 1)
    t.basis, t.bottom = list(range(n)), [0] * (2 * n + 2)

    def key(i, c):                                 # what must be smallest, compared one after the other
        row = t.T[i]
        return [Fraction(v, row[c]) for v in [row[-1]] + row[:n]]
    r = min(range(n), key=lambda i: [t.T[i][-1]] + t.T[i][:n])
    leaving, c = t.basis[r], 2 * n
    t.pivot(r, c)
    while True:
        place = t.basis.index(2 * n) if 2 * n in t.basis else None
        if place is None or not t.T[place][-1]:
            return t.values()[n:2 * n]
        c = leaving + n if leaving < n else leaving - n
        possible = [i for i in range(n) if t.T[i][c] > 0]
        if not possible:
            return None
        r = min(possible, key=lambda i: key(i, c))
        leaving = t.basis[r]
        t.pivot(r, c)


def linear_complementarity(M, q):
    """Find z >= 0 for which ``w = M z + q`` is also >= 0, and in each place either z or w is 0.

    Parameters
    ----------
    M : list of list or Matrix
        A square matrix.
    q : list or Vector
        The numbers that are added.

    Returns
    -------
    list of int and Fraction, or None
        z, exactly. None if the method ends without one. If ``x M x`` is never negative, then there is none.

    Raises
    ------
    ValueError
        If the sizes don't fit.

    See Also
    --------
    quadratic_program : Turns into such a problem.

    Notes
    -----
    This is Lemke's method. Such problems come from things that touch: either there is a gap, or a force. If ``x M x`` can be negative,
    None doesn't prove that there is no answer, and there can be several.

    Examples
    --------
    >>> linear_complementarity([[2, 1], [1, 2]], [-5, -6])
    [Fraction(4, 3), Fraction(7, 3)]
    >>> linear_complementarity([[2, 1], [1, 2]], [-5, 1])
    [Fraction(5, 2), 0]
    """
    rows = [[_exact(v) for v in row] for row in getattr(M, "entries", M)]
    q = [_exact(v) for v in q]
    if len(rows) != len(q) or any(len(row) != len(q) for row in rows):
        raise ValueError("M must be square, with a row for each number in q")
    z = _lemke(rows, q)
    return None if z is None else [_shown(v) for v in z]


def _never_negative(H):
    """Is x H x never negative? H is symmetric and has Fractions."""
    H, n = [list(row) for row in H], len(H)
    for k in range(n):
        if H[k][k] < 0:
            return False
        if not H[k][k]:
            if any(H[k][j] for j in range(k + 1, n)):
                return False
            continue
        for i in range(k + 1, n):
            f = H[i][k] / H[k][k]
            if f:
                H[i] = [a - f * b for a, b in zip(H[i], H[k])]
    return True


def quadratic_program(goal, conditions=(), maximize=False):
    """Make a goal with squares and products as small as possible, while linear conditions hold.

    Parameters
    ----------
    goal : str
        What should be small, such as ``"x**2 + x*y + y**2 - 3*x"``. It must be convex: a bowl that curves up or is level in every
        direction.
    conditions : str or list of str, optional
        Such as ``"x + 2*y <= 4"``, with <=, >= or =.
    maximize : bool, optional
        Should the goal be large instead? Then it must curve down.

    Returns
    -------
    OptimalSolution
        With .value, .values, .status and the .prices of the conditions, as exact ints and Fractions.

    Raises
    ------
    ValueError
        If the goal isn't convex, or something can't be read.

    See Also
    --------
    linear_program : Without squares.
    minimize : Any smooth function, near a guess.
    linear_complementarity : What it is turned into.

    Notes
    -----
    Since the goal is convex, the KKT conditions are enough for the best place, and Lemke's method solves them exactly.

    Examples
    --------
    The point of a triangle that is closest to (3, 2):

    >>> s = quadratic_program("(x - 3)**2 + (y - 2)**2", ["x + y <= 2", "x >= 0", "y >= 0"])
    >>> s
    <best value 9/2 at x = 3/2, y = 1/2>
    >>> s.prices
    [-3, 0, 0]

    Shares with returns of 10% and 5%. How much of each gives 8%, with the least risk?

    >>> quadratic_program("4*a**2 + b**2 + a*b", ["a + b = 1", "10*a + 5*b >= 8", "a >= 0", "b >= 0"])
    <best value 46/25 at a = 3/5, b = 2/5>
    """
    reader = _Reader()
    parts = reader.goal(goal)
    conditions = [conditions] if isinstance(conditions, str) else list(conditions)
    P = LinearProgram.__new__(LinearProgram)
    P.conditions = [c for text in conditions for c in reader.conditions(text)]
    P.goal, P.constant = {}, Fraction(0)
    P._set(reader.names, False, ())
    names, sign = P.names, -1 if maximize else 1
    place = {name: k for k, name in enumerate(names)}
    H, c = [[Fraction(0)] * len(names) for _ in names], [Fraction(0)] * len(names)
    for key, v in parts.items():
        if len(key) == 1:
            c[place[key[0]]] += sign * v
        elif len(key) == 2:
            i, j = place[key[0]], place[key[1]]
            H[i][j] += sign * v
            H[j][i] += sign * v
    if not _never_negative(H):
        raise ValueError(f"the goal isn't {'concave' if maximize else 'convex'}, so this can't tell which place is best. "
                         f"{'maximize' if maximize else 'minimize'} can look near a guess")
    signs = P._signs()
    kept = [i for i in range(len(P.conditions)) if i not in signs.values()]
    columns = [(name, 1) for name in names] + [(name, -1) for name in names if name not in signs]
    rows = []                                      # (condition, factor): factor*(form - number) >= 0
    for i in kept:
        op = P.conditions[i][1]
        rows += [(i, 1)] * (op != "<=") + [(i, -1)] * (op != ">=")
    A = [[f * s * P.conditions[i][0].get(name, Fraction(0)) for name, s in columns] for i, f in rows]
    n, m = len(columns), len(rows)
    M = [[a * b * H[place[u]][place[v]] for v, b in columns] + [-A[k][j] for k in range(m)] for j, (u, a) in enumerate(columns)]
    M += [row + [Fraction(0)] * m for row in A]
    q = [s * c[place[name]] for name, s in columns] + [-f * P.conditions[i][2] for i, f in rows]
    z = _lemke(M, q)
    if z is None:
        t = P.solve()                              # can the conditions hold at all?
        if t.status == "impossible":
            return t
        return OptimalSolution("unbounded", reason=_way_down(P, H, c, signs))
    x = {name: Fraction(0) for name in names}
    for (name, s), v in zip(columns, z):
        x[name] += s * v
    prices = [Fraction(0)] * len(P.conditions)
    for (i, f), v in zip(rows, z[n:]):
        prices[i] += f * v
    for name, i in signs.items():
        k = place[name]
        rest = c[k] + sum((H[k][j] * x[other] for other, j in place.items()), Fraction(0)) - \
            sum((prices[r] * P.conditions[r][0].get(name, 0) for r in kept), Fraction(0))
        prices[i] = rest / P.conditions[i][0][name]
    value = Fraction(0)
    for key, v in parts.items():
        for name in key:
            v = v * x[name]
        value += v
    return OptimalSolution("optimal", _shown(value), {name: _shown(v) for name, v in x.items()}, [_shown(sign * v) for v in prices])


def _way_down(P, H, c, signs):
    """A direction in which the goal falls forever: H d = 0, c d = -1, and no condition is ever broken."""
    rows = [({name: v for name, v in zip(P.names, row) if v}, "=", Fraction(0)) for row in H if any(row)]
    rows += [(form, op, Fraction(0)) for i, (form, op, _) in enumerate(P.conditions) if i not in signs.values()]
    rows.append(({name: v for name, v in zip(P.names, c) if v}, "=", Fraction(-1)))
    S = _Standard(P.names, signs, rows)
    return {name: _shown(v) for name, v in S.values().items()} if S.possible() else None
