"""Which experiments to do: designs that find out as much as possible in few runs."""

from collections.abc import Mapping
from itertools import combinations, product

from ..core.num import Num
from ..core.precision import _whole_number
from ..core.randomness import Random
from ..data_tables.columns import Column
from ..data_tables.tables import Table, _by_row, split_heading
from ..monte_carlo.even_points import latin_hypercube
from ..number_theory.primes import isprime

__all__ = ["factorial_design", "fractional_design", "design_aliases", "plackett_burman_design", "central_composite_design", "box_behnken_design", "latin_square_design",
           "block_design", "latin_hypercube_design", "optimal_design"]


def _factors(factors, what, two=True):
    """{name: list of levels}, checked."""
    if not isinstance(factors, Mapping) or not factors:
        raise TypeError(f'{what} needs a dict like {{"T [degC]": (20, 80), "time [min]": (5, 10)}}')
    out = {}
    for name, levels in factors.items():
        levels = list(Column(list(levels) if isinstance(levels, (list, tuple, range)) else [levels]))
        if two and len(levels) != 2:
            raise ValueError(f"{what} needs a low and a high value for {name!r}")
        if not levels or any(a == b for a, b in combinations(levels, 2)):
            raise ValueError(f"the values of {name!r} must be different")
        out[name] = levels
    return out


def _at(levels, code, name):
    """The value for a coded level: -1 is low, 1 is high."""
    low, high = levels
    if code == -1:
        return low
    if code == 1:
        return high
    if isinstance(low, (str, bool)) or isinstance(high, (str, bool)):
        raise ValueError(f"{name!r} has no value in the middle, because it isn't a number")
    return low + (high - low) * ((Num(code) + 1) / 2)


def _made(factors, codes, seed):
    """The table for some coded runs, in random order if there is a seed."""
    codes = list(codes)
    if seed is not None:
        Random(seed).shuffle(codes)
    return Table({name: [_at(levels, row[k], name) for row in codes] for k, (name, levels) in enumerate(factors.items())})


def factorial_design(factors, center=0, copies=1, seed=None):
    """Every combination of the values of some factors.

    Parameters
    ----------
    factors : dict
        The values to try for each factor. A name can include the unit, like ``"T [degC]"``.
    center : int
        How many extra runs to do in the middle, if every factor has two numbers. They show if the answer bends.
    copies : int
        How often to do each run.
    seed : int, optional
        With a seed the runs come in random order, so that slow changes in the lab don't look like an effect.

    Returns
    -------
    Table
        A row for each run.

    Raises
    ------
    ValueError
        If the values of a factor aren't different.

    See Also
    --------
    fractional_design : Fewer runs for many factors.
    factor_effects : What the results say.

    Examples
    --------
    >>> factorial_design({"T [degC]": (20, 80), "salt": ("no", "yes")})
    T [degC]  salt
          20  no
          80  no
          20  yes
          80  yes
    >>> len(factorial_design({"a": range(3), "b": range(4)}, copies=2, seed=1))
    24
    """
    found = _factors(factors, "factorial_design", two=False)
    center, copies = _whole_number(center, "center"), _whole_number(copies, "copies")
    if copies < 1 or center < 0:
        raise ValueError("copies must be 1 or more, and center 0 or more")
    rows = [tuple(reversed(row)) for row in product(*reversed(list(found.values())))] * copies
    if center:
        if any(len(levels) != 2 for levels in found.values()):
            raise ValueError("runs in the middle need two values for each factor")
        rows += [tuple(_at(levels, 0, name) for name, levels in found.items())] * center
    if seed is not None:
        Random(seed).shuffle(rows)
    return Table({name: [row[k] for row in rows] for k, name in enumerate(found)})


def _short(name):
    return split_heading(name)[0]


def _words(names, generators):
    """Each generator as (index, set of indices, sign)."""
    out = []
    for name, rule in generators.items():
        sign = 1
        if isinstance(rule, str):
            rule = rule.strip()
            if rule.startswith("-"):
                sign, rule = -1, rule[1:]
            rule = [part.strip() for part in rule.split("*")]
        for part in [name, *rule]:
            if part not in names:
                raise ValueError(f"there is no factor {part!r}, only {', '.join(names)}")
        if name in rule or any(part in generators for part in rule) or len(set(rule)) < len(rule):
            raise ValueError(f"the rule for {name!r} must be a product of different factors that have no rule themselves")
        out.append((names.index(name), frozenset(names.index(part) for part in rule), sign))
    if len({word for _, word, _ in out}) < len(out):
        raise ValueError("two factors with the same rule would always change together")
    return out


def fractional_design(factors, generators, center=0, seed=None):
    """A part of all combinations, for many factors with two values each.

    Parameters
    ----------
    factors : dict
        A low and a high value for each factor.
    generators : dict
        For some factors, which others say if it is high or low, like ``{"D": "A*B*C"}``. Each one halves the number of runs. ``"-A*B"`` is the opposite.
    center : int
        How many extra runs to do in the middle.
    seed : int, optional
        With a seed the runs come in random order.

    Returns
    -------
    Table
        A row for each run.

    Raises
    ------
    ValueError
        If a rule has an unknown factor.

    See Also
    --------
    design_aliases : What such a design can't tell apart.
    plackett_burman_design : Even fewer runs.

    Examples
    --------
    Four factors in 8 runs in place of 16:

    >>> levels = {name: (-1, 1) for name in "ABCD"}
    >>> fractional_design(levels, {"D": "A*B*C"}).head(3)
     A   B   C   D
    -1  -1  -1  -1
     1  -1  -1   1
    -1   1  -1   1
    """
    found = _factors(factors, "fractional_design")
    names = [_short(name) for name in found]
    words = _words(names, generators)
    made = {k: (word, sign) for k, word, sign in words}
    free = [k for k in range(len(names)) if k not in made]
    rows = []
    for signs in product((-1, 1), repeat=len(free)):
        row = dict(zip(free, reversed(signs)))
        for k, (word, sign) in made.items():
            row[k] = sign
            for i in word:
                row[k] *= row[i]
        rows.append([row[k] for k in range(len(names))])
    return _made(found, rows + [[0] * len(names)] * center, seed)


def design_aliases(factors, generators, order=2):
    """What a fractional design can't tell apart.

    Parameters
    ----------
    factors : dict or list of str
        The factors, or only their names.
    generators : dict
        The rules, as in fractional_design.
    order : int
        How many factors to look at together: 2 for effects and pairs.

    Returns
    -------
    tuple
        (resolution, aliases). The resolution is an int: 3 if single effects are mixed up with pairs, 4 if only pairs are mixed up with each other or single effects with triples, and 5 if
        neither is. aliases is a dict with, for each effect, the others that always change together with it. "-" means in the opposite direction.

    See Also
    --------
    fractional_design : Makes the design.

    Examples
    --------
    >>> resolution, mixed = design_aliases("ABCD", {"D": "A*B*C"})
    >>> resolution, mixed["A"], mixed["A*B"]
    (4, [], ['C*D'])
    """
    names = [_short(name) for name in factors]
    words = [(frozenset(word | {k}), sign) for k, word, sign in _words(names, generators)]
    group = {frozenset(): 1}
    for word, sign in words:
        group.update({w ^ word: s * sign for w, s in list(group.items())})
    defining = {w: s for w, s in group.items() if w}

    def text(word):
        return "*".join(names[k] for k in sorted(word))
    effects = [frozenset(c) for size in range(1, order + 1) for c in combinations(range(len(names)), size)]
    aliases = {}
    for effect in effects:
        same = [(effect ^ w, s) for w, s in defining.items()]
        aliases[text(effect)] = [("-" if s < 0 else "") + text(w) for w, s in sorted(same, key=lambda item: (len(item[0]), sorted(item[0]))) if 0 < len(w) <= order]
    return (min(map(len, defining)) if defining else len(names) + 1), aliases


def _hadamard(n):
    """n rows of 1 and -1 that are all perpendicular, or None."""
    if n == 1:
        return [[1]]
    if n == 2:
        return [[1, 1], [1, -1]]
    q = n - 1
    if n % 4 == 0 and isprime(q):                          # Paley: squares modulo q
        squares = {k * k % q for k in range(1, q)}
        rows = [[1] * n]
        for i in range(q):
            rows.append([1] + [-1 if i == j or (j - i) % q not in squares else 1 for j in range(q)])
        return rows
    half = _hadamard(n // 2) if n % 2 == 0 else None
    return None if half is None else [row + row for row in half] + [row + [-c for c in row] for row in half]


def plackett_burman_design(factors, seed=None):
    """The fewest runs that show which of many factors matter.

    Parameters
    ----------
    factors : dict
        A low and a high value for each factor.
    seed : int, optional
        With a seed the runs come in random order.

    Returns
    -------
    Table
        With a multiple of 4 runs, more than there are factors. For 11 factors there are 12 runs, not 2048.

    See Also
    --------
    fractional_design : When pairs of factors matter too.
    factor_effects : What the results say.

    Notes
    -----
    Each factor is as often high as low, and so is every other one while it is high. The effect of a pair is spread over the other factors, so this is only for finding those with a large effect.

    Examples
    --------
    >>> t = plackett_burman_design({name: (-1, 1) for name in "ABCDEFGHIJK"})
    >>> len(t), sum(t["A"]*t["B"]), sum(t["A"])
    (12, 0, 0)
    """
    found = _factors(factors, "plackett_burman_design")
    n = 4 * (len(found) // 4 + 1)
    while _hadamard(n) is None:
        n += 4
    H = _hadamard(n)
    return _made(found, [row[1:len(found) + 1] for row in H], seed)


def central_composite_design(factors, distance="rotatable", center=4, seed=None):
    """Runs for a curved surface: the corners, points outside of each side, and the middle.

    Parameters
    ----------
    factors : dict
        A low and a high value for each factor. They are the corners.
    distance : "rotatable", "face" or number
        How far out the extra points are, where 1 is the side of the box. "face" is 1. "rotatable" makes the answer equally sure in every direction, and goes beyond low and high.
    center : int
        How many runs in the middle. Their scatter shows how exact a run is.
    seed : int, optional
        With a seed the runs come in random order.

    Returns
    -------
    Table
        2**k corners, 2*k points outside and the middle.

    See Also
    --------
    box_behnken_design : Without the corners.
    response_surface : What the results say.

    Examples
    --------
    >>> central_composite_design({"x": (0, 10), "y": (0, 2)}, distance="face", center=1)
     x  y
     0  0
    10  0
     0  2
    10  2
     0  1
    10  1
     5  0
     5  2
     5  1
    """
    found = _factors(factors, "central_composite_design")
    k = len(found)
    if distance == "rotatable":
        distance = (Num(2) ** k).root(4)
    elif distance == "face":
        distance = 1
    distance = Num(distance)
    if not distance > 0:
        raise ValueError('distance must be a number above 0, "rotatable" or "face"')
    corners = [tuple(reversed(row)) for row in product((-1, 1), repeat=k)]
    outside = [tuple(side * distance if i == j else 0 for i in range(k)) for j in range(k) for side in (-1, 1)]
    return _made(found, corners + outside + [(0,) * k] * center, seed)


def box_behnken_design(factors, center=3, seed=None):
    """Runs for a curved surface that never have all factors at their limits.

    Parameters
    ----------
    factors : dict
        A low and a high value for each of 3 to 5 factors.
    center : int
        How many runs in the middle.
    seed : int, optional
        With a seed the runs come in random order.

    Returns
    -------
    Table
        The four combinations of every two factors with the others in the middle, and the runs where all are.

    Raises
    ------
    ValueError
        If there are fewer than 3 or more than 5 factors.

    See Also
    --------
    central_composite_design : With the corners.
    response_surface : What the results say.

    Examples
    --------
    >>> len(box_behnken_design({"a": (0, 2), "b": (0, 2), "c": (0, 2)}))
    15
    """
    found = _factors(factors, "box_behnken_design")
    k = len(found)
    if not 3 <= k <= 5:
        raise ValueError(f"box_behnken_design is for 3 to 5 factors, not {k}")
    rows = []
    for i, j in combinations(range(k), 2):
        for b, a in product((-1, 1), repeat=2):
            rows.append([a if m == i else b if m == j else 0 for m in range(k)])
    return _made(found, rows + [[0] * k] * center, seed)


def latin_square_design(treatments, seed=None):
    """Treatments in a square, each one once in every row and every column.

    Parameters
    ----------
    treatments : list
        What to compare.
    seed : int, optional
        With a seed the square is mixed up.

    Returns
    -------
    Table
        With the row, the column and the treatment of each run. Use .wide("row", "column", "treatment") to see the square.

    See Also
    --------
    block_design : When only one thing gets in the way.

    Notes
    -----
    This is for two things that get in the way, for example 4 days and 4 machines. Then no treatment has an advantage.

    Examples
    --------
    >>> latin_square_design(["a", "b", "c"]).wide("row", "column", "treatment")
    row  1  2  3
      1  a  b  c
      2  b  c  a
      3  c  a  b
    """
    treatments = list(treatments)
    n = len(treatments)
    if n < 2:
        raise ValueError("latin_square_design needs at least 2 treatments")
    rows, columns, names = list(range(n)), list(range(n)), list(treatments)
    if seed is not None:
        chance = Random(seed)
        for mixed in (rows, columns, names):
            chance.shuffle(mixed)
    return Table([{"row": i + 1, "column": j + 1, "treatment": names[(rows[i] + columns[j]) % n]} for i in range(n) for j in range(n)])


def block_design(treatments, blocks, seed=None):
    """Every treatment once in every block, in a random order.

    Parameters
    ----------
    treatments : list
        What to compare.
    blocks : int or list
        How many blocks, or their names. A block is something like a day or a field, where conditions stay about the same.
    seed : int, optional
        The same seed gives the same order.

    Returns
    -------
    Table
        With the block, the place in its order and the treatment of each run.

    See Also
    --------
    latin_square_design : When two things get in the way.

    Examples
    --------
    >>> t = block_design(["a", "b", "c"], ["Monday", "Tuesday"], seed=2)
    >>> [sorted(part["treatment"]) for day, part in t.group("block")]
    [['a', 'b', 'c'], ['a', 'b', 'c']]
    """
    treatments, chance = list(treatments), Random(seed)
    blocks = list(blocks) if isinstance(blocks, (list, tuple, range)) else list(range(1, _whole_number(blocks, "blocks") + 1))
    if not treatments or not blocks:
        raise ValueError("block_design needs treatments and blocks")
    rows = []
    for block in blocks:
        order = chance.sample(treatments, len(treatments))
        rows += [{"block": block, "place": k + 1, "treatment": t} for k, t in enumerate(order)]
    return Table(rows)


def latin_hypercube_design(factors, runs, seed=None):
    """Random runs that are spread evenly over the range of every factor.

    Parameters
    ----------
    factors : dict
        The lowest and the highest value for each factor.
    runs : int
        How many runs.
    seed : int, optional
        The same seed gives the same runs.

    Returns
    -------
    Table
        A row for each run.

    See Also
    --------
    latin_hypercube : The same as plain points from 0 to 1.
    optimal_design : For a formula that you have in mind.

    Examples
    --------
    >>> t = latin_hypercube_design({"T [K]": (300, 400), "p [bar]": (1, 2)}, 10, seed=1)
    >>> t.units, sorted(int((T - 300)/10) for T in t["T"].numbers)
    ({'T': 'K', 'p': 'bar'}, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    """
    found = _factors(factors, "latin_hypercube_design")
    points = latin_hypercube(runs, len(found), seed)
    return Table({name: [_at(levels, 2 * Num(f"{point[k]:.6f}") - 1, name) for point in points] for k, (name, levels) in enumerate(found.items())})


def optimal_design(model, candidates, runs, seed=0):
    """The runs that make the parameters of a formula as sure as possible.

    Parameters
    ----------
    model : function
        The terms of the formula, like ``lambda x: [1, x, x**2]`` for a parabola. Its inputs have the names of columns.
    candidates : Table
        All runs that are possible, for example from factorial_design. Runs that can't be done are left out.
    runs : int
        How many to do.
    seed : int
        It starts from random runs, and this chooses them.

    Returns
    -------
    Table
        Some of the candidates. The same one can be there several times.

    Raises
    ------
    ValueError
        If there are fewer runs than terms, or the candidates can't tell the terms apart.

    See Also
    --------
    factorial_design : Every combination.

    Notes
    -----
    It makes the determinant of X^T X as large as it can (a D-optimal design), where X has the terms of each run. For that it exchanges one run for a better one until nothing helps, from 10 random starts. That usually gives the best design, but isn't
    a proof.

    Examples
    --------
    To find a parabola, half of the way and the two ends are best:

    >>> points = Table({"x": [k/10 for k in range(11)]})
    >>> optimal_design(lambda x: [1, x, x**2], points, 6).group("x").summary(runs="count")
      x  runs
      0     2
    0.5     2
      1     2
    """
    if not isinstance(candidates, Table) or not len(candidates):
        raise TypeError("candidates must be a Table with the possible runs")
    if not callable(model):
        raise TypeError("model must be a function that gives a list of terms, like lambda x: [1, x, x**2]")
    plain = Table._of({name: Column._made(c._values, {}, name) for name, c in candidates._columns.items()})
    f, runs = _by_row(plain, model), _whole_number(runs, "runs")
    X = [[float(v) for v in f(i)] for i in range(len(plain))]
    k = len(X[0])
    if runs < k:
        raise ValueError(f"{k} terms need at least {k} runs")
    size = [max(abs(row[j]) for row in X) or 1.0 for j in range(k)]
    X = [[v / s for v, s in zip(row, size)] for row in X]
    chance, best, found = Random(seed), None, None
    for _ in range(10):
        chosen = [chance.randrange(len(X)) for _ in range(runs)]
        M = [[sum(X[i][a] * X[i][b] for i in chosen) + (1e-6 if a == b else 0) for b in range(k)] for a in range(k)]
        inverse = _inverse(M)
        for _ in range(100):
            changed = False
            for place in range(runs):
                old = X[chosen[place]]
                left = [sum(a * b for a, b in zip(row, old)) for row in inverse]                  # inverse @ old
                own = sum(a * b for a, b in zip(old, left))
                top, which = 1e-9, None
                for c, new in enumerate(X):
                    right = [sum(a * b for a, b in zip(row, new)) for row in inverse]
                    d, cross = sum(a * b for a, b in zip(new, right)), sum(a * b for a, b in zip(old, right))
                    gain = d - own - d * own + cross * cross
                    if gain > top:
                        top, which = gain, c
                if which is not None:
                    chosen[place], changed = which, True
                    M = [[sum(X[i][a] * X[i][b] for i in chosen) + (1e-6 if a == b else 0) for b in range(k)] for a in range(k)]
                    inverse = _inverse(M)
            if not changed:
                break
        size_now = _determinant([[sum(X[i][a] * X[i][b] for i in chosen) for b in range(k)] for a in range(k)])
        if best is None or size_now > best * (1 + 1e-9):
            best, found = size_now, chosen
    if best < 1e-15:
        raise ValueError("these candidates can't tell the terms apart. Give more different ones")
    return candidates._chosen(sorted(found))


def _eliminated(rows):
    """Gauss-Jordan with rows of floats: (rows, determinant)."""
    n, det = len(rows), 1.0
    for j in range(n):
        pivot = max(range(j, n), key=lambda i: abs(rows[i][j]))
        if not rows[pivot][j]:
            return rows, 0.0
        if pivot != j:
            rows[j], rows[pivot], det = rows[pivot], rows[j], -det
        det *= rows[j][j]
        rows[j] = [v / rows[j][j] for v in rows[j]]
        for i in range(n):
            if i != j and rows[i][j]:
                f = rows[i][j]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[j])]
    return rows, det


def _inverse(M):
    n = len(M)
    return [row[n:] for row in _eliminated([list(row) + [float(i == j) for j in range(n)] for i, row in enumerate(M)])[0]]


def _determinant(M):
    return _eliminated([list(row) for row in M])[1]
