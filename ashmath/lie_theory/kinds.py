"""Which simple Lie algebras a semisimple one is made of, and the compact form of a simple one."""

from ..abstract_algebra.lie_algebras import _plus, _rank_mod, LieAlgebra, simple_lie_algebra
from ..abstract_algebra.factoring import _Chance
from ..abstract_algebra.rings import QQ
from ..core.matrix import inverse, Matrix
from ..core.num import Num
from ..core.polynomial import _Q
from ..linear_algebra.eigen import eigenvalues

__all__ = ["classify_lie_algebra", "compact_form"]


def classify_lie_algebra(L):
    """Which simple Lie algebras a semisimple Lie algebra is made of.

    Parameters
    ----------
    L : LieAlgebra
        A semisimple Lie algebra.

    Returns
    -------
    str
        The names, like "A2" or "A1 + A1", for the Lie algebra with complex numbers.

    Raises
    ------
    ValueError
        If the Lie algebra isn't semisimple. Then take ``L.quotient(L.radical())``.

    See Also
    --------
    RootSystem : What the names mean.
    LieAlgebra.is_semisimple : Checks that first.
    compact_form : Another Lie algebra with the same name.

    Notes
    -----
    It finds the roots with 15 digits and counts them, the long ones apart. Some small ones have two names: B2 is C2, and
    D3 is A3. You get B2 and A3. Lie algebras that only become the same with complex numbers, like su(2) and sl(2), get the same name.

    Examples
    --------
    >>> classify_lie_algebra(su(3))
    'A2'
    >>> classify_lie_algebra(so(4))
    'A1 + A1'
    >>> classify_lie_algebra(MatrixGroup("SO(1,4)").lie_algebra())
    'B2'
    """
    if not isinstance(L, LieAlgebra):
        raise TypeError("this needs a LieAlgebra, like so(5)")
    if not L.is_semisimple():
        raise ValueError("this Lie algebra isn't semisimple: take L.quotient(L.radical()) if that isn't 0")
    if L.root_system is not None:
        name = L.root_system.name
        return {"C2": "B2", "D3": "A3"}.get(name, name)
    chance = _Chance(11)
    for _ in range(12):
        names = _by_roots(L, chance)
        if names is not None:
            return " + ".join(sorted(names, key=lambda s: (s[0], int(s[1:]))))
    raise ArithmeticError("couldn't tell the roots of this Lie algebra apart")


def _by_roots(L, chance):
    """The names, or None if a random element was a bad one."""
    n = L.dimension
    x = [(chance.below(2001) - 1000) / 1000 for _ in range(n)]
    ad = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j, v in L._table[i].items():
            for k, c in v.items():
                ad[k][j] += x[i] * (c if isinstance(c, int) else c.p / c.q)
    A = Matrix(ad, fast=True)
    values = eigenvalues(A)
    size = max(abs(z) for z in values)
    if not size:
        return None
    zeros = [z for z in values if abs(z) < size * Num("1e-5")]
    others = [z for z in values if abs(z) >= size * Num("1e-5")]
    rank = len(zeros)
    if any(abs(a - b) < size * Num("1e-4") for i, a in enumerate(others) for b in others[:i]):
        return None
    one = Matrix.identity(n)

    def solve_near(z, starts, steps=3):
        """Vectors that A takes close to z times themselves, by inverse iteration."""
        B = inverse(Matrix((A - one * (z + size * Num("1e-7"))).entries, fast=True))
        V = Matrix(starts, fast=True).T
        for _ in range(steps):
            V = B @ V
            top = max(abs(c) for row in V.entries for c in row)
            V = V / top
        return V.T.entries
    starts = [[(chance.below(2001) - 1000) / 1000 for _ in range(n)] for _ in range(rank)]
    H = Matrix(solve_near(Num(0), starts), fast=True)               # its rows are a basis of the Cartan subalgebra
    killing = Matrix([[_as_float(row.get(j, 0)) for j in range(n)] for row in L._killing()], fast=True)
    form = H @ killing @ H.T
    try:
        dual = inverse(form)
    except ZeroDivisionError:
        return None
    roots = []
    start = [[(chance.below(2001) - 1000) / 1000 for _ in range(n)]]
    moves = [_ad(L, row) for row in H.entries]
    for z in others:
        v = solve_near(z, start)[0]
        place = max(range(n), key=lambda i: abs(v[i]))
        roots.append([sum((row[j] * v[j] for j in range(n)), Num(0)) / v[place] for row in (M[place] for M in moves)])
    B = Matrix(roots, fast=True)
    products = B @ dual @ B.T
    k = len(roots)
    whole = [[None] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            c = 2 * products[i, j] / products[j, j]
            near = int(round(c.real))
            if abs(c - near) > Num("0.01") or abs(near) > 3:
                return None
            whole[i][j] = near
    names, left = [], set(range(k))
    while left:
        part = [left.pop()]
        for i in part:
            new = [j for j in left if whole[i][j]]
            part += new
            left -= set(new)
        lengths = [products[i, i].real for i in part]
        shortest = min(lengths)
        long = sum(x > shortest * Num("1.5") for x in lengths)
        names.append(_name(len(part), long, _rank_mod([{b: whole[a][b] for b in part if whole[a][b]} for a in part], 2 ** 31 - 1)))
    if None in names or sum(int(s[1:]) for s in names) != rank:
        return None
    return names


def _as_float(c):
    return float(c) if isinstance(c, int) else c.p / c.q


def _ad(L, x):
    """The rows of ad(x) for complex coordinates."""
    n = L.dimension
    rows = [[Num(0)] * n for _ in range(n)]
    for i, a in enumerate(x):
        for j, v in L._table[i].items():
            for k, c in v.items():
                rows[k][j] += a * _as_float(c)
    return rows


def _name(count, long, n):
    """The irreducible root system of rank n with this many roots, and this many long ones if there are two lengths."""
    if long:
        special = {(48, 4): "F4", (12, 2): "G2"}
        return special.get((count, n)) or (None if count != 2 * n * n else f"B{n}" if long == 2 * n * (n - 1) else f"C{n}")
    special = {(72, 6): "E6", (126, 7): "E7", (240, 8): "E8"}
    return special.get((count, n)) or (f"A{n}" if count == n * (n + 1) else f"D{n}" if count == 2 * n * (n - 1) else None)


def compact_form(system):
    """The compact form of a simple Lie algebra: that of a group where nothing goes to infinity.

    Parameters
    ----------
    system : str or RootSystem
        The root system, like "G2".

    Returns
    -------
    LieAlgebra
        The one with the basis i*h_j, e_r - f_r and i*(e_r + f_r), where r goes over the positive roots. Its elements are named h, a and b.

    Raises
    ------
    ValueError
        If there is no such root system.

    See Also
    --------
    simple_lie_algebra : The split form, with e, f and h themselves.
    su, so : The compact forms of A and of B and D as matrices.

    Notes
    -----
    Its Killing form is negative for everything but 0, and that makes a group compact. In the orthonormal basis of a
    `LieRepresentation` its elements have matrices X with X^H = -X.

    Examples
    --------
    >>> L = compact_form("A1")
    >>> h, a, b = L.basis()
    >>> a.bracket(b), h.bracket(a), h.bracket(b)
    (2*h1, 2*b1, -2*a1)
    >>> compact_form("G2").killing_form()[0, 0] < 0
    True
    """
    S = simple_lie_algebra(system)
    R, n = S.root_system, S.root_system.rank
    m = (S.dimension - n) // 2
    # a complex element is (real part, imaginary part)
    basis = [({}, {j: 1}) for j in range(n)]
    basis += [({n + k: 1, n + m + k: -1}, {}) for k in range(m)] + [({}, {n + k: 1, n + m + k: 1}) for k in range(m)]
    brackets = {}
    for i, (a, b) in enumerate(basis):
        for j in range(i + 1, len(basis)):
            c, d = basis[j]
            real = _plus(S._bracket(a, c), S._bracket(b, d), -1)
            imag = _plus(S._bracket(a, d), S._bracket(b, c))
            out = {k: x for k, x in imag.items() if k < n}
            out.update({k: x for k, x in real.items() if n <= k < n + m})
            out.update({k + m: x for k, x in imag.items() if n <= k < n + m})
            if any(k < n for k in real) or any(QQ._add(real.get(k + m, 0), real.get(k, 0)) or real.get(k + m, 0) != QQ._neg(real.get(k, 0))
                                               for k in range(n, n + m)) \
                    or any(imag.get(k, 0) != imag.get(k + m, 0) for k in range(n, n + m)):
                raise ArithmeticError("the signs of this basis don't fit a compact form")
            if out:
                brackets[i, j] = out
    names = [s[1:] for s in S.names]
    names = [f"h{s}" for s in names[:n]] + [f"a{s}" for s in names[n:n + m]] + [f"b{s}" for s in names[n:n + m]]
    return LieAlgebra(len(basis), brackets, names, _check=False)
