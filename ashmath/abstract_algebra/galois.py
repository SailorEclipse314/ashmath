"""Galois groups of polynomials over the fractions."""

from ..calculus.roots import polyroots
from ..core.num import Num
from .factoring import primitive
from .named_groups import symmetric_group
from .permutation_groups import PermutationGroup
from .polynomial_rings import PolynomialRing
from .rings import QQ

__all__ = ["galois_group", "is_solvable_by_radicals"]


# ---------------------------------------------------------------------------
# Start with all permutations of the roots and go down to smaller subgroups H
# (Stauduhar's method). Take a sum of products of powers of the roots that
# exactly the permutations in H leave as it is. The others turn it into the
# numbers v1, v2, ..., one for each coset of H, and the product of the x - v has
# whole coefficients. If exactly one v is a whole number k, no permutation in
# the Galois group moves it, so the group is inside H (or a conjugate of H).
# That v is k is certain: the product of the k - v is a whole number, and it
# comes out below 1/2, so it is 0.
# ---------------------------------------------------------------------------

def _roots(f, digits):
    old = Num.precision
    Num.precision = digits
    try:
        return polyroots(list(reversed(f)))
    finally:
        Num.precision = old


def _values(roots, G, places, first, change):
    """The numbers v, one for each coset, from the elements of G."""
    n = len(roots)
    roots = [change(r) for r in roots]
    powers = [[Num(1)] for _ in range(n)]
    for row, r in zip(powers, roots):
        for _ in range(n - 1):
            row.append(row[-1] * r)
    out = [Num(0)] * len(first)
    for g, k in zip(G.elements(), places):
        term = Num(1)
        for i, j in enumerate(g.images(n)):
            if i:
                term = term * powers[j - 1][i]
        out[k] = out[k] + term
    return out


def _near(v):
    """The whole number closest to v."""
    x = v.real
    return int(x + (Num("0.5") if x >= 0 else Num("-0.5")))


def _log_size(x):
    x = abs(x)
    digits = 0
    while x >= 1:
        x, digits = x / 10 ** 8, digits + 8
    return digits


def _inside(f, G, H):
    """The conjugate of H that has the Galois group in it, or None."""
    places, first = G._coset_numbers(H)
    old = Num.precision
    try:
        for c in range(40):
            # x + c*x**2 ... in place of the roots x, until no two values agree
            def change(x):
                return x if not c else x * x * (c // 2 + 1) + (x if c % 2 else 0) \
                    if c < 4 else x * x * x + x * x * (c % 5) + x * (c // 5)
            Num.precision = digits = 60
            while True:
                v = _values(_roots(f, digits + 10), G, places, first, change)
                size = max(_log_size(x) for x in v)
                if digits >= size + 40:
                    break
                Num.precision = digits = size + 60
            tiny = Num(10) ** -25
            if any(abs(a - b) < tiny for i, a in enumerate(v) for b in v[:i]):
                continue                             # two are the same: change the roots
            good = [i for i, x in enumerate(v) if abs(x - _near(x)) < tiny]
            if not good:
                return None
            i = good[0]
            k = _near(v[i])
            need = sum(_log_size(x - k) for x in v) + 40
            if need > digits:
                Num.precision = need
                v = _values(_roots(f, need + 10), G, places, first, change)
            product = Num(1)
            for x in v:
                product = product * (k - x)
            if abs(product) >= Num("0.5"):
                return None
            s = G.elements()[first[i]]
            return PermutationGroup(*[s * h * s.inverse() for h in H.generators])
        raise ArithmeticError("couldn't tell the roots apart")
    finally:
        Num.precision = old


def galois_group(f):
    """The Galois group of a polynomial over the fractions.

    Parameters
    ----------
    f : function, Polynomial or RingElement
        The polynomial, with up to 7 different roots.

    Returns
    -------
    PermutationGroup
        A group of permutations of the roots. .roots has them in order, as numbers.

    Raises
    ------
    ValueError
        If the degree is 0, or there are more than 7 different roots.

    See Also
    --------
    splitting_field : The field of all the roots.
    is_solvable_by_radicals : Whether there is a formula for the roots.

    Notes
    -----
    Its order is the degree of the splitting field.

    Examples
    --------
    >>> G = galois_group(lambda x: x**4 - 2)
    >>> G.describe()
    'D4'
    >>> G.order()
    8
    >>> galois_group(lambda x: x**5 - x - 1).describe()
    'S5'
    """
    P = PolynomialRing(QQ, "x")
    f = P(f)
    if f.degree() < 1:
        raise ValueError("galois_group needs a polynomial of degree 1 or more")
    f = f // f.gcd(f.derivative())                  # each root once
    n = f.degree()
    if n > 7:
        raise ValueError(f"galois_group is for up to 7 different roots, not {n}")
    # the roots times the first coefficient are roots of one that starts with 1
    whole = primitive(f.value)[1]
    lead = whole[-1]
    monic = [c * lead ** (n - 1 - k) for k, c in enumerate(whole[:-1])] + [1]
    irreducible = f.is_irreducible()
    G = symmetric_group(n)
    G.name = None
    while not G.is_trivial():
        for H in G._maximal_classes():
            if irreducible and (H.degree != n or not H.is_transitive()):
                continue
            smaller = _inside(monic, G, H)
            if smaller is not None:
                G = smaller
                break
        else:
            break
    G.roots = [r / lead for r in _roots(monic, Num.precision + 10)]
    G.roots = [r + 0 for r in G.roots]
    return G


def is_solvable_by_radicals(f):
    """Whether the roots of a polynomial can be written with roots and fractions.

    Parameters
    ----------
    f : function, Polynomial or RingElement
        The polynomial, with up to 7 different roots.

    Returns
    -------
    bool
        True if you can write them with ``+ - * /`` and roots of any degree.

    Raises
    ------
    ValueError
        If the degree is 0, or there are more than 7 different roots.

    See Also
    --------
    galois_group : By Galois, it must be a solvable group.

    Examples
    --------
    >>> is_solvable_by_radicals(lambda x: x**5 - 2)
    True
    >>> is_solvable_by_radicals(lambda x: x**5 - x - 1)
    False
    """
    return galois_group(f).is_solvable()
