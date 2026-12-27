"""How a representation splits when only a part of the Lie algebra acts."""

from ..abstract_algebra.root_systems import RootSystem
from ..core.integers import _gcd
from ..core.precision import _whole_number
from .weight_representations import _peeled

__all__ = ["Branching", "branching_rule"]


class Branching:
    """How a representation splits for a smaller Lie algebra. `branching_rule` makes them.

    Parameters
    ----------
    factors : list of str
        The names of the simple Lie algebras in the smaller one.
    parts : dict
        {(weights, charge): how often}, with one highest weight for each factor.

    See Also
    --------
    branching_rule : Works them out.

    Notes
    -----
    .factors and .parts are what you give, and .dimensions() has the dimensions in place of the weights. The charge is None if there is
    none.

    Examples
    --------
    >>> b = branching_rule("A4", (1, 0, 0, 0), remove=3)
    >>> b.factors, b.parts
    (['A2', 'A1'], {(((1, 0), (0,)), 2): 1, (((0, 0), (1,)), -3): 1})
    >>> b.dimensions()
    [((3, 1), 2, 1), ((1, 2), -3, 1)]
    """

    def __init__(self, factors, parts):
        self.factors, self.parts = list(factors), dict(parts)

    def dimensions(self):
        """[(dimensions, charge, how often), ...]: the dimension for each factor instead of its highest weight."""
        systems = [RootSystem(name) for name in self.factors]
        return [(tuple(R.representation_dimension(w) for R, w in zip(systems, weights)), charge, m)
                for (weights, charge), m in self.parts.items()]

    def dimension(self):
        """The dimension of all parts together."""
        total = 0
        for sizes, _, m in self.dimensions():
            for d in sizes:
                m *= d
            total += m
        return total

    def __eq__(self, other):
        return isinstance(other, Branching) and (self.factors, self.parts) == (other.factors, other.parts)

    __hash__ = None

    def __repr__(self):
        shown, systems = [], [RootSystem(name) for name in self.factors]
        for (sizes, charge, m), (weights, _) in zip(self.dimensions(), self.parts):
            sizes = [f"{d}{'*' if w < R.dual_weight(w) else ''}" for d, w, R in zip(sizes, weights, systems)]
            text = ("(" + ", ".join(sizes) + ")" if sizes else "") + (f"[{charge}]" if charge is not None else "")
            shown.append(f"{m}*{text}" if m > 1 else text)
        return f"<{' x '.join(self.factors + ['U(1)'] * any(c is not None for _, c in self.parts))}: {' + '.join(shown)}>"


def branching_rule(system, weight, remove, extended=False):
    """Split a representation for a smaller Lie algebra, which you get by taking a node out of the Dynkin diagram.

    Parameters
    ----------
    system : str or RootSystem
        The large Lie algebra, like "A4".
    weight : tuple of int
        The highest weight of the representation.
    remove : int
        The number of the node to take out, counted from 1 as in RootSystem.dynkin_diagram().
    extended : bool, optional
        If True, first add the node 0 for minus the highest root. Then the smaller Lie algebra has the same rank and no charge.

    Returns
    -------
    Branching
        The parts, printed by their dimensions, with a star for the dual of another one. Without ``extended``, something is left over that commutes with the smaller Lie algebra. It gives
        each part a charge, which is in square brackets.

    Raises
    ------
    ValueError
        If there is no such node, or the weight doesn't fit.

    See Also
    --------
    RootSystem.tensor_product : Splits products.
    LieRepresentation.decompose : Splits any representation that you have as matrices.

    Notes
    -----
    Physicists use this for theories that put all forces into one group. All largest Lie algebras inside with the same rank come out this way, when
    you take out an extended node that is a prime number of times in the highest root.

    Examples
    --------
    In the theory of Georgi and Glashow, SU(5) holds the strong force, SU(3), and the weak one, SU(2). These two hold all particles of a
    family, and the charges are -6 times their hypercharge:

    >>> branching_rule("A4", (0, 0, 0, 1), remove=3)
    <A2 x A1 x U(1): (3*, 1)[-2] + (1, 2)[3]>
    >>> branching_rule("A4", (0, 1, 0, 0), remove=3)
    <A2 x A1 x U(1): (3, 2)[-1] + (3*, 1)[4] + (1, 1)[-6]>

    E8 has D8 inside:

    >>> branching_rule("E8", (0, 0, 0, 0, 0, 0, 0, 1), remove=1, extended=True)
    <D8: (128) + (120)>
    """
    R = system if isinstance(system, RootSystem) else RootSystem(system)
    n = R.rank
    remove = _whole_number(remove, "remove")
    if not 1 <= remove <= n:
        raise ValueError(f"{R.name} has the nodes 1 to {n}")
    weights = R.weights(weight)
    simple = [r for i, r in enumerate(R.simple_roots()) if i != remove - 1]
    if extended:
        simple.append(tuple(-x for x in R.highest_root()))
    k = len(simple)
    # 2 (r, s) / (s, s) for these roots
    cartan = [[2 * R.inner(r, s) // R.length(s) for s in simple] for r in simple]
    factors, order, left = [], [], list(range(k))
    while left:
        part = [left.pop(0)]
        for i in part:
            new = [j for j in left if cartan[i][j]]
            part += new
            left = [j for j in left if j not in new]
        name, places = _recognized([[cartan[i][j] for j in part] for i in part])
        factors.append(name)
        order += [part[p] for p in places]
    systems = [RootSystem(name) for name in factors]
    # w(s) = 2 (w, s) / (s, s) for each of the new simple roots s
    roots = [simple[i] for i in order]
    lengths = [R.length(s) for s in roots]
    row = R._rows_of_inverse()
    bottom = 1
    for r in row:
        bottom = bottom * r[remove - 1].q // _gcd(bottom, r[remove - 1].q)
    charges = [r[remove - 1].p * (bottom // r[remove - 1].q) for r in row]            # of the fundamental weights
    shared = 0
    for c in charges:
        shared = _gcd(shared, c)
    left = {}
    for w, m in weights.items():
        new = tuple(2 * R._with_root(w, s) // size for s, size in zip(roots, lengths))
        if min(new, default=0) >= 0:
            charge = () if extended else (sum(x * c for x, c in zip(w, charges)) // shared,)
            left[new + charge] = left.get(new + charge, 0) + m
    parts = {}
    for w, m in _peeled(left, systems).items():
        split, at = [], 0
        for S in systems:
            split.append(w[at:at + S.rank])
            at += S.rank
        parts[tuple(split), None if extended else w[-1]] = m
    return Branching(factors, parts)


def _recognized(cartan):
    """(name, places): the root system with this Cartan matrix, and which row is which of its nodes."""
    n = len(cartan)
    smallest = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 6, "F": 4, "G": 2}
    largest = {"E": 8, "F": 4, "G": 2}
    for letter in "ABCDEFG":
        if not smallest[letter] <= n <= largest.get(letter, n):
            continue
        right = RootSystem(letter, n)._cartan
        if sorted(sorted(r) for r in right) != sorted(sorted(r) for r in cartan):
            continue

        def search(chosen):
            if len(chosen) == n:
                return chosen
            i = len(chosen)
            for p in range(n):
                if p not in chosen and all(cartan[p][q] == right[i][j] and cartan[q][p] == right[j][i] for j, q in enumerate(chosen)):
                    found = search(chosen + [p])
                    if found:
                        return found
            return None
        found = search([])
        if found:
            return f"{letter}{n}", found
    raise ArithmeticError("this isn't the Cartan matrix of a simple Lie algebra")
