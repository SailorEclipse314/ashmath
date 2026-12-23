"""Ready-made groups."""

from ..core.precision import _whole_number
from ..number_theory.arithmetic_functions import gcd
from ..number_theory.primes import isprime
from .groups import Group, Homomorphism, Pair
from .permutation_groups import PermutationGroup
from .permutations import Permutation

__all__ = ["symmetric_group", "alternating_group", "cyclic_group", "dihedral_group",
           "dicyclic_group", "quaternion_group", "klein_four_group", "abelian_group",
           "units_group", "general_linear_group", "special_linear_group",
           "projective_special_linear_group", "heisenberg_group", "mathieu_group",
           "direct_product", "semidirect_product", "rubiks_cube_group"]


def _size(n, what, least=1):
    n = _whole_number(n, what)
    if n < least:
        raise ValueError(f"{what} needs a whole number from {least} up, not {n}")
    return n


def _range_cycle(first, last):
    return Permutation(tuple(range(first, last + 1)))


def symmetric_group(n):
    """S_n: all n! permutations of 1, ..., n."""
    n = _size(n, "symmetric_group", 0)
    generators = [_range_cycle(1, n), Permutation((1, 2))][:max(n - 1, 0)]
    return PermutationGroup(*generators, name=f"S{n}")


def alternating_group(n):
    """A_n: the n!/2 even permutations of 1, ..., n."""
    n = _size(n, "alternating_group", 0)
    if n < 3:
        return PermutationGroup(name=f"A{n}")
    long = _range_cycle(1, n) if n % 2 else _range_cycle(2, n)
    return PermutationGroup(Permutation((1, 2, 3)), long, name=f"A{n}")


def cyclic_group(n):
    """C_n: the turns of n points in a circle."""
    n = _size(n, "cyclic_group")
    return PermutationGroup(_range_cycle(1, n), name=f"C{n}")


def dihedral_group(n):
    """D_n: the 2n turns and reflections of a regular polygon with n corners."""
    n = _size(n, "dihedral_group")
    if n == 1:
        return PermutationGroup(Permutation((1, 2)), name="D1")
    if n == 2:
        return PermutationGroup(Permutation((1, 2)), Permutation((3, 4)), name="D2")
    flip = Permutation([1] + list(range(n, 1, -1)))
    return PermutationGroup(_range_cycle(1, n), flip, name=f"D{n}")


def dicyclic_group(n):
    """Dic_n, of order 4n: made by a and x with a**(2n) = 1, x**2 = a**n and
    x**-1 * a * x = a**-1. Dic_2 is the quaternion group."""
    n = _size(n, "dicyclic_group", 2)
    # its elements a**k and a**k x, moved by multiplication from the left
    m = 2 * n
    a = [(k + 1) % m + 1 for k in range(m)] + [(k + 1) % m + m + 1 for k in range(m)]
    x = [-k % m + m + 1 for k in range(m)] + [(n - k) % m + 1 for k in range(m)]
    return PermutationGroup(Permutation(a), Permutation(x),
                            name=f"Q{4 * n}" if n & (n - 1) == 0 else f"Dic{n}")


def quaternion_group():
    """Q_8 = {1, -1, i, -i, j, -j, k, -k}, with i**2 = j**2 = k**2 = ijk = -1."""
    return dicyclic_group(2)


def klein_four_group():
    """V_4 = {1, (1 2)(3 4), (1 3)(2 4), (1 4)(2 3)}, isomorphic to C2 x C2."""
    return PermutationGroup(Permutation((1, 2), (3, 4)), Permutation((1, 3), (2, 4)), name="V4")


def abelian_group(*orders):
    """The product of cyclic groups of these orders: abelian_group(2, 4) is C2 x C4."""
    generators, start = [], 1
    for n in orders:
        n = _size(n, "abelian_group")
        generators.append(_range_cycle(start, start + n - 1))
        start += n
    return PermutationGroup(*generators, name=" x ".join(f"C{n}" for n in orders) or "1")


def units_group(n):
    """The numbers modulo n that have an inverse, with multiplication."""
    from .rings import IntegersMod
    n = _size(n, "units_group")
    R = IntegersMod(n)
    if n == 1:
        return Group(identity=R(0), name="units of Z/1")
    G = Group(identity=R(1))
    for a in range(2, n):
        if gcd(a, n) == 1 and R(a) not in G:
            G = Group(*G.generators, R(a), identity=R(1))
    G.name = f"units of Z/{n}"
    return G


def _matrices(n, q):
    from .rings import MatrixRing
    from .fields import GF
    F = GF(q)
    return F, MatrixRing(F, _size(n, "a matrix group"))


def _elementary(F, M, i, j, x):
    n = M.n
    return M([[1 if r == c else x if (r, c) == (i, j) else 0 for c in range(n)] for r in range(n)])


def special_linear_group(n, q):
    """SL(n, q): the n x n matrices with determinant 1 over the field with q
    elements."""
    F, M = _matrices(n, q)
    # 1 + x e_ij for neighbours i, j and x in a basis of the field
    basis = [F.generator ** k for k in range(F.degree)] if F.degree > 1 else [F(1)]
    generators = [_elementary(F, M, i, j, x) for x in basis for k in range(n - 1)
                  for i, j in ((k, k + 1), (k + 1, k))]
    return Group(*generators, identity=M.one, name=f"SL({n}, {q})")


def general_linear_group(n, q):
    """GL(n, q): the n x n matrices with an inverse over the field with q
    elements."""
    F, M = _matrices(n, q)
    generators = special_linear_group(n, q).generators
    if q > 2:
        g = F.primitive_element()
        generators = [M([[(g if r == 0 else 1) if r == c else 0 for c in range(n)]
                         for r in range(n)])] + generators
    generators = [M(g) for g in generators]
    return Group(*generators, identity=M.one, name=f"GL({n}, {q})")


def projective_special_linear_group(n, q):
    """PSL(n, q): SL(n, q) modulo the multiples of 1, as permutations of the
    points of projective space. It is simple, except for PSL(2, 2) and
    PSL(2, 3)."""
    F, M = _matrices(n, q)
    n = M.n
    if n < 2:
        return PermutationGroup(name=f"PSL({n}, {q})")
    points = []
    for lead in range(n):                                  # first entry that isn't 0 is 1
        tails = [[]]
        for _ in range(n - lead - 1):
            tails = [t + [x] for t in tails for x in F.elements()]
        points += [tuple([F(0)] * lead + [F(1)] + t) for t in tails]
    places = {p: i for i, p in enumerate(points)}

    def moved(g):
        images = []
        for p in points:
            v = [sum((g[r, c] * p[c] for c in range(n)), F(0)) for r in range(n)]
            lead = next(x for x in v if x)
            images.append(places[tuple(x / lead for x in v)] + 1)
        return Permutation(images)
    return PermutationGroup(*[moved(g) for g in special_linear_group(n, q).generators],
                            name=f"PSL({n}, {q})")


def heisenberg_group(p):
    """The upper triangular 3 x 3 matrices modulo p with 1s on the diagonal:
    p**3 elements."""
    from .rings import IntegersMod, MatrixRing
    p = _size(p, "heisenberg_group", 2)
    M = MatrixRing(IntegersMod(p), 3)
    return Group(M([[1, 1, 0], [0, 1, 0], [0, 0, 1]]), M([[1, 0, 0], [0, 1, 1], [0, 0, 1]]),
                 identity=M.one, name=f"Heisenberg({p})")


def mathieu_group(n):
    """The Mathieu groups M_11, M_12, M_22, M_23 and M_24, the first sporadic
    simple groups that were found."""
    P = Permutation
    if n == 11 or n == 12:
        a = _range_cycle(1, 11)
        b = P((3, 7, 11, 8), (4, 10, 5, 6))
        c = P((1, 12), (2, 11), (3, 6), (4, 8), (5, 9), (7, 10))
        return PermutationGroup(*[a, b, c][:n - 9], name=f"M{n}")
    if n == 22:
        return PermutationGroup(*mathieu_group(24).stabilizer(23, 24).generators, name="M22")
    if n == 23 or n == 24:
        a = _range_cycle(1, 23)
        b = P((3, 17, 10, 7, 9), (4, 13, 14, 19, 5), (8, 18, 11, 12, 23), (15, 20, 22, 21, 16))
        c = P((1, 24), (2, 23), (3, 12), (4, 16), (5, 18), (6, 10), (7, 20), (8, 14),
              (9, 21), (11, 17), (13, 22), (15, 19))
        return PermutationGroup(*[a, b, c][:n - 21], name=f"M{n}")
    raise ValueError("the Mathieu groups are M11, M12, M22, M23 and M24")


def rubiks_cube_group():
    """The group of a Rubik's cube: its generators turn the up, left, front,
    right, back and down face, and move the 48 stickers that aren't centers."""
    P = Permutation
    return PermutationGroup(
        P((1, 3, 8, 6), (2, 5, 7, 4), (9, 33, 25, 17), (10, 34, 26, 18), (11, 35, 27, 19)),
        P((9, 11, 16, 14), (10, 13, 15, 12), (1, 17, 41, 40), (4, 20, 44, 37), (6, 22, 46, 35)),
        P((17, 19, 24, 22), (18, 21, 23, 20), (6, 25, 43, 16), (7, 28, 42, 13), (8, 30, 41, 11)),
        P((25, 27, 32, 30), (26, 29, 31, 28), (3, 38, 43, 19), (5, 36, 45, 21), (8, 33, 48, 24)),
        P((33, 35, 40, 38), (34, 37, 39, 36), (3, 9, 46, 32), (2, 12, 47, 29), (1, 14, 48, 27)),
        P((41, 43, 48, 46), (42, 45, 47, 44), (14, 22, 30, 38), (15, 23, 31, 39),
          (16, 24, 32, 40)), name="Rubik's cube group")


def direct_product(*groups):
    """The direct product: lists of one element from each group, multiplied one
    by one. Also written G * H."""
    if not groups or not all(isinstance(G, Group) for G in groups):
        raise TypeError("direct_product needs groups")
    names = [G.name for G in groups]
    name = " x ".join(f"({n})" if ":" in n else n for n in names) if all(names) else None
    if all(isinstance(G, PermutationGroup) for G in groups):
        # move the points of each group behind those of the ones before
        generators, start = [], 0
        for G in groups:
            generators += [Permutation(*[tuple(i + start for i in c) for c in g.cycles()])
                           for g in G.generators]
            start += G.degree
        return PermutationGroup(*generators, name=name)
    one = [G.identity for G in groups]
    generators = [Pair(tuple(one[:i] + [g] + one[i + 1:]))
                  for i, G in enumerate(groups) for g in G.generators]
    return Group(*generators, identity=Pair(tuple(one)), name=name)


def semidirect_product(N, H, action):
    """The semidirect product N : H, the pairs (n, h) with
    (n1, h1) * (n2, h2) = (n1 * action(h1)(n2), h1 * h2).

    action(h) is an automorphism of N, as a function, for each h in H, with
    action(h1 * h2) = action(h1) after action(h2). Or give a list with one for
    each generator of H:

        C7, C3 = cyclic_group(7), cyclic_group(3)
        semidirect_product(C7, C3, [lambda x: x**2])       # order 21
    """
    given = action if isinstance(action, (list, tuple)) else [action(h) for h in H.generators]
    if len(given) != len(H.generators):
        raise ValueError(f"this needs {len(H.generators)} automorphisms, one for each "
                         f"generator of H")
    maps = []
    for f in given:
        f = Homomorphism(N, N, [f(x) for x in N.generators]) \
            if not isinstance(f, Homomorphism) else f
        if not f.is_isomorphism():
            raise ValueError("each h must act as an automorphism of N")
        maps.append(f)
    if any(any(f(x) != g(x) for x in N.elements()) for f, g in zip(maps, given)):
        raise ValueError("each h must act as an automorphism of N")
    # what every element of H does, by the way it was reached
    _, _, columns, reached = H._list()
    acts = [N.homomorphism(N, N.generators)]
    for r in reached[1:]:
        acts.append(acts[r[0]] * maps[r[1]])
    for c, f in zip(columns, maps):
        for x in range(H.order()):
            if acts[c[x]]._places != [acts[x]._places[y] for y in f._places]:
                raise ValueError("this is not an action: action(a * b) must be action(a) "
                                 "after action(b)")

    def act(h):
        return acts[H._place(h)]
    generators = [Pair((n, H.identity), act) for n in N.generators] \
        + [Pair((N.identity, h), act) for h in H.generators]
    return Group(*generators, identity=Pair((N.identity, H.identity), act))
