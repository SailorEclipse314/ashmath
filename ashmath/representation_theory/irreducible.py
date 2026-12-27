"""The matrices of the irreducible representations of any finite group.

Dixon's method: if a character chi has a character l of degree 1 of some subgroup H exactly once in it, then there is only one line in the
representation where each h in H is the number l(h). Let v be on it, and P the projection to it. Then

    a(g) = tr(V(g) P) = the average over H of l(h^-1) chi(g h)

is known without V. For elements s_1, s_2, ... such that the vectors s_j v are a basis, the matrix of g in this basis is M^-1 A,
where A[i][j] = a(s_i^-1 g s_j), and M is the same for g = 1.
"""

from ..abstract_algebra.characters import Character
from ..abstract_algebra.groups import Group
from ..abstract_algebra.modular import primitive_root
from ..number_theory.primes import isprime
from .exact_matrices import _inverse, _multiply, _smallest_field
from .representations import GroupRepresentation

__all__ = ["irreducible_representations", "representation_from_character"]


def _subgroups_to_try(G):
    """Subgroups of different kinds, the small ones first."""
    if G.order() <= 400:
        yield from sorted(G.subgroups(), key=lambda H: H.order())
        return
    for c in G.conjugacy_classes():
        yield G.subgroup(c[0])
    p, n = 2, G.order()
    while n > 1:
        if n % p == 0:
            P = G.sylow_subgroup(p)
            yield P
            yield G.normalizer(P)
            while n % p == 0:
                n //= p
        p += 1
    yield from sorted(G.subgroups(), key=lambda H: H.order())


def _seed(chi):
    """(field, values of chi for the classes, [(place of h, l(h^-1)), ...]) for the best H and l."""
    G, roots = chi.group, chi._roots
    # for counting, a root of unity modulo a prime will do
    p = roots.n + 1
    while not isprime(p) or p < 10000:
        p += roots.n
    z = pow(primitive_root(p), (p - 1) // roots.n, p)

    def modulo(v, step=1):
        return sum(c * pow(z, step * k, p) for k, c in enumerate(v)) % p
    known, of = [modulo(v) for v in chi._values], G._classes()[1]
    own, values = _smallest_field([(roots.n, v) for v in chi._values])
    best = None
    for H in _subgroups_to_try(G):
        places = [G._place(h) for h in H.elements()]
        if len(places) == 1:
            continue
        for k, l in enumerate(H.character_table()):
            if l.degree > 1:
                break
            inner = l._roots
            step, classes = roots.n // inner.n, H._classes()[1]
            ways = [modulo(v, step) for v in l.conjugate()._values]
            count = sum(known[of[g]] * ways[classes[i]] for i, g in enumerate(places)) * pow(len(places), p - 2, p) % p
            if count != 1:
                continue
            K, found = _smallest_field([(roots.n, v) for v in chi._values] + [(inner.n, v) for v in l.conjugate()._values])
            size = 1 if own == K else K.degree
            if best is None or size < best[0]:
                m = len(chi._values)
                best = size, K, found[:m], [(g, found[m + classes[i]]) for i, g in enumerate(places)]
            if K == own:
                return best[1:]
    if best is None:
        raise ValueError(f"no subgroup has a character of degree 1 exactly once in {chi!r}, so this method can't find its matrices")
    return best[1:]


def representation_from_character(chi):
    """The matrices of a representation with this character.

    Parameters
    ----------
    chi : Character
        A character of a finite group. If it isn't irreducible, the matrices consist of blocks.

    Returns
    -------
    GroupRepresentation
        The representation. Its matrices have fractions or sums of roots of unity as entries, and the field is as small as this method finds.

    Raises
    ------
    ValueError
        If chi isn't the character of a representation, or (which is rare) if the method doesn't work for it.

    See Also
    --------
    irreducible_representations : All of them.
    CharacterTable : Where to get characters.
    GroupRepresentation.character : The opposite.

    Notes
    -----
    It looks for a subgroup with a character of degree 1 that is in chi exactly once (Dixon's method). No representation is stored for
    any group: they are all worked out.

    Examples
    --------
    >>> G = alternating_group(4)
    >>> V = representation_from_character(G.character_table()[3])
    >>> V.dimension, V.field
    (3, QQ)
    >>> V(Permutation((1, 2), (3, 4)))
    [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
    """
    if not isinstance(chi, Character):
        raise TypeError("this needs a Character, like G.character_table()[1]")
    G = chi.group
    known = G._known("representations", dict)
    if chi._values in known:
        return known[chi._values]
    counts = chi.decompose()
    if any(not isinstance(m, int) or m < 0 for m in counts) or not any(counts):
        raise ValueError("this isn't the character of a representation")
    if sum(counts) > 1:
        out = None
        for psi, m in zip(G.character_table(), counts):
            for _ in range(m):
                V = representation_from_character(psi)
                out = V if out is None else out + V
        return out
    if chi.degree == 1:
        K, values = _smallest_field([(chi._roots.n, v) for v in chi._values])
        of = G._classes()[1]
        V = GroupRepresentation._make(G, K, 1, [((values[of[G._place(g)]],),) for g in G.generators])
    else:
        V = _dixon(G, chi)
    known[chi._values] = V
    return V


def _dixon(G, chi):
    K, values, line = _seed(chi)
    of, d, found = G._classes()[1], chi.degree, {}
    share = K._inverse(K._read(len(line)))

    def a(g):
        if g not in found:
            total = K._zero
            for h, c in line:
                x = values[of[G._product(g, h)]]
                if x != K._zero:
                    total = K._add(total, K._mul(c, x))
            found[g] = K._mul(share, total)
        return found[g]
    # the vectors s_j v, until there are d independent ones. The matrix a(s_i^-1 s_j) shows if they are
    chosen, back, rows = [0], [0], None
    steps = [G._place(g) for g in G.generators]
    for s in chosen:
        for g in steps:
            if len(chosen) == d:
                break
            new = G._product(g, s)
            others, theirs = chosen + [new], back + [G._inverse(new)]
            M = [[a(G._product(x, y)) for y in others] for x in theirs]
            if _inverse(K, M) is not None:
                chosen.append(new)
                back.append(theirs[-1])
    rows = _inverse(K, [[a(G._product(x, y)) for y in chosen] for x in back])
    out = [_multiply(K, rows, [[a(G._product(G._product(x, g), y)) for y in chosen] for x in back]) for g in steps]
    return GroupRepresentation._make(G, K, d, out)


def irreducible_representations(group):
    """All irreducible representations of a finite group, as matrices.

    Parameters
    ----------
    group : Group
        The group.

    Returns
    -------
    list of GroupRepresentation
        One for each row of the character table, in the same order.

    Raises
    ------
    ValueError
        If the method doesn't work for one of them, which is rare.

    See Also
    --------
    representation_from_character : Only one of them.
    specht_representation : Quicker for symmetric groups.
    CharacterTable : Their characters.

    Notes
    -----
    The squares of their dimensions add up to the order of the group. The matrices aren't unitary in general, as that needs square roots:
    ``V.matrix(g, unitary=True)`` has unitary ones.

    Examples
    --------
    >>> G = dihedral_group(4)
    >>> [V.dimension for V in irreducible_representations(G)]
    [1, 1, 1, 1, 2]
    >>> V = irreducible_representations(G)[4]
    >>> [V(g) for g in G.generators]
    [[[0, -1], [1, 0]], [[1, 0], [0, -1]]]
    """
    if not isinstance(group, Group):
        raise TypeError("this needs a finite group")
    return [representation_from_character(chi) for chi in group.character_table()]
