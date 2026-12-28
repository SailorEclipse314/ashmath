"""Characters that come from a character of a smaller group."""

from ..abstract_algebra.characters import Character
from ..abstract_algebra.groups import Group

__all__ = ["monomial_source", "primitive_source", "is_monomial_group"]


def _irreducible(chi):
    if not isinstance(chi, Character):
        raise TypeError("this needs a Character, like G.character_table()[1]")
    if not chi.is_irreducible():
        raise ValueError("this needs an irreducible character")
    return chi


def _from(chi, H, degree):
    """A character of H with this degree that gives chi when it is induced, or None.

    By Frobenius, chi is in the induced character if the other one is in chi on H. If the degrees fit too, they are the same."""
    G = chi.group
    if H.order() * chi.degree != G.order() * degree:
        return None
    if H is G:
        return chi
    below = G.character_table().restricted(H, chi)
    return next((psi for psi in H.character_table() if psi.degree == degree and below.inner(psi)), None)


def monomial_source(chi):
    """A subgroup with a character of degree 1 that gives this character when it is induced.

    Parameters
    ----------
    chi : Character
        An irreducible character of a finite group.

    Returns
    -------
    (Group, Character) or None
        The subgroup and its character, or None if there is none.

    Raises
    ------
    TypeError
        If chi isn't a Character.
    ValueError
        If chi isn't irreducible, or if the group is too large to find its subgroups.

    See Also
    --------
    is_monomial_group : Is there one for all characters?
    primitive_source : If there is none, the smallest that you can get.
    CharacterTable.induced : Induces a character.

    Notes
    -----
    With such a subgroup there is a basis where the matrix of each element has a single number in each row and column.

    Examples
    --------
    >>> G = symmetric_group(4)
    >>> H, psi = monomial_source(G.character_table()[3])
    >>> H.describe(), psi
    ('D4', <character 1 1 -1 1 -1>)
    >>> G.character_table().induced(H, psi) == G.character_table()[3]
    True
    >>> print(monomial_source(special_linear_group(2, 3).character_table()[3]))
    None
    """
    chi = _irreducible(chi)
    G = chi.group
    if chi.degree == 1:
        return G, chi
    for H in G.subgroups(conjugate=False):
        psi = _from(chi, H, 1)
        if psi is not None:
            return H, psi
    return None


def primitive_source(chi):
    """The smallest subgroup on one way down from which this character is induced.

    Parameters
    ----------
    chi : Character
        An irreducible character of a finite group.

    Returns
    -------
    (Group, Character)
        A subgroup and a character of it that gives chi when it is induced, and that isn't induced from any smaller subgroup. If the subgroup is the
        whole group, chi itself is primitive.

    Raises
    ------
    TypeError
        If chi isn't a Character.
    ValueError
        If chi isn't irreducible, or if the group is too large to find its subgroups.

    See Also
    --------
    monomial_source : Only looks for characters of degree 1.
    CliffordTheory : If a character isn't a multiple of one character on some normal subgroup, it isn't primitive.

    Examples
    --------
    >>> G = special_linear_group(2, 3)
    >>> [primitive_source(chi)[0].order() for chi in G.character_table()]
    [24, 24, 24, 24, 24, 24, 8]
    """
    chi = _irreducible(chi)
    H, psi = chi.group, chi
    while psi.degree > 1:
        for M in H._maximal_classes():
            index = H.order() // M.order()
            smaller = _from(psi, M, psi.degree // index) if psi.degree % index == 0 else None
            if smaller is not None:
                H, psi = M, smaller
                break
        else:
            break
    return H, psi


def is_monomial_group(group):
    """Does each irreducible character come from a character of degree 1 of some subgroup?

    Parameters
    ----------
    group : Group
        A finite group.

    Returns
    -------
    bool
        True if it is a monomial group, also called an M-group.

    Raises
    ------
    TypeError
        If it isn't a group.
    ValueError
        If the group is too large to find its subgroups.

    See Also
    --------
    monomial_source : The subgroup for a single character.
    Group.is_solvable : True for all monomial groups (Taketa's theorem).
    Group.is_nilpotent : All nilpotent groups are monomial.

    Examples
    --------
    >>> is_monomial_group(symmetric_group(4)), is_monomial_group(special_linear_group(2, 3)), is_monomial_group(alternating_group(5))
    (True, False, False)
    """
    if not isinstance(group, Group):
        raise TypeError("this needs a finite group")
    if not group.is_solvable():
        return False
    return group.is_nilpotent() or all(monomial_source(chi) is not None for chi in group.character_table())
