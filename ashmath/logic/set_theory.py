"""The axioms of set theory (ZFC), and small worlds made only of sets to try them in."""

from collections import namedtuple

from .first_order import _all_names, _new_name, FirstOrderFormula
from .sets import _whole, subsets
from .structures import Structure

__all__ = ["zfc_axiom", "zfc_axioms", "PureSet", "von_neumann_universe"]

_AXIOMS = {
    "extensionality": ("Two sets with the same things in them are the same.",
                       "forall x, y: (forall z: z in x <-> z in y) -> x = y"),
    "foundation": ("Every set that isn't empty has something in it that shares nothing with it. "
                   "So no set is inside itself, and there are no endless chains downwards.",
                   "forall x: (exists y: y in x) -> (exists y in x: forall z in y: z not in x)"),
    "pairing": ("For any two things there is a set with just these two.",
                "forall x, y: exists p: forall z: z in p <-> z = x or z = y"),
    "union": ("For any set of sets there is a set of everything that is in one of them.",
              "forall A: exists U: forall x: x in U <-> (exists y in A: x in y)"),
    "power set": ("For any set there is a set of all its subsets.",
                  "forall x: exists P: forall y: y in P <-> (forall z in y: z in x)"),
    "infinity": ("There is a set with the empty set in it, and with x and {x} joined for every x in it. "
                 "So it is infinite.",
                 "exists I: (exists e in I: forall x: x not in e) and "
                 "(forall x in I: exists s in I: forall y: y in s <-> y in x or y = x)"),
    "choice": ("For any set of sets that aren't empty and have nothing in common, there is a set with just one "
               "thing from each.",
               "forall A: (forall x in A: exists y: y in x) and (forall x, y in A: x != y -> not (exists z: z in x and z in y))"
               " -> (exists C: forall x in A: exists! y: y in x and y in C)"),
}

_SCHEMAS = {
    "separation": "For any set A and any formula about x there is a set of just those x in A where it holds.",
    "replacement": "If a formula gives just one y for each x in a set A, then there is a set of all these y.",
}


class _Axiom(namedtuple("ZFCAxiom", "name about formula")):
    """An axiom: its name, what it says in words, and the formula."""

    __slots__ = ()

    def __repr__(self):
        return f"<{self.name}: {self.formula.symbols()}>"

    def __str__(self):
        return f"{self.name[0].upper()}{self.name[1:]}. {self.about}\n{self.formula.symbols()}"


def zfc_axiom(name, formula=None):
    """An axiom of set theory, as a formula and in words.

    ZFC, the axioms of Zermelo and Fraenkel with the axiom of choice, is what most of mathematics is built on.
    Everything is a set there, and the only sign is ``in``.

    Parameters
    ----------
    name : str
        "extensionality", "foundation", "pairing", "union", "power set", "infinity", "choice", "separation" or
        "replacement".
    formula : FirstOrderFormula or str, optional
        Only for the last two. They are infinitely many axioms, one for each formula. For separation it is
        about x, and for replacement about x and y. Other free variables can be any set.

    Returns
    -------
    ZFCAxiom
        It has ``.name``, ``.formula`` and ``.about``, which says it in words. print shows all three.

    Raises
    ------
    ValueError
        If there is no such axiom, or the formula is missing or not needed.

    See Also
    --------
    zfc_axioms : All of them that need no formula.
    von_neumann_universe : A small world of sets to try them in.

    Notes
    -----
    Books write some of these in other ways that mean the same, given the other axioms.

    Examples
    --------
    >>> print(zfc_axiom("pairing"))
    Pairing. For any two things there is a set with just these two.
    ∀x, y: ∃p: ∀z: z ∈ p ↔ z = x ∨ z = y
    >>> zfc_axiom("separation", "x not in x").formula
    FirstOrderFormula('forall A: exists B: forall x: x in B <-> x in A and x not in x')
    """
    if name not in _AXIOMS and name not in _SCHEMAS:
        raise ValueError(f"there is no axiom {name!r}. They are {', '.join([*_AXIOMS, *_SCHEMAS])}")
    if name in _AXIOMS:
        if formula is not None:
            raise ValueError(f"the axiom of {name} takes no formula")
        about, text = _AXIOMS[name]
        return _Axiom(name, about, FirstOrderFormula(text))
    if formula is None:
        raise ValueError(f"{name} is one axiom for each formula, so give one, such as "
                         + ("\"x not in x\"" if name == "separation" else "\"forall z: z in y <-> z = x\""))
    formula = FirstOrderFormula(formula)
    names = _all_names(formula._tree) | {"x", "y"}
    A = "A" if "A" not in names else _new_name("A", names)
    B = "B" if "B" not in names else _new_name("B", names)
    own = ("x",) if name == "separation" else ("x", "y")
    others = [n for n in formula.free if n not in own]
    front = "".join(f"forall {n}: " for n in others)
    if name == "separation":
        text = f"{front}forall {A}: exists {B}: forall x: x in {B} <-> x in {A} and ({formula})"
    else:
        text = (f"{front}forall {A}: (forall x in {A}: exists! y: {formula}) -> "
                f"(exists {B}: forall y: y in {B} <-> (exists x in {A}: {formula}))")
    return _Axiom(name, _SCHEMAS[name], FirstOrderFormula(text))


def zfc_axioms():
    """The seven axioms of set theory that are one formula each.

    Separation and replacement are missing, because they are one axiom for each formula. zfc_axiom gives those.

    Returns
    -------
    list of ZFCAxiom
        Each has ``.name``, ``.formula`` and ``.about``.

    See Also
    --------
    zfc_axiom : One axiom by its name.

    Notes
    -----
    No finite structure has all of them: infinity already needs infinitely many sets, and so do pairing and
    foundation together. So no program can check ZFC by trying it out.

    Examples
    --------
    Which of them hold in a world of 16 sets?

    >>> V = von_neumann_universe(4)
    >>> [axiom.name for axiom in zfc_axioms() if V.holds(axiom.formula)]
    ['extensionality', 'foundation', 'union', 'choice']
    """
    return [zfc_axiom(name) for name in _AXIOMS]


class PureSet(frozenset):
    """A set that is made only of sets, starting from the empty set ∅.

    Parameters
    ----------
    sets : iterable, optional
        What is in it: other PureSets, or lists and sets that can be made into some.

    Raises
    ------
    TypeError
        If something in it isn't a set.

    See Also
    --------
    von_neumann_universe : All sets that can be made in a few steps.
    zfc_axiom : The axioms about such sets.

    Notes
    -----
    It is a frozenset, so ``in``, ``|``, ``&``, ``-``, ``<=`` and len work.

    In set theory everything is a set. PureSet.number(n) is the usual way to make a whole number, as the set
    of all smaller ones, and PureSet.pair(a, b) is an ordered pair.

    Examples
    --------
    >>> PureSet()
    ∅
    >>> PureSet([[], [[]]])
    {∅, {∅}}
    >>> PureSet.number(3)
    {∅, {∅}, {∅, {∅}}}
    >>> PureSet.number(2) in PureSet.number(3), PureSet.number(3).is_number()
    (True, True)
    >>> PureSet([[]]).power_set()
    {∅, {∅}}
    """

    __slots__ = ()

    def __new__(cls, sets=()):
        if isinstance(sets, PureSet):
            return sets
        if isinstance(sets, str):
            raise TypeError("a PureSet can only have sets in it, not text")
        made = []
        for x in sets:
            if not isinstance(x, (PureSet, set, frozenset, list, tuple)):
                raise TypeError(f"a PureSet can only have sets in it, not {x!r}")
            made.append(PureSet(x))
        return super().__new__(cls, made)

    @classmethod
    def number(cls, n):
        """The whole number n as a set: 0 is ∅, and n + 1 has everything in n and n itself."""
        if _whole(n, "n") < 0:
            raise ValueError("n can't be below 0")
        found = cls()
        for _ in range(n):
            found = found.successor()
        return found

    @classmethod
    def pair(cls, a, b):
        """The ordered pair (a, b) as the set {{a}, {a, b}}, as Kuratowski defined it."""
        a, b = cls(a), cls(b)
        return cls([cls([a]), cls([a, b])])

    def successor(self):
        """This set with itself added: x and {x} joined."""
        return PureSet([*self, self])

    def power_set(self):
        """The set of all its subsets."""
        return PureSet(map(PureSet, subsets(self)))

    def union(self, *others):
        """Everything in this one or in the others. Without others, it is what is in the sets in this one."""
        if not others:
            return PureSet(x for inner in self for x in inner)
        return PureSet(frozenset.union(self, *map(PureSet, others)))

    def rank(self):
        """How many steps it takes to make it: 0 for ∅, and otherwise one more than the most of any set in it."""
        return max((x.rank() + 1 for x in self), default=0)

    def is_transitive(self):
        """Is everything in its sets also in the set itself?"""
        return all(x <= self for x in self)

    def is_number(self):
        """Is it one of the whole numbers that number(n) gives?"""
        return self == PureSet.number(len(self)) if self.rank() == len(self) else False

    def __or__(self, other):
        return self.union(other) if isinstance(other, (set, frozenset)) else NotImplemented

    __ror__ = __or__

    def __and__(self, other):
        return PureSet(frozenset.__and__(self, other)) if isinstance(other, (set, frozenset)) else NotImplemented

    __rand__ = __and__

    def __sub__(self, other):
        return PureSet(frozenset.__sub__(self, other)) if isinstance(other, (set, frozenset)) else NotImplemented

    def __xor__(self, other):
        return PureSet(frozenset.__xor__(self, other)) if isinstance(other, (set, frozenset)) else NotImplemented

    __rxor__ = __xor__

    def _order(self):
        """For showing the smaller ones first."""
        return self.rank(), len(self), sorted(x._order() for x in self)

    def __repr__(self):
        return "{" + ", ".join(map(repr, sorted(self, key=PureSet._order))) + "}" if self else "∅"

    __str__ = __repr__

    def __reduce__(self):      # for pickle and copy
        return PureSet, (list(self),)


def von_neumann_universe(n):
    """All sets that can be made from nothing in n steps, as a Structure with the sign ``in``.

    The first step gives the empty set, and each later one all sets of what is there already.

    Parameters
    ----------
    n : int
        How many steps, from 1 to 4. That gives 1, 2, 4 or 16 sets. A fifth step would have 65536, too many
        to check formulas in.

    Returns
    -------
    Structure
        Its things are PureSets.

    Raises
    ------
    ValueError
        If n isn't from 1 to 4.

    See Also
    --------
    zfc_axioms : What to try in it.
    PureSet : One such set.

    Examples
    --------
    >>> V = von_neumann_universe(3)
    >>> V.items
    (∅, {∅}, {{∅}}, {∅, {∅}})

    There is no set of all its sets, or of all those that aren't in themselves:

    >>> V.holds("exists y: forall x: x in y"), V.holds("exists y: forall x: x in y <-> x not in x")
    (False, False)

    Pairing fails, because this pair isn't there yet:

    >>> V.counterexample(zfc_axiom("pairing").formula)
    {'x': ∅, 'y': {{∅}}}
    """
    if not 1 <= _whole(n, "n") <= 4:
        raise ValueError("n must be from 1 to 4")
    now = PureSet()
    for _ in range(n):
        now = now.power_set()
    return Structure(sorted(now, key=PureSet._order), {"in": lambda a, b: a in b})
