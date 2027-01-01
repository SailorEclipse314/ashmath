"""Paraconsistent logics, where a contradiction doesn't prove everything."""

from ..logic.forms import _names_in
from ..logic.propositions import Proposition
from ..logic.reading import _read, _write
from .proof_trees import ProofTree

__all__ = ["ParaconsistentLogic"]

# ---------------------------------------------------------------------------
# All these logics are decided in the same way. (True, A) says that A holds, and (False, A) that it doesn't. In these logics A and "not A" can both
# hold, so (True, "not A") is something else than (False, A). To see if something follows, we look for a case where the premises hold and the
# conclusion doesn't. _cases says what a statement with a sign means for smaller ones: a list of cases, where each is a list of what must then be so. If every
# case ends with (True, A) and (False, A) for the same A, there is no such case, and this is the proof.
#
# The logics only differ in _cases. There are two kinds:
#
#     _TABLES   the value of a statement only depends on those of its parts
#     _LOOSE    "not A" can hold or not if A holds, whatever the parts of A are like. Each logic then asks for some more
# ---------------------------------------------------------------------------

_TABLES = ("FDE", "LP", "RM3", "LFI1", "P1")
_LOOSE = ("mbC", "bC", "Ci", "C1")
_WITH_SIGN = ("LFI1", "P1", *_LOOSE)                       # those that can say that something is consistent
_OTHER_NAMES = {"PRIEST": "LP", "BELNAP": "FDE", "J3": "LFI1", "SETTE": "P1", "DA COSTA": "C1"}
_MOST_STEPS = 200_000


def _not(a):
    return ("not", a)


def _core(tree, logic):
    """The statement with only the signs that _cases knows."""
    op = tree[0]
    if op in ("var", "true", "false"):
        return tree
    parts = [_core(part, logic) for part in tree[1:]]
    if op == "@":
        if logic not in _WITH_SIGN:
            raise ValueError(f"{logic} can't say that something is consistent. Those that can are {', '.join(_WITH_SIGN)}")
        return _not(("and", parts[0], _not(parts[0]))) if logic == "C1" else ("@", *parts)
    if op in ("<->", "xor"):
        a, b = parts
        if op == "xor":
            return ("and", ("or", a, b), _not(("and", a, b)))
        return ("and", ("->", a, b), ("->", b, a))
    return (op, *parts)


def _cases(logic, holds, tree):
    """What it means that a statement holds, or that it doesn't: a list of cases, each with a list of (holds, statement). None if it can't be said with
    smaller ones."""
    op = tree[0]
    if op == "var":
        return None
    if op in ("true", "false"):
        return [[]] if holds == (op == "true") else []
    a, b = tree[1], tree[-1]
    if op == "and":
        return [[(True, a), (True, b)]] if holds else [[(False, a)], [(False, b)]]
    if op == "or":
        return [[(True, a)], [(True, b)]] if holds else [[(False, a), (False, b)]]
    if op == "->":
        if logic in ("LP", "FDE"):                         # not a or b
            return [[(True, _not(a))], [(True, b)]] if holds else [[(False, _not(a)), (False, b)]]
        if logic == "RM3":                                 # also from "not b" to "not a"
            if holds:
                return [[(False, a), (True, _not(a))], [(False, a), (False, _not(b))], [(True, b), (True, _not(a))], [(True, b), (False, _not(b))]]
            return [[(True, a), (False, b)], [(False, _not(a)), (True, _not(b))]]
        return [[(False, a)], [(True, b)]] if holds else [[(True, a), (False, b)]]
    if op == "@":
        if holds:
            return [[(False, a)], [(False, _not(a))]]
        return None if logic in ("mbC", "bC") else [[(True, a), (True, _not(a))]]
    # Now it is "not x".
    x, kind = a, a[0]
    if kind in ("true", "false"):
        return [[]] if holds == (kind == "false") else []
    if kind == "var":
        return None if holds or logic == "FDE" else [[(True, x)]]
    a, b = x[1], x[-1]
    if logic == "P1":
        return [[(not holds, x)]]
    if logic in _LOOSE:
        if not holds:
            return [[(True, x)]]
        if kind == "not" and logic != "mbC":
            return [[(True, a)]]
        if kind == "@" and logic == "Ci":
            return [[(True, a), (True, _not(a))]]
        if logic != "C1":
            return None
        if kind == "and" and b == _not(a):                 # "a is consistent"
            return [[(False, a)], [(False, b)]]
        return [[(False, x)], [(True, a), (True, _not(a))], [(True, b), (True, _not(b))]]
    if kind == "not":
        return [[(holds, a)]]
    if kind == "@":
        return [[(True, a), (True, _not(a))]] if holds else [[(False, a)], [(False, _not(a))]]
    if kind == "->":
        return [[(True, a), (True, _not(b))]] if holds else [[(False, a)], [(False, _not(b))]]
    if (kind == "and") == holds:
        return [[(holds, _not(a))], [(holds, _not(b))]]
    return [[(holds, _not(a)), (holds, _not(b))]]


class _Search:
    """Goes through all cases. usual has statements that must be as in ordinary logic: they hold, or their opposite does, but not both."""

    def __init__(self, logic, usual=()):
        self.logic, self.left = logic, _MOST_STEPS
        self.usual = [[[(True, a), (False, _not(a))], [(False, a), (True, _not(a))]] for a in usual]

    def go(self, known, todo, waiting):
        """(a case where all this is possible, as a dict, None), or (None, a proof that there is none). known has the statements with their sign, todo
        what is new, and waiting pairs of what has several cases and where it comes from. A proof is (what is new, where it comes from, proofs)."""
        known, waiting, todo = dict(known), list(waiting), list(todo)
        steps = []
        while True:
            while todo:
                (holds, a), source = todo.pop()
                self.left -= 1
                if self.left < 0:
                    raise ValueError("this takes too many steps")
                if a in known:
                    if known[a] != holds:
                        steps.append(((holds, a), source))
                        return None, (steps, "contradiction", a, ())
                    continue
                known[a] = holds
                steps.append(((holds, a), source))
                found = _cases(self.logic, holds, a)
                if found is None:
                    continue
                if not found:
                    return None, (steps, "contradiction", a, ())
                if len(found) == 1:
                    todo += [(new, (holds, a)) for new in reversed(found[0])]
                else:
                    waiting.append((found, (holds, a)))
            # Of what is left, take first what has the fewest cases that are still possible.
            best = None
            for k, (found, source) in enumerate(waiting):
                if any(all(known.get(a) == holds for holds, a in case) for case in found):
                    continue                               # it is so already
                possible = sum(all(known.get(a, holds) == holds for holds, a in case) for case in found)
                if best is None or possible < best[0]:
                    best = possible, k
            if best is None:
                return known, None
            found, source = waiting.pop(best[1])
            proofs = []
            for case in found:
                answer, proof = self.go(known, [(new, source) for new in reversed(case)], waiting)
                if proof is None:
                    return answer, None
                proofs.append(proof)
            return None, (steps, "cases", source, tuple(proofs))


class ParaconsistentLogic:
    """A logic where not everything follows from a contradiction.

    Parameters
    ----------
    name : str
        One of these:

        ===========  ==============================================================================================
        ``"LP"``     Priest's logic of paradox: a statement can be true, false or both
        ``"FDE"``    Belnap's and Dunn's logic: it can also be neither
        ``"RM3"``    as LP, with a stronger ``->`` that also goes from "not q" to "not p". A relevant logic
        ``"LFI1"``   as LP, with a ``->`` that you can use, and with ``@``
        ``"P1"``     Sette's logic: only variables can be both true and false
        ``"mbC"``    "p or not p" always holds, and nothing else is asked of "not"
        ``"bC"``     the same, and "not not p" gives p
        ``"Ci"``     the same, and "not @p" gives p and not p
        ``"C1"``     da Costa's first logic. Here ``@p`` is short for "not (p and not p)", and if p and q are consistent, so is what
                     is made of them
        ===========  ==============================================================================================

    Raises
    ------
    ValueError
        If there is no such logic.

    See Also
    --------
    RelevantFormula : Another way out: p must have something to do with q for "p -> q".
    ManyValuedLogic : Truth tables for LP ("priest"), FDE ("belnap") and your own values.
    Proposition : Ordinary logic.

    Notes
    -----
    In ordinary logic "p and not p" proves every q. So one mistake in a collection of facts makes it useless. In these logics it stays where it is.

    Statements are written as for a Proposition. In some logics ``@p`` (or ``∘p``) says that p is consistent: then p and "not p" can't both hold, and
    everything follows if they do. These are called logics of formal inconsistency.

    To get that, something must be given up. In LP and FDE you can't go from p and "p -> q" to q, because "p -> q" only means "not p or q". In the other ones you
    can, but from "p -> q" you don't always get "not q -> not p". In mbC, bC, Ci and C1 the value of "not (p and q)" isn't clear from p and q
    alone, and no table with finitely many values describes them. There two statements can follow from each other while their opposites don't, and the order in
    "p and not p" matters.

    The value of a variable is T (only true), F (only false), B (both) or N (neither). In "p <-> q" there are two ``->``, and ``p xor q`` is
    ``(p or q) and not (p and q)``.

    Examples
    --------
    >>> lp = ParaconsistentLogic("LP")
    >>> lp.entails(["p", "not p"], "q"), lp.counterexample(["p", "not p"], "q")
    (False, {'p': 'B', 'q': 'F'})
    >>> lp.entails(["p", "p -> q"], "q"), ParaconsistentLogic("C1").entails(["p", "p -> q"], "q")
    (False, True)

    With "@p" a contradiction about p is as bad as in ordinary logic:

    >>> c1 = ParaconsistentLogic("C1")
    >>> c1.entails(["p", "not p"], "q"), c1.entails(["@p", "p", "not p"], "q")
    (False, True)

    What must be consistent so that an argument of ordinary logic works?

    >>> lp.needs_consistent(["p or q", "not p"], "q")
    ['p']
    """

    __slots__ = {"name": "The name of the logic."}

    def __init__(self, name):
        if not isinstance(name, str):
            raise TypeError(f"a logic is a name such as 'LP', not {type(name).__name__}")
        wanted = _OTHER_NAMES.get(name.upper(), name.upper())
        for known in _TABLES + _LOOSE:
            if known.upper() == wanted:
                self.name = known
                return
        raise ValueError(f"there is no logic {name!r}. There are {', '.join(_TABLES + _LOOSE)}")

    def _tree(self, statement):
        if isinstance(statement, Proposition):
            statement = str(statement)
        if not isinstance(statement, str):
            raise TypeError(f"a statement is a text, not {type(statement).__name__}")
        return _core(_read(statement, flat=False, consistency=True), self.name)

    def _look(self, premises, conclusion, usual=()):
        """(a case where the premises hold and the conclusion doesn't, None), or (None, a proof that there is none)."""
        premises = [premises] if isinstance(premises, (str, Proposition)) else premises
        start = [((True, self._tree(p)), "premise") for p in premises]
        if conclusion is not None:
            start.append(((False, self._tree(conclusion)), "the opposite"))
        search = _Search(self.name, usual)
        return search.go({}, start[::-1], [(found, "consistent") for found in search.usual])

    # ----- questions -----

    def entails(self, premises, conclusion):
        """Does the conclusion hold whenever all premises do?"""
        return self._look(premises, conclusion)[0] is None

    def is_valid(self, statement):
        """Does it always hold?

            >>> [name for name in ("LP", "FDE", "C1") if ParaconsistentLogic(name).is_valid("p or not p")]
            ['LP', 'C1']"""
        return self.entails([], statement)

    def is_satisfiable(self, statement):
        """Can it hold? "p and not p" can, which is the point of these logics."""
        return self._look([statement], None)[0] is not None

    def is_equivalent(self, one, other):
        """Does each of them follow from the other? Their opposites can still be different things."""
        return self.entails([one], other) and self.entails([other], one)

    def explodes(self):
        """Does everything follow from p and "not p"? For the logics here it doesn't."""
        return self.entails(["p", "not p"], "q")

    def counterexample(self, premises, conclusion):
        """A case where all premises hold and the conclusion doesn't, as a dict with the value of each variable, or None if there is none. Where the
        value of "not x" isn't clear from x, it also says if "not x" holds.

            >>> ParaconsistentLogic("mbC").counterexample("not (p and q)", "not p or not q")
            {'p': 'T', 'q': 'T', 'not (p and q)': True}"""
        known, _ = self._look(premises, conclusion)
        if known is None:
            return None
        premises = [premises] if isinstance(premises, (str, Proposition)) else premises
        trees = [self._tree(p) for p in [*premises, conclusion]]
        found = {}
        for name in dict.fromkeys(name for tree in trees for name in _names_in(_plain(tree))):
            p = ("var", name)
            holds, denied = known.get(p), known.get(_not(p))
            if holds is None:
                holds = denied is False                    # nobody asked, so as in ordinary logic
            if denied is None:
                denied = not holds
            found[name] = "TFBN"[2*(holds == denied) + (not holds)]
        for a, holds in known.items():
            if a[0] == "not" and a[1][0] != "var" and holds and _cases(self.name, True, a) is None or \
                    a[0] == "@" and _cases(self.name, holds, a) is None or \
                    self.name == "C1" and a[0] == "not" and holds and known.get(a[1]):
                found[_write(a)] = holds
        return found

    def needs_consistent(self, premises, conclusion):
        """What must be as in ordinary logic, where either it holds or its opposite does, so that the conclusion follows, as a list of statements. None of them
        can be left out. It is None if the conclusion doesn't follow in ordinary logic either."""
        premises = [premises] if isinstance(premises, (str, Proposition)) else list(premises)
        needed, todo = {}, [self._tree(p) for p in [*premises, conclusion]]
        for tree in todo:                                  # all parts
            if tree[0] not in ("true", "false"):
                needed[tree] = None
            if tree[0] != "var":
                todo += tree[1:]
        needed = sorted(needed, key=_size)
        if self._look(premises, conclusion, needed)[0] is not None:
            return None
        for a in reversed(list(needed)):
            fewer = [b for b in needed if b != a]
            if self._look(premises, conclusion, fewer)[0] is None:
                needed = fewer
        return [_write(a) for a in needed]

    def proof(self, premises, conclusion):
        """Why the conclusion follows, as a tree, or None if it doesn't. It assumes that the premises hold and the conclusion doesn't, and goes through all cases
        until each one has a contradiction. Here "holds" and "does not hold" can't both be, for the same statement. The tree has says, why and parts, and
        Plot.draw shows it.

            >>> ParaconsistentLogic("LP").proof("not (p or q)", "not p")
            holds: not (p or q)     premise
            holds: not p            from not (p or q)
            holds: not q            from not (p or q)
            does not hold: not p    the opposite
            contradiction           not p"""
        _, steps = self._look(premises, conclusion)
        return None if steps is None else _tree_of(steps)

    def __eq__(self, other):
        return self.name == other.name if isinstance(other, ParaconsistentLogic) else NotImplemented

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"ParaconsistentLogic({self.name!r})"

    def __reduce__(self):      # for pickle and copy
        return ParaconsistentLogic, (self.name,)


def _plain(tree):
    """The same without @, for _names_in."""
    if tree[0] in ("var", "true", "false"):
        return tree
    return _plain(tree[1]) if tree[0] == "@" else (tree[0], *map(_plain, tree[1:]))


def _size(tree):
    return 1 if tree[0] in ("var", "true", "false") else 1 + sum(map(_size, tree[1:]))


def _tree_of(steps):
    """A ProofTree for what _Search.go found."""
    lines, end, a, proofs = steps
    if end == "contradiction":
        tree = ProofTree("contradiction", _write(a))
        parts = [tree]
    else:
        parts = [_tree_of(proof) for proof in proofs]
    for (holds, b), source in reversed(lines):
        why = source if isinstance(source, str) else f"from {_write(source[1])}"
        parts = [ProofTree(f"{'holds' if holds else 'does not hold'}: {_write(b)}", why, parts)]
    return parts[0] if len(parts) == 1 else ProofTree("cases", "", parts)
