"""Relevant logic, where "p -> q" needs p to have something to do with q."""

from functools import lru_cache
from itertools import product

from ..automata_theory.words import _count
from ..logic.forms import _names_in
from ..logic.propositions import Proposition
from ..logic.reading import _read, _write
from ..logic.solver import _Solver
from .many_valued import ManyValuedLogic
from .proof_trees import ProofTree

__all__ = ["RelevantFormula", "RoutleyMeyerModel"]


def _core(tree):
    """The formula with only "not", "and", "or" and "->"."""
    op = tree[0]
    if op == "var":
        return tree
    if op in ("true", "false"):
        raise ValueError("true and false have no clear meaning in relevant logic")
    parts = [_core(part) for part in tree[1:]]
    if op in ("<->", "xor"):
        first = parts[0]
        for part in parts[1:]:
            first = ("and", ("->", first, part), ("->", part, first)) if op == "<->" else \
                ("and", ("or", first, part), ("not", ("and", first, part)))
        return first
    return (op, *parts)


# ---------------------------------------------------------------------------
# Proofs. A thing is (side, formula) with the side "left" or "right", and a sequent is a collection of things that says: what is on the left gives one
# of what is on the right. Nothing may be left over, but a thing may be used more than once. Without that last part it would be linear logic.
#
#     "each"     two proofs that both get all of the rest           and right, or left
#     "choose"   one of the parts is enough                          and left, or right
#     "both"     two things that stay together                       -> right
#     "split"    two proofs share the rest between them              -> left
#
# "each" and "both" lose nothing, so they always come first. Using something twice is part of the other rules: the thing that a rule is for can stay, and when the
# rest is shared, both proofs can get the same thing. How often this is allowed goes up step by step. A way where a sequent has the same things as
# one before, only more of them, leads nowhere. This gives the logic LR. R has one more axiom, that "and" and "or" can be distributed. Those cases of it that are
# about parts of the formula are added on the left.
# ---------------------------------------------------------------------------

_RULES = {("and", "right"): "each", ("or", "left"): "each", ("and", "left"): "choose", ("or", "right"): "choose",
          ("->", "right"): "both", ("->", "left"): "split"}


def _other(side):
    return "left" if side == "right" else "right"


def _thing(side, tree):
    while tree[0] == "not":
        side, tree = _other(side), tree[1]
    return side, tree


@lru_cache(maxsize=100_000)
def _parts(thing):
    side, tree = thing
    if tree[0] == "->":
        return _thing(_other(side), tree[1]), _thing(side, tree[2])
    return tuple(_thing(side, part) for part in tree[1:])


@lru_cache(maxsize=100_000)
def _ends(thing):
    """All variables in it with their sides."""
    return frozenset([thing]) if thing[1][0] == "var" else frozenset().union(*map(_ends, _parts(thing)))


class _Stop(Exception):
    """Enough work was done."""


def _sequent(things):
    """A dict from things to how many there are, in an order that is always the same."""
    return tuple(sorted(things.items(), key=repr))


def _text(sequent):
    sides = {"left": [], "right": []}
    for (side, tree), n in sequent:
        sides[side] += [_write(tree)] * n
    return f"{', '.join(sides['left'])} |- {', '.join(sides['right'])}".strip()


class _Search:

    def __init__(self, effort):
        self.left, self.proven, self.hopeless = effort, {}, {}
        self.cut = False                                   # was something left out because it was too deep?
        self.looped = False                                # or because it leads back to where it came from?

    def find(self, things):
        """A proof, or None if there is none. _Stop if it took too much work."""
        for copies in range(100):
            self.cut = self.looped = False
            found = self.prove(_sequent(things), copies, ())
            if found or not self.cut:
                return found
        raise _Stop

    def prove(self, sequent, copies, way):
        """copies is how often something may be used twice on the way to each end, and way has the sequents on the way here. A proof is a ProofTree."""
        self.left -= 1
        if self.left < 0:
            raise _Stop
        things = dict(sequent)
        if len(things) == 2 and all(n == 1 for n in things.values()):
            (side, tree), (other, same) = things
            if side != other and tree == same:
                return ProofTree(_text(sequent), "same")
        if sequent in self.proven:
            return self.proven[sequent]
        if sequent in self.hopeless and (self.hopeless[sequent] is None or self.hopeless[sequent] >= copies):
            self.cut = self.cut or self.hopeless[sequent] is not None
            return None
        ends = {end for thing in things for end in _ends(thing)}
        for side, tree in things:                          # a variable needs its other half somewhere
            if tree[0] == "var" and (_other(side), tree) not in ends:
                return None
        kinds = {thing: _RULES.get((thing[1][0], thing[0])) for thing in things}
        easy = next((thing for thing, kind in kinds.items() if kind in ("each", "both")), None)
        cut, looped, self.cut, self.looped = self.cut, self.looped, False, False
        found = None
        if easy:
            rest, parts = {x: n - (x == easy) for x, n in things.items() if n > (x == easy)}, _parts(easy)
            proofs = []
            for more in [parts] if kinds[easy] == "both" else [(part,) for part in parts]:
                proof = self.prove(_more(rest, more), copies, way)
                if proof is None:
                    break
                proofs.append(proof)
            else:
                found = proofs, easy
        elif any(before.keys() == things.keys() and all(things[x] >= n for x, n in before.items()) for before in way):
            self.looped = True
        else:
            way += (things,)
            for thing in sorted((thing for thing in things if kinds[thing]), key=lambda thing: kinds[thing]):
                proofs = (self.choose if kinds[thing] == "choose" else self.split)(things, thing, copies, way)
                if proofs:
                    found = proofs, thing
                    break
        if found:
            proofs, (side, tree) = found
            self.proven[sequent] = ProofTree(_text(sequent), f"{tree[0]} {side}", proofs)
        elif not self.looped:                              # what leads back from here may not do so from elsewhere
            self.hopeless[sequent] = copies if self.cut else None
        self.cut, self.looped = not found and self.cut or cut, not found and self.looped or looped
        return self.proven[sequent] if found else None

    def choose(self, things, thing, copies, way):
        rest = {x: n - (x == thing) for x, n in things.items() if n > (x == thing)}
        for cost, base in enumerate((rest, things)):
            if cost > copies:
                self.cut = True
                return None
            for part in _parts(thing):
                proof = self.prove(_more(base, (part,)), copies - cost, way)
                if proof:
                    return [proof]
        return None

    def split(self, things, thing, copies, way):
        """Two proofs that share the rest. What both get costs a copy."""
        a, b = _parts(thing)
        others = list(things)
        left = [n - (x == thing) for x, n in things.items()]
        choices = []
        for x, n in zip(others, left):
            most = things[x]
            choices.append([(i, j) for i in range(most + 1) for j in range(most + 1) if n <= i + j <= n + 1 + (x == thing)])
        shares = sorted(product(*choices), key=lambda some: sum(i + j for i, j in some))
        usual = sum(left)
        for some in shares:
            cost = sum(i + j for i, j in some) - usual
            if cost > copies:
                self.cut = True
                return None
            self.left -= 0.1
            one = self.prove(_more({x: i for x, (i, _) in zip(others, some) if i}, (a,)), copies - cost, way)
            two = one and self.prove(_more({x: j for x, (_, j) in zip(others, some) if j}, (b,)), copies - cost, way)
            if two:
                return [one, two]
        return None


def _more(things, more):
    new = dict(things)
    for x in more:
        new[x] = new.get(x, 0) + 1
    return _sequent(new)


def _distributions(tree):
    """The cases of "a and (b or c) -> (a and b) or (a and c)" that are about parts of the formula."""
    found, todo = {}, [tree]
    while todo:
        tree = todo.pop(0)
        if tree[0] == "var":
            continue
        todo += tree[1:]
        if tree[0] not in ("and", "or"):
            continue
        inner = "or" if tree[0] == "and" else "and"
        for k, part in enumerate(tree[1:]):
            if part[0] == inner:
                rest = tree[1:k + 1] + tree[k + 2:]
                one = rest[0] if len(rest) == 1 else (tree[0], *rest)
                other = (inner, *((tree[0], one, x) for x in part[1:]))
                new = ("->", (tree[0], one, part), other)
                found[new if inner == "or" else ("->", other, new[1])] = None
    return list(found)


class RelevantFormula:
    """A formula of relevant logic, where "p -> q" holds only if p is really used to get q.

    Parameters
    ----------
    text : str or Proposition
        The formula, written as a Proposition, but without ``true`` and ``false``.

    Raises
    ------
    ValueError
        If the text isn't a formula.

    See Also
    --------
    RoutleyMeyerModel : The models that show what has no proof.
    ParaconsistentLogic : Other logics where a contradiction doesn't prove everything.
    LinearSequent : Everything must be used exactly once. Here it is at least once.

    Notes
    -----
    In ordinary logic "p -> (q -> p)" and "p and not p -> q" always hold, though p doesn't help to get "q -> p", and a contradiction about p says nothing about q.
    In the logic R of Anderson and Belnap they don't. If "p -> q" holds there, p and q always have a variable in common. What is lost is to go from
    "p or q" and "not p" to q.

    No method can decide for every formula if it always holds (Urquhart). is_valid looks for a proof and for a small model where the formula fails. If it finds
    neither, the answer is None.

    ``p <-> q`` stands for ``(p -> q) and (q -> p)``.

    Examples
    --------
    >>> RelevantFormula("p -> (q -> p)").is_valid(), RelevantFormula("p and not p -> q").is_valid()
    (False, False)
    >>> f = RelevantFormula("(p -> (p -> q)) -> (p -> q)")       # p may be used twice
    >>> f.is_valid()
    True
    >>> f.proof()
    |- (p -> (p -> q)) -> (p -> q)    -> right
    p -> (p -> q) |- p -> q           -> right
    p -> (p -> q), p |- q             -> left
      p |- p                          same
      p -> q, p |- q                  -> left
        p |- p                        same
        q |- q                        same
    >>> RelevantFormula("p -> (q -> p)").countermodel()
    RoutleyMeyerModel(2, [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1)], [0, 1], {'p': [1], 'q': [1]})
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text):
        if isinstance(text, RelevantFormula):
            self._tree = text._tree
        else:
            self._tree = text._tree if isinstance(text, Proposition) else _read(text)
            _core(self._tree)

    def _answer(self, effort, size):
        """(a proof, a model where it fails), where at most one of them isn't None."""
        tree = _core(self._tree)
        # If it fails in the three values of RM3, it can't have a proof. This is quick, and true for most.
        possible = _RM3.is_tautology(Proposition(_write(tree)))
        quick = self._prove(tree, effort // 10) if possible else None
        if quick:
            return quick, None
        model = _find_model(tree, size)
        if model or not possible:
            return None, model
        return self._prove(tree, effort) or self._prove(tree, effort, _distributions(tree)), None

    @staticmethod
    def _prove(tree, effort, known=()):
        """A proof in LR. With some theorems of R, it uses one or two of these."""
        several = [(a,) for a in known] + [(a, b) for i, a in enumerate(known) for b in known[:i]] if known else [()]
        for some in several[:20]:
            things = {}
            for thing in [_thing("right", tree)] + [_thing("left", a) for a in some]:
                things[thing] = things.get(thing, 0) + 1
            try:
                found = _Search(effort / min(len(several), 20)).find(things)
            except (_Stop, RecursionError):
                continue
            if found:
                return found if not some else ProofTree(f"|- {_write(tree)}", "distribution: " + ", ".join(map(_write, some)), [found])
        return None

    def is_valid(self, effort=20_000, size=3):
        """Does it always hold in R? None if neither a proof nor a model with at most so many worlds was found."""
        proof, model = self._answer(effort, size)
        if proof is None and model is None:
            return None if _RM3.is_tautology(Proposition(_write(_core(self._tree)))) else False
        return proof is not None

    def proof(self, effort=20_000):
        """A proof as a tree, or None if none was found. Each line says that what is on the left gives what is on the right, where everything is used at least once,
        and comes from the line below it, or from the two or more that are further in. "not" is left out: "not p" on one side is p on the other. Plot.draw shows it."""
        return self._answer(effort, 2)[0]

    def countermodel(self, size=4):
        """A RoutleyMeyerModel with at most so many worlds where the formula fails in world 0, or None if there is none."""
        return _find_model(_core(self._tree), _count(size, "size", 1))

    def is_classical(self):
        """Does it always hold in ordinary logic?"""
        return Proposition(_write(self._tree)).is_tautology()

    def shares_variables(self):
        """Do both sides of a ``->`` have a variable in common? Without that it can't always hold."""
        if self._tree[0] != "->":
            raise ValueError('this is only for a formula like "p -> q"')
        return bool(set(_names_in(self._tree[1])) & set(_names_in(self._tree[2])))

    def symbols(self):
        """The formula as text with the signs of logic."""
        return _write(self._tree, symbols=True)

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, RelevantFormula) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"RelevantFormula({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return RelevantFormula, (str(self),)


_RM3 = ManyValuedLogic(list("TBF"), designated="TB", operations={
    "not": dict(zip("TBF", "FBT")), "and": lambda a, b: max(a, b, key="TBF".index), "or": lambda a, b: min(a, b, key="TBF".index),
    "->": lambda a, b: "T" if a == "F" or b == "T" else "B" if a == b == "B" else "F"})


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class RoutleyMeyerModel:
    """Worlds for relevant logic, with a relation between three of them.

    Parameters
    ----------
    worlds : int
        How many worlds there are. They are called 0, 1, and so on, and 0 is the real one.
    relation : iterable of (a, b, c)
        If ``p -> q`` holds in a, and p in b, then q holds in c.
    star : iterable of int
        For each world the one that says what "not" means: "not p" holds in a if p doesn't hold in star[a].
    values : dict
        ``{"p": [0, 2]}``: the worlds where each variable holds.

    Raises
    ------
    ValueError
        If something isn't a world.

    See Also
    --------
    RelevantFormula : The formulas. countermodel() makes such models.
    KripkeModel : The same for modal and intuitionistic logic, where two worlds are enough.

    Notes
    -----
    A world here can have contradictions, where p and "not p" hold, and gaps, where neither does.

    For the logic R the relation must have some properties, and problems() says which ones are missing: 0 a a, and a a a. If a b x and x c d, then
    a c y and y b d for some y. If 0 a b, then b can take the place of a, and everything that holds in a also holds in b. If a b c, then a c* b*. And a** is a.
    A formula has a proof in R just if it holds in world 0 of every such model.

    Examples
    --------
    >>> M = RelevantFormula("p and not p -> q").countermodel()
    >>> M.where("p and not p"), M.where("q"), M.holds("p and not p -> q")
    ([0], [], False)
    >>> M.problems()
    []
    """

    __slots__ = {"worlds": "How many worlds there are.", "relation": "All (a, b, c), as a frozenset.", "star": "The world for \"not\" of each one.",
                 "values": "The worlds where each variable holds, as a dict of frozensets."}

    def __init__(self, worlds, relation, star, values):
        self.worlds, self.relation, self.star = _count(worlds, "worlds", 1), frozenset(map(tuple, relation)), tuple(star)
        self.values = {name: frozenset(some) for name, some in values.items()}
        inside = [x for some in [*self.relation, self.star, *self.values.values()] for x in some]
        if len(self.star) != worlds or any(len(some) != 3 for some in self.relation) or any(x not in range(worlds) for x in inside):
            raise ValueError(f"the worlds are the numbers from 0 to {worlds - 1}, the relation has three in each part, and star has one for each world")

    def where(self, formula):
        """The worlds where the formula holds, as a list."""
        tree, known = _core(RelevantFormula(formula)._tree), {}

        def of(tree):
            if tree not in known:
                op, n = tree[0], range(self.worlds)
                if op == "var":
                    found = self.values.get(tree[1], frozenset())
                elif op == "not":
                    inner = of(tree[1])
                    found = {a for a in n if self.star[a] not in inner}
                elif op == "->":
                    p, q = of(tree[1]), of(tree[2])
                    found = set(n) - {a for a, b, c in self.relation if b in p and c not in q}
                else:
                    parts = [set(of(part)) for part in tree[1:]]
                    found = set.intersection(*parts) if op == "and" else set.union(*parts)
                known[tree] = found
            return known[tree]
        return sorted(of(tree))

    def holds(self, formula, world=0):
        """Does the formula hold in this world?"""
        if world not in range(self.worlds):
            raise ValueError(f"there is no world {world}")
        return world in self.where(formula)

    def problems(self):
        """What is missing so that this is a model of R, as a list of texts. It is empty if nothing is."""
        n, R, star, found = range(self.worlds), self.relation, self.star, []
        for a in n:
            if (0, a, a) not in R:
                found.append(f"0 {a} {a} is missing")
            if (a, a, a) not in R:
                found.append(f"{a} {a} {a} is missing")
            if star[star[a]] != a:
                found.append(f"{a}** isn't {a}")
        for a, b, c in sorted(R):
            if (a, star[c], star[b]) not in R:
                found.append(f"{a} {b} {c}, but not {a} {star[c]} {star[b]}")
            if a == 0:
                found += [f"0 {b} {c}, but not {b} {x} {y}" for (k, x, y) in sorted(R) if k == c and (b, x, y) not in R]
                found += [f"0 {b} {c}, but {name} holds only in {b}" for name, some in self.values.items() if b in some and c not in some]
            for x, d, e in sorted(R):
                if x == c and not any((a, d, y) in R and (y, b, e) in R for y in n):
                    found.append(f"{a} {b} {c} and {c} {d} {e}, but there is no y with {a} {d} y and y {b} {e}")
        return found

    def __eq__(self, other):
        return (self.worlds, self.relation, self.star, self.values) == (other.worlds, other.relation, other.star, other.values) \
            if isinstance(other, RoutleyMeyerModel) else NotImplemented

    def __hash__(self):
        return hash((self.worlds, self.relation, self.star))

    def __repr__(self):
        values = {name: sorted(some) for name, some in self.values.items()}
        return f"RoutleyMeyerModel({self.worlds}, {sorted(self.relation)}, {list(self.star)}, {values})"

    def __reduce__(self):      # for pickle and copy
        return RoutleyMeyerModel, (self.worlds, sorted(self.relation), list(self.star), {k: sorted(v) for k, v in self.values.items()})


def _stars(n):
    """All ways for a** = a that aren't the same after giving other names to the worlds except 0."""
    for first in (0, 1)[:n]:
        left = list(range(first + 1, n))
        for pairs in range(len(left) // 2 + 1):
            star = list(range(n))
            star[0], star[first] = first, 0
            for k in range(pairs):
                a, b = left[2*k:2*k + 2]
                star[a], star[b] = b, a
            yield star


def _find_model(tree, size):
    for n in range(1, size + 1):
        for star in _stars(n):
            found = _model_with(tree, n, star)
            if found:
                return found
    return None


def _model_with(tree, n, star):
    """A model of R where the formula fails in world 0, or None. Everything is written down for the SAT solver."""
    worlds, clauses = range(n), []
    R = {abc: 2*k for k, abc in enumerate(product(worlds, repeat=3))}
    count = len(R)

    def new():
        nonlocal count
        count += 1
        return 2*(count - 1)
    for a in worlds:
        clauses += [[R[0, a, a]], [R[a, a, a]]]
    for a, b, c in R:
        clauses.append([R[a, b, c] ^ 1, R[a, star[c], star[b]]])
        clauses += [[R[0, a, x] ^ 1, R[x, b, c] ^ 1, R[a, b, c]] for x in worlds]
    both = {}
    for a, b, c, d, y in product(worlds, repeat=5):        # a b y and y c d
        x = both[a, b, c, d, y] = new()
        clauses += [[x ^ 1, R[a, b, y]], [x ^ 1, R[y, c, d]], [x, R[a, b, y] ^ 1, R[y, c, d] ^ 1]]
    for a, b, c, d, x in product(worlds, repeat=5):
        if b != c:
            clauses.append([both[a, b, c, d, x] ^ 1] + [both[a, c, b, d, y] for y in worlds])
    true = {}

    def of(tree):
        if tree in true:
            return true[tree]
        op = tree[0]
        if op == "not":
            inner = of(tree[1])
            found = [inner[star[a]] ^ 1 for a in worlds]
        elif op == "var":
            found = [new() for _ in worlds]
            clauses.extend([R[0, a, b] ^ 1, found[a] ^ 1, found[b]] for a in worlds for b in worlds)
        elif op == "->":
            p, q = of(tree[1]), of(tree[2])
            found = [new() for _ in worlds]
            for a in worlds:
                wrong = []
                for b, c in product(worlds, repeat=2):
                    clauses.append([found[a] ^ 1, R[a, b, c] ^ 1, p[b] ^ 1, q[c]])
                    x = new()
                    wrong.append(x)
                    clauses.extend([[x ^ 1, R[a, b, c]], [x ^ 1, p[b]], [x ^ 1, q[c] ^ 1]])
                clauses.append([found[a]] + wrong)
        else:
            parts, found, side = [of(part) for part in tree[1:]], [new() for _ in worlds], op == "and"
            for a, x in enumerate(found):
                clauses.append([p[a] ^ side for p in parts] + [x ^ (not side)])
                clauses.extend([p[a] ^ (not side), x ^ side] for p in parts)
        true[tree] = found
        return found
    clauses.append([of(tree)[0] ^ 1])
    solver = _Solver(count)
    for clause in clauses:
        solver.add(clause)
    if not solver.solve():
        return None
    value = solver.value
    return RoutleyMeyerModel(n, [abc for abc, x in R.items() if value[x] == 1], star,
                             {name: [a for a in worlds if value[true["var", name][a]] == 1] for name in _names_in(tree)})
