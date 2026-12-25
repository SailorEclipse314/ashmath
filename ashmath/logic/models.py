"""Finds finite structures where some formulas hold."""

from itertools import permutations, product

from .first_order import _inwards, _plain, FirstOrderFormula
from .sets import _whole
from .solver import _Solver
from .structures import Structure

__all__ = ["find_model", "all_models"]

_TURNED = {">": "<", ">=": "<="}


# ---------------------------------------------------------------------------
# Every fact that a structure can have, such as "2*3 = 1", gets a variable of
# the SAT solver, and the formulas become clauses about them. "For all x" is
# an "and" over everything in the set, and "there exists x" is an "or".
#
# The value of a term like x*(y*z) isn't known beforehand, so it gets variables
# too: one for each value it could have. Literals are as in _Solver: 2v is true
# and 2v + 1 is false.
# ---------------------------------------------------------------------------

class _Search:

    def __init__(self, axioms, size):
        self.size = size
        trees = [_inwards(_plain(tree)) for tree in axioms]
        self.operations, self.relations, self.constants = {}, {}, set()
        for tree in trees:
            self._signs(tree, frozenset())
        both = {name for name, _ in self.operations} & {name for name, _ in self.relations}
        if both:
            raise ValueError(f"{min(both)} is used both as an operation and as a relation")
        if any(name in ("<", ">") for name, _ in self.relations):      # then <= means "< or ="
            self.relations.pop(("<=", 2), None)
        self.count, self.clauses, self.values, self.known = 0, [], {}, {}
        self.facts = {}                               # (name, inputs): its literal, or one for each value
        for name, inputs in sorted(self.operations):
            for args in product(range(size), repeat=inputs):
                self.facts[name, args] = self._one_of(range(size))
        for name, inputs in sorted(self.relations):
            if name not in _TURNED:
                for args in product(range(size), repeat=inputs):
                    self.facts[name, args] = self._new()
        # The things have no names, so the first constant can be 0, the second 0 or 1, and so on.
        for k, name in enumerate(sorted(self.constants)):
            self.values["name", name] = self._one_of(range(min(k + 1, size)))
        self.basic = self.count
        for tree in trees:
            self._must(tree)

    def _signs(self, tree, bound):
        """Collect what needs a meaning."""
        op = tree[0]
        if op in ("true", "false"):
            return
        if op in ("forall", "exists"):
            self._signs(tree[3], bound | {tree[1]})
        elif op in ("=", "rel"):
            if op == "rel":
                name = _TURNED.get(tree[1], tree[1])
                self.relations[name, len(tree) - 2] = True
            for t in tree[1 if op == "=" else 2:]:
                self._signs_of_term(t, bound)
        else:
            for part in tree[1:]:
                self._signs(part, bound)

    def _signs_of_term(self, t, bound):
        if t[0] == "name":
            if t[1] not in bound:
                self.constants.add(t[1])
            return
        self.operations[t[1], len(t) - 2] = True
        for part in t[2:]:
            self._signs_of_term(part, bound)

    # ----- variables of the solver -----

    def _new(self):
        self.count += 1
        return 2 * (self.count - 1)

    def _one_of(self, values):
        """Literals for each value, where just one is true."""
        found = {v: self._new() for v in values}
        literals = list(found.values())
        self.clauses.append(literals)
        self.clauses.extend([a ^ 1, b ^ 1] for k, a in enumerate(literals) for b in literals[:k])
        return found

    def _term(self, t):
        """{value: the literal that says it has it}. A thing of the set is an int, with no literal needed."""
        if isinstance(t, int):
            return {t: None}
        if t in self.values:
            return self.values[t]
        inputs = [self._term(part) for part in t[2:]]
        if all(None in part.values() for part in inputs):
            found = self.facts[t[1], tuple(v for part in inputs for v in part)]
        else:
            found = self._one_of(range(self.size))
            for args, when in self._cases(inputs):
                for v, fact in self.facts[t[1], args].items():
                    self.clauses.append(when + [fact ^ 1, found[v]])
        self.values[t] = found
        return found

    @staticmethod
    def _cases(terms):
        """All values that some terms can have together, each with literals of which one is true if they don't."""
        for case in product(*(term.items() for term in terms)):
            yield tuple(v for v, _ in case), [x ^ 1 for _, x in case if x is not None]

    # ----- formulas -----

    def _must(self, tree):
        """The formula has to hold."""
        op = tree[0]
        if op == "and":
            for part in tree[1:]:
                self._must(part)
        elif op == "forall":
            for value in range(self.size):
                self._must(_put_thing(tree[3], tree[1], value))
        elif op != "true":
            clause = self._either(tree)
            if clause is not None:
                self.clauses.append(clause)

    def _either(self, tree):
        """Literals of which one is true if the formula holds, or None if it always does."""
        op = tree[0]
        if op == "true":
            return None
        if op == "false":
            return []
        if op in ("or", "exists"):
            found = []
            parts = tree[1:] if op == "or" else [_put_thing(tree[3], tree[1], v) for v in range(self.size)]
            for part in parts:
                some = self._either(part)
                if some is None:
                    return None
                found += some
            return found
        x = self._literal(tree)
        return None if x is True else [] if x is False else [x]

    def _literal(self, tree):
        """A literal that is only true if the formula holds, or True or False."""
        if tree in self.known:
            return self.known[tree]
        op = tree[0]
        if op in ("true", "false"):
            return op == "true"
        if op in ("not", "=", "rel"):
            result = self._fact(tree[1], False) if op == "not" else self._fact(tree, True)
        elif op in ("and", "forall"):
            parts = tree[1:] if op == "and" else [_put_thing(tree[3], tree[1], v) for v in range(self.size)]
            clauses = [clause for clause in map(self._either, parts) if clause is not None]
            if [] in clauses or not clauses:
                result = not clauses
            else:
                result = self._new()
                self.clauses.extend([result ^ 1] + clause for clause in clauses)
        else:
            clause = self._either(tree)
            if clause is None or not clause:
                result = clause is None
            elif len(clause) == 1:
                result = clause[0]
            else:
                result = self._new()
                self.clauses.append([result ^ 1] + clause)
        self.known[tree] = result
        return result

    def _fact(self, tree, holds):
        """The literal of a comparison or relation, or of its opposite."""
        if tree[0] == "=":
            a, b = self._term(tree[1]), self._term(tree[2])
            if None in a.values():
                a, b = b, a
            if None in b.values():                    # one side is known
                value, = b
                x = a.get(value, False)
                return holds if x is None else (not holds if x is False else x ^ (not holds))
            result = self._new()                      # true only if they are the same, or only if not
            for v, x in a.items():
                if holds:
                    self.clauses.append([result ^ 1, x ^ 1] + ([b[v]] if v in b else []))
                elif v in b:
                    self.clauses.append([result ^ 1, x ^ 1, b[v] ^ 1])
            return result
        name, terms = tree[1], list(tree[2:])
        if name in _TURNED:
            name, terms = _TURNED[name], terms[::-1]
        if name == "<=" and (name, (0, 0)) not in self.facts:
            less, same = ("rel", "<", *terms), ("=", *terms)
            return self._literal(("or", less, same) if holds else ("and", ("not", less), ("not", same)))
        inputs = list(map(self._term, terms))
        if all(None in part.values() for part in inputs):
            return self.facts[name, tuple(v for part in inputs for v in part)] ^ (not holds)
        result = self._new()
        for args, when in self._cases(inputs):
            self.clauses.append([result ^ 1] + when + [self.facts[name, args] ^ (not holds)])
        return result

    # ----- answers -----

    def structures(self, all_of_them):
        solver = _Solver(self.count)
        for clause in self.clauses:
            solver.add(clause)
        things = range(self.size)
        while solver.solve():
            now = [x == 1 for x in solver.value[:2 * self.basic:2]]

            def value(literals):
                return next(v for v, x in literals.items() if now[x >> 1])
            meaning = {name: value(self.values["name", name]) for name in sorted(self.constants)}
            for (name, args), fact in self.facts.items():
                if isinstance(fact, dict):
                    meaning.setdefault(name, {})[args] = value(fact)
                else:
                    meaning.setdefault(name, set())
                    if now[fact >> 1]:
                        meaning[name].add(args)
            yield Structure(things, meaning)
            if not all_of_them:
                return
            # Leave out this one, and also the same one with other names for its things.
            block, constants = set(), self.constants
            for to in permutations(things):
                clause = []
                for (name, args), fact in self.facts.items():
                    there = self.facts[name, tuple(to[a] for a in args)]
                    if isinstance(fact, dict):
                        clause.append(there[to[value(fact)]] ^ 1)
                    else:
                        clause.append(there ^ now[fact >> 1])
                for name in constants:
                    x = self.values["name", name].get(to[meaning[name]])
                    if x is None:                     # it isn't among the cases anyway
                        break
                    clause.append(x ^ 1)
                else:
                    block.add(tuple(sorted(clause)))
            for clause in sorted(block):
                solver.add(clause)


def _put_thing(tree, x, value):
    """The formula with a thing of the set, as an int, in place of a variable."""
    op = tree[0]
    if op in ("true", "false"):
        return tree
    if op == "=":
        return (op, _thing_in_term(tree[1], x, value), _thing_in_term(tree[2], x, value))
    if op == "rel":
        return ("rel", tree[1], *(_thing_in_term(t, x, value) for t in tree[2:]))
    if op in ("forall", "exists"):
        return tree if tree[1] == x else (op, tree[1], None, _put_thing(tree[3], x, value))
    return (op, *(_put_thing(part, x, value) for part in tree[1:]))


def _thing_in_term(t, x, value):
    if isinstance(t, int):
        return t
    if t[0] == "name":
        return value if t[1] == x else t
    return ("call", t[1], *(_thing_in_term(part, x, value) for part in t[2:]))


def _axioms(axioms):
    if isinstance(axioms, (str, FirstOrderFormula)):
        axioms = [axioms]
    return [FirstOrderFormula(a)._tree for a in axioms]


def find_model(axioms, size):
    """A finite structure where all of some formulas hold, or None if there is none of that size.

    Parameters
    ----------
    axioms : list of FirstOrderFormula or str
        The formulas. Names without "for all" or "there exists" are constants.
    size : int or iterable of int
        How many things the structure has, or several sizes to try in turn.

    Returns
    -------
    Structure or None
        A structure on 0, 1, 2, ... None means it is certain that there is none with these sizes.

    Raises
    ------
    ValueError
        If a size is below 1.

    See Also
    --------
    all_models : All of them.
    Structure.tables : Shows what the signs mean in it.

    Notes
    -----
    To find a counterexample to a claim, ask for a model of the axioms and the opposite of the claim. If there is one,
    the claim doesn't follow from the axioms. If there is none of some sizes, larger ones can still exist.

    The things are only called 0, 1, 2, ... so a constant 1 in the axioms can be another thing than 1. It uses
    the solver of solve_clauses. The work grows quickly with the size and with how many variables are inside each other.

    Examples
    --------
    Must a group be commutative? Not with 6 elements:

    >>> group = ["forall x, y, z: x*(y*z) = (x*y)*z", "forall x: x*e = x and e*x = x", "forall x: exists y: x*y = e"]
    >>> G = find_model(group + ["exists x, y: x*y != y*x"], range(1, 7))
    >>> len(G.items), G.holds("forall x: x*x = e")
    (6, False)
    >>> print(find_model(group + ["exists x, y: x*y != y*x"], 4))
    None
    """
    axioms = _axioms(axioms)
    for n in [size] if isinstance(size, int) else size:
        if _whole(n, "size") < 1:
            raise ValueError("a structure needs at least one thing in it")
        for found in _Search(axioms, n).structures(False):
            return found
    return None


def all_models(axioms, size):
    """All structures of one size where some formulas hold, one at a time. Those that only differ in the names
    of their things count as the same.

    Parameters
    ----------
    axioms : list of FirstOrderFormula or str
        The formulas. Names without "for all" or "there exists" are constants.
    size : int
        How many things the structures have. For each one that it finds it goes through all size! ways to rename the
        things, so it is meant for sizes up to about 7.

    Returns
    -------
    iterator of Structure
        The structures, each on 0, 1, 2, ...

    Raises
    ------
    ValueError
        If the size is below 1.

    See Also
    --------
    find_model : Only one, which is much quicker.
    Structure.is_isomorphic : When two count as the same.

    Examples
    --------
    How many orders are there on 4 things?

    >>> order = ["forall x: x <= x", "forall x, y: x <= y and y <= x -> x = y",
    ...          "forall x, y, z: x <= y and y <= z -> x <= z"]
    >>> sum(1 for P in all_models(order, 4))
    16
    """
    axioms = _axioms(axioms)
    if _whole(size, "size") < 1:
        raise ValueError("a structure needs at least one thing in it")
    return _Search(axioms, size).structures(True)
