"""Statements that are true or false, such as "p and q -> r"."""

from .forms import _both_forms, _columns, _names_in, _shortest, _value
from .reading import _joined, _read, _write
from .solver import _Solver

__all__ = ["Proposition", "TruthTable"]

_MOST_FOR_TABLE = 20         # variables. Each one more doubles the table


class Proposition:
    """A statement made of variables that are true or false, such as ``"p and q -> r"``.

    Parameters
    ----------
    text : str, bool or Proposition
        The statement. It can use these, from the one that goes first to the one that goes last:

        ===========  ======================  ================================
        ``not p``    ``~p``, ``¬p``          p is false
        ``p and q``  ``p & q``, ``p ∧ q``    both are true
        ``p xor q``  ``p ^ q``, ``p ⊕ q``    one is true and the other isn't
        ``p or q``   ``p | q``, ``p ∨ q``    at least one is true
        ``p -> q``   ``p => q``, ``p → q``   if p is true, so is q
        ``p <-> q``  ``p <=> q``, ``p ↔ q``  both are true or both are false
        ===========  ======================  ================================

        ``true`` and ``false``, or 1 and 0, are the statements that always and never hold.

    Raises
    ------
    ValueError
        If the text isn't a statement.

    See Also
    --------
    TruthTable : What truth_table gives.
    solve_clauses : The solver behind this, for large puzzles.
    ModalFormula, IntuitionisticFormula, ManyValuedLogic : Other logics.

    Notes
    -----
    ``~p``, ``p & q``, ``p | q`` and ``p ^ q`` join statements, and so do p.implies(q) and p.iff(q). There
    is no sign for the last two, because Python would read ``p & q >> r`` as ``p & (q >> r)``. Python's
    own ``and``, ``or`` and ``not`` raise a TypeError outside of the text.

    ``p == q`` asks if they are written the same way. To ask if they mean the same, use is_equivalent.

    Examples
    --------
    >>> p = Proposition("p and q -> r")
    >>> p(p=True, q=True, r=False)
    False
    >>> p.is_tautology(), p.is_satisfiable()
    (False, True)
    >>> p.is_equivalent("not p or not q or r")
    True
    >>> Proposition("p -> q").truth_table()
    p  q  p -> q
    T  T  T
    T  F  F
    F  T  T
    F  F  T
    >>> Proposition("(p and q) or (p and not q)").simplify()
    Proposition('p')
    """

    __slots__ = ("_tree",)

    def __init__(self, text):
        if isinstance(text, Proposition):
            self._tree = text._tree
        elif isinstance(text, bool):
            self._tree = ("true",) if text else ("false",)
        elif isinstance(text, str):
            self._tree = _read(text)
        else:
            raise TypeError(f"a Proposition needs text or True or False, not {type(text).__name__}")

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    # ----- joining -----

    def _with(self, other, op):
        if not isinstance(other, (Proposition, str, bool)):
            return NotImplemented
        return Proposition._of(_joined(op, [self._tree, Proposition(other)._tree]))

    def __and__(self, other):
        return self._with(other, "and")

    def __or__(self, other):
        return self._with(other, "or")

    def __xor__(self, other):
        return self._with(other, "xor")

    def __rand__(self, other):
        return NotImplemented if not isinstance(other, (str, bool)) else Proposition(other) & self

    def __ror__(self, other):
        return NotImplemented if not isinstance(other, (str, bool)) else Proposition(other) | self

    def __rxor__(self, other):
        return NotImplemented if not isinstance(other, (str, bool)) else Proposition(other) ^ self

    def __invert__(self):
        return Proposition._of(("not", self._tree))

    def implies(self, other):
        """The statement "self -> other"."""
        return Proposition._of(("->", self._tree, Proposition(other)._tree))

    def iff(self, other):
        """The statement "self <-> other"."""
        return Proposition._of(("<->", self._tree, Proposition(other)._tree))

    @classmethod
    def all_of(cls, statements):
        """The statement that all of these hold. For many of them it is much quicker than & in a loop."""
        return cls._many(statements, "and")

    @classmethod
    def any_of(cls, statements):
        """The statement that at least one of these holds."""
        return cls._many(statements, "or")

    @classmethod
    def _many(cls, statements, op):
        if isinstance(statements, (str, Proposition)):
            raise TypeError("give a list of statements")
        trees = [Proposition(s)._tree for s in statements]
        if len(trees) == 1:
            return cls._of(trees[0])
        return cls._of(_joined(op, trees) if trees else ("true",) if op == "and" else ("false",))

    def __bool__(self):
        raise TypeError("a Proposition isn't true or false by itself. Use & | ~ in place of and, or, not, "
                        "and is_tautology() to ask if it always holds")

    # ----- values -----

    @property
    def variables(self):
        """The names in it, in order."""
        return tuple(_names_in(self._tree))

    def __call__(self, values=None, /, **named):
        """Is it true for these values? Give all of them, as p(p=True, q=False) or as a dict."""
        named = {**(values or {}), **named}
        missing = [name for name in self.variables if name not in named]
        if missing:
            raise ValueError(f"no value for {', '.join(missing)}")
        used = {}
        for name in self.variables:
            if named[name] not in (True, False):
                raise TypeError(f"{name} must be True or False, not {named[name]!r}")
            used[name] = int(named[name])
        return bool(_value(self._tree, used))

    def replace(self, statements=None, /, **named):
        """Put other statements, True or False in place of variables, all at once."""
        new = {name: Proposition(s)._tree for name, s in {**(statements or {}), **named}.items()}

        def put(tree):
            if tree[0] == "var":
                return new.get(tree[1], tree)
            parts = [put(part) for part in tree[1:]]
            return _joined(tree[0], parts) if tree[0] in ("and", "or", "xor") else (tree[0], *parts)
        return Proposition._of(put(self._tree))

    def truth_table(self, steps=False):
        """Its value in every case, as a TruthTable. With steps=True there is a column for each part.
        For at most 20 variables."""
        return TruthTable(self, steps)

    # ----- questions -----

    def _solver(self):
        """A solver that knows the statement, and its number for each variable."""
        names = self.variables
        place = {name: v for v, name in enumerate(names)}
        count, clauses, known = len(names), [], {}

        def new():
            nonlocal count
            count += 1
            return 2 * (count - 1)

        def literal(tree):
            """A literal that is true just when the statement is. Each part gets its own variable."""
            op = tree[0]
            if op == "var":
                return 2 * place[tree[1]]
            if op == "not":
                return literal(tree[1]) ^ 1
            if tree in known:
                return known[tree]
            if op in ("true", "false"):
                x = new()
                clauses.append([x if op == "true" else x ^ 1])
            elif op in ("and", "or", "->"):
                parts = [literal(part) for part in tree[1:]]
                if op == "->":
                    parts[0] ^= 1
                x, side = new(), op == "and"          # "and" is "or" with everything turned around
                clauses.append([y ^ side for y in parts] + [x ^ (not side)])
                clauses.extend([y ^ (not side), x ^ side] for y in parts)
            else:
                x, *rest = (literal(part) for part in tree[1:])
                for y in rest:
                    z = new()
                    clauses.extend([[z ^ 1, x, y], [z ^ 1, x ^ 1, y ^ 1], [z, x ^ 1, y], [z, x, y ^ 1]])
                    x = z
                if op == "<->":
                    x ^= 1
            known[tree] = x
            return x

        todo = [self._tree]
        while todo:                                   # what must hold needs no variable of its own
            tree = todo.pop()
            if tree[0] == "and":
                todo.extend(tree[1:])
            elif tree[0] == "or":
                clauses.append([literal(part) for part in tree[1:]])
            elif tree[0] == "->":
                clauses.append([literal(tree[1]) ^ 1, literal(tree[2])])
            else:
                clauses.append([literal(tree)])
        solver = _Solver(count)
        for clause in clauses:
            solver.add(clause)
        return solver, names

    def solve(self):
        """Values that make it true, as a dict, or None if there are none."""
        return next(self.solutions(), None)

    def solutions(self):
        """All the values that make it true, one dict at a time. There can be very many."""
        solver, names = self._solver()
        while solver.solve():
            found = [solver.value[2 * v] == 1 for v in range(len(names))]
            yield dict(zip(names, found))
            solver.add([2 * v + yes for v, yes in enumerate(found)])      # not this one again

    def is_satisfiable(self):
        """Is it true for at least some values?"""
        return self.solve() is not None

    def is_tautology(self):
        """Is it true for all values?"""
        return not (~self).is_satisfiable()

    def is_contradiction(self):
        """Is it false for all values?"""
        return not self.is_satisfiable()

    def is_equivalent(self, other):
        """Is it true for just the same values as the other statement?"""
        return (self ^ Proposition(other)).is_contradiction()

    def entails(self, other):
        """Does the other statement hold whenever this one does?"""
        return self.implies(other).is_tautology()

    # ----- other forms -----

    def cnf(self):
        """An equivalent "and" of "or"s: the conjunctive normal form. It can be very long, and raises
        a ValueError above 10,000 parts."""
        return Proposition._of(_both_forms(self._tree, self.variables, "cnf"))

    def dnf(self):
        """An equivalent "or" of "and"s: the disjunctive normal form. It can be very long, and raises
        a ValueError above 10,000 parts."""
        return Proposition._of(_both_forms(self._tree, self.variables, "dnf"))

    def simplify(self):
        """An equivalent statement that is as short or shorter.

        Up to 10 variables it is the shortest of three: this one without repeats, a short "or" of "and"s
        and a short "and" of "or"s. There can be shorter ones that mix them. With more variables only its
        parts are made shorter."""
        return Proposition._of(_shortest(self._tree))

    def symbols(self):
        """The statement as text with the signs of logic: ``p ∧ ¬q → r``."""
        return _write(self._tree, symbols=True)

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, Proposition) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"Proposition({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return Proposition, (str(self),)


class TruthTable:
    """The value of a statement in every case.

    Parameters
    ----------
    statement : Proposition or str
        The statement, with at most 20 variables.
    steps : bool, optional
        Add a column for each part of the statement.

    Raises
    ------
    ValueError
        If there are more than 20 variables.

    See Also
    --------
    Proposition : Statements, and Proposition.solve for more variables.

    Notes
    -----
    A row is a tuple of True and False: first the variables, then the parts, and last the statement
    itself. ``for row in table``, len(table) and table[i] work as for a list. The first row has every
    variable true.

    Examples
    --------
    >>> table = TruthTable("not (p or q)", steps=True)
    >>> table
    p  q  p or q  not (p or q)
    T  T  T       F
    T  F  T       F
    F  T  T       F
    F  F  F       T
    >>> table[3]
    (False, False, False, True)
    >>> table.count()
    1
    """

    __slots__ = {"statement": "The Proposition.", "variables": "The names of its variables.",
                 "columns": "What each column is, as text.", "_bits": ""}

    def __init__(self, statement, steps=False):
        self.statement = Proposition(statement)
        self.variables = self.statement.variables
        if len(self.variables) > _MOST_FOR_TABLE:
            raise ValueError(f"a table for {len(self.variables)} variables is too long. The most is "
                             f"{_MOST_FOR_TABLE}, but solve() and is_tautology() can do more")
        trees = {("var", name): None for name in self.variables}
        if steps:
            self._add_parts(self.statement._tree, trees)
        shown = list(trees)
        if not steps or self.statement._tree[0] in ("true", "false"):
            shown.append(self.statement._tree)
        self.columns = tuple(map(_write, shown))
        # Bit m of these is row -1 - m, with the last variable as the lowest bit of m.
        values, full = _columns(self.variables[::-1])
        self._bits = [_value(tree, values, full) for tree in shown]

    @staticmethod
    def _add_parts(tree, found):
        if tree[0] in ("true", "false"):
            return
        for part in tree[1:] if tree[0] != "var" else ():
            TruthTable._add_parts(part, found)
        found.setdefault(tree)

    def __len__(self):
        return 1 << len(self.variables)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        if not -len(self) <= i < len(self):
            raise IndexError("the table has no such row")
        m = -1 - i if i < 0 else len(self) - 1 - i
        return tuple(bool(bits >> m & 1) for bits in self._bits)

    def __iter__(self):
        texts = [bin(bits)[2:].zfill(len(self)) for bits in self._bits]
        for row in zip(*texts):
            yield tuple(c == "1" for c in row)

    def count(self):
        """In how many rows the statement is true."""
        return bin(self._bits[-1]).count("1")

    def __eq__(self, other):
        if not isinstance(other, TruthTable):
            return NotImplemented
        return self.columns == other.columns and self._bits == other._bits

    __hash__ = None

    def __str__(self):
        rows = [self.columns] + [["T" if v else "F" for v in row] for row in self]
        widths = [len(c) for c in self.columns]
        return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows)

    def __repr__(self):
        return str(self)
