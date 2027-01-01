"""Logics with more values than true and false."""

from itertools import count, product

from ..core.fraction import Fraction
from ..logic.conditions import solve_conditions
from ..logic.forms import _names_in
from ..logic.propositions import Proposition
from ..logic.reading import _write

__all__ = ["ManyValuedLogic"]

_MOST_CASES = 1_000_000
_SIGNS = ("not", "and", "or", "->", "<->", "xor")
_ZERO, _ONE = Fraction(0), Fraction(1)


def _with_letters(order, designated, implies=None, **more):
    """Values from the least true one to the truest."""
    place = {v: k for k, v in enumerate(order)}
    operations = {"not": lambda a: order[-1 - place[a]], "and": lambda a, b: min(a, b, key=place.get),
                  "or": lambda a, b: max(a, b, key=place.get), **more}
    if implies:
        operations["->"] = implies
    return order[::-1], designated, operations


def _belnap():
    # Each value is what you were told: (that it is true, that it is false).
    told = {"T": (1, 0), "B": (1, 1), "N": (0, 0), "F": (0, 1)}
    name = {pair: v for v, pair in told.items()}
    return "TBNF", "TB", {
        "not": lambda a: name[told[a][::-1]],
        "and": lambda a, b: name[told[a][0] & told[b][0], told[a][1] | told[b][1]],
        "or": lambda a, b: name[told[a][0] | told[b][0], told[a][1] & told[b][1]]}


def _broken(a, b, value):
    return "U" if "U" in (a, b) else value


_LETTERS = {
    "classical": lambda: _with_letters("FT", "T"),
    "kleene": lambda: _with_letters("FUT", "T"),
    "priest": lambda: _with_letters("FBT", "TB"),
    "bochvar": lambda: ("TUF", "T", {
        "not": lambda a: {"T": "F", "F": "T", "U": "U"}[a], "and": lambda a, b: _broken(a, b, min(a, b)),
        "or": lambda a, b: _broken(a, b, max(a, b))}),
    "belnap": _belnap}
_NUMBERS = {
    "lukasiewicz": {"not": lambda a: 1 - a, "and": min, "or": max, "->": lambda a, b: min(_ONE, 1 - a + b)},
    "godel": {"not": lambda a: Fraction(a == 0), "and": min, "or": max, "->": lambda a, b: _ONE if a <= b else b}}


class ManyValuedLogic:
    """A logic where a statement can have other values than true and false.

    Parameters
    ----------
    name : str or iterable
        One of these, or your own values:

        =================  ===============  =====================================================================
        ``"kleene"``       T U F            U is "unknown"
        ``"priest"``       T B F            B is "both", for paradoxes. It counts as true
        ``"bochvar"``      T U F            U is "meaningless", and makes everything that it is in meaningless
        ``"belnap"``       T B N F          what you were told: only that it is true, both, nothing, only that it is false
        ``"lukasiewicz"``  0 to 1           how true it is. ``p -> q`` loses as much as q is less true than p
        ``"godel"``        0 to 1           only the order matters. ``p -> q`` is q if that is less true than p, and 1 otherwise
        ``"classical"``    T F              ordinary logic
        =================  ===============  =====================================================================

    count : int, optional
        For the last two with numbers, how many values there are: 3 means 0, 1/2 and 1. Without it, all numbers from 0 to 1 are
        values, which is also called fuzzy logic.
    designated : iterable, optional
        For your own values, those that count as true.
    operations : dict, optional
        For your own values, what "not", "and", "or", "->", "<->" and "xor" do, as functions or as dicts. Without the
        last three, ``p -> q`` is ``not p or q``, ``p <-> q`` is ``(p -> q) and (q -> p)``, and xor is its opposite.

    Raises
    ------
    ValueError
        If there is no such logic, or an operation gives something that isn't a value.

    See Also
    --------
    Proposition : Statements in ordinary logic.
    IntuitionisticFormula : A logic that no finite number of values can describe.

    Notes
    -----
    Statements are written as for a Proposition. ``true`` and ``false`` are T and F, or 1 and 0. A statement is always true (a tautology) if
    its value counts as true in every case, and a conclusion follows from premises if it counts as true whenever all of them do.

    With all numbers from 0 to 1, the logic of Łukasiewicz is decided by solve_conditions, which knows how to find such numbers, and
    the one of Gödel by trying as many values as there are variables, and two more.

    In the logic of Łukasiewicz there is another "and", which adds up what is missing. Write it as ``not (p -> not q)``.

    Examples
    --------
    >>> kleene = ManyValuedLogic("kleene")
    >>> kleene.value("p or not p", p="U")
    'U'
    >>> kleene.truth_table("p -> q")
    p  q  p -> q
    T  T  T
    T  U  U
    T  F  F
    U  T  T
    U  U  U
    U  F  U
    F  T  T
    F  U  T
    F  F  T

    From a contradiction everything follows in ordinary logic, but not if a statement can be both true and false:

    >>> priest = ManyValuedLogic("priest")
    >>> priest.entails(["p", "not p"], "q"), priest.counterexample(["p", "not p"], "q")
    (False, {'p': 'B', 'q': 'F'})
    >>> fuzzy = ManyValuedLogic("lukasiewicz")
    >>> print(fuzzy.value("p -> q", p="0.9", q="0.7"))
    4/5
    >>> fuzzy.is_tautology("(p -> q) or (q -> p)"), fuzzy.is_tautology("p or not p")
    (True, False)
    """

    __slots__ = {"name": "The name of the logic, or None for your own.", "values": "The values, the truest first, or None for all numbers "
                 "from 0 to 1.", "designated": "The values that count as true.", "_operations": "", "_top": "", "_bottom": ""}

    def __init__(self, name, count=None, *, designated=None, operations=None):
        self.name = None
        if isinstance(name, str):
            self.name = name = name.lower().replace("ł", "l").replace("ö", "o")
            if designated is not None or operations is not None:
                raise ValueError("give either a name or your own values")
            if name in _NUMBERS:
                if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 2):
                    raise ValueError("count must be a whole number, and at least 2")
                self.values = None if count is None else tuple(Fraction(k, count - 1) for k in range(count - 1, -1, -1))
                self.designated, self._operations = (_ONE,), dict(_NUMBERS[name])
                self._top, self._bottom = _ONE, _ZERO
                return
            if name not in _LETTERS:
                raise ValueError(f"there is no logic {name!r}. There are {', '.join([*_LETTERS, *_NUMBERS])}")
            values, designated, operations = _LETTERS[name]()
        else:
            values = name
            if designated is None or operations is None:
                raise ValueError("your own values need designated and operations")
        if count is not None:
            raise ValueError("count is only for the logics where the values are numbers")
        self.values = tuple(dict.fromkeys(values))
        self.designated = tuple(v for v in self.values if v in tuple(designated))
        if len(self.designated) != len(set(designated)):
            raise ValueError("each of the designated values must be one of the values")
        self._top, self._bottom = ("T", "F") if self.name else (self._truth(True), self._truth(False))
        self._operations = {}
        for sign, rule in operations.items():
            if sign not in _SIGNS:
                raise ValueError(f"there is no sign {sign!r}. There are {', '.join(_SIGNS)}")
            table = self._operations[sign] = {}
            for inputs in product(self.values, repeat=1 if sign == "not" else 2):
                if callable(rule):
                    found = rule(*inputs)
                else:
                    key = inputs[0] if sign == "not" else inputs
                    if key not in rule:
                        raise ValueError(f"{sign!r} has no value for {key!r}")
                    found = rule[key]
                if found not in self.values:
                    raise ValueError(f"{sign!r} gives {found!r}, which isn't a value")
                table[inputs] = found

    def _truth(self, side):
        """What "true" or "false" is among your own values, if it is clear."""
        for v in ("T", "F")[not side], side, int(side):
            if v in self.values:
                return v
        return None

    # ----- values -----

    def _value_of(self, v):
        """What a value given by the user stands for."""
        if self.name in _NUMBERS:
            try:
                x = Fraction(str(v)) if isinstance(v, float) else Fraction(v)
            except (ValueError, TypeError):
                raise ValueError(f"{v!r} isn't a number from 0 to 1") from None
            if not 0 <= x <= 1 or self.values and x not in self.values:
                raise ValueError(f"{v!r} isn't one of the values")
            return x
        if v in self.values:
            return v
        if isinstance(v, bool) and self._truth(v) is not None:
            return self._truth(v)
        raise ValueError(f"{v!r} isn't one of the values {', '.join(map(str, self.values))}")

    def _apply(self, sign, *inputs):
        rule = self._operations.get(sign)
        if rule is not None:
            return rule(*inputs) if callable(rule) else rule[inputs]
        if sign == "->":
            return self._apply("or", self._apply("not", inputs[0]), inputs[1])
        if sign == "<->":
            return self._apply("and", self._apply("->", *inputs), self._apply("->", *inputs[::-1]))
        if sign == "xor":
            return self._apply("not", self._apply("<->", *inputs))
        raise ValueError(f"this logic has no {sign!r}")

    def _work(self, tree, values):
        op = tree[0]
        if op == "var":
            return values[tree[1]]
        if op in ("true", "false"):
            found = self._top if op == "true" else self._bottom
            if found is None:
                raise ValueError(f"this logic has no value for {op!r}")
            return found
        first, *rest = (self._work(part, values) for part in tree[1:])
        if op == "not":
            return self._apply("not", first)
        for other in rest:
            first = self._apply(op, first, other)
        return first

    def value(self, statement, values=None, /, **named):
        """The value of a statement when its variables have these, as value("p -> q", p="U", q="F") or with a dict."""
        named, tree = {**(values or {}), **named}, Proposition(statement)._tree
        missing = [name for name in _names_in(tree) if name not in named]
        if missing:
            raise ValueError(f"no value for {', '.join(missing)}")
        return self._work(tree, {name: self._value_of(named[name]) for name in _names_in(tree)})

    def _cases(self, names, values=None):
        values = values or self.values
        if values is None:
            raise ValueError("there are endlessly many values. Give the logic a count, such as ManyValuedLogic('godel', 3)")
        if len(values) ** len(names) > _MOST_CASES:
            raise ValueError(f"{len(names)} variables with {len(values)} values have too many cases")
        for row in product(values, repeat=len(names)):
            yield dict(zip(names, row))

    def truth_table(self, statement):
        """The value of a statement in every case. Each row is a tuple with the values of the variables and then its own."""
        tree = Proposition(statement)._tree
        names = _names_in(tree)
        return _Table([*names, _write(tree)], [(*case.values(), self._work(tree, case)) for case in self._cases(names)])

    # ----- questions -----

    def is_tautology(self, statement):
        """Does it count as true in every case?"""
        return self.counterexample([], statement) is None

    def is_satisfiable(self, statement):
        """Does it count as true in at least one case?"""
        return self._find([Proposition(statement)._tree], None) is not None

    def entails(self, premises, conclusion):
        """Does the conclusion count as true in every case where all the premises do?"""
        return self.counterexample(premises, conclusion) is None

    def is_equivalent(self, one, other):
        """Do both statements have the same value in every case?"""
        a, b = Proposition(one)._tree, Proposition(other)._tree
        if self.values is None and self.name == "lukasiewicz":
            return self.counterexample([], Proposition(one).iff(other)) is None
        names = _names_in(("and", a, b))
        return all(self._work(a, case) == self._work(b, case) for case in self._cases(names, self._enough(names)))

    def counterexample(self, premises, conclusion):
        """Values where all the premises count as true and the conclusion doesn't, as a dict, or None if there are none."""
        if isinstance(premises, (str, Proposition)):
            premises = [premises]
        return self._find([Proposition(p)._tree for p in premises], Proposition(conclusion)._tree)

    def _enough(self, names):
        """For the logic of Gödel only the order of the values matters, so these are enough."""
        n = len(names) + 1
        return self.values or tuple(Fraction(k, n) for k in range(n, -1, -1))

    def _find(self, true, untrue):
        names = _names_in(("and", *true, *([untrue] if untrue else [])))
        if self.values is None and self.name == "lukasiewicz":
            return _numbers(true, untrue, names)
        for case in self._cases(names, self._enough(names)):
            if all(self._work(t, case) in self.designated for t in true) and not (
                    untrue and self._work(untrue, case) in self.designated):
                return case
        return None

    def __reduce__(self):      # for pickle and copy
        if self.name is None:
            return ManyValuedLogic._again, (self.values, self.designated, self._operations)
        return ManyValuedLogic, (self.name,) if self.name in _LETTERS or self.values is None else (self.name, len(self.values))

    @staticmethod
    def _again(values, designated, tables):
        return ManyValuedLogic(values, designated=designated, operations={
            sign: {key[0] if sign == "not" else key: v for key, v in table.items()} for sign, table in tables.items()})

    def __repr__(self):
        if self.name in _NUMBERS:
            return f"ManyValuedLogic({self.name!r}{'' if self.values is None else f', {len(self.values)}'})"
        return f"ManyValuedLogic({self.name!r})" if self.name else \
            f"<logic with the values {', '.join(map(str, self.values))}, where {', '.join(map(str, self.designated))} count as true>"


class _Table(list):
    """The rows of a truth table, which shows itself as one."""

    def __init__(self, columns, rows):
        super().__init__(rows)
        self.columns = tuple(columns)

    def __repr__(self):
        rows = [self.columns] + [tuple(map(str, row)) for row in self]
        widths = [max(map(len, column)) for column in zip(*rows)]
        return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows)


def _numbers(true, untrue, names):
    """Numbers from 0 to 1 for the logic of Łukasiewicz where some statements have the value 1 and one doesn't. Each part of a
    statement gets a name for its value, with conditions for what that is."""
    place, known = {name: f"v{k}" for k, name in enumerate(names)}, {}
    number = count()
    conditions = [f"0 <= {v} and {v} <= 1" for v in place.values()]

    def of(tree):
        """A sum that is the value."""
        op = tree[0]
        if op == "var":
            return place[tree[1]]
        if op in ("true", "false"):
            return "1" if op == "true" else "0"
        if tree not in known:
            parts = [of(part) for part in tree[1:]]
            known[tree] = f"1 - ({parts[0]})" if op == "not" else parts[0]
            for b in parts[1:]:
                a, x = known[tree], f"w{next(number)}"
                known[tree] = x
                if op in ("and", "or"):
                    sign = "<=" if op == "and" else ">="
                    conditions.append(f"{x} {sign} {a} and {x} {sign} {b} and ({x} = {a} or {x} = {b})")
                elif op == "->":
                    conditions.append(f"({a} <= {b} and {x} = 1) or ({a} > {b} and {x} = 1 - ({a}) + {b})")
                else:                                      # how far apart they are
                    far = x if op == "xor" else f"1 - {x}"
                    conditions.append(f"({a} <= {b} and {far} = {b} - ({a})) or ({a} > {b} and {far} = {a} - ({b}))")
        return known[tree]
    conditions += [f"{of(tree)} = 1" for tree in true]
    if untrue:
        conditions.append(f"{of(untrue)} < 1")
    found = solve_conditions(conditions or ["0 = 0"])
    return None if found is None else {name: Fraction(found.get(v, 0)) for name, v in place.items()}
