"""Number systems made from your own rules for + and *, and the laws they obey."""

from inspect import signature
from itertools import product

from ..core.num import Num
from ..core.precision import _whole_number
from ..core.randomness import Random
from .rings import Ring, RingElement, ZZ

__all__ = ["NumberSystem"]

_MOST_FOR_LAWS = 300              # elements; some laws are about all triples of them
_MOST_TRIES = 50000               # for a law in a system without a list of elements
_MOST_COMBINATIONS = 10 ** 7      # for a law of your own in a system with one

_FORMULAS = {
    "+ closed": "a + b is in the system",
    "+ associative": "(a + b) + c = a + (b + c)",
    "+ commutative": "a + b = b + a",
    "zero": "a + 0 = 0 + a = a",
    "negatives": "a + -a = -a + a = 0",
    "* closed": "a * b is in the system",
    "* associative": "(a * b) * c = a * (b * c)",
    "* commutative": "a * b = b * a",
    "one": "a * 1 = 1 * a = a",
    "inverses": "a * 1/a = 1/a * a = 1, unless a = 0",
    "left distributive": "a * (b + c) = a*b + a*c",
    "right distributive": "(a + b) * c = a*c + b*c",
    "zero times": "a * 0 = 0 * a = 0",
    "no zero divisors": "a * b = 0 only if a = 0 or b = 0",
}

_OUTSIDE = object()               # what you get from a sum or product that isn't in the system
_NOTHING = object()               # no 0, no inverse, ...


class Law:
    """What was found out about one law."""

    __slots__ = ("name", "formula", "holds", "example", "verdict")

    def __init__(self, name, holds, verdict, example=None):
        self.name, self.formula = name, _FORMULAS[name]
        self.holds = holds            # True, False, or None if that isn't certain
        self.verdict = verdict        # the same in words
        self.example = example        # elements that break it

    @property
    def _good(self):
        """Is there nothing against it?"""
        return self.holds or self.holds is None and self.verdict in ("seems so", "not checked")

    def _result(self):
        if self.example is None:
            return self.verdict
        values = ", ".join(f"{n} = {x!r}" for n, x in zip("abc", self.example))
        return f"{self.verdict}: {values}"

    def __repr__(self):
        return f"{self.formula}: {self._result()}"


class Laws(dict):
    """{name: Law}, shown as a table."""

    def __repr__(self):
        names, formulas = max(map(len, self)), max(len(law.formula) for law in self.values())
        return "\n".join(f"{name:{names}}  {law.formula:{formulas}}  {law._result()}"
                         for name, law in self.items())


class SystemNumber:
    """A number in a NumberSystem. You get one when you call the system."""

    __slots__ = ("system", "value")

    def __init__(self, system, value):
        self.system, self.value = system, value

    def _with(self, rule, other, swap=False):
        S = self.system
        a, b = self.value, S._read(other)
        return SystemNumber(S, rule(b, a) if swap else rule(a, b))

    def __add__(self, other):
        return self._with(self.system._add, other)

    def __radd__(self, other):
        return self._with(self.system._add, other, True)

    def __mul__(self, other):
        return self._with(self.system._mul, other)

    def __rmul__(self, other):
        return self._with(self.system._mul, other, True)

    def __neg__(self):
        return SystemNumber(self.system, self.system._neg(self.value))

    def __sub__(self, other):
        return self + -self.system(other)

    def __rsub__(self, other):
        return self.system(other) + -self

    def inverse(self):
        """The b with self * b = b * self = 1. ZeroDivisionError if there is none."""
        return SystemNumber(self.system, self.system._inverse(self.value))

    def __truediv__(self, other):
        return self * self.system(other).inverse()

    def __rtruediv__(self, other):
        return self.system(other) * self.inverse()

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, Num)):
            return NotImplemented
        return SystemNumber(self.system, self.system._power(self.value, _whole_number(n, "**")))

    def __eq__(self, other):
        if isinstance(other, SystemNumber):
            return other.system is self.system and self.system._same(self.value, other.value)
        try:
            return self.system._same(self.value, self.system._read(other))
        except (TypeError, ValueError):
            return False

    def __hash__(self):
        if self.system._equal is not None:
            raise TypeError("numbers that you compare in your own way can't be in a set or dict")
        return hash(self.value)

    def __repr__(self):
        return str(self.value)


class NumberSystem:
    """A number system with your own rules for + and ``*``.

    Parameters
    ----------
    add, multiply : callable or list of list
        Functions of two values that give a + b and a * b. For a system with a few elements each
        can also be a table: row i, column j has the answer for elements i and j.
    elements : iterable, optional
        All the elements: whole numbers, text, tuples, or anything else that can be in a set. If
        both rules are tables and you leave it out, they are 0, 1, 2, ...
    samples : iterable, optional
        For a system with infinitely many elements: some of them, to try the laws with. They are
        the whole numbers from -5 to 5 if you leave out both elements and samples.
    zero, one : object, optional
        For infinitely many elements: the 0 and 1. If you leave them out they are looked for among
        the samples.
    negative, inverse : callable, optional
        For infinitely many elements: functions that give -a and 1/a. If you leave them out these
        are looked for among the samples. inverse can raise a ZeroDivisionError.
    contains : callable, optional
        For infinitely many elements: a function that says if a value is in the system.
    equal : callable, optional
        For infinitely many elements: a function that says if two values are the same. You need it
        if your rules round, because then the two sides of a law can differ in the last digit.
    name : str, optional
        A name to show.

    Raises
    ------
    ValueError
        If there are no elements, one is there twice, or a table has the wrong size.
    TypeError
        If a rule is neither a function nor a table, or an element can't be in a set.

    See Also
    --------
    Ring : Ready-made systems that obey the laws of a ring.
    CayleyDickson : Quaternions, octonions and so on.
    Base : Write numbers with your own base and digits.

    Notes
    -----
    Call the system to get a number, as in ``S(2)``. Then ``+ - * /``, whole powers and == work,
    also with plain values. ``a - b`` is a + (-b), ``a / b`` is a times the inverse of b, and
    ``a**3`` is (a*a)*a. x.value is the plain value, and x.inverse() the inverse.

    laws() checks 14 laws. With a list of elements it tries every case, so "yes" is a proof. With
    samples it only tries those: "no" is still certain if your rules don't round, but "seems so" is
    not a proof.

    If the system obeys the laws of a ring, ring() makes it a Ring, for polynomials, matrices, ideals
    and so on.

    Examples
    --------
    The whole numbers from 0 to 3, where + takes the larger one and ``*`` the smaller one:

    >>> S = NumberSystem(max, min, range(4))
    >>> S(1) + S(3), S(1) * S(3)
    (3, 1)
    >>> S.laws()
    + closed            a + b is in the system               yes
    + associative       (a + b) + c = a + (b + c)            yes
    + commutative       a + b = b + a                        yes
    zero                a + 0 = 0 + a = a                    yes
    negatives           a + -a = -a + a = 0                  no: a = 1
    * closed            a * b is in the system               yes
    * associative       (a * b) * c = a * (b * c)            yes
    * commutative       a * b = b * a                        yes
    one                 a * 1 = 1 * a = a                    yes
    inverses            a * 1/a = 1/a * a = 1, unless a = 0  no: a = 1
    left distributive   a * (b + c) = a*b + a*c              yes
    right distributive  (a + b) * c = a*c + b*c              yes
    zero times          a * 0 = 0 * a = 0                    yes
    no zero divisors    a * b = 0 only if a = 0 or b = 0     yes
    >>> S.zero, S.one, S.describe()
    (0, 3, 'commutative semiring')

    Infinitely many: pairs of whole numbers with a unit whose square is 1.

    >>> S = NumberSystem(lambda a, b: (a[0] + b[0], a[1] + b[1]),
    ...                  lambda a, b: (a[0]*b[0] + a[1]*b[1], a[0]*b[1] + a[1]*b[0]),
    ...                  samples=[(a, b) for a in range(-2, 3) for b in range(-2, 3)])
    >>> S((1, 2)) * S((3, 1))
    (5, 7)
    >>> S.describe()
    'seems to be a commutative ring'
    >>> S.laws()["no zero divisors"]
    a * b = 0 only if a = 0 or b = 0: no: a = (-2, -2), b = (-2, 2)
    """

    def __init__(self, add, multiply, elements=None, *, samples=None, zero=None, one=None,
                 negative=None, inverse=None, contains=None, equal=None, name=None):
        if elements is None and not callable(add) and not callable(multiply):
            elements = range(len(add))
        self.name, self._cache = name, {}
        self._given = {"zero": zero, "one": one, "negatives": negative, "inverses": inverse}
        self._contains, self._equal = contains, equal
        self._elements = self._places = None
        if elements is not None:
            extra = {"samples": samples, "contains": contains, "equal": equal, "zero": zero,
                     "one": one, "negative": negative, "inverse": inverse}
            for key, value in extra.items():
                if value is not None:
                    raise TypeError(f"{key} is only for a system without a list of elements")
            self._elements = list(elements)
            try:
                self._places = {x: i for i, x in enumerate(self._elements)}
            except TypeError:
                raise TypeError("the elements must be values that can be in a set, "
                                "such as numbers, text or tuples") from None
            if not self._elements:
                raise ValueError("a number system needs at least one element")
            if len(self._places) < len(self._elements):
                twice = next(x for i, x in enumerate(self._elements) if self._places[x] != i)
                raise ValueError(f"{twice} is there twice")
            self._values = self._elements
        else:
            self._values = list(range(-5, 6) if samples is None else samples)
            if not self._values:
                raise ValueError("give at least one sample")
            for x in self._values:
                if not self._has(x):
                    raise ValueError(f"the sample {x} is not in the system")
        self._rules = [self._rule(add, "add"), self._rule(multiply, "multiply")]

    def _rule(self, rule, what):
        if callable(rule):
            return rule
        if not isinstance(rule, (list, tuple)):
            raise TypeError(f"{what} must be a function of two values, or a table")
        if self._places is None:
            raise ValueError("a table needs the list of elements")
        rows, places, n = [tuple(r) for r in rule], self._places, len(self._elements)
        if len(rows) != n or any(len(r) != n for r in rows):
            raise ValueError(f"the table for {what} needs {n} rows of {n}")
        return lambda a, b: rows[places[a]][places[b]]

    # -- values: what the rules take and give --
    def _has(self, x):
        if self._places is None:
            return self._contains is None or bool(self._contains(x))
        try:
            return x in self._places
        except TypeError:
            return False

    def _same(self, a, b):
        return a == b if self._equal is None else bool(self._equal(a, b))

    def _read(self, x):
        if isinstance(x, SystemNumber):
            if x.system is not self:
                raise TypeError(f"{x} is from another number system")
            return x.value
        if not self._has(x):
            raise ValueError(f"{x} is not in this number system")
        return x if self._places is None else self._elements[self._places[x]]

    def _apply(self, which, a, b):
        c = self._rules[which](a, b)
        if not self._has(c):
            raise ValueError(f"{a} {'+*'[which]} {b} = {c} is not in this number system")
        return c if self._places is None else self._elements[self._places[c]]

    def _add(self, a, b):
        return self._apply(0, a, b)

    def _mul(self, a, b):
        return self._apply(1, a, b)

    def _maybe(self, which, a, b):
        """The same, but _OUTSIDE instead of an error, also if a or b is that."""
        if a is _OUTSIDE or b is _OUTSIDE:
            return _OUTSIDE
        c = self._rules[which](a, b)
        return c if self._has(c) else _OUTSIDE

    def _neg(self, a):
        if self._identity("zero") is _NOTHING:
            raise ValueError("this number system has no 0, and so no negatives")
        b = self._partner("negatives", a)
        if b is _NOTHING:
            raise ValueError(f"{a} has no negative" + self._hint("negative"))
        return b

    def _inverse(self, a):
        if self._identity("one") is _NOTHING:
            raise ZeroDivisionError("this number system has no 1, and so no inverses")
        b = self._partner("inverses", a)
        if b is _NOTHING:
            raise ZeroDivisionError(f"{a} has no inverse" + self._hint("inverse"))
        return b

    def _hint(self, what):
        known = self._places is not None or self._given[what + "s"] is not None
        return "" if known else f" among the samples. You can give a function: {what}="

    def _power(self, a, n):
        if n < 0:
            a, n = self._inverse(a), -n
        if not n:
            return self.one.value
        powers, places = [a], {}
        while len(powers) < n:
            if self._places is not None:                 # they repeat sooner or later
                if powers[-1] in places:
                    start = places[powers[-1]]
                    return powers[start + (n - 1 - start) % (len(powers) - 1 - start)]
                places[powers[-1]] = len(powers) - 1
                powers.append(self._mul(powers[-1], a))
            else:
                a_n, n = self._mul(powers[0], a), n - 1
                powers = [a_n]
        return powers[-1]

    # -- 0, 1, negatives and inverses --
    def _known(self, what, find):
        if what not in self._cache:
            self._cache[what] = find()
        return self._cache[what]

    def _is_identity(self, which, e):
        return next((a for a in self._values
                     if not all(x is not _OUTSIDE and self._same(x, a) for x in
                                (self._maybe(which, a, e), self._maybe(which, e, a)))), _NOTHING)

    def _identity(self, name):
        """The value of the 0 or 1, or _NOTHING."""
        def find():
            given = self._given[name]
            return next((e for e in (self._values if given is None else [self._read(given)])
                         if self._is_identity(name == "one", e) is _NOTHING), _NOTHING)
        return self._known(name, find)

    def _partner(self, name, a):
        """The value of -a or 1/a, or _NOTHING."""
        which, given = name == "inverses", self._given[name]
        e = self._identity("one" if which else "zero")
        if e is _NOTHING:
            return _NOTHING
        if given is not None:
            try:
                tries = [given(a)]
            except ZeroDivisionError:
                return _NOTHING
            if not self._has(tries[0]):
                return _NOTHING
        else:
            tries = self._values

        def good(b):
            return all(x is not _OUTSIDE and self._same(x, e) for x in
                       (self._maybe(which, a, b), self._maybe(which, b, a)))
        return next((b for b in tries if good(b)), _NOTHING)

    # -----------------------------------------------------------------------
    # The laws. With a list of elements and two rules that stay in it, the work
    # is done with tables of places. There a law about three elements needn't
    # be tried with every triple. If (x b) y = x (b y) for all x and y holds for
    # two b, then it holds for their product, so the b that generate the others
    # are enough. In the same way a (b + c) = a b + a c is only needed for the c
    # that generate the others by +, as long as + is associative.
    #
    # Otherwise the rules are used as they are. What leads out of the system
    # says nothing about a law.
    # -----------------------------------------------------------------------

    def _tuples(self, k):
        """The values to try a law about k elements with."""
        values = self._values
        if self._places is not None or len(values) ** k <= _MOST_TRIES:
            return product(values, repeat=k)
        chance = Random(1)
        return (tuple(chance.choice(values) for _ in range(k)) for _ in range(_MOST_TRIES))

    def _broken(self, k, sides):
        """Values for which the two sides differ, or None."""
        for values in self._tuples(k):
            left, right = sides(*values)
            if left is not _OUTSIDE and right is not _OUTSIDE and not self._same(left, right):
                return values
        return None

    def _tables(self):
        """The tables of + and * with places, None for one that leads out."""
        def find():
            out = []
            for which in (0, 1):
                rule, places, rows = self._rules[which], self._places, []
                for a in self._elements:
                    answers = [rule(a, b) for b in self._elements]
                    if not all(self._has(c) for c in answers):
                        rows = None
                        break
                    rows.append([places[c] for c in answers])
                out.append(rows)
            return out
        return self._known("tables", find)

    def _associative(self, which):
        table = self._tables()[which] if self._places is not None else None
        if table is None:
            op = self._maybe
            return self._broken(3, lambda a, b, c: (op(which, op(which, a, b), c),
                                                    op(which, a, op(which, b, c))))
        for b in _generators(table):
            for a, row in enumerate(table):
                left, right = table[row[b]], [row[x] for x in table[b]]
                if left != right:
                    c = next(c for c, (x, y) in enumerate(zip(left, right)) if x != y)
                    return tuple(self._elements[i] for i in (a, b, c))
        return None

    def _distributive(self, left, add_associative):
        plus, times = self._tables() if self._places is not None else (None, None)
        if plus is None or times is None:
            op = self._maybe
            if left:
                return self._broken(3, lambda a, b, c: (
                    op(1, a, op(0, b, c)), op(0, op(1, a, b), op(1, a, c))))
            return self._broken(3, lambda a, b, c: (
                op(1, op(0, a, b), c), op(0, op(1, a, c), op(1, b, c))))
        if not left:
            times = [list(column) for column in zip(*times)]
        columns = list(zip(*plus))                         # columns[c][b] = b + c
        for c in _generators(plus) if add_associative else range(len(plus)):
            for a, row in enumerate(times):
                shifted = columns[row[c]]
                one, other = [row[x] for x in columns[c]], [shifted[x] for x in row]
                if one != other:
                    b = next(b for b, (x, y) in enumerate(zip(one, other)) if x != y)
                    return tuple(self._elements[i] for i in ((a, b, c) if left else (b, c, a)))
        return None

    def laws(self):
        """Which laws hold, as a table. laws()["+ commutative"] is one of them, with
        .holds (True, False, or None if it isn't certain), .example (elements that break
        it), .formula and .verdict."""
        return self._known("laws", self._find_laws)

    def _find_laws(self):
        finite = self._places is not None
        if finite and len(self._elements) > _MOST_FOR_LAWS:
            raise ValueError(f"checking the laws is for up to {_MOST_FOR_LAWS} elements. For "
                             "more, give some of them as samples")
        found = Laws()

        def put(name, broken):
            """broken: the values that break it, or None"""
            if broken is not None:
                found[name] = Law(name, False, "no",
                                  tuple(SystemNumber(self, x) for x in broken))
            else:
                found[name] = Law(name, *((True, "yes") if finite else (None, "seems so")))

        zero, one = self._identity("zero"), self._identity("one")
        op, same = self._maybe, self._same
        for which, sign in enumerate("+*"):
            if finite or self._contains is not None:
                put(sign + " closed", next((v for v in self._tuples(2)
                                            if op(which, *v) is _OUTSIDE), None))
            else:
                found[sign + " closed"] = Law(sign + " closed", None, "not checked")
            put(sign + " associative", self._associative(which))
            put(sign + " commutative", self._broken(2, lambda a, b: (op(which, a, b),
                                                                     op(which, b, a))))
            name, partners = ("one", "inverses") if which else ("zero", "negatives")
            given, e = self._given[name], one if which else zero
            if e is not _NOTHING:
                put(name, None)
            elif given is not None:
                put(name, (self._is_identity(which, self._read(given)),))
            else:
                found[name] = Law(name, False if finite else None, "no" if finite else "none found")
            if e is _NOTHING:
                sure = found[name].holds is False
                found[partners] = Law(partners, False if sure else None,
                                      f"there is no {which}" if sure else f"no {which} found")
                continue
            alone = next((a for a in self._values
                          if not (which and zero is not _NOTHING and same(a, zero))
                          and self._partner(partners, a) is _NOTHING), _NOTHING)
            if alone is _NOTHING or finite or self._given[partners] is not None:
                put(partners, None if alone is _NOTHING else (alone,))
            else:
                found[partners] = Law(partners, None, "none found", (SystemNumber(self, alone),))
        sums_associate = found["+ associative"].holds
        put("left distributive", self._distributive(True, sums_associate))
        put("right distributive", self._distributive(False, sums_associate))
        if zero is _NOTHING:
            text = found["negatives"].verdict
            for name in ("zero times", "no zero divisors"):
                found[name] = Law(name, None, text)
        else:
            put("zero times", next(((a,) for a in self._values if not all(
                x is _OUTSIDE or same(x, zero) for x in (op(1, a, zero), op(1, zero, a)))), None))
            nonzero = [a for a in self._values if not same(a, zero)]
            put("no zero divisors", next(
                ((a, b) for a in nonzero for b in nonzero
                 for c in [op(1, a, b)] if c is not _OUTSIDE and same(c, zero)), None))
        return Laws((name, found[name]) for name in _FORMULAS)

    def _obeys(self, *names):
        laws = self.laws()
        return all(laws[name]._good for name in names)

    def _kind(self):
        both = "+ closed", "+ associative", "+ commutative", "zero", "* closed", \
            "left distributive", "right distributive"
        ok = self._obeys
        if not ok(*both):
            return None
        commutative = "commutative " if ok("* commutative") else ""
        if not ok("negatives"):
            return commutative + "semiring" if ok("* associative", "one", "zero times") else None
        if not ok("* associative"):
            return "nonassociative ring"
        if not ok("one"):
            return commutative + "ring without 1"
        if not self._same(self._identity("zero"), self._identity("one")):
            if ok("inverses"):
                return "field" if commutative else "division ring"
            if commutative and ok("no zero divisors"):
                return "integral domain"
        return commutative + "ring"

    def describe(self):
        """What kind of system it is, such as 'field', 'commutative ring', 'ring without 1',
        'nonassociative ring' or 'semiring'. It starts with 'seems to be' if the laws were only
        tried with samples."""
        kind = self._kind()
        if self._places is not None:
            return kind or "neither a ring nor a semiring"
        if kind is None:
            return "seems to be neither a ring nor a semiring"
        return f"seems to be a{'n' if kind[0] in 'aeiou' else ''} {kind}"

    def counterexample(self, law):
        """Numbers that break a law, or None if there are none. The law is a name from laws(),
        or a function that says if it holds for some numbers:

            S.counterexample(lambda a, b: (a + b)**2 == a**2 + b**2)

        With a list of elements, None is a proof. Otherwise only samples were tried. Numbers
        for which the function divides by zero are left out."""
        if isinstance(law, str):
            if law not in _FORMULAS:
                raise ValueError(f"the laws are {', '.join(_FORMULAS)}")
            return self.laws()[law].example
        k = len(signature(law).parameters)
        if self._places is not None and len(self._values) ** k > _MOST_COMBINATIONS:
            raise ValueError(f"there are {len(self._values)}**{k} cases, too many to try")
        for values in self._tuples(k):
            numbers = tuple(SystemNumber(self, x) for x in values)
            try:
                if not law(*numbers):
                    return numbers
            except ZeroDivisionError:
                pass
        return None

    def ring(self):
        """The same as a Ring, for polynomials, matrices, ideals, units and so on. A ValueError
        says which law is broken if it's not one. With samples the laws only seem to hold, and
        the ring is no more certain than they are.

        In a Ring a plain whole number n means 1 + 1 + ... + 1, so get your own elements with
        R(S(x))."""
        for name in ("+ closed", "+ associative", "+ commutative", "zero", "negatives", "* closed",
                     "* associative", "one", "left distributive", "right distributive"):
            if not self._obeys(name):
                raise ValueError(f"this is not a ring. {self.laws()[name]!r}")
        return self._known("ring", lambda: _OwnRing(self))

    # -- the elements --
    def __call__(self, x):
        return SystemNumber(self, self._read(x))

    def _special(self, name, text):
        e = self._identity(name)
        if e is _NOTHING:
            raise ValueError(f"this number system has no {text}" + (
                "" if self._places is not None or self._given[name] is not None
                else f" among the samples. You can give it: {name}="))
        return SystemNumber(self, e)

    @property
    def zero(self):
        """The number that changes nothing when you add it. ValueError if there is none."""
        return self._special("zero", "0")

    @property
    def one(self):
        """The number that changes nothing when you multiply by it. ValueError if there is none."""
        return self._special("one", "1")

    def is_finite(self):
        """Was it made with a list of elements?"""
        return self._places is not None

    def elements(self):
        """All its numbers. ValueError if there is no list of them."""
        if self._places is None:
            raise ValueError("this number system has no list of elements")
        return [SystemNumber(self, x) for x in self._elements]

    def order(self):
        """How many elements it has. ValueError if there is no list of them."""
        return len(self.elements())

    def __len__(self):
        return self.order()

    def __bool__(self):
        return True

    def __iter__(self):
        return iter(self.elements())

    def __contains__(self, x):
        return x.system is self if isinstance(x, SystemNumber) else self._has(x)

    def addition_table(self):
        """The table of a + b, as rows of numbers."""
        every = self.elements()
        return [[a + b for b in every] for a in every]

    def multiplication_table(self):
        """The table of a * b, as rows of numbers."""
        every = self.elements()
        return [[a * b for b in every] for a in every]

    def __repr__(self):
        if self.name:
            return self.name
        return "NumberSystem" + (f" with {len(self._elements)} elements" if self._places else "")


def _generators(table):
    """A few places from which the table gives all the others."""
    out, have = [], set()
    for g in range(len(table)):
        if g in have:
            continue
        out.append(g)
        pending = [g] + [table[x][g] for x in have]
        while pending:
            x = pending.pop()
            if x not in have:
                have.add(x)
                pending += [table[x][h] for h in out]
    return out


class _OwnRing(Ring):
    """A NumberSystem that obeys the laws of a ring."""

    def __init__(self, system):
        self.system = system
        self._zero, self._one = system.zero.value, system.one.value
        self._add, self._mul = system._add, system._mul

    def _key(self):
        return self.system

    def _neg(self, a):
        return self.system._neg(a)

    def _inverse(self, a):
        return self.system._inverse(a)

    def _read(self, x):
        if isinstance(x, RingElement):
            if x.ring == self:
                return x.value
            if x.ring is not ZZ:
                raise TypeError(f"{x!r} is not in {self}")
            x = x.value
        if isinstance(x, (int, float, Num)):
            return self._times_one(_whole_number(x, "a ring"))
        return self.system._read(x)

    def _times_one(self, n):
        """1 + 1 + ... + 1"""
        total, x = self._zero, self._one if n >= 0 else self._neg(self._one)
        n = abs(n)
        while n:
            if n & 1:
                total = self._add(total, x)
            n >>= 1
            if n:
                x = self._add(x, x)
        return total

    def _from_number(self, k):
        return self.system._elements[k]

    def _values(self):
        return self.system._elements

    def _text(self, a):
        return str(a)

    def _is_nilpotent(self, a):
        x = a
        for _ in range((self.order() if self.is_finite() else 1000).bit_length()):
            x = self._mul(x, x)
        return self.system._same(x, self._zero)

    def _additive_order(self, a):
        n, x = 1, a
        most = self.order() if self.is_finite() else 1000
        while not self.system._same(x, self._zero):
            x, n = self._add(x, a), n + 1
            if n > most:
                return 0
        return n

    def is_commutative(self):
        return self.system._obeys("* commutative")

    def is_field(self):
        return self.system._kind() == "field"

    def is_integral_domain(self):
        return self.system._kind() in ("field", "integral domain")

    def is_finite(self):
        return self.system.is_finite()

    def order(self):
        return self.system.order() if self.is_finite() else super().order()

    def characteristic(self):
        """How often you add 1 to get 0, or 0 if that never happens. If there is no list of
        elements, this gives up after 1000."""
        return self._additive_order(self._one)

    def __repr__(self):
        return repr(self.system)
