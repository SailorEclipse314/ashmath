"""Statements about all whole numbers or all real numbers with + and <, where "for all" and "there exists" can be decided."""

from itertools import islice, product

from ..core.float_functions import gcd, lcm
from ..core.fraction import Fraction
from .conditions import _Conditions
from .first_order import _all_names, _new_name, _put, _write, _write_term, FirstOrderFormula
from .reading import _joined

__all__ = ["decide_arithmetic"]

# ---------------------------------------------------------------------------
# A sum such as 2x - 3y + 1 is (((("x",), 2), (("y",), -3)), 1), with a factor for each
# product of names. An atom compares a sum with 0:
#
#     ("<=", sum)   ("<", sum)   ("=", sum)   ("!=", sum)
#     ("|", n, sum)   ("no |", n, sum)          n divides the sum, or doesn't
#     ("is", (name, sums), 0)   ("isn't", (name, sums), 0)      any other relation, if that is allowed
#
# A formula is True, False, an atom, or ("and", ...) or ("or", ...) of formulas.
# "not" goes into the atoms. For whole numbers a < b is a + 1 <= b.
#
# "There exists x" goes away by trying out a few values that are enough:
#   whole numbers (Cooper): if there is an x, then there is one shortly after one of
#       its lower bounds, or there are some as far down as you like
#   real numbers (Loos and Weispfenning): the lower bounds themselves, a tiny bit more than
#       them, or far down
# ---------------------------------------------------------------------------

_MOST = 60000           # atoms, before it gives up


class _TooLong(ArithmeticError):
    pass


def _sum(factors, number):
    return tuple(sorted((x, a) for x, a in factors.items() if a)), number


def _plus(a, b, factor=1):
    found = dict(a[0])
    for x, c in b[0]:
        found[x] = found.get(x, 0) + factor * c
    return _sum(found, a[1] + factor * b[1])


def _times(a, b):
    found, number = {}, a[1] * b[1]
    for x, c in (*a[0], ((), a[1])):
        for y, d in (*b[0], ((), b[1])):
            if c and d and (x or y):
                both = tuple(sorted(x + y))
                found[both] = found.get(both, 0) + c * d
    return _sum(found, number)


def _sum_of(t):
    """A term as a sum."""
    if t[0] == "name":
        return ((), Fraction(int(t[1]))) if t[1].isdigit() else ((((t[1],), Fraction(1)),), Fraction(0))
    name, parts = t[1], t[2:]
    if name in ("+", "-", "*", "/", "^"):
        sums = [_sum_of(part) for part in parts]
        if name == "-" and len(sums) == 1:
            return _times(((), Fraction(-1)), sums[0])
        a, b = sums
        if name in ("+", "-"):
            return _plus(a, b, 1 if name == "+" else -1)
        if name == "*":
            return _times(a, b)
        if name == "/" and not b[0] and b[1]:
            return _times(a, ((), 1 / b[1]))
        if name == "^" and not b[0] and b[1].denominator == 1 and 0 <= b[1] <= 20:
            found = (), Fraction(1)
            for _ in range(int(b[1])):
                found = _times(found, a)
            return found
    raise ValueError(f"{_write_term(t)!r} isn't made of +, - and products")


def _names_in(s):
    return {x for product, _ in s[0] for x in product}


class _Numbers:
    """Works with formulas about whole numbers, or about real ones."""

    def __init__(self, whole, others=False):
        self.whole, self.others, self.count = whole, others, 0

    # ----- building -----

    def atom(self, op, s, n=None):
        """An atom in its shortest form."""
        factors, number = s
        if op in ("|", "no |"):
            factors = tuple((x, a % n) for x, a in factors if a % n)
            number %= n
            common = gcd(n, int(number), *(int(a) for _, a in factors))
            n, number, factors = n // common, number / common, tuple((x, a / common) for x, a in factors)
            if n == 1 or not factors:
                return (number % n == 0) == (op == "|")
            return op, n, (factors, number)
        if not factors:
            return {"<=": number <= 0, "<": number < 0, "=": number == 0, "!=": number != 0}[op]
        scale = Fraction(lcm(*(a.denominator for _, a in factors)), gcd(*(a.numerator for _, a in factors)))
        if op in ("=", "!=") and factors[0][1] < 0:
            scale = -scale
        factors, number = tuple((x, a * scale) for x, a in factors), number * scale
        if self.whole:
            if op == "<":                             # s < 0 is s + 1 <= 0, where the number can be rounded
                op, number = "<=", Fraction(number // 1 + 1)
            elif op == "<=":
                number = Fraction(-((-number) // 1))
            elif number.denominator != 1:
                return op == "!="
        return op, (factors, number)

    def joined(self, op, parts):
        """"and" or "or" of some formulas."""
        found, ends = {}, op == "or"                  # one True is enough for "or"
        for part in parts:
            for p in part[1:] if isinstance(part, tuple) and part[0] == op else (part,):
                if p is ends:
                    return ends
                if p is not (not ends):
                    found[p] = None
        for p in found:
            if p[0] in _NO and (_NO[p[0]], *p[1:]) in found:
                return ends
        if op == "and" and len(found) > 1:
            found = self.tightest(found)
            if found is None:
                return False
        if not found:
            return not ends
        return next(iter(found)) if len(found) == 1 else (op, *found)

    @staticmethod
    def tightest(parts):
        """Without the bounds that others make needless, or None if two can't both be."""
        best = {}
        for p in parts:
            if p[0] in ("<=", "<"):
                factors, number = p[1]
                old = best.get(factors)
                if old is None or (number, p[0] == "<") > (old[1][1], old[0] == "<"):
                    best[factors] = p
        for factors, p in best.items():
            other = best.get(tuple((x, -a) for x, a in factors))
            if other is not None and (p[1][1] + other[1][1] > 0 or p[1][1] + other[1][1] == 0 and "<" in (p[0], other[0])):
                return None
        return {p: None for p in parts if p[0] not in ("<=", "<") or best[p[1][0]] == p}

    def no(self, f):
        """The opposite."""
        if isinstance(f, bool):
            return not f
        if f[0] in ("and", "or"):
            return self.joined("or" if f[0] == "and" else "and", [self.no(part) for part in f[1:]])
        if f[0] in ("<=", "<"):
            return self.atom("<" if f[0] == "<=" else "<=", _times(((), Fraction(-1)), f[1]))
        return (_NO[f[0]], *f[1:])

    def read(self, tree, wants=True):
        """The formula for a tree of a FirstOrderFormula, or its opposite."""
        op = tree[0]
        if op in ("true", "false"):
            return (op == "true") == wants
        if op == "not":
            return self.read(tree[1], not wants)
        if op in ("and", "or"):
            return self.joined(op if wants else {"and": "or", "or": "and"}[op], [self.read(part, wants) for part in tree[1:]])
        if op == "->":
            return self.joined("or" if wants else "and", [self.read(tree[1], not wants), self.read(tree[2], wants)])
        if op in ("<->", "xor"):
            first = tree[1]
            for other in tree[2:-1]:
                first = (op, first, other)
            last, same = tree[-1], (op == "<->") == wants
            return self.joined("or", [self.joined("and", [self.read(first), self.read(last, same)]),
                                      self.joined("and", [self.read(first, False), self.read(last, not same)])])
        if op in ("forall", "exists", "exists!"):
            _, x, inside, body = tree
            if inside is not None:
                raise ValueError("\"in\" doesn't work here")
            if op == "exists!":
                other = _new_name(x, _all_names(body) | {x})
                only = ("forall", other, None, ("->", _put(body, {x: ("name", other)}), ("=", ("name", other), ("name", x))))
                return self.read(("exists", x, None, _joined("and", [body, only])), wants)
            found = self.exists(x, self.read(body, op == "exists"))
            return found if (op == "exists") == wants else self.no(found)
        if op == "=":
            return self.atom("=" if wants else "!=", _plus(_sum_of(tree[1]), _sum_of(tree[2]), -1))
        name, parts = tree[1], tree[2:]
        if self.others and name not in ("<", "<=", ">", ">="):
            return "is" if wants else "isn't", (name, tuple(map(_sum_of, parts))), ((), Fraction(0))
        if name in ("<", "<=", ">", ">=") and len(parts) == 2:
            a, b = map(_sum_of, parts if name[0] == "<" else parts[::-1])
            found = self.atom(name.replace(">", "<"), _plus(a, b, -1))
            return found if wants else self.no(found)
        if name == "divides" and len(parts) == 2 and self.whole:
            n, s = map(_sum_of, parts)
            if n[0] or not n[1]:
                raise ValueError(f"{_write(tree)!r} needs a number before the comma that isn't 0")
            if any(a.denominator != 1 for _, a in (*s[0], ((), s[1]))):
                raise ValueError(f"{_write(tree)!r} has fractions")
            return self.atom("|" if wants else "no |", s, abs(int(n[1])))
        raise ValueError(f"{_write(tree)!r} isn't a comparison of numbers")

    # ----- "there exists" -----

    def exists(self, x, f):
        """A formula without x that holds if and only if some x makes f true."""
        if self.others and any(x in _names_in(s) for p in _atoms(f) if p[0] in ("is", "isn't") for s in p[1][1]):
            raise ValueError("other relations don't work next to \"there exists\"")
        if isinstance(f, bool) or x not in _names_of(f):
            return f
        if f[0] == "or":
            return self.joined("or", [self.exists(x, part) for part in f[1:]])
        parts = f[1:] if f[0] == "and" else (f,)
        free = [p for p in parts if x not in _names_of(p)]
        if free:
            return self.joined("and", free + [self.exists(x, self.joined("and", [p for p in parts if p not in free]))])
        for p in parts:                               # with a*x = t, there is no choice left
            if p[0] == "=" and abs(self.factor(x, p)) == 1 or p[0] == "=" and not self.whole:
                a = self.factor(x, p)
                t = _times(((), -1 / a), _plus(p[1], ((((x,), a),), Fraction(0)), -1))
                return self.joined("and", [self.put(x, t, q) for q in parts if q is not p])
        for p in parts if self.whole else ():         # a*x = t, so a divides t, and the rest can be about a*x
            if p[0] == "=" and self.factor(x, p):
                a = self.factor(x, p)
                t = _times(((), Fraction(-1 if a > 0 else 1)), _plus(p[1], ((((x,), a),), Fraction(0)), -1))        # |a|*x = t
                return self.joined("and", [self.atom("|", t, int(abs(a)))] + [self.put(x, t, q, int(abs(a))) for q in parts if q is not p])
        atoms = list(dict.fromkeys(_atoms(f)))
        if any(p[0] in ("is", "isn't") for p in atoms):
            raise ValueError("other relations don't work next to \"there exists\"")
        mine = [p for p in atoms if x in _names_of(p)]
        return self.whole_one(x, f, mine) if self.whole else self.real_one(x, f, mine)

    @staticmethod
    def factor(x, p):
        """What x is multiplied by in an atom."""
        found = Fraction(0)
        for some, a in p[-1][0]:
            if x in some:
                if len(some) > 1:
                    raise ValueError(f"{'*'.join(some)} is a product of unknowns, and then \"for all\" and \"there exists\" can't be decided")
                found = a
        return found

    def put(self, x, t, f, by=1):
        """A sum in place of by*x."""
        if isinstance(f, bool):
            return f
        if f[0] in ("and", "or"):
            return self.joined(f[0], [self.put(x, t, part, by) for part in f[1:]])
        self.count += 1
        if self.count > _MOST:
            raise _TooLong("this statement has too many cases to decide")
        a = self.factor(x, f)
        if not a:
            return f
        s = _plus(_times(((), Fraction(by)), _plus(f[-1], ((((x,), a),), Fraction(0)), -1)), t, a)
        return self.atom(f[0], s, *(n * by for n in f[1:-1]))

    def whole_one(self, x, f, mine):
        scale = lcm(*(int(self.factor(x, p)) for p in mine))

        def scaled(f):
            """The same about y = scale*x."""
            if f[0] in ("and", "or"):
                return self.joined(f[0], [scaled(part) for part in f[1:]])
            a = self.factor(x, f)
            if not a:
                return f
            by = scale / abs(a)
            s = _times(((), by), f[-1])
            s = tuple((y, (b / abs(b) if y == (x,) else b)) for y, b in s[0]), s[1]
            return (f[0], int(f[1] * by), s) if f[0] in ("|", "no |") else (f[0], s)
        if scale > 1:                                 # these atoms aren't in their shortest form, but that doesn't matter
            f = self.joined("and", [scaled(f), ("|", scale, ((((x,), Fraction(1)),), Fraction(0)))])
        every = lcm(1, *(p[1] for p in _atoms(f) if p[0] in ("|", "no |") and x in _names_of(p)))
        low, high = {}, {}                            # the last values that are too low, and the first that are too high
        for p in _atoms(f):
            if p[0] in ("|", "no |") or x not in _names_of(p):
                continue
            a = self.factor(x, p)
            t = _times(((), -a), _plus(p[1], ((((x,), a),), Fraction(0)), -1))        # the sum without x, as x <= t and so on
            one = (), Fraction(1)
            if p[0] == "<=":
                (high if a > 0 else low)[_plus(t, one, 1 if a > 0 else -1)] = None
            elif p[0] == "=":
                low[_plus(t, one, -1)] = high[_plus(t, one)] = None
            else:
                low[t] = high[t] = None
        down = len(low) <= len(high)

        def far(f, j):
            if f[0] in ("and", "or"):
                return self.joined(f[0], [far(part, j) for part in f[1:]])
            if f[0] in ("|", "no |"):
                return self.put(x, ((), Fraction(j)), f)
            a = self.factor(x, f)
            if not a:
                return f
            return f[0] == "!=" or f[0] == "<=" and (a > 0) == down
        found = []
        for j in range(1, every + 1):
            found.append(far(f, j))
            if found[-1] is True:
                return True
        for t in low if down else high:
            for j in range(1, every + 1):
                found.append(self.put(x, _plus(t, ((), Fraction(j if down else -j))), f))
                if found[-1] is True:
                    return True
        return self.joined("or", found)

    def real_one(self, x, f, mine):
        ends = {}                                     # {lower bound: is a tiny bit more needed?}
        for p in mine:
            a = self.factor(x, p)
            t = _times(((), -1 / a), _plus(p[1], ((((x,), a),), Fraction(0)), -1))
            if p[0] == "=" or p[0] == "<=" and a < 0:
                ends[t, False] = None
            elif p[0] == "!=" or p[0] == "<" and a < 0:
                ends[t, True] = None

        def near(f, t):
            """f for t and a tiny bit more, or far down if t is None."""
            if f[0] in ("and", "or"):
                return self.joined(f[0], [near(part, t) for part in f[1:]])
            a = self.factor(x, f)
            if not a:
                return f
            if f[0] in ("=", "!="):
                return f[0] == "!="
            if t is None:
                return a > 0
            return self.put(x, t, ("<" if a > 0 else "<=", f[1]))
        found = [near(f, None)]
        for t, more in ends:
            if found[-1] is True:
                return True
            found.append(near(f, t) if more else self.put(x, t, f))
        return self.joined("or", found)

    # ----- without "for all" and "there exists" -----

    def solution(self, f):
        """Numbers that make it true as {product of names: number}, or None if there are none. Products are like other unknowns."""
        if isinstance(f, bool):
            return {} if f else None
        names, more = {}, []

        def term(s):
            parts = [("call", "*", _number_term(a), ("name", names.setdefault(x, f"x{len(names)}"))) for x, a in s[0]]
            found = _number_term(s[1])
            for part in parts:
                found = "call", "+", found, part
            return found

        def tree(f):
            if f[0] in ("and", "or"):
                return (f[0], *map(tree, f[1:]))
            if f[0] in ("|", "no |"):                 # sum = n*q + r, where 0 <= r < n
                q, r = ("name", names.setdefault((f[1:], "q"), f"x{len(names)}")), ("name", names.setdefault((f[1:], "r"), f"x{len(names)}"))
                n = _number_term(Fraction(f[1]))
                more.append(("and", ("=", term(f[2]), ("call", "+", ("call", "*", n, q), r)), ("rel", "<=", _ZERO, r), ("rel", "<", r, n)))
                return ("=", r, _ZERO) if f[0] == "|" else ("not", ("=", r, _ZERO))
            if f[0] in ("is", "isn't"):
                found = "rel", "is " + f[1][0], *map(term, f[1][1])
                return found if f[0] == "is" else ("not", found)
            if f[0] == "!=":
                return "not", ("=", term(f[1]), _ZERO)
            return ("=", term(f[1]), _ZERO) if f[0] == "=" else ("rel", f[0], term(f[1]), _ZERO)
        problem = _Conditions(True if self.whole else set())
        trees = [tree(f)]
        for t in trees + more:
            problem.clauses.append([problem.literal(t)])
        found = problem.solve(100, 1500)
        if found is None:
            return None
        values, _ = found
        known = {what[1]: values[x] for what, x in problem.unknowns.items()}
        return {x: known.get(name, Fraction(0)) for x, name in names.items() if all(isinstance(part, str) for part in x)}


_ZERO = ("name", "0")
_NO = {"=": "!=", "!=": "=", "|": "no |", "no |": "|", "is": "isn't", "isn't": "is"}


def _number_term(a):
    found = "name", str(abs(a.numerator))
    if a.denominator != 1:
        found = "call", "/", found, ("name", str(a.denominator))
    return ("call", "-", found) if a < 0 else found


def _atoms(f):
    if isinstance(f, bool):
        return
    if f[0] in ("and", "or"):
        for part in f[1:]:
            yield from _atoms(part)
    else:
        yield f


def _names_of(f):
    return {x for p in _atoms(f) for x in _names_in(p[-1])}


def _tree_of(f):
    """A formula as the tree of a FirstOrderFormula."""
    if isinstance(f, bool):
        return ("true",) if f else ("false",)
    if f[0] in ("and", "or"):
        return _joined(f[0], [_tree_of(part) for part in f[1:]])

    def added(parts):
        found = None
        for x, a in parts:
            t = None
            for name in x:
                t = ("name", name) if t is None else ("call", "*", t, ("name", name))
            t = _number_term(a) if t is None else t if a == 1 else ("call", "*", _number_term(a), t)
            found = t if found is None else ("call", "+", found, t)
        return found or _ZERO
    factors, number = f[-1]
    if f[0] in ("|", "no |"):
        tree = "rel", "divides", ("name", str(f[1])), added([*factors, *([((), number)] if number else [])])
        return tree if f[0] == "|" else ("not", tree)
    op = f[0]
    left = [(x, a) for x, a in factors if a > 0] + ([((), number)] if number > 0 else [])
    right = [(x, -a) for x, a in factors if a < 0] + ([((), -number)] if number < 0 else [])
    if op == "<=" and number == 1 and any(x for x, _ in left):       # x + 1 <= y looks better as x < y
        left, op = left[:-1], "<"
    if op in ("=", "!="):
        tree = "=", added(left), added(right)
        return tree if op == "=" else ("not", tree)
    return "rel", op, added(left), added(right)


def _is_whole(numbers):
    if numbers not in ("integers", "reals"):
        raise ValueError(f"numbers must be \"integers\" or \"reals\", not {numbers!r}")
    return numbers == "integers"


def holds_always(tree, whole, others=False):
    """Is this true for all values of its free names? None if that isn't known, which only happens with products of unknowns or
    statements with very many cases. A ValueError if it has other signs. With others it can have other relations, and True means
    that it holds whatever they say."""
    while tree[0] == "forall" and tree[2] is None:
        tree = tree[3]
    work = _Numbers(whole, others)
    try:
        against = work.read(tree, False)              # "there exists" is easier, and the names in front are like that now
        try:
            found = work.solution(against)
        except ArithmeticError:                       # Cooper's method always comes to an end
            for x in sorted(_names_of(against)):
                against = work.exists(x, against)
            found = {} if against else None
    except ArithmeticError:
        return None
    except ValueError:                                # a product of unknowns, next to a "there exists"
        if not any(len(x) > 1 for p in _atoms(work.read(tree, False)) for x, _ in p[-1][0]):
            raise
        return None
    if found is None:
        return True
    return None if any(len(x) > 1 for x in found) else False


def without_quantifiers(tree, whole):
    """The tree of an equivalent formula without "for all" and "there exists"."""
    return _tree_of(_Numbers(whole).read(tree))


def decide_arithmetic(statement, numbers="integers"):
    """Is a statement about all whole numbers, or all real numbers, true?

    Parameters
    ----------
    statement : str or FirstOrderFormula
        Such as ``"forall n: exists k: n = 2*k or n = 2*k + 1"``. It can use + and -, multiples such as ``2*x``,
        ``= != < <= > >=``, ``divides(3, x)`` for whole numbers, and "for all" and "there exists" in any order. Names without a "for all" are
        about all numbers too.
    numbers : str, optional
        ``"integers"`` for ..., -1, 0, 1, 2, ..., or ``"reals"``.

    Returns
    -------
    bool

    Raises
    ------
    ValueError
        If it has other signs, or a product of two unknowns next to a "there exists".
    ArithmeticError
        If it couldn't find out. That happens with products of unknowns, and for statements with very many cases.

    See Also
    --------
    eliminate_quantifiers : What a statement says about its free names.
    solve_conditions : Numbers for which something holds.
    Theory.integers : Proofs that use this, also with your own functions.

    Notes
    -----
    Statements about + and < can always be decided, which Presburger showed in 1929 for whole numbers. With x*y that is impossible for
    whole numbers, as Gödel showed. Products of unknowns are only multiplied out here and then count as new unknowns, so
    ``(x + y)*(x - y) = x*x - y*y`` is found to be true.

    For whole numbers "there exists" goes away with Cooper's method, and for real numbers with that of Loos and Weispfenning. The rest is
    for the solver of `solve_conditions`.

    Examples
    --------
    >>> decide_arithmetic("forall n: exists k: n = 2*k or n = 2*k + 1")
    True
    >>> decide_arithmetic("exists x: 0 < x and x < 1"), decide_arithmetic("exists x: 0 < x and x < 1", "reals")
    (False, True)

    With coins of 3 and 5 you can pay everything from 8 up, but not 7:

    >>> decide_arithmetic("forall n: n >= 8 -> exists a, b: a >= 0 and b >= 0 and n = 3*a + 5*b")
    True
    >>> decide_arithmetic("forall n: n >= 7 -> exists a, b: a >= 0 and b >= 0 and n = 3*a + 5*b")
    False
    """
    tree, whole = FirstOrderFormula(statement)._tree, _is_whole(numbers)
    found = holds_always(tree, whole)
    if found is None:
        found = False if _small_counterexample(tree, whole) else None
    if found is None:
        raise ArithmeticError("couldn't find out if this is true")
    return found


def _small_counterexample(tree, whole):
    """Values for which a statement about products is false, close to 0."""
    while tree[0] == "forall" and tree[2] is None:
        tree = tree[3]
    work = _Numbers(whole)
    try:
        against = work.read(tree, False)
    except (ValueError, ArithmeticError):
        return None
    names = sorted(_names_of(against))
    near = [Fraction(k, 1 if whole else 2) for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5)]
    for values in islice(product(near, repeat=len(names)), 20000):
        if _is_true(against, dict(zip(names, values))):
            return dict(zip(names, values))
    return None


def _is_true(f, values):
    if isinstance(f, bool):
        return f
    if f[0] in ("and", "or"):
        return (all if f[0] == "and" else any)(_is_true(part, values) for part in f[1:])
    total = f[-1][1]
    for x, a in f[-1][0]:
        for name in x:
            a *= values[name]
        total += a
    return {"<=": total <= 0, "<": total < 0, "=": total == 0, "!=": total != 0, "|": f[0] == "|" and total % f[1] == 0,
            "no |": f[0] == "no |" and total % f[1] != 0}[f[0]]
