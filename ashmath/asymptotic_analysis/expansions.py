"""Asymptotic series: what a function looks like far away, or close to a point."""

from ..core.expressions import _call, _evaluate, _Formula, _K, _put, _text, _trace, Expr
from ..core.functions import exp, ln
from ..core.num import I, Num
from ..core.polynomial import _Q
from ..core.precision import _round_to, _whole_number
from ..core.state import LIBRARY
from ..core.vector import _is_function
from .growth_series import _0, _compare, _expand, _log, _LOG, _LOGLOG, _More, _name, _ONE, _SPARE, _Sum, _tiny, _TooHard, _Work

__all__ = ["AsymptoticSeries", "asymptotic_series", "compare_growth"]


# ---------------------------------------------------------------------------
# Numbers as formulas
# ---------------------------------------------------------------------------

def _ratio(v, digits):
    """v as a fraction (p, q) if that uses clearly fewer digits than v has, or None."""
    h0, h1, k0, k1 = 0, 1, 1, 0
    size, rest = abs(v), abs(v)
    if not size:
        return 0, 1
    near = size * Num(10) ** -digits
    for _ in range(90):
        a = int(rest)
        h0, h1, k0, k1 = h1, a * h1 + h0, k1, a * k1 + k0
        if len(str(h1)) + len(str(k1)) > digits - 12:
            return None
        if abs(size - Num(h1) / k1) <= near:
            return (h1 if v > 0 else -h1), k1
        rest = 1 / (rest - a)
    return None


def _number(v, digits=None):
    """A real number as (sign, p, q, above, below), which is sign * p/q * the formulas above / the formulas below."""
    digits, sign = digits or Num.precision - _SPARE - 5, 1 if v > 0 else -1
    v, known, pi = abs(v), Num.pi(), Expr("pi")
    q = _ratio(v, digits)
    if q:
        return sign, *q, [], []
    for j in (1, -1, 2, -2, 3, -3, 4, -4):
        q = _ratio(v / known ** j, digits)
        if q:
            powers = [pi if abs(j) == 1 else pi**abs(j)]
            return sign, *q, powers if j > 0 else [], powers if j < 0 else []

    def short(q):
        return q and len(str(q[0])) + len(str(q[1])) < digits // 2
    for j in range(-4, 5):                              # the square root of a fraction, also with pi
        q = _ratio(v * v / known ** j, digits)
        if short(q):
            a, inside = _square_part(q[0] * q[1])
            p, q = _lowest(a, q[1])
            above, below = [], []
            if j % 2:
                if j > 0:
                    above = [_call("sqrt", inside * pi if inside > 1 else pi)]
                else:
                    above, below = [_call("sqrt", _K(inside))] * (inside > 1), [_call("sqrt", pi)]
            else:
                above = [_call("sqrt", _K(inside))]
            whole = abs(j) // 2
            if whole:
                (above if j > 0 else below).insert(0, pi if whole == 1 else pi**whole)
            return sign, p, q, above, below
    e, ln2 = Expr("e"), _call("ln", _K(2))
    for value, above, below in ((Num(LIBRARY["euler_gamma"]()), [Expr("euler_gamma")], []), (ln(Num(2)), [ln2], []),
                                (ln(2 * known), [_call("ln", 2 * pi)], []), (Num.e(), [e], []), (1 / Num.e(), [], [e])):
        q = _ratio(v / value, digits)
        if short(q):
            return sign, *q, above, below
    q = _ratio(ln(v), digits)
    if short(q):
        inside = _K(abs(q[0])) if q[1] == 1 else Expr("/", _K(abs(q[0])), _K(q[1]))
        return sign, 1, 1, [_call("exp", inside if q[0] > 0 else -inside)], []
    q = _ratio(exp(v), digits) if v < 20 else None
    if short(q) and q[1] == 1:
        return sign, 1, 1, [_call("ln", _K(q[0]))], []
    return sign, 1, 1, [_K(_round_to(v, v, digits))], []


def _lowest(p, q):
    a, b = p, q
    while b:
        a, b = b, a % b
    return p // a, q // a


def _product(number, above=(), below=()):
    """number * the formulas above / the formulas below, as a formula. Nothing is worked out in decimals."""
    sign, p, q, top, bottom = number
    top, bottom = list(top) + list(above), list(bottom) + list(below)
    top = [_K(p)] * (p != 1 or not top) + top
    bottom = [_K(q)] * (q != 1) + bottom

    def joined(parts):
        out = parts[0]
        for t in parts[1:]:
            out = Expr("*", out, t)
        return out
    out = Expr("/", joined(top), joined(bottom)) if bottom else joined(top)
    return Expr("neg", out) if sign < 0 else out


def _any_number(v):
    """The same as _number, for a complex number too."""
    if v.is_real():
        return _number(v)
    if not v.real:
        sign, p, q, above, below = _number(v.imag)
        return sign, p, q, [_K(I)] + above, below
    a, b = _product(_number(v.real)), _any_number(Num(0, v.imag))
    return 1, 1, 1, [Expr("+", a, _product(b)) if b[0] > 0 else Expr("-", a, _product((1, *b[1:])))], []


def _written(v):
    """A number as a formula: 1/3, sqrt(2*pi()) or ln(2)/2 if that's what it is."""
    return _product(_any_number(v)) if v else _K(0)


def _sharp_tree(v):
    """A number as a formula, so that pi()/2 can be worked out again with more digits when they are needed."""
    digits = Num.precision
    if len(str(v)) < digits - 10:
        return _K(v)
    if v.is_real():
        return _product(_number(v, digits - 5))
    return _sharp_tree(v.imag) * _K(I) if not v.real else _sharp_tree(v.real) + _sharp_tree(v.imag) * _K(I)


def _joined(trees):
    """The formulas added up, in this order."""
    if not trees:
        return _K(0)
    out = trees[0]
    for t in trees[1:]:
        out = Expr("-", out, t.args[0]) if t.op == "neg" else Expr("+", out, t)
    return out


def _square_part(n):
    """(a, b) with n = a**2 * b, for small factors."""
    a, p = 1, 2
    while p * p <= n and p < 1000:
        while n % (p * p) == 0:
            n //= p * p
            a *= p
        p += 1
    return a, n


class _At:
    """The place that x goes to: x = X, x = -X or x = a + turn/X, with X going to infinity.

    The formulas have two variables: B, which is x, -x, x - a or a - x and is always above 0, and x or x - a."""

    def __init__(self, at, turn, var):
        self.a, self.turn, self.var = at, turn, var     # a is None for infinity
        self.tree = None
        if at is not None:
            self.tree = _sharp_tree(at)

    def point(self):
        return Num(_evaluate(self.tree, [], {}))

    def same(self, other):
        return (self.a is None) == (other.a is None) and self.turn == other.turn and (self.a is None or self.a == other.a)

    def sum(self, work):
        if self.a is None:
            return work.term(self.turn, (_Q(-1), _0, _0))
        return _Sum(work.number(self.point()).terms + work.term(self.turn, (_Q(1), _0, _0)).terms)

    def large(self, x):
        """X for a number x."""
        return x / self.turn if self.a is None else self.turn / (x - self.point())

    def name(self, straight):
        """What B stands for, as text."""
        if self.a is None:
            return self.var if straight else f"(-{self.var})"
        if not self.a:
            return self.var if straight else f"(-{self.var})" if self.turn == -1 else f"({self.var}/{_text(_written(self.turn), [])[0]})"
        a, level = _text(self.tree, [])
        if not straight and self.turn == -1:
            return f"({a} - {self.var})"
        out = f"({self.var} + {a[1:]})" if a[0] == "-" else f"({self.var} - {a})" if level > 1 else f"({self.var} - ({a}))"
        return out if straight or self.turn == 1 else f"({out}/{_text(_written(self.turn), [])[0]})"

    def names(self):
        return [self.name(False), self.name(True)]

    def tree_of(self, t):
        """A formula with these two variables as one with x."""
        x = Expr("x", 0)
        if self.a is not None and self.a:
            x = x - self.tree
        return _put(t, [self.tree - Expr("x", 0) if self.a is not None and self.turn == -1 else x / _written(self.turn), x], {})

    def power(self, k):
        """X**-k[0] * ln(X)**-k[1] * ln(ln(X))**-k[2] as (number, formulas above, formulas below)."""
        p = -k[0] if self.a is None else k[0]
        straight = p.q == 1
        b = Expr("x", int(straight or self.turn == 1))
        number, above, below = Num(1), [], []
        if p:
            if straight and self.turn != 1:
                number = self.turn ** p.p if self.a is None else (1 / self.turn) ** p.p
            size = abs(p.p)
            if p.q <= 2:
                out = _call("sqrt", b) if size * p.q == 2 and p.q == 2 else b if size == p.q == 1 else \
                    Expr("**", b, _K(size) if p.q == 1 else Expr("/", _K(size), _K(2)))
            else:
                out = Expr("root", b, p.q)
                out = out if size == 1 else out**size
            (above if p.p > 0 else below).append(out)
        if k[1] or k[2]:
            log = _call("ln", Expr("x", int(self.turn == 1)))
            if self.a is not None and k[1].q == 1 and not k[2]:
                number = number * (-1) ** k[1].p
            elif self.a is not None:
                log = -log
            for q, t in ((-k[1], log), (-k[2], _call("ln", log))):
                if q:
                    size = abs(q.p)
                    (above if q.p > 0 else below).append(t if size == q.q == 1 else Expr("**", t, _K(size) if q.q == 1 else Expr("/", _K(size), _K(q.q))))
        return number, above, below

    def text(self):
        if self.a is None:
            return f"{self.var} -> {'' if self.turn == 1 else '-'}inf"
        return f"{self.var} -> {_text(self.tree, [])[0]}" + (" from above" if self.turn == 1 else " from below" if self.turn == -1 else "")


class AsymptoticSeries:
    """What a function looks like in the end, as asymptotic_series finds it.

    See Also
    --------
    asymptotic_series : How to get one.
    laplace_method, stationary_phase, asymptotic_sum : Such series for integrals and sums.

    Notes
    -----
    ``s(x)`` adds up the terms that are shown, and ``s.best(x)`` takes as many terms as are useful at x. ``s.terms`` is the list of terms, each a
    function, and ``s.leading`` is the first one. ``s.more(n)`` is the same series with n terms.

    ``+ - * /`` work with other series at the same place and with numbers, and ``s**2`` and ``s.derivative()`` too. ``O(...)`` says how large
    the rest is at most. It is left out if there is no rest.

    Examples
    --------
    >>> s = asymptotic_series(lambda x: sqrt(x**2 + x), terms=4)
    >>> s
    x + 1/2 - 1/(8*x) + 1/(16*x**2) + O(1/x**3)
    >>> s.leading
    lambda x: x
    >>> s - asymptotic_series(lambda x: x)
    1/2 - 1/(8*x) + 1/(16*x**2) - 5/(128*x**3) + 7/(256*x**4) + O(1/x**5)
    >>> round(s(100), 8), round(sqrt(10100), 8)
    (Num('100.49875625'), Num('100.49875621'))
    """

    def __init__(self, make, at, terms):
        self._make, self._at, self._count = make, at, terms
        self._sums = {}
        Num.precision += 40
        try:
            self._sum = self._with(terms)
        except _TooHard as problem:
            raise ValueError(str(problem)) from None
        finally:
            Num.precision -= 40

    def _with(self, count):
        """The sum with this many terms, worked out with many digits."""
        key = count, Num.precision
        if key not in self._sums:
            self._sums[key] = _enough(self._make, count)
        return self._sums[key]

    # ---- as formulas ----

    def _parts(self, s):
        """The terms as formulas, where two waves that belong together are one."""
        out, done = [], set()
        for i, (S, k, c) in enumerate(s.terms):
            if i in done:
                continue
            waves = any(v.imag for _, v in S)
            back = tuple((m, v.conjugate()) for m, v in S)
            j = next((j for j in range(i + 1, len(s.terms)) if s.terms[j][1] == k and _name(s.terms[j][0]) == _name(back)
                      and abs(s.terms[j][2] - c.conjugate()) <= abs(c) * _tiny()), None) if waves else None
            factor, above, below = self._at.power(k)
            if j is None:
                out.append(_product(_any_number(c * factor), self._wave(S) + above, below))
                continue
            done.add(j)
            if next(v for _, v in S if v.imag).imag < 0:
                S, c = back, c.conjugate()
            turn = self._inside([(m, Num(v.imag)) for m, v in S if v.imag])
            rest = self._wave(tuple((m, Num(v.real)) for m, v in S if v.real)) + above
            for v, name in ((2 * c.real * factor, "cos"), (-2 * c.imag * factor, "sin")):
                if v:
                    out.append(_product(_any_number(v), [_call(name, turn)] + rest, below))
        return out

    def _inside(self, S):
        """The phase as a formula."""
        parts = []
        for k, c in S:
            factor, above, below = self._at.power(k)
            parts.append(_product(_any_number(c * factor), above, below))
        return _joined(parts)

    def _wave(self, S):
        return [_call("exp", self._inside(S))] if S else []

    @property
    def terms(self):
        """The terms as functions, the largest first."""
        Num.precision += 40
        try:
            return [_Formula(self._at.tree_of(t), [self._at.var]) for t in self._parts(self._sum)]
        finally:
            Num.precision -= 40

    @property
    def leading(self):
        """The largest term. The function divided by it goes to 1."""
        terms = self.terms
        return terms[0] if terms else _Formula(_K(0), [self._at.var])

    @property
    def is_exact(self):
        """True if there is no rest. For integrals something that is smaller by an exponential could still be missing."""
        return self._sum.cut is None

    def __repr__(self):
        s = self._sum
        Num.precision += 40
        try:
            var = self._at.names()

            def text(t, need=0):
                out, level = _text(t, var)
                return out if level >= need else f"({out})"
            if not s.terms:
                out = "0" if s.cut is None else self._rest(s.cut, text)
            elif s.terms[0][0] and not any(v.imag for _, v in s.terms[0][0]) and all(_name(T) == _name(s.terms[0][0]) for T, _, _ in s.terms) \
                    and (len(s.terms) > 1 or s.cut is not None):
                S, k, c = s.terms[0]                              # exp(...)*(1 + ...)

                def without(m):
                    return tuple(a - b for a, b in zip(m, k))
                inner = _Sum([((), without(m), v / c) for _, m, v in s.terms])
                rest = "" if s.cut is None else " + " + (
                    self._rest(((), without(s.cut[1])), text) if _name(s.cut[0]) == _name(S) else "O(...)")
                out = f"{text(self._parts(_Sum(s.terms[:1]))[0], 2)}*({text(_joined(self._parts(inner)))}{rest})"
            else:
                out = text(_joined(self._parts(s))) + ("" if s.cut is None else " + " + self._rest(s.cut, text))
            for name in set(var):
                out = out.replace(f"({name})", name) if name[0] == "(" else out
            return _short(out)
        finally:
            Num.precision -= 40

    def _rest(self, cut, text):
        S, k = cut
        _, above, below = self._at.power(k)
        return f"O({text(_product((1, 1, 1, [], []), self._wave(tuple((m, Num(v.real)) for m, v in S if v.real)) + above, below))})"

    # ---- numbers ----

    def _value(self, s, x):
        """The sizes of the groups of equally large terms at x, as [value]."""
        X = self._at.large(x)
        if not X or X.is_real() and X < 0:
            raise ValueError(f"this series is for {self._at.text()}")
        L = ln(X)
        LL = ln(L) if any(t[1][2] or any(m[2] for m, _ in t[0]) for t in s.terms) else Num(0)

        def size(k):
            out = Num(1)
            for q, b in zip(k, (X, L, LL)):
                if q:
                    out = out * (b ** -q.p if q.q == 1 else b ** (-q.num()))
            return out
        out, last = [], None
        for S, k, c in s.terms:
            v = c * size(k) * (exp(sum((d * size(m) for m, d in S), Num(0))) if S else 1)
            if last is not None and _compare((S, k), last) == 0:
                out[-1] += v
            else:
                out.append(v)
            last = S, k
        return out

    def __call__(self, x):
        if isinstance(x, Expr):
            return _joined([_put(t.tree, [x], {}) for t in self.terms])
        x, old = Num(x), Num.precision
        Num.precision = old + 40
        try:
            v = sum(self._value(self._with(self._count), x), Num(0))
            if x.is_real() and abs(v.imag) <= abs(v) * _tiny():
                v = v.real
        finally:
            Num.precision = old
        return v + 0

    def best(self, x, most=40):
        """(value, error) at x with the best number of terms: up to the smallest one, because most of these series get worse after that.

        The error is the size of the first term that is left out. That is about how far off the value is, and no proof. It never takes
        more than ``most`` terms, because they take longer and longer."""
        x, old = Num(x), Num.precision
        Num.precision = old + 40
        try:
            count = min(12, most)
            while True:
                s = self._with(count)
                values = self._value(s, x)
                sizes = [abs(v) for v in values]
                if s.cut is None:
                    v, error = sum(values, Num(0)), Num(0)
                    break
                low = min(range(len(sizes)), key=lambda j: sizes[j])
                enough = sizes and sizes[low] <= abs(sum(values, Num(0))) * Num(10) ** (-old - 2)
                if enough or low < len(sizes) - 3 or count >= most or len(values) < count:
                    v, error = sum(values[:low], Num(0)), sizes[low]
                    break
                count = min(2 * count, most)
            if x.is_real() and abs(v.imag) <= abs(v) * _tiny():
                v = v.real
        finally:
            Num.precision = old
        return v + 0, _round_to(error, error, 3) if error else Num(0)

    def more(self, terms):
        """The same series with this many terms."""
        return AsymptoticSeries(self._make, self._at, _count(terms))

    # ---- arithmetic ----

    def _with_other(self, other, rule, right=False):
        if isinstance(other, AsymptoticSeries):
            a, b = self._at, other._at
            if not a.same(b):
                raise ValueError(f"these series are at different places: {a.text()} and {b.text()}")
            make, count = other._make, max(self._count, other._count)
        elif isinstance(other, (int, float, Num)):
            tree, count = _sharp_tree(Num(other)), self._count

            def make(work):
                return work.number(Num(_evaluate(tree, [], {})))
        else:
            return NotImplemented
        mine = self._make
        return AsymptoticSeries(lambda work: rule(work, make(work), mine(work)) if right else rule(work, mine(work), make(work)), self._at, count)

    def __add__(self, other):
        return self._with_other(other, _Work.add)
    __radd__ = __add__

    def __sub__(self, other):
        return self._with_other(other, _Work.subtract)

    def __rsub__(self, other):
        return self._with_other(other, _Work.subtract, True)

    def __mul__(self, other):
        return self._with_other(other, _Work.multiply)
    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._with_other(other, _Work.divide)

    def __rtruediv__(self, other):
        return self._with_other(other, _Work.divide, True)

    def __neg__(self):
        return self * -1

    def __pow__(self, n):
        from .growth_series import _fraction
        q, mine = _fraction(Num(n)), self._make
        if q is None:
            raise ValueError("the power must be a fraction")
        return AsymptoticSeries(lambda work: work.power(mine(work), q), self._at, self._count)

    def derivative(self):
        """The derivative term by term. This is right for formulas, but a rest that swings quickly could spoil it for other functions."""
        mine, at = self._make, self._at

        def make(work):
            s = _slope(work, mine(work))                     # by X, and dX/dx is 1/turn or -X**2/turn
            return work.scale(s, 1 / at.turn) if at.a is None else work.multiply(s, work.term(-1 / at.turn, (_Q(-2), _0, _0)))
        return AsymptoticSeries(make, at, self._count)

    @property
    def real(self):
        """The real part, for a real variable."""
        return self._part("real")

    @property
    def imag(self):
        """The imaginary part, for a real variable."""
        return self._part("imag")

    def _part(self, name):
        from .growth_series import _elementary
        mine = self._make
        return AsymptoticSeries(lambda work: _elementary(work, name, mine(work)), self._at, self._count)


def _slope(work, s):
    """The derivative by X."""
    def one(k, c):
        """Of a term without exp."""
        out = []
        for j, below in enumerate(((_Q(1), _0, _0), (_Q(1), _Q(1), _0), (_Q(1), _Q(1), _Q(1)))):
            if k[j]:
                out.append((tuple(a + b for a, b in zip(k, below)), -k[j].num() * c))
        return out
    terms = []
    for S, k, c in s.terms:
        terms += [(S, m, v) for m, v in one(k, c)]
        for m, v in S:
            terms += [(S, tuple(a + b for a, b in zip(k, n)), w * c) for n, w in one(m, v)]
    cut = s.cut
    if cut is not None:
        steepest = max([Num(0)] + [-m[0].num() for m, _ in cut[0]])
        q = _Q(1) if not steepest else _Q(0)
        if steepest:                                          # exp(X**2) gets a factor X from its slope
            q = _Q(1) + next(m[0] for m, _ in cut[0])
        cut = cut[0], (cut[1][0] + q, cut[1][1], cut[1][2])
    return work.collect(terms, cut)


def _short(text):
    from ..fourier_analysis.generalized_functions import _short as short
    return short(text)


def _count(terms):
    terms = _whole_number(terms, "terms")
    if not 1 <= terms <= 200:
        raise ValueError("terms must be from 1 to 200")
    return terms


def _groups(s):
    """How many terms of different size it has, and where each group starts."""
    starts = []
    for i, (S, k, _) in enumerate(s.terms):
        if not i or _compare((S, k), s.terms[i - 1][:2]) != 0:
            starts.append(i)
    return starts


def _enough(make, count):
    """make(work) with at least this many terms, cut down to them."""
    most, old, last = count + 3, Num.precision, None
    try:
        for _ in range(8):
            Num.precision = max(old, 2 * most + 50)
            try:
                s = make(_Work(most))
                starts = _groups(s)
                if len(starts) > count:
                    return _Sum(s.terms[:starts[count]], s.terms[starts[count]][:2])
                if s.cut is None:
                    return s
                if last == len(starts) and starts and most > 4 * count + 12:
                    return s                                  # there aren't more
                last = len(starts)
            except _More:
                pass
            # if only a part of them is left in the end, as many more
            most = max(most * 3 // 2 + 4, min(most * count // last + 6, 4 * most) if last else 0)
    finally:
        Num.precision = old
    if last:
        return s
    raise _TooHard("all the terms that were tried cancel, so this is 0 or smaller than any power")


def _place(at, side, var):
    """An _At from what the user gives."""
    from ..calculus.to_infinity import _as_infinity
    big = _as_infinity(at)
    if big is not None:
        if big.direction not in (1, -1):
            raise ValueError("at must be inf, -inf or a number")
        return _At(None, Num(big.direction), var)
    side = Num(side)
    if not side:
        raise ValueError("side must be 1 for above or -1 for below")
    return _At(Num(at), side / abs(side), var)


def _tree(f, count=1):
    if not _is_function(f):
        raise TypeError("this needs a function, like lambda x: sqrt(x**2 + 1)")
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: {_trace.why}")
    if len(var) != count:
        raise TypeError(f"the function has {len(var)} variable{'s' * (len(var) > 1)}, but it needs {count}")
    return tree, var


def asymptotic_series(f, at=None, terms=5, side=1):
    """What a function looks like for very large x, or close to a point.

    Parameters
    ----------
    f : function
        A formula of one variable. Many special functions work too, such as gamma, erfc, ei, si, zeta and lambertw.
    at : number, inf or -inf, optional
        Where x goes to. It is inf if you leave it out.
    terms : int, optional
        How many terms you want.
    side : int, optional
        For a point: 1 to come from above, -1 from below.

    Returns
    -------
    AsymptoticSeries
        The series. It prints as a formula, and you can call it, add it to others and so on.

    Raises
    ------
    ValueError
        If there is no such series, as for exp(sin(x)), or f isn't a formula.

    See Also
    --------
    power_series, taylor : Series without roots, logarithms and exponentials.
    limit : Only the first number.
    compare_growth : Which one of two functions is larger in the end.
    laplace_method : Integrals with a large number in them.
    asymptotic_sum : Sums with many terms.

    Notes
    -----
    The terms are products of numbers, powers, logarithms and exponentials, the largest first. Such a series often doesn't converge: for a
    fixed x the terms get smaller at first, and then larger again. But for a fixed number of terms it gets better and better as x grows. ``best``
    stops at the right term.

    The numbers in front are found with many digits, and shown as fractions, roots, or with pi and so on if that's what they are. exp(exp(x))
    is too much for it.

    Examples
    --------
    >>> asymptotic_series(lambda x: gamma(x + 1), terms=4)
    sqrt(2*pi())*exp(x*ln(x) - x)*sqrt(x)*(1 + 1/(12*x) + 1/(288*x**2) - 139/(51840*x**3) + O(1/x**4))
    >>> asymptotic_series(lambda x: (1 + 1/x)**x, terms=3)
    e() - e()/(2*x) + 11*e()/(24*x**2) + O(1/x**3)
    >>> asymptotic_series(lambda x: 1/x + sin(x), at=0, terms=3)
    1/x + x - x**3/6 + O(x**5)

    An integral that has no formula, and a function that is the solution of w*exp(w) = x:

    >>> s = asymptotic_series(erfc, terms=3)
    >>> s
    exp(-x**2)/(sqrt(pi())*x)*(1 - 1/(2*x**2) + 3/(4*x**4) + O(1/x**6))
    >>> asymptotic_series(lambertw, terms=3)
    ln(x) - ln(ln(x)) + ln(ln(x))/ln(x) + O(ln(ln(x))**2/ln(x)**2)

    With the best number of terms at x = 5, and about how far off that is:

    >>> value, error = s.best(5)
    >>> value/erfc(5) - 1 < Num("1e-10"), error/value < Num("1e-10")
    (True, True)
    """
    tree, var = _tree(f)
    place = _place(LIBRARY["inf"] if at is None else at, side, var[0])

    def make(work):
        return _expand(work, tree, place.sum(work), {}, {})
    return AsymptoticSeries(make, place, _count(terms))


def compare_growth(f, g, at=None, side=1):
    """Which of two functions is larger in the end, as x goes to infinity or to a point.

    Parameters
    ----------
    f, g : function
        Formulas of one variable.
    at : number, inf or -inf, optional
        Where x goes to. It is inf if you leave it out.
    side : int, optional
        For a point: 1 to come from above, -1 from below.

    Returns
    -------
    str
        * "smaller": f/g goes to 0. That's written f = o(g).
        * "larger": f/g goes to infinity.
        * "equal": f/g goes to 1, written f ~ g.
        * "same order": f/g goes to another number, so f = O(g) and g = O(f).

    Raises
    ------
    ValueError
        If f/g swings around, or the functions are too complicated.

    See Also
    --------
    asymptotic_series : How the functions look there.
    limit : The limit of f/g as a number.

    Notes
    -----
    Where f/g is too large for a series, as with exp(exp(x)), it compares the logarithms.

    Examples
    --------
    >>> compare_growth(lambda x: x**100, exp)
    'smaller'
    >>> compare_growth(lambda x: x*ln(x), lambda x: sqrt(x**2 + 1))
    'larger'
    >>> compare_growth(loggamma, lambda x: x*ln(x))
    'equal'
    >>> compare_growth(sin, lambda x: 3*x, at=0)
    'same order'
    >>> compare_growth(lambda x: exp(exp(x)), lambda x: gamma(x)**x)
    'larger'
    """
    (one, var), (two, _) = _tree(f), _tree(g)
    place = _place(LIBRARY["inf"] if at is None else at, side, var[0])

    def ratio(work):
        x, memo = place.sum(work), {}
        return work.divide(_expand(work, one, x, memo, {}), _expand(work, two, x, memo, {}))

    def logarithms(work):
        x, memo, inside = place.sum(work), {}, {}

        def of(t):
            return _expand(work, t, x, memo, inside)
        return work.subtract(_log(work, one, of, inside), _log(work, two, of, inside))
    Num.precision += 40
    try:
        try:
            s = _enough(ratio, 1)
        except _TooHard:
            s = _enough(logarithms, 1)
            if s.top() is not None and _compare(s.top(), ((), _ONE)) > 0:
                if s.terms[0][0] and any(v.imag for _, v in s.terms[0][0]):
                    raise
                return "larger" if s.terms[0][2].real > 0 else "smaller"
            real = s.terms[0][2].real if s.terms and _compare(s.top(), ((), _ONE)) == 0 else Num(0)
            return "equal" if not real else "same order"
        if s.top() is None:
            return "smaller"
        order = _compare(s.top(), ((), _ONE))
        if order:
            return "larger" if order > 0 else "smaller"
        if s.terms[0][0]:
            raise ValueError("f/g swings around forever, so neither is larger in the end")
        return "equal" if abs(s.terms[0][2] - 1) < _tiny() else "same order"
    except _TooHard as problem:
        raise ValueError(f"these can't be compared: {problem}") from None
    finally:
        Num.precision -= 40
