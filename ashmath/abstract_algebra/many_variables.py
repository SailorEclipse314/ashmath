"""Polynomials in several variables, and Groebner bases."""

from ..core.integers import _gcd
from ..core.num import Num
from .polynomial_rings import _join, _OneVariable, _term
from .rings import QQ, ZZ, IntegersMod, Ring, RingElement

try:
    from .. import _native
    _native.groebner_basis
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = []


# ---------------------------------------------------------------------------
# A value is the tuple of the terms (powers, coefficient), the leading one
# first. powers holds the power of each variable. Work is done with
# dictionaries {powers: coefficient}.
# ---------------------------------------------------------------------------

def _grevlex(m):
    return sum(m), tuple([-x for x in reversed(m)])


def _grlex(m):
    return sum(m), m


def _lex(m):
    return m


_ORDERS = {"lex": _lex, "grlex": _grlex, "grevlex": _grevlex}


def _rank_for(order):
    """The key to compare terms with, and the number of the order for the C++ core. "block 3" compares the first three variables with grevlex, and only then the
    others. So a Groebner basis for it has one for the ideal without these variables in it."""
    if order in _ORDERS:
        return _ORDERS[order], list(_ORDERS).index(order)
    if isinstance(order, str) and order.startswith("block "):
        k = int(order[6:])
        return (lambda m: (_grevlex(m[:k]), _grevlex(m[k:]))), 2 + k
    raise ValueError(f"the order must be one of {', '.join(_ORDERS)}")


class ManyVariables(Ring):
    _zero = ()

    def __init__(self, base, names, order="grevlex"):
        self.base, self.names, self.order_name = base, names, order
        self._rank, self._order_number = _rank_for(order)
        self._n = len(names)
        self._one = self._make({(0,) * self._n: base._one})

    def _key(self):
        return self.base, self.names, self.order_name

    def _make(self, terms):
        zero = self.base._zero
        return tuple([(m, terms[m]) for m in sorted(
            [m for m, c in terms.items() if c != zero], key=self._rank, reverse=True)])

    @property
    def variables(self):
        """The variables, as elements."""
        return tuple(RingElement(self, self._make(
            {tuple(int(i == j) for j in range(self._n)): self.base._one}))
            for i in range(self._n))

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.names:
            raise AttributeError(f"{type(self).__name__} has no {name}")
        return self.variables[self.names.index(name)]

    def _read(self, x):
        if isinstance(x, RingElement):
            if x.ring == self:
                return x.value
            if isinstance(x.ring, (ManyVariables, _OneVariable)):
                return self._translate(x)
        elif isinstance(x, dict):
            out = {}
            for m, c in x.items():
                if len(m) != self._n or any(not isinstance(k, int) or k < 0 for k in m):
                    raise ValueError(f"each key must hold {self._n} powers")
                out[tuple(m)] = self.base._read(c)
            return self._make(out)
        elif callable(x) and not isinstance(x, Num):
            return self._read(x(*self.variables))
        return self._make({(0,) * self._n: self.base._read(x)})

    def _translate(self, x):
        """From a polynomial ring whose variables are all here too."""
        S = x.ring
        names = S.names if isinstance(S, ManyVariables) else (S.name,)
        if not set(names) <= set(self.names):
            raise TypeError(f"{x!r} is not in {self}")
        places = [self.names.index(n) for n in names]
        terms = x.value
        if isinstance(S, _OneVariable):
            terms = [((k,), c) for k, c in enumerate(terms) if c != S.base._zero]
        out = {}
        for m, c in terms:
            powers = [0] * self._n
            for i, k in zip(places, m):
                powers[i] = k
            out[tuple(powers)] = self.base._read(RingElement(S.base, c))
        return self._make(out)

    def _add(self, a, b):
        out, R = dict(a), self.base
        for m, c in b:
            out[m] = R._add(out[m], c) if m in out else c
        return self._make(out)

    def _neg(self, a):
        return tuple([(m, self.base._neg(c)) for m, c in a])

    def _mul(self, a, b):
        out, R = {}, self.base
        for m, c in a:
            for n, d in b:
                k = tuple([x + y for x, y in zip(m, n)])
                e = R._mul(c, d)
                out[k] = R._add(out[k], e) if k in out else e
        return self._make(out)

    def _inverse(self, a):
        if len(a) == 1 and not any(a[0][0]):
            return ((a[0][0], self.base._inverse(a[0][1])),)
        raise ZeroDivisionError(f"{self._text(a)} has no inverse in {self}")

    def _divide(self, a, b):
        """a / b if that is a polynomial."""
        if not b:
            raise ZeroDivisionError("division by zero")
        R, out, rest = self.base, {}, dict(a)
        lead, c = b[0]
        while rest:
            m = max(rest, key=self._rank)
            k = tuple([x - y for x, y in zip(m, lead)])
            if min(k) < 0:
                raise ZeroDivisionError(
                    f"{self._text(a)} is not a multiple of {self._text(b)}")
            q = R._divide(rest[m], c)
            out[k] = q
            for n, d in b:
                p = tuple([x + y for x, y in zip(k, n)])
                e = R._sub(rest.get(p, R._zero), R._mul(q, d))
                if e == R._zero:
                    rest.pop(p, None)
                else:
                    rest[p] = e
        return self._make(out)

    def _xgcd(self, a, b):
        raise TypeError("xgcd needs polynomials in one variable")

    def _gcd(self, a, b):
        """The gcd, from the ideal that has all common multiples."""
        if not a or not b:
            return self._element_monic(a or b).value
        both = self.ideal(RingElement(self, a)).intersection(self.ideal(RingElement(self, b)))
        multiple, = both.groebner_basis()
        return RingElement(self, self._divide(self._mul(a, b), multiple.value)).monic().value

    def _factor(self, a):
        from .many_factoring import factor_many
        return factor_many(self, a)

    def _evaluate(self, a, *x):
        if len(x) == 1 and isinstance(x[0], (list, tuple)):
            x = x[0]
        if len(x) != self._n:
            raise TypeError(f"this needs {self._n} values")
        exact = self.base is QQ or self.base is ZZ
        total = 0
        for m, c in a:
            part = RingElement(self.base, c)
            if exact and any(isinstance(v, (Num, float)) for v in x):
                part = QQ(part).num()
            for v, k in zip(x, m):
                if k:
                    part = part * v ** k
            total = part + total
        return total if a else self.base.zero

    def _text(self, a):
        def power(m):
            return "*".join(n if k == 1 else f"{n}**{k}" for n, k in zip(self.names, m) if k)
        return _join([_term(self.base, c, power(m)) for m, c in a])

    def _part(self, a, m):
        return RingElement(self.base, dict(a).get(tuple(m), self.base._zero))

    def _as_int(self, a):
        if not a:
            return 0
        if any(a[0][0]):
            raise TypeError(f"{self._text(a)} is not a whole number")
        return self.base._as_int(a[0][1])

    def _is_nilpotent(self, a):
        return all(self.base._is_nilpotent(c) for _, c in a)

    # -- methods of the elements --
    def _element_terms(self, a):
        """{powers of the variables: coefficient}"""
        return {m: RingElement(self.base, c) for m, c in a}

    def _element_degree(self, a, variable=None):
        """The highest degree of a term, or the highest power of one variable."""
        if variable is None:
            return max((sum(m) for m, _ in a), default=-1)
        i = self.names.index(str(variable))
        return max((m[i] for m, _ in a), default=-1)

    def _element_leading_term(self, a):
        """The first term, in the order of the ring."""
        return RingElement(self, a[:1])

    def _element_leading_coefficient(self, a):
        return RingElement(self.base, a[0][1] if a else self.base._zero)

    def _element_monic(self, a):
        """It divided by its first coefficient."""
        if not a:
            return RingElement(self, a)
        c, R = self.base._inverse(a[0][1]), self.base
        return RingElement(self, tuple((m, R._mul(c, d)) for m, d in a))

    def _element_derivative(self, a, variable):
        """The partial derivative."""
        i, R, out = self.names.index(str(variable)), self.base, {}
        for m, c in a:
            if m[i]:
                out[m[:i] + (m[i] - 1,) + m[i + 1:]] = R._mul(c, R._read(m[i]))
        return RingElement(self, self._make(out))

    def _element_is_homogeneous(self, a):
        """Have all terms the same degree?"""
        return len({sum(m) for m, _ in a}) <= 1

    def _element_reduce(self, a, *others):
        """The remainder after division by all of these."""
        if len(others) == 1 and isinstance(others[0], (list, tuple)):
            others = others[0]
        work = _work(self)
        return RingElement(self, work.back(work.reduce(
            work.start(a), [work.start(self._read(b)) for b in others], True), a))

    def ideal(self, *generators):
        """The ideal of all sums of multiples of these."""
        from .ideals import Ideal
        return Ideal(self, *generators)

    def quotient(self, *generators):
        """The quotient ring by the ideal of these."""
        from .ideals import QuotientRing
        return QuotientRing(self, self.ideal(*generators))

    def with_order(self, order):
        """The same ring with another order of the terms."""
        return ManyVariables(self.base, self.names, order)

    def is_integral_domain(self):
        return self.base.is_integral_domain()

    def characteristic(self):
        return self.base.characteristic()

    def __repr__(self):
        return f"{self.base}[{', '.join(self.names)}]"


# ---------------------------------------------------------------------------
# Groebner bases, by Buchberger's method. The leading term of everything in the
# ideal is then a multiple of a leading term of the basis. Fractions are slow,
# so over QQ each polynomial is kept as whole numbers without a common factor.
# In the work a polynomial is (leading powers, leading coefficient, other terms).
# ---------------------------------------------------------------------------

class _FieldWork:
    """For any field: leading coefficients are 1."""

    def __init__(self, P):
        self.P, self.R, self.rank = P, P.base, P._rank

    def start(self, a):
        return self.tidy(dict(a))

    def tidy(self, terms):
        if not terms:
            return None
        lead = max(terms, key=self.rank)
        c = self.R._inverse(terms[lead])
        mul = self.R._mul
        return lead, self.R._one, [(m, mul(c, x)) for m, x in terms.items() if m != lead]

    def finish(self, f):
        return self.P._make(dict(f[2] + [(f[0], f[1])]))

    def back(self, f, a):
        """A remainder, with the size that a gives it."""
        return self.P._make({m: self.R._mul(c, a[0][1]) for m, c in f.items()})

    def reduce(self, f, basis, exact=False, skip=None):
        """The remainder of f (or of a dictionary) after division by the basis."""
        if f is None:
            return {}
        terms = dict(f[2] + [(f[0], f[1])]) if isinstance(f, tuple) else f
        R, rank, out = self.R, self.rank, {}
        while terms:
            m = max(terms, key=rank)
            c = terms.pop(m)
            for g in basis:
                if g is not skip and g is not None and _divides(g[0], m):
                    k = tuple([x - y for x, y in zip(m, g[0])])
                    for n, d in g[2]:
                        p = tuple([x + y for x, y in zip(k, n)])
                        e = R._mul(c, d)
                        if p in terms:
                            e = R._sub(terms[p], e)
                            if e == R._zero:
                                del terms[p]
                            else:
                                terms[p] = e
                        else:
                            terms[p] = R._neg(e)
                    break
            else:
                out[m] = c
        return out

    def pair(self, f, g, both):
        """The combination of f and g where the leading terms cancel."""
        R, out = self.R, {}
        for (lead, _, rest), sign in ((f, 1), (g, -1)):
            k = tuple([x - y for x, y in zip(both, lead)])
            for m, c in rest:
                p = tuple([x + y for x, y in zip(k, m)])
                e = c if sign == 1 else R._neg(c)
                e = R._add(out[p], e) if p in out else e
                if e == R._zero:
                    del out[p]
                else:
                    out[p] = e
        return out


class _WholeWork(_FieldWork):
    """For QQ, with whole numbers."""

    def start(self, a):
        bottom = 1
        for _, c in a:
            if not isinstance(c, int):
                bottom = bottom * c.q // _gcd(bottom, c.q)
        return self.tidy({m: QQ._mul(c, bottom) for m, c in a})

    def tidy(self, terms):
        if not terms:
            return None
        lead = max(terms, key=self.rank)
        g = 0
        for c in terms.values():
            g = _gcd(g, c)
            if g == 1:
                break
        if terms[lead] < 0:
            g = -g
        return lead, terms[lead] // g, [(m, c // g) for m, c in terms.items() if m != lead]

    def finish(self, f):
        return self.P._make({m: QQ._divide(c, f[1]) for m, c in f[2] + [(f[0], f[1])]})

    def reduce(self, f, basis, exact=False, skip=None):
        """With exact, the true remainder; else a multiple of it."""
        if exact:
            terms = dict(f[2] + [(f[0], f[1])]) if f else {}
            field = _FieldWork(self.P)
            return field.reduce(terms, [field.start(self.finish(g)) for g in basis
                                        if g is not None])
        if f is None:
            return {}
        terms = dict(f[2] + [(f[0], f[1])]) if isinstance(f, tuple) else f
        rank, out, steps = self.rank, {}, 0
        while terms:
            m = max(terms, key=rank)
            c = terms.pop(m)
            for g in basis:
                if g is not skip and g is not None and _divides(g[0], m):
                    common = _gcd(c, g[1])
                    times, c = g[1] // common, c // common
                    if times != 1:
                        for p in terms:
                            terms[p] *= times
                        for p in out:
                            out[p] *= times
                    k = tuple([x - y for x, y in zip(m, g[0])])
                    for n, d in g[2]:
                        p = tuple([x + y for x, y in zip(k, n)])
                        e = terms.get(p, 0) - c * d
                        if e:
                            terms[p] = e
                        else:
                            del terms[p]
                    steps += 1
                    if steps % 16 == 0 and terms:         # keep the numbers small
                        common = 0
                        for x in list(terms.values()) + list(out.values()):
                            common = _gcd(common, x)
                            if common == 1:
                                break
                        else:
                            terms = {p: x // common for p, x in terms.items()}
                            out = {p: x // common for p, x in out.items()}
                    break
            else:
                out[m] = c
        return out

    def back(self, f, a):
        # start made the first coefficient of a positive and whole
        if not a:
            return ()
        lead = self.start(a)[1]
        size = QQ._divide(a[0][1], lead)
        return self.P._make({m: QQ._mul(c, size) for m, c in f.items()})

    def pair(self, f, g, both):
        common = _gcd(f[1], g[1])
        out = {}
        for (lead, _, rest), times in ((f, g[1] // common), (g, -(f[1] // common))):
            k = tuple([x - y for x, y in zip(both, lead)])
            for m, c in rest:
                p = tuple([x + y for x, y in zip(k, m)])
                e = out.get(p, 0) + c * times
                if e:
                    out[p] = e
                else:
                    del out[p]
        return out


def _work(P):
    return _WholeWork(P) if P.base is QQ else _FieldWork(P)


def _divides(m, n):
    for x, y in zip(m, n):
        if x > y:
            return False
    return True


def groebner(P, values):
    """The reduced Groebner basis of the ideal of these values of P."""
    if not P.base.is_field():
        raise TypeError(f"a Groebner basis needs coefficients in a field, not {P.base}")
    values = [v for v in values if v]
    if P.order_name == "lex" and len(values) > 1:
        # The basis for another order is found much quicker. If the ideal has finitely
        # many zeros, it can be turned into this one.
        quick = ManyVariables(P.base, P.names, "grevlex")
        basis = _groebner(quick, [quick._make(dict(v)) for v in values])
        turned = _to_lex(P, quick, basis)
        if turned is not None:
            return turned
        values = [P._make(dict(v)) for v in basis]
    return _groebner(P, values)


def _groebner(P, values):
    p = P.base.n if isinstance(P.base, IntegersMod) else 0
    if _native and p < 2 ** 62 and (p or P.base is QQ):
        work = _WholeWork(P)
        if not p:
            values = [[(f[0], f[1])] + f[2] for f in map(work.start, values)]
        basis = _native.groebner_basis(values, P._n, P._order_number, p)
        out = [P._make({m: QQ._divide(c, f[0][1]) if not p else c for m, c in f}) for f in basis]
    else:
        out = _buchberger(P, values)
    return sorted(out, key=lambda v: P._rank(v[0][0]), reverse=True)


def _to_lex(P, quick, basis):
    """The Groebner basis for P, which has the order lex, from that for the ring
    quick, or None if the quotient ring has infinitely many dimensions. (The
    method of Faugere, Gianni, Lazard and Mora.)"""
    R, n = P.base, P._n
    leads = [v[0][0] for v in basis]
    if not all(any(m[i] and not any(m[:i] + m[i + 1:]) for m in leads) for i in range(n)) \
            and any(map(any, leads)):
        return None
    if not all(map(any, leads)):
        return [P._one]
    work = _FieldWork(quick)
    reducers = [work.start(v) for v in basis]
    # Go through the products of powers from the lowest up. Each is a combination of the
    # lower ones that are not leading terms, or a new one of these.
    one = (0,) * n
    rows, found, out = {}, {}, []           # rows: leading place -> (vector, combination)
    pending = {one: None}
    while pending:
        m = min(pending)
        before = pending.pop(m)
        if any(_divides(v[0][0], m) for v in out):
            continue
        if before is None:
            vector = {one: R._one}
        else:                                         # the variable i times one before
            low, i = before
            vector = work.reduce({k[:i] + (k[i] + 1,) + k[i + 1:]: c
                                  for k, c in found[low].items()}, reducers)
        found[m] = dict(vector)
        rest, mix = dict(vector), {m: R._one}
        while rest:
            place = max(rest)
            if place not in rows:
                break
            c, (row, how) = rest[place], rows[place]
            for old, new in ((rest, row), (mix, how)):
                for k, x in new.items():
                    e = R._sub(old.get(k, R._zero), R._mul(c, x))
                    if e == R._zero:
                        old.pop(k, None)
                    else:
                        old[k] = e
        if not rest:
            out.append(P._make(mix))
            continue
        unit = R._inverse(rest[place])
        rows[place] = ({k: R._mul(unit, x) for k, x in rest.items()},
                       {k: R._mul(unit, x) for k, x in mix.items()})
        for i in range(n):
            pending.setdefault(m[:i] + (m[i] + 1,) + m[i + 1:], (m, i))
    out.reverse()
    return out


def _buchberger(P, values):
    """The Python version of cpp/groebner.cpp, for any field."""
    work, rank = _work(P), P._rank
    basis, pairs = [], []

    def add(f):
        """Put f in the basis, with the pairs that are needed (Gebauer and Moeller)."""
        nonlocal pairs
        new, lead = len(basis), f[0]

        def join(m):
            return tuple([max(x, y) for x, y in zip(m, lead)])
        # old pairs that f makes needless
        pairs = [(key, i, j, both) for key, i, j, both in pairs
                 if not _divides(lead, both) or join(basis[i][0]) == both
                 or join(basis[j][0]) == both]
        fresh = {}
        for i, g in enumerate(basis):
            if g is not None:
                both = join(g[0])
                apart = all(not x or not y for x, y in zip(g[0], lead))
                if both not in fresh or apart:
                    fresh[both] = (i, apart)
        for both, (i, apart) in fresh.items():
            if not apart and not any(m != both and _divides(m, both) for m in fresh):
                pairs.append((rank(both), i, new, both))
        for i, g in enumerate(basis):
            if g is not None and _divides(lead, g[0]):
                gone.append((i, g))
        basis.append(f)

    # An element whose leading term is a multiple of a later one isn't needed to
    # reduce others, but its pairs may still be waiting: so it stays in the list.
    gone = []
    for a in sorted((v for v in values if v), key=lambda v: rank(v[0][0])):
        f = work.tidy(work.reduce(work.start(a), basis))
        if f is not None:
            add(f)
    while pairs:
        k = min(range(len(pairs)), key=lambda k: pairs[k][0])
        _, i, j, both = pairs.pop(k)
        needless = {id(g) for _, g in gone}
        f = work.reduce(work.pair(basis[i], basis[j], both),
                        [g for g in basis if id(g) not in needless])
        f = work.tidy(f)
        if f is not None:
            if not any(f[0]):
                return [P._one]
            add(f)
    # leave out what is needless, and reduce the rest by each other
    small = []
    for g in sorted(basis, key=lambda g: rank(g[0])):
        if not any(_divides(h[0], g[0]) for h in small):
            small.append(g)
    out = []
    for g in small:
        rest = work.reduce(g, small, skip=g)
        out.append(work.finish(work.tidy(rest)))
    return out
