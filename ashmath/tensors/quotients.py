"""Exact formulas in several variables, in a form where equal ones look equal.

Curvature is a long sum in which nearly everything cancels, so the usual
tidying of formulas isn't enough: it has to notice that the sum is 0.
"""

from ..core.integers import _digits, _gcd
from ..core.num import Num
from ..core.expressions import (
    Expr, _build_sum, _build_term, _call, _CantWrite, _diff, _K, _simplify, _terms)
from ..core.precision import _fraction_near
from ..number_theory.primes import factorint
from .polynomials import (
    _p_add, _p_constant, _p_degree, _p_divide, _p_gcd, _p_mul, _p_positive, _p_pow, _p_repeats,
    _p_scale, _p_slope, _p_strip)

__all__ = []


# ---------------------------------------------------------------------------
# A formula becomes a _Quotient: one polynomial over another, in lowest terms.
# Their variables are x, y, ... and "atoms", such as sin(x), exp(x) and
# sqrt(x**2 + 1). An atom can have a relation, a power of it that is something
# simpler: cos(x)**2 is 1 - sin(x)**2. High powers of such atoms are replaced,
# and they are cleared from below the line, so that a formula that is 0
# comes out as 0.
#
# A _Ring is the list of atoms that some formulas need. Atoms must not depend on
# each other in other ways, so exp(x) and exp(3*x) are both powers of one atom,
# and sin(2*x) is written with sin(x) if that's there too.
# ---------------------------------------------------------------------------

class _Grow(Exception):
    """The ring needs another atom for this formula."""


class _Atom:
    def __init__(self, tree, degree=0, below=None, base=None, group=None, share=None, pair=None):
        self.tree = tree              # as a formula
        self.degree = degree          # atom**degree is the formula below (0: no relation)
        self.below = below
        self.base = base              # for a root: the formula it is a root of
        self.group, self.share = group, share    # for exp(share) or group**share
        self.pair = pair              # for sin: ("cos" atom's key, "trig" or "hyp")


class _Quotient:
    """top / bottom, both polynomials in the atoms of a ring."""

    __slots__ = ("ring", "top", "bottom")

    def __init__(self, ring, top, bottom):
        self.ring, self.top, self.bottom = ring, top, bottom

    def __bool__(self):
        return bool(self.top)

    def __eq__(self, other):
        return not self - other

    __hash__ = None

    def __add__(self, other, sign=1):
        if not other.top:
            return self
        if not self.top:
            return other if sign == 1 else -other
        a, b, c, d = self.top, self.bottom, other.top, other.bottom
        if b == d:
            return self.ring.make(_p_add(a, c, sign), b)
        g = _p_gcd(b, d)
        up, down = _p_divide(d, g), _p_divide(b, g)
        return self.ring.make(_p_add(_p_mul(a, up), _p_mul(c, down), sign), _p_mul(b, up))

    def __sub__(self, other):
        return self.__add__(other, -1)

    def __neg__(self):
        return _Quotient(self.ring, _p_scale(self.top, -1), self.bottom)

    def __mul__(self, other):
        if not self.top or not other.top:
            return self.ring.zero
        a, b, c, d = self.top, self.bottom, other.top, other.bottom
        g, h = _p_gcd(a, d), _p_gcd(c, b)
        return self.ring.make(_p_mul(_p_divide(a, g), _p_divide(c, h)),
                              _p_mul(_p_divide(b, h), _p_divide(d, g)))

    def __truediv__(self, other):
        if not other.top:
            raise ZeroDivisionError("division by zero")
        return self * self.ring.make(other.bottom, other.top)

    def times(self, n, d=1):
        """n/d times this, for whole numbers."""
        if not n or not self.top:
            return self.ring.zero
        g, h = _gcd(n, _p_strip(self.bottom)[0]), _gcd(d, _p_strip(self.top)[0])
        n, d = n // g, d // h
        if d < 0:
            n, d = -n, -d
        return _Quotient(self.ring,
                         {m: c // h * n for m, c in self.top.items()},
                         {m: c // g * d for m, c in self.bottom.items()})

    def power(self, n):
        if n < 0:
            return (self.ring.one / self).power(-n)
        out, square = self.ring.one, self
        while n:
            if n & 1:
                out = out * square
            n >>= 1
            if n:
                square = square * square
        return out


class _Ring:
    """The atoms that a list of formulas in these variables need."""

    def __init__(self, count, trees):
        self.count = count                 # how many variables
        self.wanted = {}                   # key: function that makes the atom
        self.units = {}                    # exponents: (base, term): (n, d), all are multiples
        self.angles = {"trig": {}, "hyp": {}}
        self.has_exp = False
        trees = list(trees)
        for _ in range(1000):
            self._start()
            try:
                self.known = []            # factors to look for when showing answers
                for t in trees:
                    self._know(self.quotient(t))
                for key in list(self.places):
                    self._relation(self.places[key])
                    for k in range(count):
                        self._atom_slope(self.places[key], k)
                break
            except _Grow:
                pass
        else:
            raise ValueError("this formula is too complicated to simplify")
        self.fixed = True

    def _start(self):
        self.fixed = False
        self.places = {key: self.count + i for i, key in enumerate(self.wanted)}
        self.size = self.count + len(self.places)
        self.atoms = [None] * self.count + [make() for make in self.wanted.values()]
        self.bounded = [i for i, atom in enumerate(self.atoms) if atom and atom.degree]
        self.relations, self.slopes, self.memo = {}, {}, {}
        self.unit = {(0,) * self.size: 1}
        self.zero = _Quotient(self, {}, self.unit)
        self.one = _Quotient(self, self.unit, self.unit)

    def holds(self, trees):
        """Do these formulas need no other atoms?"""
        try:
            for t in trees:
                self.quotient(t)
            return True
        except _Grow:
            return False

    # ---- atoms ----

    def _want(self, key, make):
        """The atom with this key, as a quotient."""
        if key not in self.places:
            if not self.fixed:
                self.wanted[key] = make
            raise _Grow
        return self._variable(self.places[key])

    def _variable(self, i):
        return _Quotient(self, {tuple(int(i == j) for j in range(self.size)): 1}, self.unit)

    def _relation(self, i):
        """atom i ** its degree, as a quotient."""
        if i not in self.relations:
            atom = self.atoms[i]
            self.relations[i] = self.quotient(atom.below) if atom.degree else None
        return self.relations[i]

    def _atom_slope(self, i, k):
        """The derivative of atom i by variable k (None if there's no formula)."""
        if (i, k) not in self.slopes:
            try:
                self.slopes[i, k] = self.quotient(_diff(self.atoms[i].tree, {}, k))
            except _CantWrite as problem:
                self.slopes[i, k] = str(problem)
        return self.slopes[i, k]

    # ---- lowest terms ----

    def _reduce(self, p):
        """(q, d) with p = q / d and no high powers of atoms with a relation."""
        below = self.unit
        while True:
            for i in self.bounded:
                if p and _p_degree(p, i) >= self.atoms[i].degree:
                    break
            else:
                return p, below
            q, r = self.atoms[i].degree, self._relation(i)
            most = _p_degree(p, i) // q
            parts = {}
            for m, c in p.items():
                parts.setdefault(m[i] // q, {})[m[:i] + (m[i] % q,) + m[i + 1:]] = c
            p = {}
            for j, part in parts.items():
                p = _p_add(p, _p_mul(part, _p_mul(_p_pow(r.top, j) if r.top else ({} if j else self.unit),
                                                  _p_pow(r.bottom, most - j))))
            below = _p_mul(below, _p_pow(r.bottom, most))

    def make(self, top, bottom):
        """The quotient top / bottom in lowest terms."""
        if not top:
            return self.zero
        stuck = set()
        while True:
            top, a = self._reduce(top)
            bottom, b = self._reduce(bottom)
            top, bottom = _p_mul(top, b), _p_mul(bottom, a)
            if not bottom:
                raise ZeroDivisionError("division by zero")
            if not top:
                return self.zero
            # clear atoms with a relation from the bottom: 1/cos(x) is cos(x)/(1 - sin(x)**2)
            for i in reversed(self.bounded):
                if i in stuck or not _p_degree(bottom, i):
                    continue
                q, powers = self.atoms[i].degree, {m[i] for m in bottom}
                if len(powers) == 1:
                    other = {tuple(q - max(powers) if j == i else 0 for j in range(self.size)): 1}
                elif q == 2 and len(bottom) <= _LONG:
                    other = {m: -c if m[i] else c for m, c in bottom.items()}
                    if not self._reduce(_p_mul(bottom, other))[0]:
                        stuck.add(i)
                        continue
                else:
                    stuck.add(i)
                    continue
                top, bottom = _p_mul(top, other), _p_mul(bottom, other)
                break
            else:
                break
        g = _p_gcd(top, bottom)
        if g != self.unit:
            top, bottom = _p_divide(top, g), _p_divide(bottom, g)
        if bottom[max(bottom)] < 0:
            top, bottom = _p_scale(top, -1), _p_scale(bottom, -1)
        return _Quotient(self, top, bottom)

    # ---- from a formula ----

    def number(self, v):
        """An exact quotient for a Num."""
        if not v.is_real():
            i = self._want("I", lambda: _Atom(_K(Num(0, 1)), 2, _K(-1)))
            return self.number(v.real) + self.number(v.imag) * i
        n, d = _exact_fraction(v)
        return self.one.times(n, d) if n else self.zero

    def quotient(self, t):
        """Formula t as a quotient."""
        if id(t) not in self.memo:
            self.memo[id(t)] = t, self._quotient(t)       # keep t, so its id isn't reused
        return self.memo[id(t)][1]

    def _quotient(self, t):
        op, args = t.op, t.args
        if op == "x":
            return self._variable(args[0])
        if op == "c":
            return self.number(args[0])
        if op == "e":
            return self._exponential(None, _K(1))
        if op in ("pi", "euler_gamma"):
            return self._want(op, lambda: _Atom(t))
        if op == "neg":
            return -self.quotient(args[0])
        if op == "root":
            return self._exponential(args[0], Expr("/", _K(1), _K(args[1])))
        if op == "f":
            return self._function(t, *args)
        if op == "**":
            power = args[1]
            if power.op == "c" and power.args[0].is_real() and power.args[0].is_integer():
                return self.quotient(args[0]).power(int(power.args[0]))
            return self._exponential(None if args[0].op == "e" else args[0], power)
        a, b = self.quotient(args[0]), self.quotient(args[1])
        return a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b

    def _function(self, t, name, a):
        if name == "Num":
            return self.quotient(a)
        if name == "sqrt":
            return self._exponential(a, _K(Num("0.5")))
        if name == "exp":
            return self._exponential(None, a)
        if name in ("real", "conjugate", "imag"):          # the variables are real
            if _is_complex(a):
                raise ValueError(f"{name}() of a complex formula isn't supported in tensors")
            return self.zero if name == "imag" else self.quotient(a)
        if name in ("sin", "cos", "tan", "sec", "csc", "cot"):
            sin, cos = self._circle("trig", a)
            return {"sin": sin, "cos": cos}[name] if name in ("sin", "cos") else \
                sin / cos if name == "tan" else cos / sin if name == "cot" else \
                self.one / (cos if name == "sec" else sin)
        if name in ("sinh", "cosh", "tanh"):
            sinh, cosh = self._circle("hyp", a)
            return sinh if name == "sinh" else cosh if name == "cosh" else sinh / cosh
        inside = _simplify(a)
        if name == "abs":
            if inside.op == "c":
                return self.number(abs(inside.args[0]))
            s = _terms(inside, {})
            if len(s) == 1:                                # abs(-2*x*y) is 2*abs(x)*abs(y)
                (coef, factors), = s.values()
                out = self.number(abs(coef[0] / coef[1]))
                for b, p in factors.values():
                    if p.is_real() and p.is_integer():
                        out = out * self._absolute(b).power(int(p))
                    else:
                        out = out * self._absolute(_build_term(_ONE, {repr(b.key): (b, p)}))
                return out
            return self._absolute(inside)
        tidy = _call(name, inside)
        if tidy.op == "c":
            return self.number(tidy.args[0])
        return self._want(("f", name, inside.key), lambda: _Atom(tidy))

    def _absolute(self, a):
        if a.op in ("pi", "e", "euler_gamma") or a.op == "f" and a.args[0] in ("exp", "cosh", "abs"):
            return self.quotient(a)                        # never negative
        if a.op == "f" and a.args[0] == "sqrt":
            a = a.args[1]
            return self._exponential(Expr("f", "abs", a), _K(Num("0.5")))
        return self._want(("abs", a.key), lambda: _Atom(Expr("f", "abs", a), 2, Expr("**", a, _K(2))))

    # exp(u), or base**u. The terms of u are taken one by one.
    def _exponential(self, base, u):
        if base is None:
            return self._to_power(None, "e", u)
        s = _terms(base, {})
        if not s:
            return self.zero
        if len(s) > 1:
            base = _simplify(base)
            s = _terms(base, {})
            if len(s) > 1:
                return self._to_power(base, repr(base.key), u)
        (coef, factors), = s.values()                      # (4*x)**u is 2**(2*u) * x**u
        out, (n, d) = self.one, coef
        half = u.op == "c" and u.args[0].is_real() and (u.args[0] * 2).is_integer()
        if not (n.is_real() and n.is_integer() and d.is_integer()):
            return self._to_power(_simplify(base), repr(_simplify(base).key), u)
        n, d = int(n), int(d)
        kept = {}
        for key, (b, p) in factors.items():
            if half and p.is_real() and p.is_integer() and int(p) % 2 == 0 and not _is_complex(b):
                k = int(p) // 2 * int(u.args[0] * 2)       # sqrt(x**2) is abs(x)
                b = self.quotient(b) if k % 2 == 0 else self._function(None, "abs", b)
                out = out * b.power(k)
            else:
                kept[key] = b, p
        if n < 0:
            n = -n
            if kept:
                inside = _build_term((Num(-1), Num(1)), kept)
                out = out * self._to_power(inside, repr(inside.key), u)
            elif half:
                out = out * self.number(Num(0, 1)).power(int(u.args[0] * 2))
            else:
                out = out * self._to_power(_K(-1), "-1", u)
        elif kept:
            inside = _build_term(_ONE, kept)
            out = out * self._to_power(inside, repr(inside.key), u)
        for number, sign in ((n, 1), (d, -1)):
            if number > 1:
                primes = factorint(number) if number < 10 ** 15 else {number: 1}
                for p, k in primes.items():
                    out = out * self._to_power(_K(p), str(p), Expr("*", _K(sign * k), u))
        return out

    def _to_power(self, base, name, u):
        out = self.one
        for key, n, d, term in _split_sum(u):
            if base is None and not self.has_exp:
                self.has_exp = not self.fixed
                raise _Grow
            if base is not None and not key and d == 1:    # a whole power
                out = out * self.quotient(base).power(n)
                continue
            un, ud = self._unit((name, key), n, d)
            if base is not None and not key:
                un = 1
            share = _times(term, un, ud)
            if base is not None and not key:
                tree = Expr("f", "sqrt", base) if ud == 2 else Expr("root", base, ud)
                atom = self._want(("power", name, key), lambda: _Atom(
                    tree, ud, base, base=base, share=(1, ud)))
            else:
                tree = _call("exp", share) if base is None else Expr("**", base, share)
                atom = self._want(("power", name, key), lambda: _Atom(
                    tree, group=(name, base), share=share))
            out = out * atom.power(n * ud // (d * un))
        return out

    def _unit(self, where, n, d):
        """The number (as n, d) that all the exponents or angles here are multiples of."""
        a, b = self.units.get(where, (0, 1))
        g = _gcd(a * d, n * b)
        g, h = g // _gcd(g, b * d), b * d // _gcd(g, b * d)
        if (g, h) != (a, b):
            if not self.fixed:
                self.units[where] = g, h
                for key in list(self.wanted):              # made for the old unit
                    if key in (("power",) + where, (where[0], "s", where[1]), (where[0], "c", where[1])):
                        del self.wanted[key]
            raise _Grow
        return a, b

    def _circle(self, kind, a):
        """(sin(a), cos(a)), or (sinh(a), cosh(a))."""
        terms = _split_sum(a)
        if not terms:
            return self.zero, self.one
        if kind == "hyp" and self.has_exp:
            up = self._exponential(None, a)
            down = self.one / up
            return (up - down).times(1, 2), (up + down).times(1, 2)
        sign = 1 if terms[0][1] > 0 else -1
        terms = [(key, n * sign, d, term) for key, n, d, term in terms]
        angles = self.angles[kind]
        vector = {key: (n, d) for key, n, d, _ in terms}
        name = repr(sorted(vector.items()))
        if name not in angles:
            if self.fixed:
                raise _Grow
            angles[name] = vector
            raise _Grow
        if _independent(list(angles.values())):
            sin, cos = self._pair(kind, name, _simplify(a if sign == 1 else Expr("neg", a)))
            return sin if sign == 1 else -sin, cos
        square = -1 if kind == "trig" else 1
        s, c = self.zero, self.one
        for key, n, d, term in terms:                      # the sum of angles rule
            un, ud = self._unit((kind, key), n, d)
            times = n * ud // (d * un)
            if abs(times) > 200:
                raise ValueError("these angles are too large multiples of each other to simplify")
            sin, cos = self._pair(kind, key, _simplify(_times(term, un, ud)))
            if times < 0:
                sin, times = -sin, -times
            for _ in range(times):
                s, c = s * cos + c * sin, c * cos + (s * sin).times(square)
        return s if sign == 1 else -s, c

    def _pair(self, kind, name, a):
        sin, cos = ("sin", "cos") if kind == "trig" else ("sinh", "cosh")
        s, c = Expr("f", sin, a), Expr("f", cos, a)
        square = Expr("**", s, _K(2))
        if (kind, "s", name) not in self.places:
            self._forget(kind)
        one = self._want((kind, "s", name), lambda: _Atom(s, pair=((kind, "c", name), kind)))
        two = self._want((kind, "c", name), lambda: _Atom(
            c, 2, Expr("-" if kind == "trig" else "+", _K(1), square)))
        return one, two

    def _forget(self, kind):
        """The angles have changed, so start their atoms again."""
        if not self.fixed:
            whole = _independent(list(self.angles[kind].values()))
            for key in list(self.wanted):
                if key[0] == kind and (key[2] in self.angles[kind]) != whole:
                    del self.wanted[key]

    # ---- derivatives ----

    def slope(self, q, k):
        """The derivative of q by variable k."""
        top, bottom = self._polynomial_slope(q.top, k), self._polynomial_slope(q.bottom, k)
        if bottom:
            top = top - q * bottom
        return top * self.make(self.unit, q.bottom) if top else top

    def _polynomial_slope(self, p, k):
        out = _Quotient(self, _p_slope(p, k), self.unit) if p else self.zero
        for i in range(self.count, self.size):
            if p and _p_degree(p, i):
                d = self._atom_slope(i, k)
                if isinstance(d, str):
                    raise ValueError(d)
                if d:
                    out = out + self.make(_p_slope(p, i), self.unit) * d
        return out

    # ---- back to a formula ----

    def _know(self, q):
        for p in (q.top, q.bottom):
            if p:
                for f, _ in _p_repeats(_p_positive(_p_strip(p)[2])):
                    if f not in self.known:
                        self.known.append(f)

    def _split(self, p):
        """(number, powers of the variables, [(polynomial, power)])."""
        g, low, p = _p_strip(p)
        if p[max(p)] < 0:
            g, p = -g, _p_scale(p, -1)
        out = []
        for f, power in _p_repeats(p) if len(p) <= _HUGE else [(p, 1)]:
            for known in self.known if len(p) <= _HUGE else ():
                shared = _p_gcd(f, known)
                if _p_constant(shared) is None and shared != f:
                    out.append((shared, power))
                    f = _p_divide(f, shared)
            out.append((f, power))
        return g, low, out

    def factors(self, q):
        """Quotient q as (n, d, powers of the variables, [(polynomial, power)]),
        chosen to be short. The powers can be negative."""
        best = self._factors(q.top, q.bottom)
        if len(q.top) + len(q.bottom) > _HUGE:
            return best
        for i, atom in enumerate(self.atoms):              # try cos(x)**2 for sin(x)**2
            if atom and atom.pair and max(_p_degree(q.top, i), _p_degree(q.bottom, i)) > 1:
                top, bottom = self._swapped(q.top, i), self._swapped(q.bottom, i)
                g = _p_gcd(top, bottom)
                top, bottom = _p_divide(top, g), _p_divide(bottom, g)
                other = self._factors(top, bottom)
                if self._length(other) < self._length(best):
                    best, q = other, _Quotient(self, top, bottom)
        return best

    @staticmethod
    def _length(factors):
        return sum(len(p) for p, _ in factors[3]) + sum(map(bool, factors[2]))

    def _factors(self, top, bottom):
        n, up, above = self._split(top)
        d, down, under = self._split(bottom)
        powers = [i - j for i, j in zip(up, down)]
        sums = {}
        parts = [(p, k) for p, k in above] + [(p, -k) for p, k in under]
        while parts:
            whole, power = parts.pop(0)
            short = self._shorter(whole) if len(whole) <= _HUGE else whole
            g, low, p = _p_strip(short)
            pieces = _p_repeats(p if p[max(p)] > 0 else _p_scale(p, -1)) if short is not whole else [(p, 1)]
            if p[max(p)] < 0:
                g = -g
            if g != 1:
                n, d = (n * g ** power, d) if power > 0 else (n, d * g ** -power)
            powers = [i + j * power for i, j in zip(powers, low)]
            for p, k in pieces:
                k *= power
                negative = sum(c < 0 for c in p.values())
                if 2 * negative > len(p):
                    p = _p_scale(p, -1)
                    n = n * (-1) ** (k % 2)
                key = repr(sorted(p.items()))
                sums[key] = p, sums[key][1] + k if key in sums else k
        return n, d, powers, [(p, k) for p, k in sums.values() if k]

    def formula(self, q):
        """Quotient q as a formula, written as short as we can."""
        return self.written(*self.factors(q)) if q.top else _K(0)

    def written(self, n, d, powers, sums):
        """The formula with these factors."""
        return self._term(n, d, self.product(powers, sums))

    def product(self, powers, sums):
        """These factors, for _build_term."""
        factors = self._factors_of(powers)
        for p, power in sums:
            if power:
                _put(factors, self._sum(p), Num(power))
        return factors

    @staticmethod
    def _term(n, d, factors):
        g = _gcd(n, d)
        n, d = n // g, d // g
        if d < 0:
            n, d = -n, -d
        return _build_term((Num(n), Num(d)), factors)

    def _factors_of(self, powers):
        """The product of the variables and atoms to these powers, for _build_term."""
        factors, groups = {}, {}
        for i, k in enumerate(powers):
            if not k:
                continue
            atom = self.atoms[i]
            if atom is None:
                _put(factors, Expr("x", i), Num(k))
            elif atom.group:                               # exp(x)**2 is exp(2*x)
                name, base = atom.group
                share = _times(atom.share, k, 1)
                groups[name] = base, Expr("+", groups[name][1], share) if name in groups else share
            elif atom.base is not None and atom.degree == 2:     # x*sqrt(x) is x**1.5
                _put(factors, atom.base, Num(k) / 2)
            else:
                _put(factors, atom.tree, Num(k))
        for base, u in groups.values():
            u = _simplify(u)
            tree = Expr("e") if base is None and u.op == "c" and u.args[0] == 1 else \
                _call("exp", u) if base is None else Expr("**", base, u)
            _put(factors, tree, Num(1))
        return factors

    def _sum(self, p):
        """Polynomial p as a sum of terms, high powers first."""
        order = sorted(p, key=lambda m: ([-k for k in m[:self.count]], [-k for k in m[self.count:]]))
        return _long_sum([self._term(p[m], 1, self._factors_of(m)) for m in order])

    def _swapped(self, p, i):
        """p with 1 - cos(x)**2 for sin(x)**2, where atom i is sin(x)."""
        if _p_degree(p, i) < 2:
            return p
        name, kind = self.atoms[i].pair
        j = self.places[name]
        square = {tuple(2 if v == j else 0 for v in range(self.size)): 1}
        other = _p_add(self.unit, square, -1) if kind == "trig" else _p_add(square, self.unit, -1)
        out = {}
        for m, c in p.items():
            rest = {m[:i] + (m[i] % 2,) + m[i + 1:]: c}
            out = _p_add(out, _p_mul(rest, _p_pow(other, m[i] // 2)))
        return out

    def _shorter(self, p):
        """p with sin(x)**2 written as 1 - cos(x)**2 where that is shorter."""
        for i, atom in enumerate(self.atoms):
            if atom and atom.pair:
                other = self._swapped(p, i)
                if len(other) < len(p):
                    p = other
        return p


_ONE = Num(1), Num(1)

# Clearing atoms from the bottom squares its length, so it's only done for up to this
# many terms. (Without it, terms that share a factor may not be made shorter.)
_LONG = 12

_HUGE = 300          # with more terms than this, we don't look for a shorter way to write it


def _long_sum(parts):
    """_build_sum, but halved when it's long, so that formulas don't get too deep."""
    if len(parts) <= 32:
        return _build_sum(parts)
    left, right = _long_sum(parts[:len(parts) // 2]), parts[len(parts) // 2:]
    if all(p.op == "neg" for p in right):
        return Expr("-", left, _long_sum([p.args[0] for p in right]))
    return Expr("+", left, _long_sum(right))


def _put(factors, base, power):
    """Multiply factors, as used by _build_term, by base**power."""
    if base.op == "c" and base.args[0] == 1:
        return
    key = repr(base.key)
    if key in factors:
        power = factors[key][1] + power
    if power:
        factors[key] = base, power
    else:
        factors.pop(key, None)


def _times(term, n, d):
    if n != 1:
        term = Expr("*", _K(n), term)
    return Expr("/", term, _K(d)) if d != 1 else term


def _exact_fraction(v):
    """(n, d) for a real Num. One like Num(1)/3, which was rounded, counts as 1/3."""
    m, e = v._re
    if e >= 0:
        return m * 10 ** e, 1
    if _digits(m) >= Num.precision - 2:
        near = _fraction_near(v, Num.precision)
        if near is not None:
            return near
    d = 10 ** -e
    g = _gcd(m, d)
    return m // g, d // g


def _split_sum(u):
    """u as terms [(key, n, d, term)], meaning term * n/d. The key of a number is ()."""
    out = []
    for key, ((n, d), factors) in sorted(_terms(u, {}).items()):
        term = _build_term(_ONE, factors) if factors else _K(1)
        if not n.is_real():
            term, n, key = Expr("*", _K(n), term), Num(1), key + (("c", str(n)),)
        if n.is_integer() and d.is_integer():
            out.append((key, int(n), int(d), term))
        else:
            n, d = _exact_fraction(n / d)
            out.append((key, n, d, term))
    return out


def _is_complex(t):
    if t.op == "c":
        return not t.args[0].is_real()
    return any(_is_complex(a) for a in t.args if isinstance(a, Expr))


def _independent(vectors):
    """Is none of these {key: (n, d)} a sum of multiples of the others?"""
    rows = []
    for v in vectors:
        scale = 1
        for n, d in v.values():
            scale = scale * d // _gcd(scale, d)
        v = {key: n * scale // d for key, (n, d) in v.items()}
        for lead, row in rows:
            if v.get(lead):
                a, b = row[lead], v[lead]
                v = {key: v.get(key, 0) * a - row.get(key, 0) * b for key in {**v, **row}}
                v = {key: c for key, c in v.items() if c}
        if not v:
            return False
        rows.append((min(v), v))
    return True
