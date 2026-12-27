"""Factoring polynomials over finite fields, the fractions and number fields."""

from ..core.integers import _gcd, _isqrt
from ..core.polynomial import _Q
from ..number_theory.primes import nextprime
from .rings import QQ, ZZ, IntegersMod, _simplify

try:
    from .. import _native
    _native.factor_mod_p
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None


# ---------------------------------------------------------------------------
# Polynomials here are the values of a ring from polynomial_rings.py: tuples of
# coefficients, the constant first. Finite fields: square-free factors, then
# those with factors of one degree, then Cantor and Zassenhaus's random split.
# Whole numbers: factor modulo a prime, lift that to a high power of the prime
# (Hensel) and try which products of factors are real ones (Zassenhaus).
# Number fields: factor the norm, which has fractions as coefficients (Trager).
# ---------------------------------------------------------------------------

def primitive(a):
    """(c, b) with a = c * b, where b has whole coefficients without a common
    factor, the first one positive. c is an int or a fraction."""
    bottom = 1
    for x in a:
        if not isinstance(x, int):
            bottom = bottom * x.q // _gcd(bottom, x.q)
    whole = [x * bottom if isinstance(x, int) else x.p * (bottom // x.q) for x in a]
    g = 0
    for x in whole:
        g = _gcd(g, x)
        if g == 1:
            break
    if whole[-1] < 0:
        g = -g
    return _simplify(_Q(g, bottom)), tuple([x // g for x in whole])


def _mod_ring(p):
    from .polynomial_rings import _OneVariable
    return _OneVariable(IntegersMod(p), "x")


def gcd_over_integers(a, b):
    """The primitive gcd of primitive a and b: modulo several primes, put
    together until it divides both."""
    if len(a) == 1 or len(b) == 1:
        return (1,)
    from .polynomial_rings import _OneVariable
    Z = _OneVariable(ZZ, "x")
    lead = _gcd(a[-1], b[-1])
    p, m, have = 2 ** 61, 1, None
    while True:
        p = nextprime(p)
        if a[-1] % p == 0 or b[-1] % p == 0:
            continue
        R = _mod_ring(p)
        u, v = R._trim([x % p for x in a]), R._trim([x % p for x in b])
        if _native:
            g = tuple(_native.gcd_mod_p(list(u), list(v), p))
        else:
            g = R._gcd(u, v)
        if len(g) == 1:
            return (1,)
        g = [x * lead % p for x in g]
        if have is None or len(g) < len(have):
            have, m = g, p                        # the earlier primes were bad ones
        elif len(g) == len(have):
            inverse = pow(m, p - 2, p)
            have = [x + m * ((y - x) * inverse % p) for x, y in zip(have, g)]
            m *= p
        else:
            continue
        guess = primitive([x - m if 2 * x > m else x for x in have])[1]
        try:
            Z._divide(a, guess)
            Z._divide(b, guess)
            return guess
        except ZeroDivisionError:
            pass


def _sort_key(f):
    """Shorter polynomials first, then by size of the coefficients."""
    return len(f), [(abs(c), c > 0) if isinstance(c, int) else
                    (abs(c.p) / c.q, c.p > 0) if isinstance(c, _Q) else (0, str(c))
                    for c in reversed(f)]


def factor_polynomial(P, a, step=1):
    """(unit, [(factor, power), ...]) for a value of the polynomial ring P. Over QQ
    the degrees of all factors must be known to be multiples of step."""
    R = P.base
    if not a:
        raise ValueError("0 has no factorization")
    if R is ZZ or R is QQ:
        c, b = primitive(a)
        out = [(g, k) for f, k in _squarefree_integer(b) for g in _factor_integer(f, step)]
        if R is QQ:
            c = QQ._mul(c, b[-1])
            out = [(tuple(_simplify(_Q(x, g[-1])) for x in g), k) for g, k in out]
        else:
            unit, primes = ZZ._factor(c)
            out = [((p,), k) for p, k in primes] + out
            c = unit
        return (c,), sorted(out, key=lambda t: (_sort_key(t[0]), t[1]))
    if not R.is_field():
        raise TypeError(f"can't factor polynomials over {R}")
    if hasattr(R, "factor_polynomial"):                  # fractions of polynomials
        unit, out = R.factor_polynomial(P, a)
        return unit, sorted(out, key=lambda t: (_sort_key(t[0]), t[1]))
    lead = a[-1]
    a = P._scale(a, R._inverse(lead))
    if R.is_finite():
        if _native and isinstance(R, IntegersMod) and R.n < 2 ** 62:
            out = [(tuple(f), k) for f, k in _native.factor_mod_p(list(a), R.n)]
        else:
            out = [(g, k) for f, k in _squarefree_finite(P, a)
                   for g in _factor_finite(P, f)]
    else:
        out = [(g, k) for f, k in _squarefree(P, a) for g in _factor_number_field(P, f)]
    return (lead,), sorted(out, key=lambda t: (_sort_key(t[0]), t[1]))


# -- square-free factors --

def _squarefree(P, a):
    """[(f, k), ...]: a is the product of the f**k, without multiple factors in
    any f. In characteristic 0 (Yun's method)."""
    out, k = [], 1
    d = P._derivative(a)
    g = P._gcd(a, d)
    b, c = P._divide(a, g), P._divide(d, g)
    while len(b) > 1:
        c = P._sub(c, P._derivative(b))
        g = P._gcd(b, c) if c else P._mul(b, P._nice_unit(b))
        if len(g) > 1:
            out.append((g, k))
        b, c, k = P._divide(b, g), P._divide(c, g), k + 1
    return out


def _squarefree_integer(a):
    if len(a) == 1:
        return []
    from .polynomial_rings import _OneVariable
    return _squarefree(_OneVariable(ZZ, "x"), a)


def _squarefree_finite(P, a):
    R = P.base
    p, q = R.characteristic(), R.order()
    out, times = [], 1
    while len(a) > 1:
        d = P._derivative(a)
        if d:
            c = P._gcd(a, d)
            w, k = P._divide(a, c), 1
            while len(w) > 1:
                y = P._gcd(w, c)
                f = P._divide(w, y)
                if len(f) > 1:
                    out.append((f, k * times))
                w, c, k = y, P._divide(c, y), k + 1
            a = c
        if len(a) > 1:                                # what is left is a p-th power
            a = tuple([R._power(x, q // p) for x in a[::p]])
            times *= p
    return out


# -- finite fields --

class _Chance:
    """Numbers that look random, the same ones every time."""

    def __init__(self, seed=1):
        self.state = seed

    def below(self, n):
        out = 0
        for _ in range(n.bit_length() // 32 + 2):
            self.state = (self.state * 6364136223846793005 + 1442695040888963407) % 2 ** 64
            out = out << 32 | self.state >> 32
        return out % n


def _factor_finite(P, a):
    """The irreducible factors of a square-free a with first coefficient 1."""
    R = P.base
    q, x = R.order(), P.x.value
    out, d, power = [], 0, x
    while len(a) - 1 >= 2 * (d + 1):
        d += 1
        power = P._power_mod(power, q, a)             # x**(q**d)
        g = P._gcd(a, P._sub(power, x))               # all the factors of degree d
        if len(g) > 1:
            out += _split_degree(P, g, d)
            a = P._divide(a, g)
            power = P._divmod(power, a)[1]
    if len(a) > 1:
        out.append(a)
    return out


def _split_degree(P, a, d):
    """The factors of a, which all have degree d."""
    R, chance = P.base, _Chance()
    q = R.order()
    pending, out = [a], []
    while pending:
        a = pending.pop()
        if len(a) - 1 == d:
            out.append(a)
            continue
        while True:
            r = P._trim([R._from_number(chance.below(q)) for _ in range(len(a) - 1)])
            if len(r) < 2:
                continue
            if q % 2:
                s = P._sub(P._power_mod(r, (q ** d - 1) // 2, a), P._one)
            else:                                     # the trace to the field with 2 elements
                s = t = r
                for _ in range(d * (q.bit_length() - 1) - 1):
                    t = P._divmod(P._mul(t, t), a)[1]
                    s = P._add(s, t)
            g = P._gcd(a, s) if s else a
            if 1 < len(g) < len(a):
                pending += [g, P._divide(a, g)]
                break
    return out


def is_irreducible_finite(P, a):
    """Rabin's test: quicker than factoring."""
    from ..number_theory.primes import factorint
    n, q, x = len(a) - 1, P.base.order(), P.x.value
    if n < 1:
        return False
    if n == 1:
        return True
    a = P._scale(a, P.base._inverse(a[-1]))
    checks = {n // p for p in factorint(n)}
    power = x
    for d in range(1, n + 1):
        power = P._power_mod(power, q, a)
        if d in checks and len(P._gcd(a, P._sub(power, x))) != 1:
            return False
    return power == P._divmod(x, a)[1]


# -- whole numbers --

def _factor_integer(a, step=1):
    """The irreducible factors of a primitive square-free a with whole
    coefficients and a positive first one. Their degrees are multiples of step."""
    n = len(a) - 1
    if n == step:
        return [a]
    if a[0] == 0:                                     # then step is 1
        return [(0, 1)] + _factor_integer(a[1:])
    best, p, tried = None, 2, 0
    degrees = set(range(0, n + 1, step))              # the degrees a factor can have
    while tried < 6:
        p = nextprime(p)
        if a[-1] % p == 0:
            continue
        P = _mod_ring(p)
        b = P._trim([x % p for x in a])
        if len(P._gcd(b, P._derivative(b))) > 1:
            continue
        tried += 1
        parts = [f for f, _ in factor_polynomial(P, b)[1]]
        sums = {0}
        for f in parts:
            sums |= {s + len(f) - 1 for s in sums}
        degrees &= sums
        if len(degrees) == 2:
            return [a]
        if best is None or len(parts) < len(best[1]):
            best = p, parts
    p, parts = best
    # Mignotte's bound: no coefficient of a factor is larger
    bound = (_isqrt(sum(x * x for x in a)) + 1) * 2 ** n * a[-1]
    m = p
    while m <= 2 * bound:
        m = m * m
    lifted = _lift(a, parts, p, m)

    from .polynomial_rings import _OneVariable
    Z = _OneVariable(ZZ, "x")
    out, size = [], 1

    def centered(x):
        x %= m
        return x - m if 2 * x > m else x
    while 2 * size <= len(lifted):
        for chosen in _choices(len(lifted), size):
            if sum(len(lifted[i]) - 1 for i in chosen) not in degrees:
                continue
            # quick look at the constant term first
            c = a[-1]
            for i in chosen:
                c = c * lifted[i][0] % m
            c = centered(c)
            if c == 0 or a[-1] * a[0] % c:
                continue
            f = (a[-1],)
            for i in chosen:
                f = tuple([x % m for x in Z._mul(f, lifted[i])])
            f = [centered(x) for x in f]
            if max(map(abs, f)) > bound:
                continue
            f = primitive(f)[1]
            try:
                rest = Z._divide(a, f)
            except ZeroDivisionError:
                continue
            out.append(f)
            a = rest
            lifted = [g for i, g in enumerate(lifted) if i not in chosen]
            break
        else:
            size += 1
    if len(a) > 1:
        out.append(a)
    return out


def _choices(n, k):
    """All ways to choose k of 0, ..., n - 1."""
    chosen = list(range(k))
    while True:
        yield tuple(chosen)
        i = next((i for i in range(k - 1, -1, -1) if chosen[i] != i + n - k), None)
        if i is None:
            return
        chosen[i:] = range(chosen[i] + 1, chosen[i] + 1 + k - i)


def _lift(a, parts, p, top):
    """Factors with first coefficient 1 modulo top, a power of p, from those
    modulo p."""
    if len(parts) == 1:
        inverse = _inverse_power(a[-1], p, top)
        return [tuple([x * inverse % top for x in a])]
    half = len(parts) // 2
    P = _mod_ring(p)
    g, h = (a[-1] % p,), (1,)
    for f in parts[:half]:
        g = P._mul(g, f)
    for f in parts[half:]:
        h = P._mul(h, f)
    one, s, t = P._xgcd(g, h)
    m = p
    while m < top:                                    # each step squares m
        m *= m
        R = _mod_ring(m)
        full = R._trim([x % m for x in a])
        e = R._sub(full, R._mul(g, h))
        q, r = R._divmod(R._mul(s, e), h)
        g = R._add(R._add(g, R._mul(t, e)), R._mul(q, g))
        h = R._add(h, r)
        b = R._sub(R._add(R._mul(s, g), R._mul(t, h)), R._one)
        c, d = R._divmod(R._mul(s, b), h)
        s = R._sub(s, d)
        t = R._sub(R._sub(t, R._mul(t, b)), R._mul(c, g))
    return _lift(g, parts[:half], p, top) + _lift(h, parts[half:], p, top)


def _inverse_power(a, p, top):
    from .modular import _inverse_mod
    return _inverse_mod(a, top)


# -- number fields --

def _norm_shifted(K, f, s):
    """The product of f(x - s*a) over all the conjugates of a, the generator of
    the number field K: a polynomial with fractions as coefficients. Found from
    its values at whole numbers."""
    n = K.degree * (len(f) - 1)
    Q = K.polynomials
    shift = K._multiple(s)                          # s * a
    xs = list(range(-(n // 2), n - n // 2 + 1))
    values = []
    for x in xs:
        at = K._sub(K._read(x), shift)
        total = K._zero
        for c in reversed(f):
            total = K._add(K._mul(total, at), c)
        values.append(K._norm(total))
    # Newton's divided differences
    for k in range(1, n + 1):
        for i in range(n, k - 1, -1):
            values[i] = QQ._divide(QQ._sub(values[i], values[i - 1]), xs[i] - xs[i - k])
    out = ()
    for k in range(n, -1, -1):
        out = Q._add(Q._mul(out, Q._trim([-xs[k], 1])), Q._trim([values[k]]))
    return out


def _factor_number_field(P, a):
    """The irreducible factors of a square-free a with first coefficient 1."""
    K = P.base
    if len(a) == 2:
        return [a]
    if K.degree == 1:
        from .polynomial_rings import _OneVariable
        Q = _OneVariable(QQ, "x")
        whole = tuple([c[0] if c else 0 for c in a])
        return [tuple([K._read(c) for c in f]) for f, _ in factor_polynomial(Q, whole)[1]]
    Q = K.polynomials
    s = 0
    while True:
        N = _norm_shifted(K, a, s)
        if len(Q._gcd(N, Q._derivative(N))) == 1:
            break
        s = -s if s > 0 else 1 - s
    parts = [f for f, _ in factor_polynomial(Q, N, K.degree)[1]]
    if len(parts) == 1:
        return [a]
    out, moved = [], P._trim([K._multiple(s), K._one])            # x + s*a
    for f in parts:
        total = ()
        for c in reversed(f):                         # f(x + s*a), modulo a
            total = P._divmod(P._add(P._mul(total, moved), P._trim([K._read(c)])), a)[1]
        out.append(P._gcd(a, total))
    return out
