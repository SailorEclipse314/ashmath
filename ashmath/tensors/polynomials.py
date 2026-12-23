"""Polynomials in several variables with whole-number coefficients."""

from ..core.integers import _gcd

__all__ = []


# ---------------------------------------------------------------------------
# A polynomial is a dictionary {powers: coefficient}: 3*x**2*y - 1 in x, y, z
# is {(2, 1, 0): 3, (0, 0, 0): -1}. There are no zero coefficients, so {} is 0.
# All those that meet have the same number of variables.
# ---------------------------------------------------------------------------

_PRIME = 2 ** 61 - 1
_PRIMES = [2 ** k - 1 for k in (61, 127, 521, 1279, 4423, 9689)]


def _p_add(a, b, sign=1):
    if len(a) < len(b) and sign == 1:
        a, b = b, a
    out = dict(a)
    for m, c in b.items():
        c = out.get(m, 0) + sign * c
        if c:
            out[m] = c
        else:
            del out[m]
    return out


def _p_scale(a, k):
    return {m: c * k for m, c in a.items()} if k else {}


def _p_shift(a, by):
    """a times the product of the variables to these powers."""
    return {tuple([i + j for i, j in zip(m, by)]): c for m, c in a.items()}


def _p_mul(a, b):
    if len(a) > len(b):
        a, b = b, a
    out = {}
    for m, c in a.items():
        for n, d in b.items():
            k = tuple([i + j for i, j in zip(m, n)])
            out[k] = out.get(k, 0) + c * d
    return {m: c for m, c in out.items() if c}


def _p_pow(a, n):
    out = {(0,) * len(next(iter(a))): 1}
    for _ in range(n):
        out = _p_mul(out, a)
    return out


def _p_constant(a):
    """The value of a if it holds no variables, else None."""
    if not a:
        return 0
    if len(a) == 1:
        (m, c), = a.items()
        if not any(m):
            return c
    return None


def _p_degree(a, v):
    return max(m[v] for m in a)


def _p_content(a):
    """The largest whole number that divides a."""
    g = 0
    for c in a.values():
        g = _gcd(g, c)
        if g == 1:
            break
    return g


def _p_powers(a):
    """The powers of the variables that divide every term."""
    return tuple(min(p) for p in zip(*a))


def _p_strip(a):
    """(content, powers, rest) with a = content * variables**powers * rest."""
    g, low = _p_content(a), _p_powers(a)
    if g != 1:
        a = {m: c // g for m, c in a.items()}
    if any(low):
        a = {tuple([i - j for i, j in zip(m, low)]): c for m, c in a.items()}
    return g, low, a


def _p_split(a, v):
    """a as {power of variable v: polynomial in the others}."""
    out = {}
    for m, c in a.items():
        out.setdefault(m[v], {})[m[:v] + (0,) + m[v + 1:]] = c
    return out


def _p_slope(a, v):
    return {m[:v] + (m[v] - 1,) + m[v + 1:]: c * m[v] for m, c in a.items() if m[v]}


def _p_positive(a):
    return _p_scale(a, -1) if a[max(a)] < 0 else a


def _p_divide(a, b):
    """a / b if b divides a exactly, else None."""
    if not a:
        return {}
    lead = max(b)
    top = b[lead]
    if len(b) == 1:
        out = {}
        for m, c in a.items():
            k = tuple([i - j for i, j in zip(m, lead)])
            if c % top or min(k) < 0:
                return None
            out[k] = c // top
        return out
    for v in range(len(lead)):
        if _p_degree(a, v) < _p_degree(b, v):
            return None
    rest = [(m, c) for m, c in b.items() if m != lead]
    a, out = dict(a), {}
    while a:
        m = max(a)
        c = a.pop(m)
        k = tuple([i - j for i, j in zip(m, lead)])
        if c % top or min(k) < 0:
            return None
        q = out[k] = c // top
        for n, d in rest:
            j = tuple([x + y for x, y in zip(k, n)])
            d = a.get(j, 0) - q * d
            if d:
                a[j] = d
            else:
                a.pop(j, None)
    return out


# ---- one variable, modulo a prime: a list of coefficients, lowest power first ----

def _m_trim(x):
    while x and not x[-1]:
        x.pop()
    return x


def _m_divmod(x, y, prime):
    """(quotient, remainder)."""
    x, n = list(x), len(y)
    if len(x) < n:
        return [], x
    inverse, out = pow(y[-1], -1, prime), [0] * (len(x) - n + 1)
    for shift in range(len(x) - n, -1, -1):
        q = x[shift + n - 1] * inverse % prime
        if q:
            out[shift] = q
            for i, c in enumerate(y, shift):
                x[i] = (x[i] - q * c) % prime
    return out, _m_trim(x[:n - 1])


def _m_gcd(x, y, prime):
    """The largest that divides both, with 1 as its highest coefficient."""
    while y:
        x, y = y, _m_divmod(x, y, prime)[1]
    if x and x[-1] != 1:
        inverse = pow(x[-1], -1, prime)
        x = [c * inverse % prime for c in x]
    return x


def _m_content(parts, prime):
    out = []
    for x in sorted(parts, key=len):
        out = _m_gcd(out, x, prime)
        if len(out) == 1:
            break
    return out


def _m_value(x, t, prime):
    out = 0
    for c in reversed(x):
        out = (out * t + c) % prime
    return out


def _gcd_degree(a, b, v):
    """At least the degree in variable v of the gcd of a and b: that of their
    gcd modulo a prime, with numbers in place of the other variables."""
    for attempt in range(1, 4):
        def lay(p):
            out = [0] * (_p_degree(p, v) + 1)
            for m, c in p.items():
                for i, k in enumerate(m):
                    if k and i != v:
                        c = c * pow(1000003 * attempt + 7919 * i * i + 104729 * i, k, _PRIME) % _PRIME
                out[m[v]] = (out[m[v]] + c) % _PRIME
            return out
        x, y = lay(a), lay(b)
        if x[-1] and y[-1]:
            return len(_m_gcd(x, y, _PRIME)) - 1
    return min(_p_degree(a, v), _p_degree(b, v))


def _gcd_modulo(a, b, variables, prime):
    """The gcd of a and b modulo a prime, with 1 as its first coefficient (Brown's
    method): put numbers in place of the last variable until its polynomial
    can be worked out from the answers. It can go wrong, though rarely."""
    v = variables[-1]
    lists = []
    for p in (a, b):
        rows = {}
        for m, c in p.items():
            row = rows.setdefault(m[:v] + (0,) + m[v + 1:], [])
            row.extend([0] * (m[v] + 1 - len(row)))
            row[m[v]] = c
        lists.append(rows)
    shared = []
    for k, rows in enumerate(lists):
        content = _m_content(rows.values(), prime)
        if len(content) > 1:
            lists[k] = {m: _m_divmod(x, content, prime)[0] for m, x in rows.items()}
        shared = _m_gcd(shared, content, prime)
    zero = (0,) * len(next(iter(a)))
    result = {zero: [1]}
    if len(variables) > 1:
        a, b = lists
        first, second = a[max(a)], b[max(b)]
        lead = _m_gcd(first, second, prime)
        found, passed, highest = {}, [1], None
        most = max(len(x) for rows in lists for x in rows.values()) + len(lead)
        for t in range(3, 4 * most + 50):
            if not _m_value(first, t, prime) or not _m_value(second, t, prime):
                continue
            here = [{m: c for m, c in ((m, _m_value(x, t, prime)) for m, x in rows.items()) if c}
                    for rows in lists]
            g = _gcd_modulo(*here, variables[:-1], prime)
            top = max(g)
            if top == zero:
                found = {zero: [1]}
                break
            if highest is None or top < highest:
                found, passed, highest = {}, [1], top
            elif top > highest:
                continue
            scale, inverse = _m_value(lead, t, prime), pow(_m_value(passed, t, prime), -1, prime)
            changed = False
            for m in set(g) | set(found):
                old = found.get(m, [])
                step = (g.get(m, 0) * scale - _m_value(old, t, prime)) * inverse % prime
                if step:
                    changed = True
                    old = old + [0] * (len(passed) - len(old))
                    found[m] = [(c + step * d) % prime for c, d in zip(old, passed)]
            if not changed:
                break
            passed = [(c - t * d) % prime for c, d in zip([0] + passed, passed + [0])]
        found = {m: _m_trim(x) for m, x in found.items() if any(x)}
        content = _m_content(found.values(), prime)
        result = {m: _m_divmod(x, content, prime)[0] for m, x in found.items()}
    out = {}
    for m, x in result.items():
        for i, c in enumerate(x):
            for j, d in enumerate(shared):
                key = m[:v] + (i + j,) + m[v + 1:]
                out[key] = (out.get(key, 0) + c * d) % prime
    out = {m: c for m, c in out.items() if c}
    inverse = pow(out[max(out)], -1, prime)
    return {m: c * inverse % prime for m, c in out.items()}


def _p_gcd(a, b):
    """The largest polynomial that divides both (its first coefficient is positive)."""
    if not a or not b:
        return _p_positive(a or b) if a or b else {}
    (g, low, a), (h, high, b) = _p_strip(a), _p_strip(b)
    shared = tuple(min(i, j) for i, j in zip(low, high))
    out = _primitive_gcd(a, b)
    return _p_positive(_p_scale(_p_shift(out, shared), _gcd(g, h)))


def _primitive_gcd(a, b):
    """The gcd, for polynomials that _p_strip leaves as they are."""
    one = {(0,) * len(next(iter(a))): 1}
    used = []
    for v in range(len(next(iter(a)))):
        in_a, in_b = _p_degree(a, v), _p_degree(b, v)
        if not in_a and not in_b:
            continue
        if not (in_a and in_b and _gcd_degree(a, b, v)):
            out = {}                    # it divides every coefficient of v's powers
            for p in (a, b):
                for c in sorted(_p_split(p, v).values(), key=len):
                    out = _p_gcd(out, c)
                    if _p_constant(out) is not None:
                        return one
            return _p_strip(out)[2]
        used.append(v)
    if not used:
        return one
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    if _p_divide(large, small) is not None:
        return small
    # modulo a prime so large that the true coefficients can be read off
    first = _gcd(a[max(a)], b[max(b)])
    for prime in _PRIMES:
        if not a[max(a)] % prime or not b[max(b)] % prime:
            continue
        g = _gcd_modulo(*[{m: c % prime for m, c in p.items() if c % prime} for p in (a, b)],
                        used, prime)
        out = {}
        for m, c in g.items():
            c = c * first % prime
            out[m] = c if 2 * c < prime else c - prime
        out = _p_strip(out)[2]
        if _p_divide(a, out) is not None and _p_divide(b, out) is not None:
            return out
    return one                          # not in lowest terms, but not wrong either


def _p_primitive(a, v):
    """(content, rest), with v only in the rest and nothing shared by its coefficients."""
    out = {}
    for c in sorted(_p_split(a, v).values(), key=len):
        out = _p_gcd(out, c)
        if _p_constant(out) == 1:
            return out, a
    return out, _p_divide(a, out)


def _p_repeats(a):
    """a (with nothing left for _p_strip) as [(factor, power)], where no factor
    has a repeated factor of its own."""
    out = []
    while _p_constant(a) is None:
        v = next(i for i in range(len(next(iter(a)))) if _p_degree(a, i))
        rest, a = _p_primitive(a, v)
        if _p_degree(a, v) == 1:
            out.append((a, 1))
        else:                                        # Yun's algorithm
            slope = _p_slope(a, v)
            g = _p_gcd(a, slope)
            b, c = _p_divide(a, g), _p_divide(slope, g)
            power = 1
            while _p_constant(b) is None:
                d = _p_add(c, _p_slope(b, v), -1)
                g = _p_gcd(b, d) if d else _p_positive(b)
                if _p_constant(g) is None:
                    out.append((g, power))
                b, c, power = _p_divide(b, g), _p_divide(d, g), power + 1
        a = rest
    return out
