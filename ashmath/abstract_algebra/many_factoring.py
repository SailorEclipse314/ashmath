"""Factoring polynomials in several variables over a field.

After a change of variables the polynomial is monic in x. Put numbers in for all other variables, factor what is left, and lift the
factors back: first with the terms of degree 1 in the other variables, then 2, and so on (Hensel's method). Every true factor is then
the product of some of the lifted ones.
"""

from itertools import combinations

from ..core.randomness import Random
from .factoring import factor_polynomial
from .polynomial_rings import _OneVariable

__all__ = []


def factor_many(P, a):
    """(unit, [(factor, power), ...]) for a value of the ring P of polynomials in several variables. The first coefficients of the factors are 1."""
    if not a:
        raise ValueError("0 has no factorization")
    if not P.base.is_field():
        raise TypeError(f"can't factor polynomials in several variables over {P.base}")
    unit = ((P._one[0][0], a[0][1]),)
    a = P._element_monic(a).value
    out = {}

    def found(f, k):
        f = P._element_monic(f).value
        out[f] = out.get(f, 0) + k
    # powers of the variables
    for i, x in enumerate(P.variables):
        k = min(m[i] for m, _ in a)
        if k:
            a = P._make({m[:i] + (m[i] - k,) + m[i + 1:]: c for m, c in a})
            found(x.value, k)
    for f, k in _by_powers(P, a):
        for g in _irreducible_parts(P, f):
            found(g, k)
    return unit, sorted(out.items(), key=lambda t: (sum(t[0][0][0]), len(t[0]), P._text(t[0]), t[1]))


def _is_number(a):
    return len(a) == 1 and not any(a[0][0])


def _derivatives(P, a):
    return [d for d in (P._element_derivative(a, n).value for n in P.names) if d]


def _by_powers(P, a):
    """[(f, k), ...]: a is the product of the f**k, up to a number, and no f has a factor twice."""
    if _is_number(a):
        return []
    p, steps = P.base.characteristic(), _derivatives(P, a)
    if not steps:                                        # a is a p-th power: take the root
        q = P.base.order() // p
        root = P._make({tuple(x // p for x in m): P.base._power(c, q) for m, c in a})
        return [(f, k * p) for f, k in _by_powers(P, root)]
    common = a
    for d in steps:
        common = P._gcd(common, d)
        if _is_number(common):
            return [(a, 1)]
    out, k, once = [], 1, P._divide(a, common)               # every factor (whose power isn't a multiple of p) one time
    rest = common
    while not _is_number(once):
        both = P._gcd(once, rest)
        if not _is_number(P._divide(once, both)):
            out.append((P._divide(once, both), k))
        once, rest, k = both, P._divide(rest, both), k + 1
    if not _is_number(rest):                             # only for p > 0
        out += _by_powers(P, rest)
    return out


def _irreducible_parts(P, a):
    """The irreducible factors of a polynomial without multiple factors."""
    R = P.base
    used = [i for i in range(P._n) if any(m[i] for m, _ in a)]
    if len(used) == 1:
        i, U = used[0], _OneVariable(R, "x")
        line = [R._zero] * (1 + max(m[i] for m, _ in a))
        for m, c in a:
            line[m[i]] = c
        return [P._make({tuple(k if j == i else 0 for j in range(P._n)): c for k, c in enumerate(f)})
                for f, _ in factor_polynomial(U, tuple(line))[1]]
    degree = max(sum(m) for m, _ in a)
    if degree == 1:
        return [a]
    if len({sum(m) for m, _ in a}) == 1:                 # homogeneous: one variable can be 1
        i = used[-1]
        flat = P._make({m[:i] + (0,) + m[i + 1:]: c for m, c in a})
        out = []
        for f in _irreducible_parts(P, flat):
            d = max(sum(m) for m, _ in f)
            out.append(P._make({m[:i] + (d - sum(m),) + m[i + 1:]: c for m, c in f}))
        return out
    return _lift_and_join(P, a, used, degree)


def _shifted(P, a, i, moves):
    """a with x_j + c x_i + b in the place of x_j, for {j: (c, b)}."""
    R, powers, out = P.base, {}, {}

    def power(j, k):
        if (j, k) not in powers:
            if k == 0:
                powers[j, k] = {P._one[0][0]: R._one}
            else:
                c, b = moves[j]
                unit = [tuple(int(l == t) for l in range(P._n)) for t in (j, i)]
                step = {unit[0]: R._one, unit[1]: c, P._one[0][0]: b}
                powers[j, k] = _times(R, power(j, k - 1), step)
        return powers[j, k]
    for m, c in a:
        term = {tuple(0 if j in moves else k for j, k in enumerate(m)): c}
        for j in moves:
            if m[j]:
                term = _times(R, term, power(j, m[j]))
        for k, x in term.items():
            out[k] = R._add(out[k], x) if k in out else x
    return P._make(out)


def _times(R, a, b):
    out = {}
    for m, c in a.items():
        if c != R._zero:
            for n, d in b.items():
                if d != R._zero:
                    k = tuple([x + y for x, y in zip(m, n)])
                    e = R._mul(c, d)
                    out[k] = R._add(out[k], e) if k in out else e
    return out


def _lift_and_join(P, a, used, degree):
    R, U, chance = P.base, _OneVariable(P.base, "x"), Random(5)
    small = R.is_finite() and R.order() < 50
    values = [x.value for x in R.elements()] if small else None

    def number(size):
        if small:
            return chance.choice(values)
        if R.is_finite() and hasattr(R, "_from_number"):
            return R._from_number(chance.randrange(R.order()))
        return R._read(chance.randint(-size, size))
    top = [(m, c) for m, c in a if sum(m) == degree]
    best = None
    for tries in range(60 if small else 25):
        i, size = used[tries % len(used)], 1 + tries // 4
        slopes = {j: number(size) if tries >= len(used) else R._zero for j in used if j != i}
        lead = R._zero                                   # the coefficient of x_i^degree
        for m, c in top:
            for j, s in slopes.items():
                c = R._mul(c, R._power(s, m[j]))
            lead = R._add(lead, c)
        if lead == R._zero:
            continue
        moves = {j: (s, number(size)) for j, s in slopes.items()}
        turned = _shifted(P, a, i, moves)
        line = [R._zero] * (degree + 1)
        for m, c in turned:
            if m[i] == sum(m):
                line[m[i]] = c
        line = U._scale(tuple(line), R._inverse(lead))
        slope = U._derivative(line)
        if not slope or len(U._gcd(line, slope)) > 1:
            continue
        parts = [f for f, _ in factor_polynomial(U, line)[1]]
        if len(parts) == 1:
            return [a]
        if best is None or len(parts) < len(best[0]):
            best = parts, i, moves, P._mul(turned, ((P._one[0][0], R._inverse(lead)),))
        if tries >= 8 and best:
            break
    if best is None:
        if R.is_finite():
            return _over_larger_field(P, a)
        raise ArithmeticError("no good numbers to put into this polynomial were found")
    parts, i, moves, turned = best
    out = []
    for f in _joined_factors(P, U, turned, i, parts, degree):
        back = _shifted(P, f, i, {j: (R._neg(c), R._zero) for j, (c, _) in moves.items()})
        out.append(_shifted(P, back, i, {j: (R._zero, R._neg(b)) for j, (_, b) in moves.items()}))
    return out


def _joined_factors(P, U, a, i, parts, degree):
    """The factors of a, which is monic in variable i, from those with 0 for all other variables."""
    R, half = P.base, degree // 2

    def split(f):
        """{powers of the others: polynomial in x_i}"""
        out = {}
        for m, c in f:
            row = out.setdefault(m[:i] + (0,) + m[i + 1:], {})
            row[m[i]] = c
        return {k: tuple(row.get(j, R._zero) for j in range(max(row) + 1)) for k, row in out.items()}

    def times(f, g, most):
        out = {}
        for m, c in f.items():
            for n, d in g.items():
                if sum(m) + sum(n) <= most:
                    k = tuple([x + y for x, y in zip(m, n)])
                    e = U._mul(c, d)
                    out[k] = U._add(out[k], e) if k in out else e
        return {k: c for k, c in out.items() if c}

    def whole(f):
        return P._make({m[:i] + (j,) + m[i + 1:]: c for m, row in f.items() for j, c in enumerate(row)})
    one = P._one[0][0]
    goal, lifted = split(a), [{one: f} for f in parts]
    # numbers s with the sum of s_k * (product of the other parts) = 1
    shares = []
    for k, f in enumerate(parts):
        others = U._one
        for j, g in enumerate(parts):
            if j != k:
                others = U._divmod(U._mul(others, g), f)[1]
        shares.append(U._divmod(U._xgcd(others, f)[1], f)[1])
    for level in range(1, half + 1):
        have = lifted[0]
        for f in lifted[1:]:
            have = times(have, f, level)
        gaps = {}
        for m in set(goal) | set(have):
            if sum(m) == level:
                gap = U._sub(goal.get(m, ()), have.get(m, ()))
                if gap:
                    gaps[m] = gap
        for m, gap in gaps.items():
            for f, part, share in zip(lifted, parts, shares):
                step = U._divmod(U._mul(gap, share), part)[1]
                if step:
                    f[m] = step
    out, rest, left = [], a, list(range(len(parts)))
    count = 1
    while count < len(left):
        total = sum(len(parts[k]) - 1 for k in left)
        for chosen in combinations(left, count):
            size = sum(len(parts[k]) - 1 for k in chosen)
            if 2 * size > total:                         # then the rest is smaller, and has its turn too
                continue
            f = lifted[chosen[0]]
            for k in chosen[1:]:
                f = times(f, lifted[k], size)
            f = {m: c for m, c in f.items() if sum(m) <= size}
            if any(len(c) - 1 > size - sum(m) for m, c in f.items()):
                continue                                 # a true factor has this degree in all variables together
            f = whole(f)
            try:
                quotient = P._divide(rest, f)
            except ZeroDivisionError:
                continue
            out.append(f)
            rest, left = quotient, [k for k in left if k not in chosen]
            break
        else:
            count += 1
    if not _is_number(rest):
        out.append(rest)
    return out


def _over_larger_field(P, a):
    """For finite fields with too few numbers: factor over a larger one, and multiply the factors that its automorphisms take to each other."""
    from .fields import GF
    from .many_variables import ManyVariables
    R, q, r = P.base, P.base.order(), 2
    while q ** r < 500:
        r += 1
    L = GF(q ** r)
    Q = ManyVariables(L, P.names)
    into = {x.value: L(x).value for x in R.elements()}
    back = {y: x for x, y in into.items()}
    left, out = _irreducible_parts(Q, Q._make({m: into[c] for m, c in a})), []
    left = [Q._element_monic(f).value for f in left]
    while left:
        f = whole = left.pop()
        while True:
            f = Q._make({m: L._power(c, q) for m, c in f})
            if f not in left:
                break
            left.remove(f)
            whole = Q._mul(whole, f)
        out.append(P._make({m: back[c] for m, c in whole}))
    return out
