"""What random processes share: chances that stay exact fractions, equations for them, and random floats."""

from bisect import bisect_right
from itertools import accumulate

from ..core.fraction import Fraction
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.randomness import Random
from ..statistics import samples

__all__ = []


def _as_number(v, what="a chance"):
    """An int, Fraction, short decimal or text like "1/3" as a Fraction, and anything longer as a Num."""
    if isinstance(v, (int, Fraction)) and not isinstance(v, bool):
        return Fraction(v)
    if isinstance(v, str) and "/" in v:
        try:
            return Fraction(v.replace(" ", ""))
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"{v!r} isn't a fraction") from None
    v = Num(v)
    if not v.is_real():
        raise ValueError(f"{what} must be real")
    m, e = v._re
    if abs(m) >= 10 ** 25 or abs(e) > 60:                # pi or 1/3 with all digits: it was rounded already
        return v
    return Fraction(m * 10 ** e) if e >= 0 else Fraction(m, 10 ** -e)


def _to_num(v):
    """A Fraction or an int as a Num."""
    return Num(v.numerator) / v.denominator if isinstance(v, Fraction) else Num(v)


def _alike(values):
    """The list as it is if everything is a Fraction, else all of it as Nums."""
    values = list(values)
    return values if all(isinstance(v, Fraction) for v in values) else [_to_num(v) for v in values]


def _alike_rows(rows):
    exact = all(isinstance(v, Fraction) for row in rows for v in row)
    return rows if exact else [[_to_num(v) for v in row] for row in rows]


def _checked_chances(values, what="the chances"):
    """Chances that are 0 or more and add up to 1. Those that were rounded are divided by their total."""
    values = _alike(values)
    if any(v < 0 for v in values):
        raise ValueError(f"{what} must be 0 or more")
    total = sum(values[1:], values[0]) if values else 0
    if total == 1:
        return values
    if isinstance(total, (int, Fraction)):
        if abs(total - 1) > Fraction(1, 10 ** 9):
            raise ValueError(f"{what} add up to {total}, not to 1")
        return [v / total for v in values]
    if abs(total - 1) > Num("1e-9"):
        raise ValueError(f"{what} add up to {total:.6}, not to 1")
    return [v / total for v in values]


class _Digits:
    """with _Digits(15): 15 digits more, for Nums. _done rounds what comes out."""

    def __init__(self, extra=15):
        self.extra = extra

    def __enter__(self):
        self.old = Num.precision
        Num.precision = self.old + self.extra

    def __exit__(self, *problem):
        Num.precision = self.old


def _done(v):
    """v with Num.precision digits. Fractions stay what they are."""
    if isinstance(v, Num):
        v = v + 0
        return v if abs(v) > Num(10) ** -(Num.precision + 5) else Num(0)
    return v


def _solve_all(A, B):
    """X with A X = B, for lists of rows of Fractions or of Nums."""
    n = len(A)
    rows = [list(r) + list(b) for r, b in zip(A, B)]
    for k in range(n):
        good = [i for i in range(k, n) if rows[i][k]]
        if not good:
            raise ZeroDivisionError("the equations have no single solution")
        if isinstance(rows[good[0]][k], Fraction):
            p = min(good, key=lambda i: sum(map(bool, rows[i])))             # few numbers, so few get filled in
        else:
            p = max(good, key=lambda i: abs(rows[i][k]))
        rows[k], rows[p] = rows[p], rows[k]
        first = rows[k]
        places = [j for j in range(k + 1, len(first)) if first[j]]
        for j in places:
            first[j] = first[j] / first[k]
        for i in range(n):
            f = rows[i][k]
            if i != k and f:
                row = rows[i]
                for j in places:
                    row[j] = row[j] - f * first[j]
    return [r[n:] for r in rows]


def _solve(A, b):
    return [r[0] for r in _solve_all(A, [[v] for v in b])]


def _null_chances(P):
    """The chances pi with pi P = pi, for rows of chances where everything can be reached (Grassmann, Taksar and Heyman). It never
    subtracts, so no digits are lost. Rows of rates work too: the diagonal isn't looked at."""
    P, n = [list(row) for row in P], len(P)
    for k in range(n - 1, 0, -1):
        out = sum(P[k][1:k], P[k][0])
        for i in range(k):
            f = P[i][k]
            if f:
                f = P[i][k] = f / out
                for j in range(k):
                    if P[k][j] and i != j:
                        P[i][j] = P[i][j] + f * P[k][j]
    pi = [P[0][0] * 0 + 1]
    for k in range(1, n):
        pi.append(sum((pi[i] * P[i][k] for i in range(1, k)), pi[0] * P[0][k]))
    total = sum(pi[1:], pi[0])
    return [v / total for v in pi]


def _strong_parts(n, follow):
    """The places 0 to n - 1 in groups that can reach each other. follow[i] lists where i leads."""
    order, seen = [], [False] * n
    back = [[] for _ in range(n)]
    for i in range(n):
        for j in follow[i]:
            back[j].append(i)
    for start in range(n):
        if not seen[start]:
            seen[start] = True
            stack = [(start, iter(follow[start]))]
            while stack:
                i, rest = stack[-1]
                j = next((j for j in rest if not seen[j]), None)
                if j is None:
                    order.append(stack.pop()[0])
                else:
                    seen[j] = True
                    stack.append((j, iter(follow[j])))
    parts, used = [], [False] * n
    for start in reversed(order):
        if not used[start]:
            used[start], part, waiting = True, [], [start]
            while waiting:
                i = waiting.pop()
                part.append(i)
                for j in back[i]:
                    if not used[j]:
                        used[j] = True
                        waiting.append(j)
            parts.append(sorted(part))
    return sorted(parts)


def _reached_from(starts, follow):
    seen, waiting = set(starts), list(starts)
    while waiting:
        for j in follow[waiting.pop()]:
            if j not in seen:
                seen.add(j)
                waiting.append(j)
    return seen


def _randomness(seed):
    """Python's random floats from this seed, or from where set_seed is now."""
    if seed is None:
        return Random(samples._generator[0].bits())
    seed = _whole_number(seed, "seed")
    return Random(seed)


class _Picker:
    """Picks places with given chances: pick(rng)."""

    def __init__(self, chances):
        places = [(k, float(p)) for k, p in enumerate(chances) if p]
        self.places = [k for k, _ in places]
        self.ends = list(accumulate(p for _, p in places))

    def __call__(self, rng):
        return self.places[min(bisect_right(self.ends, rng.random() * self.ends[-1]), len(self.places) - 1)]


def _count_of(v, what, least=0):
    v = _whole_number(v, what)
    if v < least:
        raise ValueError(f"{what} must be {least} or more")
    return v


def _short(v, digits=6):
    """A number as short text: 2/3, 0.25 or 1.23457."""
    if isinstance(v, Fraction):
        text = str(v)
        return text if len(text) <= 9 else f"{float(v):.{digits}g}"
    text = str(v)
    return text if len(text) <= digits + 2 else f"{float(v):.{digits}g}"


def _positive_number(v, what, zero=False):
    v = Num(v)
    if not v.is_real() or v < 0 or not (v or zero):
        raise ValueError(f"{what} must be {'0 or more' if zero else 'above 0'}")
    return v
