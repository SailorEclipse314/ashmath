"""Sign expansions: which way a surreal number goes at each step, up (+) or down (-), to get from 0 to where it is.

A sign expansion is a list of pieces. A piece is a run (sign, length) with an Ordinal as length, or
(Repeat, block), which is the runs of the block again and again, omega times. Only the expansions of fractions such as
1/3 need those.

The rules are those of Harry Gonshor's "An Introduction to the Theory of Surreal Numbers", chapter 5.
"""

from ..core.fraction import Fraction
from ..ordinal_theory.ordinals import Ordinal, omega

__all__ = []

Repeat = "repeat"
ONE = Ordinal(1)
OTHER = {"+": "-", "-": "+"}


def joined(pieces):
    """The same pieces, with runs of the same sign next to each other put together."""
    result = []
    for sign, length in pieces:
        if sign != Repeat and not length.terms:
            continue
        if result and sign != Repeat and result[-1][0] == sign:
            length = result.pop()[1] + length
        result.append((sign, length))
    return result


def flipped(pieces):
    return [(Repeat, tuple(flipped(x))) if sign == Repeat else (OTHER[sign], x) for sign, x in pieces]


def length(pieces):
    """How many signs there are, as an Ordinal."""
    total = Ordinal(0)
    for sign, x in pieces:
        total = total + (length(x) * omega if sign == Repeat else x)
    return total


def pluses(runs):
    total = Ordinal(0)
    for sign, x in runs:
        if sign == "+":
            total = total + x
    return total


# ---------------------------------------------------------------------------
# Fractions
# ---------------------------------------------------------------------------

def of_fraction(r):
    """(signs, block) for a fraction above 0. The block is repeated forever, and empty if the signs come to an end."""
    whole = r.numerator // r.denominator
    if whole == r:
        return "+" * whole, ""
    signs, rest, seen = "+" * (whole + 1) + "-", (r - whole) * 2 - 1, {}        # rest: how far to go, in steps of this size
    while rest:
        if rest in seen:
            return signs[:seen[rest]], signs[seen[rest]:]
        seen[rest] = len(signs)
        signs += "+" if rest > 0 else "-"
        rest = rest * 2 - (1 if rest > 0 else -1)
    return signs, ""


def to_fraction(signs, block=""):
    """The fraction with these signs."""
    first = signs[:1] or block[:1]
    while block and not signs.strip(first):                  # get past the steps of size 1
        signs += block
    same = len(signs) - len(signs.lstrip(first))
    value, step = Fraction(same if first == "+" else -same), Fraction(1)
    for sign in signs[same:]:
        step /= 2
        value += step if sign == "+" else -step
    if block:
        total, size = Fraction(0), step
        for sign in block:
            size /= 2
            total += size if sign == "+" else -size
        value += total / (1 - size / step)
    return value


def is_dyadic(r):
    """Is the denominator a power of 2?"""
    return r.denominator & (r.denominator - 1) == 0


# ---------------------------------------------------------------------------
# From terms to signs
# ---------------------------------------------------------------------------

def of_terms(terms):
    """The pieces of the sum of w^exponent * coefficient, from [(pieces of the exponent, coefficient), ...], the largest first."""
    result, before = [], []
    for exponent, r in terms:
        if any(sign == Repeat for sign, _ in exponent):
            raise ValueError("an exponent is a fraction whose denominator isn't a power of 2. Such sign expansions aren't here")
        short = _shortened(exponent, before)
        before.append((exponent, r))
        part = _power(short)
        unit = omega ** pluses(short)
        signs, block = of_fraction(abs(r))
        part += [(sign, unit) for sign in signs[1:]]
        if block:
            part.append((Repeat, tuple(joined((sign, unit) for sign in block))))
        result += part if r > 0 else flipped(part)
    return joined(result)


def _shortened(exponent, before):
    """The exponent without each - that an exponent before it has at the same place, after the same signs."""
    shared, same = Ordinal(0), []
    for other, _ in before:
        common, _, _ = compare(exponent, other)
        if length(common) >= shared:
            shared, same = length(common), common
    rest = compare(exponent, same)[1]
    if before and not is_dyadic(before[-1][1]):
        last = before[-1][0]
        common, after, more = compare(exponent, last)
        if not more and after and after[0][0] == "-" and length(common) == shared:
            rest = [("-", after[0][1] - 1)] + after[1:]
    return joined([(sign, x) for sign, x in same if sign == "+"] + rest)


def _power(runs):
    """The signs of w^a from the runs of a."""
    result, p = [("+", ONE)], Ordinal(0)
    for sign, x in runs:
        if sign == "+":                         # w^(p + 1) + w^(p + 2) + ...
            p = p + x
            result.append(("+", omega ** p))
        else:
            result.append(("-", omega ** (p + 1) * x))
    return result


# ---------------------------------------------------------------------------
# Comparing and splitting
# ---------------------------------------------------------------------------

def unrolled(pieces):
    """The same, starting with a run if there is anything."""
    if pieces and pieces[0][0] == Repeat:
        return list(pieces[0][1]) + pieces
    return pieces


def compare(a, b):
    """(what both start with, the rest of a, the rest of b)"""
    common, a, b = [], list(a), list(b)
    while a and b:
        if a[0] == b[0]:
            common.append(a.pop(0))
            b.pop(0)
            continue
        a, b = unrolled(a), unrolled(b)
        (s, x), (t, y) = a[0], b[0]
        if s != t:
            break
        both = min(x, y)
        common.append((s, both))
        a[0], b[0] = (s, x - both), (t, y - both)
        a, b = ([p for p in rest if p[0] == Repeat or p[1].terms] for rest in (a, b))
    return joined(common), a, b


def prefix(pieces, count):
    """The first signs, as many as this Ordinal says."""
    result, pieces = [], list(pieces)
    while count.terms and pieces:
        sign, x = pieces[0]
        size = length([pieces[0]])
        if size <= count:
            result.append(pieces.pop(0))
            count = count - size
        elif sign == Repeat:
            pieces = unrolled(pieces)
        else:
            result.append((sign, count))
            break
    return joined(result)


def simplest(a, b):
    """The pieces of the simplest number between two others with a < b, where b is None if there is no limit, and a >= 0."""
    if b is None:
        if not a:
            return [("+", ONE)]
        return [a[0]] if len(a) > 1 else [("+", a[0][1] + 1)]
    common, a, b = compare(a, b)
    if a and b:
        return common
    # One of them goes on where the other one ends. The simplest number makes one step there, and then goes back until it is between.
    rest = [run for sign, x in a or b for run in (x * 2 if sign == Repeat else [(sign, x)])]         # only the first runs matter
    rest = joined(rest)
    sign, x = rest[0]
    if x > ONE:
        return joined(common + [(sign, ONE)])
    back = ONE if len(rest) == 1 else rest[1][1] + 1 if len(rest) == 2 else rest[1][1]
    return joined(common + [(sign, ONE), (OTHER[sign], back)])


# ---------------------------------------------------------------------------
# From signs to terms
# ---------------------------------------------------------------------------

def to_terms(pieces):
    """[(pieces of the exponent, coefficient), ...], the other way around from of_terms."""
    pieces, found = joined(pieces), []
    while pieces:
        first = unrolled(pieces)[0][0]
        if first == "-":
            pieces = flipped(pieces)
        exponent, r, pieces = _first_term(pieces, found)
        found.append((exponent, r if first == "+" else -r))
        if first == "-":
            pieces = flipped(pieces)
    return found


def _without(pieces, size):
    """The pieces without this many signs of the first run."""
    sign, x = pieces[0]
    left = x - size
    return ([(sign, left)] if left.terms else []) + pieces[1:]


def _first_term(pieces, found):
    """(exponent, coefficient, the pieces after it), for a coefficient above 0."""
    pieces = _without(unrolled(pieces), ONE)
    exponent, p = [], Ordinal(0)
    while True:
        # Each - that an exponent before it has here was left out
        rests = []
        for i, (other, r) in enumerate(found):
            _, mine, rest = compare(exponent, other)
            if not mine:
                if not rest and i == len(found) - 1 and not is_dyadic(r):
                    rest = [("-", ONE)]
                rests.append(rest)
        left_out = next((rest[0][1] for rest in rests if rest and rest[0][0] == "-"), None)
        if left_out is not None:
            exponent = joined(exponent + [("-", left_out)])
            continue
        if not pieces or pieces[0][0] == Repeat or pieces[0][1] < omega ** (p + 1):
            break
        sign, x = pieces[0]
        if sign == "+":
            more = min([x.log() - p] + [rest[0][1] for rest in rests if rest])
            p = p + more
            pieces = _without(pieces, omega ** p)
        else:
            more = x // omega ** (p + 1)
            pieces = _without(pieces, omega ** (p + 1) * more)
        exponent = joined(exponent + [(sign, more)])
    unit, signs, block = omega ** p, "+", ""
    while pieces:
        sign, x = pieces[0]
        if sign == Repeat:
            block = "".join(s * int(y // unit) for s, y in x)
            pieces = pieces[1:]
            break
        if x >= omega ** (p + 1):                            # the last sign belongs to the next term
            pieces = joined([(signs[-1], unit)] + pieces)
            signs = signs[:-1]
            break
        times = x // unit
        signs += sign * int(times)
        if times.terms:
            pieces = _without(pieces, unit * times)
        if (x % unit).terms:
            break
    return exponent, to_fraction(signs, block), pieces
