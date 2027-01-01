"""The fast multipole method in the plane."""

from operator import mul

from ..core.float_functions import complex_log as _float_log
from ..core.functions import ln
from ..core.matrix import _to_float
from ..core.num import Num
from .plain_lists import _digits, _numbers, _out

__all__ = ["fast_multipole"]


# ---------------------------------------------------------------------------
# With complex numbers, q log|z - p| is the real part of q log(z - p). Far away
# from a group of charges around c, with radius r, the sum of these is
#     a[0] log(z - c) + sum a[k] (r/(z - c))**k,
# and close to a place d that is far away from the group it is
#     sum b[l] ((z - d)/s)**l.
# The groups are the halves of the halves ... of all points. Two groups that are
# far apart, compared with their size, only exchange a and b.
# ---------------------------------------------------------------------------

_LEAF = 24                                                # a group with no more points isn't split
_APART = 0.5                                              # radius + radius < this * distance


class _Group:
    __slots__ = ("points", "middle", "radius", "parts", "far", "near", "direct")

    def __init__(self, places, points, around=None):
        self.points, self.near, self.direct = points, None, []
        zs = [places[k] for k in points]
        self.middle = sum(zs) / len(zs)
        size = max([abs(z - self.middle) for z in zs])
        self.radius = max(size, around / 1000) if around else size or size + 1            # never 0, as everything is measured in it
        self.parts = ()
        if len(points) > _LEAF and size:
            xs, ys = [z.real for z in zs], [z.imag for z in zs]
            wide = max(xs) - min(xs) >= max(ys) - min(ys)
            order = sorted(points, key=(lambda k: places[k].real) if wide else lambda k: places[k].imag)
            half = len(order) // 2
            self.parts = (_Group(places, order[:half], self.radius), _Group(places, order[half:], self.radius))


def _powers(z, n, one):
    out = [one]
    for _ in range(n):
        out.append(out[-1] * z)
    return out


def _collect(group, places, charges, terms, choose, zero):
    """a for this group and all groups in it."""
    if not group.parts:
        r = group.radius
        a = [sum([charges[k] for k in group.points], zero)] + [zero] * terms
        for k in group.points:
            z, power = (places[k] - group.middle) / r, charges[k]
            for j in range(1, terms + 1):
                power = power * z
                a[j] = a[j] - power / j
        group.far = a
        return
    r, a = group.radius, [zero] * (terms + 1)
    for part in group.parts:
        _collect(part, places, charges, terms, choose, zero)
        shift, small = _powers((part.middle - group.middle) / r, terms, zero + 1), part.radius / r
        scaled, size = [], small
        for v in part.far[1:]:
            scaled.append(v * size)
            size = size * small
        a[0] = a[0] + part.far[0]
        for l in range(1, terms + 1):
            row = choose[l - 1]
            a[l] = a[l] - part.far[0] * shift[l] / l + sum([row[k] * scaled[k] * shift[l - 1 - k] for k in range(l)], zero)
    group.far = a


def _exchange(target, source, terms, spread, log, zero):
    """Add what the source does to the target."""
    way = target.middle - source.middle
    x, y = -source.radius / way, -target.radius / way
    a, power = [], zero + 1
    for v in source.far[1:]:
        power = power * -x
        a.append(v * power)
    b = target.near
    if b is None:
        b = target.near = [zero] * (terms + 1)
    total = source.far[0]
    b[0] = b[0] + total * log(way) + sum(a, zero)
    power = zero + 1
    for l in range(1, terms + 1):
        power = power * y
        b[l] = b[l] + power * (sum(map(mul, spread[l], a), zero) - total / l)


def _visit(target, source, terms, spread, log, zero):
    """All pairs of a point of the target and a point of the source."""
    todo = [(target, source)]
    while todo:
        t, s = todo.pop()
        if t.radius + s.radius < _APART * abs(t.middle - s.middle):
            _exchange(t, s, terms, spread, log, zero)
        elif not t.parts and not s.parts:
            t.direct.append(s)
        elif not s.parts or t.parts and t.radius > s.radius:
            todo += [(part, s) for part in t.parts]
        else:
            todo += [(t, part) for part in s.parts]


def _hand_down(group, terms, choose, zero, use):
    """Give b to the parts, and use it at the points in the end."""
    if not group.parts:
        use(group)
        return
    for part in group.parts:
        if group.near is not None:
            shift, small = _powers((part.middle - group.middle) / group.radius, terms, zero + 1), part.radius / group.radius
            b, size = [], zero + 1
            for l in range(terms + 1):
                b.append(size * sum([choose[k][l] * group.near[k] * shift[k - l] for k in range(l, terms + 1)], zero))
                size = size * small
            part.near = b if part.near is None else [v + w for v, w in zip(part.near, b)]
        _hand_down(part, terms, choose, zero, use)


def _places(points, fast, what):
    out = []
    for p in points:
        if isinstance(p, (int, float, complex, Num, str)):
            z = Num(p)
        else:
            x, y = p
            z = Num(x) + Num(0, 1) * Num(y)
        out.append(complex(z) if fast else z)
    if not out:
        raise ValueError(f"there must be at least one of the {what}")
    return out


def fast_multipole(points, charges, targets=None, kind="log", precision=10, fast=None):
    """The potential or field of very many points in the plane, in a time that only grows like their number.

    Parameters
    ----------
    points : list of (number, number) or complex number
        Where the charges, masses or whirls are.
    charges : list of number
        How large each of them is. For kind "log" they must be real.
    targets : list of (number, number) or complex number, optional
        Where you want to know it. If you leave it out, that is at the points themselves, each without its own part.
    kind : str, optional
        "log" for the potential, the sum of ``charge*ln(distance)``, or "field" for the sum of ``charge/(z - p)`` with complex numbers, which is the slope of the potential.
    precision : int, optional
        How many digits should be right, compared with the sizes of the charges together.
    fast : bool, optional
        Use ordinary floats. If you leave it out, that depends on whether they have enough digits.

    Returns
    -------
    list of Num
        One number for each target. For "field" with real charges, the real part is the slope in x, and minus the imaginary part the slope in y.

    Raises
    ------
    ZeroDivisionError
        If a target is exactly at a charge, or two points are at the same place.
    ValueError
        If there aren't as many charges as points, or the kind isn't known.

    See Also
    --------
    HierarchicalMatrix : For other forces, and any number of dimensions.
    nonuniform_fft : Another sum over pairs with a shortcut.

    Notes
    -----
    Seen from far away, a group of charges is much like one charge in its middle, and the corrections are powers of size/distance. The method puts the points into groups, those
    into larger groups and so on, and lets groups that are far apart only exchange about ``3.3*precision`` numbers (Greengard and Rokhlin, 1987). Points that lie close together
    are added one by one. For n points there are n**2 pairs, but only about n steps.

    Two charges of the same sign, with electricity in the plane, have the energy ``-charge*charge*ln(distance)``.

    Examples
    --------
    >>> fast_multipole([(0, 0), (3, 4)], [1, 2], targets=[(0, 1)], precision=20)     # ln(1) + 2*ln(sqrt(18))
    [2.8903717578961646922]
    >>> ring = [exp(2*pi()*I*k/400) for k in range(400)]                  # a round wire: no field inside, and outside like one point
    >>> inside, outside = fast_multipole(ring, [Num(1)/400]*400, targets=[0.25, 2], kind="field")
    >>> abs(inside) < 1e-9, abs(outside - 0.5) < 1e-9
    (True, True)
    """
    if kind not in ("log", "field"):
        raise ValueError('kind must be "log" or "field"')
    precision, fast = _digits(precision, fast)
    old = Num.precision
    if not fast:
        Num.precision = max(precision, 5) + 10
    try:
        places = _places(points, fast, "points")
        charges = _numbers(charges, len(places), fast, "the list of charges")
        if kind == "log" and any(isinstance(q, complex) or not fast and q.imag for q in charges):
            raise ValueError('the charges must be real for kind "log"')
        goals = places if targets is None else _places(targets, fast, "targets")
        zero, log = (0j, _float_log) if fast else (Num(0), ln)
        terms = int(precision * 3.33) + 4
        choose = [[1]]
        for _ in range(terms):
            choose.append([1] + [a + b for a, b in zip(choose[-1], choose[-1][1:])] + [1])
        spread, row = [None], [1] * terms                  # spread[l][k - 1] is (l + k - 1 choose k - 1)
        for _ in range(terms):
            new, total = [], 0
            for v in row:
                total += v
                new.append(total)
            spread.append(new)
            row = new
        if fast:
            choose = [[float(v) for v in r] for r in choose]
            spread = [r and [float(v) for v in r] for r in spread]
        sources = _Group(places, list(range(len(places))))
        aims = sources if targets is None else _Group(goals, list(range(len(goals))))
        _collect(sources, places, charges, terms, choose, zero)
        _visit(aims, sources, terms, spread, log, zero)
        out = [None] * len(goals)

        def use(group):
            b, r = group.near, group.radius
            near = [(k, places[k], charges[k]) for s in group.direct for k in s.points]
            for i in group.points:
                z = goals[i]
                total = zero
                if b is not None:
                    w = (z - group.middle) / r
                    if kind == "log":
                        for v in reversed(b):
                            total = total * w + v
                    else:
                        for l in range(terms, 0, -1):
                            total = total * w + l * b[l]
                        total = total / r
                if targets is None:
                    ways = [(z - p, q) for k, p, q in near if k != i]
                else:
                    ways = [(z - p, q) for k, p, q in near]
                try:
                    if kind == "field":
                        total = total + sum([q / way for way, q in ways], zero)
                    else:
                        total = total.real + sum([q * log(abs(way)).real for way, q in ways], zero.real)
                except (ValueError, ZeroDivisionError):
                    raise ZeroDivisionError("a charge is exactly at one of the targets" if targets is not None else "two points are at the same place") from None
                out[i] = total

        _hand_down(aims, terms, choose, zero, use)
    finally:
        Num.precision = old
    if fast:
        return [_out(v if kind == "field" and v.imag else v.real, True) for v in out]
    kept, Num.precision = Num.precision, min(precision, Num.precision)
    try:
        return [v + 0 for v in out]
    finally:
        Num.precision = kept
