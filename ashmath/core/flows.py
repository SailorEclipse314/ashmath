"""Automatic differentiation backwards: slopes that remember where they came from."""

from heapq import heappop, heappush
from itertools import count

from .num import Num
from .dual import _Dual, _dual, _is_zero, _plus, _primal, _times

__all__ = []


# ---------------------------------------------------------------------------
# Backwards
#
# In dual.py, x + dx*eps carries a slope dx, which is a number. All rules there only
# ever multiply slopes by numbers and add them up. So dx can also be a _Flow: a
# record that says "3 times that one plus 5 times this one". When f is done, _pull
# walks through the records once, from the answer back to the inputs, and has the
# derivatives by all of them. That works with every rule there is, also those of
# special functions, and derivatives of derivatives do too.
#
# For complex numbers, a change dy of the answer is p*dx + q*conjugate(dx). q is
# only there after real, imag, conjugate and abs.
# ---------------------------------------------------------------------------

_serials = count(1)
_KINDS = ("real", "imag", "conjugate")


class _Flow:
    """A slope that is a sum of number * slope. parts has (number, flow), where the number can also be None for 1, or one of _KINDS."""

    __slots__ = ("serial", "parts", "block")

    def __init__(self, parts=(), block=None):
        self.serial, self.parts, self.block = next(_serials), parts, block      # block: (_Block, which of its answers)

    def __repr__(self):
        return "<slope that is worked out backwards>"

    def __mul__(self, k):
        if not isinstance(k, (Num, _Dual, int, float, complex)):
            return NotImplemented
        return _Flow(((k, self),))

    __rmul__ = __mul__

    def __truediv__(self, k):
        if not isinstance(k, (Num, _Dual, int, float, complex)):
            return NotImplemented
        return _Flow(((1 / (k if isinstance(k, _Dual) else Num(k)), self),))

    def __neg__(self):
        return _Flow(((-1, self),))

    def __pos__(self):
        return self

    def __add__(self, other):
        if isinstance(other, _Flow):
            return _Flow(((None, self), (None, other)))
        return self if _is_zero(other) else NotImplemented

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, _Flow):
            return _Flow(((None, self), (-1, other)))
        return self if _is_zero(other) else NotImplemented

    def __rsub__(self, other):
        return -self if _is_zero(other) else NotImplemented

    def __bool__(self):
        return True

    def part(self, kind):
        """real, imag or conjugate of it."""
        return _Flow(((kind, self),))


class _Block:
    """Many slopes that come from many others by one linear map, such as solving equations. back(p) turns the derivatives by its answers
    into those by its sources: the transposed map."""

    __slots__ = ("serial", "sources", "back", "size")

    def __init__(self, sources, back, size):
        self.serial, self.sources, self.back, self.size = next(_serials), sources, back, size

    def answers(self):
        return [_Flow((), (self, i)) for i in range(self.size)]


def _pull(seeds, stop=0):
    """{serial: (flow, p, q)} for all inputs, where seeds has (flow, p) for each answer. Flows up to the serial stop count as inputs."""
    waiting, heap, found = {}, [], {}

    def add(node, p, q):
        there = waiting.get(node.serial)
        if there is None:
            waiting[node.serial] = [node, p, q]
            heappush(heap, -node.serial)
        else:
            there[1], there[2] = _plus(there[1], p), _plus(there[2], q)

    for flow, p in seeds:
        if isinstance(flow, _Flow):
            add(flow, p, 0)
    while heap:
        serial = -heappop(heap)
        node, p, q = waiting.pop(serial)
        if isinstance(node, _Block):
            plain = node.back(p) if any(not _is_zero(v) for v in p) else [0] * len(node.sources)
            turned = [_conjugate(v) for v in node.back([_conjugate(v) for v in q])] if any(not _is_zero(v) for v in q) else [0] * len(node.sources)
            for source, a, b in zip(node.sources, plain, turned):
                if isinstance(source, _Flow) and not (_is_zero(a) and _is_zero(b)):
                    add(source, a, b)
        elif serial <= stop or not node.parts and node.block is None:
            found[serial] = node, p, q
        elif node.block is not None:
            block, i = node.block
            there = waiting.get(block.serial)
            if there is None:
                there = waiting[block.serial] = [block, [0] * block.size, [0] * block.size]
                heappush(heap, -block.serial)
            there[1][i], there[2][i] = _plus(there[1][i], p), _plus(there[2][i], q)
        else:
            for k, source in node.parts:
                if k is None:
                    add(source, p, q)
                elif k == "conjugate" if isinstance(k, str) else False:
                    add(source, q, p)
                elif isinstance(k, str):
                    half = _plus(p, q)
                    if not _is_zero(half):
                        half = half / 2 if k == "real" else half / Num(0, 2)
                        add(source, half, half if k == "real" else -half)
                else:
                    add(source, _times(p, k), 0 if _is_zero(q) else _times(q, _conjugate(k)))
    return found


def _conjugate(x):
    return x.conjugate() if isinstance(x, (Num, _Dual)) else x


def _depends_on(flows, stop=0):
    """For each flow, which inputs it comes from, as the bits of a whole number, and the inputs' serials in the order of the bits."""
    seen, todo = {}, [f for f in flows if isinstance(f, _Flow)]
    while todo:
        node = todo.pop()
        if node.serial in seen:
            continue
        seen[node.serial] = node
        todo += _sources(node)
    masks, inputs = {}, []
    for serial in sorted(seen):
        node = seen[serial]
        if isinstance(node, _Flow) and not node.parts and node.block is None:
            masks[serial] = 1 << len(inputs)
            inputs.append(serial)
        else:
            mask = 0
            for source in _sources(node):
                mask |= masks[source.serial]
            masks[serial] = mask
    return [masks[f.serial] if isinstance(f, _Flow) else 0 for f in flows], inputs


def _sources(node):
    if isinstance(node, _Block):
        return [s for s in node.sources if isinstance(s, _Flow)]
    return [node.block[0]] if node.block is not None else [s for _, s in node.parts]


# ---------------------------------------------------------------------------
# Rules for whole calculations. Each works for numbers that carry plain slopes
# and for those with flows. They take the outermost slopes off, do the same
# without them (which may have further slopes inside), and put the new ones on.
# ---------------------------------------------------------------------------

def _outer_tag(values):
    """The tag of the outermost slopes, or None if there aren't any."""
    return max((v.tag for v in values if isinstance(v, _Dual)), default=None)


def _apart(values, tag):
    """The values without the slopes of this tag, and those slopes."""
    inside, slopes = [], []
    for v in values:
        if isinstance(v, _Dual) and v.tag == tag:
            inside.append(v.val)
            slopes.append(v.eps)
        else:
            inside.append(v)
            slopes.append(Num(0))
    return inside, slopes


def _depth(values):
    """How many slopes are inside each other, at most."""
    most = 0
    for v in values:
        k = 0
        while isinstance(v, _Dual):
            v, k = v.val, k + 1
        most = max(most, k)
    return most


def _has_flow(slopes):
    return any(isinstance(s, _Flow) for s in slopes)


def _combined(numbers, slopes):
    """The sum of number * slope."""
    if _has_flow(slopes):
        parts = tuple((k, s) for k, s in zip(numbers, slopes) if isinstance(s, _Flow) and not _is_zero(k))
        return _Flow(parts) if parts else 0
    total = 0
    for k, s in zip(numbers, slopes):
        total = _plus(total, _times(k, s))
    return total


def _linear_map(forward, back, values):
    """forward(values) for a linear map between lists, where values may carry slopes. back is the transposed map."""
    tag = _outer_tag(values)
    if tag is None:
        return forward(values)
    inside, slopes = _apart(values, tag)
    answer = _linear_map(forward, back, inside)
    if _has_flow(slopes):
        changes = _Block(slopes, lambda p: _linear_map(back, forward, [v if isinstance(v, _Dual) else Num(v) for v in p]), len(answer)).answers()
    else:
        changes = _linear_map(forward, back, slopes)
    return [_dual(tag, a, d) for a, d in zip(answer, changes)]


def _rows(values, width):
    return [values[k:k + width] for k in range(0, len(values), width)]


def _flat(rows):
    return [v for row in rows for v in row]


def _slopes_of_product(a, b, multiply):
    """The rows of the matrix product a b, where some numbers carry slopes."""
    n, m, k = len(a), len(b), len(b[0])
    tag = _outer_tag(_flat(a) + _flat(b))
    a0, a1 = _apart(_flat(a), tag)
    b0, b1 = _apart(_flat(b), tag)
    a0, b0 = _rows(a0, m), _rows(b0, k)
    answer = multiply(a0, b0)
    changes = None
    moved = any(isinstance(s, _Flow) or not _is_zero(s) for s in a1), any(isinstance(s, _Flow) or not _is_zero(s) for s in b1)
    if _has_flow(a1) or _has_flow(b1):
        def back(p):
            p = _rows([v if isinstance(v, _Dual) else Num(v) for v in p], k)
            left = _flat(multiply(p, list(zip(*b0)))) if moved[0] else [0] * (n * m)
            return left + (_flat(multiply(list(zip(*a0)), p)) if moved[1] else [0] * (m * k))
        changes = _Block(a1 + b1, back, n * k).answers()
    else:
        for used, x, y in ((moved[0], _rows(a1, m), b0), (moved[1], a0, _rows(b1, k))):
            if used:
                more = _flat(multiply(x, y))
                changes = more if changes is None else [_plus(u, v) for u, v in zip(changes, more)]
    return [[_dual(tag, v, d) for v, d in zip(row, line)] for row, line in zip(answer, _rows(changes, k))]


def _slopes_of_solution(a, b, solve, multiply):
    """The rows of the solution of a x = b, where some numbers carry slopes: dx is the solution of a dx = db - da x."""
    n, k = len(a), len(b[0])
    tag = _outer_tag(_flat(a) + _flat(b))
    a0, a1 = _apart(_flat(a), tag)
    b0, b1 = _apart(_flat(b), tag)
    a0, b0 = _rows(a0, n), _rows(b0, k)
    x = solve(a0, b0)
    if _has_flow(a1) or _has_flow(b1):
        def back(p):
            p = _rows([v if isinstance(v, _Dual) else Num(v) for v in p], k)
            y = solve(list(zip(*a0)), p)
            by_a = _flat(multiply([[-v for v in row] for row in y], list(zip(*x)))) if _has_flow(a1) else [0] * (n * n)
            return by_a + _flat(y)
        changes = _Block(a1 + b1, back, n * k).answers()
    else:
        right = multiply(_rows(a1, n), x)
        changes = _flat(solve(a0, [[_plus(u, -v) for u, v in zip(r, s)] for r, s in zip(_rows(b1, k), right)]))
    return [[_dual(tag, v, d) for v, d in zip(row, line)] for row, line in zip(x, _rows(changes, k))]


def _slopes_of_det(a, det, cofactors):
    """The determinant of these rows, where some numbers carry slopes. Its slope by a number is that one's cofactor."""
    tag = _outer_tag(_flat(a))
    a0, a1 = _apart(_flat(a), tag)
    a0 = _rows(a0, len(a))
    return _dual(tag, det(a0), _combined(_flat(cofactors(a0)), a1))


_outside = [None]            # the serial to use inside _linear_in_f, for slopes of slopes


def _linear_in_f(whole, f, sample):
    """whole(f) for something like an integral or a sum of f, whose numbers carry slopes: it goes through each of them alone. sample is
    f somewhere, and None comes back if that has no slope."""
    if not isinstance(sample, _Dual):
        return None
    tag, known, inputs = sample.tag, {}, {}
    start = _outside[0] or next(_serials)                # everything from before now is an input

    def quiet(x, before):
        old, _outside[0] = _outside[0], before
        try:
            return x()
        finally:
            _outside[0] = old

    def at(x):
        """f(x) apart from its slope, and the slope as {input: (p, q)}, or {0: slope} if it is a number."""
        key = tuple([v._z if isinstance(v, Num) else id(v) for v in x]), Num.precision
        if key not in known:
            if len(known) > 5000:
                known.clear()
            value, slope = _apart([_as_slope(quiet(lambda: f(*x), None))], tag)
            slope = slope[0]
            if isinstance(slope, _Flow):
                slope = _pull([(slope, Num(1))], start)
                for serial, (flow, _, _) in slope.items():
                    inputs.setdefault(serial, flow)
                slope = {serial: (p, q) for serial, (_, p, q) in slope.items()}
            else:
                slope = {0: (slope, 0)}
            known[key] = value[0], slope, x               # x stays, so that no other gets its id
        return known[key]

    def total(g):
        return quiet(lambda: whole(_as_many_inputs(f, g)), start)
    value = total(lambda *x: at(x)[0])
    if not inputs:
        return _dual(tag, value, total(lambda *x: _as_slope(at(x)[1][0][0])))
    parts, done = [], set()
    while len(done) < len(inputs):                       # f may have an if, and meet others later
        serial = next(s for s in inputs if s not in done)
        done.add(serial)
        parts.append((total(lambda *x: _as_slope(at(x)[1].get(serial, (0, 0))[0])), inputs[serial]))
        if any(not _is_zero(slope.get(serial, (0, 0))[1]) for _, slope, _ in known.values()):
            parts.append((total(lambda *x: _as_slope(at(x)[1].get(serial, (0, 0))[1])), inputs[serial].part("conjugate")))
    return _dual(tag, value, _combined([k for k, _ in parts], [s for _, s in parts]))


def _as_slope(x):
    return x if isinstance(x, _Dual) else Num(x)


def _as_many_inputs(f, g):
    """g, which takes any number of inputs, but looks as if it takes as many as f."""
    from .expressions import _arity
    if _arity(f):
        g._names = [f"x{k}" for k in range(_arity(f))]
    return g


def _without(x, tag):
    """x without the slopes up to this tag. Later ones stay, because they belong to someone who is looking for a root right now."""
    if isinstance(x, _Dual):
        return _dual(x.tag, _without(x.val, tag), _without(x.eps, tag)) if x.tag > tag else _primal(x)
    if isinstance(x, (list, tuple)):
        return type(x)([_without(v, tag) for v in x])
    if hasattr(x, "parts"):
        return type(x)([_without(v, tag) for v in x.parts])
    return x


def _plain(f, tag):
    """f without the slopes that it brings along itself."""
    return _as_many_inputs(f, lambda *x: _without(f(*x), tag))


def _newest(y):
    """The tag of the outermost slope in an answer of f, a number or a list, or None."""
    return _outer_tag([y] if isinstance(y, (_Dual, Num, int, float, complex)) else list(y) if isinstance(y, (list, tuple)) or hasattr(y, "parts") else [])


def _sampled(f, *x, near=False):
    """f(*x), or None if it can't be worked out there. With near=True not quite there: a number that f has inside may do nothing at x itself, such as
    a in a*x at 0."""
    for shift in (Num("0.0371"), 0) if near else (0,):
        try:
            return f(*[v + shift * (1 + abs(v)) if shift else v for v in x])
        except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError):
            pass
    return None


def _rounded_slopes(x):
    """x with its slopes rounded to Num.precision too, after work with more digits."""
    if isinstance(x, _Dual):
        return _dual(x.tag, _rounded_slopes(x.val), _rounded_slopes(x.eps))
    return x + 0 if isinstance(x, Num) else x
