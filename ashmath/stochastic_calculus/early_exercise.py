"""American options with all digits, from an equation for the price at which one should use the option.

Below this price B(t), where t is the time that is left, a put should be used at once. The equation for B says that the slope of
the value is -1 there. (I. Kim, 1990. L. Andersen, M. Lake and D. Offengenden, "High performance American option pricing", 2016,
call this form of it "FP-B".) With x = ln(start/B), start = B(0), v = volatility, m = rate - dividend + v**2/2 and
d(u) = (x(u) - x(t) + m*(t - u))/(v*sqrt(t - u)), it is

    e**(-dividend*t) N(d for the strike) + dividend * integral of e**(-dividend*(t - u)) N(d(u)) du
        = integral of e**(-dividend*(t - u)) N'(d(u)) (rate*strike/B(u) - dividend)/(v*sqrt(t - u)) du,   u from 0 to t.

x is about v*sqrt(t)*a, where a changes slowly, like the root of ln(1/t). So a is made of polynomials in s = ln(1 + ln(T/t)/2), on short
pieces, one after the other from tiny t on: the equation at t only needs B before that. Both integrals use t - u = t*y**2 and the double
exponential rule for y from -1 to 1."""

from bisect import bisect_right

from ..core import float_functions as floats
from ..core.functions import cos, exp, ln, sqrt
from ..core.num import Num
from ..core.precision import _log10_size
from ..special.error_functions import erf, erfc

try:
    from .. import _native
    _native.exercise_sums
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = []

_SLOW = 2                 # the 2 in ln(1 + ln(T/t)/2)
_PIECE = 0.35             # how long a piece is in s
_WIDTH = 5
_SMALL = Num("0.05")
_ROOT_HALF = 0.7071067811865476


def _sums(factors, places):
    """The sums of factors[j] T_j(z), for each z in places."""
    if _native:
        return _native.chebyshev_sums(factors, places)
    out = []
    for z in places:
        a = b = Num(0)
        for f in reversed(factors[1:]):
            a, b = 2 * z * a - b + f, a
        out.append(z * a - b + factors[0])
    return out


def _less_1(x):
    """e**x - 1 without losing digits where x is small."""
    if abs(x) > _SMALL:
        return exp(x) - 1
    total, term, k = x, x, 2
    small = Num(10) ** -(Num.precision + 2) * abs(x)
    while abs(term) > small:
        term = term * x / k
        total += term
        k += 1
    return total


def _rule(step, digits):
    """The double exponential rule for even functions of y from -1 to 1, on the half from 0: lists of y, 1 - y**2 and the weights."""
    half_pi, out, k = Num.pi() / 2, [], 0
    while True:
        up = exp(k * step)
        grow = exp(half_pi * (up - 1 / up))               # e**(pi sinh)
        below = 2 / (1 + grow)                            # 1 - y
        rest = below * (2 - below)
        weight = half_pi * (up + 1 / up) / 2 * rest * step * (2 if k else 1)
        if weight < Num(10) ** -digits:
            return out
        out.append((1 - below, rest, weight))
        k += 1


def _solved(rows, right):
    """The solution of a system of equations with floats."""
    n = len(rows)
    rows = [row + [v] for row, v in zip(rows, right)]
    for k in range(n):
        best = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[best] = rows[best], rows[k]
        top = rows[k]
        for i in range(k + 1, n):
            factor = rows[i][k] / top[k]
            if factor:
                rows[i] = [a - factor * b for a, b in zip(rows[i], top)]
    out = [0.0] * n
    for k in reversed(range(n)):
        out[k] = (rows[k][n] - sum(a * b for a, b in zip(rows[k][k + 1:n], out[k + 1:]))) / rows[k][k]
    return out


class _Piece:
    """a as a polynomial on one piece: factors in front of the Chebyshev polynomials of z, from -1 to 1."""

    def __init__(self, factors):
        self.set(factors)

    def set(self, factors):
        self.factors, self.rough = factors, [float(c) for c in factors]


class ExerciseBoundary:
    """The price B below which an American put with this strike should be used at once, for all times up to `time`.
    rate must be above 0."""

    def __init__(self, strike, time, rate, volatility, dividend, digits):
        self.K, self.T, self.r, self.v, self.q, self.digits = strike, time, rate, volatility, dividend, digits
        self.start = strike * min(Num(1), rate / dividend) if dividend > 0 else strike
        self.mu = rate - dividend + volatility**2 / 2
        self.fixed = rate * strike / self.start - dividend      # what is in front of 1/B at B = start, less the dividend
        self.rules = {}
        # A mistake in a at a time t changes the value by about sqrt(t) times as much. So the times before about 10**(-2*digits)
        # change nothing any more, and the first times after them need few digits. That gives small jumps between the pieces, which
        # spoil the start of the next one, and its other end by about 3 digits less. So none is longer than a few powers of 10.
        far = digits + 2 + max(0, _log10_size(rate * time))
        self.ends = [0.0]
        while self.ends[-1] < floats.log(1 + 2.302585 * 2 * far / _SLOW):
            s = self.ends[-1]
            self.ends.append(min(s + _PIECE, floats.log(floats.exp(s) + 2.302585 * _WIDTH / _SLOW)))
        self.exact_ends, count = [Num(s) for s in self.ends], len(self.ends) - 1
        self.pieces = [None] * count
        self.finer = 1.0              # what the steps of the integrals are multiplied with
        for k in reversed(range(count)):
            self._solve(k)

    def _pick(self, step, digits):
        key = step, digits, Num.precision
        if key not in self.rules:
            rule = _rule(Num(f"{step:.4g}"), digits)
            logs = [ln(rest) for _, rest, _ in rule]
            self.rules[key] = rule, logs, [sqrt(rest) for _, rest, _ in rule]
        return self.rules[key]

    def _piece_of(self, s):
        return min(max(bisect_right(self.ends, s) - 1, 0), len(self.pieces) - 1)

    # ----- the equation, with floats -----

    def _rough_a(self, s, k):
        """a at s, where the pieces after the one with number k are known, or None if s is in that one."""
        at = self._piece_of(s)
        if at <= k:
            return None
        piece = self.pieces[at]
        z = min(2 * (s - self.ends[at]) / (self.ends[at + 1] - self.ends[at]) - 1, 1.0)
        a = b = 0.0
        for f in reversed(piece.rough[1:]):
            a, b = 2 * z * a - b + f, a
        return z * a - b + piece.rough[0]

    def _rough_rows(self, k, factors, places, rule):
        """The equation ln(left/right) = 0 at these places z in piece k, and its slopes by the factors, with floats."""
        n, low, length = len(factors), self.ends[k], self.ends[k + 1] - self.ends[k]
        q, v, mu, fixed, T = float(self.q), float(self.v), float(self.mu), float(self.fixed), float(self.T)
        gap, above = float(ln(self.start / self.K)), float(self.r * self.K / self.start)
        if _native:
            y, weights, logs, roots = ([part[j] for part in rule] for j in (0, 2, 3, 4))
            flat = _native.exercise_slopes((factors, *(piece.rough for piece in self.pieces[k + 1:])),
                                           (self.ends[k:], y, weights, logs, roots), places,
                                           [v, mu / v, q, fixed, above, gap, floats.log(T)])
            rows = [flat[i:i + n + 1] for i in range(0, len(flat), n + 1)]
            return [row[-1] for row in rows], [row[:-1] for row in rows]
        out, slopes = [], []
        for z in places:
            here = _polynomials(z, n)
            log_time = -_SLOW * floats.expm1(low + (z + 1) / 2 * length)
            root = floats.exp((floats.log(T) + log_time) / 2)
            a = sum(f * t for f, t in zip(factors, here))
            decay = floats.exp(-q * root * root)
            d = (gap / root - v * a + mu * root) / v if gap else -a + mu * root / v
            left = decay * floats.erfc(-d * _ROOT_HALF) / 2 - floats.expm1(-q * root * root) / 2
            left_slope = [-decay * _bell(d) * t for t in here]
            right, right_slope = 0.0, [0.0] * n
            for y, rest, weight, log_rest, root_rest in rule:
                s = floats.log1p(-(log_time + log_rest) / _SLOW)
                there = None
                b = self._rough_a(s, k)
                if b is None:
                    there = _polynomials(min(2 * (s - low) / length - 1, 1.0), n)
                    b = sum(f * t for f, t in zip(factors, there))
                d = -(a - root_rest * b) / y + mu * root * y / v if y else 0.0
                x = v * root * root_rest * b
                price = fixed + above * floats.expm1(x)
                bell = floats.exp(-q * root * root * y * y) * _bell(d) * weight * root
                right += bell * price / v
                by_d = -bell * price / v * d
                if q:
                    left += q * root * root * y * weight * floats.exp(-q * root * root * y * y) * \
                        (floats.erfc(-d * _ROOT_HALF) / 2 - 0.5)
                    by_d_left = q * root * y * bell
                by_b = bell * above * floats.exp(x) * root * root_rest
                for j in range(n):
                    change = -(here[j] - (root_rest * there[j] if there else 0.0)) / y if y else 0.0
                    right_slope[j] += by_d * change + (by_b * there[j] if there else 0.0)
                    if q:
                        left_slope[j] += by_d_left * change
            out.append(floats.log(left / right))
            slopes.append([p / left - w / right for p, w in zip(left_slope, right_slope)])
        return out, slopes

    # ----- the same with all digits -----

    def _exact(self, k, places, step, digits):
        """ln(left/right) of the equation at these places in piece k."""
        rule = self._pick(step, digits)
        log_T, ends, q, v = ln(self.T), self.exact_ends, self.q, self.v
        log_times = [-_SLOW * _less_1(ends[k] + (z + 1) / 2 * (ends[k + 1] - ends[k])) for z in places]
        roots = [exp((log_T + log_time) / 2) for log_time in log_times]
        here = _sums(self.pieces[k].factors, places)
        gap, above = ln(self.start / self.K), self.r * self.K / self.start
        root_half, bell_front, out = sqrt(Num(1) / 2), 1 / sqrt(2 * Num.pi()), []
        if _native:
            sums = _native.exercise_sums(
                tuple(piece.factors for piece in self.pieces[k:]),
                (ends[k:], [part[0] for part in rule[0]], [part[2] for part in rule[0]], rule[1], rule[2]),
                (log_times, roots, here), [v, self.mu / v, q, self.fixed, above])
        else:
            sums = [self._integrals(k, *time, rule, above) for time in zip(log_times, roots, here)]
        for a, root, (right, more) in zip(here, roots, sums):
            t = root * root
            left = erfc(((a - self.mu * root / v) - gap / root / v) * root_half) / 2
            if q:
                left = exp(-q * t) * left - _less_1(-q * t) / 2 + more
            out.append(ln(left / (right * root * bell_front / v)))
        return out

    def _integrals(self, k, log_time, root, a, rule, above):
        """The integral on the right, and the one on the left without what N(d) = 1/2 gives, by the double exponential rule."""
        rule, logs, roots = rule
        ends, spots, wanted = self.exact_ends, [[] for _ in self.pieces], []
        for log_rest in logs:
            s = ln(1 - (log_time + log_rest) / _SLOW)
            at = max(self._piece_of(float(s)), k)
            spots[at].append(max(min(2 * (s - ends[at]) / (ends[at + 1] - ends[at]) - 1, Num(1)), Num(-1)))
            wanted.append(at)
        values = [iter(_sums(self.pieces[i].factors, zs)) if zs else None for i, zs in enumerate(spots)]
        right, left, move, q, v = Num(0), Num(0), self.mu * root / self.v, self.q, self.v
        for (y, _, weight), root_rest, at in zip(rule, roots, wanted):
            b = root_rest * next(values[at])
            d = (b - a) / y + move * y if y else Num(0)
            decay = weight * exp(-q * (root * y)**2) if q else weight
            right += decay * exp(-d * d / 2) * (self.fixed + above * _less_1(v * root * b))
            if q:
                left += decay * y * erf(d * sqrt(Num(1) / 2))
        return right, left * q * root * root / 2

    # ----- solving it -----

    def _first_guess(self):
        """a for tiny times."""
        t = float(self.T) * floats.exp(-_SLOW * floats.expm1(self.ends[-2]))
        r, q, v = float(self.r), float(self.q), float(self.v)
        if q > r:
            return 0.6388
        inside = 8 * floats.pi * ((r - q) / v)**2 * t if q < r else 16 * floats.pi * r * r * t * t
        return floats.sqrt(max(1.0, -floats.log(inside)))

    def _solve(self, k):
        # how many digits of a are needed: a tiny time matters little
        nearest = _SLOW * floats.expm1(self.ends[k]) / 2.302585
        digits = max(self.digits - floats.floor(nearest / 2), 8)
        later = self.pieces[k + 1] if k + 1 < len(self.pieces) else None
        guess = sum(c * (-1)**j for j, c in enumerate(later.rough)) if later else self._first_guess()

        def rough(step, right):
            return [tuple(map(float, part)) + (float(log), float(root)) for part, log, root in zip(*self._pick(step, right))]
        # Newton's method with few places and floats
        factors, places, few = [guess] + [0.0] * 6, _places(7), rough(_step_for(13, guess + 1), 14)
        for _ in range(100):
            miss, rows = self._rough_rows(k, factors, places, few)
            change = _solved(rows, [-v for v in miss])
            size = max(map(abs, change))
            shrink = min(1.0, 0.3 / size) if size else 1.0
            factors = [f + shrink * c for f, c in zip(factors, change)]
            if size < 1e-8:
                break
        else:
            raise ArithmeticError("couldn't find when to use the option")
        # more places, and then all digits, each time with the slopes from floats
        n, old, length = 8 + digits * (9 if self.ends[k] > 1.5 else 11) // 14, Num.precision, self.ends[k + 1] - self.ends[k]

        def matters(z):
            """How much a mistake at this place matters, next to one at the low end."""
            return floats.exp(-_SLOW / 2 * floats.exp(self.ends[k]) * floats.expm1((z + 1) / 2 * length))
        between = [Num(z) for z in ("-0.995", "-0.93", "-0.71", "-0.2", "0.4")]
        weights = [matters(float(z)) for z in between]
        good = 10.0**(1 - digits)
        try:
            Num.precision = digits + 12
            self.pieces[k] = _Piece([Num(f) for f in factors])
            while True:
                # the slopes need the same rule as the equation, because each new piece starts with a small jump
                step = _step_for(digits + 3, guess + 1) * self.finer
                rough_places = _places(n)
                _, rows = self._rough_rows(k, (self.pieces[k].rough + [0.0] * n)[:n], rough_places, rough(step, digits + 6))
                places = [cos(Num.pi() * (2 * j + 1) / (2 * n)) for j in range(n)]
                self.pieces[k].set((self.pieces[k].factors + [Num(0)] * n)[:n])
                right, before = 6, 1.0
                while True:
                    here = min(max(2 * right, right + 8), digits)
                    Num.precision = here + 12
                    miss = self._exact(k, places, step, digits + 6)
                    change = _solved(rows, [-float(v) for v in miss])
                    size = max(abs(sum(c * t for c, t in zip(change, _polynomials(z, n)))) * matters(z) for z in rough_places)
                    Num.precision = digits + 12
                    self.pieces[k].set([f + Num(c) for f, c in zip(self.pieces[k].factors, change)])
                    right = max(int(-floats.log10(size)) if size else digits, 0) + 3
                    if here == digits and size * min(size / before, 0.1) < good:      # what the next step would still change
                        break
                    before = size
                if later is None:
                    return
                # is it right between the places, too, and with a finer rule?
                one, two = (self._exact(k, between, step * more, digits + 6) for more in (1, 0.7))
                apart = max(abs(float(x - y)) * w for x, y, w in zip(one, two, weights))
                wrong = max(abs(float(y)) * w for y, w in zip(two, weights))
                if wrong < 10 * good:
                    return
                if apart > max(good, wrong / 100):
                    self.finer *= min(max(floats.log(apart) / floats.log(good / 100), 0.3), 0.85)     # digits go up like 1/step
                else:
                    n += n // 4 + 2
                if n > 2000 or self.finer < 0.01:
                    raise ArithmeticError("the time from which to use the option can't be worked out to so many digits")
        finally:
            Num.precision = old

    def at(self, log_time):
        """ln(start/B)/v at the time T*e**log_time for each of these."""
        spots, order = {}, []
        for log in log_time:
            s = ln(1 - log / _SLOW)
            k = self._piece_of(float(s))
            low, high = self.exact_ends[k:k + 2]
            spots.setdefault(k, []).append(max(min(2 * (s - low) / (high - low) - 1, Num(1)), Num(-1)))
            order.append(k)
        values = {k: iter(_sums(self.pieces[k].factors, zs)) for k, zs in spots.items()}
        return [exp(log / 2) * sqrt(self.T) * next(values[k]) for k, log in zip(order, log_time)]

    def price(self):
        """B at the whole time."""
        return self.start * exp(-self.v * self.at([Num(0)])[0])


def _float(x):
    """A float, or a tiny one if it is too small to have one."""
    return float(x)


def _step_for(digits, a):
    """The step of the double exponential rule for so many digits. For a large a the integrals look like a narrow bell curve."""
    return min(3.7 / (digits + 2), 3 / (a * floats.sqrt(digits)))


def _places(n):
    return [floats.cos(floats.pi * (2 * j + 1) / (2 * n)) for j in range(n)]


def _polynomials(z, n):
    """T_0(z), ..., T_(n - 1)(z)."""
    out = [1.0, z]
    while len(out) < n:
        out.append(2 * z * out[-1] - out[-2])
    return out[:n]


def _bell(x):
    return floats.exp(-x * x / 2) * 0.3989422804014327


def perpetual_exercise(strike, rate, volatility, dividend):
    """The price at which to use a put that has no end. All others with this strike are used at a higher price."""
    half = Num(1) / 2 - (rate - dividend) / volatility**2
    power = half - sqrt(half**2 + 2 * rate / volatility**2)      # the value is a multiple of price**power
    return strike * power / (power - 1)


def extra_value(boundary, price):
    """How much more an American put is worth than a European one, for a price above B."""
    K, T, r, v, q = boundary.K, boundary.T, boundary.r, boundary.v, boundary.q
    log_price, root_half, half_pi = ln(price / boundary.start), sqrt(Num(1) / 2), Num.pi() / 2
    tiny = Num(10) ** -(Num.precision + 3)

    def part(places):
        logs, kept = [], []
        for w in places:
            up = exp(w)
            grow = exp(half_pi * (up - 1 / up))
            passed, left = 1 / (1 + 1 / grow), 1 / (1 + grow)      # of the time, before and after the option is used
            kept.append((passed * T, half_pi * (up + 1 / up) * passed * left * T))
            logs.append(ln(left))
        total = Num(0)
        for (t, weight), x in zip(kept, boundary.at(logs)):
            size = v * sqrt(t)
            d1 = (log_price + v * x + boundary.mu * t) / size
            value = r * K * exp(-r * t) * erfc((d1 - size) * root_half)
            if q:
                value -= q * price * exp(-q * t) * erfc(d1 * root_half)
            total += weight * value / 2
        return total
    edge = floats.asinh(2.302585 * (Num.precision + 5) / 3.14159)
    h, total, last = Num(1) / 4, None, None
    for _ in range(12):
        count = floats.ceil(edge / float(h))
        if total is None:
            total = part([k * h for k in range(-count, count + 1)])
        else:
            total += part([k * h for k in range(-count, count + 1) if k % 2])
        found = total * h
        if last is not None and abs(found - last) <= tiny**Num("0.6") * K:
            return found
        last, h = found, h / 2
    raise ArithmeticError("the value of using the option early can't be worked out")
