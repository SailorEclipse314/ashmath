"""The method of images: Green's functions between walls, as sums over mirror images of the source."""

from itertools import product

from ..core.expressions import _call, _Formula, _K, _simplify, Expr
from ..core.functions import cos, cosh, exp, ln, sin, sqrt
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.vector import _is_function, Vector
from ..distribution_theory.smoothness import _names
from ..measure_theory.integrating import _as_set, _ends, _infinite
from .kernels import _known

__all__ = ["ImageGreenFunction", "method_of_images"]

_WALLS = {"dirichlet": -1, "neumann": 1}


def _is_formula(*values):
    return any(isinstance(v, Expr) for v in values)


def _do(name, f, v):
    return _call(name, v) if isinstance(v, Expr) else f(v)


def _pi(v):
    return Expr("pi") if isinstance(v, Expr) else Num.pi()


# ---------------------------------------------------------------------------
# Without walls: functions of r**2 (and the time), for spikes with the sign
# that makes them positive
# ---------------------------------------------------------------------------

def _laplace(n):
    """For -(the Laplacian)."""
    if n == 1:
        return lambda q: -_do("sqrt", sqrt, q) / 2
    if n == 2:
        return lambda q: -_do("ln", ln, q) / (4 * _pi(q))
    from ..special.gamma_family import gamma
    # gamma(n/2 - 1)/(4*pi**(n/2)*r**(n - 2))
    if n % 2:
        size = _known(gamma(Num(n) / 2 - 1) / sqrt(Num.pi()))
        half = (n - 1) // 2
    else:
        size, half = _known(gamma(Num(n) / 2 - 1)), n // 2
    number = Num(size.args[0]) if size.op == "c" else Num(_Formula(size, [])())

    def g(q):
        if isinstance(q, Expr):
            return size / (4 * _pi(q) ** half * (_call("sqrt", q) if n == 3 else q ** (_K(n - 2) / 2)))
        r = sqrt(q)
        return number / (4 * Num.pi() ** half * r ** (n - 2))
    return g


def _yukawa(n, k):
    """For -(the Laplacian) + k**2."""
    if n == 1:
        return lambda q: _do("exp", exp, -k * _do("sqrt", sqrt, q)) / (2 * k)
    if n == 3:
        return lambda q: _do("exp", exp, -k * _do("sqrt", sqrt, q)) / (4 * _pi(q) * _do("sqrt", sqrt, q))
    if n == 2:
        def g(q):
            from ..special import besselk
            return besselk(0, k * sqrt(q)) / (2 * Num.pi())
        return g
    raise ValueError("Yukawa's equation is only there for 1, 2 and 3 dimensions")


def _helmholtz(n, k):
    """For -(the Laplacian) - k**2, with waves that go out."""
    i = Num(0, 1)
    if n == 1:
        return lambda q: i * exp(i * k * sqrt(q)) / (2 * k)
    if n == 3:
        return lambda q: exp(i * k * sqrt(q)) / (4 * Num.pi() * sqrt(q))
    if n == 2:
        def g(q):
            from ..special import hankel1
            return i * hankel1(0, k * sqrt(q)) / 4
        return g
    raise ValueError("Helmholtz' equation is only there for 1, 2 and 3 dimensions")


def _heat(n, k):
    """For the derivative by the time - k*(the Laplacian)."""
    def g(q, t):
        if not _is_formula(t) and t <= 0:
            return Num(0)
        below = 4 * _pi(t if isinstance(t, Expr) else q) * k * t
        size = below ** (n // 2) if n > 1 else 1
        return _do("exp", exp, -q / (4 * k * t)) / (size * _do("sqrt", sqrt, below) if n % 2 else size)
    return g


_EQUATIONS = ("laplace", "yukawa", "helmholtz", "heat")


# ---------------------------------------------------------------------------
# Where the images are
# ---------------------------------------------------------------------------

def _along(low, high, a, b, s, m):
    """The images of s for walls at low and high with the signs a and b, number m: [(place, sign)]. Without two walls there are only those for m = 0."""
    if low is None and high is None:
        return [(s, 1)] if not m else []
    if low is None or high is None:
        wall, sign = (high, b) if low is None else (low, a)
        return [(s, 1), (2 * wall - s, sign)] if not m else []
    size, out = 2 * (high - low), []
    for j in ((m, -m) if m else (0,)):
        turn = (a * b) ** abs(j)
        out += [(s + j * size, turn), (2 * low - s + j * size, a * turn)]
    return out


class ImageGreenFunction:
    """Green's function between walls, worked out with mirror images of the source.

    See Also
    --------
    method_of_images : How to get one.

    Notes
    -----
    ``G(x, s)`` is its value at the point x for a spike at s, and ``G(x, s, t)`` for the heat equation at the time t. Points are numbers in one dimension
    and tuples in several. ``G.images(s)`` lists the images as (point, strength), nearest first.

    Examples
    --------
    >>> G = method_of_images("laplace", [None, (0, None)])
    >>> G.images((0, 1))
    [((Num('0'), Num('1')), Num('1')), ((Num('0'), Num('-1')), Num('-1'))]
    >>> G.formula((0, 1))
    lambda x, y: ln((x**2 + (y + 1)**2)/(x**2 + (y - 1)**2))/(4*pi())
    """

    def __init__(self, name, free, n, timed, boundary):
        self.name, self._free, self.dimension, self._timed, self._boundary = name, free, n, timed, boundary

    def __repr__(self):
        return f"<Green's function of {self._title()} with mirror images, in {self.dimension} dimension{'s' * (self.dimension > 1)}>"

    def _title(self):
        return {"laplace": "Laplace's equation", "yukawa": "Yukawa's equation", "helmholtz": "Helmholtz' equation", "heat": "the heat equation"}.get(
            self.name, "a function of the distance")

    def images(self, s, count=None):
        """The images of a source at s, nearest first. The source itself is one of them.

        Parameters
        ----------
        s : number or tuple
            The place of the source.
        count : int, optional
            How many. Between two walls that face each other there are infinitely many, and you get 10 if you leave it out.

        Returns
        -------
        list of (tuple, Num)
            The point and the strength of each one. In a disc or ball the image is at the distance radius**2/(that of the source) from the middle.
        """
        return self._images(self._point(s, "s"), None if count is None else _whole_number(count, "count"))

    def _point(self, x, what="x"):
        x = tuple(x) if isinstance(x, (tuple, list, Vector)) else (x,)
        if len(x) != self.dimension:
            raise ValueError(f"{what} must have {self.dimension} number{'s' * (self.dimension > 1)}")
        x = tuple(v if isinstance(v, Expr) else Num(v) for v in x)
        if not _is_formula(*x) and not self._contains(x):
            raise ValueError(f"{what} must be between the walls")
        return x

    def __call__(self, x, s, t=None):
        x, s = self._point(x), self._point(s, "s")
        if self._timed and t is None:
            raise TypeError("the heat equation needs the time too: G(x, s, t)")
        rest = () if t is None else (Num(t),)
        if rest and self.name in _EQUATIONS and not self._timed:
            raise TypeError("only the heat equation has a time")
        v = self._value(x, s, rest)
        return _round_to(v, max(abs(v), Num("1e-300")), 13)

    def formula(self, s):
        """The formula for a source at s, as a function of the coordinates of x (and of t for the heat equation).

        Parameters
        ----------
        s : number or tuple
            The place of the source.

        Returns
        -------
        function
            A function that prints as a formula.

        Raises
        ------
        ValueError
            If there are infinitely many images, or special functions without a formula here.
        """
        s = tuple(_known(v, 30) for v in self._point(s, "s"))
        n = self.dimension
        x = tuple(Expr("x", j) for j in range(n))
        if self.name in ("helmholtz",) or self.name == "yukawa" and n == 2:
            raise ValueError("there is no formula for this equation here, but G can be called with numbers")
        rest, names = ((Expr("x", n),), _names(n) + ["t"]) if self._timed else ((), _names(n))
        return _Formula(self._formula(x, s, rest), names)


def _distance(x, s):
    out = None
    for a, b in zip(x, s):
        out = (a - b) ** 2 if out is None else out + (a - b) ** 2
    return out


def _shown(p):
    size = max(map(abs, p)) or Num(1)
    return tuple(_round_to(v, size, 15) for v in p)


def _added(parts):
    """The sum. It's 0 if only rounding is left."""
    total = sum(parts, Num(0))
    return total if abs(total) > Num("1e-40") * max(map(abs, parts)) else Num(0)


def _joined_logs(parts):
    """-ln(q)/(4*pi) with signs as one logarithm."""
    top, bottom = _K(1), _K(1)
    for q, sign in parts:
        if sign > 0:
            bottom = bottom * q
        else:
            top = top * q
    return _call("ln", top / bottom) / (4 * Expr("pi"))


class _Few(ImageGreenFunction):
    """A finite number of images, all with strength 1 or -1."""

    def _all(self, s):
        raise NotImplementedError

    def _images(self, s, count):
        out = sorted(self._all(s), key=lambda p: _distance(p[0], s))[:count]
        return [(_shown(p), Num(v)) for p, v in out]

    def _value(self, x, s, rest):
        parts = self._all(s)
        if self.name == "laplace" and self.dimension > 1 and _distance(x, s) == 0:
            raise ZeroDivisionError("Green's function is infinite at the source")
        return _added([sign * self._free(_distance(x, p), *rest) for p, sign in parts])

    def _formula(self, x, s, rest):
        parts = [(_distance(x, tuple(_simplify(v) for v in p)), sign) for p, sign in self._all(s)]
        if self.name == "laplace" and self.dimension == 2:
            return _joined_logs(parts)
        total = None
        for q, sign in parts:
            g = self._free(q, *rest)
            total = g if total is None else total + g if sign > 0 else total - g
        return total


class _Box(_Few):
    """Walls that are perpendicular to the axes."""

    def __init__(self, name, free, walls, signs, timed, k, boundary):
        super().__init__(name, free, len(walls), timed, boundary)
        self._walls, self._signs, self._k = walls, signs, k
        self._closed = [j for j, (a, b) in enumerate(walls) if a is not None and b is not None]

    def _contains(self, x):
        return all((a is None or v >= a) and (b is None or v <= b) for v, (a, b) in zip(x, self._walls))

    def _all(self, s, m=0):
        """The images number m: those for which the largest number of the sum over an axis is m."""
        lines = []
        for v, (low, high), (a, b) in zip(s, self._walls, self._signs):
            lines.append([(p, sign, k) for k in range(m + 1) for p, sign in _along(low, high, a, b, v, k)])
        out = []
        for some in product(*lines):
            if m == max(k for _, _, k in some):
                sign = 1
                for _, c, _ in some:
                    sign *= c
                out.append((tuple(p for p, _, _ in some), sign))
        return out

    def _images(self, s, count):
        if not self._closed:
            return super()._images(s, count)
        count, out = 10 if count is None else count, []
        least = min(self._walls[j][1] - self._walls[j][0] for j in self._closed)
        m = 0
        while True:
            out = sorted(out + self._all(s, m), key=lambda p: _distance(p[0], s))
            m += 1                                        # the images number m are at least this far away
            if len(out) >= count and _distance(out[count - 1][0], s) <= (2 * (m - 1) * least) ** 2:
                return [(_shown(p), Num(v)) for p, v in out[:count]]

    def _value(self, x, s, rest):
        if not self._closed:
            return super()._value(x, s, rest)
        if self.name == "heat":
            return self._warm(x, s, self._k * rest[0])
        if self.name in ("laplace", "yukawa"):
            if self.dimension > 1 and _distance(x, s) == 0:
                raise ZeroDivisionError("Green's function is infinite at the source")
            if self.name == "laplace" and self.dimension == 2 and len(self._closed) == 1 and self._strip() is not None:
                return self._strip()(x, s)
            return self._over_time(x, s)
        if self.name == "helmholtz":
            raise ValueError("for Helmholtz' equation the sum over infinitely many images doesn't settle. Use walls that don't face each other")
        total, size, quiet = Num(0), Num(0), 0
        for m in range(400):
            part = sum((sign * self._free(_distance(x, p), *rest) for p, sign in self._all(s, m)), Num(0))
            total += part
            size = max(size, abs(total))
            quiet = quiet + 1 if abs(part) <= size * Num("1e-20") else 0
            if quiet == 3:
                return total
        raise ArithmeticError("the sum over the images doesn't settle")

    # the heat equation, and what comes from it

    def _line(self, j, x, s, u):
        """The heat kernel of one axis, after the time u for k = 1: with images for a short time, and with waves for a long one."""
        (low, high), (a, b) = self._walls[j], self._signs[j]
        root = sqrt(4 * Num.pi() * u)
        if low is None or high is None or 4 * u < (high - low) ** 2:
            total = Num(0)
            for m in range(60):
                parts = [sign * exp(-(x - p) ** 2 / (4 * u)) for p, sign in _along(low, high, a, b, s, m)]
                total += sum(parts, Num(0))
                if m and max(map(abs, parts), default=Num(0)) < Num("1e-24"):
                    break
            return total / root
        size, total = high - low, Num(0)
        for m in range(60):
            w = (m + Num(int(a != b)) / 2) * Num.pi() / size
            f = cos if a > 0 else sin
            if a == b == -1 and not m:
                continue
            fall = exp(-w * w * u)
            total += (1 if a == b == 1 and not m else 2) * fall * f(w * (x - low)) * f(w * (s - low)) / size
            if m and fall < Num("1e-24"):
                break
        return total

    def _warm(self, x, s, u):
        if u <= 0:
            return Num(0)
        out = Num(1)
        for j, (a, b) in enumerate(zip(x, s)):
            out *= self._line(j, a, b, u)
        return out

    def _over_time(self, x, s):
        """The integral of the heat kernel over all times. With t = exp(u - exp(-u)) a plain sum gets it."""
        k2 = self._k**2 if self.name == "yukawa" else Num(0)
        # how fast it goes down for long times: exp(-rate*t) or a power
        rate, free = k2, 0
        for (low, high), (a, b) in zip(self._walls, self._signs):
            if low is None or high is None:
                free += 1 if low is None and high is None or max(v for v, w in ((a, low), (b, high)) if w is not None) > 0 else 3
            elif not a == b == 1:
                rate += (Num.pi() / (high - low) / (1 if a == b else 2)) ** 2
        if not rate and free < 3:
            raise ValueError("between these walls no heat gets out, so there is no Green's function of Laplace's equation")
        old, Num.precision = Num.precision, 32
        try:
            q = _distance(x, s)
            least = max(q, Num("1e-12")) / 280                # exp(-q/(4*t)) is nothing before
            most = 75 / rate if rate else Num(10) ** 60

            def total(h, shift):
                u, out, end = ln(least) + shift * h, Num(0), ln(most)
                while u <= end:
                    t = exp(u)
                    out += t * exp(-k2 * t) * self._warm(x, s, t)
                    u += h
                return out * h
            h = Num("0.25")
            if not rate:
                h, most = Num("0.25"), Num(10) ** (34 // (free - 2) + 4)
            now = total(h, 0)
            for _ in range(4):
                more = total(h, Num("0.5"))
                old_one, now, h = now, (now + more) / 2, h / 2
                if abs(more - old_one) <= abs(now) * Num("1e-8"):       # the next one has twice as many digits
                    return now
        finally:
            Num.precision = old
        raise ArithmeticError("the integral doesn't settle. Are x and s very close to each other?")

    def _strip(self):
        """The closed form for Laplace's equation between two parallel lines with the same condition."""
        j = self._closed[0]
        a, b = self._signs[j]
        if a != b or self._walls[1 - j] != (None, None):
            return None
        low, high = self._walls[j]

        def g(x, s):
            pi = Expr("pi") if _is_formula(*x) else Num.pi()
            size = high - low if not _is_formula(*x) else _known(high - low, 30)
            begin = low if not _is_formula(*x) else _known(low, 30)
            wide = _do("cosh", cosh, pi * (x[1 - j] - s[1 - j]) / size)
            near = wide - _do("cos", cos, pi * (x[j] - s[j]) / size)
            far = wide - _do("cos", cos, pi * (x[j] + s[j] - 2 * begin) / size)
            if a < 0:
                return _do("ln", ln, far / near) / (4 * pi)
            return -_do("ln", ln, 4 * near * far) / (4 * pi)
        return g

    def _formula(self, x, s, rest):
        if not self._closed:
            return super()._formula(x, s, rest)
        if self.name == "laplace" and self.dimension == 2 and self._strip() is not None:
            return self._strip()(x, s)
        raise ValueError("there are infinitely many images, so there is no formula here, but G can be called with numbers")


class _Wedge(_Few):
    """Two walls from the origin, at the angles 0 and pi/m. Further axes are free."""

    def __init__(self, name, free, m, signs, n, timed, boundary):
        super().__init__(name, free, n, timed, boundary)
        self._m, self._ab = m, signs

    def _contains(self, x):
        a, w = x[0], Num.pi() / self._m
        tiny = Num("1e-40") * (1 + abs(a) + abs(x[1]))
        return x[1] >= -tiny and (self._m == 1 or sin(w) * a - cos(w) * x[1] >= -tiny)

    def _all(self, s):
        a, b = self._ab
        out = []
        for j in range(self._m):                          # j turns by twice the angle, without and with a mirror
            w = 2 * Num.pi() * j / self._m
            c, d = _round_to(cos(w), Num(1), 45), _round_to(sin(w), Num(1), 45)
            if _is_formula(*s):
                c, d = _known(c, 30), _known(d, 30)
            turn = (a * b) ** j
            out.append(((c * s[0] - d * s[1], d * s[0] + c * s[1]) + s[2:], turn))
            out.append(((c * s[0] + d * s[1], d * s[0] - c * s[1]) + s[2:], a * turn))
        return out


class _Ball(ImageGreenFunction):
    """A disc or ball with u = 0 on its edge, or all that is outside of it."""

    def __init__(self, name, free, n, radius, outside, boundary):
        super().__init__(name, free, n, False, boundary)
        self.radius, self.outside = radius, outside

    def _contains(self, x):
        q = sum((v * v for v in x), Num(0))
        return q >= self.radius**2 if self.outside else q <= self.radius**2

    def _images(self, s, count):
        q = sum((v * v for v in s), Num(0))
        out = [(s, Num(1))]
        if q:
            strength = -((self.radius / sqrt(q)) ** (self.dimension - 2))
            out.append((_shown([v * self.radius**2 / q for v in s]), _round_to(strength, strength, 15)))
        return out[:count]

    def _value(self, x, s, rest):
        q = _distance(x, s)
        if not q:
            raise ZeroDivisionError("Green's function is infinite at the source")
        return _added([self._free(q), -self._free(self._mirrored(x, s))])

    def _mirrored(self, x, s):
        """(|s|/R * |x - image|)**2 = |x|**2*|s|**2/R**2 - 2*x*s + R**2, which is also right for s = 0."""
        r2 = _known(self.radius**2, 30) if _is_formula(*x) else self.radius**2
        a, b, c = [sum((u * v for u, v in pairs[1:]), pairs[0][0] * pairs[0][1]) for pairs in ([*zip(x, x)], [*zip(s, s)], [*zip(x, s)])]
        return a * b / r2 - 2 * c + r2

    def _formula(self, x, s, rest):
        q, far = _distance(x, s), _simplify(self._mirrored(x, s))
        if self.dimension == 2:
            return _joined_logs([(q, 1), (far, -1)])
        return self._free(q) - self._free(far)


# ---------------------------------------------------------------------------

def _read_walls(on):
    if on is None:
        return [(None, None)]
    if isinstance(on, (str, tuple)):
        on = [on]
    out = []
    for part in on:
        if part is None:
            out.append((None, None))
            continue
        if isinstance(part, (tuple, list)) and len(part) == 2:
            low, high = [None if v is None or _infinite(v) else Num(v) for v in part]
        else:
            ends = list(_ends(_as_set(part)))
            if len(ends) != 1:
                raise ValueError("each axis needs one interval")
            low, high = [None if _infinite(v) else v for v in ends[0]]
        if low is not None and high is not None and not low < high:
            raise ValueError("the walls must be two different places, the lower one first")
        out.append((low, high))
    if not 1 <= len(out) <= 8:
        raise ValueError("this is for 1 to 8 dimensions")
    return out


def _sign(b):
    if b not in _WALLS:
        raise ValueError('boundary must be "dirichlet" (0 at the wall), "neumann" (nothing goes through it), or a list of them')
    return _WALLS[b]


def _read_signs(boundary, walls):
    if isinstance(boundary, str):
        return [(_sign(boundary),) * 2] * len(walls)
    if len(walls) == 1 and len(boundary) == 2 and all(isinstance(b, str) for b in boundary):
        boundary = [boundary]
    if len(boundary) != len(walls):
        raise ValueError("boundary must be one word, or a list with one entry for each axis")
    out = []
    for b in boundary:
        if b is None:
            out.append((-1, -1))
        elif isinstance(b, str):
            out.append((_sign(b),) * 2)
        else:
            out.append(tuple(map(_sign, b)))
            if len(out[-1]) != 2:
                raise ValueError("an axis has two ends")
    return out


def method_of_images(equation, on=None, boundary="dirichlet", k=1, radius=None, angle=None, dimension=None, outside=False):
    """Green's function between walls, from mirror images of the source.

    A wall that keeps u at 0 acts like a mirror image of the source with the opposite sign, and one that lets nothing through like an image with the same sign.

    Parameters
    ----------
    equation : str or function
        "laplace" for -(the Laplacian of u) = f, "yukawa" with + k**2*u, "helmholtz" with - k**2*u, or "heat" for u_t - k*(the Laplacian of u) = f. Or a
        function of the distance, and of the time if you call G with one.
    on : list, optional
        One entry for each axis: None without walls, ``(0, None)`` with a wall at 0, or ``(0, 1)`` with walls at 0 and 1.
    boundary : str or list, optional
        "dirichlet" if u is 0 at the walls, or "neumann" if its slope across them is. For different walls give a list with one entry for each axis, and in
        it pairs for the two ends of an axis if they differ.
    k : number, optional
        The number in the equation.
    radius : number, optional
        For a disc or ball around 0 instead of straight walls. This is for Laplace's equation with "dirichlet".
    angle : number, optional
        For a wedge between two walls through 0, one along the x-axis and one at this angle. It must be pi/m for a whole m.
    dimension : int, optional
        For ``radius`` and ``angle``: the number of coordinates, 2 if you leave it out.
    outside : bool, optional
        With ``radius``: True for all that is outside.

    Returns
    -------
    ImageGreenFunction
        G, to call as ``G(x, s)`` or ``G(x, s, t)``. ``G.images(s)`` are the images, and ``G.formula(s)`` is a formula if there are only a few.

    Raises
    ------
    ValueError
        If images don't work here: for another angle, or if no heat can get out of a box.

    See Also
    --------
    green_function : For one dimension, with other conditions and equations.
    fundamental_solution : Without walls.
    known_green_functions : A table.
    solve_pde : Solve such equations on a grid.

    Notes
    -----
    Between walls that face each other there are infinitely many images. For the heat equation the sum over them goes fast for short times, and for long ones
    a sum of waves replaces it (Poisson's formula). For Laplace's and Yukawa's equation the sum over the images is slow or doesn't settle, so the heat
    kernel is integrated over all times, except for a strip, where there is a formula. You get about 13 digits.

    Outside of a disc or ball, u goes to 0 at the far end, or stays bounded in two dimensions.

    Examples
    --------
    A charge over a plate, and what holds it:

    >>> G = method_of_images("laplace", [None, None, (0, None)])
    >>> G.formula((0, 0, 1))
    lambda x, y, z: 1/(4*pi()*sqrt(x**2 + y**2 + (z - 1)**2)) - 1/(4*pi()*sqrt(x**2 + y**2 + (z + 1)**2))
    >>> G((0, 0, 0), (0, 0, 1))
    Num('0')

    Heat in a rod whose ends are kept cold, and in one that is wrapped up:

    >>> cold, wrapped = (method_of_images("heat", (0, 1), b) for b in ("dirichlet", "neumann"))
    >>> cold(0.5, 0.5, 1), wrapped(0.5, 0.5, 1)
    (Num('0.0001034463724076'), Num('1'))

    A disc, a wedge and a square:

    >>> method_of_images("laplace", radius=1).formula((0.5, 0))
    lambda x, y: ln((x**2/4 + y**2/4 - x + 1)/((x - 0.5)**2 + y**2))/(4*pi())
    >>> len(method_of_images("laplace", angle=pi()/3).images((1, 0.5)))
    6
    >>> method_of_images("laplace", [(0, 1), (0, 1)])((0.5, 0.5), (0.25, 0.5))
    Num('0.121639808851')
    """
    k = Num(k)
    if not k.is_real() or k <= 0:
        raise ValueError("k must be above 0")
    straight = on is not None or radius is None and angle is None
    if (on is not None) + (radius is not None) + (angle is not None) > 1:
        raise ValueError("give only one of on, radius and angle")
    if straight:
        walls = _read_walls(on)
        n = len(walls)
        if dimension is not None and dimension != n:
            raise ValueError("dimension must fit the number of axes")
    else:
        n = 2 if dimension is None else _whole_number(dimension, "dimension")
        if not 2 <= n <= 8:
            raise ValueError("dimension must be from 2 to 8")
    timed = equation == "heat"
    if isinstance(equation, str):
        if equation not in _EQUATIONS:
            raise ValueError(f"equation must be a function or one of {', '.join(map(repr, _EQUATIONS))}")
        shown = _known(k, 30)

        def number_or_formula(make):
            plain, written = make(n, k), make(n, shown)
            return lambda q, *t: (written if _is_formula(q, *t) else plain)(q, *t)
        free = _laplace(n) if equation == "laplace" else _helmholtz(n, k) if equation == "helmholtz" else \
            number_or_formula(_yukawa if equation == "yukawa" else _heat)
        name = equation
    elif _is_function(equation):
        name, given = "own", equation

        def free(q, *t):
            v = given(_do("sqrt", sqrt, q), *t)
            return v if isinstance(v, Expr) else Num(v)
    else:
        raise TypeError("equation must be a name or a function of the distance")
    if outside and radius is None:
        raise ValueError("outside is only for a radius")
    if straight:
        if name == "laplace" and n == 1 and walls != [(None, None)]:
            raise ValueError("in one dimension use green_function for Laplace's equation, because there the images don't add up")
        return _Box(name, free, walls, _read_signs(boundary, walls), timed, k, boundary)
    if angle is not None:
        angle = Num(angle)
        m = Num.pi() / angle if angle else Num(0)
        if not m.is_real() or m < Num("0.5") or abs(m - round(m)) > Num("1e-14") * m:
            raise ValueError("the angle must be pi/m for a whole number m. For others the images end up inside the wedge")
        m = int(round(m))
        a, b = (_sign(boundary),) * 2 if isinstance(boundary, str) else tuple(map(_sign, boundary))
        if (a * b) ** m != 1:
            raise ValueError("with two different conditions images only work for pi divided by an even number")
        return _Wedge(name, free, m, (a, b), n, timed, boundary)
    radius = Num(radius)
    if not radius.is_real() or radius <= 0:
        raise ValueError("radius must be above 0")
    if name != "laplace" or boundary != "dirichlet":
        raise ValueError('for a disc or ball images only work for Laplace\'s equation with "dirichlet"')
    return _Ball(name, free, n, radius, bool(outside), boundary)
