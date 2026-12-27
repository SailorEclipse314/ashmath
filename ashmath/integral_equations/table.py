"""A table of Green's functions."""

from ..core.functions import cos, cosh, exp, ln, sin, sinh, sqrt
from ..core.num import I, Num
from ..core.precision import _round_to
from ..core.vector import Vector

__all__ = ["known_green_function", "known_green_functions", "KnownGreenFunction"]


def _r(x, s):
    return sqrt(sum(((a - b) ** 2 for a, b in zip(x, s)), Num(0)))


def _flipped(s):
    """The mirror image in the wall where the last coordinate is 0."""
    return s[:-1] + (-s[-1],)


def _size(x):
    return sqrt(sum((a * a for a in x), Num(0)))


def _plane(x, s):
    return -ln(_r(x, s)) / (2 * Num.pi())


def _space(x, s):
    return 1 / (4 * Num.pi() * _r(x, s))


def _heat(q, t, k, n):
    if t <= 0:
        return Num(0)
    return exp(-q / (4 * k * t)) / sqrt(4 * Num.pi() * k * t) ** n


def _wave_plane(x, s, t, c):
    q = (c * t) ** 2 - _r(x, s) ** 2
    return 1 / (2 * Num.pi() * c * sqrt(q)) if t > 0 and q > 0 else Num(0)


def _disc(x, s, R):
    a, b = _size(x), _size(s)
    q = (a * b / R) ** 2 - 2 * sum((u * v for u, v in zip(x, s)), Num(0)) + R * R
    return ln(q / _r(x, s) ** 2) / (4 * Num.pi())


def _ball(x, s, R):
    a, b = _size(x), _size(s)
    q = (a * b / R) ** 2 - 2 * sum((u * v for u, v in zip(x, s)), Num(0)) + R * R
    return (1 / _r(x, s) - 1 / sqrt(q)) / (4 * Num.pi())


def _strip(x, s, L):
    p = Num.pi() / L
    wide = cosh(p * (x[0] - s[0]))
    return ln((wide - cos(p * (x[1] + s[1]))) / (wide - cos(p * (x[1] - s[1])))) / (4 * Num.pi())


def _k0(v):
    from ..special import besselk
    return besselk(0, v)


def _h0(v):
    from ..special import hankel1
    return hankel1(0, v)


def _beam(a, b, L):
    """A beam that rests on both ends, for a <= b."""
    return a * (L - b) * (2 * L * b - a * a - b * b) / (6 * L)


# name, equation, where, conditions, formula, function of (x, s) or (x, s, t) and the parameters, number of dimensions, parameters
_TABLE = [
    ("string", "-u'' = f", "0 < x < L", "u = 0 at both ends", "min(x, s)*(L - max(x, s))/L", lambda x, s, L: min(x, s) * (L - max(x, s)) / L, 1, {"L": 1}),
    ("string with a free end", "-u'' = f", "x > 0", "u = 0 at 0, and bounded", "min(x, s)", lambda x, s: min(x, s), 1, {}),
    ("beam on two supports", "u'''' = f", "0 < x < L", "u = u'' = 0 at both ends", "a*(L - b)*(2*L*b - a**2 - b**2)/(6*L), a = min(x, s), b = max(x, s)",
     lambda x, s, L: _beam(min(x, s), max(x, s), L), 1, {"L": 1}),
    ("beam with a free end", "u'''' = f", "0 < x < L", "u = u' = 0 at 0, u'' = u''' = 0 at L", "a**2*(3*b - a)/6, a = min(x, s), b = max(x, s)",
     lambda x, s: min(x, s) ** 2 * (3 * max(x, s) - min(x, s)) / 6, 1, {}),
    ("decay", "u' + k*u = f", "x > 0", "u = 0 at 0", "exp(-k*(x - s)) for x > s, or else 0", lambda x, s, k: exp(-k * (x - s)) if x > s else Num(0), 1, {"k": 1}),
    ("oscillator", "u'' + k**2*u = f", "x > 0", "u = u' = 0 at 0", "sin(k*(x - s))/k for x > s, or else 0",
     lambda x, s, k: sin(k * (x - s)) / k if x > s else Num(0), 1, {"k": 1}),
    ("oscillator with friction", "u'' + 2*d*u' + k**2*u = f, d < k", "x > 0", "u = u' = 0 at 0",
     "exp(-d*(x - s))*sin(w*(x - s))/w for x > s, or else 0, w = sqrt(k**2 - d**2)",
     lambda x, s, k, d: exp(-d * (x - s)) * sin(sqrt(k * k - d * d) * (x - s)) / sqrt(k * k - d * d) if x > s else Num(0), 1, {"k": 2, "d": 1}),
    ("yukawa line", "-u'' + k**2*u = f", "all x", "bounded", "exp(-k*abs(x - s))/(2*k)", lambda x, s, k: exp(-k * abs(x - s)) / (2 * k), 1, {"k": 1}),
    ("yukawa interval", "-u'' + k**2*u = f", "0 < x < L", "u = 0 at both ends", "sinh(k*min(x, s))*sinh(k*(L - max(x, s)))/(k*sinh(k*L))",
     lambda x, s, k, L: sinh(k * min(x, s)) * sinh(k * (L - max(x, s))) / (k * sinh(k * L)), 1, {"k": 1, "L": 1}),
    ("yukawa plane", "-(the Laplacian of u) + k**2*u = f", "the plane", "bounded", "besselk(0, k*r)/(2*pi()), r = |x - s|",
     lambda x, s, k: _k0(k * _r(x, s)) / (2 * Num.pi()), 2, {"k": 1}),
    ("yukawa space", "-(the Laplacian of u) + k**2*u = f", "space", "bounded", "exp(-k*r)/(4*pi()*r), r = |x - s|",
     lambda x, s, k: exp(-k * _r(x, s)) / (4 * Num.pi() * _r(x, s)), 3, {"k": 1}),
    ("helmholtz line", "-u'' - k**2*u = f", "all x", "waves go out", "I*exp(I*k*abs(x - s))/(2*k)", lambda x, s, k: I * exp(I * k * abs(x - s)) / (2 * k), 1, {"k": 1}),
    ("helmholtz interval", "-u'' - k**2*u = f", "0 < x < L", "u = 0 at both ends", "sin(k*min(x, s))*sin(k*(L - max(x, s)))/(k*sin(k*L))",
     lambda x, s, k, L: sin(k * min(x, s)) * sin(k * (L - max(x, s))) / (k * sin(k * L)), 1, {"k": 1, "L": 1}),
    ("helmholtz plane", "-(the Laplacian of u) - k**2*u = f", "the plane", "waves go out", "I*hankel1(0, k*r)/4, r = |x - s|",
     lambda x, s, k: I * _h0(k * _r(x, s)) / 4, 2, {"k": 1}),
    ("helmholtz space", "-(the Laplacian of u) - k**2*u = f", "space", "waves go out", "exp(I*k*r)/(4*pi()*r), r = |x - s|",
     lambda x, s, k: exp(I * k * _r(x, s)) / (4 * Num.pi() * _r(x, s)), 3, {"k": 1}),
    ("laplace plane", "-(the Laplacian of u) = f", "the plane", "none", "-ln(r)/(2*pi()), r = |x - s|", _plane, 2, {}),
    ("laplace space", "-(the Laplacian of u) = f", "space", "u goes to 0", "1/(4*pi()*r), r = |x - s|", _space, 3, {}),
    ("laplace half plane", "-(the Laplacian of u) = f", "y > 0", "u = 0 at y = 0", "ln(q/r)/(2*pi()), r = |x - s|, q = |x - (the mirror image of s)|",
     lambda x, s: _plane(x, s) - _plane(x, _flipped(s)), 2, {}),
    ("laplace half plane, insulated", "-(the Laplacian of u) = f", "y > 0", "the slope across y = 0 is 0",
     "-ln(q*r)/(2*pi()), r = |x - s|, q = |x - (the mirror image of s)|", lambda x, s: _plane(x, s) + _plane(x, _flipped(s)), 2, {}),
    ("laplace half space", "-(the Laplacian of u) = f", "z > 0", "u = 0 at z = 0", "(1/r - 1/q)/(4*pi()), r = |x - s|, q = |x - (the mirror image of s)|",
     lambda x, s: _space(x, s) - _space(x, _flipped(s)), 3, {}),
    ("laplace strip", "-(the Laplacian of u) = f", "0 < y < L", "u = 0 at both lines",
     "ln((c - cos(pi()*(y + y_s)/L))/(c - cos(pi()*(y - y_s)/L)))/(4*pi()), c = cosh(pi()*(x - x_s)/L)", _strip, 2, {"L": 1}),
    ("laplace disc", "-(the Laplacian of u) = f", "|x| < R", "u = 0 on the circle", "ln((|x|**2*|s|**2/R**2 - 2*x*s + R**2)/|x - s|**2)/(4*pi())", _disc, 2, {"R": 1}),
    ("laplace ball", "-(the Laplacian of u) = f", "|x| < R", "u = 0 on the sphere", "(1/|x - s| - 1/sqrt(|x|**2*|s|**2/R**2 - 2*x*s + R**2))/(4*pi())", _ball, 3, {"R": 1}),
    ("heat line", "u_t - k*u_xx = f", "all x", "bounded", "exp(-(x - s)**2/(4*k*t))/sqrt(4*pi()*k*t) for t > 0, or else 0",
     lambda x, s, t, k: _heat((x - s) ** 2, t, k, 1), 1, {"k": 1}),
    ("heat plane", "u_t - k*(the Laplacian of u) = f", "the plane", "bounded", "exp(-r**2/(4*k*t))/(4*pi()*k*t) for t > 0, or else 0, r = |x - s|",
     lambda x, s, t, k: _heat(_r(x, s) ** 2, t, k, 2), 2, {"k": 1}),
    ("heat space", "u_t - k*(the Laplacian of u) = f", "space", "bounded", "exp(-r**2/(4*k*t))/(4*pi()*k*t)**(3/2) for t > 0, or else 0, r = |x - s|",
     lambda x, s, t, k: _heat(_r(x, s) ** 2, t, k, 3), 3, {"k": 1}),
    ("heat half line", "u_t - k*u_xx = f", "x > 0", "u = 0 at 0", "(exp(-(x - s)**2/(4*k*t)) - exp(-(x + s)**2/(4*k*t)))/sqrt(4*pi()*k*t) for t > 0, or else 0",
     lambda x, s, t, k: _heat((x - s) ** 2, t, k, 1) - _heat((x + s) ** 2, t, k, 1), 1, {"k": 1}),
    ("heat half line, insulated", "u_t - k*u_xx = f", "x > 0", "u' = 0 at 0",
     "(exp(-(x - s)**2/(4*k*t)) + exp(-(x + s)**2/(4*k*t)))/sqrt(4*pi()*k*t) for t > 0, or else 0",
     lambda x, s, t, k: _heat((x - s) ** 2, t, k, 1) + _heat((x + s) ** 2, t, k, 1), 1, {"k": 1}),
    ("wave line", "u_tt - c**2*u_xx = f", "all x", "nothing before t = 0", "1/(2*c) for abs(x - s) < c*t, or else 0",
     lambda x, s, t, c: 1 / (2 * c) if abs(x - s) < c * t else Num(0), 1, {"c": 1}),
    ("wave plane", "u_tt - c**2*(the Laplacian of u) = f", "the plane", "nothing before t = 0",
     "1/(2*pi()*c*sqrt(c**2*t**2 - r**2)) for r < c*t, or else 0, r = |x - s|", _wave_plane, 2, {"c": 1}),
]


class KnownGreenFunction:
    """An entry of the table of Green's functions.

    See Also
    --------
    known_green_function, known_green_functions : How to get them.

    Notes
    -----
    ``name``, ``equation``, ``where``, ``conditions`` and ``formula`` are texts, ``dimension`` is the number of coordinates, and ``parameters`` holds the
    numbers in the formula with the values they have if you don't give others.

    Examples
    --------
    >>> G = known_green_function("string")
    >>> G.equation, G.conditions
    ("-u'' = f", 'u = 0 at both ends')
    >>> G(0.25, 0.5), G(0.25, 0.5, L=2)
    (Num('0.125'), Num('0.1875'))
    """

    def __init__(self, name, equation, where, conditions, formula, function, dimension, parameters):
        self.name, self.equation, self.where, self.conditions, self.formula = name, equation, where, conditions, formula
        self._function, self.dimension, self.parameters = function, dimension, {k: Num(v) for k, v in parameters.items()}
        self.has_time = equation.startswith("u_t")

    def __repr__(self):
        return f"<{self.name}: {self.equation} for {self.where}, {self.conditions}: G = {self.formula}>"

    def _point(self, x):
        if self.dimension == 1:
            return Num(x)
        x = tuple(map(Num, x)) if isinstance(x, (tuple, list, Vector)) else ()
        if len(x) != self.dimension:
            raise ValueError(f"a point needs {self.dimension} numbers here")
        return x

    def __call__(self, x, s, t=None, **parameters):
        if self.has_time and t is None:
            raise TypeError("this one needs the time too: G(x, s, t)")
        if not self.has_time and t is not None:
            raise TypeError("this one has no time")
        wrong = parameters.keys() - self.parameters.keys()
        if wrong:
            raise TypeError(f"{self.name!r} has no {sorted(wrong)[0]}. It has {', '.join(self.parameters) or 'no parameters'}")
        given = {**self.parameters, **{k: Num(v) for k, v in parameters.items()}}
        x, s = self._point(x), self._point(s)
        v = Num(self._function(x, s, *(() if t is None else (Num(t),)), **given))
        return _round_to(v, max(abs(v), Num("1e-300")), 15)


def known_green_functions(word=None):
    """A table of Green's functions.

    Parameters
    ----------
    word : str, optional
        Only those with this word in their name, equation or region.

    Returns
    -------
    list of KnownGreenFunction
        The entries, which can be called and print with their equation, region, conditions and formula.

    See Also
    --------
    known_green_function : One of them, by its name.
    green_function, method_of_images : Work out others.
    fundamental_solution : Without conditions, as a distribution.

    Notes
    -----
    In all of them the operator on the left side turns G into a spike at s, and for the heat and wave equations into one at the time 0.

    Examples
    --------
    >>> for G in known_green_functions("beam"):
    ...     print(G.name, "|", G.conditions)
    beam on two supports | u = u'' = 0 at both ends
    beam with a free end | u = u' = 0 at 0, u'' = u''' = 0 at L
    >>> len(known_green_functions())
    30
    """
    out = [KnownGreenFunction(*row) for row in _TABLE]
    if word is None:
        return out
    if not isinstance(word, str):
        raise TypeError("word must be a text")
    return [G for G in out if any(word.lower() in text.lower() for text in (G.name, G.equation, G.where))]


def known_green_function(name):
    """One entry of the table of Green's functions.

    Parameters
    ----------
    name : str
        Its name in the table, such as "heat line".

    Returns
    -------
    KnownGreenFunction
        The entry. Call it with x and s, with the time for the heat and wave equations, and with other values for its parameters.

    Raises
    ------
    ValueError
        If there is no such name.

    See Also
    --------
    known_green_functions : All of them.

    Examples
    --------
    >>> G = known_green_function("heat line")
    >>> G
    <heat line: u_t - k*u_xx = f for all x, bounded: G = exp(-(x - s)**2/(4*k*t))/sqrt(4*pi()*k*t) for t > 0, or else 0>
    >>> G(0, 0, 1, k=0.25) == round(1/sqrt(pi()), 15)
    True
    """
    for row in _TABLE:
        if row[0] == name:
            return KnownGreenFunction(*row)
    near = [row[0] for row in _TABLE if isinstance(name, str) and name.lower() in row[0]]
    raise ValueError(f"there is no {name!r} in the table" + (f". Did you mean {', '.join(map(repr, near))}?" if near else ". See known_green_functions()"))
