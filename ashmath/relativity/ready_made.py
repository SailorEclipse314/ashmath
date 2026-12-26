"""Ready-made spacetimes: empty ones, black holes, universes, wormholes and a warp drive."""

from ..calculus.derivatives import formula, UnknownFunction
from ..core.expressions import _arity
from ..core.functions import cos, cosh, exp, sin, sinh, sqrt, tanh
from ..core.num import Num
from ..core.vector import _is_function
from ..special.lambert_agm import lambertw
from .spacetime import _geometric, Spacetime

__all__ = ["minkowski_spacetime", "rindler_spacetime", "de_sitter_spacetime", "anti_de_sitter_spacetime",
           "schwarzschild_spacetime", "kruskal_spacetime", "reissner_nordstrom_spacetime",
           "kerr_spacetime", "kerr_newman_spacetime", "schwarzschild_de_sitter_spacetime",
           "btz_spacetime", "taub_nut_spacetime", "vaidya_spacetime", "friedmann_spacetime",
           "kasner_spacetime", "godel_spacetime", "ellis_wormhole_spacetime", "morris_thorne_spacetime",
           "alcubierre_spacetime", "cosmic_string_spacetime", "plane_wave_spacetime",
           "gravitational_wave_spacetime", "weak_field_spacetime", "star_interior_spacetime", "spacetimes"]


# ---------------------------------------------------------------------------
# A constant like the mass can be a name, which stays in the formulas, or a
# number. What has a unit is turned into meters.
# ---------------------------------------------------------------------------

def _build(name, coordinates, f, constants=(), horizons=None):
    """The Spacetime with the matrix f(*coordinates, *constants). Constants are the numbers or names that
    were given. horizons(*constants) lists where they are."""
    coordinates, values, names = coordinates.split(), [], []
    for given in constants:
        if isinstance(given, str) and given.isidentifier():
            if given in coordinates:
                raise ValueError(f"{given} is already the name of a coordinate")
            values.append(given)
            if given not in names:
                names.append(given)
        else:
            values.append(_geometric(given))

    def filled(x):
        known = dict(zip(names, x))
        return [known[v] if isinstance(v, str) else v for v in values]

    def matrix(*x):
        return f(*x[:len(coordinates)], *filled(x[len(coordinates):]))
    matrix._names = coordinates + names
    found = Spacetime(matrix, name)
    if horizons:
        found._horizons = _horizons(horizons, names, filled)
    return found


def _horizons(f, names, filled):
    if not names:
        return [r for r in f(*filled(())) if Num(r).is_real()]
    count, out = len(f(*filled([Num(1)] * len(names)))), []
    for k in range(count):
        g = lambda *x, k=k: f(*filled(x))[k]
        g._names = names
        out.append(formula(g))
    return out


def _choose(coordinates, choices):
    """The right one of {name: value}. Spaces, capitals and dashes don't matter."""
    plain = lambda text: str(text).lower().replace("-", " ").replace("_", " ")
    for name, value in choices.items():
        if plain(name) == plain(coordinates):
            return value
    raise ValueError("the coordinates must be " + ", ".join(f'"{name}"' for name in choices))


def _ball(r, theta):
    """The angles' part of a diagonal metric."""
    return [r**2, r**2 * sin(theta)**2]


def _with_corner(diagonal, i, j, value):
    """The matrix with this diagonal, and value at [i, j] and [j, i]."""
    n = len(diagonal)
    rows = [[diagonal[a] if a == b else Num(0) for b in range(n)] for a in range(n)]
    rows[i][j] = rows[j][i] = value
    return rows


def _user_function(f, name, variables, what):
    """A function that someone gave, or an UnknownFunction in its place."""
    if f is None:
        return UnknownFunction(name, variables)
    count = len(variables.split(","))
    if not (_is_function(f) or isinstance(f, UnknownFunction)):
        raise TypeError(f"{what} must be a function of {variables}")
    taken = len(f._names) if isinstance(f, UnknownFunction) else _arity(f)
    if taken != count:
        raise ValueError(f"{what} must be a function of {variables}, so of {count} variable"
                         f"{'s' if count > 1 else ''}")
    return f


# ---------------------------------------------------------------------------
# Flat and equally curved ones
# ---------------------------------------------------------------------------


def minkowski_spacetime(coordinates="cartesian"):
    """The flat spacetime of special relativity.

    Parameters
    ----------
    coordinates : {"cartesian", "spherical", "cylindrical", "light cone"}, optional
        Which coordinates.

    Returns
    -------
    Spacetime
        The spacetime, with t, x, y, z, or t, r, theta, phi, or t, r, phi, z. Light-cone coordinates are
        u = t - x, v = t + x, y and z.

    Raises
    ------
    ValueError
        If coordinates isn't one of the choices.

    See Also
    --------
    FourVector, lorentz_boost : Special relativity.
    rindler_spacetime : The same for someone who speeds up.

    Examples
    --------
    >>> minkowski_spacetime()
    <Minkowski spacetime: ds**2 = -dt**2 + dx**2 + dy**2 + dz**2>
    >>> minkowski_spacetime("spherical").riemann().is_zero()
    True
    """
    names, f = _choose(coordinates, {
        "cartesian": ("t x y z", lambda t, x, y, z: [-1, 1, 1, 1]),
        "spherical": ("t r theta phi", lambda t, r, theta, phi: [-1, 1, *_ball(r, theta)]),
        "cylindrical": ("t r phi z", lambda t, r, phi, z: [-1, 1, r**2, 1]),
        "light cone": ("u v y z", lambda u, v, y, z: _with_corner([0, 0, 1, 1], 0, 1, Num(-1) / 2))})
    return _build("Minkowski spacetime", names, f)


def rindler_spacetime(g="g"):
    """Flat spacetime as someone sees it who always speeds up as hard.

    Parameters
    ----------
    g : str, number or Quantity, optional
        The acceleration that they feel at x = 0. A name keeps it as a constant.

    Returns
    -------
    Spacetime
        The spacetime, with t, x, y, z. Clocks further ahead go faster, and there is a horizon at x = -1/g.

    Raises
    ------
    ValueError
        If the constant has the name of a coordinate.

    See Also
    --------
    RelativisticRocket : The same as seen from outside.
    minkowski_spacetime : Without the acceleration.

    Examples
    --------
    >>> rindler_spacetime()
    <Rindler spacetime: ds**2 = -(x*g + 1)**2*dt**2 + dx**2 + dy**2 + dz**2>
    >>> rindler_spacetime().riemann().is_zero()
    True
    """
    return _build("Rindler spacetime", "t x y z", lambda t, x, y, z, g: [-(1 + g * x)**2, 1, 1, 1], [g])


def de_sitter_spacetime(L="L", coordinates="static"):
    """Empty spacetime with a positive cosmological constant: a universe that expands ever faster.

    Parameters
    ----------
    L : str, number or Quantity, optional
        The distance to the horizon. The cosmological constant is 3/L**2.
    coordinates : {"static", "flat", "closed"}, optional
        Which coordinates.

    Returns
    -------
    Spacetime
        The spacetime. "static" has t, r, theta, phi with the horizon at r = L, "flat" has t, x, y, z with
        flat space that grows like exp(t/L), and "closed" has t, psi, theta, phi and covers all of it.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate, or coordinates isn't one of the choices.

    See Also
    --------
    anti_de_sitter_spacetime : With a negative constant.
    friedmann_spacetime : Universes with matter.

    Examples
    --------
    >>> S = de_sitter_spacetime()
    >>> S.scalar_curvature()
    lambda t, r, theta, phi, L: 12/L**2
    >>> S.is_vacuum(lambda t, r, theta, phi, L: 3/L**2)
    True
    >>> de_sitter_spacetime(1, "flat")
    <de Sitter spacetime: ds**2 = -dt**2 + exp(2*t)*dx**2 + exp(2*t)*dy**2 + exp(2*t)*dz**2>
    """
    def static(t, r, theta, phi, L):
        f = 1 - r**2 / L**2
        return [-f, 1 / f, *_ball(r, theta)]

    def closed(t, psi, theta, phi, L):
        size = L**2 * cosh(t / L)**2
        return [-1, size, size * sin(psi)**2, size * sin(psi)**2 * sin(theta)**2]
    names, f, horizons = _choose(coordinates, {
        "static": ("t r theta phi", static, lambda L: [L]),
        "flat": ("t x y z", lambda t, x, y, z, L: [-1] + [exp(2 * t / L)] * 3, None),
        "closed": ("t psi theta phi", closed, None)})
    return _build("de Sitter spacetime", names, f, [L], horizons)


def anti_de_sitter_spacetime(L="L", coordinates="static"):
    """Empty spacetime with a negative cosmological constant.

    Parameters
    ----------
    L : str, number or Quantity, optional
        How large its curvature is. The cosmological constant is -3/L**2.
    coordinates : {"static", "global", "poincare"}, optional
        Which coordinates.

    Returns
    -------
    Spacetime
        The spacetime. "static" has t, r, theta, phi, "global" has t, rho, theta, phi with r = L*sinh(rho), and
        "poincare" has t, x, y, z for z above 0, with the boundary at z = 0.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate, or coordinates isn't one of the choices.

    See Also
    --------
    de_sitter_spacetime : With a positive constant.
    btz_spacetime : A black hole in it, with one dimension less.

    Examples
    --------
    >>> anti_de_sitter_spacetime().is_vacuum(lambda t, r, theta, phi, L: -3/L**2)
    True
    >>> anti_de_sitter_spacetime(1, "poincare").scalar_curvature()
    lambda t, x, y, z: -12
    """
    def static(t, r, theta, phi, L):
        f = 1 + r**2 / L**2
        return [-f, 1 / f, *_ball(r, theta)]

    def everywhere(t, rho, theta, phi, L):
        return [-L**2 * cosh(rho)**2, L**2, *_ball(L * sinh(rho), theta)]
    names, f = _choose(coordinates, {
        "static": ("t r theta phi", static), "global": ("t rho theta phi", everywhere),
        "poincare": ("t x y z", lambda t, x, y, z, L: [-L**2 / z**2] + [L**2 / z**2] * 3)})
    return _build("Anti-de Sitter spacetime", names, f, [L])


# ---------------------------------------------------------------------------
# Black holes
# ---------------------------------------------------------------------------


def schwarzschild_spacetime(M="M", coordinates="schwarzschild"):
    """The spacetime around a ball or a black hole that doesn't spin.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.
    coordinates : {"schwarzschild", "eddington-finkelstein", "outgoing", "painleve-gullstrand", "isotropic", "kruskal"}, optional
        Which coordinates.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi. Eddington-Finkelstein coordinates have v in place of t, or u for
        "outgoing".

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate, or coordinates isn't one of the choices.

    See Also
    --------
    kruskal_spacetime : Also what is behind the horizon.
    kerr_spacetime : If it spins.
    BlackHole : Its size, light and temperature, with units.

    Notes
    -----
    In the usual coordinates the metric is infinite at the horizon r = 2M, although nothing special happens
    there. "eddington-finkelstein" and "painleve-gullstrand" go through it on the way in, and "outgoing" on
    the way out. The time in "painleve-gullstrand" is that of someone who falls from far away.

    Examples
    --------
    >>> hole = schwarzschild_spacetime()
    >>> hole
    <Schwarzschild spacetime: ds**2 = -(r - 2*M)/r*dt**2 + r/(r - 2*M)*dr**2 + r**2*dtheta**2 + r**2*sin(theta)**2*dphi**2>
    >>> hole.is_vacuum(), hole.horizons
    (True, [lambda M: 2*M])
    >>> hole.geodesic_equations()["t"]
    lambda t, r, theta, phi, dt, dr, dtheta, dphi, M: -2*dt*dr*M/(r*(r - 2*M))

    Something that falls from r = 10 to the horizon, with M = 1. In these coordinates it goes through:

    >>> falling = schwarzschild_spacetime(1, "painleve-gullstrand")
    >>> fall = falling.free_fall([0, 10, pi()/2, 0], stop=lambda t, r, theta, phi: r - 2)
    >>> fall.end
    Num('33.7008698518923')
    """
    def usual(t, r, theta, phi, M):
        return [-(1 - 2 * M / r), 1 / (1 - 2 * M / r), *_ball(r, theta)]

    def null(way):
        return lambda v, r, theta, phi, M: _with_corner([-(1 - 2 * M / r), 0, *_ball(r, theta)], 0, 1, Num(way))

    def rain(t, r, theta, phi, M):
        return _with_corner([-(1 - 2 * M / r), 1, *_ball(r, theta)], 0, 1, sqrt(2 * M / r))

    def isotropic(t, r, theta, phi, M):
        near = M / (2 * r)
        return [-((1 - near) / (1 + near))**2, (1 + near)**4, *[(1 + near)**4 * c for c in _ball(r, theta)]]
    if _choose(coordinates, {"schwarzschild": 0, "eddington-finkelstein": 0, "outgoing": 0,
                             "painleve-gullstrand": 0, "isotropic": 0, "kruskal": 1}):
        return kruskal_spacetime(M)
    at = lambda M: [2 * M]
    names, f, horizons = _choose(coordinates, {
        "schwarzschild": ("t r theta phi", usual, at), "eddington-finkelstein": ("v r theta phi", null(1), at),
        "outgoing": ("u r theta phi", null(-1), at), "painleve-gullstrand": ("t r theta phi", rain, at),
        "isotropic": ("t r theta phi", isotropic, lambda M: [M / 2])})
    return _build("Schwarzschild spacetime", names, f, [M], horizons)


def kruskal_spacetime(M="M"):
    """All of the Schwarzschild spacetime, on both sides of the horizon.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.

    Returns
    -------
    Spacetime
        The spacetime, with T, X, theta, phi.

    Raises
    ------
    ValueError
        If the constant has the name of a coordinate.

    See Also
    --------
    schwarzschild_spacetime : The part outside, in the usual coordinates.
    lambertw : r comes from it.

    Notes
    -----
    r is 2*M*(1 + lambertw((X**2 - T**2)/e)), so that (r/(2M) - 1)*exp(r/(2M)) = X**2 - T**2. Light that goes
    straight in or out moves along lines with 45 degrees.

    The horizons are at T = X and T = -X. Our side is X > abs(T), the black hole is T > abs(X), the white hole
    T < -abs(X), and a second outside is at X < -abs(T). The singularities are at T**2 - X**2 = 1.

    Examples
    --------
    >>> S = kruskal_spacetime()
    >>> S.is_vacuum()
    True

    Light that falls in from outside. It goes along T + X = 1, straight through the horizon at T = X:

    >>> ray = kruskal_spacetime(1).light_ray([0, 1, pi()/2, 0], [-1, 0, 0])
    >>> T, X = ray(1)[0], ray(1)[1]
    >>> T > X, f"{T + X:.6}"
    (True, '1')
    """
    def f(T, X, theta, phi, M):
        w = lambertw((X**2 - T**2) / exp(1))                   # r is 2*M*(1 + w)
        size = 16 * M**2 * exp(-1 - w) / (1 + w)
        return [-size, size, *_ball(2 * M * (1 + w), theta)]
    return _build("Kruskal spacetime", "T X theta phi", f, [M])


def reissner_nordstrom_spacetime(M="M", Q="Q", coordinates="schwarzschild"):
    """The spacetime of a black hole with an electric charge.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.
    Q : str, number or Quantity, optional
        The charge, as a length. to_geometric turns coulombs into one.
    coordinates : {"schwarzschild", "eddington-finkelstein"}, optional
        Which coordinates.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi, or v in place of t.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate, or coordinates isn't one of the choices.

    See Also
    --------
    electromagnetic_energy_momentum : Its electric field has the energy that it needs.
    kerr_newman_spacetime : If it also spins.

    Examples
    --------
    >>> hole = reissner_nordstrom_spacetime()
    >>> hole.energy_density()
    lambda t, r, theta, phi, M, Q: Q**2/(8*pi()*r**4)
    >>> reissner_nordstrom_spacetime(5, 4).horizons
    [Num('8'), Num('2')]
    """
    def usual(t, r, theta, phi, M, Q):
        f = 1 - 2 * M / r + Q**2 / r**2
        return [-f, 1 / f, *_ball(r, theta)]

    def null(v, r, theta, phi, M, Q):
        return _with_corner([-(1 - 2 * M / r + Q**2 / r**2), 0, *_ball(r, theta)], 0, 1, Num(1))
    names, f = _choose(coordinates, {"schwarzschild": ("t r theta phi", usual),
                                     "eddington-finkelstein": ("v r theta phi", null)})
    return _build("Reissner-Nordstrom spacetime", names, f, [M, Q],
                  lambda M, Q: [M + sqrt(M**2 - Q**2), M - sqrt(M**2 - Q**2)])


def kerr_spacetime(M="M", a="a", coordinates="boyer-lindquist"):
    """The spacetime of a black hole that spins.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.
    a : str, number or Quantity, optional
        The angular momentum divided by the mass, as a length. For a black hole it is at most M.
    coordinates : {"boyer-lindquist", "ingoing"}, optional
        Which coordinates.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi, or v, r, theta, phi for "ingoing", which goes through the horizon.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate, or coordinates isn't one of the choices.

    See Also
    --------
    kerr_newman_spacetime : With a charge too.
    BlackHole : Its orbits and shadow, with units.

    Notes
    -----
    The horizons are at r = M + sqrt(M**2 - a**2) and M - sqrt(M**2 - a**2). Outside of the first one, up to
    r = M + sqrt(M**2 - a**2*cos(theta)**2), is the ergosphere, where everything must turn with the hole.

    Examples
    --------
    >>> hole = kerr_spacetime()
    >>> hole.is_vacuum()
    True
    >>> hole["t", "phi"]
    lambda t, r, theta, phi, M, a: -2*r*M*a*sin(theta)**2/(r**2 + a**2*cos(theta)**2)
    >>> kerr_spacetime(5, 3).horizons
    [Num('9'), Num('1')]
    >>> kerr_spacetime(1, "0.9").petrov_type([0, 5, 1, 0])
    'D'
    """
    names, f = _spinning(coordinates)
    return _build("Kerr spacetime", names, lambda t, r, theta, phi, M, a: f(t, r, theta, phi, M, a, Num(0)), [M, a],
                  lambda M, a: [M + sqrt(M**2 - a**2), M - sqrt(M**2 - a**2)])


def kerr_newman_spacetime(M="M", a="a", Q="Q", coordinates="boyer-lindquist"):
    """The spacetime of a black hole that spins and has a charge.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.
    a : str, number or Quantity, optional
        The angular momentum divided by the mass, as a length.
    Q : str, number or Quantity, optional
        The charge, as a length.
    coordinates : {"boyer-lindquist", "ingoing"}, optional
        Which coordinates.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi, or v, r, theta, phi for "ingoing", which goes through the horizon.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate, or coordinates isn't one of the choices.

    See Also
    --------
    kerr_spacetime, reissner_nordstrom_spacetime : Without one of the two.
    BlackHole : With units.

    Examples
    --------
    >>> hole = kerr_newman_spacetime()
    >>> hole.scalar_curvature()
    lambda t, r, theta, phi, M, a, Q: 0
    >>> kerr_newman_spacetime(7, 2, 3).horizons
    [Num('13'), Num('1')]
    """
    names, f = _spinning(coordinates)
    return _build("Kerr-Newman spacetime", names, f, [M, a, Q], lambda M, a, Q: [
        M + sqrt(M**2 - a**2 - Q**2), M - sqrt(M**2 - a**2 - Q**2)])



def _spinning(coordinates):
    """(coordinates, matrix) of a black hole with a mass, spin and charge."""
    def usual(t, r, theta, phi, M, a, Q):
        size, pull = r**2 + a**2 * cos(theta)**2, 2 * M * r - Q**2
        s = sin(theta)**2
        return _with_corner([-(1 - pull / size), size / (r**2 - pull + a**2), size,
                             (r**2 + a**2 + a**2 * s * pull / size) * s], 0, 3, -a * s * pull / size)

    def ingoing(v, r, theta, phi, M, a, Q):
        size, pull = r**2 + a**2 * cos(theta)**2, 2 * M * r - Q**2
        s = sin(theta)**2
        turn = -a * s * pull / size
        return [[-(1 - pull / size), 1, 0, turn], [1, 0, 0, -a * s], [0, 0, size, 0],
                [turn, -a * s, 0, (r**2 + a**2 + a**2 * s * pull / size) * s]]
    return _choose(coordinates, {"boyer-lindquist": ("t r theta phi", usual),
                                 "ingoing": ("v r theta phi", ingoing)})


def schwarzschild_de_sitter_spacetime(M="M", Lambda="Lambda"):
    """A black hole in a universe with a cosmological constant.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.
    Lambda : str, number or Quantity, optional
        The cosmological constant. Below 0 it is a black hole in anti-de Sitter spacetime.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi. It is also called Kottler's.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate.

    See Also
    --------
    schwarzschild_spacetime, de_sitter_spacetime : Only one of the two.

    Examples
    --------
    >>> S = schwarzschild_de_sitter_spacetime()
    >>> S.is_vacuum("Lambda"), S.is_vacuum()
    (True, False)
    """
    def f(t, r, theta, phi, M, Lambda):
        size = 1 - 2 * M / r - Lambda * r**2 / 3
        return [-size, 1 / size, *_ball(r, theta)]
    return _build("Schwarzschild-de Sitter spacetime", "t r theta phi", f, [M, Lambda])


def btz_spacetime(M="M", J="J", L="L"):
    """A black hole in a world with only two directions in space.

    Parameters
    ----------
    M, J : str or number, optional
        The mass and the angular momentum. In three dimensions the mass is a plain number.
    L : str, number or Quantity, optional
        The size of the anti-de Sitter spacetime that it is in.

    Returns
    -------
    Spacetime
        The spacetime of Banados, Teitelboim and Zanelli, with t, r, phi.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate.

    See Also
    --------
    anti_de_sitter_spacetime : Without the hole, and with one dimension more.

    Examples
    --------
    >>> S = btz_spacetime()
    >>> S.scalar_curvature()
    lambda t, r, phi, M, J, L: -6/L**2
    >>> btz_spacetime(1, 0, 3).horizons
    [Num('3'), Num('0')]
    """
    def f(t, r, phi, M, J, L):
        size = -M + r**2 / L**2 + J**2 / (4 * r**2)
        return _with_corner([M - r**2 / L**2, 1 / size, r**2], 0, 2, -J / 2)

    def horizons(M, J, L):
        root = sqrt(M**2 - J**2 / L**2)
        return [L * sqrt((M + root) / 2), L * sqrt((M - root) / 2)]
    return _build("BTZ spacetime", "t r phi", f, [M, J, L], horizons)


def taub_nut_spacetime(M="M", l="l"):
    """An empty spacetime with a mass and something like a magnetic mass.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.
    l : str, number or Quantity, optional
        The NUT parameter. For 0 this is the Schwarzschild spacetime.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate.

    See Also
    --------
    schwarzschild_spacetime : With l = 0.

    Examples
    --------
    >>> taub_nut_spacetime().is_vacuum()
    True
    >>> taub_nut_spacetime(4, 3).horizons
    [Num('9'), Num('-1')]
    """
    def f(t, r, theta, phi, M, l):
        size = r**2 + l**2
        k = (r**2 - 2 * M * r - l**2) / size
        c = 2 * l * cos(theta)
        return _with_corner([-k, 1 / k, size, size * sin(theta)**2 - k * c**2], 0, 3, -k * c)
    return _build("Taub-NUT spacetime", "t r theta phi", f, [M, l],
                  lambda M, l: [M + sqrt(M**2 + l**2), M - sqrt(M**2 + l**2)])


def vaidya_spacetime(m=None):
    """A black hole that light falls into, so that its mass grows.

    Parameters
    ----------
    m : function, optional
        The mass as a function of v. Without it, it is an UnknownFunction.

    Returns
    -------
    Spacetime
        The spacetime, with v, r, theta, phi. Light that falls straight in keeps its v.

    Raises
    ------
    ValueError
        If m has more than one variable.

    See Also
    --------
    schwarzschild_spacetime : With a mass that stays the same.

    Examples
    --------
    >>> S = vaidya_spacetime()
    >>> S.energy_momentum().nonzero()
    {(0, 0): lambda v, r, theta, phi: derivative(m)(v)/(4*pi()*r**2)}
    >>> vaidya_spacetime(lambda v: v/10).energy_conditions([1, 5, 1, 0])["null"]
    True
    """
    m = _user_function(m, "m", "v", "the mass")
    return _build("Vaidya spacetime", "v r theta phi", lambda v, r, theta, phi: _with_corner(
        [-(1 - 2 * m(v) / r), 0, *_ball(r, theta)], 0, 1, Num(1)))


# ---------------------------------------------------------------------------
# Universes
# ---------------------------------------------------------------------------


def friedmann_spacetime(k="k", a=None):
    """A universe that is the same everywhere, and expands or shrinks.

    Parameters
    ----------
    k : str or number, optional
        How space is curved: 0 for flat space, 1 for a sphere, -1 for hyperbolic space.
    a : function, optional
        The scale factor as a function of t. Without it, it is an UnknownFunction.

    Returns
    -------
    Spacetime
        The spacetime of Friedmann, Lemaitre, Robertson and Walker, with t, r, theta, phi.

    Raises
    ------
    ValueError
        If a has more than one variable, or k is the name of a coordinate.

    See Also
    --------
    Universe : Our universe, with its age and distances.
    perfect_fluid : The matter in it.

    Examples
    --------
    Friedmann's equation, 8*pi/3 times the density:

    >>> U = friedmann_spacetime()
    >>> U.energy_density()
    lambda t, r, theta, phi, k: 0.375*(k + derivative(a)(t)**2)/(pi()*a(t)**2)

    With only radiation, a grows like sqrt(t). Then the pressure is a third of the density, so R is 0:

    >>> friedmann_spacetime(0, sqrt).scalar_curvature()
    lambda t, r, theta, phi: 0
    """
    a = _user_function(a, "a", "t", "the scale factor")
    return _build("Friedmann spacetime", "t r theta phi", lambda t, r, theta, phi, k: [
        -1, a(t)**2 / (1 - k * r**2), *[a(t)**2 * c for c in _ball(r, theta)]], [k])


def kasner_spacetime(p="p", q="q", s="s"):
    """An empty universe that grows differently in each direction.

    Parameters
    ----------
    p, q, s : str or number, optional
        The powers of t for the three directions. The universe is empty if the sum of the three is 1, and
        the sum of their squares too.

    Returns
    -------
    Spacetime
        The spacetime, with t, x, y, z.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate.

    See Also
    --------
    friedmann_spacetime : The same in all directions.

    Examples
    --------
    >>> two = Num(2)/3
    >>> kasner_spacetime(two, two, -two/2).is_vacuum()
    True
    >>> kasner_spacetime(1, 1, 0).is_vacuum()
    False
    """
    return _build("Kasner spacetime", "t x y z", lambda t, x, y, z, p, q, s: [
        -1, t**(2 * p), t**(2 * q), t**(2 * s)], [p, q, s])


def godel_spacetime(omega="omega"):
    """Goedel's universe that turns, where you could travel into your own past.

    Parameters
    ----------
    omega : str, number or Quantity, optional
        How fast it turns.

    Returns
    -------
    Spacetime
        The spacetime, with t, x, y, z.

    Raises
    ------
    ValueError
        If the constant has the name of a coordinate.

    See Also
    --------
    friedmann_spacetime : A universe that doesn't turn.

    Notes
    -----
    The energy density of the example is for someone at a right angle to the slices of equal t. There is none
    here, as those slices have a direction in time themselves.

    Examples
    --------
    It is full of dust, with a cosmological constant of -omega**2:

    >>> godel_spacetime().energy_density(lambda t, x, y, z, omega: -omega**2)
    lambda t, x, y, z, omega: -omega**2/(4*pi())
    """
    def f(t, x, y, z, omega):
        grow = exp(sqrt(Num(2)) * omega * x)
        return _with_corner([-1, 1, -grow**2 / 2, 1], 0, 2, -grow)
    return _build("Goedel spacetime", "t x y z", f, [omega])


# ---------------------------------------------------------------------------
# Wormholes, warp drives and strings
# ---------------------------------------------------------------------------


def ellis_wormhole_spacetime(b="b"):
    """A wormhole that connects two places far apart, by Ellis.

    Parameters
    ----------
    b : str, number or Quantity, optional
        The radius of its throat.

    Returns
    -------
    Spacetime
        The spacetime, with t, l, theta, phi. l goes from far below 0 on one side to far above 0 on the other.

    Raises
    ------
    ValueError
        If the constant has the name of a coordinate.

    See Also
    --------
    morris_thorne_spacetime : Wormholes with other shapes.
    Spacetime.energy_conditions : What they need.

    Examples
    --------
    It needs an energy below 0, which no ordinary matter has:

    >>> hole = ellis_wormhole_spacetime()
    >>> hole.energy_density()
    lambda t, l, theta, phi, b: -b**2/(8*pi()*(l**2 + b**2)**2)
    >>> any(ellis_wormhole_spacetime(1).energy_conditions([0, 0, 1, 0]).values())
    False
    """
    return _build("Ellis wormhole", "t l theta phi", lambda t, l, theta, phi, b: [
        -1, 1, l**2 + b**2, (l**2 + b**2) * sin(theta)**2], [b])


def morris_thorne_spacetime(shape=None, redshift=None):
    """Any wormhole that doesn't change, by Morris and Thorne.

    Parameters
    ----------
    shape : function, optional
        The shape function b(r). The throat is where b(r) = r. Without it, it is an UnknownFunction b.
    redshift : function, optional
        Phi(r), which says how clocks go: g[t, t] is -exp(2*Phi(r)). Without it, it is 0, so that there are
        no tides at rest.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi, for one side of the wormhole.

    Raises
    ------
    ValueError
        If shape or redshift has more than one variable.

    See Also
    --------
    ellis_wormhole_spacetime : The one with b(r) = b**2/r, in better coordinates.

    Examples
    --------
    >>> hole = morris_thorne_spacetime()
    >>> hole.energy_density()
    lambda t, r, theta, phi: derivative(b)(r)/(8*pi()*r**2)
    """
    b = _user_function(shape, "b", "r", "the shape")
    Phi = None if redshift is None else _user_function(redshift, "Phi", "r", "the redshift")
    return _build("Morris-Thorne wormhole", "t r theta phi", lambda t, r, theta, phi: [
        -1 if Phi is None else -exp(2 * Phi(r)), 1 / (1 - b(r) / r), *_ball(r, theta)])


def alcubierre_spacetime(v="v", R="R", sigma="sigma", shape=None):
    """Alcubierre's warp drive: a bubble of flat spacetime that moves as fast as you like.

    Parameters
    ----------
    v : str or number, optional
        How fast the bubble moves along x, in parts of c. It can be more than 1.
    R : str, number or Quantity, optional
        The radius of the bubble.
    sigma : str, number or Quantity, optional
        How thin its wall is: 1/sigma is about its thickness.
    shape : function, optional
        Another shape in place of the one with R and sigma: a function of the distance from the middle that is 1
        in the middle and 0 far away. It can be an UnknownFunction.

    Returns
    -------
    Spacetime
        The spacetime, with t, x, y, z. At the time t the middle is at x = v*t.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate, or shape has more than one variable.

    See Also
    --------
    Spacetime.energy_conditions : It needs energy below 0.

    Notes
    -----
    In the very middle, r = 0, the formulas of the curvature are 0/0. Take a point close to it.

    Examples
    --------
    How much energy the wall needs, at its side:

    >>> bubble = alcubierre_spacetime(v=2, R=1, sigma=4)
    >>> f"{bubble.energy_density()(0, 0, 1, 0):.4}"
    '-0.1594'

    Who sits in the middle doesn't feel anything, and their clock shows the same time as one far away:

    >>> path = bubble.free_fall([0, 0, "1e-9", 0], [2, 0, 0])
    >>> f"{path(3)[0]:.6}, {path(3)[1]:.6}"
    '3, 6'
    """
    if shape is not None:
        shape = _user_function(shape, "f", "r", "the shape")

    def usual(r, R, sigma):
        return (tanh(sigma * (r + R)) - tanh(sigma * (r - R))) / (2 * tanh(sigma * R))

    def f(t, x, y, z, v, *wall):
        r = sqrt((x - v * t)**2 + y**2 + z**2)
        push = v * (usual(r, *wall) if shape is None else shape(r))
        return _with_corner([push**2 - 1, 1, 1, 1], 0, 1, -push)
    return _build("Alcubierre spacetime", "t x y z", f, [v, R, sigma] if shape is None else [v])


def cosmic_string_spacetime(mu="mu"):
    """The spacetime around a long, thin and very heavy string.

    Parameters
    ----------
    mu : str, number or Quantity, optional
        Its mass per length, which is a plain number in geometric units.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, phi, z. It is flat, but a circle around the string is shorter than 2*pi*r.

    Raises
    ------
    ValueError
        If the constant has the name of a coordinate.

    See Also
    --------
    minkowski_spacetime : Without the string.

    Examples
    --------
    >>> S = cosmic_string_spacetime()
    >>> S
    <Cosmic string: ds**2 = -dt**2 + dr**2 + r**2*(4*mu - 1)**2*dphi**2 + dz**2>
    >>> S.riemann().is_zero()
    True
    """
    return _build("Cosmic string", "t r phi z", lambda t, r, phi, z, mu: [
        -1, 1, (1 - 4 * mu)**2 * r**2, 1], [mu])


# ---------------------------------------------------------------------------
# Weak gravity, waves and stars
# ---------------------------------------------------------------------------


def plane_wave_spacetime(H=None):
    """A gravitational wave of any strength, all of whose fronts are planes.

    Parameters
    ----------
    H : function, optional
        The profile as a function of u, x and y. It is empty space if the second derivatives of H by x and y
        add up to 0, like (x**2 - y**2)*sin(u). Without it, it is an UnknownFunction.

    Returns
    -------
    Spacetime
        The spacetime with ds**2 = H*du**2 + 2*du*dv + dx**2 + dy**2 and the coordinates u, v, x, y.

    Raises
    ------
    ValueError
        If H doesn't have three variables.

    See Also
    --------
    gravitational_wave_spacetime : Weak waves, in simpler coordinates.
    CompactBinary : Where waves come from.

    Examples
    --------
    >>> wave = plane_wave_spacetime(lambda u, x, y: (x**2 - y**2)*sin(u))
    >>> wave.is_vacuum(), wave.petrov_type([1, 0, 2, 3])
    (True, 'N')
    """
    H = _user_function(H, "H", "u, x, y", "H")
    return _build("Plane wave", "u v x y", lambda u, v, x, y: _with_corner([H(u, x, y), 0, 1, 1], 0, 1, Num(1)))


def gravitational_wave_spacetime(plus=None, cross=None):
    """A weak gravitational wave that moves along z.

    Parameters
    ----------
    plus, cross : function, optional
        The two polarizations, as functions of t - z. Without both, they are UnknownFunctions. If you give only
        one, the other is 0.

    Returns
    -------
    Spacetime
        The spacetime, with t, x, y, z.

    Raises
    ------
    ValueError
        If plus or cross has more than one variable.

    See Also
    --------
    CompactBinary.waveform : The waves of two black holes.
    plane_wave_spacetime : Waves of any strength.

    Notes
    -----
    It solves Einstein's equations only as far as the square of the wave can be left out.

    Examples
    --------
    >>> wave = gravitational_wave_spacetime(lambda s: 1e-3*sin(s))
    >>> wave[1, 1]
    lambda t, x, y, z: 0.001*(sin(t - z) + 1000)
    """
    if plus is None and cross is None:
        plus, cross = UnknownFunction("h_plus", "s"), UnknownFunction("h_cross", "s")
    given = [None if h is None else _user_function(h, "h", "s", "a polarization") for h in (plus, cross)]

    def f(t, x, y, z):
        p, c = (Num(0) if h is None else h(t - z) for h in given)
        return _with_corner([-1, 1 + p, 1 - p, 1], 1, 2, c)
    return _build("Gravitational wave", "t x y z", f)


def weak_field_spacetime(potential=None):
    """Weak gravity, from Newton's potential.

    Parameters
    ----------
    potential : function, optional
        The potential as a function of x, y, z, divided by c**2. Without it, it is an UnknownFunction Phi.

    Returns
    -------
    Spacetime
        The spacetime, with t, x, y, z.

    Raises
    ------
    ValueError
        If the potential doesn't have three variables.

    See Also
    --------
    schwarzschild_spacetime : The exact one around a ball.

    Notes
    -----
    It is right as far as the square of the potential can be left out.

    Examples
    --------
    Where the potential is weak, the energy density is the one of Newton: the Laplacian divided by 4*pi. For
    a ball of dust with the density 3*k/(2*pi):

    >>> S = weak_field_spacetime(lambda x, y, z: (x**2 + y**2 + z**2)/10**6)
    >>> f"{S.energy_density()(0, 1, 0, 0)*4*pi()*10**6:.4}"
    '6'
    """
    Phi = _user_function(potential, "Phi", "x, y, z", "the potential")
    return _build("Weak gravity", "t x y z", lambda t, x, y, z: [-(1 + 2 * Phi(x, y, z))] + [
        1 - 2 * Phi(x, y, z)] * 3)


def star_interior_spacetime(M="M", R="R"):
    """The inside of a star that has the same density everywhere, by Schwarzschild.

    Parameters
    ----------
    M : str, number or Quantity, optional
        The mass. A name keeps it as a constant, and "10 Msun" is turned into meters.
    R : str, number or Quantity, optional
        The radius of the star. It must be more than 9/4 of M, or the pressure is infinite.

    Returns
    -------
    Spacetime
        The spacetime, with t, r, theta, phi, for r up to R. Outside it goes on as schwarzschild_spacetime.

    Raises
    ------
    ValueError
        If a constant has the name of a coordinate.

    See Also
    --------
    RelativisticStar : Stars of other matter.
    schwarzschild_spacetime : Outside the star.

    Examples
    --------
    >>> star = star_interior_spacetime()
    >>> star.energy_density()
    lambda t, r, theta, phi, M, R: 0.75*M/(pi()*R**3)
    """
    def f(t, r, theta, phi, M, R):
        edge, here = sqrt(1 - 2 * M / R), sqrt(1 - 2 * M * r**2 / R**3)
        return [-(3 * edge - here)**2 / 4, 1 / here**2, *_ball(r, theta)]
    return _build("Inside of a star", "t r theta phi", f, [M, R])


def spacetimes():
    """All ready-made spacetimes.

    Returns
    -------
    dict
        For each name of a function what its spacetime is.

    See Also
    --------
    Spacetime : Your own ones.

    Examples
    --------
    >>> spacetimes()["kerr_spacetime"]
    'The spacetime of a black hole that spins.'
    """
    return {name: globals()[name].__doc__.split("\n")[0] for name in __all__ if name != "spacetimes"}
