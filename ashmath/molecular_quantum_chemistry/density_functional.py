"""Kohn and Sham's method: orbitals in a field that also has the correlation of the electrons, by a functional of the density."""

from array import array
from functools import lru_cache

from ..core import float_functions as floats
from ..core.functions import asinh, atan, exp, ln, pi, sqrt
from ..core.num import Num
from ..stochastic_processes.chances import _count_of
from . import integrals
from .grids import _SPHERES, molecular_grid
from .hartree_fock import MeanField, _shown

__all__ = ["KohnSham"]

THIRD = Num(1) / 3
LEAST = 1e-11                                                                  # densities below this don't count


# ----- the functionals: energy for each volume, from the densities a, b of the two spins and the products of their slopes -----

def _slater(a, b):
    """Exchange of a gas with the same density everywhere (Dirac, 1930)."""
    return -Num(3) / 4 * (6 / pi()) ** THIRD * (a ** (4 * THIRD) + b ** (4 * THIRD))


def _wigner(a, b):
    """(the distance of electrons rs, how much more of one spin there is)"""
    return (3 / (4 * pi() * (a + b))) ** THIRD, (a - b) / (a + b)


def _between(z):
    return ((1 + z) ** (4 * THIRD) + (1 - z) ** (4 * THIRD) - 2) / (2 ** (4 * THIRD) - 2)


def _vosko(x, A, x0, b, c):
    """The fit of Vosko, Wilk and Nusair (1980) to the correlation of a gas, x = sqrt(rs)."""
    A, x0, b, c = Num(A), Num(x0), Num(b), Num(c)
    Q, X = sqrt(4 * c - b * b), x * x + b * x + c
    X0, t = x0 * x0 + b * x0 + c, atan(Q / (2 * x + b))
    return A * (ln(x * x / X) + 2 * b / Q * t - b * x0 / X0 * (ln((x - x0) ** 2 / X) + 2 * (b + 2 * x0) / Q * t))


def _vwn5(a, b):
    rs, z = _wigner(a, b)
    x = sqrt(rs)
    flat = _vosko(x, "0.0310907", "-0.10498", "3.72744", "12.9352")
    full = _vosko(x, "0.01554535", "-0.325", "7.06042", "18.0578")
    stiff = _vosko(x, -1 / (6 * pi() ** 2), "-0.0047584", "1.13107", "13.0045")
    f = _between(z)
    return (a + b) * (flat + stiff * f * (1 - z ** 4) * 9 * (2 ** THIRD - 1) / 4 + (full - flat) * f * z ** 4)


def _vwn_rpa(a, b):
    rs, z = _wigner(a, b)
    x = sqrt(rs)
    flat = _vosko(x, "0.0310907", "-0.409286", "13.072", "42.7198")
    full = _vosko(x, "0.01554535", "-0.743294", "20.1231", "101.578")
    return (a + b) * (flat + (full - flat) * _between(z))


def _perdew_wang(rs, z):
    """Correlation for each electron (Perdew and Wang, 1992)."""
    def G(A, a1, b1, b2, b3, b4):
        A, x = Num(A), sqrt(rs)
        return -2 * A * (1 + Num(a1) * rs) * ln(1 + 1 / (2 * A * (Num(b1) * x + Num(b2) * rs + Num(b3) * rs * x + Num(b4) * rs ** 2)))
    flat = G("0.0310907", "0.2137", "7.5957", "3.5876", "1.6382", "0.49294")
    full = G("0.01554535", "0.20548", "14.1189", "6.1977", "3.3662", "0.62517")
    stiff = -G("0.0168869", "0.11125", "10.357", "3.6231", "0.88026", "0.49671")
    f = _between(z)
    return flat + stiff * f * (1 - z ** 4) * 9 * (2 ** THIRD - 1) / 4 + (full - flat) * f * z ** 4


def _becke(a, b, aa, ab, bb):
    """Becke's exchange (1988)."""
    def one(r, s):
        x = sqrt(s) / r ** (4 * THIRD)
        return -Num("0.0042") * r ** (4 * THIRD) * x * x / (1 + 6 * Num("0.0042") * x * asinh(x))
    return _slater(a, b) + one(a, aa) + one(b, bb)


def _lee_yang_parr(a, b, aa, ab, bb):
    """Correlation by Lee, Yang and Parr (1988), without second slopes (Miehlich and others, 1989)."""
    A, B, c, d = Num("0.04918"), Num("0.132"), Num("0.2533"), Num("0.349")
    r, s = a + b, aa + 2 * ab + bb
    t = r ** -THIRD
    w = exp(-c * t) / (1 + d * t) * r ** (-11 * THIRD)
    k = c * t + d * t / (1 + d * t)
    motion = 2 ** (11 * THIRD) * Num(3) / 10 * (3 * pi() ** 2) ** (2 * THIRD) * (a ** (8 * THIRD) + b ** (8 * THIRD))
    inner = a * b * (motion + (47 - 7 * k) / 18 * s - (45 - k) / 18 * (aa + bb) - (k - 11) / 9 * (a * aa + b * bb) / r)
    rest = -2 * THIRD * r * r * s + (2 * THIRD * r * r - a * a) * bb + (2 * THIRD * r * r - b * b) * aa
    return -4 * A * a * b / (r * (1 + d * t)) - A * B * w * (inner + rest)


_BETA, _GAMMA = Num("0.06672455060314922"), (1 - ln(2)) / pi() ** 2


def _pbe_exchange(a, b, aa, ab, bb):
    """Exchange by Perdew, Burke and Ernzerhof (1996)."""
    def one(r, s):
        k, m = Num("0.804"), _BETA * pi() ** 2 / 3
        s2 = s / (4 * (6 * pi() ** 2) ** (2 * THIRD) * r ** (8 * THIRD))
        return -Num(3) / 4 * (6 / pi()) ** THIRD * r ** (4 * THIRD) * (1 + k - k / (1 + m / k * s2))
    return one(a, aa) + one(b, bb)


def _pbe_correlation(a, b, aa, ab, bb):
    rs, z = _wigner(a, b)
    r, s = a + b, aa + 2 * ab + bb
    e = _perdew_wang(rs, z)
    p = ((1 + z) ** (2 * THIRD) + (1 - z) ** (2 * THIRD)) / 2
    t2 = s * pi() / (16 * p * p * (3 * pi() ** 2) ** THIRD * r ** (7 * THIRD))
    A = _BETA / _GAMMA / (exp(-e / (_GAMMA * p ** 3)) - 1)
    return r * (e + _GAMMA * p ** 3 * ln(1 + _BETA / _GAMMA * t2 * (1 + A * t2) / (1 + A * t2 + (A * t2) ** 2)))


def _sum(*parts):
    """A functional from (factor, functional) pairs. Those of the density alone take two numbers."""
    def f(a, b, aa, ab, bb):
        return sum(factor * (part(a, b) if part in _LOCAL else part(a, b, aa, ab, bb)) for factor, part in parts)
    return f


_LOCAL = (_slater, _vwn5, _vwn_rpa)
# name: (functional, does it need slopes?, how much of the exact exchange is mixed in)
_KNOWN = {"LDA": (lambda a, b: _slater(a, b) + _vwn5(a, b), False, 0.0),
          "BLYP": (_sum((1, _becke), (1, _lee_yang_parr)), True, 0.0),
          "PBE": (_sum((1, _pbe_exchange), (1, _pbe_correlation)), True, 0.0),
          "B3LYP": (_sum((Num("0.08"), _slater), (Num("0.72"), _becke), (Num("0.81"), _lee_yang_parr), (Num("0.19"), _vwn_rpa)), True, 0.2),
          "PBE0": (_sum((Num("0.75"), _pbe_exchange), (1, _pbe_correlation)), True, 0.25)}


# The slope of each step by what goes into it, as (sign, steps to multiply). The names: x is the input, y the answer.
_SLOPES = {"exp": lambda new, x, y: y, "ln": lambda new, x, y: new("div", new(1.0), x), "sqrt": lambda new, x, y: new("div", new(0.5), y),
           "neg": lambda new, x, y: new(-1.0), "atan": lambda new, x, y: new("div", new(1.0), new("add", new(1.0), new("mul", x, x))),
           "asinh": lambda new, x, y: new("div", new(1.0), new("sqrt", new("add", new(1.0), new("mul", x, x)))),
           "sin": lambda new, x, y: new("cos", x), "cos": lambda new, x, y: new("neg", new("sin", x)),
           "tanh": lambda new, x, y: new("sub", new(1.0), new("mul", y, y)), "sinh": lambda new, x, y: new("cosh", x), "cosh": lambda new, x, y: new("sinh", x),
           "erf": lambda new, x, y: new("mul", new(2 / floats.sqrt(floats.pi)), new("exp", new("neg", new("mul", x, x))))}


def _backwards(steps, end, n):
    """Steps that also give the slopes by all n inputs, and which ones those are: from the answer back to the inputs, which is much shorter than one formula for each."""
    steps, moving = list(steps), []
    for kind, a, b, _ in steps:
        moving.append(kind == "var" or kind != "c" and (moving[a] or b is not None and moving[b]))

    def new(kind, a=None, b=None):
        steps.append(("c", None, None, complex(kind)) if isinstance(kind, float) else (kind, a, b, None))
        return len(steps) - 1
    parts, out = {end: new(1.0)}, [None] * n

    def add(place, value):
        if moving[place]:
            parts[place] = value if place not in parts else new("add", parts[place], value)
    for k in range(end, -1, -1):
        if k not in parts or not moving[k]:
            continue
        (kind, a, b, extra), here = steps[k], parts[k]
        if kind == "var":
            out[a] = here if out[a] is None else new("add", out[a], here)
        elif kind in ("add", "sub"):
            add(a, here)
            add(b, here if kind == "add" else new("neg", here))
        elif kind == "mul":
            add(a, new("mul", here, b))
            add(b, new("mul", here, a))
        elif kind == "div":
            add(a, new("div", here, b))
            add(b, new("neg", new("mul", here, new("div", k, b))) if moving[b] else None)
        elif kind == "power" and not moving[b]:
            add(a, new("mul", here, new("mul", b, new("power", a, new("sub", b, new(1.0))))))
        elif kind in _SLOPES:
            add(a, new("mul", here, _SLOPES[kind](new, a, k)))
        else:
            raise ValueError(f"the functional has {kind.split('_')[0]}, whose slope isn't known here")
    return steps, [new(0.0) if k is None else k for k in out]


def _only(steps, end):
    """The steps that one answer needs."""
    needed, todo = set(), [end]
    while todo:
        k = todo.pop()
        if k not in needed:
            needed.add(k)
            todo += [c for c in steps[k][1:3] if c is not None and steps[k][0] != "var"]
    place, out = {}, []
    for k in sorted(needed):
        kind, a, b, extra = steps[k]
        place[k] = len(out)
        out.append((kind, a, b, extra) if kind == "var" else (kind, a if a is None else place[a], b if b is None else place[b], extra))
    return out, [len(out) - 1]


@lru_cache(maxsize=32)
def _formulas(f, slopes, restricted):
    """The functional and its partial derivatives, ready for whole arrays."""
    from ..parallel_computing.arrays import _steps_of
    if restricted:                                                             # both spins are the same: only the density and the square of its slope
        g = (lambda r, s: f(r / 2, r / 2, s / 4, s / 4, s / 4)) if slopes else (lambda r: f(r / 2, r / 2))
        n = 2 if slopes else 1
    else:
        g, n = f, 5 if slopes else 2
    steps, (end,) = _steps_of(g, n)
    more, ends = _backwards(steps, end, n)
    return [_only(more, k) for k in [end] + ends]


@lru_cache(maxsize=None)
def _simple(name):
    from ..parallel_computing.arrays import _steps_of
    f, n = {"times": (lambda x, y: x * y, 2), "dot": (lambda a, b, c, x, y, z: a * x + b * y + c * z, 6), "twice": (lambda w, v, x: 2 * w * v * x, 3),
            "both": (lambda w, v, x, u, y: w * (2 * v * x + u * y), 5)}[name]
    return _steps_of(f, n)


def _do(name, *columns):
    from ..quantum_mechanics.many import _apply
    return _apply(_simple(name), list(columns))


def _at_least(data, low):
    return array("d", [x if x > low else low for x in array("d", data)]).tobytes()


class KohnSham(MeanField):
    """A molecule with a density functional: as quick as Hartree-Fock, but with the correlation of the electrons.

    Parameters
    ----------
    molecule : Molecule, str, list or GaussianBasis
        The atoms with their places in angstrom, or a name that `Molecule` knows.
    functional : str or callable, optional
        "LDA" only looks at the density, "PBE" and "BLYP" also at its slope, and "B3LYP" and "PBE0" mix in some exact exchange. Or your own: a function of the densities of
        the two spins that gives the energy for each volume, in atomic units, or of five numbers, with the products of the slopes up-up, up-down and down-down.
    basis, charge, multiplicity, unrestricted, start : optional
        As for `MolecularHartreeFock`.
    grid : (int, int), optional
        How many distances from each atom and how many directions (50, 110, 194 or 302).
    exchange : number, optional
        How much of the exact exchange is mixed in, for your own functional.

    Raises
    ------
    ValueError
        If the functional isn't known or not one formula, or the grid doesn't exist.
    ArithmeticError
        If the orbitals don't settle down.

    See Also
    --------
    MolecularHartreeFock : Without correlation.
    ConfigurationInteraction : Correlation without guesses, for small molecules.

    Notes
    -----
    The energy of electrons depends only on their density (Hohenberg and Kohn, 1964), but nobody knows the exact formula. In LDA each place has the energy of a gas with this
    density, which binds too strongly. PBE and BLYP are much better, and B3LYP is the usual choice for molecules. None of them has the weak attraction between
    molecules that don't share electrons. The integrals use points, with an error of about 1e-5 hartrees. Energies of orbitals are not those to take electrons out: compare the
    energies of the molecule and the ion instead. Formulas give the slopes of the functional exactly. Without the C++ core this is slow, so give a smaller grid such as (30, 110).

    Examples
    --------
    >>> water = KohnSham("water", "B3LYP", "6-31G*")
    >>> round(water.energy, 4), round(water.gap(), 3)
    (-76.4088, 0.357)
    >>> slater = KohnSham("water", lambda a, b: -Num(3)/4*(6/pi())**(Num(1)/3)*(a**(Num(4)/3) + b**(Num(4)/3)))       # only exchange
    >>> round(slater.energy, 3)
    -74.06
    """

    _word = "Kohn-Sham"

    def __init__(self, molecule, functional="B3LYP", basis="STO-3G", charge=0, multiplicity=None, unrestricted=None, grid=(75, 302), exchange=0, start=None):
        if isinstance(functional, str):
            names = {n.lower(): n for n in _KNOWN}
            if functional.lower() not in names:
                raise ValueError(f"the functional {functional!r} isn't known. These are: {', '.join(_KNOWN)}")
            self.functional = names[functional.lower()]
            self._f, self._with_slopes, self._exchange = _KNOWN[self.functional]
        else:
            from ..core.expressions import _arity
            self.functional, self._f = functional, functional
            n = _arity(functional)
            if n not in (2, 5):
                raise ValueError("the functional must take 2 numbers, the densities of both spins, or 5, with the products of their slopes")
            self._with_slopes, self._exchange = n == 5, float(exchange)
        radial, angular = grid
        if angular not in _SPHERES:
            raise ValueError(f"the number of directions must be one of {', '.join(map(str, _SPHERES))}")
        self.grid, self._exchange_given = (_count_of(radial, "the number of distances", 5), angular), exchange
        super().__init__(molecule, basis, charge, multiplicity, unrestricted, start)

    def _options(self):
        return {**super()._options(), "functional": self.functional, "grid": self.grid, "exchange": self._exchange_given}

    @staticmethod
    def functionals():
        """The names of the functionals that are built in."""
        return list(_KNOWN)

    def _prepare(self):
        self._points, self._weights = molecular_grid(self.basis._places, self.basis._charges, *self.grid)

    def _on_grid(self, D):
        """(energy, [for each spin the parts v, vx, vy, vz of the potential, times the weights])"""
        from ..quantum_mechanics.many import _apply, _sum_of
        slopes, w, restricted = self._with_slopes, self._weights, len(D) == 1
        found = integrals.density_at(self.basis._shells, self._points, D, slopes)
        self._seen = (2 if restricted else 1) * sum(_sum_of(_do("times", w, x[0])) for x in found)
        if restricted:
            twice = array("d", [2.0]) * (len(w) // 8)
            n = [_do("times", x, twice.tobytes()) for x in found[0]]
            inputs, gradients = [n[0]], [n[1:]]
            total = array("d", n[0])
        else:
            inputs, gradients = [x[0] for x in found], [x[1:] for x in found]
            total = array("d", [a + b for a, b in zip(*[array("d", x) for x in inputs])])
        if min(total) < LEAST:                                                  # far away there is nothing
            w = array("d", [c if r >= LEAST else 0.0 for c, r in zip(array("d", w), total)]).tobytes()
        inputs = [_at_least(x, LEAST if restricted else 1e-3 * LEAST) for x in inputs]
        if slopes:
            pairs = [(0, 0)] if restricted else [(0, 0), (0, 1), (1, 1)]
            inputs += [_at_least(_do("dot", *gradients[i], *gradients[j]), 1e-40 if i == j else -floats.inf) for i, j in pairs]
        values = [_apply(f, inputs) for f in _formulas(self._f, slopes, restricted)]
        energy, out = _sum_of(_do("times", w, values[0])), []
        for spin in range(len(D)):
            parts = [_do("times", w, values[1 + spin])]
            if slopes and restricted:
                parts += [_do("twice", w, values[2], x) for x in gradients[0]]
            elif slopes:
                own, mixed = values[3 + 2 * spin], values[4]
                parts += [_do("both", w, own, x, mixed, y) for x, y in zip(gradients[spin], gradients[1 - spin])]
            out.append(parts)
        return energy, out

    def _functional(self, D):
        energy, parts = self._on_grid(D)
        return energy, [integrals.potential_matrix(self.basis._shells, self._points, p) for p in parts]

    def _more_slopes(self, out):
        D, atoms = self._D, len(out)
        _, parts = self._on_grid(D)
        for P, part in zip(D, parts):
            found = integrals.grid_slopes(self.basis._shells, self._points, part, P, atoms)
            whole = 2 if len(D) == 1 else 1
            out = [[a + whole * b for a, b in zip(x, y)] for x, y in zip(out, found)]
        # The points move with the atoms, which isn't in this: what is left over for the whole molecule is shared.
        rest = [sum(c) / atoms for c in zip(*out)]
        return [[a - b for a, b in zip(x, rest)] for x in out]

    def exchange_correlation_energy(self):
        """The part of the energy that the functional gives, without the exact exchange, in hartrees."""
        return _shown(self._on_grid(self._D)[0], 9)
