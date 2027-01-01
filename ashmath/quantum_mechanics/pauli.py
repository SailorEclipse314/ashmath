"""Pauli's equation: a particle with spin 1/2 in electric and magnetic fields."""

from ..calculus.vector_calculus import partial
from ..core.num import I, Num
from ..core.vector import Vector
from ..functional_analysis.spaces import _tidy
from ..measure_theory.integrating import _real, _rounded
from ..representation_theory.angular_momentum import _twice
from ..stochastic_processes.chances import _count_of, _positive_number

__all__ = ["PauliHamiltonian", "landau_level"]


class PauliHamiltonian:
    """The energy of a particle with spin 1/2 and a charge in electric and magnetic fields, as an operator on its wave function.

    Parameters
    ----------
    potential : function or number, optional
        The potential energy V(x, y, z).
    vector_potential : function, optional
        Takes x, y and z and gives the three parts of A. The magnetic field is its curl.
    mass, charge, g, hbar : number, optional
        The mass, the charge (-1 for an electron), the factor g of its magnetic moment, and the reduced Planck constant.

    See Also
    --------
    PauliHamiltonian.uniform : The same field everywhere.
    landau_level : The energies in a uniform field.
    spin_hamiltonian : Only the spin.
    dirac_spinor : With relativity.

    Notes
    -----
    It is ``(p - q*A)^2/(2*m) + V - g*q*hbar/(4*m)*sigma.B``. A wave function has two parts, for spin up and spin down along z.
    Each is a function of x, y and z. With formulas for V and A, H(up, down) gives formulas again.

    Examples
    --------
    An electron in the field B = 1 along z. In the lowest state its spin points down, and the energy of the spin takes away the whole energy of
    the motion:

    >>> H = PauliHamiltonian.uniform((0, 0, 1))
    >>> wave = lambda x, y, z: exp(-(x**2 + y**2)/4)
    >>> H.eigenvalue_of(lambda x, y, z: 0, wave), H.eigenvalue_of(wave, lambda x, y, z: 0)
    (0, 1)
    >>> H.magnetic_field(3, 4, 5)
    Vector(0, 0, 1)
    """

    def __init__(self, potential=0, vector_potential=None, mass=1, charge=-1, g=2, hbar=1):
        self.potential = potential if callable(potential) else (lambda x, y, z, c=Num(potential): c)
        self.vector_potential = vector_potential if vector_potential is not None else _no_field
        self.mass, self.hbar = _positive_number(mass, "mass"), _positive_number(hbar, "hbar")
        self.charge, self.g = _real(charge, "the charge"), _real(g, "g")
        self._parts = [_part(self.vector_potential, k) for k in range(3)]
        self._slopes = {}

    @classmethod
    def uniform(cls, field, potential=0, mass=1, charge=-1, g=2, hbar=1):
        """With the same magnetic field (Bx, By, Bz) everywhere, for A = B x r/2."""
        a, b, c = (_real(v, "the field") for v in field)
        return cls(potential, lambda x, y, z: ((b * z - c * y) / 2, (c * x - a * z) / 2, (a * y - b * x) / 2), mass, charge, g, hbar)

    def __repr__(self):
        return f"<energy of a particle with spin 1/2, the mass {self.mass} and the charge {self.charge}>"

    def _slope(self, i, k):
        """The slope of A_i along k."""
        if (i, k) not in self._slopes:
            self._slopes[i, k] = partial(self._parts[i], k)
        return self._slopes[i, k]

    def magnetic_field(self, x, y, z):
        """The magnetic field at a place: the curl of A."""
        return Vector([self._slope(i, k)(x, y, z) - self._slope(k, i)(x, y, z) for k, i in ((1, 2), (2, 0), (0, 1))])

    def _move(self, f):
        """(p - q*A)^2/(2*m) f + V f"""
        first = [partial(f, k) for k in range(3)]
        second = [partial(f, k, k) for k in range(3)]
        A, q, h, m = self._parts, self.charge, self.hbar, self.mass
        spread = [self._slope(k, k) for k in range(3)]

        def g(x, y, z):
            here, parts = f(x, y, z), [a(x, y, z) for a in A]
            total = -h * h * sum(s(x, y, z) for s in second)
            total = total + 2 * I * h * q * sum(a * s(x, y, z) for a, s in zip(parts, first))
            total = total + (I * h * q * sum(s(x, y, z) for s in spread) + q * q * sum(a * a for a in parts)) * here
            return total / (2 * m) + self.potential(x, y, z) * here
        return g

    def __call__(self, up, down):
        """The two parts of H applied to a wave function with these two parts."""
        moved, size = (self._move(up), self._move(down)), self.g * self.charge * self.hbar / (4 * self.mass)

        def field(k, i):
            return lambda x, y, z: self._slope(i, k)(x, y, z) - self._slope(k, i)(x, y, z)
        Bx, By, Bz = field(1, 2), field(2, 0), field(0, 1)

        def first(x, y, z):
            return moved[0](x, y, z) - size * (Bz(x, y, z) * up(x, y, z) + (Bx(x, y, z) - I * By(x, y, z)) * down(x, y, z))

        def second(x, y, z):
            return moved[1](x, y, z) - size * ((Bx(x, y, z) + I * By(x, y, z)) * up(x, y, z) - Bz(x, y, z) * down(x, y, z))
        return _tidy(first), _tidy(second)

    def eigenvalue_of(self, up, down, places=(("0.31", "0.47", "0.2"), ("-0.7", "0.6", "1.1"), ("1.2", "-0.4", "-0.5"))):
        """The energy if this wave function is an eigenstate, or None. It looks at a few places."""
        images, ratios = self(up, down), []
        for place in places:
            x = [Num(c) for c in place]
            values = [(Num(f(*x)), Num(g(*x))) for f, g in zip((up, down), images)]
            size = max(abs(v) for v, _ in values)
            if not size:
                raise ValueError("the wave function is 0 at one of the places. Give other places")
            big = max(values, key=lambda pair: abs(pair[0]))
            ratio = big[1] / big[0]
            if any(abs(w - ratio * v) > Num("1e-12") * max(abs(ratio), 1) * size for v, w in values):
                return None
            ratios.append(ratio)
        if any(abs(r - ratios[0]) > Num("1e-12") * max(abs(ratios[0]), 1) for r in ratios):
            return None
        return _rounded(ratios[0], 15, 1).real


def _no_field(x, y, z):
    return 0, 0, 0


def _part(A, k):
    return lambda x, y, z: A(x, y, z)[k]


def landau_level(n, field, spin="1/2", momentum=0, mass=1, charge=-1, g=2, hbar=1):
    """The energy of a charged particle in a uniform magnetic field: one of Landau's levels.

    Parameters
    ----------
    n : int
        The number of the level, 0, 1, 2, ...
    field : number
        The field along z.
    spin : number or str, optional
        The spin along z, 1/2 or -1/2.
    momentum : number, optional
        The momentum along z.
    mass, charge, g, hbar : number, optional
        As in PauliHamiltonian.

    Returns
    -------
    Num
        ``hbar*|q*B|/m*(n + 1/2) + p^2/(2*m) - g*q*hbar*B/(2*m)*spin``.

    Raises
    ------
    ValueError
        If the spin isn't 1/2 or -1/2.

    See Also
    --------
    PauliHamiltonian : The equation behind it.

    Examples
    --------
    >>> [landau_level(n, 1, s) for n in (0, 1) for s in ("-1/2", "1/2")]
    [0, 1, 1, 2]
    """
    twice, = _twice(spin)
    if abs(twice) != 1:
        raise ValueError("the spin must be 1/2 or -1/2")
    n, B, p = _count_of(n, "n"), _real(field, "the field"), _real(momentum, "the momentum")
    mass, hbar, q = _positive_number(mass, "mass"), _positive_number(hbar, "hbar"), _real(charge, "the charge")
    return hbar * abs(q * B) / mass * (n + Num(1) / 2) + p * p / (2 * mass) - _real(g, "g") * q * hbar * B / (4 * mass) * twice
