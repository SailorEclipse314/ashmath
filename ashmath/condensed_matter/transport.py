"""Currents of charge and heat: from any bands by Boltzmann's equation, and how phonons stand in the way."""

from ..band_theory.structures import BandStructure
from ..constants import boltzmann_constant, elementary_charge, reduced_planck_constant
from ..core import float_functions as floats
from ..core.matrix import inverse, Matrix
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..solid_state_physics.electrons import _in
from ..solid_state_physics.lattices import cross, dot, length
from ..solid_state_physics.zones import DensityOfStates

__all__ = ["BoltzmannTransport", "bloch_gruneisen_resistivity"]

Q, KEV = float(elementary_charge.value), float(boltzmann_constant.value / elementary_charge.value)
HBAR = float(reduced_planck_constant.value)


def _kelvin(T):
    return float(_in(T, "K", "the temperature"))


class BoltzmannTransport:
    """Conductivity, thermoelectric voltage and heat that the electrons of a crystal carry, from its bands.

    Parameters
    ----------
    bands : BandStructure
        The bands, such as a TightBinding.
    electrons : number
        How many electrons each cell has in these bands.
    time : number, str, Quantity or function
        How long an electron flies until it hits something, in seconds. Or a function that takes the energy in eV and gives seconds.
    points : int, optional
        How many points the grid in the Brillouin zone has in each direction.

    Raises
    ------
    ValueError
        If so many electrons don't fit.

    See Also
    --------
    DrudeMetal : The same for free electrons.
    bloch_gruneisen_resistivity : How often electrons hit phonons.

    Notes
    -----
    This is Boltzmann's equation for a weak field, if each hit makes an electron forget where it came from. Everything follows from sigma(E), the sum of ``e^2*time*v_i*v_k`` over the states with the
    energy E, which is worked out with tetrahedra. Electrons count as sharp waves, so the result is wrong if the mean free path is as short as the distance between atoms.

    Examples
    --------
    A simple cubic crystal with one electron for each atom:

    >>> metal = BoltzmannTransport(TightBinding.neighbors("sc", [-1], a=3), 1, "10 fs")
    >>> sigma = metal.conductivity(300)
    >>> f"{sigma[0][0]:.3}", f"{sigma[0][1]:.3}"
    ('8290000 S/m', '0 S/m')
    >>> abs(metal.seebeck(300)) < Quantity("1 uV/K")                              # as many holes as electrons
    True
    """

    def __init__(self, bands, electrons, time, points=None):
        if not isinstance(bands, BandStructure):
            raise ValueError("this needs a BandStructure, such as a TightBinding")
        self.bands, self._n = bands, float(_real(electrons, "the number of electrons"))
        count = bands.spins * len(bands._values([0.0] * 3))
        if not 0 < self._n < count:
            raise ValueError("so many electrons don't fit")
        self._time = None if callable(time) else float(_in(time, "s", "the time"))
        self._rule = time if callable(time) else None
        points = bands._points_for(points)
        waves, parts, values = bands._grid(points)
        d, turns = bands._d, [[row[:] for row in R] for _, R in bands._symmetries()]
        self._pairs = [(i, k) for i in range(d) for k in range(i, d)]
        flow = []
        for k in waves:
            rows = []
            for v in bands._slopes(k)[1]:
                # the mean over all waves that are the same by symmetry
                v = [*v, 0.0, 0.0][:3]
                turned = [[dot(row, v) for row in R] for R in turns]
                rows.append(tuple(sum([w[i] * w[j] for w in turned]) / len(turned) for i, j in self._pairs))
            flow.append(rows)
        self._dos = DensityOfStates(d, parts, values, bands.spins, lambda n, p: flow[p][n])
        v = bands._vectors
        # the length, area or volume of a cell, in m, m^2 or m^3
        self._cell = (length(v[0]) if d == 1 else length(cross(v[0], v[1])) if d == 2 else abs(dot(v[0], cross(v[1], v[2])))) * 1e-10 ** d
        self._unit = {1: "S m", 2: "S", 3: "S/m"}[d]
        self._tables = {}

    def __repr__(self):
        return f"<BoltzmannTransport: {self._n:g} electrons in {self.bands!r}>"

    def _at(self, E):
        """sigma(E) as the numbers of _pairs, in SI units."""
        time = self._time if self._rule is None else float(Num(self._rule(Num(E))))
        # slopes are in eV*angstrom, and states for each eV
        c = Q ** 2 * time * (Q * 1e-10 / HBAR) ** 2 / Q / self._cell
        return [c * x for x in self._dos._at(E)[2]]

    def _mean(self, f, mu, T):
        """The mean of f around mu with the weight -df/dE, as a function of x = (E - mu)/kT."""
        kT, edge = KEV * T, 1e-6 * self._dos._span
        low, high = max(mu - 30 * kT, self._dos._low - edge), min(mu + 30 * kT, self._dos._high + edge)
        if low >= high:
            return [0.0 if high < mu else v for v in f(high, (high - mu) / kT)]
        h = (high - low) / 240
        # everything above the bands is the same as at their top
        total = [v / (1 + floats.exp((high - mu) / kT)) for v in f(high, (high - mu) / kT)]
        for n in range(240):
            E = low + (n + 0.5) * h
            x = (E - mu) / kT
            w = h / kT / (4 * floats.cosh(x / 2) ** 2)
            total = [t + w * v for t, v in zip(total, f(E, x))]
        return total

    def _potential(self, T):
        low, high = self._dos._level(self._n)
        span = self._dos._span
        kT = KEV * T
        a, b = low - 30 * kT - 1e-3 * span, high + 30 * kT + 1e-3 * span
        mu = (low + high) / 2

        def parts(E, x):
            g, n, _ = self._dos._at(E)
            return [g, n]
        for _ in range(60):                                       # Newton's steps, and halves where they leave the interval
            g, n = self._mean(parts, mu, T)
            if n < self._n:
                a = mu
            else:
                b = mu
            step = (self._n - n) / g if g > 0 else 0.0
            new = mu + step if g > 0 and a < mu + step < b else (a + b) / 2
            if abs(new - mu) < 1e-9 * (span + kT) or abs(self._n - n) < 1e-12 * self._n:
                return new
            mu = new
        return mu

    def _table(self, temperature):
        """(mu, T, the three sums of sigma(E)*(E - mu)^m as matrices)."""
        T = _kelvin(temperature)
        if T not in self._tables:
            mu = self._potential(T)

            def f(E, x):
                s = self._at(E)
                return [c * (x * KEV * T) ** m for m in range(3) for c in s]
            found, n, d = self._mean(f, mu, T), len(self._pairs), self.bands._d
            out = []
            for m in range(3):
                M = [[0.0] * d for _ in range(d)]
                for (i, k), c in zip(self._pairs, found[m * n:(m + 1) * n]):
                    M[i][k] = M[k][i] = c
                out.append(M)
            self._tables[T] = mu, T, out
        return self._tables[T]

    def _shown(self, M, unit):
        size = max(abs(x) for row in M for x in row)
        rows = [[Quantity(_rounded(Num(x), 7, size), unit) for x in row] for row in M]
        return rows[0][0] if len(M) == 1 else rows

    def chemical_potential(self, temperature):
        """The energy where a state is half full, in eV, so that all electrons have a place."""
        return Quantity(_rounded(Num(self._table(temperature)[0]), 7, self._dos._span), "eV")

    def conductivity(self, temperature):
        """The conductivity as rows of Quantity, or one for a chain. In S/m, for flat crystals in S and for chains in S*m."""
        return self._shown(self._table(temperature)[2][0], self._unit)

    def seebeck(self, temperature):
        """The voltage for each kelvin between a warm and a cold end, as a mean over the directions. Below 0 electrons carry it, and above 0 holes.

        >>> few = BoltzmannTransport(TightBinding.neighbors("sc", [-1], a=3), "0.01", 1e-14)
        >>> f"{few.seebeck(300).to('uV/K'):.2}"
        '-26 uV/K'
        """
        _, T, (zero, one, _) = self._table(temperature)
        d = len(zero)
        if not sum(zero[i][i] for i in range(d)):
            raise ValueError("no electrons can move here")
        return Quantity(_rounded(Num(-sum(one[i][i] for i in range(d)) / sum(zero[i][i] for i in range(d)) / T), 6, 1e-7), "V/K")

    def thermal_conductivity(self, temperature):
        """The heat that the electrons carry when no current flows, as rows of Quantity or one for a chain. In W/(m K), for flat crystals in W/K, and for chains in W*m/K."""
        _, T, (zero, one, two) = self._table(temperature)
        d = len(zero)
        Z, O = Matrix(zero), Matrix(one)
        K = (O @ inverse(Z) @ O).entries
        M = [[(two[i][k] - float(K[i][k])) / T for k in range(d)] for i in range(d)]
        return self._shown(M, {1: "W m/K", 2: "W/K", 3: "W/(m K)"}[d])

    def lorenz_number(self, temperature):
        """The heat over the charge and the temperature. In metals it's always near pi^2/3*(k/e)^2 = 2.44e-8 W*ohm/K^2 (Wiedemann and Franz).

        >>> metal = BoltzmannTransport(TightBinding.neighbors("sc", [-1], a=3), 1, 1e-14)
        >>> f"{metal.lorenz_number(100).to('nW ohm/K^2'):.3}"
        '24.4 nW ohm/K^2'
        """
        sigma, kappa = self.conductivity(temperature), self.thermal_conductivity(temperature)
        if self.bands._d > 1:
            sigma, kappa = (sum(M[i][i].value for i in range(self.bands._d)) for M in (sigma, kappa))
        else:
            sigma, kappa = sigma.value, kappa.value
        return Quantity(_rounded(kappa / sigma / Num(_kelvin(temperature)), 6), "W ohm/K^2")


def bloch_gruneisen_resistivity(temperature, debye_temperature, known, residual=0):
    """The resistivity of a metal, whose electrons hit phonons (Bloch, 1930).

    Parameters
    ----------
    temperature : number, str or Quantity
        The temperature in K.
    debye_temperature : number, str or Quantity
        The Debye temperature of the metal in K.
    known : tuple
        ``(temperature, resistivity)`` where it's known, in K and ohm*m, without the residual part.
    residual : number, str or Quantity, optional
        What foreign atoms add, in ohm*m. It's there even at absolute zero.

    Returns
    -------
    Quantity
        In ohm*m. It grows as T when it's warm, and as T^5 when it's very cold.

    See Also
    --------
    DrudeMetal : Conductivity at 0 degrees Celsius.
    LatticeVibrations.debye_temperature : The Debye temperature from springs.

    Examples
    --------
    Copper, measured as 2.15, 3.48 and 15.4 nano-ohm meters:

    >>> [f"{bloch_gruneisen_resistivity(T, 343, (273, 15.4e-9)).to('nohm m'):.3}" for T in (80, 100, 273)]
    ['2.05 nohm m', '3.41 nohm m', '15.4 nohm m']
    """
    from ..phonon_theory.vibrations import _gauss, _heat_rule
    T, theta = _kelvin(temperature), _kelvin(debye_temperature)
    near, rho = known

    def share(T):
        top, total, parts = min(theta / T, 80.0), 0.0, 1 + int(min(theta / T, 80.0) / 4)
        for n in range(parts):
            for t, w in _gauss(16):
                x = top * (n + (1 + t) / 2) / parts
                total += w * top / parts / 2 * x ** 3 * _heat_rule(x)
        return (T / theta) ** 5 * total
    rest = float(_in(residual, "ohm m", "the residual resistivity", True))
    return Quantity(_rounded(Num(float(_in(rho, "ohm m", "the resistivity")) * share(T) / share(_kelvin(near)) + rest), 9), "ohm m")
