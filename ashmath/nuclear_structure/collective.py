"""Nuclei that turn and swing as a whole."""

from functools import lru_cache

from ..core import float_functions as floats
from ..core.functions import pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import eigen
from ..nuclear_physics.nuclides import Nuclide
from ..nuclear_physics.units import hbar_c, mass_unit, mev, positive, shown
from ..representation_theory.angular_momentum import clebsch_gordan
from ..stochastic_processes.chances import _count_of
from .orbits import half, spin

__all__ = ["RotatingNucleus", "triaxial_levels", "InteractingBosonModel"]


def _twice(x, what):
    x = _real(x, what) * 2
    if x != int(x) or x < 0:
        raise ValueError(f"{what} must be 0, 1/2, 1 and so on")
    return int(x)


class RotatingNucleus:
    """A deformed nucleus that turns: a band of levels with the energies J(J + 1).

    Parameters
    ----------
    nuclide : Nuclide or str
        The nucleus.
    deformation : number
        beta: about how much longer than a ball it is. 0.2 to 0.35 is usual. Below 0 it's flat.
    K : number or str, optional
        The spin along its own axis, which is the lowest spin of the band. By default 0.
    first_energy : number, str or Quantity, optional
        The measured energy of the first level above the lowest one of the band, in MeV, to get the moment of inertia from.

    Raises
    ------
    ValueError
        If the energy isn't above 0.

    See Also
    --------
    NilssonModel : Gives K for an odd nucleus.
    triaxial_levels : If no two axes are equal.
    RigidRotor : Molecules.

    Notes
    -----
    The energy is ``(J(J + 1) - K(K + 1))*hbar^2/(2I)``, and a band with K = 0 has only even J. Without a measured energy, I is that of a rigid ellipsoid. Real nuclei have a third to a
    half of that, because their pairs flow without friction. All numbers about light come from the charge Z, spread evenly over the ellipsoid.

    Examples
    --------
    Erbium-166, whose first level is at 80.6 keV. The measured ones above it are at 265, 545 and 911 keV:

    >>> erbium = RotatingNucleus("Er-166", 0.34, first_energy="80.6 keV")
    >>> [(name, round(E.to("keV").value)) for name, E in erbium.levels(5)]
    [('0', 0), ('2', 81), ('4', 269), ('6', 564), ('8', 967)]
    >>> round(erbium.rigidity(), 2), f"{erbium.quadrupole_moment():.3}"
    (0.49, '8.54 b')
    """

    def __init__(self, nuclide, deformation, K=0, first_energy=None):
        self.nuclide, self.deformation, self._K = Nuclide(nuclide), _real(deformation, "the deformation"), _twice(K, "K")
        x = self.nuclide
        self._R2 = (Num("1.2") * Num(x.A).root(3)) ** 2
        self._rigid = Num(2) / 5 * x.A * mass_unit() * self._R2 * (1 + sqrt(5 / (16 * pi())) * self.deformation) / hbar_c() ** 2     # I/hbar^2 in 1/MeV
        if first_energy is None:
            self._inertia = self._rigid
        else:
            k = spin(self._K)
            up = k + (1 if self._K else 2)
            self._inertia = (up * (up + 1) - k * (k + 1)) / (2 * positive(mev(first_energy), "the energy"))

    def __repr__(self):
        return f"<RotatingNucleus: {self.nuclide}, K = {half(self._K)}>"

    @property
    def K(self):
        """The spin along its own axis."""
        return spin(self._K)

    def moment_of_inertia(self):
        """I divided by hbar^2, in 1/MeV."""
        return shown(self._inertia, "1/MeV")

    def rigidity(self):
        """The moment of inertia divided by that of a rigid ellipsoid of the same shape."""
        return _rounded(self._inertia / self._rigid, 12)

    def _spin(self, J):
        j = _twice(J, "J")
        if j < self._K or (j - self._K) % 2 or not self._K and j % 4:
            raise ValueError(f"the spin {half(j)} isn't in this band")
        return spin(j)

    def energy(self, J):
        """The energy of the level with the spin J above the lowest one."""
        J, K = self._spin(J), self.K
        return shown((J * (J + 1) - K * (K + 1)) / (2 * self._inertia))

    def levels(self, count=6):
        """The lowest levels as [(J, energy)], with J as text.

        >>> [J for J, E in RotatingNucleus("Ho-165", 0.3, "7/2", "94.7 keV").levels(3)]
        ['7/2', '9/2', '11/2']
        """
        step = 4 if not self._K else 2
        return [(half(j), self.energy(spin(j))) for j in range(self._K, self._K + step * _count_of(count, "count"), step)]

    def quadrupole_moment(self):
        """The electric quadrupole moment that one would see when turning with it, in barns."""
        b = self.deformation
        return shown(self._moment() / 100, "b") if b else shown(0, "b")

    def _moment(self):
        b = self.deformation
        return 3 / sqrt(5 * pi()) * self.nuclide.Z * self._R2 * b * (1 + sqrt(20 / (49 * pi())) * b)

    def spectroscopic_moment(self, J):
        """The quadrupole moment that is measured from outside in barns: (3K^2 - J(J + 1))/((J + 1)(2J + 3)) times the one that turns along."""
        J, K = self._spin(J), self.K
        return shown(self._moment() / 100 * (3 * K * K - J * (J + 1)) / ((J + 1) * (2 * J + 3)), "b")

    def transition_strength(self, J, J2):
        """B(E2) for going from J to J2, in e^2 fm^4, as a plain number.

        >>> band = RotatingNucleus("Er-166", 0.34)
        >>> round(band.transition_strength(4, 2) / band.transition_strength(2, 0), 4)         # 10/7
        1.4286
        """
        J, J2, K = self._spin(J), self._spin(J2), self.K
        if abs(J - J2) > 2:
            return Num(0)
        return _rounded(Num(5) / (16 * pi()) * (self._moment() * clebsch_gordan(J, 2, J2, K, 0, K)) ** 2, 12)

    def transition_rate(self, J, J2):
        """How often that happens in a second by sending out light. Electrons that are thrown out instead are not counted.

        >>> erbium = RotatingNucleus("Er-166", 0.34, first_energy="80.6 keV")
        >>> f"{erbium.transition_rate(4, 2):.3}"
        '5980000000 1/s'
        """
        from ..nuclear_physics.units import coulomb, light_speed
        E = self.energy(J).value - self.energy(J2).value
        if E <= 0:
            raise ValueError("the second level must be lower")
        return shown(4 * pi() / 75 * coulomb() / hbar_c() * (E / hbar_c()) ** 5 * self.transition_strength(J, J2) * light_speed(), "1/s")


def triaxial_levels(gamma, highest=6):
    """The levels of a nucleus with three different axes that turns (Davydov and Filippov, 1958).

    Parameters
    ----------
    gamma : number, str or Quantity
        The shape, in radians or with a unit: 0 is long, 60 degrees is flat, and between them no two axes are equal.
    highest : int, optional
        The largest spin.

    Returns
    -------
    list
        ``[(energy, J, k)]`` with the lowest first, where k counts the levels with the same J. The unit of energy is that of the first level with J = 2.

    Raises
    ------
    ValueError
        If gamma isn't above 0 and below 60 degrees.

    See Also
    --------
    RotatingNucleus : With an axis.

    Notes
    -----
    The moments of inertia are those of a liquid without friction, ``sin(gamma - 2*pi*k/3)^2`` for k = 1, 2, 3. At 0 and 60 degrees one of them is 0.

    Examples
    --------
    The second level with J = 2 is lowest at 30 degrees:

    >>> [(round(E, 3), J, k) for E, J, k in triaxial_levels("30 deg", 4)]
    [(0, 0, 1), (1, 2, 1), (2, 2, 2), (2.667, 4, 1), (3, 3, 1), (5.667, 4, 2), (6.667, 4, 3)]
    """
    from ..nuclear_physics.reactions import _angle
    g = float(_angle(gamma))
    if not 1e-6 < g < floats.pi / 3 - 1e-6:
        raise ValueError("gamma must be above 0 and below 60 degrees")
    a, b, c = (1 / floats.sin(g - 2 * floats.pi * k / 3) ** 2 for k in (1, 2, 3))        # the third axis is the one that K belongs to
    found = []
    for J in range(0, _count_of(highest, "the largest spin", 2) + 1):
        ks = [K for K in range(0, J + 1, 2) if K or J % 2 == 0]                # |K> + (-1)^J |-K>
        if not ks:
            continue
        H = [[0.0] * len(ks) for _ in ks]
        for i, K in enumerate(ks):
            H[i][i] = (a + b) / 2 * (J * (J + 1) - K * K) + c * K * K
            if i + 1 < len(ks):
                up = floats.sqrt((J - K) * (J + K + 1) * (J - K - 1) * (J + K + 2))
                H[i][i + 1] = H[i + 1][i] = (a - b) / 4 * up * (floats.sqrt(2) if not K else 1)
        found += [(E, J, k + 1) for k, E in enumerate(eigen(H)[0])]
    unit = min(E for E, J, _ in found if J == 2)
    return sorted((_rounded(Num(E / unit), 10), J, k) for E, J, k in found)


# ----- bosons with the spins 0 and 2 -----

@lru_cache(maxsize=None)
def _cg(m1, m2, L, M):
    return float(clebsch_gordan(2, 2, L, m1, m2, M)) if abs(m1 + m2) == abs(M) and abs(M) <= L else 0.0


class InteractingBosonModel:
    """A nucleus as pairs of its outer particles, which are bosons with the spin 0 or 2 (Arima and Iachello, 1975).

    Parameters
    ----------
    bosons : int
        How many pairs there are: half of the protons outside of the last magic number, or of the holes up to the next one, and the same for neutrons.
    pair_energy : number, optional
        What a pair with the spin 2 costs.
    quadrupole : number, optional
        The number before Q.Q. It's below 0 in nuclei.
    chi : number, optional
        The shape of Q: ``Q = s†d + d†s + chi*[d†d]``. ``-sqrt(7)/2`` makes long nuclei, and 0 soft ones.
    rotation : number, optional
        The number before L.L.

    Raises
    ------
    ValueError
        If there are more than 16 bosons.

    See Also
    --------
    RotatingNucleus : The limit for many bosons with chi = -sqrt(7)/2.
    triaxial_levels : Another shape between the limits.

    Notes
    -----
    Three cases have formulas, from the groups U(5), SU(3) and O(6): a nucleus that swings, one that turns, and one that's soft. The ratio of the first levels with J = 4 and 2 is then
    2, 10/3 and 5/2. Numbers are ordinary 16-digit ones.

    Examples
    --------
    >>> swings = InteractingBosonModel(6, pair_energy=1)
    >>> turns = InteractingBosonModel(6, quadrupole=-1, chi=-sqrt(7)/2)
    >>> soft = InteractingBosonModel(6, quadrupole=-1)
    >>> [round(model.ratio(), 4) for model in (swings, turns, soft)]
    [2, 3.3333, 2.5]
    """

    def __init__(self, bosons, pair_energy=0, quadrupole=0, chi=0, rotation=0):
        self.bosons = N = _count_of(bosons, "the number of bosons", 1)
        if N > 16:
            raise ValueError("there can be at most 16 bosons")
        numbers = [_real(x, "each number") for x in (pair_energy, quadrupole, chi, rotation)]
        self.pair_energy, self.quadrupole, self.chi, self.rotation = numbers
        e, k, self._chi, r = map(float, numbers)
        states = [s for s in _shared(N, 6) if sum(m * c for m, c in zip(range(-2, 3), s[1:])) == 0]
        where = {s: i for i, s in enumerate(states)}
        n = len(states)
        H, L2, self._Q0 = [[0.0] * n for _ in range(n)], [[0.0] * n for _ in range(n)], []
        up = [_applied(_L_UP, {s: 1.0}) for s in states]
        by = {}
        for i, row in enumerate(up):                                           # L^2 = L_- L_+ for the states with M = 0
            for s, c in row.items():
                by.setdefault(s, []).append((i, c))
        for found in by.values():
            for i, c in found:
                for j, d in found:
                    L2[i][j] += c * d
        for mu in range(-2, 3):                                                # Q.Q = sum of (Q_mu |s>, Q_mu |t>)
            Q, by = _quadrupole(mu, self._chi), {}
            for i, s in enumerate(states):
                row = _applied(Q, {s: 1.0})
                if not mu:
                    self._Q0.append({where[t]: c for t, c in row.items()})
                for t, c in row.items():
                    by.setdefault(t, []).append((i, c))
            if k:
                for found in by.values():
                    for i, c in found:
                        for j, d in found:
                            H[i][j] += k * c * d
        for i, s in enumerate(states):
            H[i][i] += e * (N - s[0])
        size = max(1e-3, max(sum(abs(c) for c in row) for row in H))
        small = 1.2345e-3 * size
        values, vectors = eigen([[h + small * x for h, x in zip(a, b)] for a, b in zip(H, L2)])
        self._found, seen = [], {}
        levels = []
        for E, v in zip(values, vectors):
            moved = {}
            for c, row in zip(v, up):
                for t, d in row.items():
                    moved[t] = moved.get(t, 0.0) + c * d
            square = sum(c * c for c in moved.values())
            L = round((floats.sqrt(1 + 4 * max(square, 0.0)) - 1) / 2)
            levels.append((E - small * L * (L + 1) + r * L * (L + 1), L, v))
        levels.sort(key=lambda t: t[0])
        for E, L, v in levels:
            seen[L] = seen.get(L, 0) + 1
            self._found.append((_rounded(Num(E), 10, size), L, seen[L], v))

    def __repr__(self):
        return f"InteractingBosonModel({self.bosons}, {self.pair_energy}, {self.quadrupole}, {self.chi}, {self.rotation})"

    def levels(self, count=None):
        """[(energy above the lowest level, L, k)], the lowest first, where k counts the levels with the same spin L.

        >>> [(E, L) for E, L, k in InteractingBosonModel(3, pair_energy=1).levels(6)]
        [(0, 0), (1, 2), (2, 0), (2, 4), (2, 2), (3, 2)]
        """
        low = self._found[0][0]
        return [(_rounded(E - low, 10), L, k) for E, L, k, _ in self._found[:count]]

    def energy(self, L, k=1):
        """The energy of the k-th level with the spin L above the lowest level of all."""
        return _rounded(self._level(L, k)[0] - self._found[0][0], 10)

    def _level(self, L, k):
        for level in self._found:
            if level[1:3] == (L, k):
                return level
        raise ValueError(f"there is no level number {k} with the spin {L}")

    def ratio(self):
        """The energy of the first level with the spin 4 divided by that with the spin 2: 2 if it swings, 10/3 if it turns."""
        return _rounded(self.energy(4) / self.energy(2), 10)

    def transition_strength(self, first, second):
        """B(E2) from one level to another, for the charge 1: the square of how Q leads from one to the other, divided by 2L + 1.

        Parameters
        ----------
        first, second : int or (int, int)
            The spin L, or (L, k) for the k-th level with it.

        Returns
        -------
        Num
            The strength.

        Raises
        ------
        ValueError
            If the two spins differ by an odd number, which this doesn't do.

        Examples
        --------
        >>> model = InteractingBosonModel(6, pair_energy=1)
        >>> round(model.transition_strength(2, 0), 6), round(model.transition_strength(4, 2), 6)
        (6, 10)
        """
        first, second = ((x, 1) if isinstance(x, int) else tuple(x) for x in (first, second))
        if (first[0] - second[0]) % 2:
            raise ValueError("this needs two spins that differ by an even number")
        if abs(first[0] - second[0]) > 2 or first[0] == second[0] == 0:
            return Num(0)
        a, b = self._level(*first)[3], self._level(*second)[3]
        total = sum(c * b[t] * q for c, row in zip(a, self._Q0) for t, q in row.items())
        # <b|Q_0|a> = <a 0, 2 0|b 0>*<b||Q||a>/sqrt(2 L_b + 1)
        part = float(clebsch_gordan(first[0], 2, second[0], 0, 0, 0))
        return _rounded(Num((total / part) ** 2 * (2 * second[0] + 1) / (2 * first[0] + 1)), 9, max(1, self.bosons))


def _shared(N, places):
    """All ways to put N things in some places."""
    if places == 1:
        return [(N,)]
    return [(k,) + rest for k in range(N + 1) for rest in _shared(N - k, places - 1)]


# An operator is [(where to, where from, number)], for the places 0 for s and m + 3 for d_m.
_L_UP = [(m + 4, m + 3, floats.sqrt(6 - m * (m + 1))) for m in range(-2, 2)]


def _quadrupole(mu, chi):
    out = [(0, 3 - mu, (-1) ** mu), (mu + 3, 0, 1)]                            # s† times what removes d_(-mu), with its sign
    for m in range(-2, 3):
        low = mu - m                                                           # [d† d~]: d~_low = (-1)^low d_(-low)
        if abs(low) <= 2 and chi:
            c = _cg(m, low, 2, mu)
            if c:
                out.append((m + 3, 3 - low, chi * (-1) ** low * c))
    return out


def _applied(operator, state):
    out = {}
    for s, c in state.items():
        for to, start, v in operator:
            if s[start]:
                new = list(s)
                new[start] -= 1
                x = c * v * floats.sqrt(s[start] * (new[to] + 1))
                new[to] += 1
                new = tuple(new)
                out[new] = out.get(new, 0.0) + x
    return {s: c for s, c in out.items() if c}
