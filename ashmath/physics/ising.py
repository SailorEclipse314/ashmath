"""The Ising model of a magnet: small ones exactly, larger ones by chance."""

from collections import Counter

from ..core.functions import cosh, exp, ln, pi, sinh, sqrt, tanh
from ..core.num import Num
from ..core.precision import _special
from ..graph_theory.graphs import Graph
from ..special.elliptic import ellipk
from ..statistics import samples
from .energy_levels import EnergyLevels, _read
from .quantities import Quantity

__all__ = ["IsingModel", "IsingSample", "onsager_energy"]

_MOST = 22            # spins to go through one by one


class IsingModel:
    """Spins that point up or down, and turn their neighbors around.

    Parameters
    ----------
    *shape : int or Graph
        The size of a lattice in each direction, like ``4, 4``, where each end is joined to the other
        one. Or a Graph, whose edges say which spins are neighbors.
    J : str, Quantity or number, optional
        The coupling. Neighbors that point the same way have the energy -J, and others +J. If J is
        negative, they like to point in opposite ways.
    h : str, Quantity or number, optional
        The magnetic field, as the energy it gives to a spin. A spin that points up has -h.

    Raises
    ------
    ValueError
        If a size isn't positive, or J and h don't both have units.

    See Also
    --------
    onsager_energy : An endless square lattice, exactly.
    EnergyLevels : What .levels() gives.
    physics_equations : The topic "statistical mechanics" has the critical temperature.

    Notes
    -----
    .levels() goes through all 2**N ways to point, so it is for up to 22 spins. .simulate() works for
    thousands.

    k_B is 1 if J has no unit, so T is in units of J.

    In a direction with only 2 spins, they are neighbors once and not twice. Two edges between the same
    vertices of a Graph count twice. Its loops and weights don't matter.

    Examples
    --------
    >>> square = IsingModel(3, 3)
    >>> square.levels().levels(3)
    [(Num('-18'), 2), (Num('-10'), 18), (Num('-6'), 48)]
    >>> f"{square.levels().energy(2):.6}, {square.magnetization(2):.4}"
    '-15.9091, 0.926'
    """

    def __init__(self, *shape, J=1, h=0):
        if len(shape) == 1 and isinstance(shape[0], Graph):
            graph = shape[0]
            place = {v: k for k, v in enumerate(graph.vertices)}
            self.shape = None
            self._size = len(place)
            pairs = [{place[a], place[b]} for a, b in graph.edges()]
        else:
            if not shape or any(isinstance(n, bool) or not isinstance(n, int) or n < 1
                                for n in shape):
                raise ValueError("give the size of the lattice, like IsingModel(4, 4), or a Graph")
            self.shape = shape
            self._size = 1
            steps = []
            for n in reversed(shape):
                steps.append((n, self._size))
                self._size *= n
            pairs = {frozenset((k, k + step * ((k // step + 1) % n - k // step % n)))
                     for k in range(self._size) for n, step in steps}
        self._near = [[] for _ in range(self._size)]
        for pair in pairs:
            if len(pair) == 2:
                a, b = pair
                self._near[a].append(b)
                self._near[b].append(a)
        self.J, self.h = _read(J), _read(h)
        if isinstance(self.J, Quantity) and not isinstance(self.h, Quantity) and not self.h:
            self.h = 0 * self.J
        if isinstance(self.J, Quantity) != isinstance(self.h, Quantity):
            raise ValueError("either both J and h have a unit or none")
        self._counts = None

    def __repr__(self):
        what = " x ".join(map(str, self.shape)) if self.shape else f"graph of {self._size}"
        return f"<IsingModel: {what} spins, J = {self.J:.6}, h = {self.h:.6}>"

    def __len__(self):
        return self._size

    def _count(self):
        """How many ways to point have this sum over the neighbors and this sum of the spins."""
        if self._counts is None:
            if self._size > _MOST:
                raise ValueError(f"{self._size} spins have too many ways to point. Up to {_MOST} "
                                 "work, and .simulate() works for more")
            spins = [1] * self._size
            bonds, total = sum(map(len, self._near)) // 2, self._size
            counts = Counter({(bonds, total): 1})
            near = self._near
            for k in range(1, 2 ** (self._size - 1)):     # turns one spin at a time
                at = (k & -k).bit_length() - 1
                s = spins[at]
                bonds -= 2 * s * sum([spins[j] for j in near[at]])
                total -= 2 * s
                spins[at] = -s
                counts[bonds, total] += 1
            for (bonds, total), n in list(counts.items()):    # and all turned around
                counts[bonds, -total] += n
            self._counts = counts
        return self._counts

    def _energy_of(self, bonds, total):
        return -self.J * bonds - self.h * total

    def levels(self):
        """All energies, and how many ways to point have each.

        Returns
        -------
        EnergyLevels
            Ask it for the energy, entropy, heat capacity and so on of all spins together.

        Raises
        ------
        ValueError
            If there are more than 22 spins.

        Examples
        --------
        Three spins that all want to be opposite have 6 best ways:

        >>> IsingModel(3, J=-1).levels().levels()
        [(Num('-1'), 6), (Num('3'), 2)]
        """
        found = Counter()
        for (bonds, total), n in self._count().items():
            E = self._energy_of(bonds, total)
            found[E] += n
        order = sorted(found)
        return EnergyLevels(order, [found[E] for E in order])

    def magnetization(self, T):
        """The average of the magnetization's size, exactly.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num
            The average of ``abs(sum of the spins)`` for each spin, from 0 to 1.

        Raises
        ------
        ValueError
            If there are more than 22 spins.

        Examples
        --------
        >>> f"{IsingModel(2).magnetization(1):.6}, {1/(1 + exp(-2)):.6}"
        '0.880797, 0.880797'
        """
        ways = [(_read(self._energy_of(*key)), abs(key[1]), n) for key, n in self._count().items()]
        beta = EnergyLevels([self.J])._beta(T)
        lowest = min(E for E, _, _ in ways)
        weights = [(m, n * exp(-beta * _plain(E - lowest, self.J))) for E, m, n in ways]
        return sum(m * w for m, w in weights) / (self._size * sum(w for _, w in weights))

    def simulate(self, T, sweeps=1000, skip=None):
        """Turn spins at random for a while, and measure.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.
        sweeps : int, optional
            How often to go through all spins and measure.
        skip : int, optional
            How often to do that before measuring. By default a fifth of sweeps.

        Returns
        -------
        IsingSample
            What was measured, and the spins at the end.

        Raises
        ------
        ValueError
            If T isn't positive or there is nothing to measure.

        Notes
        -----
        Each spin in turn is set by chance, as its neighbors and the temperature want it (the heat-bath
        method). At the start all are up. A million of these take about a second. Near the critical temperature large patches change slowly, so take more sweeps there.
        set_seed makes it give the same again.

        Examples
        --------
        >>> set_seed(1)
        >>> cold = IsingModel(16, 16).simulate(1.5, sweeps=200)
        >>> cold.magnetization > 0.95
        True
        """
        skip = sweeps // 5 if skip is None else skip
        if sweeps < 2 or skip < 0:
            raise ValueError("it needs 2 sweeps or more")
        beta = EnergyLevels([self.J])._beta(T)
        J, h = _plain(self.J, self.J), _plain(self.h, self.J)
        near = self._near
        most = max(map(len, near))
        chance = {}                                       # of 2**64, by spin and sum around it
        for s in (-1, 1):
            for around in range(-most, most + 1):
                cost = 2 * s * (J * around + h)
                chance[s, around] = int(2 ** 64 / (exp(beta * cost) + 1))
        spins = [1] * self._size
        bits = samples._generator[0].bits
        bonds, total = sum(map(len, near)) // 2, self._size
        measured = []
        for sweep in range(skip + sweeps):
            for at in range(self._size):
                s = spins[at]
                around = 0
                for j in near[at]:
                    around += spins[j]
                if bits() < chance[s, around]:
                    spins[at] = -s
                    bonds -= 2 * s * around
                    total -= 2 * s
            if sweep >= skip:
                measured.append((bonds, total))
        return IsingSample(self, beta, J, h, spins, measured)


def _plain(x, like):
    """The number of an energy in the unit of another one."""
    return x.to(like.unit).value if isinstance(x, Quantity) else x


class IsingSample:
    """What IsingModel.simulate measured. All numbers are for each spin.

    See Also
    --------
    IsingModel : Makes them.

    Notes
    -----
    .spins has the spins at the end, 1 or -1, as rows if the lattice has two directions. They are
    in the order of the vertices for a Graph.

    Examples
    --------
    >>> set_seed(1)
    >>> hot = IsingModel(8, 8).simulate(100, sweeps=100)
    >>> len(hot.spins), abs(hot.energy) < 0.1
    (8, True)
    """

    def __init__(self, model, beta, J, h, spins, measured):
        n = len(spins)
        width = model.shape[-1] if model.shape and len(model.shape) == 2 else None
        self.spins = [spins[k:k + width] for k in range(0, n, width)] if width else spins
        energies = [-J * b - h * m for b, m in measured]
        sizes = [abs(m) for _, m in measured]
        self._model, self._n = model, n
        self._energies, self._energy_spread = energies, _spread(energies)
        self._size, self._size_spread = Num(sum(sizes)) / len(sizes), _spread(sizes)
        self._beta = beta

    def __repr__(self):
        return (f"<IsingSample: energy {self.energy:.4}, magnetization {self.magnetization:.4}, "
                f"heat capacity {self.heat_capacity:.4}>")

    def _with_unit(self, x):
        J = self._model.J
        return Quantity(x, J.unit) if isinstance(J, Quantity) else x

    @property
    def energy(self):
        """The average energy of a spin."""
        return self._with_unit(sum(self._energies) / len(self._energies) / self._n)

    @property
    def energy_error(self):
        """About how far off the energy may be. It compares 10 parts of the measurements."""
        size = max(len(self._energies) // 10, 1)
        parts = [sum(self._energies[k:k + size]) / size
                 for k in range(0, size * (len(self._energies) // size), size)]
        return self._with_unit(sqrt(_spread(parts) / max(len(parts) - 1, 1)) / self._n)

    @property
    def magnetization(self):
        """The average size of the magnetization, from 0 to 1."""
        return self._size / self._n

    @property
    def heat_capacity(self):
        """The heat capacity of a spin, in units of k_B."""
        return self._beta ** 2 * self._energy_spread / self._n

    @property
    def susceptibility(self):
        """How much the magnetization grows with a small field h, for each spin."""
        x = self._beta * self._size_spread / self._n
        J = self._model.J
        return Quantity(x, f"1/{J.unit}") if isinstance(J, Quantity) else x


def _spread(numbers):
    mean = Num(sum(numbers)) / len(numbers)
    return sum((x - mean) ** 2 for x in numbers) / len(numbers)


@_special
def onsager_energy(T, J=1):
    """The energy of each spin in an endless square lattice, the Ising model that Onsager solved.

    Parameters
    ----------
    T : number
        The temperature, where k_B is 1.
    J : number, optional
        The coupling of neighbors.

    Returns
    -------
    Num
        The energy for each spin, from -2*J to 0.

    Raises
    ------
    ValueError
        If T or J isn't positive.

    See Also
    --------
    IsingModel : Lattices with an end.
    physics_equations : "ising" finds the critical temperature and the magnetization.

    Notes
    -----
    Its derivative is the heat capacity, which is infinite at T = 2*J/ln(1 + sqrt(2)).

    Examples
    --------
    >>> onsager_energy(2)
    Num('-1.7455645753125539645523496686255941826877498960106')
    >>> f"{derivative(lambda T: onsager_energy(T))(2):.6}"
    '0.724871'
    """
    T, J = Num(T), Num(J)
    if not (T.is_real() and J.is_real()) or T <= 0 or J <= 0:
        raise ValueError("T and J must be positive")
    double = 2 * J / T
    coth = 1 / tanh(double)
    turn = 2 * tanh(double) ** 2 - 1                      # 0 at the critical temperature
    if not turn:
        return -J * coth
    if turn ** 2 < Num(10) ** (10 - Num.precision):       # ellipk(1 - turn**2) for a tiny turn
        K = ln(4 / abs(turn))
    else:
        K = ellipk((2 * sinh(double) / cosh(double) ** 2) ** 2)
    return -J * coth * (1 + 2 / pi() * turn * K)
