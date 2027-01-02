"""The vibrations of atoms on a lattice that are held by springs, by forces from a potential, or by their charges."""

from itertools import product

from ..constants import atomic_mass, avogadro_constant, bohr_radius, boltzmann_constant, elementary_charge, hartree_energy, planck_constant
from ..core import float_functions as floats
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..solid_state_physics.crystals import Crystal, WEIGHTS
from ..solid_state_physics.electrons import _in
from ..solid_state_physics.lattices import combined, CrystalLattice, dot, length, points_within, reduced
from ..solid_state_physics.zones import DensityOfStates, hermitian_states, hermitian_values, neat_phase, neighbor_shells, Waves
from ..stochastic_processes.chances import _count_of

__all__ = ["LatticeVibrations"]

NEWTON = float(elementary_charge.value) * 1e20                                     # eV/angstrom^2 in N/m
COULOMB = float(hartree_energy.to("eV").value * bohr_radius.to("angstrom").value)    # e^2/(4*pi*epsilon_0) in eV*angstrom
SWINGS = 1 / (4 * floats.pi ** 2 * float(atomic_mass.value)) * 1e-24                # N/m for each atomic mass unit in THz^2
WARM = float(planck_constant.value / boltzmann_constant.value) * 1e12               # a THz in kelvin
GAS = float(boltzmann_constant.value * avogadro_constant.value)
_SIX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))                                # the parts of a symmetric 3 x 3 matrix
SCALED = 7                                                                         # closer to the middle of the zone than 2^-7, sound has one speed


class LatticeVibrations(Waves):
    """The vibrations of a crystal, whose quanta are phonons.

    Parameters
    ----------
    crystal : Crystal or tuple
        The crystal. Or ``(lattice, places)`` for chains and flat crystals, where the lattice is a number or two vectors, and the places of the atoms are parts of them.
    springs : list or dict
        How stiff the springs to the closest neighbors, the next ones and so on are, in N/m. Each is a number, or a pair (along the bond, across it). A dict ``{(symbol, symbol): list}`` has its own
        list for each pair of elements, and counts the distances between those alone.
    masses : list or dict, optional
        The mass of each atom in atomic mass units. Elements have their own by default.
    charges : list or dict, optional
        The charges of the atoms in elementary charges, for crystals of ions. They add the electric forces between all of them.

    Raises
    ------
    ValueError
        If a mass is missing, or the charges don't add up to 0.

    See Also
    --------
    LatticeVibrations.from_potential : Springs from a potential.
    LatticeVibrations.chain : Atoms in a row.
    debye_heat_capacity : All frequencies up to a highest one, as if sound had one speed.
    MolecularVibrations : The same for molecules.

    Notes
    -----
    Atoms move only a little, so the forces are straight (the harmonic approximation). Then phonons don't feel each other, and the crystal doesn't expand with heat. Frequencies are in THz, and below 0
    stands for an imaginary one: the crystal falls into another shape. Everything is worked out with ordinary 16-digit numbers.

    With charges, the frequencies jump in the middle of the zone: waves along their direction have an electric field of their own, but at exactly 0 there is none. So ``frequencies("G")`` are those
    across, and the higher one is right beside it (Lyddane, Sachs and Teller, 1941).

    Examples
    --------
    Copper with one number, the spring between neighbors. Measured are 7.3 THz and 343 K:

    >>> copper = LatticeVibrations(Crystal("Cu"), [27.5])
    >>> [round(f, 2) for f in copper.frequencies("X")]
    [5.14, 5.14, 7.27]
    >>> f"{copper.heat_capacity(100):.3}", f"{copper.debye_temperature():.3}"
    ('15.9 J/(mol K)', '366 K')
    """

    _label = "frequency in THz"

    def __init__(self, crystal, springs, masses=None, charges=None):
        self._set(crystal, masses)
        d, shown = self._d, self._symbols
        if isinstance(springs, dict):
            lists = {tuple(sorted(pair)): [_stiff(s) for s in (given if isinstance(given, list) else [given])] for pair, given in springs.items()}
            for pair in lists:
                if any(s not in shown for s in pair):
                    raise ValueError(f"there is no pair {pair} in this crystal")
            count = most = max(map(len, lists.values()))
            while True:
                found = neighbor_shells(self._vectors, d, self._places, count)
                own = {pair: sorted({n for i, k, _, _, n in found if tuple(sorted((shown[i], shown[k]))) == pair}) for pair in lists}
                if all(len(own[pair]) >= len(given) for pair, given in lists.items()):
                    break
                count += most
            for i, k, way, _, n in found:
                pair = tuple(sorted((shown[i], shown[k])))
                if pair in lists and own[pair].index(n) < len(lists[pair]):
                    self._bind(i, k, way, *lists[pair][own[pair].index(n)])
        else:
            given = [_stiff(s) for s in (springs if isinstance(springs, list) else [springs])]
            for i, k, way, _, n in neighbor_shells(self._vectors, d, self._places, len(given)) if given else ():
                self._bind(i, k, way, *given[n])
        self._charge(charges)

    def _set(self, crystal, masses):
        if isinstance(crystal, Crystal):
            self._frame(crystal.lattice)
            self._symbols, self._places = [s for s, _ in crystal._atoms], crystal._places()
        else:
            if isinstance(crystal, CrystalLattice) or not isinstance(crystal, (tuple, list)) or len(crystal) != 2:
                raise ValueError("this needs a Crystal, or (lattice, places)")
            lattice, places = crystal
            self._frame(lattice)
            places = [[float(_real(x, "a place")) for x in (p if hasattr(p, "__iter__") and not isinstance(p, str) else [p])] for p in places]
            if not places or any(len(p) != self._d for p in places):
                raise ValueError(f"each atom needs a place with {self._d} number{'s' if self._d > 1 else ''}")
            self._places = [combined(p + [0.0] * (3 - self._d), self._cell) for p in places]
            self._symbols = [f"atom {k}" for k in range(len(places))]
        try:
            masses = [WEIGHTS[s] for s in self._symbols] if masses is None else [masses[s] for s in self._symbols] if isinstance(masses, dict) else list(masses)
        except KeyError as missing:
            raise ValueError(f"{missing.args[0]} needs a mass") from None
        self._masses = [float(_real(m, "a mass")) for m in masses]
        if len(self._masses) != len(self._places) or min(self._masses) <= 0:
            raise ValueError("there must be one mass above 0 for each atom")
        self._bonds, self._own = [], [[[0.0] * self._d for _ in range(self._d)] for _ in self._places]
        self._q, self._shells, self._pushed = None, {}, None

    def _bind(self, i, k, way, along, across):
        """A spring between atom i and atom k that is this way from it."""
        r, d = length(way), self._d
        K = [[along * way[a] * way[b] / r ** 2 + across * ((a == b) - way[a] * way[b] / r ** 2) for b in range(d)] for a in range(d)]
        self._bonds.append((i, k, way, [[x / floats.sqrt(self._masses[i] * self._masses[k]) for x in row] for row in K]))
        for n in (i, k):
            self._own[n] = [[x + y / self._masses[n] for x, y in zip(*rows)] for rows in zip(self._own[n], K)]

    def _charge(self, charges):
        if charges is None:
            return
        if self._d != 3:
            raise ValueError("charges need a crystal with three directions")
        try:
            q = [float(_real(charges[s], "a charge")) for s in self._symbols] if isinstance(charges, dict) else [float(_real(x, "a charge")) for x in charges]
        except KeyError as missing:
            raise ValueError(f"{missing.args[0]} has no charge") from None
        if len(q) != len(self._places) or abs(sum(q)) > 1e-9 * max(map(abs, q)):
            raise ValueError("the charges must add up to 0, with one for each atom")
        if not any(q):
            return
        V = abs(dot(self._vectors[0], [self._vectors[1][1] * self._vectors[2][2] - self._vectors[1][2] * self._vectors[2][1],
                                       self._vectors[1][2] * self._vectors[2][0] - self._vectors[1][0] * self._vectors[2][2],
                                       self._vectors[1][0] * self._vectors[2][1] - self._vectors[1][1] * self._vectors[2][0]]))
        s = floats.sqrt(floats.pi) / V ** (1 / 3)
        short, near = reduced(self._vectors), []
        for i, a in enumerate(self._places):
            for k, b in enumerate(self._places[i:], i):
                for _, p in points_within(short, 4.6 / s, [x - y for x, y in zip(a, b)]):
                    way = [x + y - z for x, y, z in zip(p, b, a)]
                    r = length(way)
                    # of an atom and its copies only half, as the other half is the same with another sign
                    if r > 1e-9 and (i != k or next(x for x in way if abs(x) > 1e-9) > 0):
                        bell = 2 * s / floats.sqrt(floats.pi) * floats.exp(-s * s * r * r)
                        one = -(floats.erfc(s * r) / r + bell) / r ** 2                        # the first slope over r, and the second slope
                        two = -2 * one + 2 * s * s * bell
                        near.append((i, k, way, [(1 + (i == k)) * (-(two - one) * way[x] * way[y] / r ** 2 - one * (x == y)) for x, y in _SIX]))
        self._q, self._ewald = q, (s, V, near)
        still = self._electric([0.0] * 3)
        n = len(q)
        for i in range(n):
            total = [[sum(q[i] * q[k] * still[i][k][a][b].real for k in range(n)) * COULOMB * NEWTON / self._masses[i] for b in range(3)] for a in range(3)]
            self._own[i] = [[x - y for x, y in zip(*rows)] for rows in zip(self._own[i], total)]

    def _electric(self, k):
        """For each pair of atoms the 3 x 3 sum of -d^2(1/r) times the phase, over all cells (Ewald)."""
        (s, V, near), n = self._ewald, len(self._places)
        real = {(i, j): [0.0] * 6 for i in range(n) for j in range(i, n)}
        imag = {pair: [0.0] * 6 for pair in real}
        x, y, z = k
        for i, j, way, K in near:
            angle = x * way[0] + y * way[1] + z * way[2]
            c = floats.cos(angle)
            real[i, j] = [a + c * b for a, b in zip(real[i, j], K)]
            if i != j:
                c = floats.sin(angle)
                imag[i, j] = [a + c * b for a, b in zip(imag[i, j], K)]
        for _, g in points_within(self._up, 9.2 * s, k):
            p = g[0] - x, g[1] - y, g[2] - z
            p2 = dot(p, p)
            if p2 < 1e-20:
                continue
            size = 4 * floats.pi / V * floats.exp(-p2 / (4 * s * s)) / p2
            K = [size * p[a] * p[b] for a, b in _SIX]
            for i, j in real:
                if i == j:
                    real[i, j] = [a + b for a, b in zip(real[i, j], K)]
                else:
                    angle = dot(g, self._places[j]) - dot(g, self._places[i])
                    c = floats.cos(angle)
                    real[i, j] = [a + c * b for a, b in zip(real[i, j], K)]
                    c = floats.sin(angle)
                    imag[i, j] = [a + c * b for a, b in zip(imag[i, j], K)]
        self_part = 4 * s ** 3 / (3 * floats.sqrt(floats.pi))
        out = [[None] * n for _ in range(n)]
        for i, j in real:
            block = [[complex(real[i, j][m], imag[i, j][m]) for m in row] for row in ((0, 3, 4), (3, 1, 5), (4, 5, 2))]
            if i == j:
                for a in range(3):
                    block[a][a] -= self_part
            out[j][i] = [[c.conjugate() for c in row] for row in block]
            out[i][j] = block
        return out

    @classmethod
    def from_potential(cls, crystal, potential, reach, masses=None, charges=None):
        """The vibrations of atoms with a potential between each two of them.

        Parameters
        ----------
        crystal : Crystal
            The crystal.
        potential : function or dict
            Takes a distance in angstrom and gives an energy in eV. Or ``{(symbol, symbol): function}``, where a pair that's left out has none.
        reach : number
            How far apart two atoms can be and still count, in angstrom.
        masses, charges : optional
            As for LatticeVibrations. Charges add e^2/(4*pi*epsilon_0*r) between all ions, so leave it out of the potential.

        Returns
        -------
        LatticeVibrations
            The vibrations. ``pressure()`` says whether the crystal has the size that it wants.

        Examples
        --------
        Argon, whose atoms attract each other weakly. Measured is 92 K:

        >>> lennard_jones = lambda r: 4*Num("0.01042")*((Num("3.38")/r)**12 - (Num("3.38")/r)**6)
        >>> argon = LatticeVibrations.from_potential(Crystal.structure("fcc", "Ar", "5.311"), lennard_jones, 12)
        >>> f"{argon.debye_temperature():.2}", [round(f, 2) for f in argon.frequencies("L")]
        ('82 K', [0.81, 0.81, 1.75])
        """
        if not isinstance(crystal, Crystal):
            raise ValueError("this needs a Crystal")
        made = cls(crystal, [], masses, charges)
        reach, pairs, slopes = float(_real(reach, "the reach")), {}, {}
        if not callable(potential):
            for (a, b), f in potential.items():
                pairs[a, b] = pairs[b, a] = f
        push = 0.0
        for i, a in enumerate(made._places):
            for k, b in enumerate(made._places[i:], i):
                f = potential if callable(potential) else pairs.get((made._symbols[i], made._symbols[k]))
                if f is None:
                    continue
                for cell, p in points_within(made._vectors, reach, [x - y for x, y in zip(a, b)]):
                    if i == k and next((c for c in cell if c), 0) <= 0:
                        continue
                    way = [x + y - z for x, y, z in zip(p, b, a)]
                    r = length(way)
                    key = id(f), round(r, 10)
                    if key not in slopes:
                        slopes[key] = _slopes(f, r)
                    one, two = slopes[key]
                    push -= one * r
                    made._bind(i, k, way, two * NEWTON, one / r * NEWTON)
        V = float(crystal.lattice.volume)
        if made._q:
            push += float(crystal.madelung_energy(made._q).value)
        made._pushed = push / (3 * V) * NEWTON * 10
        return made

    def pressure(self):
        """The pressure that holds a crystal from ``from_potential`` at its size, without the swings. Above 0 it wants to get larger.

        >>> repel = lambda r: 1000*exp(-r/Num("0.32"))
        >>> LatticeVibrations.from_potential(Crystal("NaCl"), {("Na", "Cl"): repel}, 3, charges={"Na": 1, "Cl": -1}).pressure().to("GPa") < Quantity("0 GPa")
        True
        """
        if self._pushed is None:
            raise ValueError("only vibrations that are made from a potential know the pressure")
        return Quantity(_rounded(Num(self._pushed), 8, 1e-3), "GPa")

    @classmethod
    def chain(cls, masses, springs, a=1):
        """Atoms in a row that only move along it.

        Parameters
        ----------
        masses : list of number
            The masses of the atoms of one cell in atomic mass units.
        springs : list of number
            The springs from each atom to the next one in N/m, the last one to the next cell.
        a : number, str or Quantity, optional
            The length of a cell in angstrom.

        Returns
        -------
        LatticeVibrations
            The vibrations.

        Raises
        ------
        ValueError
            If there isn't one spring for each mass.

        Examples
        --------
        >>> chain = LatticeVibrations.chain([1, 2], [10, 10])
        >>> [round(f, 3) for f in chain.frequencies("X")]                         # a gap between two kinds of vibrations
        [12.351, 17.467]
        """
        masses, springs = list(masses), [float(_real(s, "a spring")) for s in springs]
        n = len(masses)
        if len(springs) != n or not n:
            raise ValueError("there must be one spring for each mass")
        made = cls.__new__(cls)
        made._set((a, [Num(k) / n for k in range(n)]), masses)
        step = float(made._vectors[0][0]) / n
        for i, K in enumerate(springs):
            made._bind(i, (i + 1) % n, [step, 0.0, 0.0], K, 0.0)
        return made

    def __repr__(self):
        n = len(self._places)
        return f"<LatticeVibrations: {n} atom{'s' if n > 1 else ''} in each cell, {n * self._d} branch{'es' if n * self._d > 1 else ''}>"

    # ----- at one wave vector -----

    def _matrix(self, k):
        d, n = self._d, len(self._places)
        D = [[0j] * (d * n) for _ in range(d * n)]
        for i, K in enumerate(self._own):
            for a in range(d):
                for b in range(d):
                    D[d * i + a][d * i + b] += K[a][b]
        for i, j, way, K in self._bonds:
            angle = k[0] * way[0] + k[1] * way[1] + k[2] * way[2]
            turn = complex(floats.cos(angle), floats.sin(angle))
            for a in range(d):
                for b in range(d):
                    x = K[a][b] * turn
                    D[d * i + a][d * j + b] -= x
                    D[d * j + b][d * i + a] -= x.conjugate()
        if self._q:
            E = self._electric(k)
            for i in range(n):
                for j in range(n):
                    c = self._q[i] * self._q[j] * COULOMB * NEWTON / floats.sqrt(self._masses[i] * self._masses[j])
                    for a in range(3):
                        for b in range(3):
                            D[3 * i + a][3 * j + b] += c * E[i][j][a][b]
        return D

    def _values(self, k):
        return self._rooted(hermitian_values(self._matrix(k)))

    def _rooted(self, values):
        size = 1e-13 * max(max(K[a][a] for a in range(self._d)) for K in self._own)
        return [0.0 if abs(x) < size else floats.sqrt(x * SWINGS) if x > 0 else -floats.sqrt(-x * SWINGS) for x in values]

    def frequencies(self, k):
        """The frequencies for a wave vector or a point with a name, the lowest first, in THz. Below 0 stands for an imaginary one.

        >>> [round(f, 3) for f in LatticeVibrations(("2", [0]), [10], [1]).frequencies("X")]
        [24.702]
        """
        return [_rounded(Num(x), 10, self._size()) for x in self._values(self._wave(k))]

    def modes(self, k):
        """How the atoms move in each vibration.

        Parameters
        ----------
        k : str, number or list
            The wave vector in 1/angstrom, or the name of a point.

        Returns
        -------
        list of (Num, list of Vector)
            The frequency in THz, and the swing of each atom. Complex numbers mean that some are late. The squares of all swings add up to 1.

        Examples
        --------
        >>> [[round(u[0], 4) for u in swings] for _, swings in LatticeVibrations.chain([1, 1], [10, 20]).modes("G")]
        [[0.7071, 0.7071], [0.7071, -0.7071]]
        """
        values, vectors = hermitian_states(self._matrix(self._wave(k)))
        d, out = self._d, []
        for f, v in zip(self._rooted(values), vectors):
            v = [x / floats.sqrt(self._masses[n // d]) for n, x in enumerate(v)]
            r = floats.sqrt(sum([abs(x) ** 2 for x in v]))
            v = [x / r for x in neat_phase(v)]
            v = [_rounded(Num(x.real), 10, 1) + _rounded(Num(0, x.imag), 10, 1) for x in v]
            out.append((_rounded(Num(f), 10, self._size()), [Vector(*v[n:n + d]) for n in range(0, len(v), d)]))
        return out

    def group_velocity(self, k, branch=0):
        """How fast a packet of such waves moves, as a Vector in m/s. In the middle of the zone use ``sound_speeds``.

        >>> chain = LatticeVibrations.chain([1], [10])
        >>> chain.group_velocity("X")                                                # a standing wave
        Vector(0)
        """
        k, branch = self._wave(k), _count_of(branch, "branch")
        if branch >= len(self._places) * self._d:
            raise ValueError(f"there are only {len(self._places) * self._d} branches")
        if not any(k):
            raise ValueError("the frequencies have a corner there. Use sound_speeds")
        return Vector(*(_rounded(Num(x * 200 * floats.pi), 7, self._size() * 200) for x in self._slope(self._values, k, branch)))

    def sound_speeds(self, direction=1):
        """The speeds of long waves in a direction, the slowest first.

        Parameters
        ----------
        direction : list or number, optional
            The direction. A chain has only one.

        Returns
        -------
        list of Quantity
            One for each direction in which atoms can move. In the symmetric directions the fastest is the one along.

        Examples
        --------
        Nearly those that are measured in copper, 2.9 and 4.3 km/s:

        >>> [f"{v.to('km/s'):.2}" for v in LatticeVibrations(Crystal("Cu"), [27.5]).sound_speeds([1, 0, 0])]
        ['2.9 km/s', '2.9 km/s', '4.1 km/s']
        """
        way = self._wave(direction)
        if not length(way):
            raise ValueError("the direction can't be 0")
        q = self._step() / length(way)
        one, two = (self._values([x * q * c for x in way]) for c in (1, 2))
        unit = 200 * floats.pi / (q * length(way))
        return [Quantity(_rounded(Num((4 * a - b / 2) / 3 * unit), 6), "m/s") for a, b in zip(one[:self._d], two)]

    def is_stable(self, points=None):
        """Whether no frequency on a grid is imaginary, so that the crystal keeps its shape.

        >>> LatticeVibrations(Crystal("Fe"), [20]).is_stable(), LatticeVibrations(Crystal("Fe"), [20, 10]).is_stable()
        (False, True)
        """
        values = self._grid(self._few_points(points))[2]
        # a frequency of 0 away from the middle means that nothing holds the atoms in this wave
        return all(v[0] > 1e-5 * self._size() for v in values[1:]) and values[0][0] >= -1e-5 * self._size()

    # ----- all together -----

    def density_of_states(self, points=None):
        """How many vibrations there are at each frequency, for each THz and each cell.

        Parameters
        ----------
        points : int, optional
            How many points the grid has in each direction. By default 600, 60 or 16 for one, two or three directions.

        Returns
        -------
        DensityOfStates
            A function of the frequency. All together it has one vibration for each direction in which each atom can move.

        Examples
        --------
        >>> dos = LatticeVibrations(Crystal("Cu"), [27.5]).density_of_states()
        >>> dos.count(8), round(dos.highest, 2)
        (3, 7.27)
        """
        _, parts, values = self._grid(self._points_for(points))
        return DensityOfStates(self._d, parts, values, 1)

    def _shell(self, n, shares=False):
        """[(weight, frequencies, share of each atom in each)] of the waves that are between 2^-(n+1) and 2^-n of the way from the middle to the edge of the zone. Gauss's points in cones around the
        middle see that sound goes straight up from there."""
        if n > SCALED:                                           # sound halves its frequency
            down = 0.5 ** (n - SCALED)
            return [(w * down ** self._d, [f * down if b < self._d else f for b, f in enumerate(v)], s) for w, v, s in self._shell(SCALED, shares)]
        if (n, shares) not in self._shells:
            d, out = self._d, []
            far, wide = _gauss(6), _gauss(6 if d == 3 else 16)
            for axis in range(d):
                for t, wt in far:
                    t = 0.5 ** n * (0.75 + t / 4)
                    for others in product(wide, repeat=d - 1):
                        places = [x for x, _ in others]
                        places.insert(axis, 1.0)
                        w = wt * 0.5 ** n / 4 * t ** (d - 1) * floats.prod([x for _, x in others]) * 0.5 ** (d - 1)
                        k = combined([t / 2 * x for x in places] + [0.0] * (3 - d), self._up)
                        if shares and len(self._places) > 1:
                            values, vectors = hermitian_states(self._matrix(k))
                            found = self._rooted(values), [[sum([abs(x) ** 2 for x in v[i:i + d]]) for i in range(0, len(v), d)] for v in vectors]
                        else:
                            found = self._values(k), [[1.0]] * d
                        if found[0][0] <= 0:
                            raise ValueError("some vibrations have no frequency, so this crystal isn't stable. More springs, or some across the bonds, can hold it")
                        out.append((w, *found))
            self._shells[n, shares] = out
        return self._shells[n, shares]

    def _sum(self, rule, bound, start=0):
        """The mean over all waves of the sum of rule(frequency). bound(volume, n) says how much the waves inside of shell n can still add."""
        total = 0.0
        for n in range(start, 60):
            total += sum([w * sum([rule(f) for f in v]) for w, v, _ in self._shell(n)])
            if bound(0.5 ** (self._d * (n + 1)), n) <= 1e-9 * abs(total):
                break
        return total

    def _per_atom(self, rule, T, size):
        return self._sum(lambda f: rule(f * WARM / T), lambda volume, n: volume * size * self._d * len(self._places)) / len(self._places)

    def heat_capacity(self, temperature):
        """The heat capacity of the vibrations for a mole of atoms, at constant volume. The temperature is in K.

        >>> copper = LatticeVibrations(Crystal("Cu"), [27.5])
        >>> [f"{copper.heat_capacity(T):.3}" for T in (10, 50, 300)]                 # measured: 0.056, 6.2 and 24.5 J/(mol K), some of it from electrons
        ['0.0416 J/(mol K)', '6.03 J/(mol K)', '23.6 J/(mol K)']
        """
        return Quantity(_rounded(Num(self._heat(_kelvin(temperature)) * GAS), 8), "J/(mol K)")

    def _heat(self, T):
        return self._per_atom(_heat_rule, T, 1.0)

    def zero_point_energy(self):
        """The energy of the vibrations at absolute zero, for a mole of atoms. Quantum mechanics doesn't let atoms rest."""
        half = self._sum(lambda f: f / 2, lambda volume, n: volume * self._size()) / len(self._places)
        return Quantity(_rounded(Num(half * WARM * GAS / 1000), 8), "kJ/mol")

    def energy(self, temperature):
        """The energy of the vibrations for a mole of atoms, with the one at absolute zero.

        >>> f"{LatticeVibrations(Crystal('Cu'), [27.5]).energy(300):.3}"
        '7.9 kJ/mol'
        """
        T = _kelvin(temperature)
        warm = self._per_atom(lambda x: x / floats.expm1(x) if x < 700 else 0.0, T, 1.0) * T * GAS / 1000
        return Quantity(_rounded(Num(warm) + self.zero_point_energy().value, 8), "kJ/mol")

    def entropy(self, temperature):
        """The entropy of the vibrations for a mole of atoms.

        >>> f"{LatticeVibrations(Crystal('Cu'), [27.5]).entropy(298.15):.3}"          # measured: 33.2
        '32.4 J/(mol K)'
        """
        rule = lambda x: x / floats.expm1(x) - floats.log(-floats.expm1(-x)) if x < 700 else 0.0
        return Quantity(_rounded(Num(self._per_atom(rule, _kelvin(temperature), 30.0) * GAS), 8), "J/(mol K)")

    def free_energy(self, temperature):
        """The free energy E - T*S of the vibrations for a mole of atoms, with the energy at absolute zero."""
        return Quantity(_rounded(self.energy(temperature).value - Num(_kelvin(temperature)) * self.entropy(temperature).value / 1000, 7), "kJ/mol")

    def debye_temperature(self, temperature=None):
        """The temperature that Debye's simpler model needs to have the same heat capacity.

        Parameters
        ----------
        temperature : number, str or Quantity, optional
            Where they should be the same, in K. By default near absolute zero, where only sound counts and Debye's model is exact.

        Returns
        -------
        Quantity
            In K. If Debye were right it would be the same for all temperatures.

        Raises
        ------
        ValueError
            If the crystal doesn't have three directions.

        Examples
        --------
        >>> copper = LatticeVibrations(Crystal("Cu"), [27.5])
        >>> [f"{copper.debye_temperature(T):.3}" for T in (5, 30, 300)]
        ['364 K', '321 K', '318 K']
        """
        if self._d != 3:
            raise ValueError("this needs a crystal with three directions")
        highest = self._size() * WARM
        if temperature is None:
            T = highest / 3000
            # Debye's law: 12*pi^4/5*(T/theta)^3 for each atom
            return Quantity(_rounded(Num(T * (12 * floats.pi ** 4 / 5 / self._heat(T)) ** (1 / 3)), 6), "K")
        T = _kelvin(temperature)
        aim, low, high = self._heat(T), 0.0, 20 * highest
        for _ in range(60):
            middle = (low + high) / 2
            if _debye(middle / T) > aim:
                low = middle
            else:
                high = middle
        return Quantity(_rounded(Num(middle), 5), "K")

    def mean_square_displacement(self, temperature, atom=0):
        """How far an atom is from its place on average, squared.

        Parameters
        ----------
        temperature : number, str or Quantity
            The temperature in K.
        atom : int, optional
            Which atom of the cell.

        Returns
        -------
        Quantity
            The mean of x^2 + y^2 + z^2 in angstrom^2. Diffraction gives B = 8*pi^2/3 times this. Crystals melt at about the point where its root is a tenth of the distance to the neighbors (Lindemann).

        Raises
        ------
        ValueError
            In one or two directions. There it's infinite, so long chains and flat crystals have no true order (Peierls, 1935).

        Examples
        --------
        >>> copper = LatticeVibrations(Crystal("Cu"), [27.5])
        >>> round(8*pi()**2/3 * copper.mean_square_displacement(293).value, 2)        # measured: about 0.55
        0.5
        """
        if self._d != 3:
            raise ValueError("this is infinite for chains and flat crystals")
        T, atom = _kelvin(temperature, True), _count_of(atom, "atom")
        if atom >= len(self._places):
            raise ValueError(f"there are only {len(self._places)} atoms in a cell")
        total = 0.0
        for n in range(60):
            part = 0.0
            for w, values, shares in self._shell(n, True):
                for f, share in zip(values, shares):
                    x = f * WARM / T / 2 if T else 400.0
                    part += w * share[atom] / f * (1 / floats.tanh(x) if x < 20 else 1.0)
            total += part
            if part < 1e-9 * total:
                break
        unit = float(planck_constant.value) / (8 * floats.pi ** 2 * float(atomic_mass.value) * self._masses[atom] * 1e12) * 1e20
        return Quantity(_rounded(Num(total * unit), 7), "angstrom^2")


def _stiff(s):
    along, across = s if isinstance(s, (tuple, list)) else (s, 0)
    return float(_real(along, "a spring")), float(_real(across, "a spring"))


def _kelvin(T, zero=False):
    return float(_in(T, "K", "the temperature", zero))


def _slopes(f, r):
    """The first and second derivative of a potential, by differences with many digits."""
    r, h = Num(r), Num("1e-10")
    a, b, c = (Num(f(x)) for x in (r - h, r, r + h))
    return float((c - a) / (2 * h)), float((a + c - 2 * b) / (h * h))


def _gauss(n):
    from ..calculus.quadrature import gauss_rule
    if n not in _GAUSS:
        _GAUSS[n] = [(float(x), float(w)) for x, w in zip(*gauss_rule("legendre", n))]
    return _GAUSS[n]


_GAUSS = {}


def _heat_rule(x):
    if x > 700:
        return 0.0
    return (x / 2 / floats.sinh(x / 2)) ** 2 if x > 1e-6 else 1.0


def _debye(x):
    """The heat capacity of Debye's model for each atom and Boltzmann's constant."""
    if x < 1e-6:
        return 3.0
    top, total = min(x, 60.0), 0.0
    parts = 1 + int(top / 4)
    for n in range(parts):
        for t, w in _gauss(16):
            y = top * (n + (1 + t) / 2) / parts
            total += w * top / parts / 2 * y * y * _heat_rule(y)
    return 9 * total / x ** 3
