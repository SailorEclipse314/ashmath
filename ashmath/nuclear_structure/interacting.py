"""The shell model with forces between the outer protons and neutrons: all ways to put them on the orbits, mixed."""

from functools import lru_cache
from itertools import combinations

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import eigen
from ..representation_theory.angular_momentum import clebsch_gordan
from ..stochastic_processes.chances import _count_of
from .orbits import half, orbit, spin

__all__ = ["InteractingShells", "NuclearLevel", "surface_delta_interaction"]


@lru_cache(maxsize=None)
def _clebsch(a, b, c, x, y):
    """With twice all numbers, as a float."""
    if abs(x) > a or abs(y) > b or abs(x + y) > c or not abs(a - b) <= c <= a + b or (a + b + c) % 2:
        return 0.0
    return float(clebsch_gordan(*(Num(k) / 2 for k in (a, b, c, x, y, x + y))))


def surface_delta_interaction(orbits, strength=1, isoscalar=None):
    """A force between particles that only meet at the surface of the nucleus, as the numbers that `InteractingShells` needs.

    Parameters
    ----------
    orbits : list of str
        Such as ["1d5/2", "2s1/2"].
    strength : number, optional
        For pairs with the isospin 1, such as two neutrons. In nuclei it's about 25/A MeV.
    isoscalar : number, optional
        For pairs with the isospin 0. By default the same.

    Returns
    -------
    dict
        ``{(a, b, c, d, J, T): number}`` for the pairs (a, b) and (c, d) with the spin J and the isospin T.

    See Also
    --------
    InteractingShells : What to do with them.

    Notes
    -----
    All radial integrals are taken to be equal (Moszkowski and Green, 1965). Two equal particles in one orbit gain (2j + 1)/2 times the strength if they make a pair with J = 0.

    Examples
    --------
    >>> force = surface_delta_interaction(["1f7/2"])
    >>> [round(force["1f7/2", "1f7/2", "1f7/2", "1f7/2", J, 1], 4) for J in (0, 2, 4, 6)]
    [-4, -0.9524, -0.4675, -0.2331]
    """
    names = [str(name) for name in orbits]
    data = {name: orbit(name) for name in names}
    one = float(_real(strength, "the strength"))
    zero = one if isoscalar is None else float(_real(isoscalar, "the strength"))
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i:]]
    out = {}
    for k, (a, b) in enumerate(pairs):
        for c, d in pairs[k:]:
            (na, la, ja), (nb, lb, jb), (nc, lc, jc), (nd, ld, jd) = (data[x] for x in (a, b, c, d))
            if (la + lb + lc + ld) % 2:
                continue
            for J in range(max(abs(ja - jb), abs(jc - jd)) // 2, min(ja + jb, jc + jd) // 2 + 1):
                for T, size in ((0, zero), (1, one)):
                    if a == b and (J + T) % 2 == 0 or c == d and (J + T) % 2 == 0:
                        continue
                    root = floats.sqrt((ja + 1) * (jb + 1) * (jc + 1) * (jd + 1) / ((1 + (a == b)) * (1 + (c == d))))
                    first = _clebsch(jb, ja, 2 * J, -1, 1) * _clebsch(jd, jc, 2 * J, -1, 1) * (1 - (-1) ** (la + lb + J + T)) * (-1) ** ((jb + jd) // 2 + lb + ld)
                    second = _clebsch(jb, ja, 2 * J, 1, 1) * _clebsch(jd, jc, 2 * J, 1, 1) * (1 + (-1) ** T)
                    value = size * (-1) ** (na + nb + nc + nd) * root / (2 * (2 * J + 1)) * (first - second)
                    if abs(value) > 1e-14:
                        out[a, b, c, d, J, T] = _rounded(Num(value), 14)
    return out


class NuclearLevel:
    """One level of a nucleus: its energy, spin, parity and isospin.

    See Also
    --------
    InteractingShells : Where it comes from.

    Examples
    --------
    >>> level = InteractingShells(["1f7/2"], [0], surface_delta_interaction(["1f7/2"]), neutrons=2).levels[0]
    >>> level, level.J, level.T
    (NuclearLevel('0+', T=1, -4), 0, 1)
    """

    def __init__(self, energy, J, T, parity, vector):
        self.energy, self._J, self._T, self.parity, self._vector = energy, J, T, parity, vector

    @property
    def J(self):
        """The spin."""
        return spin(self._J)

    @property
    def T(self):
        """The isospin: (N - Z)/2 or more."""
        return spin(self._T)

    @property
    def name(self):
        """The spin with the parity, such as "7/2-"."""
        return f"{half(self._J)}{'+' if self.parity > 0 else '-'}"

    def __repr__(self):
        return f"NuclearLevel({self.name!r}, T={half(self._T)}, {float(self.energy):.5g})"


class InteractingShells:
    """Protons and neutrons outside of a closed core, with any force between two of them.

    Parameters
    ----------
    orbits : list of str
        The orbits outside of the core, such as ["1d5/2", "2s1/2", "1d3/2"].
    energies : list of number
        The energy of one particle on each.
    interaction : dict
        ``{(a, b, c, d, J, T): number}``, the matrix elements of the force between normalized pairs (a, b) and (c, d) with the spin J and the isospin T. What is left out is 0. Each
        needs only one of the two orders of its pairs.
    protons, neutrons : int, optional
        How many there are outside of the core.
    most : int, optional
        The largest number of ways to put them that it works with.

    Raises
    ------
    ValueError
        If an entry doesn't fit the orbits, if a pair of equal orbits has a J and T that can't be, or if there are too many ways.

    See Also
    --------
    surface_delta_interaction : A simple force.
    NuclearShells : Without a force.
    PairingModel : Only the part that makes pairs, for many more particles.

    Notes
    -----
    It uses all ways with the spin 0 or 1/2 along one axis, so each level comes once. Numbers are ordinary 16-digit ones.

    Examples
    --------
    Calcium-42 to 44 have neutrons in 1f7/2. The pair with J = 0 is far below the others:

    >>> force = surface_delta_interaction(["1f7/2"], "0.6")
    >>> InteractingShells(["1f7/2"], ["-8.36"], force, neutrons=2).levels
    [NuclearLevel('0+', T=1, -19.12), NuclearLevel('2+', T=1, -17.291), NuclearLevel('4+', T=1, -17.001), NuclearLevel('6+', T=1, -16.86)]
    >>> InteractingShells(["1f7/2"], ["-8.36"], force, neutrons=3).ground_state()
    NuclearLevel('7/2-', T=3/2, -27.48)
    """

    def __init__(self, orbits, energies, interaction, protons=0, neutrons=0, most=1500):
        self.orbits = [str(x) for x in orbits]
        shells = [orbit(x) for x in self.orbits]
        if len(set(shells)) != len(shells) or len(energies) != len(shells) or not shells:
            raise ValueError("this needs different orbits, and one energy for each")
        self._e = [float(_real(x, "an energy")) for x in energies]
        self.protons, self.neutrons = _count_of(protons, "protons"), _count_of(neutrons, "neutrons")
        self._force = self._read(interaction, shells)
        # one place for each orbit, direction and kind: (orbit, 2m, 1 for neutrons and -1 for protons)
        self._places = [(k, m, t) for t in (1, -1) for k, (_, _, j) in enumerate(shells) for m in range(-j, j + 1, 2)]
        self._shells, half_way = shells, len(self._places) // 2
        if max(self.protons, self.neutrons) > half_way:
            raise ValueError("there are too many particles for these orbits")
        states = self._states((self.protons + self.neutrons) % 2, self.protons, self.neutrons, most)
        self._solve(states)

    def __repr__(self):
        return f"<InteractingShells: {self.protons} protons and {self.neutrons} neutrons on {', '.join(self.orbits)}>"

    def _read(self, interaction, shells):
        out = {}
        for key, value in interaction.items():
            if len(key) != 6:
                raise ValueError("each key must be (a, b, c, d, J, T)")
            try:
                a, b, c, d = (self.orbits.index(str(x)) for x in key[:4])
            except ValueError:
                raise ValueError(f"{key} has an orbit that isn't in the list") from None
            J, T, value = int(key[4]), int(key[5]), float(_real(value, "a matrix element"))
            for x, y in ((a, b), (c, d)):
                if not abs(shells[x][2] - shells[y][2]) <= 2 * J <= shells[x][2] + shells[y][2] or T not in (0, 1) or x == y and (J + T) % 2 == 0:
                    raise ValueError(f"{key}: this pair can't have that J and T")
            for (x, y, s), (z, w, t) in ((p, q) for p in self._both(a, b, J, T, shells) for q in self._both(c, d, J, T, shells)):
                out[x, y, z, w, J, T] = out[z, w, x, y, J, T] = value * s * t
        return out

    @staticmethod
    def _both(a, b, J, T, shells):
        """(a, b) and (b, a) with the sign that swapping them gives."""
        if a == b:
            return [(a, b, 1)]
        return [(a, b, 1), (b, a, -(-1) ** ((shells[a][2] + shells[b][2]) // 2 + J + 1 + T))]

    def _states(self, M, protons, neutrons, most):
        """All ways to fill the places with the spin M/2 along the axis, as sets of bits."""
        half_way = len(self._places) // 2
        sides = []
        for count, start in ((neutrons, 0), (protons, half_way)):
            found = {}
            if floats.comb(half_way, count) > 200000:
                raise ValueError("there are too many ways to put the particles")
            for chosen in combinations(range(start, start + half_way), count):
                m = sum(self._places[k][1] for k in chosen)
                found.setdefault(m, []).append(sum(1 << k for k in chosen))
            sides.append(found)
        total = sum(len(x) * len(sides[1].get(M - m, ())) for m, x in sides[0].items())
        if total > most:
            raise ValueError(f"there are {total} ways to put the particles, more than {most}")
        return [x | y for m, xs in sides[0].items() for x in xs for y in sides[1].get(M - m, ())]

    def _pair_force(self):
        """{(i, j): [(k, l, value)]} for places i < j and k < l, with the sign for swapped particles in it."""
        places, shells = self._places, self._shells
        by_sum = {}
        for i, j in combinations(range(len(places)), 2):
            by_sum.setdefault((places[i][1] + places[j][1], places[i][2] + places[j][2]), []).append((i, j))
        table = {}
        entries = {}
        for (a, b, c, d, J, T), v in self._force.items():
            entries.setdefault((a, b, c, d), []).append((J, T, v))
        for pairs in by_sum.values():
            for i, j in pairs:
                (a, ma, ta), (b, mb, tb) = places[i], places[j]
                row = []
                for k, l in pairs:
                    (c, mc, tc), (d, md, td) = places[k], places[l]
                    total = 0.0
                    for J, T, v in entries.get((a, b, c, d), ()):
                        x = _clebsch(shells[a][2], shells[b][2], 2 * J, ma, mb) * _clebsch(1, 1, 2 * T, ta, tb)
                        if x:
                            total += v * x * _clebsch(shells[c][2], shells[d][2], 2 * J, mc, md) * _clebsch(1, 1, 2 * T, tc, td)
                    if total:
                        row.append((k, l, total * floats.sqrt((1 + (a == b)) * (1 + (c == d)))))
                if row:
                    table[i, j] = row
        return table

    def _solve(self, states):
        where, n = {s: k for k, s in enumerate(states)}, len(states)
        if not n:
            raise ValueError("there is no way to put them")
        force, H = self._pair_force(), [[0.0] * n for _ in range(n)]
        for s, column in where.items():
            filled = [k for k in range(len(self._places)) if s >> k & 1]
            H[column][column] += sum(self._e[self._places[k][0]] for k in filled)
            for i, j in combinations(filled, 2):
                rest = s ^ 1 << i ^ 1 << j
                sign = _passed(s, i) + _passed(s, j) - 1
                for k, l, v in force.get((i, j), ()):
                    if not rest & (1 << k | 1 << l):
                        new = rest | 1 << k | 1 << l
                        H[where[new]][column] += v * (-1) ** (sign + _passed(new, k) + _passed(new, l) - 1)
        # Adding a little of J^2 and T^2 tells levels apart that have the same energy by chance.
        size = max(1e-3, max(sum(abs(c) for c in row) for row in H))
        turn, swap = (self._raised(states, up) for up in (self._turned, self._swapped))
        M, tz = (self.protons + self.neutrons) % 2, abs(self.neutrons - self.protons)
        more = [(turn, 1.234567e-3 * size, M), (swap, 1.37713e-2 * size, tz)]
        for up, weight, _ in more:
            columns = {}
            for a, row in enumerate(up):
                for new, c in row.items():
                    columns.setdefault(new, []).append((a, c))
            for found in columns.values():
                for a, c in found:
                    for b, d in found:
                        H[a][b] += weight * c * d
        values, vectors = eigen(H)
        out = []
        parities = {k: sum(self._shells[self._places[p][0]][1] for p in range(len(self._places)) if s >> p & 1) % 2 for s, k in where.items()}
        for value, v in zip(values, vectors):
            spins = []
            for up, weight, low in more:
                moved = {}
                for c, row in zip(v, up):
                    for new, d in row.items():
                        moved[new] = moved.get(new, 0.0) + c * d
                square = sum(c * c for c in moved.values())                    # J(J + 1) - M(M + 1)
                twice = round(floats.sqrt(max(0.0, 4 * square + (low + 1) ** 2)) - 1)
                value -= weight * (twice * (twice + 2) - low * (low + 2)) / 4
                spins.append(twice)
            heaviest = max(range(n), key=lambda k: abs(v[k]))
            out.append(NuclearLevel(_rounded(Num(value), 11, size), *spins, -1 if parities[heaviest] else 1, v))
        self.count = n
        self.levels = sorted(out, key=lambda level: level.energy)

    def _raised(self, states, steps):
        """For each state {new state: number} after making the spin or the isospin along the axis larger by 1."""
        out = []
        for s in states:
            row = {}
            for k in range(len(self._places)):
                if s >> k & 1:
                    for new, c in steps(k):
                        if not s >> new & 1:
                            rest = s ^ 1 << k
                            row[rest | 1 << new] = row.get(rest | 1 << new, 0.0) + c * (-1) ** (_passed(s, k) + _passed(rest, new))
            out.append(row)
        return out

    def _turned(self, k):
        a, m, t = self._places[k]
        j = self._shells[a][2]
        return [(k + 1, floats.sqrt((j - m) * (j + m + 2) / 4))] if m < j else []

    def _swapped(self, k):
        """Towards more of the kind that there is more of."""
        half_way, t = len(self._places) // 2, self._places[k][2]
        if self.neutrons >= self.protons:
            return [(k - half_way, 1.0)] if t < 0 else []
        return [(k + half_way, 1.0)] if t > 0 else []

    def ground_state(self):
        """The lowest level."""
        return self.levels[0]

    def excitation_energies(self):
        """[(name, energy above the lowest level)], such as ("2+", 1.5)."""
        return [(x.name, _rounded(x.energy - self.levels[0].energy, 10)) for x in self.levels]

    def occupations(self, level=0):
        """How many particles are on each orbit on average, as {orbit: (protons, neutrons)}.

        >>> shells = InteractingShells(["1d5/2", "2s1/2"], [0, 1], surface_delta_interaction(["1d5/2", "2s1/2"]), neutrons=2)
        >>> {name: round(n, 3) for name, (p, n) in shells.occupations().items()}
        {'1d5/2': 1.756, '2s1/2': 0.244}
        """
        v = self.levels[level]._vector
        out = {name: [0.0, 0.0] for name in self.orbits}
        states = self._states((self.protons + self.neutrons) % 2, self.protons, self.neutrons, len(v))
        for c, s in zip(v, states):
            for k, (a, _, t) in enumerate(self._places):
                if s >> k & 1:
                    out[self.orbits[a]][t > 0] += c * c
        return {name: tuple(_rounded(Num(x), 9, 1) for x in both) for name, both in out.items()}


def _passed(s, k):
    """How many filled places come before k."""
    return bin(s & (1 << k) - 1).count("1")
