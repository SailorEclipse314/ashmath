"""Pairs of protons or neutrons, in the way of superconductors and exactly."""

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import eigen
from ..stochastic_processes.chances import _count_of, _positive_number

__all__ = ["PairingModel", "pairing_gap"]


class PairingModel:
    """Particles on some orbits that gain energy in pairs with opposite spins: -G for a pair that jumps from any place to any other.

    Parameters
    ----------
    levels : list
        ``[(energy, how many particles fit), ...]``, with an even number for each.
    strength : number
        G, in the same unit as the energies. In nuclei it's about 20/A MeV.
    particles : int
        How many there are, an even number.

    Raises
    ------
    ValueError
        If a number isn't even, or there are too many particles.

    See Also
    --------
    pairing_gap : From measured masses.
    WoodsSaxonNucleus.levels : Gives the levels as it is, without the names.
    InteractingShells : Any force.

    Notes
    -----
    The way of Bardeen, Cooper and Schrieffer (1957) gives a gap, but has the right number of particles only on average. ``exact_energies`` finds the states with all
    particles in pairs exactly, by going through all ways to put the pairs. With a weak force and wide steps the gap is 0, although the exact energy is always lower.

    Examples
    --------
    Ten neutrons of tin on five orbits:

    >>> tin = PairingModel([(0, 6), ("0.22", 8), ("1.9", 2), ("2.2", 4), ("2.8", 12)], "0.187", 10)
    >>> round(tin.gap, 3), [round(v, 2) for v in tin.occupations]
    (0.978, [0.71, 0.61, 0.08, 0.06, 0.04])
    >>> round(tin.energy, 3), round(tin.exact_energies()[0], 3)
    (-2.447, -3.084)
    """

    def __init__(self, levels, strength, particles):
        self.levels = [(_real(E, "an energy"), _count_of(room, "the room in a level", 2)) for E, room, *_ in levels]
        if any(room % 2 for _, room in self.levels):
            raise ValueError("the room in each level must be even")
        self.strength, self.particles = _positive_number(strength, "the strength", True), _count_of(particles, "the number of particles")
        if self.particles % 2 or self.particles > sum(room for _, room in self.levels):
            raise ValueError("the number of particles must be even and fit into the levels")
        self._e = [float(E) for E, _ in self.levels]
        self._pairs = [room // 2 for _, room in self.levels]
        self._solve()

    def __repr__(self):
        return f"<PairingModel: {self.particles} particles on {len(self.levels)} levels>"

    def _edge(self, gap):
        """The chemical potential that gives the right number of particles on average, and the energies of quasiparticles."""
        low, high = min(self._e) - 100 * (gap + 1), max(self._e) + 100 * (gap + 1)
        while True:
            middle = (low + high) / 2
            E = [floats.sqrt((e - middle) ** 2 + gap * gap) for e in self._e]
            count = sum(p * (1 - (e - middle) / max(q, 1e-300)) for e, p, q in zip(self._e, self._pairs, E))
            if high - low < 1e-14 * (1 + abs(middle)) or middle in (low, high):
                return middle, E
            low, high = (middle, high) if count < self.particles else (low, middle)

    def _solve(self):
        G, n = float(self.strength), self.particles
        self._gap, full = 0.0, n in (0, 2 * sum(self._pairs))

        def missing(gap):
            """Above 0 if the gap is too small."""
            _, E = self._edge(gap)
            return G / 2 * sum(p / q for p, q in zip(self._pairs, E)) - 1
        high = G * sum(self._pairs) + 1e-9
        if G and not full:
            low = high * 1e-7
            if missing(low) > 0:
                for _ in range(80):
                    middle = (low + high) / 2
                    low, high = (middle, high) if missing(middle) > 0 else (low, middle)
                self._gap = (low + high) / 2
        if self._gap:
            self._mu, self._E = self._edge(self._gap)
            self._v2 = [(1 - (e - self._mu) / q) / 2 for e, q in zip(self._e, self._E)]
            return
        left, self._v2, last, after = n // 2, [0.0] * len(self._e), None, None
        for k in sorted(range(len(self._e)), key=lambda k: self._e[k]):
            take = min(left, self._pairs[k])
            self._v2[k], left = take / self._pairs[k], left - take
            if take:
                last = self._e[k]
            if take < self._pairs[k] and after is None:
                after = self._e[k]
        self._mu = ((last if last is not None else after) + (after if after is not None else last)) / 2
        self._E = [abs(e - self._mu) for e in self._e]

    @property
    def gap(self):
        """Delta: breaking a pair costs at least twice this. 0 if the force is too weak for the steps between the levels."""
        return _rounded(Num(self._gap), 10)

    @property
    def chemical_potential(self):
        """Up to which energy the levels are filled, in the middle of the soft edge."""
        return _rounded(Num(self._mu), 10)

    @property
    def occupations(self):
        """How full each level is, from 0 to 1."""
        return [_rounded(Num(v), 10, 1) for v in self._v2]

    @property
    def quasiparticle_energies(self):
        """What it costs to put one particle without a partner on each level."""
        return [_rounded(Num(q), 10) for q in self._E]

    @property
    def energy(self):
        """The energy of the lowest state: 2*sum(pairs*e*v^2) - gap^2/G - G*sum(pairs*v^4)."""
        G = float(self.strength)
        out = sum(p * v * (2 * e - G * v) for e, p, v in zip(self._e, self._pairs, self._v2))
        return _rounded(Num(out - (self._gap ** 2 / G if G else 0)), 10)

    def exact_energies(self, most=2000):
        """The energies of all states with every particle in a pair, the lowest first.

        Parameters
        ----------
        most : int, optional
            The largest number of states to work with.

        Returns
        -------
        list of Num
            The energies.

        Raises
        ------
        ValueError
            If there are more states.

        Examples
        --------
        One level has a formula: -G*n*(pairs that fit - n + 1).

        >>> PairingModel([(0, 12)], 1, 6).exact_energies()
        [-12]
        """
        states = [()]
        for k, room in enumerate(self._pairs):
            after = sum(self._pairs[k + 1:])
            states = [s + (c,) for s in states for c in range(room + 1) if 0 <= self.particles // 2 - sum(s) - c <= after]
            if len(states) > most:
                raise ValueError(f"there are more than {most} states")
        where, G = {s: k for k, s in enumerate(states)}, float(self.strength)
        H = [[0.0] * len(states) for _ in states]
        for s, k in where.items():
            H[k][k] = sum(2 * e * c - G * c * (p - c + 1) for e, c, p in zip(self._e, s, self._pairs))
            for a, c in enumerate(s):
                for b, d in enumerate(s):
                    if a != b and c and d < self._pairs[b]:
                        new = list(s)
                        new[a], new[b] = c - 1, d + 1
                        H[where[tuple(new)]][k] -= G * floats.sqrt(c * (self._pairs[a] - c + 1) * (d + 1) * (self._pairs[b] - d))
        size = max(1.0, max(abs(row[k]) for k, row in enumerate(H)))
        return [_rounded(Num(v), 10, size) for v in eigen(H)[0]]


def pairing_gap(nuclide, kind="n", points=3):
    """How much more strongly nuclei with an even number are bound than their neighbors, from the masses.

    Parameters
    ----------
    nuclide : Nuclide or str
        The nucleus in the middle.
    kind : {"n", "p"}, optional
        Whether the number of neutrons or protons changes.
    points : {3, 4}, optional
        From how many nuclei.

    Returns
    -------
    Quantity
        In MeV. About 12/sqrt(A).

    Raises
    ------
    ValueError
        If the kind or the number of points is another one.

    See Also
    --------
    PairingModel : Where the gap comes from.
    Nuclide.separation_energy : Jumps up and down for the same reason.

    Notes
    -----
    With three points it's ``(-1)^N/2*(2B(N) - B(N - 1) - B(N + 1))`` for the binding energies B. Nuclides that aren't in the table of `Nuclide` are estimated with
    `LiquidDrop`, where the gap is only the pairing of the formula.

    Examples
    --------
    >>> f"{pairing_gap('Sn-120'):.3}"
    '1.47 MeV'
    """
    from ..nuclear_physics.nuclides import Nuclide
    from ..nuclear_physics.units import shown
    x = Nuclide(nuclide)
    if kind not in ("n", "p"):
        raise ValueError('the kind must be "n" or "p"')
    if points not in (3, 4):
        raise ValueError("points must be 3 or 4")
    count = x.N if kind == "n" else x.Z

    def B(k):
        return Nuclide(x.Z + (k if kind == "p" else 0), x.A + k)._binding()
    if points == 3:
        out = (2 * B(0) - B(-1) - B(1)) / 2
    else:
        out = (3 * B(0) - 3 * B(-1) + B(-2) - B(1)) / 4
    return shown(-out if count % 2 else out, digits=8)
