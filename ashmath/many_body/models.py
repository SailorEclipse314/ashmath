"""Models that people use to understand magnets and electrons that avoid each other: Hubbard's, the one for bosons, and chains of spins."""

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..solid_state_physics.zones import hermitian_values
from ..stochastic_processes.chances import _count_of
from .exact import _tidy, ExactSystem, ManyBodySystem
from .ladder import annihilator, number_operator

__all__ = ["HubbardModel", "BoseHubbardModel", "SpinModel"]


def bonds_of(sites, periodic):
    """(number of sites, [(i, k)]) of a chain, a grid, or pairs that are given."""
    if isinstance(sites, (list, set)):
        bonds = [tuple(_count_of(x, "a site") for x in b) for b in sites]
        if not bonds or any(len(b) != 2 or b[0] == b[1] for b in bonds):
            raise ValueError("each bond needs two different sites")
        if len({frozenset(b) for b in bonds}) < len(bonds):
            raise ValueError("a bond is there twice")
        return max(max(b) for b in bonds) + 1, bonds
    sides = [_count_of(n, "sites", 1) for n in (sites if isinstance(sites, tuple) else (sites,))]
    total, bonds, step = floats.prod(sides), [], 1
    for n in reversed(sides):                               # the last number runs fastest
        for i in range(total):
            at = i // step % n
            if at + 1 < n:
                bonds.append((i, i + step))
            elif periodic and n > 2:
                bonds.append((i, i - at * step))
        step *= n
    return total, bonds


def _hop(a, b):
    return a.H * b + b.H * a


class HubbardModel(ManyBodySystem):
    """Electrons that hop between places and push each other if two are on the same one (Hubbard, 1963).

    The energy is -hopping*sum(c+_i c_k + c+_k c_i) + interaction*sum(n_up n_down) - chemical_potential*N.

    Parameters
    ----------
    sites : int, tuple or list
        The number of places in a row, the sides of a grid such as (2, 4), or your own bonds as [(0, 1), (1, 2), ...].
    hopping : number, optional
        t, the energy of a hop between neighbors.
    interaction : number, optional
        U, the energy of two electrons on one place. Below 0 they attract each other.
    up, down : int, optional
        How many electrons have each spin. Without them any number counts.
    chemical_potential : number, optional
        What an electron gains by being there. Half of the interaction gives one electron for each place.
    periodic : bool, optional
        Are the ends connected? Two places in a row have only one bond anyway.
    largest : int, optional
        The most states that it solves.

    Raises
    ------
    ValueError
        If only one of up and down is given, or so many electrons don't fit.

    See Also
    --------
    ManyBodySystem : All other methods, and any other energy.
    hubbard_chain_energy : The same without end.
    mean_field : Much larger systems, but only roughly.

    Notes
    -----
    The states are called (i, "up") and (i, "down"). Ten places with five electrons of each spin have 63504 states, and take about half a minute.

    Examples
    --------
    >>> ring = HubbardModel(6, interaction=4, up=3, down=3)
    >>> ring.ground_energy, ring.double_occupancy()
    (-3.668706179, 0.1110659167)
    >>> ring.spin_correlation(0, 1), ring.spin_correlation(0, 2)                # neighbors point in opposite ways
    (-0.3265713534, 0.1052224853)
    """

    def __init__(self, sites, hopping=1, interaction=4, up=None, down=None, chemical_potential=0, periodic=True, largest=200000):
        self.sites, self.bonds = bonds_of(sites, periodic)
        if (up is None) != (down is None):
            raise ValueError("give both up and down, or none")
        t, U, mu = (_real(x, "an energy") for x in (hopping, interaction, chemical_potential))
        c, n, both = annihilator, number_operator, ("up", "down")
        H = 0 * number_operator(0)
        for i, k in self.bonds:
            for s in both:
                H = H - t * _hop(c((i, s)), c((k, s)))
        for i in range(self.sites):
            H = H + U * n((i, "up")) * n((i, "down")) - mu * (n((i, "up")) + n((i, "down")))
        self.up, self.down, self.hopping, self.interaction, self.chemical_potential = up, down, t, U, mu
        fixed = None if up is None else [([(i, s) for i in range(self.sites)], count) for s, count in (("up", up), ("down", down))]
        super().__init__(H, fixed, modes=[c((i, s)) for i in range(self.sites) for s in both], largest=largest)

    def _spin(self, i, letter):
        """The spin of the electrons on a place, as an operator."""
        if not 0 <= _count_of(i, "a site") < self.sites:
            raise ValueError(f"there are only the sites 0 to {self.sites - 1}")
        up, down = annihilator((i, "up")), annihilator((i, "down"))
        return {"z": (up.H * up - down.H * down) / 2, "+": up.H * down, "-": down.H * up}[letter]

    def double_occupancy(self, temperature=0):
        """How often there are two electrons on a place, as the mean over all places.

        Parameters
        ----------
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            From 0 to 1. Without forces and with one electron for each place it's 1/4.
        """
        n = number_operator
        return self.mean(sum(n((i, "up")) * n((i, "down")) for i in range(self.sites)) / self.sites, temperature)

    def spin_correlation(self, i, k, temperature=0):
        """The mean of S_i . S_k for the spins on two places.

        Parameters
        ----------
        i, k : int
            The places.
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            -3/4 for two electrons that form a singlet.
        """
        S = self._spin
        return self.mean(S(i, "z") * S(k, "z") + (S(i, "+") * S(k, "-") + S(i, "-") * S(k, "+")) / 2, temperature)

    def density_correlation(self, i, k, temperature=0):
        """<n_i n_k> - <n_i><n_k> for the numbers of electrons on two places.

        Parameters
        ----------
        i, k : int
            The places.
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            Below 0 if an electron keeps others away.
        """
        N = [sum(number_operator((j, s)) for s in ("up", "down")) for j in (i, k)]
        return self.mean(N[0] * N[1], temperature) - self.mean(N[0], temperature) * self.mean(N[1], temperature)

    def charge_gap(self):
        """What it costs to take an electron from one such system and put it into another one: E(N + 1) + E(N - 1) - 2*E(N).

        Returns
        -------
        Num
            If it stays above 0 in large systems, it's an insulator.

        Raises
        ------
        ValueError
            If the number of electrons isn't fixed, or there is no room to change it.
        """
        if self.up is None:
            raise ValueError("this needs fixed numbers of electrons")

        def energy(more):
            found = []
            for up, down in ((self.up + more, self.down), (self.up, self.down + more)):
                if 0 <= up <= self.sites and 0 <= down <= self.sites:
                    found.append(HubbardModel(self.bonds or 1, self.hopping, self.interaction, up, down, self.chemical_potential, largest=10 ** 9).ground_energy)
            if not found:
                raise ValueError("there is no room for another electron, or none that could go")
            return min(found)
        return _rounded(energy(1) + energy(-1) - 2 * self.ground_energy, 9, self._scale)


class BoseHubbardModel(ManyBodySystem):
    """Bosons that hop between places and push each other, such as cold atoms in a lattice of light.

    The energy is -hopping*sum(b+_i b_k + b+_k b_i) + interaction/2*sum(n*(n - 1)) - chemical_potential*N.

    Parameters
    ----------
    sites : int, tuple or list
        The number of places in a row, the sides of a grid, or your own bonds.
    hopping : number, optional
        The energy of a hop between neighbors.
    interaction : number, optional
        The energy of each pair on the same place.
    particles : int, optional
        How many bosons. Without it any number counts, and you need most.
    chemical_potential : number, optional
        What a boson gains by being there.
    periodic : bool, optional
        Are the ends connected?
    most : int, optional
        The most bosons on one place.
    largest : int, optional
        The most states that it solves.

    Raises
    ------
    ValueError
        If neither particles nor most is given.

    See Also
    --------
    ManyBodySystem : All other methods.
    HubbardModel : Electrons.
    bethe_bose_gas : Bosons on a line without a lattice.

    Notes
    -----
    The places are called 0, 1, 2, ... With strong hopping the bosons are everywhere at once (a superfluid). With strong forces each sits on its place (a Mott insulator), if the number of
    bosons fits.

    Examples
    --------
    >>> soft, hard = (BoseHubbardModel(5, 1, U, particles=5) for U in (1, 30))
    >>> soft.condensate_fraction(), hard.condensate_fraction()
    (0.9767723827, 0.2626571711)
    >>> soft.number_fluctuation(0), hard.number_fluctuation(0)
    (0.604224975, 0.008914653)
    """

    def __init__(self, sites, hopping=1, interaction=4, particles=None, chemical_potential=0, periodic=True, most=None, largest=200000):
        self.sites, self.bonds = bonds_of(sites, periodic)
        t, U, mu = (_real(x, "an energy") for x in (hopping, interaction, chemical_potential))
        self.hopping, self.interaction, self.chemical_potential = t, U, mu
        b = [annihilator(i, "bosons") for i in range(self.sites)]
        H = 0 * b[0]
        for i, k in self.bonds:
            H = H - t * _hop(b[i], b[k])
        for a in b:
            H = H + U / 2 * a.H ** 2 * a ** 2 - mu * a.H * a
        super().__init__(H, None if particles is None else _count_of(particles, "particles"), most, b, largest)

    def condensate_fraction(self, temperature=0):
        """Which part of the bosons is in the same state: the largest eigenvalue of the matrix <b+_i b_k> over their number.

        Parameters
        ----------
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            1 if all of them are, and not below 1/sites.

        Raises
        ------
        ValueError
            If there are no bosons.
        """
        rho = self.density_matrix(temperature)
        total = float(rho.trace())
        if total < 1e-12:
            raise ValueError("there are no bosons")
        return _rounded(Num(hermitian_values([[complex(x) for x in row] for row in rho.entries])[-1] / total), 10)

    def number_fluctuation(self, i, temperature=0):
        """<n^2> - <n>^2 for the number of bosons on a place.

        Parameters
        ----------
        i : int
            The place.
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            0 if their number is certain.
        """
        n = number_operator(i, "bosons")
        return _rounded(self.mean(n * n, temperature) - self.mean(n, temperature) ** 2, 10, 1)


class SpinModel(ExactSystem):
    """A few spins with any couplings between them, solved exactly.

    Parameters
    ----------
    sites : int
        How many spins.
    terms : list of tuple
        The energy as ``(number, letters, site, site, ...)``. Each letter is the part of the spin at the site in the same place: x, y, z, or + and - to turn it up and down. So
        (2, "xx", 0, 1) is 2*Sx_0*Sx_1, and (5, "") is the number 5.
    spin : number or str, optional
        The size of each spin: "1/2", 1, "3/2", ...
    magnetization : number or str, optional
        Only states with this sum of all spins along z. The energy must keep it.
    largest : int, optional
        The most states that it solves.

    Raises
    ------
    ValueError
        If the energy isn't Hermitian, or doesn't keep the magnetization.

    See Also
    --------
    SpinModel.heisenberg, SpinModel.ising : Chains, rings and grids.
    bethe_spin_ring : Long rings of spins 1/2.
    jordan_wigner : Makes such terms from fermions.
    IsingModel : Endless lattices of classical spins.
    spin_hamiltonian : One spin in a field.

    Notes
    -----
    The letters stand for spins with the values -s to s, not for Pauli's matrices, which are twice as large for spin 1/2. All numbers are ordinary 16-digit ones, rounded to about 10.

    Examples
    --------
    Two spins 1/2 make a singlet with the energy -3/4 and a triplet with 1/4:

    >>> pair = SpinModel(2, [(1, "xx", 0, 1), (1, "yy", 0, 1), (1, "zz", 0, 1)])
    >>> pair.energies()
    [-0.75, 0.25, 0.25, 0.25]
    >>> pair.entanglement_entropy([0]) == round(ln(2), 10)
    True

    A spin 1 that prefers the plane, in a field:

    >>> SpinModel(1, [(2, "zz", 0, 0), (1, "x", 0)], spin=1).energies()
    [-0.4142135624, 2, 2.414213562]
    """

    def __init__(self, sites, terms, spin="1/2", magnetization=None, largest=200000):
        self.sites, twice = _count_of(sites, "sites", 1), 2 * _real(spin, "the spin")
        if twice != int(twice) or twice < 1:
            raise ValueError("the spin must be 1/2, 1, 3/2, ...")
        self.spin, self._twice, self._base = twice / 2, int(twice), int(twice) + 1
        # a state is a whole number: each digit says how far a spin is above -s
        self._places = [self._base ** k for k in range(self.sites)]
        self._steps = {"z": [(d, d - self._twice / 2) for d in range(self._base)],
                       "+": [(d + 1, floats.sqrt((self._twice - d) * (d + 1))) for d in range(self._twice)] + [None],
                       "-": [None] + [(d - 1, floats.sqrt((self._twice - d + 1) * d)) for d in range(1, self._base)]}
        self.terms = [tuple(t) for t in terms]
        energy, count = self._read(self.terms), self._base ** self.sites
        self.magnetization, self._sum = None, None
        if magnetization is not None:
            self.magnetization = _real(magnetization, "the magnetization")
            total = self.magnetization + self.spin * self.sites
            if total != int(total) or not 0 <= total <= self._twice * self.sites:
                raise ValueError("the spins can't add up to this magnetization")
            self._sum, ways = int(total), [1]
            for _ in range(self.sites):
                ways = [sum(ways[max(0, k - self._twice):k + 1]) for k in range(len(ways) + self._twice)]
            count = ways[self._sum]
            if not self._keeps(self.terms):
                raise ValueError("the energy changes the magnetization, so it can't be fixed")
        self._start(energy, count, _count_of(largest, "largest", 1))
        if count <= self._largest:
            self._check()

    def _check(self):
        states = self._all_states()
        states = states[::1 + len(states) // 2000]
        for s in states:
            for t, v in self._moved(self._energy, s).items():
                if abs(self._moved(self._energy, t).get(s, 0.0) - v.conjugate()) > 1e-12 * max(1.0, abs(v)):
                    raise ValueError("the energy isn't Hermitian: each term needs its adjoint")

    @classmethod
    def heisenberg(cls, sites, coupling=1, anisotropy=1, field=0, spin="1/2", periodic=True, magnetization=None, largest=200000):
        """Neighbors with the energy coupling*(Sx Sx + Sy Sy + anisotropy*Sz Sz), in a field along z that adds -field*Sz for each spin.

        Parameters
        ----------
        sites : int, tuple or list
            The number of spins in a row, the sides of a grid, or your own bonds as [(0, 1), ...].
        coupling : number, optional
            Above 0, neighbors want to point in opposite ways (an antiferromagnet).
        anisotropy : number, optional
            1 if all directions are equal.
        field : number, optional
            The energy of the field.
        spin : number or str, optional
            The size of each spin.
        periodic : bool, optional
            Are the ends connected?
        magnetization : number or str, optional
            Only states with this sum of the spins along z.
        largest : int, optional
            The most states that it solves.

        Returns
        -------
        SpinModel
            The model.

        Examples
        --------
        Haldane found that rings of spins 1 have a gap and those of spins 1/2 don't. With 6 spins both still have one:

        >>> SpinModel.heisenberg(6).energy_gap(), SpinModel.heisenberg(6, spin=1).energy_gap()
        (0.684741649, 0.720627363)
        >>> SpinModel.heisenberg((2, 4)).ground_energy / 8                      # a ladder
        -0.60251117175
        """
        n, bonds = bonds_of(sites, periodic)
        J, D, h = (_real(x, "an energy") for x in (coupling, anisotropy, field))
        terms = [(c, letters, i, k) for i, k in bonds for c, letters in ((J, "xx"), (J, "yy"), (J * D, "zz")) if c]
        return cls(n, terms + ([(-h, "z", i) for i in range(n)] if h else []), spin, magnetization, largest)

    @classmethod
    def ising(cls, sites, coupling=1, field=0, along=0, spin="1/2", periodic=True, largest=200000):
        """Neighbors with the energy -coupling*Sz Sz, in a field across that adds -field*Sx for each spin, and one along z.

        Parameters
        ----------
        sites : int, tuple or list
            The number of spins in a row, the sides of a grid, or your own bonds.
        coupling : number, optional
            Above 0, neighbors want to point in the same way.
        field : number, optional
            The energy of the field along x. It makes spins turn, so chains of spins 1/2 lose their order at half of the coupling.
        along : number, optional
            The energy of the field along z.
        spin : number or str, optional
            The size of each spin.
        periodic : bool, optional
            Are the ends connected?
        largest : int, optional
            The most states that it solves.

        Returns
        -------
        SpinModel
            The model.

        Examples
        --------
        >>> [SpinModel.ising(8, 1, h).correlation(0, 4) for h in (0, "0.5", 2)]
        [0.25, 0.1274473232, 0.0005409528]
        """
        n, bonds = bonds_of(sites, periodic)
        J, h, g = (_real(x, "an energy") for x in (coupling, field, along))
        terms = [(-J, "zz", i, k) for i, k in bonds]
        return cls(n, terms + [(-c, letter, i) for c, letter in ((h, "x"), (g, "z")) if c for i in range(n)], spin, None, largest)

    def __repr__(self):
        return f"<SpinModel: {self.sites} spin{'s' * (self.sites != 1)} {'1/2' if self._twice == 1 else f'{self._twice}/2' if self._twice % 2 else self._twice // 2}, {self.size} states>"

    def _all_states(self):
        if self._sum is None:
            return range(self._base ** self.sites)
        ways = [(0, 0)]
        for k, place in enumerate(self._places):
            later = self._twice * (self.sites - k - 1)
            ways = [(s + d * place, used + d) for s, used in ways for d in range(self._base) if used + d <= self._sum <= used + d + later]
        return [s for s, _ in ways]

    def _expanded(self, terms):
        """{((site, letter), ...): number} with only z, + and -. Letters at the same site keep their order."""
        if isinstance(terms, tuple):
            terms = [terms]
        out = {}
        for term in terms:
            c, letters, where = Num(term[0]), term[1], [_count_of(i, "a site") for i in term[2:]]
            if len(where) != len(letters) or any(i >= self.sites for i in where) or any(a not in "xyz+-" for a in letters):
                raise ValueError(f"{term} isn't (number, letters, site, ...) with one of the sites 0 to {self.sites - 1} for each of the letters x, y, z, + and -")
            found = [(c, ())]
            for a, i in zip(letters, where):
                parts = {"x": [(Num("0.5"), "+"), (Num("0.5"), "-")], "y": [(Num(0, "-0.5"), "+"), (Num(0, "0.5"), "-")]}.get(a, [(Num(1), a)])
                found = [(f * g, key + ((i, b),)) for f, key in found for g, b in parts]
            for f, key in found:
                key = tuple(sorted(key, key=lambda t: t[0]))
                out[key] = out.get(key, 0) + f
        return {key: c for key, c in out.items() if c}

    def _keeps(self, terms):
        return all(sum((a == "+") - (a == "-") for _, a in key) == 0 for key in self._expanded(terms))

    def _read(self, terms):
        out = []
        for key, c in self._expanded(terms).items():
            c = complex(c)
            # the operator on the right acts first
            out.append((c if c.imag else c.real, [(self._places[i], self._steps[a]) for i, a in reversed(key)]))
        return out

    def _moved(self, operator, s):
        out, base = {}, self._base
        for c, steps in operator:
            t = s
            for place, table in steps:
                d = t // place % base
                found = table[d]
                if found is None:
                    break
                t += (found[0] - d) * place
                c *= found[1]
            else:
                if c:
                    out[t] = out[t] + c if t in out else c
        return {t: c for t, c in out.items() if abs(c) > 1e-15}

    def _from_labels(self, start):
        if len(start) != self.sites:
            raise ValueError(f"the start needs {self.sites} directions")
        digits = [_real(m, "a direction") + self.spin for m in start]
        if any(d != int(d) or not 0 <= d <= self._twice for d in digits):
            raise ValueError(f"each direction must be one of the values from -{self.spin} to {self.spin}")
        return sum(int(d) * place for d, place in zip(digits, self._places))

    def _labels(self, s):
        return tuple(Num(s // place % self._base) - self.spin for place in self._places)

    def _cut(self, part):
        inside = {_count_of(i, "a site") for i in part}
        if any(i >= self.sites for i in inside):
            raise ValueError("the part has a spin that isn't there")

        def cut(s):
            a = sum(s // self._places[i] % self._base * self._places[i] for i in inside)
            return a, s - a, 1
        return cut

    def correlation(self, i, k, letters="zz", temperature=0):
        """The mean of a product of two parts of spins.

        Parameters
        ----------
        i, k : int
            The sites.
        letters : str, optional
            Which part of each, such as "zz" or "xy", or "all" for S_i . S_k.
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            The mean.

        Examples
        --------
        >>> ring = SpinModel.heisenberg(6)
        >>> [ring.correlation(0, k, "all") for k in range(4)]
        [0.75, -0.467129273, 0.2080125736, -0.2317666013]
        """
        return self.mean([(1, pair, i, k) for pair in (("xx", "yy", "zz") if letters == "all" else (letters,))], temperature)

    def magnetic_moment(self, temperature=0, letter="z"):
        """The mean of the sum of all spins along a direction.

        Parameters
        ----------
        temperature : number, optional
            0 or more.
        letter : str, optional
            "x", "y" or "z".

        Returns
        -------
        Num
            From -s to s for each spin.
        """
        return self.mean([(1, letter, i) for i in range(self.sites)], temperature)

    def susceptibility(self, temperature, letter="z"):
        """How fast the sum of all spins grows with a field along a direction, at a temperature.

        Parameters
        ----------
        temperature : number
            Above 0.
        letter : str, optional
            "x", "y" or "z".

        Returns
        -------
        Num
            For free spins it's the law of Curie: s*(s + 1)/(3*T) for each.

        Examples
        --------
        >>> SpinModel(1, [(0, "")]).susceptibility(2), SpinModel.heisenberg(6).susceptibility("0.05") < Num("0.001")
        (0.125, True)
        """
        T = self._levels(temperature)[0]
        operator, taken = self._read([(1, letter, i) for i in range(self.sites)]), self._taken(temperature)
        low = min(E for _, E, *_ in taken)
        Z = 1 / sum(1 for _, E, *_ in taken) if T == float("inf") else max(p for p, *_ in taken)
        total, mean = 0.0, 0.0
        for p, E, block, v in taken:
            for end, (x,) in self._lines([operator], block, v, 0):
                gap, w = end - E, abs(x) ** 2
                if abs(gap) < 1e-9 * self._scale:
                    total += p * w / T
                else:                                             # each pair of states comes from both sides if both are warm enough
                    q = Z * floats.exp((low - end) / T)
                    total += (p - q) * w / gap if (end - low) < 50 * T else 2 * p * w / gap
        mean = self._mean(operator, temperature).real
        return _tidy(total - mean * mean / T)
