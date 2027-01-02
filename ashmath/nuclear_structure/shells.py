"""The shell model: each proton and neutron on its own orbit in the mean pull of all the others."""

from functools import lru_cache

from ..constants import neutron_g_factor, proton_g_factor
from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import eigen
from ..nuclear_physics.nuclides import Nuclide, _NEUTRON, _PROTON
from ..nuclear_physics.units import coulomb, hbar_c, shown
from .orbits import half, named, orbit, ORDER, spin

__all__ = ["NuclearShells", "WoodsSaxonNucleus"]


class NuclearShells:
    """Which orbits the protons and neutrons of a nucleus fill in the simplest shell model, and what the last one alone does.

    Parameters
    ----------
    nuclide : Nuclide or str
        The nucleus.

    See Also
    --------
    WoodsSaxonNucleus : Works out the energies of the orbits.
    InteractingShells : With the forces between the outer ones.
    NilssonModel : For nuclei that aren't round.

    Notes
    -----
    Pairs of equal particles have no spin together, so an odd nucleus has the spin and the magnetic moment of the last one (Schmidt, 1937). Real moments are mostly between
    the two Schmidt lines. Far from the magic numbers the order of the orbits changes, and the spin can be a different one.

    Examples
    --------
    >>> nucleus = NuclearShells("O-17")
    >>> nucleus.neutrons, nucleus.spin_parity()
    ({'1s1/2': 2, '1p3/2': 4, '1p1/2': 2, '1d5/2': 1}, '5/2+')
    >>> round(nucleus.magnetic_moment(), 3)                                      # measured: -1.894
    -1.913
    >>> [NuclearShells(name).spin_parity() for name in ("Ca-41", "Bi-209", "Pb-207", "Pb-208")]
    ['7/2-', '9/2-', '1/2-', '0+']
    """

    def __init__(self, nuclide):
        self.nuclide = Nuclide(nuclide)
        self.protons, self.neutrons = _filled(self.nuclide.Z), _filled(self.nuclide.N)

    def __repr__(self):
        return f"NuclearShells({str(self.nuclide)!r})"

    def is_magic(self):
        """("protons", "neutrons"), or only those of them whose number is magic: 2, 8, 20, 28, 50, 82 or 126.

        >>> NuclearShells("Ca-48").is_magic(), NuclearShells("Sn-120").is_magic()
        (('protons', 'neutrons'), ('protons',))
        """
        magic = (2, 8, 20, 28, 50, 82, 126)
        return tuple(name for name, count in (("protons", self.nuclide.Z), ("neutrons", self.nuclide.N)) if count in magic)

    def _odd(self):
        """[(kind, n, l, 2j)] of the particles without a partner."""
        out = []
        for kind, filled in (("p", self.protons), ("n", self.neutrons)):
            if sum(filled.values()) % 2:
                out.append((kind, *orbit(list(filled)[-1])))
        return out

    def spin_parity(self):
        """The spin and parity of the lowest state, such as "7/2-". None if both numbers are odd, where the model can't tell."""
        odd = self._odd()
        if len(odd) == 2:
            return None
        return "0+" if not odd else f"{half(odd[0][3])}{'-' if odd[0][2] % 2 else '+'}"

    def _single(self):
        odd = self._odd()
        if len(odd) != 1:
            raise ValueError("this needs one particle without a partner")
        return odd[0]

    def magnetic_moment(self):
        """Schmidt's magnetic moment in nuclear magnetons, for a nucleus with an odd number of particles."""
        kind, _, l, j2 = self._single()
        g_l, g_s = (1, proton_g_factor.value) if kind == "p" else (0, neutron_g_factor.value)
        j = spin(j2)
        if j2 > 2 * l:
            return _rounded(g_l * l + g_s / 2, 12)
        return _rounded(j / (j + 1) * (g_l * (l + 1) - g_s / 2), 12)

    def quadrupole_moment(self):
        """The electric quadrupole moment in barns that the last proton alone would make. 0 for a neutron.

        >>> round(NuclearShells("Bi-209").quadrupole_moment(), 2)               # measured: -0.5
        -0.22
        """
        kind, _, _, j2 = self._single()
        if kind == "n":
            return Num(0)
        square = Num(3) / 5 * (Num("1.2") * Num(self.nuclide.A).root(3)) ** 2
        return _rounded(-Num(j2 - 1) / (j2 + 2) * square / 100, 12)


def _filled(count):
    out = {}
    for name in ORDER:
        if not count:
            return out
        out[name] = min(count, orbit(name)[2] + 1)
        count -= out[name]
    if count:
        raise ValueError("there are too many protons or neutrons for the known orbits")
    return out


@lru_cache(maxsize=None)
def _rule(n):
    from ..calculus import gauss_rule
    return [(float(x), float(w)) for x, w in zip(*gauss_rule("legendre", n))]


class WoodsSaxonNucleus:
    """A round nucleus whose protons and neutrons move in a potential that is flat inside and has a soft edge (Woods and Saxon, 1954).

    Parameters
    ----------
    nuclide : Nuclide or str
        The nucleus.
    depth, asymmetry : number, optional
        The depth is ``depth - asymmetry*(N - Z)/A`` MeV for neutrons, and with a + for protons.
    radius, softness : number, optional
        The radius is ``radius*A^(1/3)`` fm, and the edge falls like ``1/(1 + exp((r - R)/softness))``.
    spin_orbit : number, optional
        How strong the force is that depends on the spin, as a part of the depth. The ones here are those of Bohr and Mottelson (1969).

    Raises
    ------
    ValueError
        If a length isn't above 0.

    See Also
    --------
    NuclearShells : Only the order of the orbits.
    RadialPotential : Any potential, with all digits.

    Notes
    -----
    The spin-orbit energy is ``spin_orbit*depth*1.27^2*(l.s)/r*df/dr``, and it makes the magic numbers 28, 50, 82 and 126. Protons also push each other away like a ball of charge. The
    wave functions are sums of those of a spring, in ordinary 16-digit numbers, and right to about 5 digits if an orbit is bound well.

    Examples
    --------
    >>> lead = WoodsSaxonNucleus("Pb-208")
    >>> [(name, round(E, 1)) for name, E, count in lead.levels("n") if -9 < E < -2.5]
    [('1i13/2', -8.4), ('3p3/2', -8.1), ('2f5/2', -7.9), ('3p1/2', -7.2), ('2g9/2', -3.6), ('1i11/2', -2.9)]
    >>> [count for count, size in lead.gaps("n")]
    [2, 8, 20, 50, 82, 126]
    """

    def __init__(self, nuclide, depth=51, asymmetry=33, radius="1.27", softness="0.67", spin_orbit="0.44"):
        self.nuclide = x = Nuclide(nuclide)
        self._A, self._Z = x.A, x.Z
        depth, asymmetry, self._r0, self._a, ls = (float(_real(v, "each number")) for v in (depth, asymmetry, radius, softness, spin_orbit))
        if self._r0 <= 0 or self._a <= 0:
            raise ValueError("the lengths must be above 0")
        self._R = self._r0 * floats.cbrt(x.A)
        shift = asymmetry * (x.N - x.Z) / x.A
        self._depth = {"n": depth - shift, "p": depth + shift}
        self._ls = {kind: ls * V * 1.27 ** 2 for kind, V in self._depth.items()}
        mass = {"n": float(_NEUTRON()), "p": float(_PROTON())}
        reduced = max(x.A - 1, 1) / x.A
        self._kinetic = {kind: float(hbar_c()) ** 2 / (2 * m * reduced) for kind, m in mass.items()}
        self._solved = {}

    def __repr__(self):
        return f"<WoodsSaxonNucleus: {self.nuclide}>"

    def _potential(self, kind, l, j2, r):
        e = floats.exp(min((r - self._R) / self._a, 600.0))
        f = 1 / (1 + e)
        V = -self._depth[kind] * f
        ls = (j2 * (j2 + 2) / 4 - l * (l + 1) - 0.75) / 2
        V += self._ls[kind] * ls * -e * f * f / self._a / r
        if kind == "p":
            c = (self._Z - 1) * float(coulomb())
            V += c / r if r > self._R else c * (3 - (r / self._R) ** 2) / (2 * self._R)
        return V

    def potential(self, r, kind="n", orbit_name=None):
        """The potential energy in MeV at r fm, for a neutron or a proton, with the spin-orbit part if an orbit such as "1f7/2" is given.

        >>> round(WoodsSaxonNucleus("Pb-208").potential(1), 1)
        -44
        """
        _, l, j2 = (1, 0, 1) if orbit_name is None else orbit(orbit_name)
        r = float(_real(r, "r"))
        if r <= 0:
            raise ValueError("r must be above 0")
        return _rounded(Num(self._potential(_kind(kind), l, j2, r)), 10)

    def _orbits(self, kind, l, j2, size=28):
        """(energies, coefficients, b) in the basis of a spring whose ground state has the width b."""
        if (kind, l, j2) in self._solved:
            return self._solved[kind, l, j2]
        b = 1.01 * self._A ** (1 / 6) * 0.95
        far = self._R + 16 * self._a + 8
        places = []
        for k in range(4):                                                     # four pieces with 32 points
            low, high = far * k / 4, far * (k + 1) / 4
            places += [((low + high) / 2 + (high - low) / 2 * x, (high - low) / 2 * w) for x, w in _rule(32)]
        tables = [_radial(size, l, r / b) for r, _ in places]
        V = [w / b * self._potential(kind, l, j2, r) for r, w in places]
        H = [[0.0] * size for _ in range(size)]
        for v, u in zip(V, tables):
            for i, x in enumerate(u):
                vx, row = v * x, H[i]
                for k in range(i + 1):
                    row[k] += vx * u[k]
        unit = self._kinetic[kind] / b ** 2
        for i in range(size):
            H[i][i] += unit * (2 * i + l + 1.5)
            if i:
                H[i][i - 1] += unit * floats.sqrt(i * (i + l + 0.5))
            for k in range(i):
                H[k][i] = H[i][k]
        values, vectors = eigen(H)
        self._solved[kind, l, j2] = values, vectors, b
        return values, vectors, b

    def levels(self, kind="n"):
        """All bound orbits as [(name, energy in MeV, how many fit)], the lowest first."""
        kind, out = _kind(kind), []
        for l in range(13):
            found = False
            for j2 in (2 * l + 1, 2 * l - 1)[:1 if not l else 2]:
                values = self._orbits(kind, l, j2)[0]
                for n, E in enumerate(values):
                    if E >= 0:
                        break
                    found = True
                    out.append((named(n + 1, l, j2), _rounded(Num(E), 6), j2 + 1))
            if not found:
                break
        return sorted(out, key=lambda t: t[1])

    def gaps(self, kind="n", least=2):
        """[(how many fill everything below, size in MeV)] of all gaps between the orbits that are at least this large. Most are at the magic numbers.

        >>> [(count, round(size, 1)) for count, size in WoodsSaxonNucleus("Pb-208").gaps("p")]
        [(2, 3.3), (8, 3.6), (28, 2.3), (34, 2.1), (50, 3.6), (82, 3.5)]
        """
        levels, out, count, least = self.levels(kind), [], 0, _real(least, "the least gap")
        for (_, E, room), (_, above, _) in zip(levels, levels[1:]):
            count += room
            if above - E >= least:
                out.append((count, above - E))
        return out

    def _filled(self, kind):
        """[(name, particles)] for the lowest state."""
        left, out = self._Z if kind == "p" else self._A - self._Z, []
        for name, _, room in self.levels(kind):
            if not left:
                return out
            out.append((name, min(room, left)))
            left -= out[-1][1]
        if left:
            raise ValueError(f"only {sum(c for _, c in out)} of the {'protons' if kind == 'p' else 'neutrons'} are bound")
        return out

    def wave(self, name, kind="n"):
        """The radial function u(r) = r*R(r) of an orbit, for r in fm. The integral of its square is 1.

        >>> u = WoodsSaxonNucleus("Pb-208").wave("3s1/2", "p")
        >>> sum((u(Num(k)/10)**2/10 for k in range(1, 200)), Num(0)).__round__(4)
        1
        """
        n, l, j2 = orbit(name)
        values, vectors, b = self._orbits(_kind(kind), l, j2)
        if n > len(values) or values[n - 1] >= 0:
            raise ValueError(f"{name} isn't bound")
        c = vectors[n - 1]
        sign = 1 if sum(x * y for x, y in zip(c, _radial(len(c), l, 0.05))) >= 0 else -1

        def u(r):
            r = float(Num(r))
            return _rounded(Num(sign * sum(x * y for x, y in zip(c, _radial(len(c), l, r / b))) / floats.sqrt(b)), 9) if r > 0 else Num(0)
        return u

    def density(self, r, kind=None):
        """How many protons and neutrons there are in each fm^3 at the distance r from the middle, or only one kind of them.

        >>> lead = WoodsSaxonNucleus("Pb-208")
        >>> round(lead.density(3), 2), round(lead.density(9), 3)
        (0.15, 0.003)
        """
        r = max(float(_real(r, "r")), 1e-3)
        total = 0.0
        for k in ("n", "p") if kind is None else (_kind(kind),):
            for name, count in self._filled(k):
                n, l, j2 = orbit(name)
                _, vectors, b = self._orbits(k, l, j2)
                u = sum(x * y for x, y in zip(vectors[n - 1], _radial(len(vectors), l, r / b)))
                total += count * u * u / b
        return _rounded(Num(total / (4 * floats.pi * r * r)), 8)

    def radius(self, kind="p"):
        """The root of the mean square distance from the middle.

        >>> f"{WoodsSaxonNucleus('Pb-208').radius('p'):.3}"
        '5.49 fm'
        """
        kind, total, count = _kind(kind), 0.0, 0
        for name, c in self._filled(kind):
            n, l, j2 = orbit(name)
            _, vectors, b = self._orbits(kind, l, j2)
            x = vectors[n - 1]
            square = sum(v * v * (2 * i + l + 1.5) for i, v in enumerate(x))
            square -= 2 * sum(x[i] * x[i - 1] * floats.sqrt(i * (i + l + 0.5)) for i in range(1, len(x)))
            total, count = total + c * square * b * b, count + c
        if not count:
            raise ValueError("there are none of them")
        return shown(floats.sqrt(total / count), "fm", 6)


def _kind(kind):
    if kind not in ("n", "p"):
        raise ValueError('the kind must be "n" or "p"')
    return kind


def _radial(size, l, x):
    """u_n(x) for n = 0 ... size - 1: the waves of a spring with width 1, positive near 0. The integral of u^2 is 1."""
    t = x * x
    log = (l + 1) * floats.log(x) - t / 2 + (floats.log(2) - floats.lgamma(l + 1.5)) / 2
    first = floats.exp(log) if log > -700 else 0.0
    out, before = [first], 0.0
    for n in range(1, size):
        a = l + 0.5
        now = ((2 * n - 1 + a - t) * out[-1] - floats.sqrt((n - 1) * (n - 1 + a)) * before) / floats.sqrt(n * (n + a))
        before = out[-1]
        out.append(now)
    return out
