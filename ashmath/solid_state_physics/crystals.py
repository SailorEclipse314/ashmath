"""Crystals: atoms on a lattice, what holds ions together, and what X-rays see."""

from functools import lru_cache

from ..atomic_physics.atoms import SYMBOLS
from ..constants import atomic_mass, bohr_radius, elementary_charge, vacuum_permittivity
from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real
from ..physics.quantities import Quantity
from .lattices import _shells, angstrom, combined, CrystalLattice, cross, dot, dual, length, number, points_within, reduced

__all__ = ["Crystal", "Reflection", "atomic_form_factor"]

# The mean masses of the elements as they are found on Earth, in atomic mass units (IUPAC), and of a long-lived isotope where there are none
WEIGHTS = dict(zip(SYMBOLS, map(float, """1.008 4.0026 6.94 9.0122 10.81 12.011 14.007 15.999 18.998 20.180 22.990 24.305 26.982 28.085 30.974 32.06 35.45 39.95
39.098 40.078 44.956 47.867 50.942 51.996 54.938 55.845 58.933 58.693 63.546 65.38 69.723 72.630 74.922 78.971 79.904 83.798
85.468 87.62 88.906 91.224 92.906 95.95 97 101.07 102.91 106.42 107.87 112.41 114.82 118.71 121.76 127.60 126.90 131.29
132.91 137.33 138.91 140.12 140.91 144.24 145 150.36 151.96 157.25 158.93 162.50 164.93 167.26 168.93 173.05 174.97 178.49 180.95 183.84 186.21 190.23 192.22
195.08 196.97 200.59 204.38 207.2 208.98 209 210 222 223 226 227 232.04 231.04 238.03 237 244""".split())))

_FACE = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
# kind: (lattice, [(which symbol, place in the usual cell)]) for each lattice point
_STRUCTURES = {
    "sc": ("sc", [(0, (0, 0, 0))]), "bcc": ("bcc", [(0, (0, 0, 0))]), "fcc": ("fcc", [(0, (0, 0, 0))]),
    "hcp": ("hexagonal", [(0, (0, 0, 0)), (0, (2 / 3, 1 / 3, 0.5))]),
    "diamond": ("fcc", [(0, (0, 0, 0)), (0, (0.25, 0.25, 0.25))]),
    "graphite": ("hexagonal", [(0, (0, 0, 0)), (0, (2 / 3, 1 / 3, 0)), (0, (0, 0, 0.5)), (0, (1 / 3, 2 / 3, 0.5))]),
    "rock salt": ("fcc", [(0, (0, 0, 0)), (1, (0.5, 0.5, 0.5))]),
    "cesium chloride": ("sc", [(0, (0, 0, 0)), (1, (0.5, 0.5, 0.5))]),
    "zinc blende": ("fcc", [(0, (0, 0, 0)), (1, (0.25, 0.25, 0.25))]),
    "wurtzite": ("hexagonal", [(0, (1 / 3, 2 / 3, 0)), (0, (2 / 3, 1 / 3, 0.5)), (1, (1 / 3, 2 / 3, 0.375)), (1, (2 / 3, 1 / 3, 0.875))]),
    "fluorite": ("fcc", [(0, (0, 0, 0)), (1, (0.25, 0.25, 0.25)), (1, (0.75, 0.75, 0.75))]),
    "perovskite": ("sc", [(0, (0, 0, 0)), (1, (0.5, 0.5, 0.5)), (2, (0.5, 0.5, 0)), (2, (0.5, 0, 0.5)), (2, (0, 0.5, 0.5))]),
}
# Measured at room temperature, in angstrom
_KNOWN = {"Cu": ("fcc", 3.615), "Al": ("fcc", 4.0495), "Ag": ("fcc", 4.0857), "Au": ("fcc", 4.0782), "Ni": ("fcc", 3.524), "Pb": ("fcc", 4.9508), "Pt": ("fcc", 3.9242),
          "Fe": ("bcc", 2.8665), "W": ("bcc", 3.1652), "Cr": ("bcc", 2.91), "Na": ("bcc", 4.2906), "K": ("bcc", 5.328), "Mo": ("bcc", 3.147), "Nb": ("bcc", 3.3004),
          "Mg": ("hcp", 3.2094, 5.2108), "Zn": ("hcp", 2.6649, 4.9468), "Ti": ("hcp", 2.9508, 4.6855), "Co": ("hcp", 2.5071, 4.0695),
          "C": ("diamond", 3.567), "Si": ("diamond", 5.4310), "Ge": ("diamond", 5.6575), "NaCl": ("rock salt", 5.6402), "KCl": ("rock salt", 6.2929), "LiF": ("rock salt", 4.026),
          "MgO": ("rock salt", 4.2112), "CsCl": ("cesium chloride", 4.123), "ZnS": ("zinc blende", 5.4102), "GaAs": ("zinc blende", 5.6533), "CaF2": ("fluorite", 5.4626),
          "SrTiO3": ("perovskite", 3.905), "BaTiO3": ("perovskite", 4.00)}
_NAMES = {"copper": "Cu", "aluminium": "Al", "silver": "Ag", "gold": "Au", "nickel": "Ni", "lead": "Pb", "iron": "Fe", "tungsten": "W", "sodium": "Na", "diamond": "C",
          "silicon": "Si", "germanium": "Ge", "salt": "NaCl", "magnesium": "Mg", "zinc": "Zn", "titanium": "Ti", "platinum": "Pt", "chromium": "Cr", "potassium": "K",
          "cobalt": "Co", "molybdenum": "Mo", "niobium": "Nb"}


def _elements(text):
    import re
    return [s for s, _ in re.findall(r"([A-Z][a-z]?)(\d*)", text)]


class Reflection:
    """One ring in the picture that X-rays or neutrons make with a powder of crystals.

    Attributes
    ----------
    planes : tuple
        (h, k, l) of one of the planes that make it.
    count : int
        How many planes do.
    spacing : Num
        Their distance in angstrom.
    angle : Num
        By how much the rays turn, in radians: twice the angle of Bragg.
    intensity : Num
        How bright it is. The brightest one has 100.

    See Also
    --------
    Crystal.powder_pattern : All of them.

    Examples
    --------
    >>> ring = Crystal("Cu").powder_pattern("1.5406", most=1)[0]
    >>> ring, ring.count, round(ring.spacing, 4)
    (<Reflection (1, 1, 1): 43.32 deg, 100.0>, 8, 2.0871)
    """

    def __init__(self, planes, count, spacing, angle, intensity):
        self.planes, self.count, self.spacing, self.angle, self.intensity = planes, count, spacing, angle, intensity

    def __repr__(self):
        return f"<Reflection {self.planes}: {floats.degrees(float(self.angle)):.2f} deg, {float(self.intensity):.1f}>"


class Crystal:
    """Atoms on a lattice.

    Parameters
    ----------
    lattice : CrystalLattice or str
        The lattice. Or one of the crystals in ``Crystal.known()``, such as "NaCl", "Cu" or "silicon", without anything else.
    atoms : list, optional
        ``[(symbol, (x, y, z)), ...]`` for one lattice point, with places as parts of the sides of the usual cell. By default one atom at 0 that has no name.

    Raises
    ------
    ValueError
        If the crystal isn't known, or two atoms are at the same place.

    See Also
    --------
    Crystal.structure : The common structures with your own atoms and lengths.
    CrystalLattice : Only the points.

    Notes
    -----
    Numbers are ordinary 16-digit ones. Lengths are in angstrom.

    Examples
    --------
    >>> salt = Crystal("NaCl")
    >>> salt.formula(), f"{salt.density():.4}", salt.neighbors(0, 2)
    ('NaCl', '2.163 g/cm^3', [(2.8201, {'Cl': 6}), (3.9882236672, {'Na': 12})])
    >>> round(salt.madelung_constant({"Na": 1, "Cl": -1}), 9)
    1.747564595
    >>> [(ring.planes, round(ring.angle * 180/pi(), 2), round(ring.intensity)) for ring in salt.powder_pattern("1.5406", most=3)]
    [((2, 0, 0), 31.7, 100), ((2, 2, 0), 45.45, 66), ((4, 2, 0), 75.29, 26)]
    """

    def __init__(self, lattice, atoms=None):
        if isinstance(lattice, str):
            name = _NAMES.get(lattice.lower(), lattice)
            if name not in _KNOWN or atoms is not None:
                raise ValueError(f"{lattice!r} isn't known. There are {', '.join(_KNOWN)}. For others there is Crystal.structure")
            made = Crystal.structure(_KNOWN[name][0], _elements(name), *_KNOWN[name][1:])
            self.lattice, self._atoms = made.lattice, made._atoms
            return
        if not isinstance(lattice, CrystalLattice):
            raise ValueError("this needs a CrystalLattice, or the name of a crystal")
        self.lattice = lattice
        self._atoms = [(str(s), [float(_real(x, "a place")) for x in place]) for s, place in (atoms or [("X", (0, 0, 0))])]
        up = dual(lattice._vectors)
        for i, (_, p) in enumerate(self._atoms):
            for _, q in self._atoms[:i]:
                gap = combined([x - y for x, y in zip(p, q)], lattice._cell)
                if all(abs(dot(gap, b) - round(dot(gap, b))) < 1e-9 for b in up):
                    raise ValueError("two atoms are at the same place")

    @classmethod
    def structure(cls, kind, symbols, a, c=None):
        """A common structure with your own atoms and lengths.

        Parameters
        ----------
        kind : str
            "sc", "bcc", "fcc", "hcp", "diamond", "graphite", "rock salt", "cesium chloride", "zinc blende", "wurtzite", "fluorite" or "perovskite".
        symbols : str or list of str
            The elements, such as ["Ca", "F"].
        a, c : number, str or Quantity
            The sides of the usual cell, in angstrom. Only hexagonal ones have a c. For "hcp" and "wurtzite" it's sqrt(8/3)*a if you leave it out.

        Returns
        -------
        Crystal
            The crystal.

        Raises
        ------
        ValueError
            If the structure isn't known, or the number of elements is wrong.

        Examples
        --------
        >>> Crystal.structure("rock salt", ["Ag", "Cl"], 5.55)
        <Crystal: AgCl, cubic>
        """
        if kind not in _STRUCTURES:
            raise ValueError(f"{kind!r} isn't one of {', '.join(_STRUCTURES)}")
        lattice, places = _STRUCTURES[kind]
        symbols = [symbols] if isinstance(symbols, str) else list(symbols)
        if len(symbols) != 1 + max(k for k, _ in places):
            raise ValueError(f"{kind} needs {1 + max(k for k, _ in places)} elements")
        if lattice == "hexagonal":
            if c is None:
                if kind == "graphite":
                    raise ValueError("graphite needs c")
                c = angstrom(a, "a") * floats.sqrt(8 / 3)
            made = CrystalLattice(lattice, a, None, c)
        else:
            made = CrystalLattice(lattice, a, None, c)
        return cls(made, [(symbols[k], place) for k, place in places])

    @staticmethod
    def known():
        """The names of all crystals that are in here."""
        return list(_KNOWN)

    def __repr__(self):
        return f"<Crystal: {self.formula()}, {self.lattice.system()}>"

    @property
    def atoms(self):
        """[(symbol, place in the usual cell)] for one lattice point."""
        return [(s, tuple(number(x, 11, 1) for x in p)) for s, p in self._atoms]

    def formula(self):
        """Its formula, in the order of the atoms."""
        counts = {}
        for s, _ in self._atoms:
            counts[s] = counts.get(s, 0) + 1
        common = floats.gcd(*counts.values())
        return "".join(s + (str(n // common) if n > common else "") for s, n in counts.items())

    def _places(self):
        return [combined(p, self.lattice._cell) for _, p in self._atoms]

    def density(self):
        """Its density from the masses of the atoms, in g/cm^3."""
        try:
            mass = sum(Num(str(WEIGHTS[s])) for s, _ in self._atoms)
        except KeyError as missing:
            raise ValueError(f"the mass of {missing.args[0]} isn't known") from None
        return Quantity(number(mass * atomic_mass.value * 1000 / (self.lattice.volume * Num("1e-24")), 8), "g/cm^3")

    def _around(self, atom, reach):
        """[(distance, symbol)] of the other atoms."""
        places = self._places()
        middle, vectors = places[atom], reduced(self.lattice._vectors)
        out = []
        for (s, _), q in zip(self._atoms, places):
            for _, p in points_within(vectors, reach, [x - y for x, y in zip(middle, q)]):
                r = length([x + y - z for x, y, z in zip(p, q, middle)])
                if r > 1e-9:
                    out.append((r, s))
        return out

    def neighbors(self, atom=0, count=3):
        """The atoms around one of them as [(distance, {symbol: how many})], the closest first."""
        reach = float(self.lattice.volume) ** (1 / 3)
        while True:
            around = self._around(atom, reach)
            shells = _shells([r for r, _ in around])
            if len(shells) > count:
                out = []
                for r, _ in shells[:count]:
                    found = {}
                    for q, s in around:
                        if abs(q - r) < 1e-7 * r:
                            found[s] = found.get(s, 0) + 1
                    out.append((number(r), found))
                return out
            reach *= 1.4

    def packing_fraction(self):
        """How much of space equal balls around all atoms fill, as large as possible.

        >>> [round(Crystal(name).packing_fraction(), 4) for name in ("Cu", "Fe", "C")]
        [0.7405, 0.6802, 0.3401]
        """
        r = self._nearest() / 2
        return number(4 / 3 * floats.pi * r ** 3 * len(self._atoms) / float(self.lattice.volume))

    def _nearest(self):
        return min(float(self.neighbors(k, 1)[0][0]) for k in range(len(self._atoms)))

    # ----- energy -----

    def _charges(self, charges):
        try:
            q = [float(_real(charges[s], "a charge")) for s, _ in self._atoms] if isinstance(charges, dict) else [float(_real(x, "a charge")) for x in charges]
        except KeyError as missing:
            raise ValueError(f"{missing.args[0]} has no charge") from None
        if len(q) != len(self._atoms) or abs(sum(q)) > 1e-9 * max(map(abs, q)):
            raise ValueError("the charges must add up to 0, with one for each atom")
        return q

    def _coulomb(self, q):
        """sum(q_i*q_k/r)/2 for each lattice point in 1/angstrom, by Ewald's method (1921)."""
        vectors, places, V = reduced(self.lattice._vectors), self._places(), float(self.lattice.volume)
        s = floats.sqrt(floats.pi) / V ** (1 / 3)
        reach, total = 6.2 / s, -s / floats.sqrt(floats.pi) * sum(x * x for x in q)
        for i, a in enumerate(places):
            for k, b in enumerate(places):
                for _, p in points_within(vectors, reach, [x - y for x, y in zip(a, b)]):
                    r = length([x + y - z for x, y, z in zip(p, b, a)])
                    if r > 1e-9:
                        total += q[i] * q[k] * floats.erfc(s * r) / r / 2
        waves = [[2 * floats.pi * x for x in v] for v in dual(vectors)]
        for _, g in points_within(reduced(waves), 2 * s * 6.2):
            g2 = dot(g, g)
            if g2 > 1e-12:
                c, d = (sum(x * f(dot(g, p)) for x, p in zip(q, places)) for f in (floats.cos, floats.sin))
                total += 2 * floats.pi / V * floats.exp(-g2 / (4 * s * s)) / g2 * (c * c + d * d)
        return total

    def madelung_energy(self, charges):
        """The energy of point charges on the places of the atoms, for one lattice point.

        Parameters
        ----------
        charges : dict or list
            ``{symbol: charge}`` in elementary charges, or a list with one for each atom.

        Returns
        -------
        Quantity
            In eV. It's below 0 if they attract each other.

        Raises
        ------
        ValueError
            If the charges don't add up to 0.

        Examples
        --------
        >>> f"{Crystal('NaCl').madelung_energy({'Na': 1, 'Cl': -1}):.4}"           # measured with all forces: -8.2
        '-8.923 eV'
        """
        unit = elementary_charge.value / (4 * Num(floats.pi) * vacuum_permittivity.value) * 10 ** 10
        return Quantity(number(Num(self._coulomb(self._charges(charges))) * unit), "eV")

    def madelung_constant(self, charges):
        """The same energy for each atom that the formula starts with, without a unit: times -e^2/(4*pi*epsilon_0) over the shortest distance.

        >>> [round(Crystal(name).madelung_constant(q), 6) for name, q in (("CsCl", {"Cs": 1, "Cl": -1}), ("CaF2", {"Ca": 2, "F": -1}))]
        [1.762675, 5.038785]
        """
        counts = [s for s, _ in self._atoms].count(self._atoms[0][0])
        return number(-self._coulomb(self._charges(charges)) * self._nearest() / counts)

    def power_sum(self, power):
        """The sum of (shortest distance/r)^power over all other atoms, as an average over the atoms. For forces that fall quickly, such as those between noble gases.

        Parameters
        ----------
        power : number
            Above 3.

        Returns
        -------
        Num
            The sum.

        Raises
        ------
        ValueError
            If the power isn't above 3, where the sum has no end.

        Examples
        --------
        The best distance and energy for the forces of Lennard-Jones, in an fcc crystal:

        >>> crystal = Crystal(CrystalLattice("fcc", 1))
        >>> six, twelve = crystal.power_sum(6), crystal.power_sum(12)
        >>> six, twelve, round((2*twelve/six).root(6), 5), round(-six**2/(2*twelve), 4)
        (14.453921044, 12.131880197, 1.09017, -8.6102)
        """
        s = float(_real(power, "the power"))
        if s <= 3:
            raise ValueError("the power must be above 3")
        scale = float(self.lattice.volume) ** (1 / 3)                          # then each lattice point has the volume 1
        vectors = [[x / scale for x in v] for v in reduced(self.lattice._vectors)]
        places = [[x / scale for x in p] for p in self._places()]
        waves = reduced(dual(vectors))
        n, total = len(places), 0.0
        for i, a in enumerate(places):
            for k, b in enumerate(places):
                for _, p in points_within(vectors, 3.6, [x - y for x, y in zip(a, b)]):
                    r2 = sum([(x + y - z) ** 2 for x, y, z in zip(p, b, a)])
                    if r2 > 1e-18:
                        total += _tail(s / 2 - 1, floats.pi * r2)
        for _, g in points_within(waves, 3.6):
            c, d = (sum(f(2 * floats.pi * dot(g, p)) for p in places) for f in (floats.cos, floats.sin))
            g2 = dot(g, g)
            total += (c * c + d * d) * (_tail(0.5 - s / 2, floats.pi * g2) if g2 > 1e-12 else 2 / (s - 3))
        total = (total / n - 2 / s) * floats.pi ** (s / 2) / floats.gamma(s / 2)
        return number(total * (self._nearest() / scale) ** s)

    # ----- diffraction -----

    def structure_factor(self, h, k, l, form_factors=None):
        """How strongly the planes (h k l) reflect: the sum of f*exp(2*pi*i*(h*x + k*y + l*z)) over the atoms of the usual cell.

        Parameters
        ----------
        h, k, l : int
            The planes.
        form_factors : dict, optional
            ``{symbol: f}``, where f is a number, or a function of the wave vector q in 1/angstrom such as `atomic_form_factor` gives. By default it's the number of electrons of each atom.

        Returns
        -------
        Num
            A complex number.

        Examples
        --------
        In silicon some planes cancel each other:

        >>> [Crystal("Si").structure_factor(*planes) for planes in ((1, 1, 1), (2, 0, 0), (2, 2, 0))]
        [56 - 56i, 0, 112]
        """
        f = self._factors(form_factors)
        g = self.lattice._normal((h, k, l)) if h or k or l else [0.0, 0.0, 0.0]
        re, im, size = self._factor((h, k, l), f, 2 * floats.pi * length(g))
        return Num(number(re, 11, size), number(im, 11, size))

    def _factors(self, given):
        out = {}
        for s, _ in self._atoms:
            if given is not None and s in given:
                f = given[s]
            elif given is None and s in SYMBOLS:
                f = SYMBOLS.index(s) + 1
            elif given is None and s == "X":
                f = 1
            else:
                raise ValueError(f"{s} needs a form factor")
            out[s] = f if callable(f) else (lambda q, c=float(_real(f, "a form factor")): c)
        return out

    def _factor(self, hkl, f, q):
        up = self.lattice._normal(hkl) if any(hkl) else [0.0] * 3
        if any(abs(dot(v, up) - round(dot(v, up))) > 1e-6 for v in self.lattice._vectors):
            return 0.0, 0.0, 1.0                                               # the points of a centered lattice cancel each other
        many = round(abs(dot(self.lattice._cell[0], cross(*self.lattice._cell[1:]))) / float(self.lattice.volume))
        re = im = size = 0.0
        for s, p in self._atoms:
            x, turn = many * float(f[s](q)), 2 * floats.pi * sum(a * b for a, b in zip(hkl, p))
            re, im, size = re + x * floats.cos(turn), im + x * floats.sin(turn), size + abs(x)
        return re, im, size

    def powder_pattern(self, wavelength, form_factors=None, highest_angle=None, most=None, polarized=True):
        """The rings that a powder of this crystal makes with X-rays or neutrons.

        Parameters
        ----------
        wavelength : number, str or Quantity
            In angstrom. Copper in an X-ray tube gives 1.5406.
        form_factors : dict, optional
            As for `structure_factor`. For neutrons these are the scattering lengths of the nuclei. By default each atom has its form factor from `atomic_form_factor`.
        highest_angle : number, str or Quantity, optional
            Up to which angle, in radians or with a unit. By default 90 degrees.
        most : int, optional
            Only so many of the brightest ones.
        polarized : bool, optional
            Whether the light loses the part that X-rays lose when they turn. Neutrons don't.

        Returns
        -------
        list of Reflection
            With growing angles.

        Raises
        ------
        ValueError
            If an atom has no form factor.

        Examples
        --------
        Neutrons see hydrogen atoms and others alike. In a bcc crystal h + k + l is even:

        >>> [ring.planes for ring in Crystal("Fe").powder_pattern("1.5", {"Fe": 9.45}, polarized=False)]
        [(1, 1, 0), (2, 0, 0), (2, 1, 1)]
        """
        from ..nuclear_physics.reactions import _angle
        wave = angstrom(wavelength, "the wavelength")
        top = floats.pi / 2 if highest_angle is None else min(float(_angle(highest_angle)), floats.pi * (1 - 1e-9))
        if form_factors is None:
            form_factors = {s: atomic_form_factor(s) if s in SYMBOLS else 1 for s, _ in self._atoms}
        f = self._factors(form_factors)
        reach = 2 * floats.sin(top / 2) / wave
        up, rings = dual(self.lattice._cell), {}
        for hkl, g in points_within(up, reach):
            if any(hkl):
                rings.setdefault(round(dot(g, g) * wave ** 2, 9), []).append(hkl)
        out = []
        for s2, planes in sorted(rings.items()):
            half = floats.sqrt(s2) / 2                                         # the sine of Bragg's angle
            q, total, seen = 4 * floats.pi * half / wave, 0.0, []
            values = {name: float(g(q)) for name, g in f.items()}
            fixed = {name: (lambda q, c=c: c) for name, c in values.items()}
            for hkl in planes:
                re, im, size = self._factor(hkl, fixed, q)
                if re * re + im * im > 1e-16 * size * size:
                    total += re * re + im * im
                    seen.append(hkl)
            if not seen:
                continue
            theta = floats.asin(min(1.0, half))
            light = (1 + floats.cos(2 * theta) ** 2) / 2 if polarized else 1
            out.append((max(seen), len(seen), wave / (2 * half), 2 * theta, total * light / (half ** 2 * floats.cos(theta))))
        bright = max((x[4] for x in out), default=1)
        if most is not None:
            out = sorted(sorted(out, key=lambda x: -x[4])[:most], key=lambda x: x[3])
        return [Reflection(hkl, n, number(d), number(a), number(100 * i / bright, 8)) for hkl, n, d, a, i in out]


@lru_cache(maxsize=4096)
def _tail(power, x):
    """The integral of t^power*exp(-x*t) over t from 1 to infinity."""
    from ..nuclear_structure.shells import _rule
    total = 0.0
    for k in range(4):
        low, wide = 10.0 * k, 10.0
        for t, w in _rule(32):
            u = low + wide * (1 + t) / 2
            total += w * wide / 2 * (1 + u / x) ** power * floats.exp(-u)
    return total * floats.exp(-x) / x


@lru_cache(maxsize=None)
def _cloud(symbol):
    """[(r in angstrom, electrons)] that stand for the electrons around an atom."""
    from ..atomic_physics.hartree_fock import HartreeFock
    atom = HartreeFock(symbol)
    unit = float(bohr_radius.value) * 1e10
    out = [0.0] * len(atom._grid.r)
    for (_, _, count), p in zip(atom._shells, atom._P):
        out = [x + count * c * c for x, c in zip(out, p)]
    return [(r * unit, x) for r, x in zip(atom._grid.r, out) if x > 1e-14]


@lru_cache(maxsize=None)
def _slater(symbol):
    """[(electrons, 2n, 2*zeta in 1/angstrom)] of the shells by Slater's rules, whose density is r^(2n - 2)*exp(-2*zeta*r)."""
    from ..atomic_physics.atoms import Atom
    from ..atomic_physics.hartree_fock import slater_screening
    unit, out = float(bohr_radius.value) * 1e10, []
    for shell, count in Atom(symbol).configuration.shells.items():
        n = {1: 1, 2: 2, 3: 3, 4: 3.7, 5: 4, 6: 4.2, 7: 4.3}[int(shell[0])]
        out.append((count, 2 * n, 2 * float(slater_screening(symbol, shell)) / n / unit))
    return out


def atomic_form_factor(symbol, method="slater"):
    """How strongly the electrons of an atom scatter X-rays.

    Parameters
    ----------
    symbol : str
        The element.
    method : {"slater", "hartree-fock"}, optional
        Where the electrons are: Slater's rules are quick and right to about 5 to 10 %. The method of Hartree and Fock is much better, and takes seconds for heavy atoms.

    Returns
    -------
    function
        Of the wave vector q = 4*pi*sin(theta)/wavelength in 1/angstrom. At 0 it's the number of electrons.

    Raises
    ------
    ValueError
        If there is no such element or method.

    See Also
    --------
    Crystal.powder_pattern : Uses it.
    HartreeFock : Where the electrons are.

    Examples
    --------
    >>> quick, good = atomic_form_factor("C"), atomic_form_factor("C", "hartree-fock")
    >>> [(round(quick(q), 2), round(good(q), 2)) for q in (0, 2, 4, 8)]
    [(6, 6), (4.36, 4.19), (2.43, 2.37), (1.49, 1.49)]
    """
    if symbol not in SYMBOLS:
        raise ValueError(f"there is no element {symbol!r}")
    if method not in ("slater", "hartree-fock"):
        raise ValueError('the method must be "slater" or "hartree-fock"')

    def f(q):
        q = float(Num(q))
        if method == "slater":
            # the integral of r^p*exp(-b*r)*sin(q*r)/(q*r) over that without the sine, with p = 2n
            return number(sum(count * (floats.sin(p * floats.atan2(q, b)) * (1 + (q / b) ** 2) ** (-p / 2) * b / (p * q) if q > 1e-6 * b else 1.0)
                              for count, p, b in _slater(symbol)), 10)
        return number(sum(n * (floats.sin(q * r) / (q * r) if q * r > 1e-8 else 1.0) for r, n in _cloud(symbol)), 8)
    return f
