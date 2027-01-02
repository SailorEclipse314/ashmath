"""Electrons that sit on atoms and jump between them."""

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real
from ..solid_state_physics.crystals import Crystal
from ..solid_state_physics.lattices import combined, CrystalLattice, cross, dot, length
from ..solid_state_physics.zones import neighbor_shells
from ..stochastic_processes.chances import _count_of
from .structures import BandStructure

__all__ = ["TightBinding"]

ROOT3 = floats.sqrt(3.0)
# name: (vectors, places as parts of them) for a shortest distance that isn't 1 in general: the cell has the side a
_FLAT = {"chain": ([[1.0]], [(0,)]), "square": ([[1.0, 0.0], [0.0, 1.0]], [(0, 0)]), "triangular": ([[1.0, 0.0], [-0.5, ROOT3 / 2]], [(0, 0)]),
         "honeycomb": ([[1.0, 0.0], [-0.5, ROOT3 / 2]], [(1 / 3, 2 / 3), (2 / 3, 1 / 3)]), "kagome": ([[1.0, 0.0], [-0.5, ROOT3 / 2]], [(0.5, 0), (0, 0.5), (0.5, 0.5)]),
         "lieb": ([[1.0, 0.0], [0.0, 1.0]], [(0, 0), (0.5, 0), (0, 0.5)])}
_SOLID = ("sc", "bcc", "fcc", "diamond")

# Energies of s, p and s*, and the numbers of their jumps in eV, as in table 1 of Vogl, Hjalmarson and Dow (1983): the side of the cell, then E(s), E(p), E(s*) of the first atom and the second,
# V(s,s), V(x,x), V(x,y), V(s1,p2), V(s2,p1), V(s*1,p2), V(s*2,p1). The first is the one with more electrons.
_VOGL = {"C": (3.567, "C", "C", (-4.545, 3.84, 11.37), (-4.545, 3.84, 11.37), -22.725, 3.84, 11.67, 15.2206, 15.2206, 8.2109, 8.2109),
         "Si": (5.431, "Si", "Si", (-4.2, 1.715, 6.685), (-4.2, 1.715, 6.685), -8.3, 1.715, 4.575, 5.7292, 5.7292, 5.3749, 5.3749),
         "Ge": (5.6575, "Ge", "Ge", (-5.88, 1.61, 6.39), (-5.88, 1.61, 6.39), -6.78, 1.61, 4.9, 5.4649, 5.4649, 5.2191, 5.2191),
         "GaAs": (5.6533, "As", "Ga", (-8.3431, 1.0414, 8.5914), (-2.6569, 3.6686, 6.7386), -6.4513, 1.9546, 5.0779, 4.48, 5.7839, 4.8422, 4.8077)}

_SHAPES = {"s": 0, "s*": 0, "p": 1, "d": 2}
_PARTS = {"s": ("s",), "s*": ("s*",), "p": ("px", "py", "pz"), "d": ("dxy", "dyz", "dzx", "dx2-y2", "dz2")}
_BONDS = {"sigma": 0, "pi": 1, "delta": 2}


def _tensors(x, y, z):
    """The five d orbitals in a frame, as symmetric matrices without trace and with length 1."""
    def both(a, b):
        return [[(a[i] * b[k] + a[k] * b[i]) / floats.sqrt(2.0) for k in range(3)] for i in range(3)]
    flat = [[(x[i] * x[k] - y[i] * y[k]) / floats.sqrt(2.0) for k in range(3)] for i in range(3)]
    tall = [[(2 * z[i] * z[k] - x[i] * x[k] - y[i] * y[k]) / floats.sqrt(6.0) for k in range(3)] for i in range(3)]
    return [both(x, y), both(y, z), both(z, x), flat, tall]


_AXES = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])


def _turned(shape, way):
    """{how often it turns around the bond: columns of the orbitals of the crystal written in those of the bond}."""
    if shape == 0:
        return {0: [[1.0]]}
    side = min(_AXES, key=lambda a: abs(dot(a, way)))
    x = cross(side, way)
    x = [c / length(x) for c in x]
    y = cross(way, x)
    if shape == 1:
        return {0: [way], 1: [x, y]}
    fixed, bond = _tensors(*_AXES), _tensors(x, y, way)
    columns = [[sum(a * b for r, s in zip(T, B) for a, b in zip(r, s)) for T in fixed] for B in bond]
    return {0: [columns[4]], 1: [columns[2], columns[1]], 2: [columns[0], columns[3]]}


class TightBinding(BandStructure):
    """Electrons that sit in orbitals and jump between them.

    Parameters
    ----------
    lattice : CrystalLattice, number or list
        The lattice. A number is the length of the cell of a chain, and two vectors with two parts make a flat crystal. Lengths are in angstrom.
    orbitals : list
        The place of each orbital, as parts of the sides of the usual cell (or just one number for a chain).
    jumps : list of tuple
        ``(i, k, cell, energy)``: the matrix element between orbital i in the cell at 0 and orbital k in another cell, which is given by whole numbers of steps along the vectors of the smallest cell. The
        way back is added by itself. Energies are in eV, and can be complex.
    energies : number or list, optional
        The energy of an electron that stays on each orbital.
    spins : int, optional
        How many electrons fit in each state: 2, or 1 if you list the orbitals for both spins.

    Raises
    ------
    ValueError
        If a jump is there twice, or there is no such orbital.

    See Also
    --------
    TightBinding.neighbors : One orbital on each atom, and jumps by distance.
    TightBinding.slater_koster : s, p and d orbitals.
    TightBinding.material : Silicon, germanium, diamond and gallium arsenide.
    PlaneWaveBands : The other extreme, where electrons are nearly free.
    HuckelMolecule : The same for molecules.

    Notes
    -----
    The matrix has the phases exp(i*k.(r_k - r_i)) with the true places of the orbitals. Orbitals on different atoms count as orthogonal.

    Examples
    --------
    Polyacetylene, a chain with strong and weak bonds:

    >>> chain = TightBinding("2.46", [0, 0.5], [(0, 1, 0, -2.9), (0, 1, -1, -2.1)])
    >>> chain.energies("X"), chain.gap(2)
    ([-0.8, 0.8], <BandGap: 1.6, direct>)
    >>> round(chain.effective_mass("X", 1), 4)
    0.1654
    """

    def __init__(self, lattice, orbitals, jumps, energies=0, spins=2):
        self._frame(lattice)
        self.spins = _count_of(spins, "spins", 1)
        d = self._d
        places = [[float(_real(x, "a place")) for x in (p if hasattr(p, "__iter__") and not isinstance(p, str) else [p])] for p in orbitals]
        if not places or any(len(p) != d for p in places):
            raise ValueError(f"each orbital needs a place with {d} number{'s' if d > 1 else ''}")
        self._places = [combined(p + [0.0] * (3 - d), self._cell) for p in places]
        n = len(places)
        energies = list(energies) if isinstance(energies, (list, tuple)) else [energies] * n
        if len(energies) != n:
            raise ValueError("there must be one energy for each orbital")
        self._own = [float(_real(e, "an energy")) for e in energies]
        self._jumps, seen = [], set()
        for i, k, cell, t in jumps:
            i, k = _count_of(i, "an orbital"), _count_of(k, "an orbital")
            cell = [int(c) for c in (cell if hasattr(cell, "__iter__") else [cell])]
            if max(i, k) >= n or len(cell) != d:
                raise ValueError(f"the jump {(i, k, tuple(cell))} doesn't fit: there are {n} orbitals and {d} directions")
            if i == k and not any(cell):
                raise ValueError("an electron that stays belongs into energies")
            if (i, k, *cell) in seen or (k, i, *(-c for c in cell)) in seen:
                raise ValueError(f"the jump {(i, k, tuple(cell))} is there twice. The way back is added by itself")
            seen.add((i, k, *cell))
            way = combined(cell + [0] * (3 - d), self._vectors)
            self._jumps.append((i, k, [x + b - a for x, a, b in zip(way, self._places[i], self._places[k])], complex(Num(t))))
        self.names = [f"orbital {k}" for k in range(n)]

    @classmethod
    def neighbors(cls, structure, jumps, energies=0, a=1, spins=2):
        """One orbital on each atom, with jumps that only depend on the distance.

        Parameters
        ----------
        structure : str, Crystal or CrystalLattice
            "chain", "square", "triangular", "honeycomb", "kagome", "lieb", "sc", "bcc", "fcc" or "diamond", or your own crystal.
        jumps : list of number
            The matrix element in eV for the closest neighbors, the next ones, and so on. Usually they are below 0.
        energies : number or list, optional
            The energy on each atom.
        a : number, str or Quantity, optional
            The side of the cell in angstrom, if the structure is a name.
        spins : int, optional
            How many electrons fit in each state.

        Returns
        -------
        TightBinding
            The model.

        Raises
        ------
        ValueError
            If the structure isn't known.

        Examples
        --------
        >>> graphene = TightBinding.neighbors("honeycomb", ["-2.7"], a="2.46")
        >>> graphene.energies("G"), graphene.energies("K")
        ([-8.1, 8.1], [0, 0])
        >>> TightBinding.neighbors("kagome", [-1]).band_range(2)                # one of the bands is flat
        (2, 2)
        """
        from ..solid_state_physics.lattices import angstrom
        jumps = [jumps] if not isinstance(jumps, (list, tuple)) else list(jumps)
        if isinstance(structure, str) and structure in _FLAT:
            a = angstrom(a, "a")
            vectors, places = _FLAT[structure]
            lattice = [[a * x for x in v] for v in vectors]
        elif isinstance(structure, str):
            if structure not in _SOLID:
                raise ValueError(f"{structure!r} isn't one of {', '.join([*_FLAT, *_SOLID])}")
            structure = Crystal.structure(structure, "X", a)
        elif isinstance(structure, CrystalLattice):
            structure = Crystal(structure)
        if isinstance(structure, Crystal):
            lattice, places = structure.lattice, [p for _, p in structure._atoms]
        elif not isinstance(structure, str):
            raise ValueError("this needs a name, a Crystal or a CrystalLattice")
        made = cls(lattice, places, [], energies, spins)
        for i, k, way, _, shell in made._shells(len(jumps)):
            made._jumps.append((i, k, way, complex(Num(jumps[shell]))))
        return made

    def _shells(self, count):
        """[(i, k, the way between them, steps along the vectors, number of the shell)] of the first shells of neighbors, each pair once."""
        return neighbor_shells(self._vectors, self._d, self._places, count)

    @classmethod
    def slater_koster(cls, crystal, energies, bonds, shells=1, spins=2):
        """s, p and d orbitals on the atoms of a crystal, with jumps that depend on how the orbitals point (Slater and Koster, 1954).

        Parameters
        ----------
        crystal : Crystal
            The crystal.
        energies : dict
            ``{symbol: {"s": energy, "p": energy, "d": energy}}`` in eV with those orbitals that each element has. "s*" is a second s.
        bonds : dict
            ``{(symbol, symbol): {"ss sigma": V, "sp sigma": V, "ps sigma": V, "pp sigma": V, "pp pi": V, ...}}`` in eV. The first letter belongs to the first element. What is left out is 0, and "ps" is
            the same as "sp" if only one of them is there. Give a list of such dicts if there is more than one shell.
        shells : int, optional
            How many shells of neighbors count.
        spins : int, optional
            How many electrons fit in each state.

        Returns
        -------
        TightBinding
            The model. Its ``names`` say what the orbitals are.

        Raises
        ------
        ValueError
            If a bond has an unknown name.

        Examples
        --------
        >>> model = TightBinding.slater_koster(Crystal("Cu"), {"Cu": {"d": -5}}, {("Cu", "Cu"): {"dd sigma": -0.35, "dd pi": 0.24, "dd delta": -0.06}})
        >>> model.names[:2], model.energies("G")                                # three states and two, as the symmetry of a cube wants it
        (['Cu 0 dxy', 'Cu 0 dyz'], [-5.39, -5.39, -5.39, -4.355, -4.355])
        """
        orbitals, names, places, own = [], [], [], []
        for n, (symbol, place) in enumerate(crystal._atoms):
            if symbol not in energies:
                raise ValueError(f"{symbol} has no energies")
            for kind, E in energies[symbol].items():
                if kind not in _PARTS:
                    raise ValueError(f"{kind!r} isn't one of {', '.join(_PARTS)}")
                orbitals.append((n, kind, len(places)))
                for part in _PARTS[kind]:
                    names.append(f"{symbol} {n} {part}")
                    places.append(place)
                    own.append(E)
        made = cls(crystal.lattice, places, [], own, spins)
        made.names = names
        tables = {}
        for pair, given in bonds.items():
            given = [given] if isinstance(given, dict) else list(given)
            tables[tuple(pair)] = [_bond_table(table) for table in given]
        sites, symbols = crystal._places(), [s for s, _ in crystal._atoms]
        for i, k, way, _, shell in neighbor_shells(made._vectors, 3, sites, _count_of(shells, "shells", 1)):
            pair, back = (symbols[i], symbols[k]), (symbols[k], symbols[i])
            flipped = pair not in tables
            table = tables.get(back if flipped else pair)
            if table is None or shell >= len(table):
                continue
            unit = [x / length(way) for x in way]
            for a, first, x in (o for o in orbitals if o[0] == i):
                for b, second, y in (o for o in orbitals if o[0] == k):
                    V = table[shell].get((second, first) if flipped else (first, second))
                    if V is None:
                        V = table[shell].get((first, second) if flipped else (second, first), {})
                    one, two = _turned(_SHAPES[first], unit), _turned(_SHAPES[second], unit)
                    # the numbers of Slater and Koster are for the smaller orbital first
                    sign = -1 if _SHAPES[first] > _SHAPES[second] and (_SHAPES[first] + _SHAPES[second]) % 2 else 1
                    block = [[sum(sign * V[m] * p[r] * q[c] for m in V if m in one and m in two for p, q in zip(one[m], two[m])) for c in range(len(_PARTS[second]))] for r in range(len(_PARTS[first]))]
                    for r, row in enumerate(block):
                        for c, t in enumerate(row):
                            if abs(t) > 1e-15:
                                made._jumps.append((x + r, y + c, way, complex(t)))
        return made

    @classmethod
    def material(cls, name):
        """A crystal with s, p and a second s orbital, which were fitted so that the gap is right (Vogl, Hjalmarson and Dow, 1983).

        Parameters
        ----------
        name : str
            "C" (diamond), "Si", "Ge" or "GaAs".

        Returns
        -------
        TightBinding
            The model with 10 bands. 8 electrons for each cell fill 4 of them. Its energies start at the highest filled state.

        Raises
        ------
        ValueError
            If there is no such crystal.

        Notes
        -----
        The fit is for the gap and the filled bands. The mass of electrons across their valleys comes out too large, and the spin isn't felt.

        Examples
        --------
        >>> silicon = TightBinding.material("Si")
        >>> gap = silicon.gap(8)
        >>> gap, round(gap.optical, 2), gap.direct
        (<BandGap: 1.1713, indirect>, 3.08, False)
        """
        if name not in _VOGL:
            raise ValueError(f"{name!r} isn't one of {', '.join(_VOGL)}")
        a, first, second, one, two, ss, xx, xy, sp, ps, tp, pt = _VOGL[name]
        if first == second:
            crystal = Crystal.structure("diamond", first, a)
        else:
            crystal = Crystal.structure("zinc blende", [first, second], a)
        c = ROOT3 / 4
        table = {"ss sigma": ss / 4, "pp sigma": (xx + 2 * xy) / 4, "pp pi": (xx - xy) / 4, "sp sigma": sp * c, "ps sigma": ps * c, "s*p sigma": tp * c, "ps* sigma": pt * c}
        return cls.slater_koster(crystal, {first: dict(zip(("s", "p", "s*"), one)), second: dict(zip(("s", "p", "s*"), two))}, {(first, second): table})

    def _matrix(self, k):
        n = len(self._own)
        H = [[0j] * n for _ in range(n)]
        known = {}
        for i, j, way, t in self._jumps:
            angle = k[0] * way[0] + k[1] * way[1] + k[2] * way[2]
            turn = known.get(angle)
            if turn is None:
                turn = known[angle] = complex(floats.cos(angle), floats.sin(angle))
            x = t * turn
            H[i][j] += x
            H[j][i] += x.conjugate()
        for i, e in enumerate(self._own):
            H[i][i] = complex(H[i][i].real + e)
        return H


def _bond_table(given):
    out = {}
    for name, V in given.items():
        try:
            letters, kind = name.split()
            first = letters[:2] if letters[1] == "*" else letters[0]
            second = letters[len(first):]
            m = _BONDS[kind]
            if second not in _SHAPES or m > min(_SHAPES[first], _SHAPES[second]):
                raise KeyError
        except (KeyError, ValueError, IndexError):
            raise ValueError(f"{name!r} isn't a bond such as 'ss sigma', 'sp sigma', 'pp pi' or 'dd delta'") from None
        out.setdefault((first, second), {})[m] = float(_real(V, "a bond"))
    return out
