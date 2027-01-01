"""Levels of atoms in magnetic and electric fields."""

from ..constants import atomic_mass, bohr_magneton, electron_g_factor, electron_mass, planck_constant
from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..measure_theory.integrating import _more_digits, _real
from ..operator_theory.finite_operators import _hermitian_eigen
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from .atoms import _half, _shown, _value

__all__ = ["CoupledLevels", "RydbergAtom", "stark_energy", "stark_matrix"]


def _tesla(field):
    return Num(field.to("T").value) if isinstance(field, Quantity) else _real(field, "the field")


def wavelength_of(energy):
    """The wavelength in vacuum of light with this energy."""
    if not energy.value:
        raise ValueError("these two have the same energy")
    return (_hc() / abs(energy)).to("nm")


class CoupledLevels:
    """The levels of two angular momenta that turn each other, A*(J . I), also in a magnetic field: fine and hyperfine structure.

    Parameters
    ----------
    J, I : number or str
        The two angular momenta: whole numbers or halves.
    A : Quantity or number
        How strongly they are coupled. A frequency or an energy with a unit, or a number, which counts as MHz.
    B : Quantity or number, optional
        The constant of the electric quadrupole of a nucleus, in the same unit.
    g_J, g_I : number, optional
        How strong the two magnets are, in Bohr magnetons: the energy in a field is ``mu_B*field*(g_J*m_J + g_I*m_I)``.

    Raises
    ------
    ValueError
        If J or I isn't a whole number or a half, or the units don't fit.

    See Also
    --------
    lande_g : The g factor of a level in a weak field.
    hydrogen_hyperfine : A for hydrogen.
    TermSymbol : Terms and levels of atoms.

    Notes
    -----
    In a weak field each level F splits into 2F + 1 states with steps of the same size (Zeeman). In a strong field J and I turn on their own (Paschen and
    Back). Between them, for J = 1/2, is the formula of Breit and Rabi. Here the whole matrix is solved, for any J, I and field.

    Examples
    --------
    Rubidium 87, whose two lowest levels are used in atomic clocks:

    >>> atom = CoupledLevels("1/2", "3/2", 3417.34130545, g_J=2.00233113, g_I="-0.0009951414")
    >>> atom.levels()
    {1: Quantity('-4271.6766318125 MHz'), 2: Quantity('2563.0059790875 MHz')}
    >>> atom.splitting(1, 2)
    Quantity('6834.6826109 MHz')

    The step between two neighbors in a field of 1 gauss, and the whole number of states:

    >>> states = atom.in_field("1 gauss")
    >>> len(states), round(states[-1].energy.value - states[-2].energy.value, 3)
    (8, 0.699)
    """

    def __init__(self, J, I, A, B=0, g_J=2, g_I=0):
        self._j, self._i = _half(J), _half(I)
        if min(self._j, self._i) < 0:
            raise ValueError("J and I can't be below 0")
        self.unit = str(A.unit) if isinstance(A, Quantity) else "MHz"
        self.A = Num(A.value) if isinstance(A, Quantity) else _real(A, "A")
        self.B = Num(B.to(self.unit).value) if isinstance(B, Quantity) else _real(B, "B")
        self.g_J, self.g_I = _real(g_J, "g_J"), _real(g_I, "g_I")
        self._magneton = _in_unit(self.unit)

    @classmethod
    def fine_structure(cls, term, constant):
        """The levels of a term such as "2P", whose energy is constant*(L . S).

        >>> sodium = CoupledLevels.fine_structure("2P", Quantity("11.4642 1/cm"))
        >>> sodium.splitting("1/2", "3/2")                                   # the two yellow lines
        Quantity('17.1963 1/cm')
        """
        from .atoms import TermSymbol
        term = term if isinstance(term, TermSymbol) else TermSymbol(term)
        return cls(term.L, term.S, constant, 0, 1, -Num(electron_g_factor.value))

    def __repr__(self):
        return f"<levels of {_shown(self._j)} and {_shown(self._i)} with A = {self.A} {self.unit}>"

    def _coupled(self, f):
        j, i, f = _value(self._j), _value(self._i), _value(f)
        k = f * (f + 1) - i * (i + 1) - j * (j + 1)
        energy = self.A * k / 2
        if self.B:
            if self._i < 2 or self._j < 2:
                raise ValueError("a quadrupole needs J and I of at least 1")
            energy += self.B * (Num(3) / 2 * k * (k + 1) - 2 * i * (i + 1) * j * (j + 1)) / (4 * i * (2 * i - 1) * j * (2 * j - 1))
        return energy

    def _totals(self):
        return range(abs(self._j - self._i), self._j + self._i + 1, 2)

    def levels(self):
        """The energies without a field: {F: energy}."""
        return {_key(f): Quantity(self._coupled(f), self.unit) for f in self._totals()}

    def splitting(self, F1, F2):
        """How far the level F2 is above F1."""
        a, b = _half(F1), _half(F2)
        if a not in self._totals() or b not in self._totals():
            raise ValueError("there is no such level")
        return Quantity(self._coupled(b) - self._coupled(a), self.unit)

    def g_factor(self, F):
        """Lande's factor of a level in a weak field."""
        from .atoms import lande_g
        return lande_g(_value(_half(F)), _value(self._j), _value(self._i), self.g_J, self.g_I)

    def in_field(self, field):
        """All states in a magnetic field, the lowest first.

        Parameters
        ----------
        field : Quantity or number
            The field, such as "1 T" with a unit, or a number of teslas.

        Returns
        -------
        list of FieldState
            Each has energy, F (the level that it comes from if the field is turned on slowly), m (its part along the field) and
            parts, {(m_J, m_I): probability}.

        Examples
        --------
        Hydrogen in a strong field. The electron's spin decides, and the proton's makes two pairs:

        >>> atom = CoupledLevels("1/2", "1/2", 1420.4)
        >>> [(s.F, s.m, round(s.energy.value)) for s in atom.in_field(1)]
        [(0, 0, -14369), (1, -1, -13641), (1, 0, 13659), (1, 1, 14351)]
        """
        if isinstance(field, str):
            field = Quantity(field)
        b, out = _tesla(field) * self._magneton, []
        for m in range(-self._j - self._i, self._j + self._i + 1, 2):
            pairs = [(a, m - a) for a in range(-self._j, self._j + 1, 2) if abs(m - a) <= self._i]
            H = self._block(pairs)
            for k, (x, y) in enumerate(pairs):
                H[k][k] += b * (self.g_J * x + self.g_I * y) / 2
            found = sorted(_hermitian_eigen(Matrix(H)), key=lambda p: p[0])
            # States with the same m never cross, so they keep their order.
            order = sorted((f for f in self._totals() if f >= abs(m)), key=self._coupled)
            for (energy, vector), f in zip(found, order):
                parts = {(_key(x), _key(y)): abs(c) ** 2 for (x, y), c in zip(pairs, vector)}
                out.append(FieldState(Quantity(energy.real, self.unit), _key(f), _key(m), parts))
        return sorted(out, key=lambda s: s.energy.value)

    def _block(self, pairs):
        """The coupling between states (2*m_J, 2*m_I) with the same sum, from J . I and its square."""
        n, j, i = len(pairs), _value(self._j), _value(self._i)
        P = [[Num(0)] * n for _ in range(n)]
        for k, (x, y) in enumerate(pairs):
            P[k][k] = _value(x) * _value(y)
            if k + 1 < n:                                     # J goes up by 1 and I goes down
                x, y = _value(x), _value(y)
                P[k][k + 1] = P[k + 1][k] = sqrt((j * (j + 1) - x * (x + 1)) * (i * (i + 1) - y * (y - 1))) / 2
        H = Matrix(P) * self.A
        if self.B:
            if self._i < 2 or self._j < 2:
                raise ValueError("a quadrupole needs J and I of at least 1")
            P = Matrix(P)
            size = 2 * i * (2 * i - 1) * j * (2 * j - 1)
            H = H + (P @ P * 3 + P * (Num(3) / 2) - Matrix.identity(n) * (i * (i + 1) * j * (j + 1))) * (self.B / size)
        return [list(row) for row in H.entries]


class FieldState:
    """One state of CoupledLevels in a field, with its energy, F, m and parts."""

    def __init__(self, energy, F, m, parts):
        self.energy, self.F, self.m, self.parts = energy, F, m, parts

    def __repr__(self):
        return f"<F = {self.F}, m = {self.m}: {round(self.energy.value, 6)} {self.energy.unit}>"


def _key(twice):
    """1 or Num(0.5): what a user can write too."""
    return twice // 2 if twice % 2 == 0 else Num(twice) / 2


def _in_unit(unit):
    """A Bohr magneton in this unit for each tesla, which can be one of energy, frequency or wave number."""
    joules = bohr_magneton()
    for value in (lambda: joules * Quantity("1 T"), lambda: joules * Quantity("1 T") / planck_constant(), lambda: joules * Quantity("1 T") / _hc()):
        try:
            return Num(value().to(unit).value)
        except ValueError:
            pass
    raise ValueError("A must be an energy, a frequency or a wave number")


def _hc():
    from ..constants import speed_of_light
    return planck_constant() * speed_of_light()


@_more_digits
def stark_energy(n1, n2, m, field, charge=1):
    """The energy of a level of hydrogen in an electric field, to the second order.

    Parameters
    ----------
    n1, n2 : int
        The parabolic quantum numbers, from 0 on. The shell is n = n1 + n2 + abs(m) + 1.
    m : int
        The part of the angular momentum along the field.
    field : number or Quantity
        The electric field in atomic units (5.14e11 V/m), or with a unit.
    charge : int, optional
        The charge of the nucleus.

    Returns
    -------
    Num
        The energy in hartrees.

    Raises
    ------
    ValueError
        If a quantum number isn't possible.

    See Also
    --------
    stark_matrix : The same from the matrix of the field, for the shells that you want.
    CoupledLevels : Magnetic fields.

    Notes
    -----
    It is ``-Z^2/(2n^2) + 3nF(n1 - n2)/(2Z) - F^2*n^4*(17n^2 - 3(n1 - n2)^2 - 9m^2 + 19)/(16*Z^4)``. If the field is strong, the atom
    loses its electron, for the shell n at about ``Z^3/(16n^4)``. Then there are no levels any more.

    Examples
    --------
    The lowest state moves only in the second order, and its polarizability is 9/2:

    >>> round((stark_energy(0, 0, 0, "0.001") + 0.5) / Num("0.001")**2, 20)
    -2.25
    >>> [round(stark_energy(a, b, 0, "1e-5") + 0.125, 7) for a, b in ((1, 0), (0, 1))]
    [0.00003, -0.00003]
    """
    a, b = _count_of(n1, "n1"), _count_of(n2, "n2")
    if isinstance(m, bool) or not isinstance(m, int):
        raise ValueError("m must be a whole number")
    n, Z, F = a + b + abs(m) + 1, _positive_number(charge, "the charge"), _atomic_field(field)
    return (-Z ** 2 / (2 * Num(n) ** 2) + Num(3) / 2 * n * (a - b) * F / Z
            - F ** 2 * Num(n) ** 4 * (17 * n ** 2 - 3 * (a - b) ** 2 - 9 * m ** 2 + 19) / (16 * Z ** 4))


def _atomic_field(field):
    if isinstance(field, str):
        try:
            return Num(field)
        except ValueError:
            field = Quantity(field)
    if isinstance(field, Quantity):
        from ..constants import bohr_radius, elementary_charge, hartree_energy
        return Num(field.to("V/m").value) * Num(bohr_radius.value) * Num(elementary_charge.value) / Num(hartree_energy.value)
    return _real(field, "the field")


def stark_matrix(shells, m, field, charge=1):
    """The energies of hydrogen in an electric field from its matrix between the states of some shells.

    Parameters
    ----------
    shells : list of int
        The shells n that take part, such as [1, 2, 3].
    m : int
        The part of the angular momentum along the field.
    field : number or Quantity
        The electric field in atomic units, or with a unit.
    charge : int, optional
        The charge of the nucleus.

    Returns
    -------
    list of Num
        The energies in hartrees, the lowest first.

    Raises
    ------
    ValueError
        If no shell has a state with this m.

    See Also
    --------
    stark_energy : A formula to the second order.

    Notes
    -----
    Also an infinite number of bound shells isn't everything, because a field mixes in states where the electron is free. That makes about a fifth of the
    polarizability of the lowest state.

    Examples
    --------
    >>> [round(E, 6) for E in stark_matrix([2], 0, "1e-4")]
    [-0.1253, -0.1247]
    """
    from ..quantum_mechanics.systems import HydrogenAtom
    atom, F = HydrogenAtom(charge), _atomic_field(field)
    states = [(n, l) for n in shells for l in range(abs(m), _count_of(n, "n", 1))]
    if not states:
        raise ValueError("no shell has a state with this m")
    H = [[Num(0)] * len(states) for _ in states]
    for i, (n, l) in enumerate(states):
        H[i][i] = atom.energy(n)
        for k, (p, q) in enumerate(states[:i]):
            if abs(l - q) == 1:
                H[i][k] = H[k][i] = F * _along(atom, (n, l), (p, q), m)
    return [value.real for value, _ in sorted(_hermitian_eigen(Matrix(H)), key=lambda t: t[0])]


def _along(atom, a, b, m):
    """The integral of z between two states."""
    l = max(a[1], b[1])
    return atom.radial_dipole(a, b) * sqrt(Num(l * l - m * m) / (4 * l * l - 1))


# ----- one electron far outside -----

# The quantum defects d0 and d2 by l and j, from measured spectra (Gallagher's book, Li and others 2003, Weber and Sansonetti 1987).
_DEFECTS = {
    "H": {}, "Li": {(0, 1): ("0.3995101", "0.0290"), (1, 1): ("0.0471780", "-0.024"), (1, 3): ("0.0471665", "-0.024"), (2, 3): ("0.002129", "-0.01491"),
                    (2, 5): ("0.002129", "-0.01491")},
    "Na": {(0, 1): ("1.34796938", "0.0609892"), (1, 1): ("0.85544502", "0.112067"), (1, 3): ("0.85462615", "0.112344"),
           (2, 3): ("0.014909286", "-0.042506"), (2, 5): ("0.01492422", "-0.042585")},
    "K": {(0, 1): ("2.1801985", "0.13558"), (1, 1): ("1.713892", "0.233294"), (1, 3): ("1.710848", "0.235437"), (2, 3): ("0.2769700", "-1.024911"),
          (2, 5): ("0.2771580", "-1.025635")},
    "Rb": {(0, 1): ("3.1311804", "0.1784"), (1, 1): ("2.6548849", "0.2900"), (1, 3): ("2.6416737", "0.2950"), (2, 3): ("1.34809171", "-0.60286"),
           (2, 5): ("1.34646572", "-0.59600"), (3, 5): ("0.0165192", "-0.085"), (3, 7): ("0.0165437", "-0.086")},
    "Cs": {(0, 1): ("4.04935665", "0.2377037"), (1, 1): ("3.59158950", "0.360926"), (1, 3): ("3.5590599", "0.392469"), (2, 3): ("2.475365", "0.5554"),
           (2, 5): ("2.46631524", "0.01381"), (3, 5): ("0.03341424", "-0.198674"), (3, 7): ("0.033537", "-0.191")}}
_MASSES = {"H": "1.00782503", "Li": "7.01600344", "Na": "22.98976928", "K": "38.96370649", "Rb": "86.90918053", "Cs": "132.90545196"}
_FIRST = {"H": (1, 2, 3), "Li": (2, 2, 3), "Na": (3, 3, 3), "K": (4, 4, 3), "Rb": (5, 5, 4), "Cs": (6, 6, 5)}       # the lowest free n for s, p, d


# The measured energies to take the electron away from the ground state, in 1/cm.
_GROUND = {"Li": "43487.114", "Na": "41449.451", "K": "35009.814", "Rb": "33690.81", "Cs": "31406.468"}


class RydbergAtom:
    """An atom with one electron far outside of the others, such as rubidium with n = 50.

    Parameters
    ----------
    element : str
        "H", "Li", "Na", "K", "Rb" or "Cs".

    Raises
    ------
    ValueError
        If it's another element.

    See Also
    --------
    HydrogenAtom : Without other electrons.
    HartreeFock : The inner electrons.

    Notes
    -----
    The other electrons only make the electron's n look smaller by a number that hardly depends on n: the quantum defect ``d0 + d2/(n - d0)^2``.
    It is large if the electron comes near the nucleus, for small l. The numbers were measured for large n, so levels below n = 8 or so are less exact,
    to 1 in 1000 or worse. The ground state has its own measured energy.

    Examples
    --------
    >>> atom = RydbergAtom("Rb")
    >>> atom.defect(50, "s"), round(atom.energy(50, "s").to("meV").value, 4)
    (3.1312616132, -6.1937)
    >>> round(atom.radius(50, "s"))                                   # in Bohr radii: larger than a virus
    3295
    """

    def __init__(self, element):
        if element not in _DEFECTS:
            raise ValueError("this is only known for H, Li, Na, K, Rb and Cs")
        self.element, self._known = element, _DEFECTS[element]
        m = Num(electron_mass.value) / Num(atomic_mass.value)
        self.mass = 1 - m / Num(_MASSES[element])                    # the reduced mass: the electron is in the atom's mass already

    def __repr__(self):
        return f"RydbergAtom({self.element!r})"

    def _numbers(self, n, l, j):
        from .atoms import LETTERS
        n, l = _count_of(n, "n", 1), LETTERS.index(l) if isinstance(l, str) and l in LETTERS else _count_of(l, "l")
        twice = 2 * l + 1 if j is None else _half(j)
        if l >= n or abs(twice - 2 * l) != 1:
            raise ValueError("there is no such state")
        if l < 3 and n < _FIRST[self.element][l]:
            raise ValueError("other electrons are in this shell")
        return n, l, twice

    def defect(self, n, l, j=None):
        """The quantum defect. Without j, for j = l + 1/2. It is 0 for a large l."""
        n, l, twice = self._numbers(n, l, j)
        first, second = (Num(c) for c in self._known.get((l, twice), (0, 0)))
        return round(first + second / (n - first) ** 2, 10)

    def energy(self, n, l, j=None):
        """The energy below that of a free electron, in eV."""
        from ..constants import hartree_energy
        if (n, l if not isinstance(l, str) else "spdf".find(l)) == (_FIRST[self.element][0], 0) and self.element in _GROUND:
            self._numbers(n, l, j)
            return Quantity(-Num(_GROUND[self.element]) / Num("8065.543937349212"), "eV")
        effective = n - self.defect(n, l, j)
        return Quantity(-self.mass * hartree_energy.value / (2 * effective ** 2), "J").to("eV")

    def wavelength(self, start, end):
        """The wavelength in vacuum of the light between two states (n, l) or (n, l, j).

        >>> round(RydbergAtom("Cs").wavelength((6, "s"), (40, "p")).to("nm").value, 1)
        319.2
        """
        return wavelength_of(self.energy(*end) - self.energy(*start))

    def radius(self, n, l, j=None):
        """The mean distance from the nucleus in Bohr radii, ``(3*n^2 - l(l + 1))/2`` with the effective n."""
        n, l, twice = self._numbers(n, l, j)
        effective = n - self.defect(n, l, _value(twice))
        return (3 * effective ** 2 - l * (l + 1)) / 2
