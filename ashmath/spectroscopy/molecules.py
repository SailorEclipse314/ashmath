"""Lines of molecules: rotation, vibration, Raman's scattering, and electrons that jump while the molecule swings."""

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_physics.diatomic import DiatomicMolecule, MorsePotential
from ..molecular_physics.molecules import Molecule
from ..molecular_physics.rotation import RigidRotor, kelvin, second_radiation
from ..stochastic_processes.chances import _count_of
from .shapes import LineSpectrum

__all__ = ["rotational_spectrum", "vibrational_spectrum", "raman_spectrum", "infrared_spectrum", "franck_condon_factors", "rotation_from_lines"]

_SPINS = {"H": (1, 2), "D": (1, 1), "N": (1, 1), "O": (0, 1), "F": (1, 2), "Cl": (3, 2), "Br": (3, 2), "I": (5, 2), "C": (0, 1)}


def _warmth(temperature):
    return float(second_radiation() / kelvin(temperature))


def _finished(lines, least):
    """A LineSpectrum whose strongest line is 1, without the very weak ones."""
    top = max((s for _, s, _ in lines), default=0.0)
    return LineSpectrum([(x, _rounded(Num(s / top), 10), label) for x, s, label in lines if s >= least * top and s > 0])


def _torn(molecule, v, J):
    """Does the formula for the energy stop growing here? Then it's no longer right, and the molecule is nearly torn apart."""
    return isinstance(molecule, DiatomicMolecule) and molecule.energy(v, J + 2) <= molecule.energy(v, J + 1)


def _spin_weight(molecule, J):
    """How many states of the nuclei go with this J, if the two are the same."""
    a, b = molecule.atoms
    if a != b:
        return 1.0
    if a not in _SPINS:
        raise ValueError(f"the spin of the nucleus of {a} isn't known here")
    up, down = _SPINS[a]
    spin = up / down
    even = J % 2 == 0
    if a == "O":                                                                # the electrons of O2 are antisymmetric: only odd J
        return 0.0 if even else 1.0
    same = (spin + 1) * (2 * spin + 1)                                          # symmetric states of the two spins
    other = spin * (2 * spin + 1)
    return same if even == (down == 1) else other


def _checked(molecule):
    if isinstance(molecule, str):
        return DiatomicMolecule(molecule) if molecule in DiatomicMolecule.known() else Molecule(molecule)
    return molecule


def rotational_spectrum(molecule, temperature=298.15, least=0.001):
    """The lines in microwaves and the far infrared that a gas takes up when its molecules turn faster.

    Parameters
    ----------
    molecule : DiatomicMolecule, RigidRotor, Molecule or str
        A linear molecule or a symmetric top, such as "CO" or "ammonia".
    temperature : Quantity or number, optional
        In kelvins.
    least : number, optional
        Leave out lines that are weaker than this part of the strongest one.

    Returns
    -------
    LineSpectrum
        In 1/cm, with the strongest line as 1. The label is the J from where it starts.

    Raises
    ------
    ValueError
        If the molecule has no dipole that turns (two equal atoms, a ball, a center), or is an asymmetric top.

    See Also
    --------
    raman_spectrum : Sees molecules without a dipole as well.
    rotation_from_lines : The other way round.

    Notes
    -----
    J goes to J + 1 and K stays, so the lines are at 2B(J + 1), nearly the same distance from each other. The strength is the number of molecules there, times the chance, times
    the frequency, less what light makes fall back. The lines of an asymmetric top such as water depend on how its dipole lies. They aren't done here, but
    ``RigidRotor.levels`` has the levels.

    Examples
    --------
    >>> lines = rotational_spectrum("CO")
    >>> [round(x, 3) for x in lines.positions[:3]], lines.strongest()[0].label
    ([3.845, 7.69, 11.535], 'J=12')
    """
    molecule, beta = _checked(molecule), _warmth(temperature)
    if isinstance(molecule, DiatomicMolecule):
        if molecule.atoms[0] == molecule.atoms[1]:
            raise ValueError("two equal atoms have no dipole, so this spectrum has no lines. raman_spectrum has some")

        def levels(J):
            return [(molecule.energy(0, J) - molecule.energy(0), 2 * J + 1, 0)]
        small = float(molecule.Be)
    else:
        if isinstance(molecule, Molecule):
            if not _has_dipole(molecule.point_group):
                raise ValueError("this molecule has no dipole, so this spectrum has no lines")
            molecule = molecule.rotor()
        if not isinstance(molecule, RigidRotor):
            raise TypeError("this needs a molecule")
        if molecule.kind == "spherical":
            raise ValueError("a ball has no dipole, so this spectrum has no lines")
        if molecule.kind == "asymmetric":
            raise ValueError("the lines of an asymmetric top aren't done here. RigidRotor.levels has the levels")

        def levels(J):
            return [(E, count, name[1] if len(name) > 1 else 0) for E, count, name in molecule.levels(J)]
        small = float(molecule.constants[-1])
    lines, J = [], 0
    while True:
        above, strength, place = {K: E for E, _, K in levels(J + 1)}, 0.0, None
        for E, count, K in levels(J):
            x = float(above[K] - E)
            part = count * floats.exp(-beta * float(E)) * ((J + 1) ** 2 - K * K) / ((J + 1) * (2 * J + 1)) * x * (1 - floats.exp(-beta * x))
            strength += part                                                    # all K are at the same place
            place = above[K] - E
        lines.append((_rounded(place, 12), strength, f"J={J}"))
        J += 1
        if beta * small * J * J > 30 and strength < least * 1e-3 * max(s for _, s, _ in lines) or J > 500 or _torn(molecule, 0, J):
            return _finished(lines, least)


def _has_dipole(group):
    """A dipole stays only if x, y or z keeps its sign in all operations: then the first label is among those for infrared light."""
    if group.linear:
        return group.name != "D*h"
    return next(name for name, row in group._table() if all(abs(c - 1) < 1e-6 for c in row)) in group.infrared()


def vibrational_spectrum(molecule, temperature=298.15, start=0, end=1, least=0.001):
    """The band in the infrared where a molecule with two atoms starts to swing, with a line for each rotation.

    Parameters
    ----------
    molecule : DiatomicMolecule or str
        Such as "HCl".
    temperature : Quantity or number, optional
        In kelvins.
    start, end : int, optional
        The levels of the vibration. 0 to 1 is the strong one. 0 to 2 is the first overtone.
    least : number, optional
        Leave out lines that are weaker than this part of the strongest one.

    Returns
    -------
    LineSpectrum
        In 1/cm, with the strongest line as 1. "P(J)" goes from J to J - 1, and "R(J)" to J + 1.

    Raises
    ------
    ValueError
        If both atoms are the same, or end isn't above start.

    See Also
    --------
    rotational_spectrum : Without vibration.
    infrared_spectrum : For more atoms.

    Notes
    -----
    J has to change by 1, so there is a gap in the middle. Only NO also has a weak line there, since its electrons turn as well.

    Examples
    --------
    >>> band = vibrational_spectrum("HCl")
    >>> [(label, round(band[label].position, 2)) for label in ("P(2)", "P(1)", "R(0)", "R(1)")]       # measured: 2843.6, 2865.1, 2906.2, 2925.9
    [('P(2)', 2842.95), ('P(1)', 2864.43), ('R(0)', 2905.57), ('R(1)', 2925.21)]
    >>> band.strongest()[0].label
    'R(2)'
    """
    if isinstance(molecule, str):
        molecule = DiatomicMolecule(molecule)
    if molecule.atoms[0] == molecule.atoms[1]:
        raise ValueError("two equal atoms have no dipole, so this spectrum has no lines. raman_spectrum has some")
    start, end = _count_of(start, "start"), _count_of(end, "end")
    if end <= start:
        raise ValueError("end must be above start")
    beta, lines, J = _warmth(temperature), [], 0
    low = float(molecule.energy(start))
    while True:
        E = molecule.energy(start, J)
        many, strength = floats.exp(-beta * (float(E) - low)), 0.0
        for name, to, size in (("P", J - 1, J), ("R", J + 1, J + 1)):
            if to >= 0:
                x = molecule.energy(end, to) - E
                strength = many * size * float(x)
                lines.append((_rounded(x, 12), strength, f"{name}({J})"))
        J += 1
        if beta * float(molecule.Be) * J * J > 30 and strength < least * 1e-3 * max(s for _, s, _ in lines) or J > 300 or _torn(molecule, start, J):
            return _finished(lines, least)


def raman_spectrum(molecule, temperature=298.15, least=0.001):
    """How much energy light loses or wins when it's scattered by a linear molecule that turns.

    Parameters
    ----------
    molecule : DiatomicMolecule or str
        Such as "N2".
    temperature : Quantity or number, optional
        In kelvins.
    least : number, optional
        Leave out lines that are weaker than this part of the strongest one.

    Returns
    -------
    LineSpectrum
        The shifts in 1/cm: above 0 for light that lost energy, "S(J)" from J to J + 2, and below 0 for light that won some, "O(J)" from J to J - 2. The strongest
        line is 1.

    Raises
    ------
    ValueError
        If the spin of the nuclei isn't known.

    See Also
    --------
    rotational_spectrum : Only for molecules with a dipole.

    Notes
    -----
    If both nuclei are the same, their spins decide how many molecules have an even and an odd J. In nitrogen the even lines are twice as strong, and oxygen has only odd
    ones.

    Examples
    --------
    >>> nitrogen = raman_spectrum("N2")
    >>> round(nitrogen["S(0)"].position, 2), round(nitrogen["S(8)"].strength / nitrogen["S(7)"].strength, 1)
    (11.94, 1.9)
    >>> [line.label for line in raman_spectrum("O2") if line.position > 0][:3]
    ['S(1)', 'S(3)', 'S(5)']
    """
    if isinstance(molecule, str):
        molecule = DiatomicMolecule(molecule)
    beta, lines, J, low = _warmth(temperature), [], 0, float(molecule.energy(0))
    while True:
        E = molecule.energy(0, J)
        many = _spin_weight(molecule, J) * floats.exp(-beta * (float(E) - low))
        up = 1.5 * (J + 1) * (J + 2) / (2 * J + 3)
        lines.append((_rounded(molecule.energy(0, J + 2) - E, 12), many * up, f"S({J})"))
        if J > 1:
            lines.append((_rounded(molecule.energy(0, J - 2) - E, 12), many * 1.5 * J * (J - 1) / (2 * J - 1), f"O({J})"))
        J += 1
        if beta * float(molecule.Be) * J * J > 40 or J > 400 or _torn(molecule, 0, J):
            return _finished(lines, least)


def infrared_spectrum(vibrations, charges=None, raman=False):
    """The lines of a molecule with more atoms in the infrared, one for each kind of vibration.

    Parameters
    ----------
    vibrations : MolecularVibrations
        From `Molecule.vibrations`.
    charges : dict, optional
        {symbol: charge in elementary charges}, such as {"O": -0.66, "H": 0.33}. If each atom carries this charge with it, that gives the strength in km/mol. Without it the
        strength is the number of vibrations at this place.
    raman : bool, optional
        The lines in Raman's scattering instead.

    Returns
    -------
    LineSpectrum
        In 1/cm. The label is the symmetry.

    Raises
    ------
    ValueError
        If the charge of an element is missing, or charges are given for Raman's lines.

    See Also
    --------
    Molecule.vibrations : How stiff the bonds are.
    vibrational_spectrum : Two atoms, with the rotation.

    Examples
    --------
    >>> modes = Molecule("CO2").vibrations({("C", "O"): 1550}, {("O", "C", "O"): 0.78})
    >>> [(round(line.position), line.label) for line in infrared_spectrum(modes)]
    [(672, 'Piu'), (2455, 'Sigmau+')]
    >>> [(round(line.position), line.label) for line in infrared_spectrum(modes, raman=True)]
    [(1282, 'Sigmag+')]
    """
    if raman and charges:
        raise ValueError("charges don't say how strong Raman's lines are")
    seen, symbols, lines = vibrations.raman if raman else vibrations.infrared, vibrations.molecule.symbols, []
    if charges and any(s not in charges for s in symbols):
        raise ValueError("this needs a charge for each element")
    for members in vibrations._groups():
        strength = 0.0
        for k in members:
            if seen[k] and charges:
                v = [c * s for c, s in zip(vibrations._vectors[k], vibrations._scale)]
                for axis in range(3):
                    strength += sum(float(charges[s]) * v[3 * i + axis] for i, s in enumerate(symbols)) ** 2 * 974.88       # km/mol per (e^2/u)
            elif seen[k]:
                strength += 1
        if any(seen[k] for k in members):
            lines.append((vibrations.frequencies[members[0]], _rounded(Num(strength), 9), vibrations.symmetries[members[0]]))
    return LineSpectrum(lines)


def overlap_integral(first, v, second, w, weight=None):
    """The integral of two wave functions of Morse's potentials, as a float."""
    f, g = first._wave(v), second._wave(w)
    (a, b), (c, d) = first._ends(v), second._ends(w)
    low, high = float(max(a, c)), float(min(b, d))
    if high <= low:
        return 0.0
    waves = 2 * floats.pi / floats.sqrt(max(float(first.depth / first._unit), float(second.depth / second._unit)))        # the shortest wave
    n = max(int((high - low) / waves * 12), 200)
    h = (high - low) / n
    return h * sum(f(r) * g(r) * (weight(r) if weight else 1.0) for r in (low + k * h for k in range(n + 1)))


def franck_condon_factors(first, second, start=0, count=None):
    """How likely each vibration is after an electron jumped, which is so fast that the atoms stand still meanwhile.

    Parameters
    ----------
    first, second : MorsePotential
        The potential of the atoms before and after the jump, with the same masses.
    start : int, optional
        The vibration before.
    count : int, optional
        How many vibrations of the second one. Without it, all.

    Returns
    -------
    list of Num
        The square of the overlap of the two wave functions, for v = 0, 1, 2, ... Together they are 1, less the chance that the molecule breaks.

    Raises
    ------
    ValueError
        If the masses differ, or there is no such level.

    See Also
    --------
    MorsePotential : Its wave functions.

    Examples
    --------
    >>> ground = DiatomicMolecule("N2").morse()
    >>> excited = DiatomicMolecule(("N", "N"), 1733.39, 14.122, 1.63745).morse()            # the state B of nitrogen, with longer bonds
    >>> [round(p, 3) for p in franck_condon_factors(ground, excited, count=4)]
    [0.062, 0.149, 0.196, 0.19]
    >>> [round(p, 6) for p in franck_condon_factors(ground, ground, count=3)]
    [1, 0, 0]
    """
    if not isinstance(first, MorsePotential) or not isinstance(second, MorsePotential):
        raise TypeError("this needs two MorsePotentials")
    if abs(first.mass - second.mass) > Num("1e-6") * first.mass:
        raise ValueError("both potentials need the same masses")
    first.energy(start)
    many = second.count if count is None else min(_count_of(count, "count", 1), second.count)
    return [_rounded(Num(round(overlap_integral(first, start, second, w) ** 2, 11)), 11) for w in range(many)]


def rotation_from_lines(positions, first=0):
    """The rotational constant of a linear molecule from the lines of its spectrum.

    Parameters
    ----------
    positions : list
        The wave numbers of the lines from J to J + 1, one after another.
    first : int, optional
        J of the first one.

    Returns
    -------
    (Num, Num)
        B, and how much the molecule is pulled apart, D (0 if there is only one line), in the same unit as the lines.

    Raises
    ------
    ValueError
        If there is no line.

    See Also
    --------
    rotational_spectrum : The other way round.
    DiatomicMolecule.bond_length : The distance of the atoms from B.

    Notes
    -----
    The lines are at ``2B(J + 1) - 4D(J + 1)^3``. This is the best straight line for position/(J + 1) against (J + 1)^2.

    Examples
    --------
    >>> B, D = rotation_from_lines([3.84503, 7.68992, 11.53451, 15.37867])
    >>> round(B, 5), round(D, 7)
    (1.92253, 0.0000061)
    """
    k0 = _count_of(first, "first") + 1
    points = [(Num((k0 + i) ** 2), _real(x, "a position") / (k0 + i)) for i, x in enumerate(positions)]
    if not points:
        raise ValueError("there are no lines")
    n = len(points)
    x, y = sum((p for p, _ in points), Num(0)) / n, sum((q for _, q in points), Num(0)) / n
    if n == 1:
        return y / 2, Num(0)
    slope = sum(((p - x) * (q - y) for p, q in points), Num(0)) / sum(((p - x) ** 2 for p, _ in points), Num(0))
    return _rounded((y - slope * x) / 2, 14), _rounded(-slope / 4, 14)
