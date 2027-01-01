"""The levels of a molecule that turns."""

from ..constants import boltzmann_constant, planck_constant, speed_of_light
from ..core import float_functions as floats
from ..core.functions import exp
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..quantum_mechanics.potentials import _tridiagonal_values
from ..stochastic_processes.chances import _count_of, _positive_number

__all__ = ["RigidRotor"]


def kelvin(temperature):
    """A temperature as a number of kelvins."""
    T = Num(temperature.to("K").value) if isinstance(temperature, Quantity) else _real(temperature, "the temperature")
    if not T > 0:
        raise ValueError("the temperature must be above 0")
    return T


def second_radiation():
    """h*c/k in centimeters times kelvins: what makes a wave number a temperature."""
    return Num(planck_constant.value) * speed_of_light.value * 100 / boltzmann_constant.value


class RigidRotor:
    """A stiff molecule that turns: its levels for any three rotational constants.

    Parameters
    ----------
    A, B, C : number
        The rotational constants in 1/cm, in any order. One alone is a linear molecule.
    symmetry_number : int, optional
        How many rotations put the molecule on itself: 2 for water, 12 for methane.

    Raises
    ------
    ValueError
        If there are two constants, or one isn't above 0.

    See Also
    --------
    Molecule.rotor : From the places of the atoms.
    rotational_spectrum : The lines.
    DiatomicMolecule : With vibration.

    Notes
    -----
    The energy is the mean of ``A*J_a^2 + B*J_b^2 + C*J_c^2``. For a linear molecule that is ``B*J(J + 1)``, for a symmetric top there is also ``(A - B)*K^2``, and for
    three different constants a matrix gives 2J + 1 levels for each J. Their names J_KaKc say what K would be if B moved to C and to A.

    Examples
    --------
    >>> RigidRotor(2).levels(2)
    [(12, 5, (2,))]
    >>> water = Molecule("water").rotor()
    >>> [(round(E, 2), names) for E, count, names in water.levels(1)]
    [(24.08, (1, 0, 1)), (36.83, (1, 1, 1)), (41.9, (1, 1, 0))]
    """

    def __init__(self, A, B=None, C=None, symmetry_number=1):
        given = [_positive_number(c, "a rotational constant") for c in (A, B, C) if c is not None]
        if len(given) == 2:
            raise ValueError("this needs one constant for a linear molecule, or three")
        self.constants = sorted(given, reverse=True)
        self.symmetry_number = _count_of(symmetry_number, "symmetry_number", 1)

    def __repr__(self):
        return f"RigidRotor({', '.join(str(round(c, 6)) for c in self.constants)})"

    @property
    def kind(self):
        """ "linear", "spherical", "symmetric" or "asymmetric"."""
        if len(self.constants) == 1:
            return "linear"
        a, b, c = self.constants
        near = [abs(x - y) < Num("1e-6") * a for x, y in ((a, b), (b, c))]
        return "spherical" if all(near) else "symmetric" if any(near) else "asymmetric"

    def levels(self, J):
        """The levels with the total angular momentum J, the lowest first: a list of (energy in 1/cm, how many states, name).

        The name is (J,) for a linear molecule or a ball, (J, K) for a symmetric top, and (J, Ka, Kc) else. The states count the 2J + 1 directions in space.
        """
        J = _count_of(J, "J")
        many = 2 * J + 1
        if self.kind == "linear":
            return [(self.constants[0] * J * (J + 1), many, (J,))]
        a, b, c = self.constants
        if self.kind == "spherical":
            return [(b * J * (J + 1), many * many, (J,))]
        if self.kind == "symmetric":
            flat = abs(a - b) < abs(b - c)                                      # like a coin: a = b
            pair, single = ((a + b) / 2, c) if flat else ((b + c) / 2, a)
            return sorted(((pair * J * (J + 1) + (single - pair) * K * K, many * (2 if K else 1), (J, K)) for K in range(J + 1)), key=lambda t: t[0])
        # In the states with K along the axis a, only K and K + 2 are mixed.
        found = []
        for first in (-J, 1 - J):
            ks = list(range(first, J + 1, 2))
            if not ks:
                continue
            x = J * (J + 1)
            around = [float((b + c) / 2 * (x - k * k) + a * k * k) for k in ks]
            beside = [float(b - c) / 4 * floats.sqrt((x - k * (k + 1)) * (x - (k + 1) * (k + 2))) for k in ks[:-1]]
            found += [_rounded(Num(E), 13, 1) for E in _tridiagonal_values(around, beside)]
        names = [(J, (k + 1) // 2, J - k // 2) for k in range(many)]
        return [(E, many, name) for E, name in zip(sorted(found), names)]

    def partition_function(self, temperature):
        """The sum of exp(-energy/(k*T)) over all states, divided by the symmetry number.

        >>> round(RigidRotor(1.9225).partition_function(300), 2)                 # carbon monoxide
        108.79
        """
        beta = second_radiation() / kelvin(temperature)
        total, J = Num(0), 0
        while True:
            part = sum((count * exp(-beta * E) for E, count, _ in self.levels(J)), Num(0))
            total += part
            J += 1
            if part < Num("1e-12") * total and beta * self.constants[-1] * J * J > 20:
                return _rounded(total / self.symmetry_number, 11)
            if J > 400:
                raise ValueError("the temperature is too high for this")


def populations(levels, temperature):
    """How likely each of some levels (energy in 1/cm, states) is."""
    beta = float(second_radiation() / kelvin(temperature))
    low = min(float(E) for E, _ in levels)
    parts = [n * floats.exp(-beta * (float(E) - low)) for E, n in levels]
    total = sum(parts)
    return [p / total for p in parts]
