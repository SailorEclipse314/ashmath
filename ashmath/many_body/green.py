"""Green's functions of many particles, and sums over imaginary frequencies."""

from ..calculus.series import inf, nsum
from ..core import float_functions as floats
from ..core.functions import pi
from ..core.matrix import inverse, Matrix
from ..core.num import I, Num
from ..measure_theory.integrating import _real, _rounded
from ..stochastic_processes.chances import _count_of, _positive_number

__all__ = ["ManyBodyGreenFunction", "matsubara_frequency", "matsubara_sum"]


def _number(z, size, digits=10):
    z = complex(z)
    a, b = (_rounded(Num(x), digits, size) for x in (z.real, z.imag))
    return Num(a, b) if b else a + 0


class ManyBodyGreenFunction:
    """A Green's function G(z), as the sum of weight/(z - energy) over its poles.

    The poles are the energies that it takes to add a particle, and above them minus those to take one out. You usually get it from
    `ManyBodySystem.green_function`, `QuadraticSystem.green_function` or `MeanFieldState.green_function`.

    Parameters
    ----------
    poles : list
        ``[(energy, weight), ...]``, where the weight is a number, or a matrix for several states.

    Raises
    ------
    ValueError
        If there is no pole, or the matrices have different sizes.

    See Also
    --------
    matsubara_sum : Sums over imaginary energies.
    GreenFunction : Those of differential equations.

    Examples
    --------
    Two places with a repulsion of 4, and one electron on each:

    >>> model = HubbardModel(2, 1, 4, up=1, down=1, chemical_potential=2)
    >>> G = model.green_function((0, "up"))
    >>> G(0), G.weight
    (0, 1)
    >>> [E for E, _ in G.poles]
    [-3.828427125, -1.828427125, 1.828427125, 3.828427125]
    """

    def __init__(self, poles):
        lines, single, sizes = [], False, set()
        for E, w in poles:
            if isinstance(w, Matrix):
                rows = [[complex(Num(x)) for x in row] for row in w.entries]
                if len(rows) != len(rows[0]):
                    raise ValueError("the weights must be square matrices")
            else:
                single, rows = True, [[complex(Num(w))]]
            sizes.add(len(rows))
            lines.append((float(_real(E, "an energy")), rows))
        if len(sizes) != 1:
            raise ValueError("this needs at least one pole, and weights of the same size")
        self._set(lines, single, None, None, 1)

    @classmethod
    def _made(cls, lines, single, operators, hamiltonian, sign):
        self = object.__new__(cls)
        self._set(lines, single, operators, hamiltonian, sign)
        return self

    def _set(self, lines, single, operators, hamiltonian, sign):
        self._single, self._operators, self._hamiltonian, self._sign, self._own = single, operators, hamiltonian, sign, None
        self._top = max([abs(E) for E, _ in lines] + [1e-300])
        self._poles, last = [], None
        for E, R in sorted(lines, key=lambda t: t[0]):
            if self._poles and E - last < 1e-8 * self._top:
                new = self._poles[-1]
                # the place of a pole that is made of several is their weighted middle
                a, b = _share(new[1]), _share(R)
                new[0] = (new[0] * a + E * b) / (a + b) if a + b else E
                new[1] = [[x + y for x, y in zip(r, s)] for r, s in zip(new[1], R)]
            else:
                self._poles.append([E, R])
            last = E
        most = max([_share(R) for _, R in self._poles] + [1e-300])
        self._poles = [(E, R) for E, R in self._poles if _share(R) > 1e-12 * most]

    def __repr__(self):
        n = len(self._poles)
        size = "" if self._single else f"{len(self._poles[0][1])}x{len(self._poles[0][1])}, "
        return f"<ManyBodyGreenFunction: {size}{n} pole{'s' * (n != 1)}>"

    def _shown(self, rows, size=1.0, digits=9):
        if self._single:
            return _number(rows[0][0], size, digits)
        return Matrix([[_number(x, size, digits) for x in row] for row in rows])

    @property
    def poles(self):
        """[(energy, weight)], the lowest first. Poles at the same energy are added up."""
        return [(_rounded(Num(E), 10, self._top), self._shown(R)) for E, R in self._poles]

    @property
    def weight(self):
        """All weights together. It's 1, or the unit matrix, if nothing is missing."""
        n = len(self._poles[0][1])
        return self._shown([[sum(R[i][j] for _, R in self._poles) for j in range(n)] for i in range(n)])

    def _at(self, z):
        z, n = complex(Num(z)), len(self._poles[0][1])
        shares = [(1 / (z - E), R) for E, R in self._poles]
        return [[sum([c * R[i][j] for c, R in shares]) for j in range(n)] for i in range(n)]

    def __call__(self, z):
        """G(z) for a complex energy z.

        Parameters
        ----------
        z : number
            Not one of the poles. Add a small imaginary part, such as ``I/10``, to see them with that width.

        Returns
        -------
        Num or Matrix
            One number, or a matrix for several states.
        """
        rows = self._at(z)
        return self._shown(rows, sum([_share(R) / abs(complex(Num(z)) - E) for E, R in self._poles]), 10)

    def spectral_function(self, energy, width="0.1"):
        """How many states there are at an energy: -Im(G)/pi, summed over the states if there are several.

        Parameters
        ----------
        energy : number
            Where.
        width : number, optional
            How far each line is smeared out (half of its width at half height).

        Returns
        -------
        Num
            Its integral over all energies is the sum of the weights.

        Examples
        --------
        >>> G = ManyBodyGreenFunction([(-2, "0.5"), (2, "0.5")])
        >>> round(G.spectral_function(2), 4), round(G.spectral_function(0), 4)
        (1.5925, 0.0079)
        """
        w = float(_positive_number(width, "width"))
        E = float(_real(energy, "the energy"))
        return _rounded(Num(self._spectrum(E, w)), 10)

    def _spectrum(self, E, w):
        return sum([_trace(R).real * w / ((E - e) ** 2 + w * w) for e, R in self._poles]) / floats.pi

    def curve(self, width="0.1", points=400, low=None, high=None):
        """The spectral function as points for a plot.

        Parameters
        ----------
        width : number, optional
            How far each line is smeared out.
        points : int, optional
            How many points.
        low, high : number, optional
            The first and the last energy. By default a bit more than all poles.

        Returns
        -------
        list of (Num, Num)
            Energies and values, for `Plot.points`.
        """
        w, n = float(_positive_number(width, "width")), _count_of(points, "points", 2)
        a = self._poles[0][0] - 10 * w if low is None else float(_real(low, "low"))
        b = self._poles[-1][0] + 10 * w if high is None else float(_real(high, "high"))
        return [(_rounded(Num(E), 10), _rounded(Num(self._spectrum(E, w)), 8)) for k in range(n) for E in [a + (b - a) * k / (n - 1)]]

    def _free(self):
        """The matrix of the energy of one particle, among the chosen states."""
        from .ladder import LadderOperator
        if self._own is None:
            H, ops = self._hamiltonian, self._operators
            if H is None or not H.conserves_particles():
                raise ValueError("there is no self-energy without an energy that keeps the number of particles")
            alone = LadderOperator._make({key: c for key, c in H._terms.items() if len(key[0]) == 1})
            rows = []
            for A in ops:
                moved = A * alone - alone * A
                row = [(moved * B.H).vacuum_mean() for B in ops]
                rest = moved - sum(h * B for h, B in zip(row, ops))
                if any(abs(c) > Num("1e-12") for c in rest._terms.values()):
                    raise ValueError("a particle can jump from these states to others, so they have no self-energy of their own. Take all states")
                rows.append([complex(h) for h in row])
            self._own = rows
        return self._own

    def self_energy(self, z):
        """What the forces between the particles add to the energy of one of them: z - h - 1/G(z), by Dyson's equation.

        Parameters
        ----------
        z : number
            A complex energy.

        Returns
        -------
        Num or Matrix
            0 for particles that don't feel each other.

        Raises
        ------
        ValueError
            If particles can jump from the chosen states to others.

        Examples
        --------
        For one place with a repulsion U and one electron, it's U/2 + U^2/(4*z), if energies count from the middle:

        >>> n = number_operator
        >>> atom = ManyBodySystem(4*n("up")*n("down") - 2*n("up") - 2*n("down"))
        >>> atom.green_function("up").self_energy(I)
        2 - 4i
        """
        h, n = self._free(), len(self._poles[0][1])
        z = Num(z)
        G = Matrix([[Num(x) for x in row] for row in self._at(z)])
        back = inverse(G)
        size = max(abs(complex(z)), self._top)
        return self._shown([[complex(z * (i == j) - Num(h[i][j]) - back[i, j]) for j in range(n)] for i in range(n)], size)


def _trace(R):
    return sum([R[k][k] for k in range(len(R))])


def _share(R):
    return sum([abs(R[k][k]) for k in range(len(R))])


def _half(kind):
    if kind not in ("fermions", "bosons"):
        raise ValueError('kind must be "fermions" or "bosons"')
    return int(kind == "fermions")


def matsubara_frequency(n, temperature, kind="fermions"):
    """The imaginary frequencies at which particles at a temperature are described: (2n + 1)*pi*T for fermions and 2n*pi*T for bosons.

    Parameters
    ----------
    n : int
        The number of the frequency, also below 0.
    temperature : number
        In units of the energy.
    kind : str, optional
        "fermions" or "bosons".

    Returns
    -------
    Num
        The frequency w. Green's functions are taken at I*w.

    See Also
    --------
    matsubara_sum : The sum over all of them.

    Examples
    --------
    >>> matsubara_frequency(0, 1) == pi(), matsubara_frequency(-1, "0.5") == -pi()/2
    (True, True)
    """
    if isinstance(n, bool) or Num(n) != int(Num(n)):
        raise ValueError("n must be a whole number")
    return (2 * int(Num(n)) + _half(kind)) * pi() * _positive_number(temperature, "the temperature")


def matsubara_sum(f, temperature, kind="fermions"):
    """T times the sum of f(I*w) over all Matsubara frequencies w, above and below 0.

    Parameters
    ----------
    f : function
        A function of a complex energy. If it only falls as 1/z, the terms for w and -w are added first, so the sum still has a value.
    temperature : number
        In units of the energy.
    kind : str, optional
        "fermions" or "bosons".

    Returns
    -------
    Num
        The sum, to Num.precision digits.

    Raises
    ------
    ArithmeticError
        If it doesn't converge.

    See Also
    --------
    matsubara_frequency : The single frequencies.
    ManyBodyGreenFunction : What is usually summed.

    Notes
    -----
    For G(z) = 1/(z - E) the sum is 1/(exp(E/T) + 1) - 1/2 for fermions, and -1/(exp(E/T) - 1) - 1/2 for bosons. The 1/2 is there because G jumps by 1 when a particle is taken out just
    before or just after it was put in. To get the number of particles, add 1/2 for fermions.

    Examples
    --------
    >>> matsubara_sum(lambda z: 1/(z - 1), 2) + 0.5
    0.37754066879814543536109943425449152124672063469109
    >>> close = matsubara_sum(lambda z: 1/(z - 1)**2, 2, "bosons") - exp(0.5)/(exp(0.5) - 1)**2/2
    >>> abs(close) < Num("1e-45")
    True
    """
    odd, T = _half(kind), _positive_number(temperature, "the temperature")

    def both(n):
        w = I * (2 * n + odd) * pi() * T
        return f(w) + f(-w)
    total = nsum(both, 0 if odd else 1, inf) + (0 if odd else f(Num(0)))
    return T * total
