"""Small changes of the energy, in space and in time, and the variational method."""

from ..calculus.integrals import integral
from ..core.functions import exp, pi
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..core.vector import Vector
from ..calculus.derivatives import derivative
from ..measure_theory.integrating import _more_digits, _real, _rounded
from ..operator_theory.finite_operators import _hermitian_eigen
from ..stochastic_processes.chances import _count_of, _positive_number
from .states import QuantumState, _clear, _groups, _hermitian, _inner, _straight
from .waves import _Axis, _interval, _number, _settle

__all__ = ["matrix_elements", "perturbed_levels", "variational_energy", "transition_amplitude", "golden_rule"]


def matrix_elements(states, operator):
    """The matrix of a function of the coordinates between some wave functions.

    Parameters
    ----------
    states : list of WaveFunction
        The states, all with the same coordinates.
    operator : function or list of functions
        What is between them, such as a potential. If it's a product, a list with a function (or None for 1) for each coordinate is faster.

    Returns
    -------
    Matrix
        Row i and column j have the integral of ``conj(states[i])*operator*states[j]``.

    See Also
    --------
    WaveFunction.overlap : One of them.
    perturbed_levels : What the energies do.

    Examples
    --------
    An electric field mixes the states 2s and 2p of hydrogen (Stark effect), so their energy changes by 3, 0, 0 and -3 times the field:

    >>> atom = HydrogenAtom()
    >>> states = [atom.state(2, l, m) for l, m in ((0, 0), (1, 0), (1, 1), (1, -1))]
    >>> z = matrix_elements(states, [lambda r: r, cos, None])
    >>> z[0, 1], z[2, 3]
    (-3, 0)
    """
    states = list(states)
    n, out = len(states), {}
    for i in range(n):
        for j in range(i, n):
            out[i, j] = states[i].overlap(states[j], operator)
            out[j, i] = out[i, j].conjugate() if i != j else out[i, j]
    return Matrix([[out[i, j] for j in range(n)] for i in range(n)])


class PerturbedLevel:
    """An energy level that moves if the energy changes a little: energy + first*t + second*t^2."""

    def __init__(self, energy, first, second, state):
        self._numbers, self.state = (energy, first, second), state

    @property
    def energy(self):
        """The level without the change."""
        return self._numbers[0] + 0

    @property
    def first(self):
        """How fast it moves."""
        return self._numbers[1] + 0

    @property
    def second(self):
        """The number with t**2."""
        return self._numbers[2] + 0

    def __call__(self, t):
        """About the energy of H + t*V."""
        t = Num(t)
        return self.energy + self.first * t + self.second * t * t

    def __repr__(self):
        return f"PerturbedLevel(energy={self.energy}, first={self.first}, second={self.second})"


@_more_digits
def perturbed_levels(H, V):
    """How the energy levels of H move if it becomes H + t*V, to the second order in t. Several states may have the same energy.

    Parameters
    ----------
    H, V : Matrix or list
        Hermitian matrices: the energy, and what is added.

    Returns
    -------
    list
        For each level, the lowest first, an object with the energy, the first and the second correction, and the state that it
        starts from as a QuantumState. Calling it with t gives the energy.

    Raises
    ------
    ValueError
        If the matrices aren't Hermitian or have different sizes.

    See Also
    --------
    perturbation_series : Any order, if all levels are different.
    matrix_elements : Makes the matrix V from wave functions.

    Notes
    -----
    If states have the same energy, V decides which of their mixtures count. If it doesn't tell them apart either, the second order does.

    Examples
    --------
    The first two levels are equal, and V splits them:

    >>> levels = perturbed_levels([[1, 0, 0], [0, 1, 0], [0, 0, 3]], [[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    >>> levels
    [PerturbedLevel(energy=1, first=-1, second=0), PerturbedLevel(energy=1, first=1, second=-1), PerturbedLevel(energy=3, first=0, second=1)]
    >>> levels[1](0.01)
    1.0099
    """
    H, V = _hermitian(H, "the energy"), _hermitian(V, "the change")
    if H.shape != V.shape:
        raise ValueError("the two matrices must have the same size")
    groups, out = _groups(H), []
    for energy, states in groups:
        others = [(e, x) for e, xs in groups if e != energy for x in xs]
        for first, mixed in _groups(_within(states, states, lambda x: V @ x)):
            vectors = [_combined(c, states) for c in mixed]
            moved = [V @ x for x in vectors]
            links = [[_inner(y, m) / (energy - e) for e, y in others] for m in moved]
            full = [[_inner(y, m) for _, y in others] for m in moved]
            M = Matrix([[sum((a.conjugate() * b for a, b in zip(full[i], links[j])), Num(0)) for j in range(len(vectors))]
                        for i in range(len(vectors))])
            for second, c in _hermitian_eigen(M)[::-1]:
                out.append(PerturbedLevel(energy, _clear(first), _clear(second), QuantumState(_straight(_combined(c, vectors)))))
    return out


def _within(left, right, f):
    images = [f(x) for x in right]
    return Matrix([[_inner(a, b) for b in images] for a in left])


def _combined(numbers, vectors):
    total = vectors[0] * numbers[0]
    for c, x in zip(list(numbers)[1:], vectors[1:]):
        total = total + x * c
    return total


class VariationalResult:
    """The best energy of a family of trial functions: energy, parameters and state (a function)."""

    def __init__(self, energy, parameters, state):
        self.energy, self.parameters, self.state = energy, parameters, state

    def __repr__(self):
        return f"VariationalResult(energy={self.energy}, parameters={self.parameters})"


def variational_energy(trial, potential, start, dimension=1, on=None, mass=1, hbar=1):
    """The lowest mean energy of a family of trial functions. The true lowest level can't be above it.

    Parameters
    ----------
    trial : function
        Takes the parameters and gives a wave function, such as ``lambda a: lambda x: exp(-a*x**2)``. It doesn't have to be normalized.
    potential : function
        The potential energy V(x).
    start : number or list
        A guess for the parameter, or for each of them.
    dimension : int, optional
        With 2 or more, the trial functions and V depend on the distance r from the middle.
    on : str or pair, optional
        The interval, if it's not the whole line or all distances.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.

    Returns
    -------
    VariationalResult
        With the energy, the parameters and the best function. The energy has up to 14 digits and the parameters about 8.

    Raises
    ------
    ArithmeticError
        If it finds no lowest energy.

    See Also
    --------
    WaveFunction.energy : For one function.
    RadialPotential, SchrodingerOperator : The exact levels.

    Examples
    --------
    Bell curves for an atom of hydrogen get to -4/(3*pi), and the exact function gives -1/2:

    >>> best = variational_energy(lambda a: lambda r: exp(-a*r**2), lambda r: -1/r, 0.5, dimension=3)
    >>> round(best.energy + 4/(3*pi()), 13), round(best.parameters - 8/(9*pi()), 7)
    (0, 0)
    >>> variational_energy(lambda a: lambda r: exp(-a*r), lambda r: -1/r, 0.5, dimension=3).energy
    -0.5
    """
    several = isinstance(start, (list, tuple, Vector))
    place = [_real(c, "start") for c in (start if several else [start])]
    d = _count_of(dimension, "the dimension", 1)
    factor = _positive_number(hbar, "hbar") ** 2 / (2 * _positive_number(mass, "mass"))
    from ..calculus.series import inf
    interval = _interval(on) if on is not None or d == 1 else (Num(0), inf)
    weight = None if d == 1 else (lambda r: r ** (d - 1))

    def energy(p):
        f = trial(*p)
        g, slope = _number(f), _number(derivative(f))
        axis = _Axis(*interval, (), weight).fitted(lambda x: abs(g(x)) ** 2)
        size = _settle(lambda x: abs(g(x)) ** 2, [axis], 20)
        top = _settle(lambda x: factor * abs(slope(x)) ** 2 + _real(potential(x), "the potential") * abs(g(x)) ** 2, [axis], 20)
        return top / size
    now, n = energy(place), len(place)
    for _ in range(60):
        h = [max(abs(c), Num("0.01")) * Num("1e-5") for c in place]

        def moved(*steps):
            p = list(place)
            for k, s in steps:
                p[k] += s * h[k]
            return energy(p)
        ups, downs = [moved((k, 1)) for k in range(n)], [moved((k, -1)) for k in range(n)]
        slopes = [(u - d) / (2 * s) for u, d, s in zip(ups, downs, h)]
        bends = [[Num(0)] * n for _ in range(n)]
        for i in range(n):
            bends[i][i] = (ups[i] + downs[i] - 2 * now) / h[i] ** 2
            for j in range(i):
                mixed = moved((i, 1), (j, 1)) - ups[i] - ups[j] + now
                bends[i][j] = bends[j][i] = mixed / (h[i] * h[j])
        try:
            step = [-c for c in solve(Matrix(bends), Vector(slopes))]
        except ZeroDivisionError:
            step = [-c for c in slopes]
        if sum((a * b for a, b in zip(step, slopes)), Num(0)) >= 0:          # that would go up
            step = [-c * max(abs(x), 1) / max(max(abs(v) for v in slopes), Num("1e-30")) / 4 for c, x in zip(slopes, place)]
        scale = Num(1)
        for _ in range(40):
            there = [x + scale * s for x, s in zip(place, step)]
            try:
                new = energy(there)
            except (ArithmeticError, ValueError):
                new = None
            if new is not None and new <= now + abs(now) * Num("1e-17"):
                break
            scale /= 2
        else:
            break
        small = all(abs(a - b) <= Num("1e-9") * max(abs(a), Num("1e-3")) for a, b in zip(there, place))
        place, now = there, new
        if small:
            break
    else:
        raise ArithmeticError("there is no lowest energy near this start")
    numbers = [_rounded(c, 9) for c in place]
    return VariationalResult(_rounded(now, 14), Vector(numbers) if several else numbers[0], trial(*place))


def transition_amplitude(H, V, start, end, time, hbar=1):
    """The amplitude to get from one level to another while something small is switched on, to the first order.

    Parameters
    ----------
    H : Matrix or list
        The energy before, a Hermitian matrix.
    V : Matrix or function
        What is added: a matrix, or a function that gives one for each time from 0 on.
    start, end : int
        The numbers of the levels, with 0 for the lowest.
    time : number
        How long V is there.
    hbar : number, optional
        The reduced Planck constant.

    Returns
    -------
    Num
        The amplitude. Its size squared is the probability, if that is small.

    Raises
    ------
    ValueError
        If there is no such level, or the matrices don't fit.

    See Also
    --------
    QuantumState.evolve : Exact, for any V.
    golden_rule : If there are many levels to go to.

    Examples
    --------
    >>> H, V = [[0, 0], [0, 1]], Matrix([[0, 0.01], [0.01, 0]])
    >>> a = transition_amplitude(H, V, 0, 1, pi())
    >>> round(abs(a)**2, 12)                              # (2*0.01*sin(pi/2))**2
    0.0004
    >>> round(QuantumState([1, 0]).evolve(Matrix(H) + V, pi()).probabilities()[1], 12)
    0.000399840025
    """
    H, hbar, time = _hermitian(H, "the energy"), _positive_number(hbar, "hbar"), _real(time, "the time")
    levels = _hermitian_eigen(H)[::-1]
    start, end = _count_of(start, "start"), _count_of(end, "end")
    if max(start, end) >= len(levels):
        raise ValueError(f"there are only {len(levels)} levels")
    (e1, x), (e2, y) = levels[start], levels[end]
    x, y, fast = _straight(x), _straight(y), (e2 - e1) / hbar

    def element(t):
        W = _hermitian(V(t) if callable(V) else V, "the change")
        if W.shape != H.shape:
            raise ValueError("the two matrices must have the same size")
        return _inner(y, W @ x)
    if callable(V):
        total = integral(0, time, lambda t: exp(I * fast * t) * element(t), precision=15)
    else:
        total = element(Num(0)) * ((exp(I * fast * time) - 1) / (I * fast) if fast else time)
    return -I / hbar * total + (1 if start == end else 0)


def golden_rule(element, density, hbar=1):
    """How often a system goes over to one of many states with about the same energy, by Fermi's golden rule.

    Parameters
    ----------
    element : number
        The matrix element of what is added between the two states.
    density : number
        How many states to go to there are for each unit of energy.
    hbar : number, optional
        The reduced Planck constant.

    Returns
    -------
    Num
        The rate ``2*pi/hbar*|element|^2*density``.

    See Also
    --------
    transition_amplitude : For a single state.

    Examples
    --------
    >>> golden_rule("0.1", 5) == pi()/10
    True
    """
    return 2 * pi() / _positive_number(hbar, "hbar") * abs(Num(element)) ** 2 * _real(density, "the density")
