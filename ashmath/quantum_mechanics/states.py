"""States with finitely many levels: superpositions and mixtures, measurements, motion in time, parts of a system, and spins."""

from ..core.functions import exp, ln, sin, sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.vector import Vector
from ..measure_theory.integrating import _all_with_more_digits, _more_digits, _real
from ..operator_algebras.cstar_algebras import State, partial_trace
from ..operator_theory.finite_operators import _hermitian_eigen, _is_zero, _outer, _size, _square_matrix
from ..representation_theory.angular_momentum import _spins, _twice, clebsch_gordan, spin_matrices, wigner_d_matrix
from ..stochastic_processes.chances import _count_of, _Picker, _positive_number, _randomness

__all__ = ["QuantumState", "evolution_operator", "spin_state", "coupled_state", "coherent_state", "spin_hamiltonian",
           "rabi_probability"]

class MeasurementOutcome:
    """One thing that a measurement can give: its value, its probability, and the state after it."""

    def __init__(self, value, probability, state):
        self._value, self._probability, self.state = value, probability, state

    @property
    def value(self):
        """What is measured."""
        return self._value + 0

    @property
    def probability(self):
        """How likely that is."""
        return self._probability + 0

    def __iter__(self):
        return iter((self.value, self.probability, self.state))

    def __repr__(self):
        return f"MeasurementOutcome(value={self.value}, probability={self.probability}, state={self.state})"


def _small(size=1):
    """What counts as 0 next to something of this size."""
    return Num(10) ** (30 - Num.precision) * size


def _inner(x, y):
    return sum((a.conjugate() * b for a, b in zip(x, y)), Num(0))


def _kron(x, y):
    return [a * b for a in x for b in y]


def _trace_of_product(A, B):
    return sum((a * B[j, i] for i, row in enumerate(A.entries) for j, a in enumerate(row)), Num(0))


def _hermitian(A, what="this"):
    A = _square_matrix(A, what)
    if not _is_zero(A - A.H, _size(A), 30):
        raise ValueError(f"{what} needs a Hermitian matrix, which is its own conjugate transpose")
    return A


def _clear(x, size=1):
    """x without parts that are only rounding errors."""
    re, im = (Num(0) if abs(c) <= _small(size) else c for c in (x.real, x.imag))
    return Num(re, im) if im else re


def _neat(x):
    """A Vector or Matrix without parts that are only there because the numbers put in were rounded, such as pi."""
    small = Num(10) ** (22 - Num.precision)

    def one(c):
        re, im = (Num(0) if abs(v) < small else v for v in (c.real, c.imag))
        return Num(re, im) if im else re
    return Matrix([[one(c) for c in r] for r in x.entries]) if isinstance(x, Matrix) else Vector([one(c) for c in x])


def _groups(H):
    """[(eigenvalue, its unit eigenvectors)] of a Hermitian matrix, the smallest first. Equal ones are together."""
    pairs = _hermitian_eigen(H)[::-1]
    size, out = max(abs(pairs[0][0]), abs(pairs[-1][0])), []
    for value, x in pairs:
        if out and abs(out[-1][0] - value) <= _small(size):
            out[-1][1].append(x)
        else:
            out.append((value, [x]))
    return [(_clear(value, size), xs) for value, xs in out]


class QuantumState:
    """A state of a quantum system with finitely many levels, such as a spin, an atom with a few levels, or several of them.

    Parameters
    ----------
    state : list, Vector, Matrix or State
        The amplitudes, which are made to have length 1. A square matrix is a density matrix, for a mixture of states.
    dims : list of int, optional
        The sizes of the parts, if it's a system of several. States that you multiply with ``*`` know them already.

    Raises
    ------
    ValueError
        If all amplitudes are 0, dims doesn't fit, or a density matrix isn't positive with trace 1.

    See Also
    --------
    spin_state, coupled_state, coherent_state : States to start with.
    WaveFunction : A particle that can be anywhere.
    State : The same as a functional on matrices, with entropies and distances.

    Notes
    -----
    What you can measure is a Hermitian matrix. A measurement gives one of its eigenvalues. How likely each is, is the length squared of
    the part of the state that belongs to it, and this part is the state afterwards.

    Two states are ``==`` if no measurement can tell them apart, so a factor such as -1 or i in front doesn't count.

    Examples
    --------
    >>> x, y, z = spin_matrices("1/2")
    >>> up = QuantumState([1, 0])
    >>> up.probabilities(x)                      # {value: probability}
    {-0.5: 0.5, 0.5: 0.5}
    >>> up.mean(z), up.spread(z), up.spread(x)
    (0.5, 0, 0.5)

    Two spins that are entangled. Each on its own is a coin:

    >>> pair = QuantumState([0, 1, -1, 0], dims=[2, 2])
    >>> pair.reduced(0).density
    Matrix([[0.5,   0],
            [  0, 0.5]])
    >>> pair.entanglement_entropy() == ln(2)
    True
    >>> up * up == QuantumState([1, 0, 0, 0])
    True
    """

    def __init__(self, state, dims=None):
        if isinstance(state, QuantumState):
            self._vector, self._density, dims = state._vector, state._density, dims or state.dims
        elif isinstance(state, (Matrix, State)) or isinstance(state, (list, tuple)) and state and isinstance(state[0], (list, tuple, Vector)):
            self._density = (state if isinstance(state, State) else State(Matrix(state))).density
            pairs = _hermitian_eigen(self._density)
            pure = all(abs(v) <= _small() for v, _ in pairs[1:])
            self._vector = _straight(pairs[0][1]) if pure else None
        else:
            x = [Num(c) for c in state]
            size = sqrt(sum((abs(c) ** 2 for c in x), Num(0)))
            if not size:
                raise ValueError("the amplitudes must not all be 0")
            self._vector, self._density = Vector([c / size for c in x]), None
        n = len(self._vector) if self._vector is not None else self._density.shape[0]
        self.dims = [n] if dims is None else [_count_of(d, "each size", 1) for d in dims]
        size = 1
        for d in self.dims:
            size *= d
        if size != n:
            raise ValueError(f"parts of the sizes {self.dims} make {size} levels, but here are {n}")

    @classmethod
    def mixture(cls, parts):
        """One of several states, but it isn't known which: a list of pairs (probability, state).

        >>> QuantumState.mixture([("0.5", [1, 0]), ("0.5", [1, 1])]).density
        Matrix([[0.75, 0.25],
                [0.25, 0.25]])
        """
        parts = [(_real(p, "a probability"), s if isinstance(s, QuantumState) else cls(s)) for p, s in parts]
        if any(p < 0 for p, _ in parts) or abs(sum((p for p, _ in parts), Num(0)) - 1) > _small():
            raise ValueError("the probabilities must be 0 or more, with the sum 1")
        total = parts[0][1]._matrix() * parts[0][0]
        for p, s in parts[1:]:
            total = total + s._matrix() * p
        return cls(total, parts[0][1].dims)

    def __repr__(self):
        where = " x ".join(map(str, self.dims))
        if self._vector is None:
            return f"<mixed quantum state with {where} levels>"
        return f"QuantumState({list(self.vector)}{'' if len(self.dims) == 1 else f', dims={self.dims}'})"

    def _matrix(self):
        if self._density is None:
            self._density = _outer(self._vector, self._vector)
        return self._density

    @property
    def vector(self):
        """The amplitudes as a Vector of length 1, or None for a mixture."""
        return None if self._vector is None else _neat(self._vector)

    @property
    def density(self):
        """The density matrix. Its diagonal has the probabilities of the levels."""
        return _neat(self._matrix())

    @property
    def size(self):
        """How many levels there are."""
        return len(self._vector) if self._vector is not None else self._density.shape[0]

    def is_pure(self):
        """Is it a single state and no mixture?"""
        return self._vector is not None

    def __eq__(self, other):
        if not isinstance(other, QuantumState):
            return NotImplemented
        return self.size == other.size and _is_zero(self._matrix() - other._matrix(), Num(1), 30)

    __hash__ = None

    def __mul__(self, other):
        """Two systems next to each other, the first one in this state and the second one in the other."""
        if not isinstance(other, QuantumState):
            return NotImplemented
        dims = self.dims + other.dims
        if self.is_pure() and other.is_pure():
            return QuantumState(_kron(self._vector, other._vector), dims)
        A, B = self._matrix(), other._matrix()
        return QuantumState(Matrix([_kron(r, s) for r in A.entries for s in B.entries]), dims)

    def _fitting(self, A):
        A = _hermitian(A, "a measurement")
        if A.shape[0] != self.size:
            raise ValueError(f"the matrix has {A.shape[0]} rows, but the state has {self.size} levels")
        return A

    def mean(self, A):
        """The mean of what many measurements of a Hermitian matrix give."""
        A = self._fitting(A)
        value = _trace_of_product(self._matrix(), A) if self._vector is None else _inner(self._vector, A @ self._vector)
        return _clear(value.real, _size(A))

    def variance(self, A):
        """The mean of (A - mean)**2."""
        A = self._fitting(A)
        B = A - Matrix.identity(self.size) * self.mean(A)
        return _clear(self.mean(B @ B), _size(A) ** 2)

    def spread(self, A):
        """The standard deviation of what measurements give, which is called the uncertainty."""
        return sqrt(self.variance(A))

    def uncertainty_bound(self, A, B):
        """What spread(A)*spread(B) can't be below in this state, by Robertson and Schrodinger.

        >>> x, y, z = spin_matrices("1/2")
        >>> up = spin_state()
        >>> up.uncertainty_bound(x, y), up.spread(x)*up.spread(y)
        (0.25, 0.25)
        """
        A, B = self._fitting(A), self._fitting(B)
        value = _trace_of_product(self._matrix(), A @ B) - self.mean(A) * self.mean(B)
        return _clear(abs(value), _size(A) * _size(B))

    def measure(self, A):
        """What a measurement of a Hermitian matrix can give: a list of (value, probability, state afterwards), the smallest value first.

        What can't happen is left out.

        >>> x, y, z = spin_matrices("1/2")
        >>> low, high = QuantumState([1, 0]).measure(x)
        >>> high.value, high.probability, high.state == spin_state(axis="x")
        (0.5, 0.5, True)
        """
        out = []
        for value, vectors in _groups(self._fitting(A)):
            if self._vector is not None:
                part = Vector([Num(0)] * self.size)
                for x in vectors:
                    part = part + x * _inner(x, self._vector)
                chance = _inner(part, part).real
                after = part
            else:
                P = Matrix.zeros(self.size)
                for x in vectors:
                    P = P + _outer(x, x)
                after = P @ self._density @ P
                chance = sum((after[k, k] for k in range(self.size)), Num(0)).real
                after = after * (1 / chance) if chance > _small() else after
            if chance > _small():
                chance = Num(1) if abs(chance - 1) <= _small() else chance
                out.append(MeasurementOutcome(value, chance, QuantumState(after, self.dims)))
        return out

    def probabilities(self, A=None):
        """How likely each value of a measurement is, as {value: probability}. Without a matrix, a list for the levels."""
        if A is not None:
            return {m.value: m.probability for m in self.measure(A)}
        if self._vector is not None:
            return [_clear(abs(c) ** 2) for c in self._vector]
        return [_clear(self._density[k, k].real) for k in range(self.size)]

    def sample(self, A, count, seed=None):
        """Measure many copies of this state, and give the list of values.

        >>> up, z = spin_state(), spin_matrices("1/2")[2]
        >>> up.sample(z, 3)
        [0.5, 0.5, 0.5]
        """
        found = self.measure(A)
        pick, rng = _Picker([m.probability for m in found]), _randomness(seed)
        return [found[pick(rng)].value for _ in range(_count_of(count, "count"))]

    def overlap(self, other):
        """The inner product of two pure states, with the first one conjugated. Its size squared is a probability."""
        if self._vector is None or other._vector is None:
            raise ValueError("a mixture has no amplitudes. Use probability_of")
        if self.size != other.size:
            raise ValueError("the states have different numbers of levels")
        return _clear(_inner(self._vector, other._vector))

    def probability_of(self, other):
        """How likely a measurement finds this state in another one, which must be pure."""
        if other._vector is None:
            raise ValueError("the other state must be pure")
        if self.size != other.size:
            raise ValueError("the states have different numbers of levels")
        if self._vector is not None:
            return _clear(abs(_inner(self._vector, other._vector)) ** 2)
        return _clear(_inner(other._vector, self._density @ other._vector).real)

    def apply(self, U):
        """The state after a unitary matrix, such as a rotation."""
        U = _square_matrix(U, "apply")
        if U.shape[0] != self.size:
            raise ValueError(f"the matrix has {U.shape[0]} rows, but the state has {self.size} levels")
        if not _is_zero(U @ U.H - Matrix.identity(self.size), Num(1), 30):
            raise ValueError("the matrix must be unitary")
        return QuantumState(U @ self._vector if self._vector is not None else U @ self._density @ U.H, self.dims)

    def evolve(self, H, time, hbar=1):
        """The state after some time, by Schrodinger's equation.

        H is the energy: a Hermitian matrix, or a function that gives one for each time if it changes.

        >>> x, y, z = spin_matrices("1/2")
        >>> spin_state(axis="x").evolve(z, pi()/2) == spin_state(axis="y")
        True
        """
        return self.apply(evolution_operator(H, time, hbar))

    def reduced(self, keep):
        """The state of one part, or of a list of parts, if you can't see the others. Parts count from 0."""
        return QuantumState(partial_trace(self._matrix(), self.dims, keep),
                            [self.dims[k] for k in (keep if isinstance(keep, (list, tuple)) else [keep])])

    def purity(self):
        """The trace of the density matrix squared: 1 for a pure state, and 1/size for one that says nothing."""
        return Num(1) if self._vector is not None else State(self._density).purity()

    def entropy(self):
        """Von Neumann's entropy, 0 for a pure state and ln(size) at most."""
        return Num(0) if self._vector is not None else State(self._density).entropy()

    def schmidt(self, keep=0):
        """The Schmidt coefficients between some parts and the rest, the largest first. More than one says that they are entangled.

        >>> QuantumState([3, 0, 0, 4], dims=[2, 2]).schmidt()
        [0.8, 0.6]
        """
        if self._vector is None:
            raise ValueError("this needs a pure state")
        values = [v for v, _ in _hermitian_eigen(self.reduced(keep)._matrix())]
        return [sqrt(v) for v in values if v > _small()]

    def entanglement_entropy(self, keep=0):
        """The entropy of some parts of a pure state: 0 if they have nothing to do with the rest."""
        return -sum((2 * c * c * ln(c) for c in self.schmidt(keep)), Num(0)) + 0

    def bloch_vector(self):
        """The place on Bloch's sphere, or inside of it for a mixture, of a state with two levels.

        >>> QuantumState([1, I]).bloch_vector()
        Vector(0, 1, 0)
        """
        if self.size != 2:
            raise ValueError("only a state with two levels has a Bloch vector")
        D = self._matrix()
        return Vector([_clear(c) for c in (2 * D[1, 0].real, 2 * D[1, 0].imag, (D[0, 0] - D[1, 1]).real)])


def _straight(x):
    """A vector times a phase, so that its largest number is above 0."""
    top = max(x, key=abs)
    return x * (top.conjugate() / abs(top))


_all_with_more_digits(QuantumState)


@_more_digits
def evolution_operator(H, time, hbar=1):
    """The unitary matrix that takes each state to what it is some time later.

    Parameters
    ----------
    H : Matrix, list or function
        The energy, a Hermitian matrix. If it changes, a function that gives the matrix at each time, starting at 0.
    time : number
        How long. It can be below 0.
    hbar : number, optional
        The reduced Planck constant.

    Returns
    -------
    Matrix
        exp(-i*H*time/hbar). If H changes, the answer has about 15 digits.

    Raises
    ------
    ValueError
        If H isn't Hermitian.
    ArithmeticError
        If H changes too fast.

    See Also
    --------
    QuantumState.evolve : For one state.
    expm : The exponential of any matrix.

    Notes
    -----
    If H changes, it takes steps with Magnus' method of order 4, makes them shorter, and removes the errors that are left one after another.

    Examples
    --------
    >>> evolution_operator([[1, 0], [0, -1]], pi())
    Matrix([[-1,  0],
            [ 0, -1]])
    >>> x, y, z = pauli_matrices()
    >>> U = evolution_operator(lambda t: 2*t*x, 1)           # the integral of 2*t from 0 to 1 is 1
    >>> abs(U[0, 0] - cos(1)) < Num("1e-14")
    True
    """
    time, hbar = _real(time, "the time"), _positive_number(hbar, "hbar")
    if not callable(H):
        return _neat(_exponential(_hermitian(H, "the energy"), time / hbar))

    def at(t):
        return _hermitian(H(t), "the energy")
    n = at(Num(0)).shape[0]
    if not time:
        return Matrix.identity(n)
    step = time * _size(at(time / 3)) / hbar
    count = max(4, min(256, int(abs(step)) * 2))
    table = []
    for _ in range(9):
        row = [_magnus(at, time, count, hbar, n)]
        for k, old in enumerate(table[-1] if table else []):
            row.append(row[k] + (row[k] - old) * (Num(1) / (2 ** (4 + 2 * k) - 1)))
        if table and _size(row[-1] - table[-1][-1]) < Num("1e-16"):
            return _nearest(row[-1])
        table.append(row)
        count *= 2
    raise ArithmeticError("the energy changes too fast for this. Split the time into parts")


def _exponential(H, t):
    """exp(-i*H*t) for a Hermitian H."""
    pairs = _hermitian_eigen(H)
    Q = Matrix.from_columns(*[x for _, x in pairs])
    phases = [exp(-I * v * t) for v, _ in pairs]
    return Matrix([[c * p for c, p in zip(row, phases)] for row in Q.entries]) @ Q.H


def _magnus(at, time, count, hbar, n):
    h, U, root = time / count, Matrix.identity(n), sqrt(Num(3))
    for k in range(count):
        A, B = at(h * (k + Num(1) / 2 - root / 6)), at(h * (k + Num(1) / 2 + root / 6))
        # The step is exp(-i*h*K), and K has a commutator from the order of the times.
        K = (A + B) * (Num(1) / 2) + (B @ A - A @ B) * (-I * h * root / (12 * hbar))
        U = _exponential(K, h / hbar) @ U
    return U


def _nearest(U):
    """The unitary matrix next to this one, which is almost unitary. Its digits are those that are sure."""
    for _ in range(3):
        U = U @ (Matrix.identity(U.shape[0]) * 3 - U.H @ U) * (Num(1) / 2)
    return _neat(U)


def _direction(axis):
    """(theta, phi) of "x", "y", "z" or a vector."""
    from ..core.functions import acos, atan2
    if isinstance(axis, str):
        signed = axis.strip().lower()
        known = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        if signed.lstrip("+-") not in known or len(signed) > 2:
            raise ValueError('axis must be "x", "y", "z", "-z" or a vector')
        axis = Vector(*known[signed[-1]]) * (-1 if signed[0] == "-" else 1)
    axis = Vector(*axis)
    if len(axis) != 3 or not abs(axis):
        raise ValueError("the axis must be a vector with 3 parts that isn't 0")
    x, y, z = (_real(c, "the axis") for c in axis)
    return acos(z / abs(axis)), atan2(y, x) if x or y else Num(0)


@_more_digits
def spin_state(j="1/2", m=None, axis="z"):
    """The state of a spin that has a sure value along one axis.

    Parameters
    ----------
    j : number or str, optional
        The spin: 0, 1/2, 1, ...
    m : number or str, optional
        The value along the axis: j, j - 1, ..., -j. Without it, it is j, so the spin points along the axis.
    axis : str or Vector, optional
        "x", "y", "z", one of them with a minus sign, or any direction.

    Returns
    -------
    QuantumState
        The state. Its levels are m = j, j - 1, ..., -j along z, as in spin_matrices.

    Raises
    ------
    ValueError
        If there is no such spin or value.

    See Also
    --------
    spin_matrices : What to measure.
    coupled_state : Two spins together.
    spinor_from_direction : For spin 1/2, as a plain vector.

    Examples
    --------
    >>> spin_state(1, 0)
    QuantumState([0, 1, 0])
    >>> spin_state(axis="x").probabilities()
    [0.5, 0.5]
    >>> spin_state("3/2", axis=(1, 2, 2)).mean(spin_matrices("3/2")[2])          # 3/2 * 2/3
    1
    """
    a, = _spins(j)
    b, = _twice(a if m is None else m)
    b = b // 2 if m is None else b
    if abs(b) > a or (a - b) % 2:
        raise ValueError(f"m must be one of j, j - 1, ..., -j for the spin {j}")
    theta, phi = _direction(axis)
    spin = Num(a) / 2
    return QuantumState(wigner_d_matrix(spin, phi, theta, 0).column((a - b) // 2) if theta else
                        [int(k == (a - b) // 2) for k in range(a + 1)])


@_more_digits
def coupled_state(j1, j2, j, m):
    """The state of two spins that have a total spin j, with the part m along z.

    Parameters
    ----------
    j1, j2 : number or str
        The two spins.
    j : number or str
        The total spin, from ``|j1 - j2|`` to j1 + j2.
    m : number or str
        Its part along z.

    Returns
    -------
    QuantumState
        The state, with two parts.

    Raises
    ------
    ValueError
        If the two spins can't make this one.

    See Also
    --------
    clebsch_gordan : The numbers in it.
    spin_state : One spin.

    Examples
    --------
    Two spins of 1/2 in the singlet, with no spin together:

    >>> s = coupled_state("1/2", "1/2", 0, 0)
    >>> s.dims, s.probabilities()
    ([2, 2], [0, 0.5, 0.5, 0])
    >>> s.entanglement_entropy() == ln(2)
    True
    """
    a, b, c = _spins(j1, j2, j)
    z, = _twice(m)
    if not abs(a - b) <= c <= a + b or (a + b + c) % 2 or abs(z) > c or (c - z) % 2:
        raise ValueError(f"the spins {j1} and {j2} can't make the spin {j} with m = {m}")
    half = Num(1) / 2
    return QuantumState([clebsch_gordan(a * half, b * half, c * half, x * half, y * half, z * half)
                         for x in range(a, -a - 1, -2) for y in range(b, -b - 1, -2)], [a + 1, b + 1])


@_more_digits
def coherent_state(alpha, levels=None):
    """The state of an oscillator that swings like a classical one, by its levels.

    Parameters
    ----------
    alpha : number
        Where it is, as a complex number: the state is an eigenvector of annihilation_operator with this eigenvalue.
    levels : int, optional
        How many levels to keep. Without it, so many that less than 1e-30 is missing.

    Returns
    -------
    QuantumState
        The state. Level n has the probability ``exp(-|alpha|^2)*|alpha|^(2*n)/n!``.

    Raises
    ------
    ValueError
        If more than 1e-6 of the state would be missing.

    See Also
    --------
    QuantumOscillator.coherent_state : The same as a wave function that moves.

    Examples
    --------
    >>> s = coherent_state(2)
    >>> round(s.mean(Matrix.diagonal(range(s.size))), 20)               # the mean level is alpha**2
    4
    """
    alpha = Num(alpha)
    size = abs(alpha) ** 2
    term, out, left = exp(-size / 2), [], Num(1)
    while len(out) < (levels or 2000):
        out.append(term)
        left -= abs(term) ** 2
        term = term * alpha / sqrt(Num(len(out)))
        if levels is None and len(out) > size and left < Num("1e-30"):
            break
    if left > Num("1e-6"):
        raise ValueError(f"{len(out)} levels are too few: {float(left):.2g} of the state is missing")
    return QuantumState(out)


def spin_hamiltonian(field, j="1/2", gyromagnetic=1):
    """The energy of a spin in a magnetic field, -gyromagnetic*(field . J).

    Parameters
    ----------
    field : list, Vector or function
        The field (Bx, By, Bz), or a function that gives it for each time.
    j : number or str, optional
        The spin.
    gyromagnetic : number, optional
        The magnetic moment for each unit of spin. It is below 0 for an electron, whose moment points against its spin.

    Returns
    -------
    Matrix or function
        The energy with hbar = 1 in the spin, for QuantumState.evolve. A function if the field is one.

    Raises
    ------
    ValueError
        If the field doesn't have 3 parts.

    See Also
    --------
    PauliHamiltonian : For a particle that moves too.
    rabi_probability : A formula for a field that turns around.

    Examples
    --------
    A spin goes around the field, here by a quarter in the time pi/2:

    >>> H = spin_hamiltonian((0, 0, 1))
    >>> spin_state(axis="x").evolve(H, pi()/2) == spin_state(axis="-y")
    True
    """
    parts, size = spin_matrices(j), Num(gyromagnetic)

    def at(B):
        B = Vector(*B)
        if len(B) != 3:
            raise ValueError("the field must have 3 parts")
        return sum((J * (-size * b) for J, b in zip(parts[1:], B[1:])), parts[0] * (-size * B[0]))
    return (lambda t: at(field(t))) if callable(field) else at(field)


@_more_digits
def rabi_probability(time, rabi, detuning=0):
    """How likely something with two levels is in the other one, after light or a turning field shone on it.

    Parameters
    ----------
    time : number
        How long.
    rabi : number
        Rabi's frequency: how strongly the field couples the levels, as an angle for each time.
    detuning : number, optional
        The frequency of the field minus that of the two levels.

    Returns
    -------
    Num
        ``rabi^2/w^2*sin(w*time/2)^2`` with ``w^2 = rabi^2 + detuning^2``.

    See Also
    --------
    QuantumState.evolve : For any energy.

    Examples
    --------
    >>> rabi_probability(pi(), 1)
    1
    >>> rabi_probability(pi()/5, 3, 4)
    0.36
    """
    time, rabi, detuning = _real(time, "the time"), _real(rabi, "rabi"), _real(detuning, "the detuning")
    if not rabi:
        return Num(0)
    w = sqrt(rabi ** 2 + detuning ** 2)
    return (rabi / w * sin(w * time / 2)) ** 2
