"""Several equal particles: fermions and bosons, with and without forces between them."""

from itertools import combinations, combinations_with_replacement, permutations

from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _all_with_more_digits, _more_digits
from ..operator_theory.finite_operators import _hermitian_eigen
from ..stochastic_processes.chances import _count_of
from .states import QuantumState, _clear, _groups, _hermitian, _kron, _straight

__all__ = ["symmetrized_state", "many_particle_wave", "IdenticalParticles"]


def _kind(kind):
    if kind not in ("fermions", "bosons"):
        raise ValueError('kind must be "fermions" or "bosons"')
    return -1 if kind == "fermions" else 1


def _sign(order):
    """1 for an even permutation of 0, 1, 2, ..., and -1 for an odd one."""
    sign, seen = 1, set()
    for k in range(len(order)):
        length = 0
        while k not in seen:
            seen.add(k)
            k, length = order[k], length + 1
        if length and length % 2 == 0:
            sign = -sign
    return sign


@_more_digits
def symmetrized_state(states, kind="fermions"):
    """The state of equal particles that are in some states, when nobody can say which particle is in which.

    Parameters
    ----------
    states : list of QuantumState or list
        A state for each particle, all with the same number of levels.
    kind : str, optional
        "fermions", whose state changes its sign if two are swapped, or "bosons", whose state stays the same.

    Returns
    -------
    QuantumState
        The state, with one part for each particle.

    Raises
    ------
    ValueError
        If two fermions are in the same state (Pauli's principle), or a state is a mixture.

    See Also
    --------
    many_particle_wave : The same for wave functions.
    IdenticalParticles : With energies.

    Examples
    --------
    >>> up, down = spin_state(), spin_state(m="-1/2")
    >>> symmetrized_state([up, down]) == coupled_state("1/2", "1/2", 0, 0)           # the singlet
    True
    >>> symmetrized_state([up, down], "bosons") == coupled_state("1/2", "1/2", 1, 0)
    True
    """
    sign = _kind(kind)
    states = [s if isinstance(s, QuantumState) else QuantumState(s) for s in states]
    if not states or any(s.size != states[0].size for s in states):
        raise ValueError("this needs states with the same number of levels")
    if not all(s.is_pure() for s in states):
        raise ValueError("this needs pure states")
    total = Vector([Num(0)] * states[0].size ** len(states))
    for order in permutations(range(len(states))):
        x = [Num(1)]
        for k in order:
            x = _kron(x, states[k]._vector)
        total = total + Vector(x) * (_sign(order) if sign < 0 else 1)
    if max(abs(c) for c in total) < Num(10) ** (30 - Num.precision):
        raise ValueError("no two fermions can be in the same state, and no state may be a sum of others")
    return QuantumState(total, [states[0].size] * len(states))


def many_particle_wave(orbitals, kind="fermions"):
    """The wave function of several equal particles, one in each of some wave functions. For fermions it's Slater's determinant.

    Parameters
    ----------
    orbitals : list of function
        The wave functions, which should be normalized and orthogonal. Bosons may share one, which is then there several times.
    kind : str, optional
        "fermions" or "bosons".

    Returns
    -------
    function
        Takes the place of each particle: a number, or a tuple in more dimensions. It's normalized if the orbitals are.

    Raises
    ------
    ValueError
        If there are no orbitals or kind isn't known.

    See Also
    --------
    symmetrized_state : For states with finitely many levels.
    QuantumBox.ground_energy : The energy of many particles.

    Examples
    --------
    Two fermions are never in the same place:

    >>> box = QuantumBox(1)
    >>> psi = many_particle_wave([box.state(1), box.state(2)])
    >>> psi(0.3, 0.3), psi(0.3, 0.7) == -psi(0.7, 0.3)
    (0, True)
    """
    sign, orbitals = _kind(kind), list(orbitals)
    n = len(orbitals)
    if not n:
        raise ValueError("this needs at least one orbital")
    square = 1
    for k in range(1, n + 1):
        square *= k
    for f in set(map(id, orbitals)) if sign > 0 else ():
        same = sum(1 for g in orbitals if id(g) == f)
        for k in range(1, same + 1):
            square *= k

    def psi(*places):
        if len(places) != n:
            raise TypeError(f"this takes the places of {n} particles, not {len(places)}")
        table = [[Num(f(*x) if isinstance(x, (tuple, list, Vector)) else f(x)) for x in places] for f in orbitals]
        return (_determinant(table) if sign < 0 else _permanent(table)) / sqrt(Num(square))
    return psi


def _determinant(A):
    A, out = [list(r) for r in A], Num(1)
    n = len(A)
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(A[i][k]))
        if not A[p][k]:
            return Num(0)
        if p != k:
            A[k], A[p], out = A[p], A[k], -out
        out *= A[k][k]
        for i in range(k + 1, n):
            c = A[i][k] / A[k][k]
            A[i] = [a - c * b for a, b in zip(A[i], A[k])]
    return out


def _permanent(A):
    """By Ryser's formula."""
    n, total = len(A), Num(0)
    for bits in range(1, 1 << n):
        part = Num(1)
        for row in A:
            part *= sum((row[j] for j in range(n) if bits >> j & 1), Num(0))
        total += part if (n - bin(bits).count("1")) % 2 == 0 else -part
    return total


class IdenticalParticles:
    """Several equal particles that share a few states, and may push or pull each other.

    Parameters
    ----------
    energy : Matrix or list
        The energy of one particle: a Hermitian matrix, or a list with the energy of each state.
    count : int
        How many particles.
    kind : str, optional
        "fermions" or "bosons".
    interaction : Matrix or list, optional
        What two particles do to each other: a Hermitian matrix for two of them, in the order of kron(). Without it they ignore each other.

    Raises
    ------
    ValueError
        If the matrices don't fit, or there are more fermions than states.

    See Also
    --------
    symmetrized_state, many_particle_wave : The states themselves.
    QuantumBox.ground_energy : Many particles without forces.
    ManyBodySystem : The same with creators and annihilators, for more states.
    QuantumGas : Endlessly many at a temperature.

    Notes
    -----
    The basis says how many particles are in each state. Electrons with spin have two states for each place.

    Examples
    --------
    Two fermions and two bosons with the levels 0, 1 and 3:

    >>> IdenticalParticles([0, 1, 3], 2).energies()
    [1, 3, 4]
    >>> IdenticalParticles([0, 1, 3], 2, "bosons").energies()
    [0, 1, 2, 3, 4, 6]

    Two bosons on two places. They hop from one to the other, and push each other if they are in the same place:

    >>> push = Matrix.diagonal([4, 0, 0, 4])
    >>> pair = IdenticalParticles([[0, -1], [-1, 0]], 2, "bosons", push)
    >>> pair.basis
    [(2, 0), (1, 1), (0, 2)]
    >>> round(pair.energies()[0] - (2 - 2*sqrt(2)), 45)
    0
    """

    def __init__(self, energy, count, kind="fermions", interaction=None):
        if not isinstance(energy, Matrix) and energy and not isinstance(energy[0], (list, tuple, Vector)):
            energy = Matrix.diagonal(list(energy))
        self._h, self._sign = _hermitian(energy, "the energy"), _kind(kind)
        self.kind, self.count, n = kind, _count_of(count, "count", 1), self._h.shape[0]
        self._pairs = None if interaction is None else _hermitian(interaction, "the interaction")
        if self._pairs is not None and self._pairs.shape[0] != n * n:
            raise ValueError(f"the interaction needs {n * n} rows, for two particles with {n} states each")
        if self._sign < 0 and self.count > n:
            raise ValueError(f"{self.count} fermions don't fit into {n} states")
        choose = combinations if self._sign < 0 else combinations_with_replacement
        self.basis = [tuple(c.count(k) for k in range(n)) for c in choose(range(n), self.count)]
        if len(self.basis) > 400:
            raise ValueError(f"there are {len(self.basis)} states, which is too many")
        self._known = None

    def __repr__(self):
        return f"<{self.count} {self.kind} in {self._h.shape[0]} states>"

    def _without(self, state, k):
        """(factor, state) after a particle has left the state k."""
        if not state[k]:
            return 0, None
        factor = sqrt(Num(state[k])) if self._sign > 0 else (-1) ** sum(state[:k])
        return factor, state[:k] + (state[k] - 1,) + state[k + 1:]

    def _with(self, state, k):
        if self._sign < 0 and state[k]:
            return 0, None
        factor = sqrt(Num(state[k] + 1)) if self._sign > 0 else (-1) ** sum(state[:k])
        return factor, state[:k] + (state[k] + 1,) + state[k + 1:]

    def hamiltonian(self):
        """The energy of all particles as a matrix, in the order of basis."""
        place, n = {s: k for k, s in enumerate(self.basis)}, self._h.shape[0]
        H = [[Num(0)] * len(self.basis) for _ in self.basis]
        for s, column in place.items():
            for j in range(n):
                a, less = self._without(s, j)
                if not a:
                    continue
                for i in range(n):
                    if self._h[i, j]:
                        b, t = self._with(less, i)
                        if b:
                            H[place[t]][column] += a * b * self._h[i, j]
                if self._pairs is None:
                    continue
                for l in range(n):                               # half of a+_i a+_k a_l a_j times <i k|W|j l>
                    c, least = self._without(less, l)
                    if not c:
                        continue
                    for i in range(n):
                        for k in range(n):
                            w = self._pairs[i * n + k, j * n + l]
                            if w:
                                d, more = self._with(least, k)
                                e, t = self._with(more, i) if d else (0, None)
                                if e:
                                    H[place[t]][column] += a * c * d * e * w / 2
        return Matrix(H)

    def energies(self, count=None):
        """The energy levels, the lowest first. One with several states comes as often."""
        if self._known is None:
            self._known = [(v, len(xs)) for v, xs in _groups(self.hamiltonian())]
        out = [v for v, times in self._known for _ in range(times)]
        return out if count is None else out[:_count_of(count, "count", 1)]

    def ground_state(self):
        """The state with the lowest energy, as a QuantumState whose levels are those of basis."""
        return QuantumState(_straight(_hermitian_eigen(self.hamiltonian())[-1][1]))

    def occupations(self, state=None):
        """The mean number of particles in each state, in the lowest state of all or in another QuantumState.

        >>> IdenticalParticles([0, 1, 3], 2).occupations()
        [1, 1, 0]
        """
        state = self.ground_state() if state is None else state
        chances = state.probabilities()
        if len(chances) != len(self.basis):
            raise ValueError(f"the state needs {len(self.basis)} levels")
        return [_clear(sum((p * s[k] for p, s in zip(chances, self.basis)), Num(0))) for k in range(self._h.shape[0])]


_all_with_more_digits(IdenticalParticles)
