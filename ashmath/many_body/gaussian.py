"""Particles without forces between them, and particles that only feel the mean of all others."""

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import eigen
from ..solid_state_physics.zones import hermitian_states, hermitian_values
from ..stochastic_processes.chances import _count_of
from .exact import _tidy, groups_of
from .green import ManyBodyGreenFunction
from .ladder import annihilator, LadderOperator, mode_order

__all__ = ["QuadraticSystem", "mean_field", "MeanFieldState"]


def _fermi(x):
    """1/(exp(x) + 1)."""
    return 1 / (floats.exp(x) + 1) if x < 700 else 0.0


def _paired(factors, pair, sign):
    """The mean of a product, as the sum over all ways to take the factors in pairs (Wick's theorem)."""
    if not factors:
        return 1.0
    total, first = 0.0, factors[0]
    for k in range(1, len(factors)):
        p = pair(first, factors[k])
        if p:
            total += (sign if k % 2 == 0 else 1) * p * _paired(factors[1:k] + factors[k + 1:], pair, sign)
    return total


def _wick(operator, modes, pair):
    where = {m: k for k, m in enumerate(modes)}
    total = 0.0
    for (left, right), c in operator._terms.items():
        if any(m not in where for m in left + right):
            raise ValueError("the operator has a state that the system doesn't have")
        factors = [(where[m], True) for m in left] + [(where[m], False) for m in right]
        if len(factors) % 2 == 0:
            total += complex(c) * _paired(factors, pair, 1 if modes[0][0] else -1)
    return _tidy(total)


def _sort_of(H, modes):
    """All modes, after a look at whether they are of one kind."""
    if not isinstance(H, LadderOperator):
        raise ValueError("the energy must be made from creator, annihilator and number_operator")
    if not H.is_hermitian():
        raise ValueError("the energy isn't Hermitian: each term needs its adjoint")
    found = set(H._modes())
    for m in modes:
        found.update(m._modes())
    found = sorted(found, key=mode_order)
    if not found:
        raise ValueError("there are no states for particles")
    return found


class QuadraticSystem:
    """Particles without forces between them, as many as you like, also if the energy makes and destroys pairs of them (Bogoliubov, 1947).

    Parameters
    ----------
    hamiltonian : LadderOperator
        The energy, with at most two creators and annihilators in each term. All must be fermions, or all bosons.
    modes : list of LadderOperator, optional
        Creators or annihilators of states that the energy doesn't mention but that exist.

    Raises
    ------
    ValueError
        If a term has another number of operators, or if bosons can lower the energy without end.

    See Also
    --------
    ManyBodySystem : With forces, for few particles.
    mean_field : Turns forces into such an energy.
    jordan_wigner : Some chains of spins become such systems.
    PairingModel : Pairs in nuclei.

    Notes
    -----
    New particles, which are mixtures of the old ones and of holes, don't even make pairs. Their energies come from a matrix with twice as many rows as there are states, instead of 2^n. The
    number of particles isn't fixed: put -mu*N into the energy. Temperatures are in units of the energy, and numbers are ordinary 16-digit ones.

    Examples
    --------
    A row of 100 places with one electron for every second one, in the lowest state:

    >>> c, n = annihilator, number_operator
    >>> row = QuadraticSystem(-sum(c(i).H*c(i + 1) + c(i + 1).H*c(i) for i in range(99)))
    >>> row.ground_energy, row.mean(n(50))
    (-63.30118916, 0.5)

    Light that is squeezed, and the vacuum with photons in it:

    >>> a = annihilator(0, "bosons")
    >>> light = QuadraticSystem(a.H*a + 0.3*(a*a + a.H*a.H))
    >>> light.energies, light.ground_energy, light.mean(a.H*a)
    ([0.8], -0.1, 0.125)
    """

    def __init__(self, hamiltonian, modes=()):
        self._modes = _sort_of(hamiltonian, modes)
        self.hamiltonian, n = hamiltonian, len(self._modes)
        if len({m[0] for m in self._modes}) > 1:
            raise ValueError("fermions and bosons can't mix here")
        self._bosons = self._modes[0][0] == 1
        where = {m: k for k, m in enumerate(self._modes)}
        h, pairs, start = [[0j] * n for _ in range(n)], [[0j] * n for _ in range(n)], 0.0
        for (left, right), c in hamiltonian._terms.items():
            c, size = complex(c), (len(left), len(right))
            if size == (0, 0):
                start += c.real
            elif size == (1, 1):
                h[where[left[0]]][where[right[0]]] += c
            elif size == (2, 0):
                i, k = where[left[0]], where[left[1]]
                pairs[i][k] += c
                pairs[k][i] += c if self._bosons else -c
            elif size != (0, 2):
                raise ValueError("each term must have no or two creators and annihilators")
        s = 1 if self._bosons else -1
        self._M = [h[i] + pairs[i] for i in range(n)] + [[s * x.conjugate() for x in pairs[i]] + [s * x.conjugate() for x in h[i]] for i in range(n)]
        half = sum(h[i][i].real for i in range(n)) / 2
        if self._bosons:
            self._untwist()
        else:
            self._values, rows = hermitian_states(self._M)
            self._columns = rows
        self._size = max([abs(x) for x in self._values] + [1e-300])
        # a boson adds half of its energy to that of the vacuum, a fermion takes it away
        self._ground = start - s * half + s * sum(abs(x) for x in self._values) / 4

    def _untwist(self):
        """New bosons: the eigenvectors have to keep [b, b+] = 1."""
        M, n = self._M, len(self._modes)
        size = max(abs(x) for row in M for x in row)
        L = [[0j] * (2 * n) for _ in range(2 * n)]                       # Cholesky: M = L L+
        for i in range(2 * n):
            for j in range(i + 1):
                x = M[i][j] - sum([a * b.conjugate() for a, b in zip(L[i][:j], L[j][:j])])
                if i == j:
                    if x.real <= 1e-13 * size:
                        raise ValueError("the bosons can lower the energy without end, or for free")
                    L[i][i] = complex(floats.sqrt(x.real))
                else:
                    L[i][j] = x / L[j][j]
        columns = [[L[i][j] * (1 if i < n else -1) for i in range(2 * n)] for j in range(2 * n)]
        bare = [[L[i][j].conjugate() for i in range(2 * n)] for j in range(2 * n)]
        self._values, rows = hermitian_states([[sum(a * b for a, b in zip(r, c)) for c in columns] for r in bare])
        self._columns = []
        for value, u in zip(self._values, rows):                         # solve L+ v = u*sqrt(|value|)
            v, r = [0j] * (2 * n), floats.sqrt(abs(value))
            for i in range(2 * n - 1, -1, -1):
                v[i] = (u[i] * r - sum([L[k][i].conjugate() * v[k] for k in range(i + 1, 2 * n)])) / L[i][i].conjugate()
            self._columns.append(v)
        self._pairs = {}

    def __repr__(self):
        return f"<QuadraticSystem: {len(self._modes)} states for {'bosons' if self._bosons else 'fermions'}>"

    @property
    def modes(self):
        """The labels of the states."""
        return [m[1] for m in self._modes]

    @property
    def energies(self):
        """What each of the new particles costs, the lowest first. None is below 0."""
        return [_rounded(Num(abs(x)), 10, self._size) for x in self._values[len(self._modes):]]

    @property
    def ground_energy(self):
        """The lowest energy of the whole system, without any of the new particles."""
        return self._neat(self._ground)

    def _neat(self, E):
        return _rounded(Num(E), 10, max(abs(self._ground), self._size))

    def _temperature(self, T, zero=True):
        T = float(_real(T, "the temperature"))
        if T < 0 or not (T or zero):
            raise ValueError("the temperature must be 0 or more" if zero else "the temperature must be above 0")
        return T

    def _filled(self, E, T):
        """How many of the new particles there are at an energy above 0."""
        if E <= 1e-12 * self._size and not self._bosons:
            return 0.5
        if not T:
            return 0.0
        return 1 / floats.expm1(E / T) if self._bosons and E / T < 700 else 0.0 if self._bosons else _fermi(E / T)

    def energy(self, temperature=0):
        """The mean energy at a temperature.

        Parameters
        ----------
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            With the part -mu*N, if there is one in the energy.
        """
        T = self._temperature(temperature)
        return self._neat(self._ground + sum(E * self._filled(E, T) for E in map(abs, self._values[len(self._modes):])))

    def free_energy(self, temperature):
        """-T*ln(sum of exp(-E/T)) at a temperature.

        Parameters
        ----------
        temperature : number
            Above 0.

        Returns
        -------
        Num
            The grand potential, if there is a part -mu*N in the energy.
        """
        T, s = self._temperature(temperature, False), -1 if self._bosons else 1
        return self._neat(self._ground - s * T * sum(floats.log1p(s * floats.exp(-abs(E) / T)) for E in self._values[len(self._modes):]))

    def mean(self, operator, temperature=0):
        """The mean of any operator, by Wick's theorem.

        Parameters
        ----------
        operator : LadderOperator
            What to measure, also with four, six or more creators and annihilators.
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            At temperature 0 in the state without any of the new particles. If one costs nothing, it's there half of the time.

        Examples
        --------
        >>> c, n = annihilator, number_operator
        >>> row = QuadraticSystem(-sum(c(i).H*c(i + 1) + c(i + 1).H*c(i) for i in range(99)))
        >>> row.mean(n(50)*n(51)) - row.mean(n(50))*row.mean(n(51))              # fermions avoid each other without any force
        -0.1045071197
        """
        T, n = self._temperature(temperature), len(self._modes)
        weights = []
        for E in self._values:
            f = self._filled(abs(E), T)
            weights.append((1 + f if E > 0 else f) if self._bosons else 1 - f if E > 0 else f)
        known = {}

        def pair(a, b):
            # <Psi_i Psi+_k>, where Psi has all annihilators and then all creators
            i, k = a[0] + n * a[1], b[0] + n * (not b[1])
            if (i, k) not in known:
                known[i, k] = sum([w * v[i] * v[k].conjugate() for w, v in zip(weights, self._columns)])
            return known[i, k]
        return _wick(operator, self._modes, pair)

    def green_function(self, modes=None):
        """The Green's function G(z). Without forces it's the same at each temperature.

        Parameters
        ----------
        modes : label or list, optional
            One state gives a number for each z, and a list a matrix. By default all states.

        Returns
        -------
        ManyBodyGreenFunction
            Its poles are the energies of the new particles, and minus those for the part that consists of holes.
        """
        single = modes is not None and not isinstance(modes, list)
        labels = self.modes if modes is None else [modes] if single else modes
        where = {m: k for k, m in enumerate(self.modes)}
        if any(m not in where for m in labels):
            raise ValueError("there is no such state")
        places = [where[m] for m in labels]
        lines = [(E, [[(-1 if self._bosons and E < 0 else 1) * v[i] * v[k].conjugate() for k in places] for i in places]) for E, v in zip(self._values, self._columns)]
        operators = [annihilator(m, "bosons" if self._bosons else "fermions") for m in labels]
        return ManyBodyGreenFunction._made(lines, single, operators, self.hamiltonian, -1 if self._bosons else 1)


# ----- mean field -----

class MeanFieldState:
    """What `mean_field` finds: each particle moves alone, in the mean field of all others.

    See Also
    --------
    mean_field : Makes them.

    Examples
    --------
    >>> n = number_operator
    >>> mean_field(4*n("up")*n("down") + 0.1*n("down"), 1).occupations
    {'down': 0, 'up': 1}
    """

    def __init__(self, modes, rho, energy, size, levels, mu, hamiltonian, steps, temperature, free):
        self._modes, self._rho, self._size, self._raw = modes, rho, size, energy
        self._levels, self._mu, self._free = levels, mu, free
        self.hamiltonian, self.steps, self.temperature = hamiltonian, steps, temperature

    def __repr__(self):
        return f"<MeanFieldState: {len(self._modes)} states, energy {self.energy}>"

    def _neat(self, E):
        return _rounded(Num(E), 9, self._size)

    @property
    def energy(self):
        """The mean energy of all particles. At temperature 0 it can't be below the exact one."""
        return self._neat(self._raw)

    @property
    def free_energy(self):
        """The energy minus temperature times entropy."""
        return self._neat(self._free)

    @property
    def levels(self):
        """The energies that one particle can have in the field of the others, the lowest first."""
        return [self._neat(E) for E in self._levels]

    @property
    def chemical_potential(self):
        """Up to which energy the levels are filled, or a list for groups with fixed numbers."""
        found = [None if x is None else self._neat(x) for x in self._mu]
        return found[0] if len(found) == 1 else found

    @property
    def occupations(self):
        """{label: mean number of particles} for each state."""
        return {m[1]: _rounded(Num(self._rho[k][k].real), 8, 1) for k, m in enumerate(self._modes)}

    def mean(self, operator):
        """The mean of any operator in this state.

        Parameters
        ----------
        operator : LadderOperator
            What to measure.

        Returns
        -------
        Num
            The mean.
        """
        rho = self._rho

        def pair(a, b):
            return rho[a[0]][b[0]] if a[1] and not b[1] else 0.0     # only creators on the left of annihilators come here
        return _rounded(_wick(operator, self._modes, pair), 8, 1)

    def gap(self):
        """From the highest filled level to the lowest empty one.

        Returns
        -------
        Num
            0 if a level is partly filled, as in a metal.

        Raises
        ------
        ValueError
            If all levels are full or all are empty, or the temperature isn't 0.
        """
        if self.temperature:
            raise ValueError("there is no sharp edge at a temperature above 0")
        count = float(sum(row[k].real for k, row in enumerate(self._rho)))
        n = round(count)
        if not 0 < n < len(self._levels):
            raise ValueError("all levels are full, or all are empty")
        return self._neat(max(0.0, self._levels[n] - self._levels[n - 1]))

    def green_function(self, modes=None):
        """The Green's function of one particle in the field of the others.

        Parameters
        ----------
        modes : label or list, optional
            One state gives a number for each z, and a list a matrix. By default all states.

        Returns
        -------
        ManyBodyGreenFunction
            Its poles are the levels.
        """
        return QuadraticSystem(self.hamiltonian, [annihilator(m[1]) for m in self._modes]).green_function(modes)


class _Field:
    """The energy of fermions as a function of the matrix rho_ij = <c+_i c_j>."""

    def __init__(self, H, modes):
        where, self.n = {m: k for k, m in enumerate(modes)}, len(modes)
        self.start, self.one, self.two = 0.0, [], []
        for (left, right), c in H._terms.items():
            size, c = (len(left), len(right)), complex(c)
            if size == (0, 0):
                self.start += c.real
            elif size == (1, 1):
                self.one.append((where[left[0]], where[right[0]], c))
            elif size == (2, 2):                                # <a+ b+ c d> = <a+ d><b+ c> - <a+ c><b+ d>
                a, b, x, y = (where[m] for m in left + right)
                self.two += [(a, y, b, x, c), (a, x, b, y, -c)]
            else:
                raise ValueError("each term must have one creator and one annihilator, or two of each")
        self.size = max([abs(c) for *_, c in self.one + self.two] + [1e-300])

    def pairs(self, p, q):
        return sum([(c * p[a][b] * q[d][e]).real for a, b, d, e, c in self.two])

    def energy(self, p):
        return self.start + sum([(c * p[a][b]).real for a, b, c in self.one]) + self.pairs(p, p)

    def felt(self, p):
        """F_ij, so that the sum of F_ij c+_i c_j is what one particle feels."""
        F = [[0j] * self.n for _ in range(self.n)]
        for a, b, c in self.one:
            F[a][b] += c
        for a, b, d, e, c in self.two:
            F[a][b] += c * p[d][e]
            F[d][e] += c * p[a][b]
        return [[(F[i][j] + F[j][i].conjugate()) / 2 for j in range(self.n)] for i in range(self.n)]


def _fill(values, count, T, size):
    """(how full each level is, the chemical potential)."""
    n = len(values)
    if not T:
        edge = values[count - 1] if count else None
        if count in (0, n):
            return [float(count > 0)] * n, edge if count else values[0]
        same = [k for k, E in enumerate(values) if abs(E - edge) < 1e-9 * size]
        low = same[0]
        return [1.0 if k < low else (count - low) / len(same) if k in same else 0.0 for k in range(n)], (edge + values[count]) / 2
    if count in (0, n):
        return [float(count > 0)] * n, None
    a, b = values[0] - 60 * T * n, values[-1] + 60 * T * n
    for _ in range(200):
        mu = (a + b) / 2
        if mu in (a, b):
            break
        if sum(_fermi((E - mu) / T) for E in values) < count:
            a = mu
        else:
            b = mu
    return [_fermi((E - mu) / T) for E in values], mu


def mean_field(hamiltonian, particles, temperature=0, start=None, modes=(), tries=6, steps=500):
    """Fermions in the mean field of all others (Hartree and Fock): the best state in which each particle moves alone.

    Parameters
    ----------
    hamiltonian : LadderOperator
        The energy, with one creator and one annihilator or two of each in every term.
    particles : int or list
        How many, or a list of ``(labels of states, number of particles in them)`` if each kind has a fixed number.
    temperature : number, optional
        0 or more, in units of the energy.
    start : dict, optional
        {label: mean number of particles} to begin with. Other states can be found from other starts. What is left out counts as empty.
    modes : list of LadderOperator, optional
        Creators or annihilators of states that the energy doesn't mention but that exist.
    tries : int, optional
        Without a start, it begins this many times with something irregular, and keeps the best result.
    steps : int, optional
        The most rounds for each try.

    Returns
    -------
    MeanFieldState
        With its energy, levels and means.

    Raises
    ------
    ArithmeticError
        If the field doesn't settle.
    ValueError
        If a term has another form, or the particles don't fit.

    See Also
    --------
    ManyBodySystem : The exact answer, for few particles.
    QuadraticSystem : Without forces.
    HartreeFock, MolecularHartreeFock : The same idea for atoms and molecules.

    Notes
    -----
    The state can have less symmetry than the energy: spins of a magnet all point somewhere. That's true for large systems, but small ones would turn around forever, and then the exact state
    has the symmetry. At temperature 0 the energy goes down in each round, by the best mixture of the old and the new state (Cances and Le Bris, 2000).

    Examples
    --------
    Electrons on a ring of 6 places with a strong repulsion. The mean field puts opposite spins next to each other, but misses a part of the energy:

    >>> ring = HubbardModel(6, interaction=8, up=3, down=3)
    >>> rough = mean_field(ring.hamiltonian, 6)
    >>> rough.energy, ring.ground_energy
    (-1.47730783, -2.048130886)
    """
    found = _sort_of(hamiltonian, modes)
    if any(m[0] for m in found):
        raise ValueError("this is for fermions. Bosons can all go to the same state")
    T = float(_real(temperature, "the temperature"))
    if T < 0:
        raise ValueError("the temperature must be 0 or more")
    groups = [([found.index(m) for m in group], count) for group, count in groups_of(particles, found)]
    if sum(len(g) for g, _ in groups) != len(found):
        raise ValueError("particles must say how many there are in all states together")
    if any(count > len(g) for g, count in groups):
        raise ValueError("so many particles don't fit into the states")
    field, n = _Field(hamiltonian, found), len(found)
    of = {k: i for i, (g, _) in enumerate(groups) for k in g}
    if any(of[a] != of[b] for a, b, _ in field.one):
        raise ValueError("the energy changes a number of particles that should be fixed")
    best = None
    if start is not None:
        labels = {m[1]: k for k, m in enumerate(found)}
        if any(m not in labels for m in start):
            raise ValueError("the start has a state that isn't there")
        begin = [0.0] * n
        for m, x in start.items():
            begin[labels[m]] = float(_real(x, "an occupation"))
        starts = [begin]
    else:
        x, starts = 4321, []
        for k in range(_count_of(tries, "tries", 1)):
            begin = []
            for _ in range(n):
                x = (1103515245 * x + 12345) % 2 ** 31
                begin.append((x >> 8) % 1001 / 1000)
            starts.append(begin)
        # also neighbors in the list that take turns, as on two sublattices
        starts.append([float((k // 2 + k) % 2) for k in range(n)])
    for begin in starts:
        p = [[complex(begin[i] * (i == j)) for j in range(n)] for i in range(n)]
        result = _settled(field, groups, p, T, _count_of(steps, "steps", 1))
        if result and (best is None or result[0] < best[0] - 1e-9 * field.size):
            best = result
    if best is None:
        raise ArithmeticError("the field doesn't settle. Give another start, or a higher temperature")
    free, p, used = best
    F = field.felt(p)
    levels, mu = [], []
    for g, count in groups:
        values = hermitian_values([[F[i][j] for j in g] for i in g])
        levels += values
        mu.append(_fill(values, count, T, field.size)[1])
    one = LadderOperator._make({((found[i],), (found[j],)): _tidy(F[i][j], 14) for i in range(n) for j in range(n) if abs(F[i][j]) > 1e-14 * field.size})
    E = field.energy(p)
    return MeanFieldState(found, p, E, max(field.size, abs(E)), sorted(levels), mu, one, used, _real(temperature), free)


def _settled(field, groups, p, T, steps):
    """(free energy, rho, rounds), or None."""
    n, size, last, kept, wait, best = field.n, field.size, None, [], 0, None
    for step in range(1, steps + 1):
        F = field.felt(p)
        new, entropy = [[0j] * n for _ in range(n)], 0.0
        for g, count in groups:
            values, vectors = hermitian_states([[F[i][j] for j in g] for i in g]) if len(g) > 1 else ([F[g[0]][g[0]].real], [[1 + 0j]])
            fill, _ = _fill(values, count, T, size)
            for f, v in zip(fill, vectors):
                if 1e-300 < f < 1:
                    entropy -= f * floats.log(f) + (1 - f) * floats.log1p(-f)
                if f:
                    turned = [f * x.conjugate() for x in v]
                    for a, i in zip(turned, g):
                        row = new[i]
                        for b, j in zip(v, g):
                            row[j] += a * b
        if step == 1:                                          # the start itself needn't be a possible state
            p = new
            continue
        change = [[x - y for x, y in zip(r, s)] for r, s in zip(new, p)]
        far = max(abs(x) for row in change for x in row)
        if best is None or far < best[0]:
            best = far, field.energy(new) - T * entropy, new, step
        if far < 1e-11 or best[0] < 1e-8 and step > best[3] + 5:
            return best[1:]
        if last is not None and far > 2 * last and kept:       # the guess from before didn't help
            kept, wait = [], step + 10
        last = far
        if far < 0.01 and step >= wait:
            kept = kept[-7:] + [(new, change)]
            if len(kept) > 1:
                p = _guessed(kept)
                continue
        if T:
            share = 0.4
        else:
            slope = sum([(F[i][j] * change[i][j]).real for i in range(n) for j in range(n)])
            bend = field.pairs(change, change)
            share = 1.0 if bend <= 0 or -slope >= 2 * bend else max(1e-2, -slope / (2 * bend))
        p = [[x + share * d for x, d in zip(r, s)] for r, s in zip(p, change)]
    return None


def _guessed(kept):
    """The mixture of the last states for which the changes cancel best (Pulay, 1980)."""
    flat = [[x for row in change for x in row] for _, change in kept]
    m = len(flat)
    B = [[sum([(x.conjugate() * y).real for x, y in zip(a, b)]) for b in flat] for a in flat]
    top = max(B[k][k] for k in range(m))
    values, rows = eigen([[x / top for x in row] for row in B])
    c = [0.0] * m
    for value, v in zip(values, rows):                         # B^-1 on (1, 1, ...), then with the sum 1
        weight = sum(v) / max(value, 1e-14)
        c = [x + weight * y for x, y in zip(c, v)]
    total = sum(c)
    c = [x / total for x in c]
    n = len(kept[0][0])
    return [[sum([x * new[i][j] for x, (new, _) in zip(c, kept)]) for j in range(n)] for i in range(n)]
