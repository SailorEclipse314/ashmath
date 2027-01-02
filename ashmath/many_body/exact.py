"""Everything about a few particles with forces between them, from all ways to put them."""

from array import array
from heapq import heapify, heappop, heappush
from operator import mul

from ..core import float_functions as floats
from ..core.matrix import Matrix
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import _native
from ..numerical_algebra.large_eigenvalues import _three_diagonals
from ..solid_state_physics.zones import hermitian_states
from ..stochastic_processes.chances import _count_of
from .green import ManyBodyGreenFunction
from .ladder import annihilator, LadderOperator, mode_order

__all__ = ["ManyBodySystem"]

DENSE = 300 if _native else 60                # larger blocks go by Lanczos, if only the lowest states are needed
LARGEST = 1500                                # no block larger than this is solved completely


# ----- vectors: arrays of floats, or lists of complexes -----

def _dot(x, y):
    """The sum of conjugate(x) times y."""
    if isinstance(x, array):
        return sum(map(mul, x, y))
    return sum([a.conjugate() * b for a, b in zip(x, y)])


def _plus(x, c, y):
    return _same(x, [a + c * b for a, b in zip(x, y)])


def _scaled(x, c):
    return _same(x, [c * a for a in x])


def _same(x, new):
    return array("d", new) if isinstance(x, array) else new


def _size(x):
    return floats.sqrt(sum([abs(a) ** 2 for a in x]))


def _random(n, seed, real):
    x, out = 12345 + 6789 * seed, []
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2 ** 31
        out.append(((x >> 8) % 20001 - 10000) / 10000 or 0.5)
    return array("d", out) if real else [complex(v) for v in out]


class Block:
    """States that the energy connects with each other, and with no others."""

    def __init__(self, system, states):
        self.states, self.place = states, {s: k for k, s in enumerate(states)}
        rows, real = [[] for _ in states], True
        for k, s in enumerate(states):
            for t, v in system._moved(system._energy, s).items():
                if isinstance(v, complex):
                    if v.imag:
                        real = False
                    else:
                        v = v.real
                rows[self.place[t]].append((k, v))
        self.real = real
        self.rows = [([k for k, _ in row], [v for _, v in row]) for row in rows]
        self.size = max(sum(abs(v) for v in row[1]) for row in self.rows)
        self.found, self.whole = [], None

    def __len__(self):
        return len(self.states)

    def times(self, x):
        get = x.__getitem__
        return _same(x, [sum(map(mul, values, map(get, places))) for places, values in self.rows])

    def solve(self):
        """([energies], [vectors]) of all states."""
        if self.whole is None:
            n = len(self)
            if n > LARGEST:
                raise ValueError(f"this needs all {n} states of a block, which is too many. Only the lowest ones can be found")
            H = [[0j] * n for _ in range(n)]
            for row, (places, values) in zip(H, self.rows):
                for k, v in zip(places, values):
                    row[k] = complex(v)
            values, vectors = hermitian_states(H) if n > 1 else ([H[0][0].real], [[1 + 0j]])
            if self.real:
                vectors = [array("d", [x.real for x in v]) for v in vectors]
            self.whole = values, vectors
        return self.whole

    def level(self, k):
        """(energy, vector) of state k from below."""
        if self.whole or len(self) <= DENSE:
            values, vectors = self.solve()
            return values[k], vectors[k]
        while len(self.found) <= k:
            self.found.append(self._next())
        return self.found[k]

    def _next(self):
        """The lowest state across those that are known, by the method of Lanczos."""
        known = [v for _, v in self.found]

        def cleaned(w):
            for v in known:
                w = _plus(w, -_dot(v, w), v)
            return w
        v = cleaned(_random(len(self), len(known), self.real))
        v = _scaled(v, 1 / _size(v))
        kept, a, b = [v], [], []
        while True:
            w = self.times(kept[-1])
            a.append(_dot(kept[-1], w).real)
            w = _plus(w, -a[-1], kept[-1])
            if b:
                w = _plus(w, -b[-1], kept[-2])
            w = cleaned(w)
            far, steps = _size(w), len(a)
            ended = far <= 1e-13 * self.size or steps >= len(self) - len(known)
            if ended or steps % 10 == 0:
                shift = self.size + 1.0                       # then the lowest one is the largest
                value, s = _three_diagonals([x - shift for x in a], b, 0.0, False)[0]
                if ended or abs(far * s[0]) < 1e-11 * self.size:
                    break
                if steps >= 600:
                    raise ArithmeticError("the energies didn't settle after 600 steps")
            b.append(far)
            kept.append(_scaled(w, 1 / far))
        value, s = _three_diagonals([x - shift for x in a], b, 0.0, True)[0]
        out = _scaled(kept[0], s[0])
        for c, u in zip(s[1:], kept[1:]):
            out = _plus(out, c, u)
        return value + shift, _scaled(out, 1 / _size(out))

    def reached(self, starts, steps):
        """The resolvent from a few vectors: [(energy, [overlap of the state with each vector])]. In large blocks it's a fit that has the first moments right."""
        if self.whole or len(self) <= DENSE:
            return [(E, [_dot(v, x) for x in starts]) for E, v in zip(*self.solve())]
        basis, waiting = [], list(starts)
        kept, top = [], max(_size(x) for x in starts)
        while waiting and len(basis) < steps * len(starts):
            w = waiting.pop(0)
            before = _size(w)
            far = before
            for _ in range(2):
                old = far
                for v in basis:
                    w = _plus(w, -_dot(v, w), v)
                far = _size(w)
                if far > 0.1 * old:                           # otherwise rounding errors count, so once more
                    break
            if far <= 1e-10 * max(before, 1e-3 * top):
                continue
            basis.append(_scaled(w, 1 / far))
            kept.append(self.times(basis[-1]))
            waiting.append(kept[-1])
        n = len(basis)
        if not n:
            return []
        H = [[0j] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                H[i][j] = complex(_dot(basis[i], kept[j]))
                H[j][i] = H[i][j].conjugate()
        parts = [[_dot(v, x) for v in basis] for x in starts]
        values, vectors = hermitian_states(H) if n > 1 else ([H[0][0].real], [[1 + 0j]])
        return [(E, [sum([c.conjugate() * p for c, p in zip(v, part)]) for part in parts]) for E, v in zip(values, vectors)]


class ExactSystem:
    """What few particles and few spins share. The others say how an operator changes a state (_read and _moved) and which states there are (_all_states)."""

    def _start(self, energy, count, most):
        self._energy, self.size, self._largest = energy, count, most
        self._where, self._blocks, self._members, self._way = {}, None, {}, (None, {})

    def _block_of(self, state):
        """The block with this state."""
        if state not in self._where:
            states, seen, k = [state], {state}, 0
            while k < len(states):
                for t in self._moved(self._energy, states[k]):
                    if t not in seen:
                        seen.add(t)
                        states.append(t)
                        if len(states) > self._largest:
                            self._too_many(len(states))
                k += 1
            states.sort()
            block = Block(self, states)
            for s in states:
                self._where[s] = block
        return self._where[state]

    @property
    def blocks(self):
        """How many states each part has that the energy doesn't connect with the others. Only the size of the largest one matters for the time."""
        return sorted((len(b) for b in self._all_blocks()), reverse=True)

    def _too_many(self, count):
        raise ValueError(f"there are {count} states or more, which is above {self._largest}. Fix more numbers of particles, or raise largest")

    def _all_blocks(self):
        if self._blocks is None:
            if self.size > self._largest:
                self._too_many(self.size)
            self._blocks = list({id(b): b for b in map(self._block_of, self._all_states())}.values())
        return self._blocks

    def _from_below(self):
        """(energy, block, vector) of all states, the lowest first."""
        heap = [(b.level(0)[0], k, 0) for k, b in enumerate(self._all_blocks())]
        heapify(heap)
        while heap:
            E, k, i = heappop(heap)
            block = self._blocks[k]
            yield E, block, block.level(i)[1]
            if i + 1 < len(block):
                heappush(heap, (block.level(i + 1)[0], k, i + 1))

    @property
    def _scale(self):
        return max(1e-300, max(b.size for b in self._all_blocks()))

    def _taken(self, temperature):
        """[(probability, energy, block, vector)] of the states that count. At 0 it's the lowest one, or all that are equally low."""
        T = float(_real(temperature, "the temperature"))
        if T < 0:
            raise ValueError("the temperature must be 0 or more")
        if T not in self._members:
            out = []
            if not T:
                for E, block, v in self._from_below():
                    if out and E - out[0][1] > 1e-9 * self._scale:
                        break
                    out.append((1.0, E, block, v))
            else:
                low = min(b.solve()[0][0] for b in self._all_blocks())
                for b in self._all_blocks():
                    for E, v in zip(*b.solve()):
                        if E - low < 50 * T:
                            out.append((floats.exp((low - E) / T), E, b, v))
            total = sum(p for p, *_ in out)
            self._members = {T: [(p / total, E, b, v) for p, E, b, v in out]}
        return self._members[T]

    # ----- energies -----

    def energies(self, count=None):
        """The energies of the states, the lowest first. One with several states comes as often.

        Parameters
        ----------
        count : int, optional
            How many of the lowest ones. Without it you get all, which needs the complete solution.

        Returns
        -------
        list of Num
            With about 10 digits.
        """
        if count is None:
            values = sorted(E for b in self._all_blocks() for E in b.solve()[0])
        else:
            count, values = min(_count_of(count, "count", 1), self.size), []
            for E, *_ in self._from_below():
                values.append(E)
                if len(values) == count:
                    break
        return [self._neat(E) for E in values]

    def _neat(self, E, digits=10):
        return _rounded(Num(E), digits, self._scale)

    @property
    def ground_energy(self):
        """The lowest energy."""
        return self._neat(self._taken(0)[0][1])

    @property
    def degeneracy(self):
        """How many states have the lowest energy."""
        return len(self._taken(0))

    def energy_gap(self):
        """From the lowest energy to the next higher one.

        Returns
        -------
        Num
            The difference.

        Raises
        ------
        ValueError
            If all states have the same energy.
        """
        low = None
        for E, *_ in self._from_below():
            low = E if low is None else low
            if E - low > 1e-9 * self._scale:
                return self._neat(E - low)
        raise ValueError("all states have the same energy")

    # ----- at a temperature -----

    def _levels(self, temperature):
        """(temperature, lowest energy, [energies above it])."""
        T = float(_real(temperature, "the temperature"))
        if T <= 0:
            raise ValueError("the temperature must be above 0")
        values = [E for b in self._all_blocks() for E in b.solve()[0]]
        low = min(values)
        return T, low, [E - low for E in values]

    def free_energy(self, temperature):
        """-T*ln(sum of exp(-E/T) over all states). Temperatures are in units of the energy, so Boltzmann's constant is 1.

        Parameters
        ----------
        temperature : number
            Above 0.

        Returns
        -------
        Num
            If the number of particles isn't fixed, and the energy contains -mu*N, this is the grand potential.
        """
        T, low, above = self._levels(temperature)
        return self._neat(low - T * floats.log(sum(floats.exp(-E / T) for E in above)))

    def energy(self, temperature=0):
        """The mean energy at a temperature.

        Parameters
        ----------
        temperature : number, optional
            0 or more.

        Returns
        -------
        Num
            The mean energy.
        """
        return self._neat(sum(p * E for p, E, *_ in self._taken(temperature)))

    def entropy(self, temperature):
        """How uncertain the state is at a temperature, in units of Boltzmann's constant.

        Parameters
        ----------
        temperature : number
            Above 0.

        Returns
        -------
        Num
            From ln(number of lowest states) when it's cold to ln(number of states) when it's hot.
        """
        T, low, above = self._levels(temperature)
        weights = [floats.exp(-E / T) for E in above]
        Z = sum(weights)
        return _rounded(Num(floats.log(Z) + sum(map(mul, weights, above)) / (Z * T)), 10, 1)

    def heat_capacity(self, temperature):
        """The change of the mean energy with the temperature, in units of Boltzmann's constant.

        Parameters
        ----------
        temperature : number
            Above 0.

        Returns
        -------
        Num
            The variance of the energy over T^2.
        """
        T, low, above = self._levels(temperature)
        weights = [floats.exp(-E / T) for E in above]
        Z = sum(weights)
        mean = sum(map(mul, weights, above)) / Z
        return _rounded(Num(sum(w * ((E - mean) / T) ** 2 for w, E in zip(weights, above)) / Z), 10, 1)

    # ----- other operators -----

    def _acted(self, operator, block, v):
        """{state: number} after an operator has acted on a vector of a block."""
        out = {}
        for s, x in zip(block.states, v):
            if x:
                for t, c in self._moved(operator, s).items():
                    out[t] = out.get(t, 0) + c * x
        return out

    def _mean(self, operator, temperature):
        total = 0.0
        tables = {}
        for p, _, block, v in self._taken(temperature):
            if id(block) not in tables:                       # the operator inside of the block
                tables[id(block)] = [(k, block.place[t], c) for k, s in enumerate(block.states) for t, c in self._moved(operator, s).items() if t in block.place]
            total += p * sum([v[i].conjugate() * c * v[k] for k, i, c in tables[id(block)]])
        return complex(total)

    def mean(self, operator, temperature=0):
        """The mean of an operator, in the lowest state or at a temperature.

        Parameters
        ----------
        operator : LadderOperator or list
            What to measure, in the same form as the energy.
        temperature : number, optional
            0 or more. At 0, if several states have the lowest energy, all count equally.

        Returns
        -------
        Num
            Complex if the operator isn't Hermitian.
        """
        z = self._mean(self._read(operator), temperature)
        return _tidy(z)

    def excitations(self, operator, temperature=0, steps=100):
        """What happens if something like light or a neutron acts on the system: how much energy it takes up, and how likely.

        Parameters
        ----------
        operator : LadderOperator or list
            What acts on the system.
        temperature : number, optional
            0 or more.
        steps : int, optional
            In large systems, how many steps of Lanczos' method to take. With more of them more lines are exact.

        Returns
        -------
        list of (Num, Num)
            The energy difference and the weight \\|<m|A|n>\\|^2 of each line. Lines with the same energy are added up.
        """
        operator, lines = self._read(operator), []
        for p, E, block, v in self._taken(temperature):
            for end, (x,) in self._lines([operator], block, v, steps):
                lines.append((end - E, p * abs(x) ** 2))
        total = sum(w for _, w in lines)
        out = []
        for E, w in sorted(lines):
            if out and E - out[-1][2] < 1e-8 * self._scale:
                out[-1][0], out[-1][1], out[-1][2] = out[-1][0] + w * E, out[-1][1] + w, E
            else:
                out.append([w * E, w, E])
        return [(self._neat(x / w, 9), _rounded(Num(w), 9, total)) for x, w, _ in out if w > 1e-12 * total]

    def _lines(self, operators, block, v, steps):
        """[(energy, [<m|A|v> for each operator A])]."""
        images = [self._acted(A, block, v) for A in operators]
        out, seen = [], set()
        for s in [s for image in images for s in image]:
            end = self._block_of(s)
            if id(end) in seen:
                continue
            seen.add(id(end))
            starts = [[image.get(t, 0.0) for t in end.states] for image in images]
            if end.real and all(not isinstance(x, complex) or not x.imag for start in starts for x in start):
                starts = [array("d", [x.real for x in start]) for start in starts]
            else:
                starts = [[complex(x) for x in start] for start in starts]
            if any(_size(x) > 1e-13 for x in starts):
                out += end.reached(starts, steps)
        return out

    def evolved_mean(self, operator, start, times):
        """The mean of an operator some time after the system was put into a simple state.

        Parameters
        ----------
        operator : LadderOperator or list
            What to measure.
        start : list
            The state at time 0. For particles it's the list of the filled states, and a boson state can be there several times. For spins it's the list of their directions along z,
            such as ["1/2", "-1/2"].
        times : number or list
            When, in units of hbar over the energy.

        Returns
        -------
        Num or list of Num
            One for each time.
        """
        single = not isinstance(times, (list, tuple))
        wanted = [float(_real(t, "a time")) for t in ([times] if single else times)]
        first = self._from_labels(start)
        block, operator = self._block_of(first), self._read(operator)
        table = [(k, block.place[t], c) for k, s in enumerate(block.states) for t, c in self._moved(operator, s).items() if t in block.place]
        if self._way[0] != first:
            self._way = first, {0.0: [complex(s == first) for s in block.states]}
        known, out = self._way[1], {}                         # other operators at the same times need no new work
        for t in sorted(wanted, key=abs):
            if t not in known:
                near = min(known, key=lambda u: abs(u - t))
                v = _evolved(block, known[near], t - near)
                if len(known) * len(v) < 500000:
                    known[t] = v
            else:
                v = known[t]
            out[t] = _tidy(sum([v[i].conjugate() * c * v[k] for k, i, c in table]))
        out = [out[t] for t in wanted]
        return out[0] if single else out

    def _pure(self):
        taken = self._taken(0)
        if len(taken) > 1:
            raise ValueError(f"{len(taken)} states have the lowest energy, so there isn't one ground state")
        return taken[0][2], taken[0][3]

    def ground_state(self):
        """The state with the lowest energy, as {what is where: amplitude}.

        Returns
        -------
        dict
            The largest amplitude is above 0. Those below 1e-12 are left out.

        Raises
        ------
        ValueError
            If several states have the lowest energy.
        """
        block, v = self._pure()
        top = max(abs(x) for x in v)
        c = next(x for x in v if abs(x) > top * (1 - 1e-6))
        return {self._labels(s): _tidy(x * (abs(c) / c)) for s, x in zip(block.states, v) if abs(x) > 1e-12}

    def entanglement_entropy(self, part):
        """How strongly a part of the system is entangled with the rest, in the lowest state.

        Parameters
        ----------
        part : list
            The labels of the states, or the numbers of the spins, that belong to the part.

        Returns
        -------
        Num
            -sum(p*ln(p)) over the eigenvalues p of the density matrix of the part. It's 0 if the part has a state of its own.

        Raises
        ------
        ValueError
            If several states have the lowest energy, or something isn't there.
        """
        block, v = self._pure()
        cut = self._cut(part)
        table = {}
        for s, x in zip(block.states, v):
            inside, outside, sign = cut(s)
            table.setdefault(inside, {})[outside] = x * sign
        rows = list(table.values())
        others = {k for row in rows for k in row}
        if len(others) < len(rows):                            # the other side has the same eigenvalues and is smaller
            rows = [{k: row[o] for k, row in enumerate(rows) if o in row} for o in others]
        n = len(rows)
        R = [[0j] * n for _ in rows]
        for i, a in enumerate(rows):
            for j, b in enumerate(rows[:i + 1]):
                R[i][j] = complex(sum(x * complex(b[k]).conjugate() for k, x in a.items() if k in b))
                R[j][i] = R[i][j].conjugate()
        chances = hermitian_states(R)[0] if n > 1 else [1.0]
        return _rounded(Num(-sum(p * floats.log(p) for p in chances if p > 1e-15)), 10, 1)


def _tidy(z, digits=10):
    z = complex(z)
    size = max(1.0, abs(z))
    a, b = (_rounded(Num(x), digits, size) for x in (z.real, z.imag))
    return Num(a, b) if b else a + 0


def _evolved(block, v, t):
    """exp(-i*H*t) v, by steps in Krylov's space that are as long as 30 vectors allow."""
    while t:
        size, a, b = _size(v), [], []
        kept = [[x / size for x in v]]
        while True:
            w = [complex(x) for x in block.times(kept[-1])]
            if b:
                w = _plus(w, -b[-1], kept[-2])
            a.append(_dot(kept[-1], w).real)
            w = _plus(w, -a[-1], kept[-1])
            far, k, step = _size(w), len(a), t
            ended = far <= 1e-13 * max(block.size, 1e-300) or k == len(v)
            if ended or k % 5 == 0:
                found = _three_diagonals(a, b, 0.0, True)
                while True:
                    turned = [(floats.cos(E * step) - 1j * floats.sin(E * step)) * s[0] for E, s in found]
                    # what reaches the last vector would go on to those that are missing
                    good = ended or abs(sum(c * s[-1] for c, (_, s) in zip(turned, found))) * far * abs(step) < 1e-13
                    if good or k < 30:
                        break
                    step /= 2
                if good:
                    break
            b.append(far)
            kept.append([x / far for x in w])
        new = [0j] * len(v)
        for k, u in enumerate(kept):
            new = _plus(new, size * sum(c * s[k] for c, (_, s) in zip(turned, found)), u)
        v, t = new, t - step
    return v


def _parity(x):
    return bin(x).count("1") & 1


def groups_of(particles, modes):
    """[(modes, count)] from a number for all modes or a list of pairs."""
    if particles is None:
        return []
    if not isinstance(particles, (list, tuple)):
        return [(modes, _count_of(particles, "particles"))]
    by_label, out, seen = {m[1]: m for m in modes}, [], set()
    for labels, count in particles:
        group = []
        for label in labels:
            if label not in by_label:
                raise ValueError(f"there is no state {label!r}")
            if label in seen:
                raise ValueError(f"{label!r} is in particles twice")
            seen.add(label)
            group.append(by_label[label])
        out.append((sorted(group, key=mode_order), _count_of(count, "a number of particles")))
    return out


class ManyBodySystem(ExactSystem):
    """A few particles with any forces between them, solved exactly.

    Parameters
    ----------
    hamiltonian : LadderOperator
        The energy, made from creators and annihilators.
    particles : int or list, optional
        How many particles there are, or a list of ``(labels of states, number of particles in them)`` if each kind has a fixed number. Without it, any number of fermions counts.
    most : int, optional
        The most bosons in one state. You need it if the number of bosons isn't fixed.
    modes : list of LadderOperator, optional
        Creators or annihilators of states that the energy doesn't mention but that exist.
    largest : int, optional
        The most ways to put the particles that it solves. With more you can still use ``hamiltonian`` elsewhere, as in `mean_field`.

    Raises
    ------
    ValueError
        If the energy isn't Hermitian, or doesn't keep the numbers that you fixed.

    See Also
    --------
    HubbardModel, BoseHubbardModel : Ready-made ones.
    SpinModel : The same for spins.
    QuadraticSystem : Without forces between the particles there is no limit for their number.
    mean_field : An approximation for more particles.
    IdenticalParticles : With matrices instead of operators.

    Notes
    -----
    It lists all ways to put the particles, splits them into blocks that the energy doesn't connect, and finds the eigenvalues of each: all of them for small blocks, and the lowest by
    the method of Lanczos for large ones. Everything at a temperature needs all of them. Numbers are ordinary 16-digit ones, rounded to about 10 digits. Boltzmann's constant and hbar
    are 1.

    Examples
    --------
    Two electrons with opposite spins on two places. They hop, and push each other with the energy 4:

    >>> c, n = annihilator, number_operator
    >>> hop = sum(c((0, s)).H*c((1, s)) + c((1, s)).H*c((0, s)) for s in ("up", "down"))
    >>> push = sum(n((i, "up"))*n((i, "down")) for i in (0, 1))
    >>> pair = ManyBodySystem(4*push - hop, particles=2)
    >>> pair.energies()
    [-0.8284271247, 0, 0, 0, 4, 4.828427125]
    >>> pair.mean(push)
    0.1464466094

    An atom with two levels and light in a box (Jaynes and Cummings):

    >>> a, atom = annihilator("light", "bosons"), annihilator("atom")
    >>> H = a.H*a + atom.H*atom + 0.1*(a.H*atom + atom.H*a)
    >>> ManyBodySystem(H, most=20).energies(5)
    [0, 0.9, 1.1, 1.858578644, 2.141421356]
    """

    def __init__(self, hamiltonian, particles=None, most=None, modes=(), largest=200000):
        if not isinstance(hamiltonian, LadderOperator):
            raise ValueError("the energy must be made from creator, annihilator and number_operator")
        if not hamiltonian.is_hermitian():
            raise ValueError("the energy isn't Hermitian: each term needs its adjoint")
        self.hamiltonian = hamiltonian
        found = set(hamiltonian._modes())
        for m in modes:
            found.update(m._modes())
        self._modes = sorted(found, key=mode_order)
        if not self._modes:
            raise ValueError("there are no states for particles")
        groups = groups_of(particles, self._modes)
        for group, _ in groups:
            inside = set(group)
            for left, right in hamiltonian._terms:
                if sum(m in inside for m in left) != sum(m in inside for m in right):
                    raise ValueError("the energy changes a number of particles that should be fixed")
        self.particles = particles
        self._most = None if most is None else _count_of(most, "most", 1)
        fixed = {m: count for group, count in groups for m in group}
        if self._most is None and any(m[0] and m not in fixed for m in self._modes):
            raise ValueError("without a fixed number of bosons this needs most, the most of them in one state")
        # a state is a whole number: one bit for each fermion state, and a few for each boson state, where operators may add some
        self._shift, self._width, position = {}, {}, 0
        self._room, self._cap = {}, self._most or 100 + max(fixed.values(), default=0)
        for m in self._modes:
            self._room[m] = 1 if not m[0] else self._most if m not in fixed else min(fixed[m], self._most or fixed[m])
            self._width[m] = 1 if not m[0] else (self._cap + 1).bit_length()
            self._shift[m] = position
            position += self._width[m]
        self._fermions = sum(1 << self._shift[m] for m in self._modes if not m[0])
        self._groups = groups + [([m], None) for m in self._modes if m not in fixed]
        count = 1
        for group, n in self._groups:
            ways = [1]
            for m in group:
                ways = [sum(ways[max(0, k - self._room[m]):k + 1]) for k in range(len(ways) + self._room[m])]
            count *= sum(ways) if n is None else ways[n] if n < len(ways) else 0
        if not count:
            raise ValueError("so many particles don't fit into the states")
        self._start(self._read(hamiltonian), count, _count_of(largest, "largest", 1))

    def __repr__(self):
        return f"<{type(self).__name__}: {self.size} ways to fill {len(self._modes)} states>"

    @property
    def modes(self):
        """The labels of the states for one particle."""
        return [m[1] for m in self._modes]

    def _all_states(self):
        states = [0]
        for group, n in self._groups:
            ways = [(0, 0)]
            for k, m in enumerate(group):
                later = sum(self._room[x] for x in group[k + 1:])
                ways = [(s | i << self._shift[m], used + i) for s, used in ways for i in range(self._room[m] + 1)
                        if n is None or used + i <= n <= used + i + later]
            states = [s | t for s in states for t, _ in ways]
        return states

    def _read(self, operator):
        """Each product as (number, bits to empty, bits to fill, bits that decide the sign before and after, bosons)."""
        if not isinstance(operator, LadderOperator):
            raise ValueError("this needs a LadderOperator, made from creator, annihilator and number_operator")
        out = []
        for (left, right), c in operator._terms.items():
            if any(m not in self._shift for m in left + right):
                raise ValueError(f"the system has no state {next(m[1] for m in left + right if m not in self._shift)!r}. Give it in modes")
            c = complex(c)
            c = c if c.imag else c.real
            masks, flips = [], []
            for side in (right, left):
                bits, flip = [1 << self._shift[m] for m in side if not m[0]], 0
                for b in bits:
                    flip ^= (b - 1) & self._fermions
                masks.append(sum(bits))
                flips.append(flip)
            n = sum(1 for m in left if not m[0])
            sign = n * (n - 1) // 2                     # each new particle sees the others that came at the same time
            bosons = [(self._shift[m], (1 << self._width[m]) - 1, right.count(m), left.count(m), self._cap) for m in sorted({m for m in left + right if m[0]}, key=mode_order)]
            out.append((-c if sign % 2 else c, masks[0], masks[1], flips[0], flips[1], bosons))
        return out

    def _moved(self, operator, s):
        """{state: number} after an operator has acted on a state."""
        out = {}
        for c, empty, fill, before, after, bosons in operator:
            if s & empty != empty:
                continue
            t = s ^ empty
            if t & fill:
                continue
            t |= fill
            if (before or after) and _parity(s & before) ^ _parity(t & after):
                c = -c
            for shift, mask, down, up, room in bosons:
                n = s >> shift & mask
                if n < down or n - down + up > max(room, n):
                    break
                factor = 1
                for k in range(n - down + 1, n + 1):
                    factor *= k
                for k in range(n - down + 1, n - down + up + 1):
                    factor *= k
                c *= floats.sqrt(factor)
                t += (up - down) << shift
            else:
                out[t] = out[t] + c if t in out else c
        return {t: c for t, c in out.items() if c}

    def _from_labels(self, start):
        s, by_label = 0, {m[1]: m for m in self._modes}
        for label in start:
            if label not in by_label:
                raise ValueError(f"there is no state {label!r}")
            m = by_label[label]
            if (s >> self._shift[m] & (1 << self._width[m]) - 1) >= self._room[m]:
                raise ValueError(f"so many particles don't fit into {label!r}")
            s += 1 << self._shift[m]
        for group, n in self._groups:
            if n is not None and sum(s >> self._shift[m] & (1 << self._width[m]) - 1 for m in group) != n:
                raise ValueError("the state at the start doesn't have the right number of particles")
        return s

    def _labels(self, s):
        return tuple(m[1] for m in self._modes for _ in range(s >> self._shift[m] & (1 << self._width[m]) - 1))

    def _cut(self, part):
        part, known = list(part), {m[1]: m for m in self._modes}
        if any(x not in known for x in part):
            raise ValueError("the part has a state that isn't there")
        inside = sum((1 << self._width[known[x]]) - 1 << self._shift[known[x]] for x in set(part))
        chosen = [1 << self._shift[known[x]] for x in set(part) if not known[x][0]]
        others = self._fermions & ~inside

        def cut(s):
            # the sign from bringing all fermions of the part to the front
            return s & inside, s & ~inside, -1 if sum(_parity(s & others & b - 1) for b in chosen if s & b) % 2 else 1
        return cut

    def occupations(self, temperature=0):
        """The mean number of particles in each state.

        Parameters
        ----------
        temperature : number, optional
            0 or more.

        Returns
        -------
        dict
            {label: number}

        Examples
        --------
        >>> c = annihilator
        >>> H = number_operator(1) + 0.5*(c(0).H*c(1) + c(1).H*c(0))
        >>> ManyBodySystem(H, particles=1).occupations()
        {0: 0.8535533906, 1: 0.1464466094}
        """
        total = {m: 0.0 for m in self._modes}
        for p, _, block, v in self._taken(temperature):
            for s, x in zip(block.states, v):
                w = p * abs(x) ** 2
                if w:
                    for m in self._modes:
                        total[m] += w * (s >> self._shift[m] & (1 << self._width[m]) - 1)
        return {m[1]: _tidy(x) for m, x in total.items()}

    def green_function(self, modes=None, temperature=0, steps=100):
        """What happens if a particle is added or taken out: the Green's function G(z), which photoemission measures.

        Parameters
        ----------
        modes : label, LadderOperator or list, optional
            One state gives a number for each z, and a list a matrix. An operator such as (c(0) + c(1))/sqrt(2) stands for a state that is spread out. By default all states.
        temperature : number, optional
            0 or more.
        steps : int, optional
            In large systems, how many steps of Lanczos' method to take for each state. With more of them more lines are exact.

        Returns
        -------
        ManyBodyGreenFunction
            A function of a complex energy.

        Raises
        ------
        ValueError
            If a mode isn't a sum of annihilators of one kind, or not there.

        Notes
        -----
        G_ij(z) is the sum of <n|c_i|m><m|c+_j|n>/(z - E_m + E_n) and <n|c+_j|m><m|c_i|n>/(z + E_m - E_n), with a minus in front of the second part for bosons. The number of particles may
        change by one here, also if it's fixed otherwise.

        Examples
        --------
        One place with a repulsion of 4, and one electron on average. Its level splits in two, by Hubbard:

        >>> n = number_operator
        >>> atom = ManyBodySystem(4*n("up")*n("down") - 2*n("up") - 2*n("down"))
        >>> atom.green_function("up").poles
        [(-2, 0.5), (2, 0.5)]
        """
        by_label = {m[1]: m for m in self._modes}
        single = modes is not None and not isinstance(modes, list)
        chosen = [m[1] for m in self._modes] if modes is None else [modes] if single else modes
        operators = []
        for m in chosen:
            if not isinstance(m, LadderOperator):
                if m not in by_label:
                    raise ValueError(f"there is no state {m!r}")
                m = annihilator(m, "bosons" if by_label[m][0] else "fermions")
            if not m or any(left or len(right) != 1 for left, right in m._terms):
                raise ValueError("a mode must be a label or a sum of annihilators")
            operators.append(m)
        kinds = {key[1][0][0] for A in operators for key in A._terms}
        if len(kinds) != 1:
            raise ValueError("all modes must be fermions, or all bosons")
        sign = -1 if kinds.pop() else 1
        down, up = [self._read(A) for A in operators], [self._read(A.H) for A in operators]
        lines = []
        for p, E, block, v in self._taken(temperature):
            for end, x in self._lines(up, block, v, steps):
                x = [complex(c).conjugate() for c in x]
                lines.append((end - E, [[p * a * b.conjugate() for b in x] for a in x]))
            for end, x in self._lines(down, block, v, steps):
                x = [complex(c) for c in x]
                lines.append((E - end, [[sign * p * a * b.conjugate() for b in x] for a in x]))
        return ManyBodyGreenFunction._made(lines, single, operators, self.hamiltonian, sign)

    def density_matrix(self, temperature=0):
        """The matrix of all means <c+_i c_j>, in the order of ``modes``.

        Parameters
        ----------
        temperature : number, optional
            0 or more.

        Returns
        -------
        Matrix
            The numbers of particles are on the diagonal. Its eigenvalues are 0 and 1 only if the fermions don't feel each other.
        """
        ops = [LadderOperator._make({((), (m,)): Num(1)}) for m in self._modes]
        n = len(ops)
        rows = [[Num(0)] * n for _ in ops]
        for i in range(n):
            for j in range(i + 1):
                rows[i][j] = self.mean(ops[i].H * ops[j], temperature)
                rows[j][i] = rows[i][j].conjugate()
        return Matrix(rows)
