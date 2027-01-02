"""Ways to fill orbitals with electrons, as pairs of strings of bits, and the energy operator between them. The C++ core does the long work if it's there."""

from array import array
from itertools import combinations

from ..core import float_functions as floats
from .integrals import dot, eigen

try:
    from .. import _native
except ImportError:            # not built
    _native = None

__all__ = []


def _ones(x):
    return bin(x).count("1")


def _places(x):
    out, k = [], 0
    while x:
        if x & 1:
            out.append(k)
        x >>= 1
        k += 1
    return out


def _sign(x, p, q):
    """Of a move from p to q: one change for each electron that is passed."""
    low, high = min(p, q), max(p, q)
    return -1 if _ones(x & ((1 << high) - 1) & ~((1 << low + 1) - 1)) % 2 else 1


def strings(orbitals, electrons, most):
    """[all strings with 0 electrons moved from the lowest orbitals, those with 1, ...]"""
    out = []
    for moved in range(min(most, electrons, orbitals - electrons) + 1):
        out.append([sum(1 << k for k in stay) | sum(1 << k for k in up)
                    for stay in combinations(range(electrons), electrons - moved) for up in combinations(range(electrons, orbitals), moved)])
    return out


class Space:
    """The energy operator of some determinants, from h for each spin, and (pq|rs) for up-up, up-down and down-down."""

    def __init__(self, pairs, orbitals, lists):
        self.pairs, self.orbitals, self.lists, self.count = pairs, orbitals, lists, len(pairs)
        self._packed = array("Q", [x for pair in pairs for x in pair]).tobytes()
        m = orbitals
        self._wide = m * (m + 1) // 2
        self._place = [[max(p, q) * (max(p, q) + 1) // 2 + min(p, q) for q in range(m)] for p in range(m)]
        self._numbers = [array("d", x) for x in lists]
        self._rows = None
        if _native:
            self.diagonal = array("d", _native.determinants_diagonal(self._packed, m, lists)).tolist()
        else:
            self.diagonal = [self.element(k, k) for k in range(self.count)]

    def _h(self, s, p, q):
        return self._numbers[s][p * self.orbitals + q]

    def _two(self, s, p, q, r, t):
        """(pq|rt), where s says which spins: 2 up-up, 3 up-down, 4 down-down."""
        return self._numbers[s][self._place[p][q] * self._wide + self._place[r][t]]

    def element(self, i, j):
        """The energy between two determinants, by the rules of Slater and Condon."""
        one, two = self.pairs[i], self.pairs[j]
        gone = [_places(a & ~b) for a, b in zip(one, two)]
        new = [_places(b & ~a) for a, b in zip(one, two)]
        moves = len(gone[0]) + len(gone[1])
        if moves > 2:
            return 0.0
        if moves == 0:
            full, total = [_places(x) for x in one], 0.0
            for s in (0, 1):
                own = 2 + 2 * s
                for k, p in enumerate(full[s]):
                    total += self._h(s, p, p) + sum([self._two(own, p, p, q, q) - self._two(own, p, q, p, q) for q in full[s][:k]])
            return total + sum([self._two(3, p, p, q, q) for p in full[0] for q in full[1]])
        if moves == 1:
            s = 0 if gone[0] else 1
            (p,), (a,) = gone[s], new[s]
            own = 2 + 2 * s
            total = self._h(s, p, a) + sum([self._two(own, p, a, q, q) - self._two(own, p, q, q, a) for q in _places(one[s])])
            total += sum([self._two(3, q, q, p, a) if s else self._two(3, p, a, q, q) for q in _places(one[1 - s])])
            return _sign(one[s], p, a) * total
        if len(gone[0]) == 1:
            (p,), (a,), (q,), (b,) = gone[0], new[0], gone[1], new[1]
            return _sign(one[0], p, a) * _sign(one[1], q, b) * self._two(3, p, a, q, b)
        s = 0 if gone[0] else 1
        (p, q), (a, b), own = gone[s], new[s], 2 + 2 * s
        half = one[s] ^ 1 << p ^ 1 << a
        return _sign(one[s], p, a) * _sign(half, q, b) * (self._two(own, p, a, q, b) - self._two(own, p, b, q, a))

    def times(self, x):
        if _native:
            return array("d", _native.determinants_times(self._packed, self.orbitals, self.lists, array("d", self.diagonal).tobytes(), array("d", x).tobytes())).tolist()
        if self._rows is None:                                                  # the operator, without the zeros
            if self.count > 6000:
                raise ValueError(f"{self.count} determinants are too many without the C++ core")
            self._rows = [[] for _ in self.pairs]
            for i, (a, b) in enumerate(self.pairs):
                for j in range(i):
                    c, d = self.pairs[j]
                    if _ones(a ^ c) + _ones(b ^ d) <= 4:
                        v = self.element(i, j)
                        if v:
                            self._rows[i].append((j, v))
        out = [d * c for d, c in zip(self.diagonal, x)]
        for i, row in enumerate(self._rows):
            here, total = x[i], 0.0
            for j, v in row:
                total += v * x[j]
                out[j] += v * here
            out[i] += total
        return out

    def moved(self, left, right):
        """<left| a+_p a_q |right> for each spin, as rows."""
        m = self.orbitals
        if _native:
            found = _native.determinants_moved(self._packed, m, array("d", left).tobytes(), array("d", right).tobytes())
            return [[list(array("d", x)[k * m:(k + 1) * m]) for k in range(m)] for x in found]
        place, out = {pair: k for k, pair in enumerate(self.pairs)}, [[[0.0] * m for _ in range(m)] for _ in range(2)]
        for k, pair in enumerate(self.pairs):
            for s, M in enumerate(out):
                x = pair[s]
                for q in _places(x):
                    M[q][q] += left[k] * right[k]
                    for p in range(m):
                        if not x >> p & 1:
                            y = x ^ 1 << q ^ 1 << p
                            other = place.get((y, pair[1]) if s == 0 else (pair[0], y))
                            if other is not None:
                                M[p][q] += _sign(x, q, p) * left[other] * right[k]
        return out

    def lowest(self, count):
        """[(energy, vector)] of the lowest states, by Davidson's method."""
        few = sorted(range(self.count), key=lambda k: self.diagonal[k])[:max(200, 4 * count)]
        small = [[0.0] * len(few) for _ in few]
        for i, a in enumerate(few):
            for j, b in enumerate(few[:i + 1]):
                small[i][j] = small[j][i] = self.element(a, b)
        values, vectors = eigen(small)
        if len(few) == self.count:
            out = []
            for E, v in zip(values[:count], vectors):
                x = [0.0] * self.count
                for k, c in zip(few, v):
                    x[k] = c
                out.append((E, x))
            return out
        basis, images = [], []

        def add(v):
            size = floats.sqrt(dot(v, v))
            if size < 1e-12:
                return
            v = [c / size for c in v]
            for _ in range(2):
                for u in basis:
                    c = dot(u, v)
                    v = [a - c * b for a, b in zip(v, u)]
            size = floats.sqrt(dot(v, v))
            if size > 1e-5:
                v = [c / size for c in v]
                basis.append(v)
                images.append(self.times(v))
        for v in vectors[:count + 2]:                                           # a few more, so that no state is missed
            x = [0.0] * self.count
            for k, c in zip(few, v):
                x[k] = c
            add(x)
        for _ in range(100):
            M = [[dot(u, w) for w in images] for u in basis]
            values, weights = eigen([[(M[i][j] + M[j][i]) / 2 for j in range(len(M))] for i in range(len(M))])
            worst, more, found = 0.0, [], []
            for E, w in zip(values[:count], weights):
                x, image = _mixture(w, basis), _mixture(w, images)
                rest = [b - E * a for a, b in zip(x, image)]
                size = floats.sqrt(dot(rest, rest))
                worst = max(worst, size)
                found.append((E, x))
                if size > 1e-6:
                    more.append([r / (E - d if abs(E - d) > 0.05 else -0.05) for r, d in zip(rest, self.diagonal)])
            if worst < 1e-6:
                return found
            if len(basis) > 8 * count + 12:
                keep = [(_mixture(w, basis), _mixture(w, images)) for w in weights[:count + 2]]
                basis, images = [x for x, _ in keep], [y for _, y in keep]
            for v in more:
                add(v)
        raise ArithmeticError("the states didn't settle down")


def _mixture(weights, vectors):
    out = [0.0] * len(vectors[0])
    for w, v in zip(weights, vectors):
        out = [a + w * b for a, b in zip(out, v)]
    return out
