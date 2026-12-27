"""Root systems, Weyl groups, and the representations of simple Lie algebras."""

from ..core.matrix import Matrix
from ..core.polynomial import _Q
from ..core.precision import _whole_number
from .permutation_groups import PermutationGroup
from .permutations import Permutation

__all__ = ["RootSystem"]


# ---------------------------------------------------------------------------
# Roots are tuples of whole numbers: how often each simple root is in it.
# Weights are tuples too: how often each fundamental weight is in it. They are
# numbered as in Bourbaki, which is also what most books use.
# ---------------------------------------------------------------------------

def _cartan(letter, n):
    A = [[2 if i == j else 0 for j in range(n)] for i in range(n)]

    def join(i, j, a=-1, b=-1):
        A[i - 1][j - 1], A[j - 1][i - 1] = a, b
    if letter == "E":
        for i, j in [(1, 3), (3, 4), (2, 4)] + [(i, i + 1) for i in range(4, n)]:
            join(i, j)
        return A
    for i in range(1, n):
        join(i, i + 1)
    if letter == "B":
        join(n - 1, n, -2, -1)                   # the last simple root is short
    elif letter == "C":
        join(n - 1, n, -1, -2)
    elif letter == "D":
        join(n - 1, n, 0, 0)
        join(n - 2, n)
    elif letter == "F":
        join(2, 3, -2, -1)
    elif letter == "G":
        join(1, 2, -1, -3)
    return A


class RootSystem:
    """The root system of a simple Lie algebra.

    Parameters
    ----------
    name : str
        "A1", "A2", ..., "B2", ..., "C2", ..., "D4", ..., "E6", "E7", "E8", "F4" or "G2". Or
        only the letter, with n as the number.
    n : int, optional
        The number, if name is only a letter.

    Raises
    ------
    ValueError
        If there is no such root system.

    See Also
    --------
    simple_lie_algebra : The Lie algebra.
    LieAlgebra : Any Lie algebra.

    Notes
    -----
    Roots are lists of how often each simple root is in them. Representations are given by their
    highest weight, in terms of the fundamental weights.

    Examples
    --------
    >>> R = RootSystem("G2")
    >>> R.dimension()
    14
    >>> R.cartan_matrix()
    Matrix([[ 2, -1],
            [-3,  2]])
    >>> R.positive_roots()
    [(1, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2)]
    >>> R.weyl_order()
    12

    Representations of A2, which is sl(3):

    >>> R = RootSystem("A2")
    >>> R.representation_dimension(1, 1)
    8
    >>> R.tensor_product((1, 0), (0, 1))
    {(1, 1): 1, (0, 0): 1}
    """

    def __init__(self, name, n=None):
        if n is None:
            name, n = name[:1], name[1:]
        letter, n = str(name).upper(), int(n)
        smallest = {"A": 1, "B": 2, "C": 2, "D": 3, "E": 6, "F": 4, "G": 2}
        if letter not in smallest or n < smallest[letter] \
                or n > {"E": 8, "F": 4, "G": 2}.get(letter, n):
            raise ValueError("the simple root systems are A1, A2, ..., B2, B3, ..., C2, C3, ..., "
                             "D3, D4, ..., E6, E7, E8, F4 and G2")
        self.letter, self.rank = letter, n
        self._cartan = _cartan(letter, n)
        self._cache = {}
        # the squared lengths of the simple roots, the short ones 2
        lengths = [None] * n
        lengths[0] = _Q(2)
        pending = [0]
        for i in pending:
            for j in range(n):
                if lengths[j] is None and self._cartan[i][j]:
                    # a_ij |j|**2 = a_ji |i|**2, as a_ij = 2 (i, j) / (j, j)
                    lengths[j] = lengths[i] * _Q(self._cartan[j][i], self._cartan[i][j])
                    pending.append(j)
        shortest = min(lengths, key=lambda x: x.p / x.q)
        self._lengths = [int((x * 2 / shortest).p) for x in lengths]

    @property
    def name(self):
        """Its name, like "A2"."""
        return f"{self.letter}{self.rank}"

    def __repr__(self):
        return f"RootSystem({self.name!r})"

    def __eq__(self, other):
        return isinstance(other, RootSystem) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    def cartan_matrix(self):
        """The numbers 2 (a_i, a_j) / (a_j, a_j) for the simple roots a_i."""
        return Matrix(self._cartan)

    def dynkin_diagram(self):
        """The Dynkin diagram as text: an arrow points to the shorter roots."""
        n, letter = self.rank, self.letter
        if letter == "E":
            top = "o---" * (n - 2) + "o"
            numbers = "   ".join(["1"] + [str(i) for i in range(3, n + 1)])
            return "\n".join([" " * 8 + "o 2", " " * 8 + "|", top, numbers])
        if letter == "D":
            top = "o---" * (n - 2) + "o"
            at = 4 * (n - 3)
            numbers = "".join(str(i).ljust(4) for i in range(1, n)).rstrip()
            return "\n".join([" " * at + f"o {n}", " " * at + "|", top, numbers])
        joins = ["---"] * (n - 1)
        if letter == "B":
            joins[-1] = "=>="
        elif letter == "C":
            joins[-1] = "=<="
        elif letter == "F":
            joins[1] = "=>="
        elif letter == "G":
            joins[0] = "≡<≡"
        line = "o" + "".join(j + "o" for j in joins)
        return line + "\n" + "".join(str(i).ljust(4) for i in range(1, n + 1)).rstrip()

    def _pairing(self, root, j):
        """2 (root, a_j) / (a_j, a_j)"""
        return sum(c * self._cartan[i][j] for i, c in enumerate(root) if c)

    def simple_roots(self):
        """The simple roots, which all others are sums of (with one sign)."""
        n = self.rank
        return [tuple(int(i == j) for j in range(n)) for i in range(n)]

    def positive_roots(self):
        """The positive roots, as sums of simple ones, the lowest first."""
        if "positive" not in self._cache:
            found = self.simple_roots()
            seen = set(found)
            for r in found:
                for j in range(self.rank):
                    c = self._pairing(r, j)
                    if c < 0:                            # its mirror image is higher
                        s = r[:j] + (r[j] - c,) + r[j + 1:]
                        if s not in seen:
                            seen.add(s)
                            found.append(s)
            self._cache["positive"] = sorted(found, key=lambda r: (sum(r), [-x for x in r]))
        return self._cache["positive"][:]

    def roots(self):
        """All the roots: the positive ones and then their opposites."""
        up = self.positive_roots()
        return up + [tuple(-x for x in r) for r in up]

    def highest_root(self):
        """The root that no simple root can be added to: the highest weight of the
        Lie algebra itself."""
        return self.positive_roots()[-1]

    def inner(self, r, s):
        """The inner product of two roots, where short ones have length sqrt(2)."""
        return sum(c * self._pairing(r, j) * self._lengths[j]
                   for j, c in enumerate(s) if c) // 2

    def length(self, r):
        """The square of the length of a root: 2 for short ones."""
        return self.inner(r, r)

    def coxeter_number(self):
        """1 + the sum of the numbers in the highest root."""
        return 1 + sum(self.highest_root())

    def dimension(self):
        """The dimension of the Lie algebra."""
        return self.rank + 2 * len(self.positive_roots())

    def exponents(self):
        """The exponents: the degrees of the basic invariants of the Weyl group,
        minus 1."""
        heights = [sum(r) for r in self.positive_roots()]
        counts = [heights.count(h) for h in range(1, max(heights) + 1)]
        return [sum(1 for c in counts if c >= k) for k in range(self.rank, 0, -1)]

    def weyl_order(self):
        """How many elements the Weyl group has."""
        out = 1
        for m in self.exponents():
            out *= m + 1
        return out

    def weyl_group(self):
        """The Weyl group, as permutations of the list roots(). Its generators
        are the reflections in the simple roots."""
        if "weyl" not in self._cache:
            roots = self.roots()
            places = {r: i + 1 for i, r in enumerate(roots)}
            G = PermutationGroup(*[Permutation(
                [places[self.reflect(r, j + 1)] for r in roots])
                for j in range(self.rank)], name=f"Weyl group of {self.name}")
            self._cache["weyl"] = G
        return self._cache["weyl"]

    def reflect(self, root, j):
        """The mirror image of a root in the simple root number j."""
        j -= 1
        c = self._pairing(root, j)
        return tuple(root[:j]) + (root[j] - c,) + tuple(root[j + 1:])

    def is_simply_laced(self):
        """Have all roots the same length?"""
        return len(set(self._lengths)) == 1

    # -- weights and representations --
    def _weight(self, w):
        if len(w) == 1 and isinstance(w[0], (tuple, list)):
            w = w[0]
        w = tuple(_whole_number(x, "a weight") for x in w)
        if len(w) != self.rank:
            raise ValueError(f"a weight of {self.name} has {self.rank} parts")
        if any(x < 0 for x in w):
            raise ValueError("the parts of a highest weight can't be negative")
        return w

    def _as_weight(self, root):
        return tuple(self._pairing(root, j) for j in range(self.rank))

    def _with_root(self, weight, root):
        """(weight, root), a whole number as (a_j, w_j) = |a_j|**2 / 2."""
        return sum(w * c * n for w, c, n in zip(weight, root, self._lengths)) // 2

    def representation_dimension(self, *weight):
        """The dimension of the irreducible representation with this highest
        weight (Weyl's formula)."""
        w = self._weight(weight)
        top = bottom = 1
        for r in self.positive_roots():
            top *= self._with_root(tuple(x + 1 for x in w), r)
            bottom *= self._with_root((1,) * self.rank, r)
        return top // bottom

    def _dominant(self, w):
        """(the mirror image of w without negative parts, 1 or -1)"""
        w, sign = list(w), 1
        while True:
            j = next((j for j, x in enumerate(w) if x < 0), None)
            if j is None:
                return tuple(w), sign
            c = w[j]
            for i in range(self.rank):
                w[i] -= c * self._cartan[j][i]
            sign = -sign

    def _dominant_weights(self, top):
        """{dominant weight: multiplicity} of a representation (Freudenthal)."""
        roots = [(r, self._as_weight(r)) for r in self.positive_roots()]
        # all dominant weights below the highest, with the difference in simple roots
        below, pending = {top: (0,) * self.rank}, [top]
        for w in pending:
            for r, step in roots:
                v = tuple(x - y for x, y in zip(w, step))
                if min(v) >= 0 and v not in below:
                    below[v] = tuple(x + y for x, y in zip(below[w], r))
                    pending.append(v)
        out = {top: 1}
        for w in sorted(below, key=lambda w: sum(below[w])):
            if w == top:
                continue
            total = 0
            for r, step in roots:
                v = tuple(x + y for x, y in zip(w, step))
                while True:
                    m = out.get(self._dominant(v)[0], 0)
                    if not m:
                        break
                    total += m * self._with_root(v, r)
                    v = tuple(x + y for x, y in zip(v, step))
            # |top + rho|**2 - |w + rho|**2 = (top + w + 2 rho, top - w)
            size = self._with_root(tuple(x + y + 2 for x, y in zip(top, w)), below[w])
            out[w] = 2 * total // size
        return out

    def _orbit(self, w):
        found = {w}
        pending = [w]
        for v in pending:
            for j in range(self.rank):
                if v[j]:
                    u = tuple(x - v[j] * a for x, a in zip(v, self._cartan[j]))
                    if u not in found:
                        found.add(u)
                        pending.append(u)
        return found

    def weights(self, *weight):
        """The weights of the irreducible representation with this highest
        weight: {weight: the dimension of its space}."""
        out = {}
        for w, m in self._dominant_weights(self._weight(weight)).items():
            for v in self._orbit(w):
                out[v] = m
        return dict(sorted(out.items(), reverse=True))

    def tensor_product(self, v, w):
        """The irreducible parts of the tensor product of two representations,
        {highest weight: how often} (the Brauer-Klimyk method)."""
        v, w = self._weight((v,)), self._weight((w,))
        if self.representation_dimension(v) > self.representation_dimension(w):
            v, w = w, v
        out = {}
        for u, m in self.weights(v).items():
            x, sign = self._dominant(tuple(a + b + 1 for a, b in zip(u, w)))
            if min(x) > 0:
                x = tuple(a - 1 for a in x)
                out[x] = out.get(x, 0) + sign * m
        return dict(sorted(((x, m) for x, m in out.items() if m), reverse=True))

    def dual_weight(self, *weight):
        """The highest weight of the dual representation, which has the opposite weights."""
        w = self._weight(weight)
        return self._dominant(tuple(-x for x in w))[0]

    def representation_type(self, *weight):
        """"real" if all matrices of the representation can be real for the compact group, "quaternionic" if they are 2 x 2 blocks
        of quaternions, or "complex" if it isn't even like its dual."""
        w = self._weight(weight)
        if self.dual_weight(w) != w:
            return "complex"
        odd = sum(2 * self._with_root(w, r) // self.length(r) for r in self.positive_roots())
        return "quaternionic" if odd % 2 else "real"

    def _casimir(self, w):
        """(w, w + 2 rho) as a fraction, where short roots have the squared length 2."""
        below = self._rows_of_inverse()
        total = _Q(0)
        for i, x in enumerate(w):
            for j in range(self.rank):
                # w is the sum of x_i * (row i of the inverse Cartan matrix), a sum of simple roots
                total = total + _Q(x * (w[j] + 2) * self._lengths[j], 2) * below[i][j]
        return total

    def _rows_of_inverse(self):
        if "inverse" not in self._cache:
            n = self.rank
            rows = [[_Q(x) for x in r] + [_Q(int(i == j)) for j in range(n)] for i, r in enumerate(self._cartan)]
            for i in range(n):
                k = next(k for k in range(i, n) if rows[k][i].p)
                rows[i], rows[k] = rows[k], rows[i]
                rows[i] = [x / rows[i][i] for x in rows[i]]
                for k in range(n):
                    if k != i and rows[k][i].p:
                        c = rows[k][i]
                        rows[k] = [x - c * y for x, y in zip(rows[k], rows[i])]
            self._cache["inverse"] = [r[n:] for r in rows]
        return self._cache["inverse"]

    def casimir(self, *weight):
        """The number that the Casimir operator is in this representation, a fraction. It is 1 for the Lie algebra itself, as for
        LieAlgebra.casimir. For A1 it is s(s + 1)/2 with the spin s."""
        from .rings import QQ, _simplify
        w = self._weight(weight)
        return QQ(_simplify(self._casimir(w) / self._casimir(self.adjoint_weight())))

    def dynkin_index(self, *weight):
        """The Dynkin index of a representation: how large the traces of products are, next to the smallest representation of A1,
        which has 1. Indices add up for sums of representations."""
        w = self._weight(weight)
        # with long roots of squared length 2
        c = self._casimir(w) * _Q(2, max(self._lengths)) * self.representation_dimension(w) / self.dimension()
        return int(c.p) if c.q == 1 else c.num()

    def character(self, weight, angles):
        """The trace of exp(i*(t1*h1 + t2*h2 + ...)) in a representation, where the angles are t1, t2, ... It is the sum of
        exp(i*(w1*t1 + w2*t2 + ...)) over its weights."""
        from ..core.functions import exp
        from ..core.num import I, Num
        angles = [Num(t) for t in angles]
        if len(angles) != self.rank:
            raise ValueError(f"{self.name} needs {self.rank} angles")
        return sum((m * exp(I * sum((x * t for x, t in zip(w, angles)), Num(0)))
                    for w, m in self.weights(weight).items()), Num(0))

    def adjoint_weight(self):
        """The highest root in terms of the fundamental weights."""
        return self._as_weight(self.highest_root())

    def fundamental_weights(self):
        """The fundamental weights as sums of simple roots: a Matrix with one in
        each row, the inverse of the Cartan matrix."""
        from ..core.matrix import inverse
        return inverse(self.cartan_matrix())

    def lie_algebra(self):
        """The Lie algebra with this root system."""
        from .lie_algebras import simple_lie_algebra
        return simple_lie_algebra(self.name)
