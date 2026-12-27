"""The classical groups of matrices: what is in them, random elements, their Lie algebras and averages."""

import re
from itertools import product

from ..abstract_algebra.lie_algebras import _flat, _kernel, gl, LieAlgebra, LieElement, sl, so, sp, su
from ..abstract_algebra.root_systems import RootSystem
from ..core.functions import cos, exp, pi, sin, sqrt
from ..core.matrix import det, inverse, Matrix
from ..core.num import I, Num
from ..core.vector import Vector
from ..linear_algebra.decompositions import expm
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.matrix_functions import logm
from ..linear_algebra.row_reduction import _guarded, _null_basis, _round_all
from ..linear_algebra.schur import schur
from ..statistics.samples import normal_sample
from .splitting import _phased_qr

__all__ = ["MatrixGroup"]

_KNOWN = ("GL(3), GL(3,C), SL(3), SL(3,C), O(3), SO(3), O(3,C), SO(3,C), O(1,3), SO(1,3), SO+(1,3), U(3), SU(3), "
          "U(2,1), SU(2,1), Sp(4), Sp(4,C), USp(4), E(3) and SE(3)")


def _symplectic(n):
    m = n // 2
    return Matrix([[(j == i + m) - (i == j + m) for j in range(n)] for i in range(n)])


def _size(A):
    return max([Num(0)] + [abs(c) for row in A.entries for c in row])


def _is_real(A):
    return all(c.is_real() for row in A.entries for c in row)


def _outer(v, w):
    return Matrix([[a * b for b in w] for a in v])


def _with_corner(A, column):
    """[[A, column], [0, 1]]"""
    n = A.shape[0]
    return Matrix([list(row) + [c] for row, c in zip(A.entries, column)] + [[0] * n + [1]])


class MatrixGroup:
    """A group of matrices, like the rotations SO(3) or the unitary matrices U(2).

    Parameters
    ----------
    name : str
        The group, with the size of its matrices:

        - "GL(3)", "SL(3)": all matrices with an inverse, and those with determinant 1
        - "O(3)", "SO(3)": rotations with and without reflections
        - "U(3)", "SU(3)": unitary matrices, and those with determinant 1
        - "Sp(4)", "USp(4)": real symplectic matrices, and the unitary ones among the complex ones
        - "O(1,3)", "SO(1,3)", "SO+(1,3)": Lorentz transformations, those with determinant 1, and those that also keep the direction
          of time. Any other two numbers work too, and U(2,1) and SU(2,1) are like them.
        - "E(3)", "SE(3)": motions of space with and without reflections, as 4 x 4 matrices

        GL, SL, O, SO and Sp are real. For complex numbers write "SL(2,C)".

    Raises
    ------
    ValueError
        If there is no such group.

    See Also
    --------
    general_linear_group, special_linear_group : Matrices over a finite field.
    LieAlgebra : What is left of a group very close to 1.
    lorentz_from_sl2, rotation_from_su2 : Maps between such groups.
    polar_decomposition : Splits an element.

    Notes
    -----
    ``A in G`` checks a matrix, and .problem(A) says what is wrong with it. MatrixGroup.of_form makes the group that keeps your own
    form. .n is the size of the matrices, and .form is the matrix G of the form that the group keeps, or None.

    In Sp(n) and USp(n) the n is the size of the matrices, as for `sp`. Some books write half of it.

    Examples
    --------
    >>> G = MatrixGroup("SU(2)")
    >>> Matrix([[0, I], [I, 0]]) in G
    True
    >>> G.dimension, G.is_compact(), G.fundamental_group()
    (3, True, '0')

    Rotations can turn into each other in one piece. Lorentz transformations are in four:

    >>> MatrixGroup("SO(3)").pieces, MatrixGroup("O(1,3)").pieces
    (1, 4)

    The average of a function over all matrices of the group:

    >>> G.average(lambda A: A.trace()**4)
    Num('2')
    """

    def __init__(self, name):
        text = re.sub(r"\s", "", str(name))
        found = re.fullmatch(r"(GL|SL|SO\+|SO|O|SU|USp|U|Sp|SE|E)\((\d+)(?:,(\d+|R|C))?\)", text)
        wrong = ValueError(f"there is no matrix group {name!r}. There are {_KNOWN}, with other numbers too")
        if not found:
            raise wrong
        kind, n, more = found.group(1), int(found.group(2)), found.group(3)
        p, q = n, 0
        if more and more.isdigit():
            if kind not in ("O", "SO", "SO+", "U", "SU"):
                raise wrong
            q = int(more)
            if not p:
                p, q = q, 0
        elif more and kind in ("U", "SU", "USp", "E", "SE", "SO+"):
            raise wrong
        if p + q < 1 or kind in ("Sp", "USp") and n % 2:
            raise wrong
        if kind == "SO+" and not q:
            kind = "SO"
        self._kind, self._p, self._q = kind, p, q
        self.is_complex = more == "C"
        self._complex_entries = self.is_complex or kind in ("U", "SU", "USp")
        self._size = p + q                                       # without the extra row of E(n)
        self.n = self._size + (kind in ("E", "SE"))
        self._conjugate = kind in ("U", "SU")
        self._special = kind in ("SL", "SO", "SO+", "SU", "SE")
        if kind in ("GL", "SL"):
            self.form = None
        elif kind in ("Sp", "USp"):
            self.form = _symplectic(n)
        else:
            self.form = Matrix.diagonal([1] * p + [-1] * q)
        self.name = f"{kind}({p}{f',{q}' if q else ',C' if self.is_complex else ''})"
        self._cache = {}

    @classmethod
    def of_form(cls, form, complex=False, conjugate=False, special=False, name=None):
        """The group of all matrices A with ``A.T @ form @ A`` = form.

        With complex=True their entries can be complex. With conjugate=True they are complex too, and the rule is
        ``A.H @ form @ A`` = form. With special=True the determinant must be 1."""
        form = _matrix_of(form)
        if not form.is_square():
            raise ValueError("a form needs a square matrix")
        self = object.__new__(cls)
        self._kind, self._p, self._q = "form", form.shape[0], 0
        self.is_complex = bool(complex) and not conjugate
        self._complex_entries = bool(complex or conjugate)
        self._size = self.n = form.shape[0]
        self._conjugate, self._special, self.form = bool(conjugate), bool(special), form
        self.name = str(name) if name else f"group of a form in dimension {self.n}"
        self._cache = {}
        return self

    def __repr__(self):
        return f"MatrixGroup({self.name!r})" if self._kind != "form" else f"<{self.name}>"

    def __eq__(self, other):
        if not isinstance(other, MatrixGroup):
            return NotImplemented
        if "form" in (self._kind, other._kind):
            return self._kind == other._kind and self.form == other.form and all(
                getattr(self, a) == getattr(other, a) for a in ("_complex_entries", "_conjugate", "_special"))
        return self.name == other.name

    def __hash__(self):
        return hash((self._kind, self.n))

    # ---- what is in it ----

    def problem(self, A):
        """What keeps a matrix out of the group, as text, or None if it is in the group."""
        A = _matrix_of(A)
        n = self.n
        if A.shape != (n, n):
            return f"it isn't {n} x {n}"
        if not self._complex_entries and not _is_real(A):
            return "it isn't real"
        size = max(_size(A), Num(1))
        tiny = Num(10) ** (8 - Num.precision)
        if self._kind in ("E", "SE"):
            if _size(Matrix([A.entries[-1]]) - Matrix([[0] * (n - 1) + [1]])) > tiny:
                return "its last row isn't 0, ..., 0, 1"
            A = Matrix([row[:-1] for row in A.entries[:-1]])
        if self.form is None and not A.is_invertible():
            return "it has no inverse"
        if self.form is not None:
            G = self.form
            allowed = tiny * size ** 2 * max(_size(G), Num(1)) * n
            if _size((A.H if self._conjugate else A.T) @ G @ A - G) > allowed:
                return "it doesn't keep the form: A.{} @ G @ A isn't G".format("H" if self._conjugate else "T")
            if self._kind == "USp" and _size(A.H @ A - Matrix.identity(n)) > allowed:
                return "it isn't unitary"
        if self._special and abs(det(A) - 1) > tiny * n * size ** max(2, A.shape[0]):
            return "its determinant isn't 1"
        if self._kind == "SO+" and self.piece(A) != (1, 1):
            return "it isn't in the same piece as 1"
        return None

    def __contains__(self, A):
        try:
            return self.problem(A) is None
        except (TypeError, ValueError):
            return False

    def _check(self, A):
        A = _matrix_of(A)
        problem = self.problem(A)
        if problem:
            raise ValueError(f"this matrix is not in {self.name}: {problem}")
        return A

    # ---- facts ----

    def _split_ends(self):
        return self._kind in ("O", "SO", "SO+") and self._q > 0

    @property
    def dimension(self):
        """How many real numbers it takes to say which element you mean."""
        n, kind = self._size, self._kind
        if kind == "form":
            return len(self._algebra_matrices())
        size = {"GL": n * n, "SL": n * n - 1, "U": n * n, "SU": n * n - 1, "Sp": n * (n + 1) // 2, "USp": n * (n + 1) // 2,
                "E": n * (n + 1) // 2, "SE": n * (n + 1) // 2}.get(kind, n * (n - 1) // 2)
        return 2 * size if self.is_complex else size

    def _known(self):
        if self._kind == "form":
            raise ValueError("this is only known for groups with a name, like MatrixGroup('SO(3)')")

    @property
    def rank(self):
        """How many angles or sizes of an element can be changed freely while everything commutes: the dimension of a Cartan
        subgroup. For a complex group, count complex numbers."""
        self._known()
        n = self._size
        if self._kind in ("E", "SE"):
            raise ValueError("the rank is only known for groups without shifts")
        return {"GL": n, "U": n, "SL": n - 1, "SU": n - 1}.get(self._kind, n // 2)

    @property
    def pieces(self):
        """How many connected pieces it has. You can't get from one to another in small steps."""
        self._known()
        kind = self._kind
        if self._split_ends():
            return {"O": 4, "SO": 2, "SO+": 1}[kind]
        return 2 if kind in ("O", "E") or kind == "GL" and not self.is_complex else 1

    def piece(self, A):
        """Which piece a matrix is in, as a tuple of signs. They are all 1 for the piece with the identity.

        For O(p,q) they are the signs of the determinants of the first p x p and the last q x q block. For the Lorentz group O(1,3)
        that is whether it keeps the direction of time, and whether it keeps left and right."""
        self._known()
        A = _matrix_of(A)
        if self._split_ends():
            p = self._p
            blocks = [Matrix([row[:p] for row in A.entries[:p]]), Matrix([row[p:] for row in A.entries[p:]])]
            return tuple(1 if det(B).real > 0 else -1 for B in blocks)
        return (1 if det(A).real > 0 else -1,) if self.pieces == 2 else ()

    def is_connected(self):
        """Is it all in one piece?"""
        return self.pieces == 1

    def is_compact(self):
        """Are the entries of all its matrices below some bound?"""
        self._known()
        if self._kind == "SL" and self._size == 1:
            return True
        return self._kind in ("O", "SO", "U", "SU", "USp") and not self._q and (not self.is_complex or self._size == 1)

    def is_abelian(self):
        """Is A B = B A for all of its elements?"""
        self._known()
        n, kind = self._size, self._kind
        return n == 1 and kind != "E" or n == 2 and kind in ("SO", "SO+")

    def maximal_compact(self):
        """The name of its largest compact subgroup. All the holes of the group are in there, since the rest is flat."""
        self._known()
        kind, p, q = self._kind, self._p, self._q
        if kind in ("GL", "SL"):
            return ("" if kind == "GL" else "S") + ("U" if self.is_complex else "O") + f"({p})"
        if kind == "Sp":
            return f"USp({p})" if self.is_complex else f"U({p // 2})"
        if kind in ("E", "SE"):
            return ("O" if kind == "E" else "SO") + f"({p})"
        if not q:
            return f"{kind}({p})"
        if kind == "SO+":
            return f"SO({p}) x SO({q})"
        letter = kind[-1]
        return f"{letter}({p}) x {letter}({q})" if kind == letter else f"S({letter}({p}) x {letter}({q}))"

    def fundamental_group(self):
        """The loops in it that can't be pulled together to a point, as text: "0" if there are none, "C2" if doing one twice can be undone,
        or "ZZ" for every whole number."""
        self._known()
        kind, p, q = self._kind, self._p, self._q

        def rotations(n):
            return [] if n < 2 else ["ZZ"] if n == 2 else ["C2"]
        if kind in ("GL", "SL"):
            parts = rotations(p) if not self.is_complex else ["ZZ"] if kind == "GL" else []
        elif kind == "U":
            parts = ["ZZ"] * (2 if q else 1)
        elif kind == "SU":
            parts = ["ZZ"] if q else []
        elif kind == "Sp":
            parts = [] if self.is_complex else ["ZZ"]
        elif kind == "USp":
            parts = []
        else:
            parts = rotations(p) + rotations(q)
        return " x ".join(parts) or "0"

    def is_simply_connected(self):
        """Is it in one piece, and can every loop in it be pulled together to a point?"""
        return self.is_connected() and self.fundamental_group() == "0"

    def center(self):
        """The elements that commute with all others, as text: "1" for only the identity, "C2" for 1 and -1, "C3" for the
        multiples by cube roots of 1, "U(1)" for all e^(i t), and "GL(1)" or "GL(1,C)" for all numbers but 0. If the group is abelian, its own name."""
        kind, n = self._kind, self._size
        if self.is_abelian():
            return "1" if self.dimension == 0 and self.pieces == 1 else "C2" if self.dimension == 0 else self.name
        if kind in ("E", "SE"):
            return "1"
        if kind == "GL":
            return "GL(1,C)" if self.is_complex else "GL(1)"
        if kind == "U":
            return "U(1)"
        if kind == "SU" or kind == "SL" and self.is_complex:
            return f"C{n}"
        if kind in ("O", "Sp", "USp"):
            return "C2"
        even = n % 2 == 0 and (kind != "SO+" or self._p % 2 == 0)
        return "C2" if even else "1"

    def root_system(self):
        """The RootSystem of its Lie algebra with complex numbers. A ValueError if that isn't simple."""
        self._known()
        kind, n = self._kind, self._size
        if kind in ("SL", "SU") and n > 1:
            return RootSystem("A", n - 1)
        if kind in ("Sp", "USp"):
            return RootSystem("C", n // 2) if n > 2 else RootSystem("A1")
        if kind in ("O", "SO", "SO+") and n > 2 and n != 4:
            return RootSystem("A1") if n == 3 else RootSystem("B", n // 2) if n % 2 else RootSystem("D", n // 2)
        raise ValueError(f"the Lie algebra of {self.name} is not simple")

    # ---- the Lie algebra ----

    def _algebra_matrices(self):
        """A basis of the X with X^T G + G X = 0 (or X^H), and trace 0 if the determinant is 1."""
        if "matrices" in self._cache:
            return self._cache["matrices"]
        n, G = self._size, self.form
        units = [Num(1), I] if self._complex_entries else [Num(1)]
        places = [(i, j, u) for u in units for i in range(n) for j in range(n)]

        def matrix(i, j, u):
            return Matrix([[u if (r, c) == (i, j) else 0 for c in range(n)] for r in range(n)])

        def conditions(i, j, u):
            out, block = {}, 2 * n * n
            if G is not None:
                X = matrix(i, j, u)
                out.update(_flat((X.H if self._conjugate else X.T) @ G + G @ X))
            if self._kind == "USp":
                X = matrix(i, j, u)
                out.update({block + k: x for k, x in _flat(X.H + X).items()})
            if self._special and i == j:
                out[2 * block + (0 if u.is_real() else 1)] = 1
            return out
        kernel = _kernel([conditions(*place) for place in places], len(places))
        found = []
        for v in sorted(kernel, key=min):
            rows = [[Num(0)] * n for _ in range(n)]
            for k, c in v.items():
                i, j, u = places[k]
                rows[i][j] += u * (Num(c) if isinstance(c, int) else Num(c.p) / c.q)
            found.append(Matrix(rows))
        if self._kind in ("E", "SE"):
            found = [Matrix([list(row) + [0] for row in X.entries] + [[0] * (n + 1)]) for X in found]
            found += [Matrix([[int((i, j) == (k, n)) for j in range(n + 1)] for i in range(n + 1)]) for k in range(n)]
        self._cache["matrices"] = found
        return found

    def lie_algebra(self):
        """Its Lie algebra: the directions X in which you can leave 1, so that expm(t*X) is in the group for all t.

        It is a LieAlgebra over the real numbers, so a complex group has one that is twice as large."""
        if "algebra" not in self._cache:
            ready = {"GL": gl, "SL": sl, "SO": so, "O": so, "Sp": sp, "SU": su}.get(self._kind)
            if ready and not self.is_complex and not self._q and self._size > 1:
                L = ready(self._size)
            elif not self._algebra_matrices():
                L = LieAlgebra(0, {})
            else:
                L = LieAlgebra.from_matrices(self._algebra_matrices(), close=False)
            self._cache["algebra"] = L
        return self._cache["algebra"]

    def _basis(self):
        L = self.lie_algebra()
        return [L.matrix(x) for x in L.basis()]

    def _in_algebra(self, X):
        """Is this matrix in the Lie algebra, up to rounding?"""
        if X.shape != (self.n, self.n) or not self._complex_entries and not _is_real(X):
            return False
        tiny = max(_size(X), Num(1)) * Num(10) ** (8 - Num.precision) * self.n
        if self._kind in ("E", "SE"):
            if _size(Matrix([X.entries[-1]])) > tiny:
                return False
            X = Matrix([row[:-1] for row in X.entries[:-1]])
        G = self.form
        return (G is None or _size((X.H if self._conjugate else X.T) @ G + G @ X) <= tiny * max(_size(G), Num(1))) \
            and (self._kind != "USp" or _size(X.H + X) <= tiny) and (not self._special or abs(X.trace()) <= tiny)

    def coordinates(self, X):
        """A matrix from the Lie algebra as a Vector: how much of each basis element of .lie_algebra() is in it."""
        X = _matrix_of(X)
        if not self._in_algebra(X):
            raise ValueError(f"this matrix is not in the Lie algebra of {self.name}")
        return Vector(self._coordinates([X])[0])

    def _coordinates(self, matrices):
        def parts(X):
            return [c.real for row in X.entries for c in row] + [c.imag for row in X.entries for c in row]
        if "dual" not in self._cache:
            old = Num.precision
            Num.precision = max(old + 20, 70)
            try:
                rows = Matrix([parts(X) for X in self._basis()])
                self._cache["dual"] = Num.precision, inverse(rows @ rows.T) @ rows
            finally:
                Num.precision = old
        if self._cache["dual"][0] < Num.precision:
            del self._cache["dual"]
            return self._coordinates(matrices)
        dual = [[(k, c) for k, c in enumerate(row) if c] for row in self._cache["dual"][1].entries]
        out = []
        for X in matrices:
            x = parts(X)
            out.append([sum((c * x[k] for k, c in row), Num(0)) + 0 for row in dual])
        return out

    def adjoint(self, A):
        """The matrix of X -> A X A^-1 on the Lie algebra, in the basis of .lie_algebra(). It is what the group does to its own directions."""
        A = self._check(A)
        if not self.dimension:
            raise ValueError(f"the Lie algebra of {self.name} is 0")

        @_guarded()
        def work():
            back = inverse(A)
            return Matrix(self._coordinates([A @ X @ back for X in self._basis()])).T
        return work()

    def exp(self, X):
        """The element that you reach from 1 in the direction X, a matrix or an element of the Lie algebra. It is expm(X), after a check that X is
        in the Lie algebra."""
        X = X.matrix() if isinstance(X, LieElement) else _matrix_of(X)
        if not self._in_algebra(X):
            raise ValueError(f"this matrix is not in the Lie algebra of {self.name}")
        return expm(X)

    def log(self, A):
        """An X in the Lie algebra with expm(X) = A.

        In a compact group in one piece there always is one. In others there may be none, and then you get a ValueError."""
        A = self._check(A)

        @_guarded()
        def work():
            kind = self._kind
            if kind in ("E", "SE"):
                n = self._size
                R = Matrix([row[:-1] for row in A.entries[:-1]])
                if det(R).real < 0:
                    return None
                X = _rotation_log(R)
                # the shift of expm([[X, v], [0, 0]]) is (the integral of expm(s X) from 0 to 1) v
                both = expm(Matrix([list(r) + [int(i == j) for j in range(n)] for i, r in enumerate(X.entries)] + [[0] * 2 * n] * n))
                J = Matrix([row[n:] for row in both.entries[:n]])
                shift = [row[-1] for row in A.entries[:-1]]
                if not J.is_invertible():
                    return None
                v = inverse(J) @ Matrix([[c] for c in shift])
                return Matrix([list(r) + [v[i, 0]] for i, r in enumerate(X.entries)] + [[0] * (n + 1)])
            if kind != "form" and self.is_compact():
                if self._conjugate:
                    return _unitary_log(A, self._special)
                if kind == "USp":
                    return _quaternion_log(A)
                return _rotation_log(A) if det(A).real > 0 else None
            return logm(A)
        X = work()
        if X is not None and not self._complex_entries:
            tiny = max(_size(X), Num(1)) * Num(10) ** (5 - Num.precision)
            if all(abs(c.imag) <= tiny for row in X.entries for c in row):
                X = Matrix([[c.real for c in row] for row in X.entries])
        if X is None or not self._in_algebra(X):
            raise ValueError(f"found no logarithm of this matrix in the Lie algebra of {self.name}: "
                             "maybe there is none")
        return X

    # ---- elements ----

    def identity(self):
        """The matrix 1."""
        return Matrix.identity(self.n)

    def random(self, spread=1):
        """A random element. Use set_seed to get the same ones again.

        In a compact group every part of the group is equally likely (Haar measure). The others are endless, so that can't be. There you
        get entries that grow with spread, from any of the pieces."""
        spread = Num(spread)

        @_guarded()
        def work():
            n, kind = self._size, self._kind
            if kind in ("E", "SE"):
                R = _random_unitary(n, False, kind == "SE")
                return _with_corner(R, [spread * x for x in normal_sample(n)])
            if kind != "form" and self.is_compact() and kind != "SL":
                if kind == "USp":
                    return _random_quaternionic(n // 2)
                return _random_unitary(n, self._conjugate, self._special)
            if kind == "GL":
                return _gaussian(n, self.is_complex) * spread
            A = Matrix.identity(n)
            for _ in range(2):                          # one step can't reach every element
                X = Matrix.zeros(n)
                for B in self._basis():
                    X = X + B * (normal_sample(1)[0] * spread / 2)
                A = A @ expm(X)
            if kind != "form" and self.pieces > 1:
                flips = [1] * n
                if normal_sample(1)[0] > 0:
                    flips[0] = -1
                if self._split_ends() and (flips[0] < 0 if kind == "SO" else normal_sample(1)[0] > 0):
                    flips[-1] = -1
                A = A @ Matrix.diagonal(flips)
            return A
        return work()

    def nearest(self, A):
        """The element of O(n), SO(n), U(n) or USp(n) that is closest to a matrix, for example to repair rounding errors."""
        if self._kind not in ("O", "SO", "U", "USp") or not self.is_compact():
            raise ValueError("nearest works for O(n), SO(n), U(n) and USp(n)")
        A = _matrix_of(A)
        if A.shape != (self.n, self.n) or not self._complex_entries and not _is_real(A):
            raise ValueError(f"this needs a {'' if self._complex_entries else 'real '}{self.n} x {self.n} matrix")

        @_guarded()
        def work():
            B = A
            if self._kind == "USp":
                J = self.form
                B = (A + J.T @ A.conjugate() @ J) / 2
            if self._kind == "USp" and not B.is_invertible():
                raise ValueError("several elements are equally close to this matrix")
            U, _, V = _full_svd(B)
            if self._kind == "SO" and det(U @ V).real < 0:
                U = Matrix([list(row[:-1]) + [-row[-1]] for row in U.entries])
            return U @ V
        return work()

    def torus(self, *angles):
        """The element of a compact group that turns by these angles, one for each of its rank. Every element (of the piece with 1) is
        A T A^-1 for one of them."""
        if not self.is_compact():
            raise ValueError("torus works for compact groups")
        if len(angles) == 1 and isinstance(angles[0], (list, tuple)):
            angles = angles[0]
        angles = [Num(t) for t in angles]
        if len(angles) != self.rank:
            raise ValueError(f"{self.name} needs {self.rank} angles")
        return _guarded()(lambda: self._torus([(cos(t), sin(t)) for t in angles]))()

    def _torus(self, turns):
        n, kind = self._size, self._kind
        if kind in ("O", "SO"):
            return _turns(turns, n)
        values = [Num(c, s) for c, s in turns]
        if kind == "USp":
            values += [z.conjugate() for z in values]
        elif self._special:
            rest = Num(1)
            for z in values:
                rest *= z.conjugate()
            values.append(rest)
        return Matrix.diagonal(values)

    def average(self, f, precision=15):
        """The average of f(A) over a compact group, for an f that only depends on the kind of rotation: f(B A B^-1) = f(A). Traces,
        determinants and characteristic polynomials are like that.

        By Weyl's integration formula only the angles of torus() matter. Sums of products of entries come out exactly, and others to
        about ``precision`` digits."""
        if not self.is_compact():
            raise ValueError("only a compact group has averages")
        kind, n = self._kind, self._size

        @_guarded()
        def work():
            m = self.rank
            if kind in ("SU", "SL"):
                kinds = [(m, lambda z: _apart(z + [_product(z).conjugate()]), self._torus)]
            elif kind == "U":
                kinds = [(m, _apart, self._torus)]
            elif kind == "USp":
                kinds = [(m, _symplectic_weight, self._torus)]
            else:
                kinds = [(m, _odd_weight if n % 2 else _even_weight, self._torus)]
                if kind == "O" and n % 2:
                    kinds.append((m, _odd_weight, lambda turns: -self._torus(turns)))
                elif kind == "O":                       # the others have the eigenvalues 1 and -1, and n/2 - 1 angles
                    kinds.append((m - 1, _symplectic_weight, lambda turns: _turns(turns, n, flip=True)))
            return sum((_torus_average(f, *k, precision) for k in kinds), Num(0)) / len(kinds)
        return work()


# ---------------------------------------------------------------------------
# Random elements
# ---------------------------------------------------------------------------

def _gaussian(n, complex_entries):
    x = normal_sample(n * n * (2 if complex_entries else 1))
    if complex_entries:
        x = [Num(a, b) for a, b in zip(x[::2], x[1::2])]
    return Matrix([x[i * n:(i + 1) * n] for i in range(n)])


def _random_unitary(n, complex_entries, special):
    """With a positive diagonal in R there is only one Q R, so Q is as evenly spread as the matrix."""
    Q = _phased_qr(_gaussian(n, complex_entries))[0]
    if special:
        turn = det(Q).conjugate()
        Q = Matrix([[row[0] * turn] + list(row[1:]) for row in Q.entries])
    return Q


def _partner(v):
    """The vector that must stand m columns after v: minus j times it, if you read two complex numbers as a quaternion."""
    m = len(v) // 2
    return [-c.conjugate() for c in v[m:]] + [c.conjugate() for c in v[:m]]


def _quaternion_frame(vectors, start=()):
    """Unit vectors from these ones, each at right angles to those before it and to their partners."""
    found = [v for w in start for v in (w, _partner(w))]
    out = []
    for v in vectors:
        for _ in range(2):
            for w in found:
                c = sum((a.conjugate() * b for a, b in zip(w, v)), Num(0))
                v = [b - c * a for a, b in zip(w, v)]
        size = sqrt(sum((abs(c) ** 2 for c in v), Num(0)))
        if size < Num(10) ** (-Num.precision // 3):
            continue
        v = [c / size for c in v]
        out.append(v)
        found += [v, _partner(v)]
    return out


def _random_quaternionic(m):
    x = normal_sample(4 * m * m)
    columns = [[Num(x[4 * m * j + 2 * k], x[4 * m * j + 2 * k + 1]) for k in range(2 * m)] for j in range(m)]
    frame = _quaternion_frame(columns)
    return Matrix.from_columns(*[list(v) for v in frame], *[_partner(v) for v in frame])


def _full_svd(A):
    """U, the sizes and V^H of a square matrix, where U and V are unitary also if A has no inverse."""
    from ..operator_theory.finite_operators import _hermitian_eigen
    n = A.shape[0]
    pairs = [(sqrt(max(v, Num(0))), list(x)) for v, x in _hermitian_eigen(A.H @ A)]
    top = pairs[0][0]
    left = []
    images = [[c / s for c in A @ Vector(x)] for s, x in pairs if s > top * Num(10) ** (5 - Num.precision // 2)]
    for v in images + [[Num(int(i == j)) for j in range(n)] for i in range(n)]:
        for _ in range(2):
            for w in left:
                c = sum((a.conjugate() * b for a, b in zip(w, v)), Num(0))
                v = [b - c * a for a, b in zip(w, v)]
        size = sqrt(sum((abs(c) ** 2 for c in v), Num(0)))
        if size > Num("1e-9"):
            left.append([c / size for c in v])
    return Matrix.from_columns(*left[:n]), [s for s, _ in pairs], Matrix.from_columns(*[x for _, x in pairs]).H


# ---------------------------------------------------------------------------
# Logarithms. logm gives every eigenvalue -1 the logarithm i pi. In a real or
# symplectic group they come in pairs, and one of each pair needs -i pi.
# ---------------------------------------------------------------------------

def _minus_one(A):
    """An orthonormal basis of the v with A v = -v, for a unitary matrix, as lists."""
    tiny = Num(10) ** (25 - Num.precision)
    return [list(v) for v in _null_basis(A + Matrix.identity(A.shape[0]), tiny)]


def _rotation_log(R):
    n = R.shape[0]
    flipped = []
    for v in _minus_one(R):
        for _ in range(2):
            for w in flipped:
                c = sum((a * b for a, b in zip(w, v)), Num(0))
                v = [b - c * a for a, b in zip(w, v)]
        size = sqrt(sum((c * c for c in v), Num(0)))
        flipped.append([c / size for c in v])
    X, rest = Matrix.zeros(n), R
    for v in flipped:
        rest = rest + _outer(v, v) * 2
    for v, w in zip(flipped[::2], flipped[1::2]):
        X = X + (_outer(w, v) - _outer(v, w)) * pi()
    L = logm(rest)
    L = Matrix([[c.real for c in row] for row in L.entries])
    return X + (L - L.T) / 2


def _unitary_log(A, special):
    Q, T = schur(A)
    angles = []
    for i in range(A.shape[0]):
        z = T[i, i]
        angles.append(pi() if z.real < 0 and abs(z.imag) < Num(10) ** (25 - Num.precision) else _angle(z))
    if special:                                          # their sum must be 0 and not another multiple of 2 pi
        turns = int(round(sum(angles, Num(0)) / (2 * pi())))
        order = sorted(range(len(angles)), key=lambda i: angles[i], reverse=turns > 0)
        for i in order[:abs(turns)]:
            angles[i] -= 2 * pi() * (1 if turns > 0 else -1)
    X = Q @ Matrix.diagonal([I * t for t in angles]) @ Q.H
    X = (X - X.H) / 2
    return X - Matrix.identity(A.shape[0]) * (X.trace() / A.shape[0]) if special else X


def _angle(z):
    from ..core.functions import ln
    return ln(z).imag


def _quaternion_log(A):
    X, rest = Matrix.zeros(A.shape[0]), A
    for v in _quaternion_frame(_minus_one(A)):
        w = _partner(v)
        P, Q = (_outer(u, [c.conjugate() for c in u]) for u in (v, w))
        rest = rest + (P + Q) * 2
        X = X + (P - Q) * (I * pi())
    L = logm(rest)
    return X + (L - L.H) / 2


# ---------------------------------------------------------------------------
# Averages. The angles are taken from a grid, which gives the exact average of
# sums of waves as soon as it is fine enough. It starts at an odd place, so
# that waves that are too quick for the grid don't look like constants.
# ---------------------------------------------------------------------------

def _product(z):
    out = Num(1)
    for c in z:
        out *= c
    return out


def _factorial(n):
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


def _apart(z):
    """The product of |z_j - z_k|**2 for the eigenvalues z, over n!"""
    out = Num(1)
    for j in range(len(z)):
        for k in range(j):
            d = z[j] - z[k]
            out *= d.real ** 2 + d.imag ** 2
    return out / _factorial(len(z))


def _pairs(z):
    out = Num(1)
    for j in range(len(z)):
        for k in range(j):
            out *= (2 * z[j].real - 2 * z[k].real) ** 2
    return out / (2 ** len(z) * _factorial(len(z)))


def _symplectic_weight(z):
    return _pairs(z) * _product([4 * c.imag ** 2 for c in z])


def _odd_weight(z):
    return _pairs(z) * _product([2 - 2 * c.real for c in z])


def _even_weight(z):
    return _pairs(z) * 2


def _turns(turns, n, flip=False):
    """Rotations in the planes 1-2, 3-4, ..., and then 1, or 1 and -1 for flip."""
    rows = [[Num(int(i == j)) for j in range(n)] for i in range(n)]
    for k, (c, s) in enumerate(turns):
        rows[2 * k][2 * k:2 * k + 2] = [c, -s]
        rows[2 * k + 1][2 * k:2 * k + 2] = [s, c]
    if flip:
        rows[-1][-1] = Num(-1)
    return Matrix(rows)


def _torus_average(f, m, weight, element, precision):
    if m == 0:
        return Num(f(element([])))
    before, start = None, Num("0.7390851332151607")
    for count in (6, 9, 14, 21, 32, 48, 72, 108, 162, 243, 365, 547, 820):
        if count ** m > 200000:
            break
        lines = []
        for k in range(m):                              # each angle starts somewhere else
            step = exp(2 * pi() * I / count)
            z, line = exp(I * (start + count) * (k + 1)), []
            for _ in range(count):
                line.append(z)
                z *= step
            lines.append(line)
        total = Num(0)
        for z in product(*lines):
            w = weight(list(z))
            if w:
                total += w * f(element([(c.real, c.imag) for c in z]))
        total /= count ** m
        if before is not None:
            off = abs(total - before)
            size = max(abs(total), Num(1))
            if off <= size * Num(10) ** (15 - Num.precision):            # a sum of waves
                return Num(total.real if abs(total.real) > off else 0, total.imag if abs(total.imag) > off * 1000 else 0)
            if off <= size * Num(10) ** -precision:
                old, Num.precision = Num.precision, precision
                try:
                    return _round_all(total)
                finally:
                    Num.precision = old
        before = total
    raise ArithmeticError("this average didn't settle: is the function smooth?")
