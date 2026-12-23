"""The rank of a tensor, and tensors as sums of simple ones."""

from itertools import combinations
from random import Random

from ..core.floats import Floats
from ..core.num import Num
from ..core.matrix import _from_float, _to_float, inverse, Matrix, solve
from ..core.vector import Vector
from ..linear_algebra.eigen import eigenvalues, eigenvectors, is_diagonalizable
from ..linear_algebra.orthogonality import gram_schmidt
from ..linear_algebra.row_reduction import _round_all, _rref_raw, rank
from .tensor import _as_tensor, _indices, einsum, Tensor, tensor_product

__all__ = ["multilinear_rank", "tucker", "TuckerDecomposition", "cp_decomposition", "CPDecomposition",
           "tensor_rank", "tensor_rank_bounds", "hyperdeterminant"]


def _checked(T):
    T = _as_tensor(T)
    if not T.rank:
        raise ValueError("this needs a tensor with at least one index")
    return T


def multilinear_rank(T):
    """For each index, the rank of the matrix T.unfold(that index): how many
    directions T really uses there. For a matrix both are its rank.

        multilinear_rank(tensor_product(u, v, w))      # (1, 1, 1)
    """
    T = _checked(T)
    return tuple(rank(T.unfold(i)) for i in range(T.rank))


# ---------------------------------------------------------------------------
# Tucker: a smaller core, turned by a matrix in each index
# ---------------------------------------------------------------------------

def _times(T, matrices):
    """T with index k multiplied by matrices[k]: the sum of M[i, a] * T[a, ...]."""
    old = [chr(97 + k) for k in range(T.rank)]
    new = [chr(65 + k) for k in range(T.rank)]
    spec = ",".join(["".join(old)] + [n + o for n, o in zip(new, old)]) + "->" + "".join(new)
    return einsum(spec, T, *matrices)


class TuckerDecomposition:
    """What tucker() returns: core, a Tensor, and factors, a Matrix for each index
    with columns of length 1 at right angles. tensor() multiplies them again, and
    error is how far that is from the tensor it was made for."""

    def __init__(self, core, factors, T):
        self.core, self.factors = core, factors
        self.error = _distance(self.tensor(), T)

    def tensor(self):
        return _times(self.core, self.factors)

    def __repr__(self):
        shape = " x ".join(map(str, self.core.shape))
        return f"<TuckerDecomposition: core {shape}, error {self.error:.3g}>" \
            if self.error else f"<TuckerDecomposition: core {shape}>"


def _size(T):
    return sum((abs(c) ** 2 for c in T._entries), Num(0)).sqrt()


def _distance(S, T):
    """The size of S - T, or 0 if it's only rounding."""
    off = _size(S - T)
    return Num(0) if off <= _size(T) * Num(10) ** (5 - Num.precision) else off


def tucker(T, ranks=None):
    """T as a smaller tensor, the core, with a matrix multiplied into each index. It is
    the singular value decomposition for tensors (HOSVD).

        D = tucker(T)
        D.core, D.factors                  # a Tensor, and a Matrix for each index
        D.tensor()                         # T again
        tucker(T, (2, 2, 1))               # only the largest parts, so not quite T
        D.error                            # how far it is from T

    The columns of each matrix have length 1 and are at right angles. Without ranks,
    the core has the shape multilinear_rank(T). With them, the answer is close to
    the best one of that shape, but not always the best.
    """
    T = _checked(T)
    if ranks is not None:
        ranks = tuple(ranks)
        if len(ranks) != T.rank or any(isinstance(r, bool) or not isinstance(r, int) or not 1 <= r <= n
                                       for r, n in zip(ranks, T.shape)):
            raise ValueError("give a rank for each index, from 1 to its size")
    if not any(T._entries):
        raise ValueError("this tensor is 0, so it has no core")
    old = Num.precision
    Num.precision = 2 * old + 30
    try:
        factors = []
        for i in range(T.rank):
            A = T.unfold(i)
            pairs = sorted(eigenvectors(A @ A.H), key=lambda p: -p[0].real)
            smallest = pairs[0][0].real * Num(10) ** (10 - 2 * old)
            columns = []
            for value, _, vectors in pairs:
                if value.real > smallest:
                    columns += gram_schmidt(vectors)
            columns = gram_schmidt(columns)
            factors.append(Matrix.from_columns(*columns[:ranks[i] if ranks else None]))
        core = _times(T, [U.H for U in factors])
    finally:
        Num.precision = old
    size = _size(core)
    core = Tensor._make(core.shape, _round_all(Vector(list(core._entries) + [size]))[:-1])
    return TuckerDecomposition(core, [_round_all(U) for U in factors], T)


# ---------------------------------------------------------------------------
# Sums of simple tensors. The vectors u, v, ... of all the terms are unknowns, and
# the sum of the terms must be T. Those equations are solved by steps like Newton's,
# held back at first (the method of Levenberg and Marquardt): with 16-digit floats
# from random starts, and then a few more steps with all digits.
#
# Terms can grow without end while their sum gets closer to T. Then T is a limit of
# tensors of this rank, but doesn't have it itself, so that counts as not found.
# ---------------------------------------------------------------------------

_STEPS = 400


def _conj(x):
    return x.conjugate()


def _sum_of_terms(factors, shape):
    """The entries of the sum, in order. factors[n][i][r] is part i of vector n in term r."""
    rows = [[1] * len(factors[0][0])]
    for F in factors:
        rows = [[a * b for a, b in zip(row, f)] for row in rows for f in F]
    return [sum(row) for row in rows]


def _slopes(factors, off, shape, indices, conj):
    """J^H * off, where J has the derivatives of the sum by each unknown."""
    r = len(factors[0][0])
    out = [[[0] * r for _ in range(n)] for n in shape]
    F = [[[_conj(c) for c in row] for row in f] for f in factors] if conj else factors
    order = len(shape)
    for index, e in zip(indices, off):
        if not e:
            continue
        rows = [F[n][i] for n, i in enumerate(index)]
        after = [None] * order                         # products of the later ones
        product = [e] * r
        for n in range(order - 1, -1, -1):
            after[n] = product
            product = [a * b for a, b in zip(product, rows[n])]
        before = [1] * r
        for n in range(order):
            row = out[n][index[n]]
            for k in range(r):
                row[k] = row[k] + before[k] * after[n][k]
            before = [a * b for a, b in zip(before, rows[n])]
    return [c for part in out for row in part for c in row]


def _normal(factors, shape, conj):
    """J^H * J."""
    order, r = len(shape), len(factors[0][0])
    F = [[[_conj(c) for c in row] for row in f] for f in factors] if conj else factors
    grams = [[[sum([a[p] * b[q] for a, b in zip(F[n], factors[n])]) for q in range(r)]
              for p in range(r)] for n in range(order)]

    def others(*left_out):
        out = [[1] * r for _ in range(r)]
        for n in range(order):
            if n not in left_out:
                out = [[a * b for a, b in zip(x, y)] for x, y in zip(out, grams[n])]
        return out
    blocks = {(n, m): others(n, m) for n in range(order) for m in range(n, order)}
    rows = []
    for n in range(order):
        for i in range(shape[n]):
            for p in range(r):
                row = []
                for m in range(order):
                    G = blocks[min(n, m), max(n, m)][p]
                    for j in range(shape[m]):
                        if n == m:
                            row += G if i == j else [0] * r
                        else:
                            left = F[m][j][p]
                            row += [g * left * b for g, b in zip(G, factors[n][i])]
                rows.append(row)
    return rows


def _moved(factors, step, shape):
    """factors minus step, a flat list."""
    r, out, at = len(factors[0][0]), [], 0
    for f in factors:
        part = []
        for row in f:
            part.append([a - b for a, b in zip(row, step[at:at + r])])
            at += r
        out.append(part)
    return out


def _square(values):
    return sum(abs(c) ** 2 for c in values)


def _search(goal, shape, r, random, conj):
    """(error**2, factors) with floats, from a random start. The entries of goal have size 1."""
    start = (lambda: complex(random.gauss(0, 1), random.gauss(0, 1))) if conj else (lambda: random.gauss(0, 1))
    factors = [[[start() * 0.7 for _ in range(r)] for _ in range(n)] for n in shape]
    indices = _indices(shape)
    off = [a - b for a, b in zip(_sum_of_terms(factors, shape), goal)]
    error, hold, checked = _square(off), 0.1, None
    for count in range(_STEPS):
        if error < 1e-26:
            break
        if count % 40 == 0:
            if checked is not None and error > 0.98 * checked:
                break                                  # it doesn't get any better
            checked = error
        A = _normal(factors, shape, conj)
        b = [[c] for c in _slopes(factors, off, shape, indices, conj)]
        for _ in range(12):
            held = [row[:i] + [row[i] + hold] + row[i + 1:] for i, row in enumerate(A)]
            try:
                step = [row[0] for row in Floats(held).solve(Floats(b)).rows()]
            except ZeroDivisionError:
                hold *= 10
                continue
            tried = _moved(factors, step, shape)
            off_there = [a - c for a, c in zip(_sum_of_terms(tried, shape), goal)]
            there = _square(off_there)
            if there < error:
                factors, off, error, hold = tried, off_there, there, max(hold / 5, 1e-13)
                break
            hold *= 4
        else:
            break
    return error, factors


def _polished(goal, factors, shape, conj):
    """The factors with all digits, or None if they don't lead to an exact answer."""
    old = Num.precision
    indices = _indices(shape)
    Num.precision = 2 * old + 20
    try:
        factors = [[[_from_float(c) for c in row] for row in f] for f in factors]
        error = None
        for _ in range(14):
            off = [a - b for a, b in zip(_sum_of_terms(factors, shape), goal)]
            now = _square(off).real
            if now <= Num(10) ** (-2 * old - 30):
                return factors
            if error is not None and now > error / 4:
                return None
            error = now
            A = _normal(factors, shape, conj)
            hold = min(now.sqrt(), Num(10) ** -10)
            A = [row[:i] + [row[i] + hold] + row[i + 1:] for i, row in enumerate(A)]
            step = solve(Matrix(A), Vector(_slopes(factors, off, shape, indices, conj)))
            factors = _moved(factors, list(step), shape)
        return None
    except ZeroDivisionError:
        return None
    finally:
        Num.precision = old


class CPDecomposition:
    """What cp_decomposition() returns. terms is a list with the vectors of each term,
    len() counts them, tensor() adds up their products, and error is how far that is
    from the tensor it was made for."""

    def __init__(self, terms, T):
        self.terms, self._shape = terms, T.shape
        self.error = _distance(self.tensor(), T)

    def tensor(self):
        out = Tensor.zeros(*self._shape)
        for vectors in self.terms:
            out = out + tensor_product(*vectors)
        return out

    def __len__(self):
        return len(self.terms)

    def __iter__(self):
        return iter(self.terms)

    def __repr__(self):
        terms = f"{len(self)} term{'' if len(self) == 1 else 's'}"
        return f"<CPDecomposition: {terms}{f', error {self.error:.3g}' if self.error else ''}>"


def _has_complex(T):
    return any(not c.is_real() for c in T._entries)


def _terms_from(factors, scale):
    """Lists of vectors, where the largest part of all but the first is 1."""
    out = []
    for k in range(len(factors[0][0])):
        vectors = [Vector([row[k] for row in f]) for f in factors]
        first = vectors[0] * scale
        for i, v in enumerate(vectors[1:], 1):
            top = max(v, key=abs)
            if not top:
                break
            vectors[i], first = v / top, first * top
        else:
            out.append((first, *vectors[1:]))
    return out


def _in_full(factors, scale, T):
    """The CPDecomposition with these factors, worked out with extra digits."""
    old = Num.precision
    Num.precision = old + 20
    try:
        terms = _terms_from(factors, scale)
    finally:
        Num.precision = old
    return CPDecomposition([tuple(_round_all(v) for v in term) for term in terms], T)


def _decomposed(T, r, conj, tries, approximate=False):
    """A CPDecomposition of T with r terms, or None."""
    old = Num.precision
    scale = max(abs(c) for c in T._entries)
    Num.precision = 2 * old + 20
    exact = [c / scale for c in T._entries]
    Num.precision = old
    goal = [_to_float(c) for c in exact]
    random, best = Random(r), None
    for _ in range(tries):
        error, factors = _search(goal, T.shape, r, random, conj)
        if best is None or error < best[0]:
            best = error, factors
        if error < 1e-16:
            better = _polished(exact, factors, T.shape, conj)
            if better:
                return _in_full(better, scale, T)
    if approximate:
        factors = [[[_from_float(c) for c in row] for row in f] for f in best[1]]
        return _in_full(factors, scale, T)
    return None


def cp_decomposition(T, terms=None, approximate=False, allow_complex=False, tries=10):
    """T as a sum of tensor products of vectors, with as few as possible or with this
    many terms. (CP is short for canonical polyadic.)

        D = cp_decomposition(T, 2)
        for u, v, w in D:                  # the vectors of each term
            ...
        D.tensor()                         # the sum of tensor_product(u, v, w), T again
        cp_decomposition(T, 1, approximate=True)      # the closest it finds
        D.error                            # how far it is from T

    An exact answer has all digits, an approximate one about 8. It is found from
    random starts, so a ValueError doesn't prove that there is none: more tries= can
    help. The vectors of a real tensor are real, unless you pass allow_complex=True,
    which sometimes needs fewer terms.
    """
    T = _checked(T)
    if terms is not None and (isinstance(terms, bool) or not isinstance(terms, int) or terms < 1):
        raise ValueError("the number of terms must be a whole number, 1 or more")
    if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
        raise ValueError("tries must be a whole number, 1 or more")
    if not any(T._entries):
        return CPDecomposition([], T)
    conj = allow_complex or _has_complex(T)
    if terms is not None:
        found = _decomposed(T, terms, conj, tries, approximate)
        if found is None:
            raise ValueError(f"no sum of {terms} term{'' if terms == 1 else 's'} was found for this "
                             f"tensor; approximate=True gives the closest one found")
        return found
    if approximate:
        raise ValueError("an approximation needs the number of terms")
    for r in range(_lower_bound(T, conj), _simple_upper_bound(T) + 1):
        found = _decomposed(T, r, conj, tries)
        if found:
            return found
    raise ValueError("no decomposition was found; more tries= can help")


# ---------------------------------------------------------------------------
# What is known about the rank for certain
# ---------------------------------------------------------------------------

def _simple_upper_bound(T):
    """The product of all but the largest of the multilinear ranks."""
    ranks = sorted(multilinear_rank(T))
    out = 1
    for r in ranks[:-1]:
        out *= r
    return out


def _lower_bound(T, conj):
    """A number of terms that T needs at least."""
    if not any(T._entries):
        return 0
    order = T.rank
    if order == 1:
        return 1
    # the rank of any matrix with the same entries
    best = max(rank(T.unfold(0, *rest)) for size in range(order - 1)
               for rest in combinations(range(1, order), size))
    if order != 3:
        return best if order == 2 else max(best, *multilinear_rank(T))
    return max(best, _bound_from_slices(_concise(T), conj))


def _concise(T):
    """The part of T with only as many slices in each index as it needs. The others
    are sums of these, so it has the same rank."""
    for i in range(T.rank):
        rows = [list(row) for row in T.unfold(i).T.entries]
        old = Num.precision
        Num.precision = old + 20
        try:
            keep = _rref_raw(rows)
        finally:
            Num.precision = old
        order = [i] + [k for k in range(T.rank) if k != i]
        turned = T.transpose(*order)
        turned = Tensor([turned[k] for k in keep])
        T = turned.transpose(*[order.index(k) for k in range(T.rank)])
    return T


def _bound_from_slices(T, conj):
    """If two indices need m directions, T is m by m matrices X1, X2, ... It has rank m
    only if one mix X of them has an inverse and all X**-1 * Xk have the same
    eigenvectors, which are real for real terms. Strassen: m + rank(A*B - B*A)/2
    terms are needed for A = X**-1 * Xj and B = X**-1 * Xk."""
    m = max(T.shape)
    places = [i for i in range(3) if T.shape[i] == m]
    if len(places) < 2 or m == 1:
        return m
    other = next(i for i in range(3) if i not in places[:2])
    slices = [Matrix(S) for S in T.transpose(other, *places[:2])]
    random = Random(1)
    for _ in range(5):
        X = slices[0] * 0
        for S in slices:
            X = X + S * random.randint(-99, 99)
        if rank(X) == m:
            break
    else:
        return m + 1
    return _commuting_bound(X, slices, m, conj)


def _commuting_bound(X, slices, m, conj):
    old = Num.precision
    Num.precision = old + 20
    try:
        up = inverse(X)
        maps = [up @ S for S in slices]
        size = max(abs(c) for A in maps for row in A.entries for c in row)
        most = 0
        for A, B in combinations(maps, 2):
            C = A @ B - B @ A
            if any(abs(c) > size ** 2 * Num(10) ** (8 - old) for row in C.entries for c in row):
                most = max(most, rank(C))
    finally:
        Num.precision = old
    if most:
        return m + max(1, (most + 1) // 2)
    maps = [_round_all(A) for A in maps]
    if not all(is_diagonalizable(A) for A in maps):
        return m + 1
    small = Num(10) ** (10 - old)
    if not conj and any(abs(v.imag) > small * (1 + abs(v)) for A in maps for v in eigenvalues(A)):
        return m + 1
    return m


def tensor_rank_bounds(T, allow_complex=False, tries=10):
    """(lower, upper): the rank of T is at least lower and at most upper. If they are
    equal, that is the rank. See tensor_rank."""
    T = _checked(T)
    conj = allow_complex or _has_complex(T)
    lower = _lower_bound(T, conj)
    upper = _simple_upper_bound(T) if lower else 0
    if T.rank <= 2 or lower == upper:
        return lower, lower
    if T.rank == 3:
        ranks = sorted(multilinear_rank(T))
        if lower == ranks[1] == ranks[2]:              # then the slices share eigenvectors
            return lower, lower
    for r in range(lower, upper):
        if _decomposed(T, r, conj, tries):
            return lower, r
    return lower, upper


def tensor_rank(T, allow_complex=False, tries=10):
    """The rank of a tensor: the least number of tensor products of vectors that add up
    to it. For a matrix it is the usual rank.

        tensor_rank(tensor_product(u, v, w))                   # 1
        tensor_rank(Tensor([[[1, 0], [0, -1]], [[0, 1], [1, 0]]]))        # 3
        tensor_rank(..., allow_complex=True)                   # 2, with complex vectors

    No quick way to find it is known, and for many tensors nobody knows the rank. If
    it isn't certain you get a ValueError with the closest bounds that were found,
    which tensor_rank_bounds(T) returns as numbers. For levi_civita(3) they are (4, 5).
    """
    lower, upper = tensor_rank_bounds(T, allow_complex, tries)
    if lower != upper:
        raise ValueError(f"the rank is from {lower} to {upper}, but which one isn't certain")
    return lower


def hyperdeterminant(T):
    """Cayley's hyperdeterminant of a 2 x 2 x 2 tensor. If it is positive the tensor has
    rank 2, and if it is negative rank 3, or 2 with complex vectors."""
    T = _checked(T)
    if T.shape != (2, 2, 2):
        raise ValueError(f"hyperdeterminant needs a 2 x 2 x 2 tensor, not {' x '.join(map(str, T.shape))}")
    a, b, c, d, e, f, g, h = T._entries
    return ((a * h) ** 2 + (b * g) ** 2 + (c * f) ** 2 + (d * e) ** 2
            - 2 * (a * h * (b * g + c * f + d * e) + b * g * (c * f + d * e) + c * f * d * e)
            + 4 * (a * d * f * g + b * c * e * h))
