"""Inner products, norms, projections and Gram-Schmidt."""

from ..core.num import Num
from ..core.functions import acos, sqrt
from ..core.vector import Vector
from ..core.matrix import Matrix
from .row_reduction import null_space, _as_matrix, _guarded, _tolerance, _vectors
from .subspaces import span, Subspace

__all__ = ["inner", "norm", "angle", "project", "gram_schmidt", "orthogonal_complement",
           "is_orthogonal_set", "is_orthonormal_set"]


def inner(u, v, G=None):
    """The inner product <u, v> = sum of conjugate(u_i) * v_i (for real
    vectors, the dot product). With a matrix G: conjugate(u) . (G v)."""
    u = u if isinstance(u, Vector) else Vector(u)
    v = v if isinstance(v, Vector) else Vector(v)
    if G is not None:
        v = _as_matrix(G) @ v
    if len(u) != len(v):
        raise ValueError("the vectors need the same number of parts")
    total = Num(0)
    for a, b in zip(u, v):
        total = total + a.conjugate() * b
    return total


def norm(x, kind=2):
    """The size of a vector (kind 1, 2 or 'inf') or a matrix (kind 'fro',
    1, 'inf' or 2, the largest singular value)."""
    from .decompositions import svd
    if isinstance(x, Matrix):
        if kind == "fro":
            return sqrt(sum((abs(c) ** 2 for r in x.entries for c in r), Num(0)))
        if kind == 1:
            return max(sum((abs(r[j]) for r in x.entries), Num(0)) for j in range(x.shape[1]))
        if kind in ("inf", float("inf")):
            return max(sum((abs(c) for c in r), Num(0)) for r in x.entries)
        if kind == 2:
            return max(svd(x)[1])
        raise ValueError("matrix norms: 'fro', 1, 2 or 'inf'")
    v = x if isinstance(x, Vector) else Vector(x)
    if kind == 1:
        return sum((abs(c) for c in v), Num(0))
    if kind in ("inf", float("inf")):
        return max(abs(c) for c in v)
    if kind == 2:
        return abs(v)
    if isinstance(kind, int) and kind > 0:
        return sum((abs(c) ** kind for c in v), Num(0)) ** (Num(1) / kind)
    raise ValueError("vector norms: 1, 2, 'inf' or another positive whole number")


@_guarded()
def angle(u, v):
    """The angle between two real vectors, in radians."""
    nu, nv = abs(Vector(u) if not isinstance(u, Vector) else u), abs(Vector(v) if not isinstance(v, Vector) else v)
    if not nu or not nv:
        raise ValueError("the zero vector has no direction")
    c = inner(u, v).real / (nu * nv)
    return acos(max(min(c, Num(1)), Num(-1)))


@_guarded()
def project(v, onto):
    """The orthogonal projection of v onto a vector or a subspace (or the
    span of a list of vectors)."""
    v = v if isinstance(v, Vector) else Vector(v)
    if isinstance(onto, Vector):
        size = inner(onto, onto)
        if not size:
            raise ValueError("can't project onto the zero vector")
        return onto * (inner(onto, v) / size)
    S = onto if isinstance(onto, Subspace) else span(*_vectors([onto]))
    total = Vector([0] * len(v))
    for q in gram_schmidt(S.basis):
        total = total + q * inner(q, v)
    return total


@_guarded()
def gram_schmidt(*vectors, normalize=True):
    """An orthonormal (or just orthogonal, with normalize=False) basis for
    the span of the vectors. Dependent vectors are dropped."""
    vs = _vectors(vectors)
    out = []
    scale = max([abs(v) for v in vs] + [Num(0)])
    for v in vs:
        w = v
        for _ in range(2):                    # twice, for accuracy
            for q in out:
                w = w - q * (inner(q, w) / (inner(q, q) if not normalize else 1))
        if abs(w) <= _tolerance(scale):
            continue
        out.append(w / abs(w) if normalize else w)
    return out


def orthogonal_complement(*vectors):
    """Everything perpendicular to the vectors (or a Subspace), as a Subspace."""
    if len(vectors) == 1 and isinstance(vectors[0], Subspace):
        S = vectors[0]
        vs, n = S.basis, S.n
    else:
        vs = _vectors(vectors)
        n = len(vs[0])
    if not vs:
        return Subspace([Vector([1 if i == j else 0 for i in range(n)]) for j in range(n)], n)
    M = Matrix([[c.conjugate() for c in v] for v in vs])
    return null_space(M)


def is_orthogonal_set(*vectors):
    """Are the vectors pairwise perpendicular?"""
    vs = _vectors(vectors)
    scale = max([abs(v) for v in vs] + [Num(1)]) ** 2
    return all(abs(inner(vs[i], vs[j])) <= _tolerance(scale)
               for i in range(len(vs)) for j in range(i + 1, len(vs)))


def is_orthonormal_set(*vectors):
    vs = _vectors(vectors)
    return is_orthogonal_set(vs) and all(abs(abs(v) - 1) <= _tolerance(Num(1)) for v in vs)
