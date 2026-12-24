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
    """The inner product of two vectors.

    Parameters
    ----------
    u, v : Vector
        The vectors, real or complex.
    G : Matrix, optional
        Gives another inner product, ``conjugate(u) . (G v)``.

    Returns
    -------
    Num
        The sum of conjugate(u_i) times v_i. For real vectors that is the dot product.

    Raises
    ------
    ValueError
        If the vectors don't have the same number of parts.

    See Also
    --------
    norm : The length of a vector.
    angle : The angle between two vectors.

    Examples
    --------
    >>> inner(Vector(1, 2), Vector(3, 4))
    Num('11')
    >>> inner(Vector(1, I), Vector(1, I))
    Num('2')
    >>> inner(Vector(1, 2), Vector(3, 4), Matrix([[2, 0], [0, 1]]))
    Num('14')
    """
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
    """The size of a vector or a matrix.

    Parameters
    ----------
    x : Vector or Matrix
        What to measure.
    kind : 1, 2, 'inf', 'fro' or int, optional
        Which norm. See the notes.

    Returns
    -------
    Num
        The norm.

    Raises
    ------
    ValueError
        If there is no such kind.

    See Also
    --------
    inner : norm(v) is the square root of inner(v, v).
    cond : Says how much a matrix can magnify errors.

    Notes
    -----
    For a vector, 2 is the usual length, 1 adds up the absolute values, and 'inf' is the largest
    absolute value. Another whole number p gives the p-norm.

    For a matrix, 2 is the largest singular value, 'fro' is the square root of the sum of squares, 1
    is the largest column sum and 'inf' the largest row sum, both of absolute values.

    Examples
    --------
    >>> norm(Vector(3, 4))
    Num('5')
    >>> norm(Vector(3, -4), 1)
    Num('7')
    >>> norm(Matrix([[1, -2], [3, 4]]), "inf")
    Num('7')
    """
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
    """The angle between two vectors, in radians.

    Parameters
    ----------
    u, v : Vector
        The vectors.

    Returns
    -------
    Num
        An angle from 0 to pi.

    Raises
    ------
    ValueError
        If one of them is the zero vector, or they have different numbers of parts.

    See Also
    --------
    inner : The inner product.

    Examples
    --------
    >>> angle(Vector(1, 0), Vector(1, 1))
    Num('0.78539816339744830961566084581987572104929234984378')
    >>> pi() / 4
    Num('0.78539816339744830961566084581987572104929234984378')
    """
    nu, nv = abs(Vector(u) if not isinstance(u, Vector) else u), abs(Vector(v) if not isinstance(v, Vector) else v)
    if not nu or not nv:
        raise ValueError("the zero vector has no direction")
    c = inner(u, v).real / (nu * nv)
    return acos(max(min(c, Num(1)), Num(-1)))


@_guarded()
def project(v, onto):
    """The orthogonal projection of a vector: the closest point of a line or subspace.

    Parameters
    ----------
    v : Vector
        The vector to project.
    onto : Vector, Subspace or list of Vector
        Where to project it: onto the line through a vector, a subspace, or the span of a list.

    Returns
    -------
    Vector
        The projection.

    Raises
    ------
    ValueError
        If onto is the zero vector.

    See Also
    --------
    orthogonal_complement : v minus its projection lies in there.
    least_squares : Finds the closest point of a column space.

    Examples
    --------
    >>> project(Vector(2, 3), Vector(1, 0))
    Vector(2, 0)
    >>> project(Vector(1, 2, 3), span(Vector(1, 0, 0), Vector(0, 1, 1)))
    Vector(1, 2.5, 2.5)
    """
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
    """Turn vectors into perpendicular ones with the same span.

    Parameters
    ----------
    *vectors : Vector
        The vectors, one by one or in a list.
    normalize : bool, optional
        If True, every vector is made 1 long.

    Returns
    -------
    list of Vector
        The perpendicular vectors. Vectors that are made of the ones before them are left out.

    See Also
    --------
    qr : The same idea for the columns of a matrix.
    is_orthonormal_set : Checks the answer.

    Examples
    --------
    >>> gram_schmidt(Vector(3, 4), Vector(1, 0))
    [Vector(0.6, 0.8), Vector(0.8, -0.6)]
    >>> gram_schmidt(Vector(1, 1), Vector(1, 0), normalize=False)
    [Vector(1, 1), Vector(0.5, -0.5)]
    """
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
    """Everything perpendicular to some vectors.

    Parameters
    ----------
    *vectors : Vector or Subspace
        The vectors, one by one or in a list, or a Subspace.

    Returns
    -------
    Subspace
        Every vector whose inner product with all of them is 0.

    See Also
    --------
    project : Splits a vector in a part in the subspace and a part in the complement.

    Examples
    --------
    >>> orthogonal_complement(Vector(1, 2, 3))
    <2-dimensional subspace of 3-space, spanned by Vector(-2, 1, 0), Vector(-3, 0, 1)>
    """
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
    """Whether vectors are all perpendicular to each other.

    Parameters
    ----------
    *vectors : Vector
        The vectors, one by one or in a list.

    Returns
    -------
    bool
        True if every pair has inner product 0.

    See Also
    --------
    is_orthonormal_set : Also needs them to be 1 long.

    Examples
    --------
    >>> is_orthogonal_set(Vector(1, 1), Vector(1, -1))
    True
    >>> is_orthogonal_set(Vector(1, 1), Vector(1, 0))
    False
    """
    vs = _vectors(vectors)
    scale = max([abs(v) for v in vs] + [Num(1)]) ** 2
    return all(abs(inner(vs[i], vs[j])) <= _tolerance(scale)
               for i in range(len(vs)) for j in range(i + 1, len(vs)))


def is_orthonormal_set(*vectors):
    """Whether vectors are all perpendicular to each other and 1 long.

    Parameters
    ----------
    *vectors : Vector
        The vectors, one by one or in a list.

    Returns
    -------
    bool
        True if they are.

    See Also
    --------
    is_orthogonal_set : Doesn't look at the length.
    gram_schmidt : Makes such vectors.

    Examples
    --------
    >>> is_orthonormal_set(Vector(1, 0), Vector(0, 1))
    True
    >>> is_orthonormal_set(Vector(1, 1), Vector(1, -1))
    False
    """
    vs = _vectors(vectors)
    return is_orthogonal_set(vs) and all(abs(abs(v) - 1) <= _tolerance(Num(1)) for v in vs)
