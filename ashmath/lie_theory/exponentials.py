"""Products of exponentials, and how an exponential changes."""

from ..abstract_algebra.lie_algebras import commutator, LieElement
from ..abstract_algebra.rings import QQ
from ..core.matrix import Matrix, _square
from ..core.precision import _whole_number
from ..linear_algebra.decompositions import expm
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.row_reduction import _guarded
from ..number_theory.sequences import bernfrac

__all__ = ["baker_campbell_hausdorff", "expm_derivative"]


def baker_campbell_hausdorff(x, y, order=6):
    """The z with e^x e^y = e^z, as a sum of brackets.

    Parameters
    ----------
    x, y : LieElement or Matrix
        Two elements of a Lie algebra, or two matrices.
    order : int, optional
        How many x and y a bracket in the sum can have.

    Returns
    -------
    LieElement or Matrix
        x + y + [x, y]/2 + [x, [x, y]]/12 + [y, [y, x]]/12 + ...

    Raises
    ------
    ValueError
        If order is below 1, or the elements don't belong together.
    TypeError
        If x and y are something else.

    See Also
    --------
    logm : ``logm(expm(X) @ expm(Y))`` is the sum of all terms.
    commutator : The bracket.

    Notes
    -----
    In a nilpotent Lie algebra all long brackets are 0, so there the sum ends and the answer is exact. For matrices it only gets
    better with a larger order if they are small: when the sum of their norms is below ln(2) it always does.

    Examples
    --------
    Position and momentum, where only the first bracket isn't 0:

    >>> p, q, z = heisenberg_algebra().basis()
    >>> baker_campbell_hausdorff(p, q)
    p + q + 1/2*z

    >>> X, Y = Matrix([[0, "0.1"], [0, 0]]), Matrix([[0, 0], ["0.1", 0]])
    >>> Z = baker_campbell_hausdorff(X, Y, order=12)
    >>> norm(Z - logm(expm(X) @ expm(Y))) < 1e-14
    True
    """
    order = _whole_number(order, "order")
    if order < 1:
        raise ValueError("order must be at least 1")
    if isinstance(x, LieElement) and isinstance(y, LieElement):
        if x.algebra is not y.algebra:
            raise ValueError("these are elements of different Lie algebras")
        return _terms(x, y, order, lambda p, q: QQ(p) / q)
    if isinstance(x, LieElement) or isinstance(y, LieElement):
        raise TypeError("this needs two elements of a Lie algebra, or two matrices")
    x, y = _matrix_of(x), _matrix_of(y)
    if _square(x, "baker_campbell_hausdorff") != _square(y, "baker_campbell_hausdorff"):
        raise ValueError("these matrices have different sizes")
    from ..core.num import Num
    return _guarded()(lambda: _terms(x, y, order, lambda p, q: Num(p) / q))()


def _terms(x, y, order, fraction):
    """The terms z_1, z_2, ... by Varadarajan's recursion:
    (n + 1) z_(n+1) = [x - y, z_n]/2 + the sum of B_2p/(2p)! [z_k1, [z_k2, ... [z_k2p, x + y]]] with k1 + ... + k2p = n"""
    z, both, minus = [None, x + y], x + y, x - y
    nested = [{0: both}]                               # nested[j][n]: j brackets around x + y, with k1 + ... + kj = n
    numbers, factorial = {}, 1
    for k in range(1, order + 1):
        factorial *= k
        if k % 2 == 0:
            p, q = bernfrac(k)
            numbers[k] = fraction(int(p), int(q) * factorial)
    for n in range(1, order):
        for j in range(1, n + 1):
            if len(nested) == j:
                nested.append({})
            total = None
            for k in range(1, n + 1):
                inside = nested[j - 1].get(n - k)
                if inside is not None:
                    part = commutator(z[k], inside)
                    total = part if total is None else total + part
            if total is not None:
                nested[j][n] = total
        new = commutator(minus, z[n]) * fraction(1, 2)
        for j, c in numbers.items():
            if j <= n and n in nested[j]:
                new = new + nested[j][n] * c
        z.append(new * fraction(1, n + 1))
    total = z[1]
    for part in z[2:]:
        total = total + part
    return total


@_guarded()
def expm_derivative(X, Y):
    """How fast e^X changes when X moves in the direction Y.

    Parameters
    ----------
    X, Y : Matrix or list
        Two square matrices of the same size.

    Returns
    -------
    Matrix
        The derivative of ``expm(X + t*Y)`` at t = 0.

    Raises
    ------
    ValueError
        If the matrices aren't square or have different sizes.

    See Also
    --------
    expm : The exponential.
    baker_campbell_hausdorff : Products of exponentials.

    Notes
    -----
    If X and Y commute it is ``expm(X) @ Y``. If not, it is e^X (Y - [X, Y]/2 + [X, [X, Y]]/6 - ...).

    Examples
    --------
    >>> expm_derivative([[0, 1], [0, 0]], [[0, 0], [6, 0]])
    Matrix([[3, 1],
            [6, 3]])
    """
    X, Y = _matrix_of(X), _matrix_of(Y)
    n = _square(X, "expm_derivative")
    if _square(Y, "expm_derivative") != n:
        raise ValueError("these matrices have different sizes")
    zero = [0] * n
    E = expm(Matrix([list(a) + list(b) for a, b in zip(X.entries, Y.entries)] + [zero + list(a) for a in X.entries]))
    return Matrix([row[n:] for row in E.entries[:n]])
