"""Jacobian matrices that are mostly 0."""

from ..core.dual import _Dual, _split
from ..core.flows import _depends_on, _pull
from ..core.num import Num
from ..numerical_algebra.sparse import SparseMatrix
from .forwards import pushforward
from .shapes import _MoreDigits, _numbers_in, _slopes_at, _traced

__all__ = ["sparse_jacobian"]


def _groups(rows, count):
    """Puts the columns 0 to count - 1 in as few groups as it easily can, so that no two of a group meet in a row. rows has the columns of each row, as bits."""
    meets = [0] * count
    for row in rows:
        left = row
        while left:
            low = left & -left
            meets[low.bit_length() - 1] |= row
            left ^= low
    groups = []                                          # (its columns, all that they meet), as bits
    for j in sorted(range(count), key=lambda j: -bin(meets[j]).count("1")):
        for group in groups:
            if not group[1] >> j & 1:
                group[0] |= 1 << j
                group[1] |= meets[j]
                break
        else:
            groups.append([1 << j, meets[j]])
    return [group[0] for group in groups]


def sparse_jacobian(f, x):
    """All first derivatives of a function with many inputs and many answers, if each answer depends on only a few of the inputs.

    Parameters
    ----------
    f : function
        It gets x and returns a Vector or a list.
    x : Vector or list
        The input.

    Returns
    -------
    SparseMatrix
        The Jacobian matrix. Row i has the derivatives of answer i.

    Raises
    ------
    TypeError
        If f doesn't return numbers.

    See Also
    --------
    jacobian : As formulas, for few variables.
    pushforward, pullback : Products with the matrix.
    SparseMatrix.solve : Solves equations with it.

    Notes
    -----
    It runs f once and sees which answer comes from which inputs. Inputs that never meet in the same answer can move at the same time, so for a grid where every point only
    sees its neighbors, a few runs of f are enough for any number of points. If it takes fewer, it puts answers together instead and goes backwards.

    For the second derivatives of a function g, take the Jacobian of its gradient, as below.

    Examples
    --------
    >>> f = lambda v: [v[i]**2 - v[i - 1] if i else v[0]**2 for i in range(len(v))]
    >>> J = sparse_jacobian(f, Vector(list(range(1000))))
    >>> J
    <1000x1000 sparse matrix with 1998 numbers that aren't 0>
    >>> J[7, 6], J[7, 7]
    (-1, 14)

    The Hessian matrix:

    >>> g = lambda v: sum(v[i]*v[i + 1]**2 for i in range(3))
    >>> sparse_jacobian(lambda v: reverse_gradient(g, v), Vector(1, 2, 3, 4)).to_matrix()
    Matrix([[0, 4, 0, 0],
            [4, 2, 6, 0],
            [0, 6, 4, 8],
            [0, 0, 8, 6]])
    """
    values = _numbers_in(x)
    if not values:
        raise ValueError("x needs at least one number")
    with _MoreDigits():
        moving, flows, tag = _traced(x)
        answers = _numbers_in(f(moving))
        if not answers:
            raise TypeError("the function must return a Vector or a list of numbers")
        slopes = [_split(v, tag)[1] for v in answers]
    masks, order = _depends_on(slopes)
    place = {flow.serial: j for j, flow in enumerate(flows)}
    order, n, m = [place[s] for s in order], len(answers), len(values)
    columns = [[order[k] for k in range(len(order)) if mask >> k & 1] for mask in masks]           # those of each row
    by_column = [0] * m
    for i, row in enumerate(columns):
        for j in row:
            by_column[j] |= 1 << i
    forwards = _groups([sum(1 << j for j in row) for row in columns], m)
    backwards = _groups(by_column, n)
    entries = {}
    if len(backwards) <= 3 * len(forwards) or any(isinstance(v, _Dual) for v in values):           # f needn't run again for these
        for group in backwards:
            rows = [i for i in range(n) if group >> i & 1]
            with _MoreDigits():
                found = _pull([(slopes[i], Num(1)) for i in rows])
            line = _slopes_at(flows, found, values)
            entries.update({(i, j): line[j] for i in rows for j in columns[i]})
    else:
        for group in forwards:
            change = _numbers_in(pushforward(lambda v: f(v), x, type(x)([Num(group >> j & 1) for j in range(m)]))[1])
            entries.update({(i, j): change[i] for i in range(n) for j in columns[i] if group >> j & 1})
    return SparseMatrix(entries, (n, m))
