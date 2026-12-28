"""Floors of dominoes, boxes piled up in a corner, and matrices with alternating signs."""

from ..core.precision import _whole_number
from ..number_theory.arithmetic_functions import divisor_sigma

__all__ = ["domino_tilings", "plane_partitions", "alternating_sign_matrices"]

_MOST_STATES = 2_000_000


def _count(n, what="n"):
    n = _whole_number(n, what)
    if n < 0:
        raise ValueError(f"{what} can't be negative")
    return n


def domino_tilings(rows, columns=None):
    """In how many ways can a floor be covered with dominoes?

    Parameters
    ----------
    rows : int or list of tuple
        The height of a rectangle, or the squares of any other floor as pairs (row, column).
    columns : int, optional
        The width of the rectangle.

    Returns
    -------
    int
        The number of ways, where each domino covers two squares that have a side in common.

    Raises
    ------
    ValueError
        If a side is negative, or if the floor is too wide in both directions, which begins at about 20 squares.

    See Also
    --------
    plane_partitions : They are tilings with three kinds of rhombs.
    Graph.maximum_matching : One way to cover as much as possible.

    Notes
    -----
    It goes through the floor square by square and remembers which squares of the next row are already covered.

    Examples
    --------
    A chessboard, then one without two opposite corners:

    >>> domino_tilings(8, 8)
    12988816
    >>> squares = [(i, j) for i in range(8) for j in range(8) if (i, j) not in [(0, 0), (7, 7)]]
    >>> domino_tilings(squares)
    0
    >>> [domino_tilings(2, n) for n in range(8)]
    [1, 1, 2, 3, 5, 8, 13, 21]
    """
    if columns is None:
        squares = {tuple(_whole_number(x, "a square") for x in s) for s in rows}
        if any(len(s) != 2 for s in squares):
            raise ValueError("a square is a pair (row, column)")
    else:
        m, n = _count(rows, "the number of rows"), _count(columns, "the number of columns")
        squares = {(i, j) for i in range(m) for j in range(n)}
    if not squares:
        return 1
    if len(squares) % 2 or 2 * sum((i + j) % 2 for i, j in squares) != len(squares):
        return 0                                            # each domino covers a black square and a white one
    top, left = min(i for i, _ in squares), min(j for _, j in squares)
    height, width = max(i for i, _ in squares) - top + 1, max(j for _, j in squares) - left + 1
    if width > height:
        squares, height, width = {(j - left, i - top) for i, j in squares}, width, height
    else:
        squares = {(i - top, j - left) for i, j in squares}
    # bit j of a state: a domino from the row above, or from the left, covers the next square in column j
    states = {0: 1}
    for i in range(height):
        for j in range(width):
            new, bit, here = {}, 1 << j, (i, j) in squares
            down, right = (i + 1, j) in squares, (i, j + 1) in squares
            for state, count in states.items():
                if state & bit or not here:
                    after = [state & ~bit]
                else:
                    after = [state | bit] if down else []
                    if right and not state & bit << 1:
                        after.append(state | bit << 1)
                for s in after:
                    new[s] = new.get(s, 0) + count
            states = new
            if len(states) > _MOST_STATES:
                raise ValueError("this floor is too wide in both directions")
    return states.get(0, 0)


def plane_partitions(n, *box):
    """Plane partitions: ways to pile up n boxes in a corner, or to fill a room.

    Parameters
    ----------
    n : int
        The number of boxes. With three numbers a, b, c, all piles that fit into a room of this size, with any number of boxes.
    *box : int
        The numbers b and c.

    Returns
    -------
    int
        The number of piles. The numbers of boxes that lie on each other never go up when you go away from the corner.

    Raises
    ------
    ValueError
        If a number is negative, or if there are neither one nor three numbers.

    See Also
    --------
    partition : Piles against a wall, one box deep.
    nonintersecting_paths : Another way to see the piles in a room.

    Notes
    -----
    Percy MacMahon found both formulas. The piles in a room of a x b x c are also the ways to cover a hexagon with these sides with rhombs.

    Examples
    --------
    >>> [plane_partitions(n) for n in range(10)]
    [1, 1, 3, 6, 13, 24, 48, 86, 160, 282]
    >>> plane_partitions(2, 2, 2), plane_partitions(10, 10, 10)
    (20, 9265037718181937012241727284450000)
    """
    if len(box) not in (0, 2):
        raise ValueError("give the number of boxes, or the three sides of a room")
    n = _count(n)
    if box:
        b, c = _count(box[0], "a side"), _count(box[1], "a side")
        top = bottom = 1
        for i in range(1, n + 1):
            for j in range(1, b + 1):
                top *= i + j + c - 1
                bottom *= i + j - 1
        return top // bottom
    # the product of 1/(1 - x**k)**k: n*p(n) = s(1)*p(n - 1) + s(2)*p(n - 2) + ..., with the sums of squares of the divisors
    squares, out = [0] + [int(divisor_sigma(k, 2)) for k in range(1, n + 1)], [1]
    for m in range(1, n + 1):
        out.append(sum(squares[k] * out[m - k] for k in range(1, m + 1)) // m)
    return out[n]


def alternating_sign_matrices(n):
    """How many alternating sign matrices with n rows there are.

    Parameters
    ----------
    n : int
        The number of rows and columns.

    Returns
    -------
    int
        The number of matrices with the entries 0, 1 and -1 where each row and column has the sum 1, and the signs in it take turns.

    Raises
    ------
    ValueError
        If n is negative.

    See Also
    --------
    plane_partitions : They are as many as the most symmetric piles in a cube with sides 2n.
    square_ice_constant : The same matrices with weights are ice in two dimensions.

    Notes
    -----
    The formula, 1! 4! 7! ... (3n - 2)!/(n! (n + 1)! ... (2n - 1)!), was a famous conjecture until Doron Zeilberger proved it in 1995.

    Examples
    --------
    >>> [alternating_sign_matrices(n) for n in range(8)]
    [1, 1, 2, 7, 42, 429, 7436, 218348]
    """
    n = _count(n)
    out = 1
    for k in range(1, n):                                   # A(k + 1)/A(k) = (3k + 1)! k!/((2k)! (2k + 1)!)
        for x in range(2 * k + 2, 3 * k + 2):
            out *= x
        bottom = 1
        for x in range(k + 1, 2 * k + 1):
            bottom *= x
        out //= bottom
    return out
