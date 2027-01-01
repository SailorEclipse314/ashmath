"""Numbers for pairs and lists, so that a program can be a number too."""

from ..automata_theory.words import _count
from ..core.float_functions import isqrt

__all__ = ["cantor_pair", "cantor_unpair", "encode_list", "decode_list"]


def cantor_pair(a, b):
    """The number of the pair (a, b), so that each pair has its own number and each number a pair.

    Parameters
    ----------
    a, b : int
        Whole numbers of 0 or more.

    Returns
    -------
    int
        ``(a + b)*(a + b + 1)/2 + b``.

    Raises
    ------
    ValueError
        If a or b is below 0.

    See Also
    --------
    cantor_unpair : The other way around.
    encode_list : The same for lists of any length.

    Examples
    --------
    >>> [[cantor_pair(a, b) for b in range(4)] for a in range(3)]
    [[0, 2, 5, 9], [1, 4, 8, 13], [3, 7, 12, 18]]
    """
    total = _count(a, "a") + _count(b, "b")
    return total * (total + 1) // 2 + b


def cantor_unpair(n):
    """The pair (a, b) with this number.

    Parameters
    ----------
    n : int
        A whole number of 0 or more.

    Returns
    -------
    tuple of int
        The pair (a, b) with ``cantor_pair(a, b) == n``.

    Raises
    ------
    ValueError
        If n is below 0.

    See Also
    --------
    cantor_pair : The other way around.

    Examples
    --------
    >>> [cantor_unpair(n) for n in range(6)]
    [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    """
    total = (isqrt(8 * _count(n, "n") + 1) - 1) // 2
    b = n - total * (total + 1) // 2
    return total - b, b


def encode_list(numbers):
    """The number of a list of whole numbers, so that each list has its own number and each number a list.

    Parameters
    ----------
    numbers : iterable of int
        Whole numbers of 0 or more, as many as you want.

    Returns
    -------
    int
        For a, b, c, ... the sum ``2**a + 2**(a + b + 1) + 2**(a + b + c + 2) + ...``. The empty list is 0.

    Raises
    ------
    ValueError
        If a number is below 0.

    See Also
    --------
    decode_list : The other way around.
    cantor_pair : For pairs, with smaller numbers.
    RegisterMachine.number : The number of a program.

    Examples
    --------
    >>> encode_list([3, 0, 2])
    152
    >>> decode_list(152)
    [3, 0, 2]
    """
    total, place = 0, -1
    for x in numbers:
        place += _count(x, "each number") + 1
        total |= 1 << place
    return total


def decode_list(n):
    """The list with this number.

    Parameters
    ----------
    n : int
        A whole number of 0 or more.

    Returns
    -------
    list of int
        The list with ``encode_list(list) == n``.

    Raises
    ------
    ValueError
        If n is below 0.

    See Also
    --------
    encode_list : The other way around.

    Examples
    --------
    >>> [decode_list(n) for n in range(6)]
    [[], [0], [1], [0, 0], [2], [0, 1]]
    """
    parts = bin(_count(n, "n"))[2:][::-1].split("1")
    return [len(zeros) for zeros in parts[:-1]]
