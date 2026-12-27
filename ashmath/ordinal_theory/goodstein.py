"""Goodstein's sequences, which grow very large and still end at 0."""

from .ordinals import Ordinal

__all__ = ["goodstein_sequence", "goodstein_end"]

_DIGITS = 100_000


def _raised(n, base):
    """n in this base, with the base in the exponents too, where each `base` becomes base + 1."""
    total, exponent = 0, 0
    while n:
        n, digit = divmod(n, base)
        if digit:
            power = _raised(exponent, base)
            if power * len(str(base + 1)) > 4 * _DIGITS:
                raise ValueError("the next number is too large. A smaller count works")
            total += digit * (base + 1) ** power
        exponent += 1
    return total


def _start(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be a whole number, not {type(n).__name__}")
    if n < 0:
        raise ValueError("n must be 0 or more")
    return n


def goodstein_sequence(n, count=10, ordinals=False):
    """The Goodstein sequence that starts with n.

    Parameters
    ----------
    n : int
        The first number, 0 or more.
    count : int, optional
        How many numbers to give at most. There are fewer if it gets to 0 before.
    ordinals : bool, optional
        Give the ordinal of each number instead, which shows why the sequence ends.

    Returns
    -------
    list of int, or list of Ordinal
        The numbers.

    Raises
    ------
    ValueError
        If n is below 0, or a number is too large to write down.

    See Also
    --------
    goodstein_end : How long the whole sequence is.
    Ordinal.from_base : The ordinal of a number.
    Hydra : A game that ends for the same reason.

    Notes
    -----
    Write n in base 2, and the exponents too, such as 2**(2 + 1) + 2. Put 3 where there is a 2, and take 1 away. Write
    that in base 3 in the same way, put 4 where there is a 3, take 1 away, and so on.

    The numbers can get huge, but Goodstein's theorem says that they always get to 0. With omega in the place
    of the base they are ordinals that only go down, and that can't go on forever. The axioms of Peano aren't
    enough to prove it.

    Examples
    --------
    >>> goodstein_sequence(3)
    [3, 3, 3, 2, 1, 0]
    >>> goodstein_sequence(4, 8)
    [4, 26, 41, 60, 83, 109, 139, 173]
    >>> [str(a) for a in goodstein_sequence(4, 4, ordinals=True)]
    ['w^w', 'w^2*2 + w*2 + 2', 'w^2*2 + w*2 + 1', 'w^2*2 + w*2']
    """
    n, count = _start(n), _start(count)
    found = []
    for base in range(2, count + 2):
        found.append(Ordinal.from_base(n, base) if ordinals else n)
        if not n or len(found) == count:
            break
        n = _raised(n, base) - 1
    return found


def goodstein_end(n):
    """The first base that the Goodstein sequence of n doesn't need.

    Parameters
    ----------
    n : int
        The first number of the sequence, 0 or more.

    Returns
    -------
    int or LargeNumber
        The base. The whole sequence, with the 0 at its end, has 2 numbers less than this.

    Raises
    ------
    ValueError
        If n is below 0.

    See Also
    --------
    goodstein_sequence : The numbers themselves.
    fast_growing : What the answer is made of.

    Notes
    -----
    The first number is in base 2, the next one in base 3, and so on. If n is 2**a + 2**b + ... + 2**c with the
    largest first, the answer is f_A(f_B(...f_C(3))) in the fast-growing hierarchy. The levels A, B, ..., C are a, b, ...,
    c with omega in the place of 2. This is a theorem of Caicedo.

    Examples
    --------
    >>> [goodstein_end(n) - 2 for n in range(4)]        # how many numbers there are
    [1, 2, 4, 6]
    >>> goodstein_end(4)                                # 3 * 2**402653211
    LargeNumber('f_w(3)')
    >>> goodstein_end(8) > graham_number()
    False
    >>> goodstein_end(16) > graham_number()
    True
    """
    from ..large_numbers.functions import fast_growing
    n, value = _start(n), 3
    for k in range(n.bit_length()):
        if n >> k & 1:
            value = fast_growing(Ordinal.from_base(k, 2), value)
    return value
