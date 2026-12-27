"""Post's correspondence problem, a puzzle that no program can always solve."""

from ..automata_theory.words import _count, _letters

__all__ = ["post_correspondence"]


def post_correspondence(pairs, length=30):
    """Put dominoes in a row, so that the text on top is the same as the text at the bottom.

    Parameters
    ----------
    pairs : list of tuples
        The dominoes (top, bottom). Each one can be used as often as you want.
    length : int, optional
        How many dominoes to try at most.

    Returns
    -------
    list of int, or None
        The shortest solution, as places in the list of pairs, which count from 0. None means that there is none with so
        many dominoes. There may be a longer one.

    Raises
    ------
    ValueError
        If a domino doesn't have two sides, or there are more than a million cases.

    See Also
    --------
    TuringMachine.halts : If you could always solve this puzzle, you could also decide if a machine halts.

    Notes
    -----
    It only keeps what one side has more than the other, and looks at all cases with one domino, then with two, and so on.

    Examples
    --------
    >>> dominoes = [("a", "baa"), ("ab", "aa"), ("bba", "bb")]
    >>> found = post_correspondence(dominoes)
    >>> found
    [2, 1, 2, 0]
    >>> "".join(dominoes[k][0] for k in found) == "".join(dominoes[k][1] for k in found) == "bbaabbbaa"
    True
    """
    tiles = []
    for pair in pairs:
        if isinstance(pair, str) or len(pair) != 2:
            raise ValueError(f"{pair!r} must have two sides")
        tiles.append(tuple(map(_letters, pair)))
    _count(length, "length")
    now, seen = [((), True, None)], {((), True)}           # what is over, is it on top?, and how it came
    for _ in range(length):
        after = []
        for case in now:
            over, on_top, _ = case
            for k, (top, bottom) in enumerate(tiles):
                a, b = (over + top, bottom) if on_top else (top, over + bottom)
                n = min(len(a), len(b))
                if a[:n] != b[:n]:
                    continue
                new = (a[n:], True) if len(a) >= len(b) else (b[n:], False)
                if not new[0]:
                    found, before = [k], case
                    while before[2] is not None:
                        k, before = before[2]
                        found.append(k)
                    return found[::-1]
                if new not in seen:
                    seen.add(new)
                    after.append((*new, (k, case)))
                    if len(seen) > 1_000_000:
                        raise ValueError("there are more than a million cases. A smaller length works")
        now = after
    return None
