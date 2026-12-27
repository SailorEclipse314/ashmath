"""Arrangements: lists of signs where neighbors hardly differ, circles with every word, pairs that stay together, and two old puzzles."""

from ..core.precision import _whole_number

__all__ = ["gray_code", "de_bruijn_sequence", "stable_matching", "josephus", "towers_of_hanoi"]


def _at_least(n, low, what):
    n = _whole_number(n, what)
    if n < low:
        raise ValueError(f"{what} must be {low} or more")
    return n


def gray_code(n, base=2):
    """All lists of n digits, each different from the last one in a single place, by 1.

    Parameters
    ----------
    n : int
        How many digits.
    base : int, optional
        How many different digits there are.

    Returns
    -------
    list of tuples
        All ``base**n`` lists. For an even base the last and the first one also differ in one place.

    Raises
    ------
    ValueError
        If n is negative or base below 2.

    See Also
    --------
    de_bruijn_sequence : Puts all of them into one circle.
    subsets : All subsets of a set.

    Examples
    --------
    >>> gray_code(2)
    [(0, 0), (0, 1), (1, 1), (1, 0)]
    >>> ["".join(map(str, c)) for c in gray_code(3)]
    ['000', '001', '011', '010', '110', '111', '101', '100']
    """
    n, base = _at_least(n, 0, "n"), _at_least(base, 2, "base")
    out = [()]
    for _ in range(n):                                 # each digit in front of the list, forwards and backwards in turn
        out = [(d,) + c for d in range(base) for c in (out if d % 2 == 0 else reversed(out))]
    return out


def de_bruijn_sequence(signs, n):
    """The shortest circle of signs in which every word of length n comes exactly once.

    Parameters
    ----------
    signs : str or list
        The signs, such as "01".
    n : int
        The length of the words, 1 or more.

    Returns
    -------
    str or list
        As many signs as there are words, of the same kind as signs. The end goes on at the beginning.

    Raises
    ------
    ValueError
        If n is below 1, or a sign comes twice.

    See Also
    --------
    gray_code : All words in a list.

    Notes
    -----
    It is the first one in alphabetical order: the words that come before all their own rotations, one after the other.

    Examples
    --------
    >>> de_bruijn_sequence("01", 3)
    '00010111'

    A lock with four digits opens after at most 10003 keys, not 40000:

    >>> len(de_bruijn_sequence("0123456789", 4)) + 3
    10003
    """
    n, letters = _at_least(n, 1, "n"), list(signs)
    k = len(letters)
    if not k or len(set(letters)) != k:
        raise ValueError("the signs must be different, and at least one")
    out, word = [], [0]
    while word:                                        # Duval's way through all Lyndon words up to length n
        if n % len(word) == 0:
            out += word
        word = (word * (n // len(word) + 1))[:n]
        while word and word[-1] == k - 1:
            word.pop()
        if word:
            word[-1] += 1
    out = [letters[i] for i in out]
    return "".join(out) if isinstance(signs, str) else out


def stable_matching(first, second):
    """Pairs such that no two would both rather have each other (Gale and Shapley).

    Parameters
    ----------
    first : dict
        For each one of the first group, a list of those in the second group, the favorite first.
    second : dict
        The same the other way around.

    Returns
    -------
    dict
        The partner of each one in the first group. Those left out aren't in it.

    Raises
    ------
    ValueError
        If somebody lists a name that isn't in the other group, or a name twice.

    See Also
    --------
    Graph.maximum_matching : As many pairs as possible, without favorites.

    Notes
    -----
    Of all stable ways, this is the best one for everyone in the first group, and the worst one for the second. Whoever isn't in a list is
    not acceptable, so some may stay alone.

    Examples
    --------
    >>> stable_matching({"Ann": ["Xi", "Yan"], "Bo": ["Xi", "Yan"]}, {"Xi": ["Bo", "Ann"], "Yan": ["Ann", "Bo"]})
    {'Ann': 'Yan', 'Bo': 'Xi'}
    """
    first, second = ({a: list(b) for a, b in d.items()} for d in (first, second))
    for some, other in ((first, second), (second, first)):
        for name, wishes in some.items():
            if len(set(wishes)) != len(wishes):
                raise ValueError(f"{name} lists a name twice")
            for wish in wishes:
                if wish not in other:
                    raise ValueError(f"{name} lists {wish}, who isn't in the other group")
    place = {b: {a: i for i, a in enumerate(wishes)} for b, wishes in second.items()}
    asked, partner, free = dict.fromkeys(first, 0), {}, list(reversed(first))
    while free:
        a = free.pop()
        while asked[a] < len(first[a]):
            b = first[a][asked[a]]
            asked[a] += 1
            if a not in place[b]:
                continue
            old = partner.get(b)
            if old is None or place[b][a] < place[b][old]:
                partner[b] = a
                if old is not None:
                    free.append(old)
                break
    found = {a: b for b, a in partner.items()}
    return {a: found[a] for a in first if a in found}


def josephus(n, step=2):
    """Who is left if n people stand in a circle and every step-th one has to leave.

    Parameters
    ----------
    n : int
        How many people, numbered from 1.
    step : int, optional
        2 for every second one.

    Returns
    -------
    int
        The number of the last one.

    Raises
    ------
    ValueError
        If n or step is below 1.

    See Also
    --------
    Recurrence : The rule behind it: a(n) = (a(n - 1) + step) modulo n, counted from 0.

    Examples
    --------
    >>> josephus(41, 3)
    31
    >>> josephus(10**100) == 2*(10**100 - 2**332) + 1
    True
    """
    n, step = _at_least(n, 1, "n"), _at_least(step, 1, "step")
    if step == 1:
        return n
    if step == 2:
        return 2 * (n - (1 << (n.bit_length() - 1))) + 1
    place, m = 0, 1                                    # the last one in a circle of m, counted from 0
    while m < n:
        if place + step < m:                           # many steps at once, as long as it doesn't go around
            jump = min((m - place - 1) // (step - 1), n - m)
            if jump > 0:
                place, m = place + jump * step, m + jump
                place %= m
                continue
        m += 1
        place = (place + step) % m
    return place + 1


def towers_of_hanoi(disks, start="A", goal="C", spare="B"):
    """The shortest way to move a tower to another peg, one disk at a time and never a larger one on a smaller one.

    Parameters
    ----------
    disks : int
        How many disks there are. The smallest has the number 1.
    start, goal, spare : str, optional
        The names of the pegs.

    Returns
    -------
    list of (int, str, str)
        The ``2**disks - 1`` moves: which disk, from where, to where.

    Raises
    ------
    ValueError
        If the number is negative, or two pegs have the same name.

    See Also
    --------
    solve_recurrence : Why it is ``2**n - 1``.

    Examples
    --------
    >>> towers_of_hanoi(2)
    [(1, 'A', 'B'), (2, 'A', 'C'), (1, 'B', 'C')]
    """
    disks = _at_least(disks, 0, "disks")
    if len({start, goal, spare}) < 3:
        raise ValueError("the pegs need three different names")
    out = []

    def move(n, a, b, c):
        if n:
            move(n - 1, a, c, b)
            out.append((n, a, b))
            move(n - 1, c, b, a)
    move(disks, start, goal, spare)
    return out
