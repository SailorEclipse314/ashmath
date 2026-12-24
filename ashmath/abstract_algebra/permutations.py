"""Permutations: ways of moving the points 1, 2, 3, ..."""

from ..number_theory.arithmetic_functions import lcm

__all__ = ["Permutation"]


# ---------------------------------------------------------------------------
# Inside, points are counted from 0 and a permutation is the tuple of where
# they go, without the fixed points at the end. So (1 2) is the same
# permutation, whether it moves 2 points or is one of the group S_10.
# ---------------------------------------------------------------------------

def _trim(images):
    n = len(images)
    while n and images[n - 1] == n - 1:
        n -= 1
    return tuple(images[:n])


def _pad(images, n):
    return images if len(images) >= n else images + tuple(range(len(images), n))


def _compose(a, b):
    """First b, then a."""
    if len(a) > len(b):
        b = _pad(b, len(a))
    elif len(a) < len(b):
        a = _pad(a, len(b))
    return tuple([a[i] for i in b])


def _invert(a):
    out = [0] * len(a)
    for i, j in enumerate(a):
        out[j] = i
    return tuple(out)


class Permutation:
    """A permutation of the points 1, 2, 3, ...

    Parameters
    ----------
    *cycles : tuple of int, or list of int
        The cycles, like (1, 2, 3) for 1 to 2, 2 to 3 and 3 to 1. Or one list that says where 1,
        2, 3, ... go.

    Raises
    ------
    ValueError
        If a list doesn't have each of 1, 2, ..., n once, or a cycle has a point twice.
    TypeError
        If it is something else.

    See Also
    --------
    PermutationGroup : The group that some permutations make.
    robinson_schensted : The two tableaux of a permutation.

    Notes
    -----
    ``a(1)`` says where 1 goes. ``a * b`` does b first and then a, like functions do. Cycles that
    share points are multiplied, the right one first.

    Examples
    --------
    >>> a = Permutation((1, 2, 3))
    >>> b = Permutation((1, 2), (3, 4))
    >>> a(1)
    2
    >>> a * b
    (1 3 4)
    >>> a**-1
    (1 3 2)
    >>> a.order(), a.sign()
    (3, 1)
    >>> Permutation([2, 3, 1]) == a
    True
    """

    __slots__ = ("_images",)

    def __init__(self, *cycles):
        if len(cycles) == 1 and isinstance(cycles[0], Permutation):
            self._images = cycles[0]._images
            return
        if len(cycles) == 1 and isinstance(cycles[0], list):
            images = cycles[0]
            if any(isinstance(i, bool) or not isinstance(i, int) for i in images) \
                    or sorted(images) != list(range(1, len(images) + 1)):
                raise ValueError("a list must hold each of 1, 2, ..., n once: where they go")
            self._images = _trim([i - 1 for i in images])
            return
        total = ()
        for cycle in cycles:
            if not isinstance(cycle, (tuple, list)):
                raise TypeError("give cycles, like Permutation((1, 2), (3, 4))")
            if any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in cycle):
                raise ValueError("the points of a permutation are 1, 2, 3, ...")
            if len(set(cycle)) < len(cycle):
                raise ValueError(f"a cycle can't have a point twice: {tuple(cycle)}")
            images = list(range(max(cycle, default=0)))
            for i, j in zip(cycle, tuple(cycle[1:]) + tuple(cycle[:1])):
                images[i - 1] = j - 1
            total = _compose(total, tuple(images))
        self._images = _trim(total)

    @staticmethod
    def _of(images):
        p = object.__new__(Permutation)
        p._images = _trim(images)
        return p

    def __call__(self, point):
        """Where this point goes."""
        if isinstance(point, bool) or not isinstance(point, int) or point < 1:
            raise ValueError("the points of a permutation are 1, 2, 3, ...")
        return self._images[point - 1] + 1 if point <= len(self._images) else point

    def __mul__(self, other):
        if not isinstance(other, Permutation):
            return NotImplemented
        return Permutation._of(_compose(self._images, other._images))

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int):
            return NotImplemented
        out = list(range(len(self._images)))
        for cycle in self._cycles():
            for i, j in enumerate(cycle):
                out[j] = cycle[(i + n) % len(cycle)]
        return Permutation._of(out)

    def inverse(self):
        """The permutation that puts everything back."""
        return Permutation._of(_invert(self._images))

    def __eq__(self, other):
        return isinstance(other, Permutation) and self._images == other._images

    def __hash__(self):
        return hash(self._images)

    def _cycles(self):
        seen, out = set(), []
        for i, j in enumerate(self._images):
            if i in seen or i == j:
                continue
            cycle = [i]
            while j != i:
                cycle.append(j)
                j = self._images[j]
            seen.update(cycle)
            out.append(cycle)
        return out

    def cycles(self):
        """The cycles, without the points that stay where they are."""
        return [tuple(i + 1 for i in c) for c in self._cycles()]

    def cycle_type(self, n=None):
        """The lengths of the cycles, longest first. With n, fixed points of
        1, ..., n count as cycles of length 1."""
        lengths = sorted((len(c) for c in self._cycles()), reverse=True)
        if n is not None:
            if n < len(self._images):
                raise ValueError(f"this permutation moves the point {len(self._images)}")
            lengths += [1] * (n - sum(lengths))
        return tuple(lengths)

    def order(self):
        """The smallest n > 0 with self**n = 1."""
        return lcm([len(c) for c in self._cycles()])

    def sign(self):
        """1 if it is an even number of swaps, -1 if it's odd."""
        return -1 if sum(len(c) - 1 for c in self._cycles()) % 2 else 1

    def is_even(self):
        """Is it made of an even number of swaps?"""
        return self.sign() == 1

    def is_identity(self):
        """Does it leave every point where it is?"""
        return not self._images

    def moved_points(self):
        """The points that don't stay where they are."""
        return [i + 1 for i, j in enumerate(self._images) if i != j]

    def images(self, n=None):
        """Where 1, 2, ..., n go, as a list."""
        n = len(self._images) if n is None else n
        if n < len(self._images):
            raise ValueError(f"this permutation moves the point {len(self._images)}")
        return [i + 1 for i in _pad(self._images, n)]

    def __repr__(self):
        return "".join("(" + " ".join(map(str, c)) + ")" for c in self.cycles()) or "()"
