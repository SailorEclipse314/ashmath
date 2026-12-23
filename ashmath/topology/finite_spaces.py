"""Point-set topology on finitely many points, where every open set can be checked."""

from ..core.precision import _whole_number

__all__ = ["FiniteSpace", "is_topology"]


def _bits(mask):
    """The places of the 1s in mask."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _numbered(points):
    """(points, {point: its number}). A whole number n stands for 1, 2, ..., n."""
    if isinstance(points, int) and not isinstance(points, bool):
        if points < 0:
            raise ValueError("the number of points can't be negative")
        points = range(1, points + 1)
    points = list(points)
    number = {x: i for i, x in enumerate(points)}
    if len(number) != len(points):
        raise ValueError("the points must all be different")
    return points, number


def _mask(A, number):
    out = 0
    for x in A:
        if x not in number:
            raise ValueError(f"{x!r} is not a point of the space")
        out |= 1 << number[x]
    return out


def _smallest(n, masks):
    """What the sets with a point in them have in common, for each point."""
    near = [(1 << n) - 1] * n
    for m in masks:
        for i in _bits(m):
            near[i] &= m
    return near


def _missing(n, masks):
    """What keeps these sets from being the open sets of a topology: (reason, sets), or None."""
    masks = set(masks)
    if 0 not in masks:
        return "the empty set must be open", ()
    if (1 << n) - 1 not in masks:
        return "the set of all points must be open", ()
    ordered = sorted(masks)
    for i, a in enumerate(ordered):
        for b in ordered[:i]:
            if a | b not in masks:
                return "the union of {} and {} must be open too", (b, a)
            if a & b not in masks:
                return "what {} and {} have in common must be open too", (b, a)
    return None


def is_topology(points, open_sets):
    """Are these the open sets of a topology? The empty set and the set of all points must be
    there, and so must the union and the intersection of any two.

        is_topology([1, 2, 3], [[], [1], [1, 2], [1, 2, 3]])       # True
        is_topology([1, 2, 3], [[], [1], [2], [1, 2, 3]])          # False: [1, 2] is missing
    """
    points, number = _numbered(points)
    return _missing(len(points), [_mask(A, number) for A in open_sets]) is None


class FiniteSpace:
    """A topological space with finitely many points, from its open sets:

        X = FiniteSpace([1, 2, 3], [[], [1], [1, 2], [1, 2, 3]])

    Other ways to make one, where n points are called 1, 2, ..., n:

        FiniteSpace.generated_by([1, 2, 3], [[1, 2], [2, 3]])      # the fewest open sets with these
        FiniteSpace.from_order([1, 2, 3, 6], lambda x, y: y % x == 0)
        FiniteSpace.discrete(n)         # every set is open
        FiniteSpace.indiscrete(n)       # only the empty set and the whole space are
        FiniteSpace.sierpinski()        # 2 points, one of them open
        FiniteSpace.circle()            # 4 points that have the loops of a circle
        FiniteSpace.all(n)              # every topology on n points, as a list

    Sets, where A is any list or set of points:

        X.open_sets(), X.closed_sets(), X.is_open(A), X.is_closed(A), X.is_dense(A)
        X.interior(A), X.closure(A), X.boundary(A), X.exterior(A), X.limit_points(A)
        X.neighborhood(x)               # the smallest open set around x

    The whole space:

        X.is_connected(), X.components(), X.is_compact(), X.subcover(sets)
        X.is_t0(), X.is_t1(), X.is_hausdorff(), X.is_regular(), X.is_normal()
        X.is_discrete()

    Maps, where f is a function or a dict:

        X.is_continuous(f, Y), X.continuous_maps(Y)
        X.is_homeomorphism(f, Y), X.homeomorphism(Y), X.is_homeomorphic(Y)

    New spaces: X.subspace(A), X.product(Y), X.disjoint_union(Y), X.quotient(f) and
    X.kolmogorov_quotient().

    Up to bending and squeezing: X.core(), X.is_contractible(), X.is_homotopy_equivalent(Y),
    and X.simplicial_complex(), which has the same homology and fundamental group.
    """

    def __init__(self, points, open_sets):
        self._points, self._number = _numbered(points)
        masks = [_mask(A, self._number) for A in open_sets]
        problem = _missing(len(self._points), masks)
        if problem:
            raise ValueError(problem[0].format(*(self._shown(m) for m in problem[1])))
        self._near = _smallest(len(self._points), masks)
        self._finish()

    def _finish(self):
        # _near[i] is the smallest open set around point i, which says all there is to know:
        # a set is open if it has _near[i] in it for each of its points. _close[i] is the
        # closure of point i.
        n = len(self._points)
        self._all = (1 << n) - 1
        self._close = [0] * n
        for i, m in enumerate(self._near):
            for j in _bits(m):
                self._close[j] |= 1 << i

    @classmethod
    def _make(cls, points, near):
        self = object.__new__(cls)
        self._points, self._number = _numbered(points)
        self._near = list(near)
        self._finish()
        return self

    @classmethod
    def generated_by(cls, points, sets):
        """The topology with the fewest open sets where all these sets are open."""
        points, number = _numbered(points)
        return cls._make(points, _smallest(len(points), [_mask(A, number) for A in sets]))

    @classmethod
    def from_order(cls, points, below):
        """The space of an order: below(x, y) says if x <= y. A set is open if it has everything
        that is below its points."""
        points, _ = _numbered(points)
        n = len(points)
        near = [sum(1 << i for i in range(n) if below(points[i], y)) for y in points]
        for j in range(n):
            if not near[j] >> j & 1:
                raise ValueError(f"below(x, x) must be true, but it isn't for {points[j]!r}")
            for i in _bits(near[j]):
                if near[i] & ~near[j]:
                    h = next(_bits(near[i] & ~near[j]))
                    raise ValueError(f"{points[h]!r} is below {points[i]!r} and that is below {points[j]!r}, "
                                     f"so {points[h]!r} must be below {points[j]!r}")
        return cls._make(points, near)

    @classmethod
    def discrete(cls, points):
        """The space where every set is open."""
        points, _ = _numbered(points)
        return cls._make(points, [1 << i for i in range(len(points))])

    @classmethod
    def indiscrete(cls, points):
        """The space where only the empty set and the whole space are open."""
        points, _ = _numbered(points)
        return cls._make(points, [(1 << len(points)) - 1] * len(points))

    @classmethod
    def sierpinski(cls):
        """The points 0 and 1, where {1} is open and {0} is not."""
        return cls._make([0, 1], [3, 2])

    @classmethod
    def circle(cls):
        """The smallest space with the homology and the fundamental group of a circle. It has
        4 points: 1 and 2 are open, and 3 and 4 are each next to both."""
        return cls._make([1, 2, 3, 4], [1, 2, 7, 11])

    @classmethod
    def all(cls, n, up_to_homeomorphism=False):
        """Every topology on the points 1, ..., n, or one of each kind. There are 1, 4, 29, 355
        and 6942 for n = 1 to 5, of 1, 3, 9, 33 and 139 kinds."""
        n = _whole_number(n, "FiniteSpace.all")
        if n < 0:
            raise ValueError("the number of points can't be negative")
        spaces = [cls._make([], [])]
        for k in range(n):
            spaces = [Y for X in spaces for Y in X._with_a_point(k + 1)]
            if up_to_homeomorphism:
                kinds = {}
                for X in spaces:
                    same = kinds.setdefault(tuple(sorted(X._colors())), [])
                    if not any(X.is_homeomorphic(Y) for Y in same):
                        same.append(X)
                spaces = [X for same in kinds.values() for X in same]
        return spaces

    def _with_a_point(self, new):
        """Every space with one more point in which this is a subspace."""
        n = len(self._points)
        downs = self._open_masks()
        ups = [self._all & ~m for m in downs]
        for down in downs:                       # what the new point is close to
            for up in ups:                       # what is close to the new point
                if all(not down & ~self._near[i] for i in _bits(up)):
                    near = [m | (up >> i & 1) << n for i, m in enumerate(self._near)]
                    yield FiniteSpace._make(self._points + [new], near + [down | 1 << n])

    # ---- sets ----

    @property
    def points(self):
        return list(self._points)

    def __len__(self):
        return len(self._points)

    def __iter__(self):
        return iter(self.points)

    def __contains__(self, x):
        return x in self._number

    def _set(self, mask):
        return {self._points[i] for i in _bits(mask)}

    def _shown(self, mask):
        return "{" + ", ".join(repr(self._points[i]) for i in _bits(mask)) + "}"

    def _of(self, A):
        return _mask(A, self._number)

    def __eq__(self, other):
        """Do they have the same points and the same open sets?"""
        if not isinstance(other, FiniteSpace):
            return NotImplemented
        return self._number.keys() == other._number.keys() \
            and all(self.neighborhood(x) == other.neighborhood(x) for x in self._points)

    def __hash__(self):
        return hash(frozenset((x, frozenset(self.neighborhood(x))) for x in self._points))

    def __repr__(self):
        around = ", ".join(f"{x!r}: {self._shown(m)}" for x, m in zip(self._points, self._near))
        return f"<FiniteSpace with the smallest open sets {{{around}}}>"

    __str__ = __repr__

    def _hull(self, mask):
        """The smallest open set with these points in it."""
        out = 0
        for i in _bits(mask):
            out |= self._near[i]
        return out

    def _closed(self, mask):
        out = 0
        for i in _bits(mask):
            out |= self._close[i]
        return out

    def _inside(self, mask):
        return self._all & ~self._closed(self._all & ~mask)

    def _open_masks(self):
        found = {0}
        for m in set(self._near):
            found |= {s | m for s in found}
        return sorted(found, key=lambda m: (bin(m).count("1"), m))

    def open_sets(self):
        """All of them, the smallest first. There can be up to 2**n."""
        return [self._set(m) for m in self._open_masks()]

    def closed_sets(self):
        """The sets whose other points make an open set."""
        return [self._set(self._all & ~m) for m in reversed(self._open_masks())]

    def is_open(self, A):
        A = self._of(A)
        return self._hull(A) == A

    def is_closed(self, A):
        A = self._of(A)
        return self._closed(A) == A

    def neighborhood(self, x):
        """The smallest open set around x."""
        return self._set(self._hull(self._of([x])))

    def interior(self, A):
        """The largest open set inside A."""
        return self._set(self._inside(self._of(A)))

    def closure(self, A):
        """The smallest closed set with A in it."""
        return self._set(self._closed(self._of(A)))

    def boundary(self, A):
        """The points of the closure that are not in the interior."""
        A = self._of(A)
        return self._set(self._closed(A) & ~self._inside(A))

    def exterior(self, A):
        """The interior of everything outside A."""
        return self._set(self._all & ~self._closed(self._of(A)))

    def limit_points(self, A):
        """The points x where every open set around x has a point of A other than x."""
        A = self._of(A)
        return {x for i, x in enumerate(self._points) if self._near[i] & A & ~(1 << i)}

    def is_dense(self, A):
        """Is the closure of A the whole space?"""
        return self._closed(self._of(A)) == self._all

    # ---- the whole space ----

    def _parts(self):
        left, parts = self._all, []
        while left:
            part, new = 0, left & -left
            while new:
                part |= new
                new = (self._hull(new) | self._closed(new)) & ~part
            parts.append(part)
            left &= ~part
        return parts

    def components(self):
        """The connected parts. In a finite space they are also the path components."""
        return [self._set(m) for m in self._parts()]

    def is_connected(self):
        """Is it impossible to split it in two open sets? (The empty space has no part, so it
        doesn't count as connected.)"""
        return len(self._parts()) == 1

    def is_compact(self):
        """Always True: a finite space has only finitely many open sets, so every cover by
        open sets is finite already. subcover() leaves out what isn't needed."""
        return True

    def subcover(self, cover):
        """The sets of an open cover that are left when those that aren't needed are dropped."""
        cover = [(A, self._of(A)) for A in map(list, cover)]
        for A, m in cover:
            if self._hull(m) != m:
                raise ValueError(f"{self._shown(m)} is not open")
        total = 0
        for _, m in cover:
            total |= m
        if total != self._all:
            raise ValueError(f"the sets don't cover {self._shown(self._all & ~total)}")
        kept = sorted((m for _, m in cover), key=lambda m: bin(m).count("1"))
        for m in list(kept):                     # the smallest go first
            kept.remove(m)
            rest = 0
            for other in kept:
                rest |= other
            if rest != self._all:
                kept.append(m)
        return [self._set(m) for m in kept]

    def is_t0(self):
        """For any two points, does some open set have only one of them?"""
        return len(set(self._near)) == len(self._near)

    def is_t1(self):
        """Is every point closed? A finite space is only T1 if it is discrete."""
        return all(m == 1 << i for i, m in enumerate(self._close))

    def is_hausdorff(self):
        """Do any two points have open sets around them that don't meet (T2)?"""
        return all(not self._near[i] & self._near[j] for i in range(len(self)) for j in range(i))

    def is_regular(self):
        """Can every closed set and a point outside it be put in open sets that don't meet?
        (This doesn't ask for T1.)"""
        return all(self._closed(m) == m for m in self._near)

    def is_normal(self):
        """Can any two closed sets that don't meet be put in open sets that don't meet?
        (This doesn't ask for T1.)"""
        hulls = [self._hull(m) for m in self._close]
        return all(self._close[i] & self._close[j] or not hulls[i] & hulls[j]
                   for i in range(len(self)) for j in range(i))

    def is_discrete(self):
        """Is every set open?"""
        return all(m == 1 << i for i, m in enumerate(self._near))

    # ---- maps ----

    @staticmethod
    def _need(Y):
        if not isinstance(Y, FiniteSpace):
            raise TypeError("this needs another FiniteSpace")

    def _images(self, f, Y):
        """Where the points go, as numbers in Y."""
        self._need(Y)
        out = []
        for x in self._points:
            if isinstance(f, dict) and x not in f:
                raise ValueError(f"the map doesn't say where {x!r} goes")
            y = f[x] if isinstance(f, dict) else f(x)
            if y not in Y._number:
                raise ValueError(f"{x!r} goes to {y!r}, which is not a point of the other space")
            out.append(Y._number[y])
        return out

    def is_continuous(self, f, Y):
        """Is f, from this space to Y, continuous? Then for every open set of Y, the points
        that go into it make an open set."""
        to = self._images(f, Y)
        return all(Y._near[to[i]] >> to[j] & 1 for i in range(len(self)) for j in _bits(self._near[i]))

    def _maps(self, Y, choices, one_to_one):
        """The maps to Y that keep nearness, as lists of numbers, where point i may go to
        choices[i]. With one_to_one, those that keep it both ways and never meet."""
        n, to = len(self), []

        def fits(i, y):
            for j, z in enumerate(to):
                there, back = self._near[i] >> j & 1, self._near[j] >> i & 1
                there2, back2 = Y._near[y] >> z & 1, Y._near[z] >> y & 1
                if one_to_one:
                    if y == z or there != there2 or back != back2:
                        return False
                elif there > there2 or back > back2:
                    return False
            return True

        tries = [iter(choices[0])] if n else []
        if not n:
            yield []
        while tries:
            i = len(tries) - 1
            del to[i:]
            y = next((y for y in tries[-1] if fits(i, y)), None)
            if y is None:
                tries.pop()
                continue
            to.append(y)
            if i == n - 1:
                yield list(to)
            else:
                tries.append(iter(choices[i + 1]))

    def continuous_maps(self, Y):
        """All the continuous maps to Y, as dicts."""
        self._need(Y)
        return [{x: Y._points[y] for x, y in zip(self._points, to)}
                for to in self._maps(Y, [range(len(Y))] * len(self), False)]

    def is_homeomorphism(self, f, Y):
        """Does f match the points of the two spaces one to one, and their open sets too?"""
        to = self._images(f, Y)
        return len(self) == len(Y) == len(set(to)) and all(
            sum(1 << to[j] for j in _bits(m)) == Y._near[y] for m, y in zip(self._near, to))

    def _colors(self):
        """Something for each point that a homeomorphism can't change."""
        colors = [(bin(a).count("1"), bin(b).count("1")) for a, b in zip(self._near, self._close)]
        return [(colors[i], tuple(sorted(colors[j] for j in _bits(self._near[i]))),
                 tuple(sorted(colors[j] for j in _bits(self._close[i])))) for i in range(len(self))]

    def homeomorphism(self, Y):
        """A homeomorphism to Y, as a dict, or None if there is none."""
        self._need(Y)
        mine, others = self._colors(), Y._colors()
        if sorted(mine) != sorted(others):
            return None
        places = {}
        for y, c in enumerate(others):
            places.setdefault(c, []).append(y)
        to = next(self._maps(Y, [places[c] for c in mine], True), None)
        return None if to is None else {x: Y._points[y] for x, y in zip(self._points, to)}

    def is_homeomorphic(self, Y):
        """Are the two spaces the same but for the names of the points?"""
        return self.homeomorphism(Y) is not None

    # ---- new spaces ----

    def subspace(self, A):
        """The points in A. Its open sets are what the open sets here have in A."""
        return self._part(self._of(A))

    def _part(self, mask):
        old = list(_bits(mask))
        new = {i: k for k, i in enumerate(old)}
        return self._make([self._points[i] for i in old],
                          [sum(1 << new[j] for j in _bits(self._near[i] & mask)) for i in old])

    def product(self, Y):
        """The pairs (x, y) with the product topology."""
        self._need(Y)
        n = len(Y)
        near = [sum(1 << i * n + j for i in _bits(a) for j in _bits(b)) for a in self._near for b in Y._near]
        return self._make([(x, y) for x in self._points for y in Y._points], near)

    def disjoint_union(self, Y):
        """Both spaces next to each other, with the points (1, x) and (2, y)."""
        self._need(Y)
        n = len(self)
        return self._make([(1, x) for x in self._points] + [(2, y) for y in Y._points],
                          self._near + [m << n for m in Y._near])

    def quotient(self, f):
        """Points that f sends to the same thing are glued together, and that thing is the
        name of the new point. In a dict, points that aren't in it stay as they are.

            X.quotient({3: 1})          # glue 3 to 1
            X.quotient(lambda x: x % 2)
        """
        images = [f.get(x, x) if isinstance(f, dict) else f(x) for x in self._points]
        points = list(dict.fromkeys(images))
        number = {y: i for i, y in enumerate(points)}
        near = [1 << i for i in range(len(points))]
        for y, m in zip(images, self._near):
            for j in _bits(m):
                near[number[y]] |= 1 << number[images[j]]
        for k in range(len(points)):             # close to something close is close
            for i in range(len(points)):
                if near[i] >> k & 1:
                    near[i] |= near[k]
        return self._make(points, near)

    def kolmogorov_quotient(self):
        """Points that no open set can tell apart are glued together, which makes the space T0.
        The first of them gives its name."""
        first = {}
        for i, m in enumerate(self._near):
            first.setdefault(m, i)
        return self._part(sum(1 << i for i in first.values()))

    # ---- up to homotopy ----

    def core(self):
        """The smallest space this one can be squeezed to (Stong's core). Two finite spaces are
        homotopy equivalent when their cores are homeomorphic."""
        X = self.kolmogorov_quotient()
        left, i = X._all, 0
        while i < len(X):
            # a point can go if what is near it, or what it is near to, is all around one other point
            here = 1 << i
            if left & here and any(
                    rest and any(around[j] & left == rest for j in _bits(rest))
                    for around in (X._near, X._close) for rest in [around[i] & left & ~here]):
                left &= ~here
                i = -1
            i += 1
        return X._part(left)

    def is_contractible(self):
        """Can it be squeezed to one point?"""
        return len(self.core()) == 1

    def is_homotopy_equivalent(self, Y):
        """Can the two be squeezed and stretched into each other?"""
        self._need(Y)
        return self.core().is_homeomorphic(Y.core())

    def simplicial_complex(self):
        """The SimplicialComplex with a piece for all points that are each close to the next.
        It has the same homology and fundamental group as this space (McCord's theorem)."""
        from .complexes import SimplicialComplex
        X = self.kolmogorov_quotient()
        # the points just below each point, with nothing in between
        below = []
        for i, m in enumerate(X._near):
            m &= ~(1 << i)
            below.append([j for j in _bits(m) if X._close[j] & m == 1 << j])
        chains = [[i] for i in range(len(X)) if X._close[i] == 1 << i]
        whole = []
        while chains:
            chain = chains.pop()
            for j in below[chain[-1]]:
                chains.append(chain + [j])
            if not below[chain[-1]]:
                whole.append([X._points[i] for i in chain])
        return SimplicialComplex(whole)
