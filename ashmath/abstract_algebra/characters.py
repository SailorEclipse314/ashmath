"""Characters of finite groups, worked out exactly by the Burnside-Dixon method."""

from ..core.functions import cos, pi, sin
from ..core.num import Num
from ..core.polynomial import _Q
from ..number_theory.primes import factorint, isprime
from .modular import primitive_root

__all__ = ["Character", "CharacterTable"]


# ---------------------------------------------------------------------------
# Characters are sums of roots of unity. A sum is kept exactly, as a tuple of
# the coefficients of 1, z, z**2, ..., where z = exp(2 pi i / n) and n is the
# exponent of the group. It is reduced by the cyclotomic polynomial of n, so
# equal sums have equal tuples.
# ---------------------------------------------------------------------------

def _cyclotomic(n):
    """The coefficients of the cyclotomic polynomial of n, lowest first."""
    top, bottom = [1], [1]
    primes = list(factorint(n))
    for k in range(2 ** len(primes)):
        d, sign = n, 1
        for i, p in enumerate(primes):
            if k >> i & 1:
                d, sign = d // p, -sign
        side = top if sign == 1 else bottom
        longer = [0] * d + side                       # times x**d - 1
        for i, c in enumerate(side):
            longer[i] -= c
        side[:] = longer
    out = []
    while len(top) >= len(bottom):
        c = top[-1]                                   # bottom starts with 1
        out.append(c)
        shift = len(top) - len(bottom)
        for i, b in enumerate(bottom):
            top[i + shift] -= c * b
        top.pop()
    return out[::-1]


class _Roots:
    """Exact work with sums of n-th roots of unity."""

    def __init__(self, n):
        self.n, self.modulus = n, _cyclotomic(n)
        self.size = len(self.modulus) - 1

    def make(self, powers):
        """From {k: how many times z**k}."""
        out = [0] * self.n
        for k, c in powers.items():
            out[k % self.n] += c
        low = [(i, c) for i, c in enumerate(self.modulus[:-1]) if c]
        for k in range(self.n - 1, self.size - 1, -1):
            c = out[k]
            if c:
                for i, m in low:
                    out[k - self.size + i] -= c * m
        return tuple(out[:self.size])

    def times(self, a, b):
        out = {}
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    if y:
                        out[i + j] = out.get(i + j, 0) + x * y
        folded = {}
        for k, c in out.items():
            folded[k % self.n] = folded.get(k % self.n, 0) + c
        return self.make(folded)

    def conjugate(self, a):
        return self.make({-k % self.n: c for k, c in enumerate(a)})

    def whole(self, a):
        """a as an int, or None if it isn't one."""
        return a[0] if not any(a[1:]) else None

    def number(self, a):
        """a as a Num."""
        if not any(a[1:]):
            return Num(a[0])
        old = Num.precision
        Num.precision = old + 10
        try:
            turn = 2 * pi() / self.n
            real = sum((c * cos(turn * k) for k, c in enumerate(a) if c), Num(0))
            imag = sum((c * sin(turn * k) for k, c in enumerate(a) if c), Num(0))
            if self.conjugate(a) == a:
                imag = Num(0)
            elif self.conjugate(a) == tuple([-c for c in a]):
                real = Num(0)
        finally:
            Num.precision = old
        return Num(real, imag) + 0


class Character:
    """A character of a group: the trace of a representation.

    Parameters
    ----------
    group : Group
        The group.
    values : list
        Its value for each conjugacy class.

    See Also
    --------
    CharacterTable : Where you get them.

    Notes
    -----
    Sums and differences of characters are characters here too. ``chi(x)`` is the value at x, ``chi
    * psi`` belongs to the tensor product, and .degree is the dimension.

    Examples
    --------
    >>> T = symmetric_group(4).character_table()
    >>> chi = T[3]
    >>> chi
    <character 3 1 -1 -1 0>
    >>> chi.degree
    3
    >>> chi(Permutation((1, 2)))
    Num('-1')
    >>> (chi * chi).decompose()
    [1, 0, 1, 1, 1]
    """

    def __init__(self, group, values, roots=None):
        self.group = group
        self._roots = roots or _roots_of(group)
        self._values = tuple(values)

    @property
    def values(self):
        """Its values as Num, in the order of G.conjugacy_classes()."""
        return [self._roots.number(v) for v in self._values]

    @property
    def degree(self):
        """Its value at 1, which is the dimension of the representation."""
        return self._values[0][0]

    def __call__(self, x):
        G = self.group
        return self._roots.number(self._values[G._classes()[1][G._place(x)]])

    def _same(self, other):
        if other.group is not self.group:
            raise ValueError("these characters belong to different groups")

    def __add__(self, other):
        if not isinstance(other, Character):
            return NotImplemented
        self._same(other)
        return Character(self.group, [tuple([a + b for a, b in zip(u, v)]) for u, v in
                                      zip(self._values, other._values)], self._roots)

    def __neg__(self):
        return -1 * self

    def __sub__(self, other):
        if not isinstance(other, Character):
            return NotImplemented
        return self + -1 * other

    def __mul__(self, other):
        if isinstance(other, int) and not isinstance(other, bool):
            return Character(self.group, [tuple([other * a for a in v]) for v in self._values],
                             self._roots)
        if not isinstance(other, Character):
            return NotImplemented
        self._same(other)
        return Character(self.group, [self._roots.times(u, v) for u, v in
                                      zip(self._values, other._values)], self._roots)
    __rmul__ = __mul__

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            return NotImplemented
        out = _constant(self.group, self._roots)
        for _ in range(n):
            out = out * self
        return out

    def __eq__(self, other):
        return isinstance(other, Character) and other.group is self.group \
            and other._values == self._values

    def __hash__(self):
        return hash(self._values)

    def conjugate(self):
        """The character with the complex conjugate of every value."""
        return Character(self.group, [self._roots.conjugate(v) for v in self._values],
                         self._roots)

    def inner(self, other):
        """The inner product: the average of self(x) * conjugate(other(x))."""
        self._same(other)
        total = [0] * self._roots.size
        for c, u, v in zip(self.group._classes()[0], self._values, other.conjugate()._values):
            for i, a in enumerate(self._roots.times(u, v)):
                total[i] += len(c) * a
        n = self.group.order()
        if any(total[1:]):
            return self._roots.number(tuple(total)) / n
        return _Q(total[0], n).num()

    def norm(self):
        """The inner product with itself: the sum of the squares of how often
        each irreducible character is in it."""
        return self.inner(self)

    def is_irreducible(self):
        """Does it belong to a representation that can't be split into smaller ones?"""
        return self.norm() == 1 and self.degree > 0

    def is_real(self):
        """Are all its values real?"""
        return self.conjugate() == self

    def indicator(self):
        """The Frobenius-Schur indicator of an irreducible character: 1 if its
        matrices can be made real, -1 if not although the values are real
        (quaternionic), 0 if the values are not real."""
        G = self.group
        classes, of = G._classes()
        total = 0
        for c in classes:
            v = self._values[of[G._product(c[0], c[0])]]
            total = [len(c) * a + b for a, b in zip(v, total or [0] * len(v))]
        return total[0] // G.order()

    def decompose(self):
        """How often each irreducible character is in it, in the order of the
        character table."""
        return [int(m) if m.is_integer() else m
                for m in (self.inner(chi) for chi in self.group.character_table())]

    def kernel(self):
        """The normal subgroup where its value is the degree."""
        mask = 0
        for c, v in zip(self.group._classes()[0], self._values):
            if v == self._values[0]:
                for x in c:
                    mask |= 1 << x
        return self.group._group_of(mask)

    def __repr__(self):
        return "<character " + " ".join(_short(self._roots, v) for v in self._values) + ">"


def _roots_of(G):
    return G._known("roots", lambda: _Roots(G.exponent()))


def _constant(G, roots):
    one = roots.make({0: 1})
    return Character(G, [one] * len(G._classes()[0]), roots)


def _short(roots, v):
    whole = roots.whole(v)
    if whole is not None:
        return str(whole)
    z = roots.number(v)

    def part(x):
        text = str((x * 1000 + (Num("0.5") if x >= 0 else Num("-0.5"))).real)
        whole = int(text.split(".")[0]) if "e" not in text.lower() else 0
        sign, whole = "-" if whole < 0 else "", abs(whole)
        return (f"{sign}{whole // 1000}.{whole % 1000:03d}").rstrip("0").rstrip(".")
    re, im = part(z.real), part(z.imag)
    im = {"1": "", "-1": "-"}.get(im, im) + "i"
    if not z.real:
        return im
    return re if not z.imag else re + ("" if im[0] == "-" else "+") + im


class CharacterTable:
    """The irreducible characters of a finite group.

    Parameters
    ----------
    group : Group
        The group.

    Raises
    ------
    TypeError
        If it isn't a group.

    See Also
    --------
    Group.character_table : The same thing.
    Character : What you can do with one of them.
    symmetric_character : One value for a symmetric group.

    Notes
    -----
    Print it to see the table. ``T[1]`` is one of its Characters, with the smallest degree first.

    Examples
    --------
    >>> T = symmetric_group(3).character_table()
    >>> print(T)
    class  ()  (1 2 3)  (1 2)
    size    1        2      3
    X1      1        1      1
    X2      1        1     -1
    X3      2       -1      0
    >>> T.degrees()
    [1, 1, 2]
    """

    def __init__(self, group):
        if not hasattr(group, "conjugacy_classes"):
            raise TypeError("a character table needs a group")
        self.group = group
        self._roots = _roots_of(group)
        self.characters = _irreducible(group, self._roots)

    def __getitem__(self, i):
        return self.characters[i]

    def __len__(self):
        return len(self.characters)

    def __iter__(self):
        return iter(self.characters)

    def degrees(self):
        """The dimensions of the irreducible representations. Their squares add
        up to the order of the group."""
        return [chi.degree for chi in self.characters]

    def values(self):
        """The table as rows of Num."""
        return [chi.values for chi in self.characters]

    def regular(self):
        """The character of the group moving its own elements."""
        G = self.group
        return Character(G, [self._roots.make({0: G.order() if not i else 0})
                             for i in range(len(self))], self._roots)

    def permutation(self, H=None):
        """The character of the group moving the cosets of the subgroup H. For a
        PermutationGroup without H: moving its points."""
        G = self.group
        if H is None:
            if not hasattr(G, "degree"):
                raise ValueError("this needs a subgroup: permutation(H)")
            return Character(G, [self._roots.make({0: G.degree - len(c[0].moved_points())})
                                 for c in G.conjugacy_classes()], self._roots)
        inside = G._mask(H)
        return Character(G, [self._roots.make({0: sum(inside >> x & 1 for x in c)
                                               * G.order() // len(c) // H.order()})
                             for c in G._classes()[0]], self._roots)

    def induced(self, H, psi):
        """The character of the group made from a character psi of a subgroup."""
        G = self.group
        if psi.group is not H:
            raise ValueError("psi must be a character of the subgroup")
        inside, of = G._mask(H), H._classes()[1]
        step = G.exponent() // H.exponent()
        out = []
        for c in G._classes()[0]:
            total = {}
            for x in c:
                if inside >> x & 1:
                    for k, a in enumerate(psi._values[of[H._place(G.elements()[x])]]):
                        total[k * step] = total.get(k * step, 0) + a
            size = G.order() // len(c)                # each value counts |centralizer| / |H|
            out.append(tuple([a * size // H.order() for a in self._roots.make(total)]))
        return Character(G, out, self._roots)

    def restricted(self, H, chi):
        """The character chi of the group, only on the subgroup H."""
        G, of = self.group, self.group._classes()[1]
        roots = _roots_of(H)
        step = G.exponent() // H.exponent()
        sums = [chi._values[of[G._place(H.elements()[c[0]])]] for c in H._classes()[0]]
        if step == 1:
            return Character(H, sums, roots)
        # find it again as a combination of the characters of H
        out = Character(H, [roots.make({}) for _ in sums], roots)
        for psi in H.character_table():
            total = 0
            for c, v, w in zip(H._classes()[0], sums, psi.conjugate()._values):
                lifted = self._roots.make({k * step: a for k, a in enumerate(w)})
                total += len(c) * self._roots.times(v, lifted)[0]
            # only the first coefficient is needed, as the sum is a whole number
            out = out + (total // H.order()) * psi
        return out

    def __repr__(self):
        G = self.group
        classes = G.conjugacy_classes()
        rows = [["class"] + [repr(c[0]) if len(repr(c[0])) <= 24 else f"#{i + 1}"
                             for i, c in enumerate(classes)],
                ["size"] + [str(len(c)) for c in classes]]
        rows += [[f"X{i + 1}"] + [_short(self._roots, v) for v in chi._values]
                 for i, chi in enumerate(self.characters)]
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        return "\n".join("  ".join(x.rjust(w) if i else x.ljust(w)
                                   for i, (x, w) in enumerate(zip(r, widths))) for r in rows)


def _nullspace(rows, p, width):
    """A basis of the vectors v with rows * v = 0 modulo the prime p."""
    rows = [r[:] for r in rows]
    lead = []
    r = 0
    for c in range(width):
        k = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if k is None:
            continue
        rows[r], rows[k] = rows[k], rows[r]
        inverse = pow(rows[r][c], p - 2, p)
        rows[r] = [x * inverse % p for x in rows[r]]
        for i, row in enumerate(rows):
            if i != r and row[c]:
                f = row[c]
                rows[i] = [(x - f * y) % p for x, y in zip(row, rows[r])]
        lead.append(c)
        r += 1
    out = []
    for c in range(width):
        if c not in lead:
            v = [0] * width
            v[c] = 1
            for i, l in enumerate(lead):
                v[l] = -rows[i][c] % p
            out.append(v)
    return out


def _roots_mod(A, p):
    """The eigenvalues of A modulo p, by the characteristic polynomial."""
    n = len(A)
    A = [r[:] for r in A]
    for c in range(n - 2):                               # to Hessenberg form
        k = next((i for i in range(c + 1, n) if A[i][c]), None)
        if k is None:
            continue
        A[c + 1], A[k] = A[k], A[c + 1]
        for r in A:
            r[c + 1], r[k] = r[k], r[c + 1]
        inverse = pow(A[c + 1][c], p - 2, p)
        for i in range(c + 2, n):
            f = A[i][c] * inverse % p
            if f:
                A[i] = [(x - f * y) % p for x, y in zip(A[i], A[c + 1])]
                for r in A:
                    r[c + 1] = (r[c + 1] + f * r[i]) % p
    polys = [[1]]                                        # those of the corners of A
    for k in range(n):
        new = [0] + polys[-1]
        for i, x in enumerate(polys[-1]):
            new[i] = (new[i] - A[k][k] * x) % p
        product = 1
        for i in range(k - 1, -1, -1):
            product = product * A[i + 1][i] % p
            if not product:
                break
            f = product * A[i][k] % p
            for j, x in enumerate(polys[i]):
                new[j] = (new[j] - f * x) % p
        polys.append(new)
    out = []
    for x in range(p):
        value = 0
        for c in reversed(polys[-1]):
            value = (value * x + c) % p
        if not value:
            out.append(x)
    return out


def _irreducible(G, roots):
    classes, of = G._classes()
    n, k, exponent = G.order(), len(classes), G.exponent()
    firsts = [c[0] for c in classes]
    p = exponent + 1
    while p * p <= 4 * n or not isprime(p):
        p += exponent
    back = [of[G._inverse(x)] for x in firsts]

    # The numbers w(C) = |C| X(C) / X(1), modulo p, are the common eigenvectors
    # of the matrices that say how classes multiply.
    spaces = [[[int(i == j) for j in range(k)] for i in range(k)]]
    for j in sorted(range(1, k), key=lambda j: len(classes[j])):
        if all(len(space) == 1 for space in spaces):
            break
        A = [[0] * k for _ in range(k)]
        inverses = [G._inverse(x) for x in classes[j]]
        for t, z in enumerate(firsts):
            for x in inverses:
                A[of[G._product(x, z)]][t] += 1
        new = []
        for space in spaces:
            if len(space) == 1:
                new.append(space)
                continue
            # A on this space, in a basis with 1s and 0s at some places
            places = []
            space = [v[:] for v in space]
            for i in range(len(space)):
                c = next(c for c in range(k) if space[i][c])
                inverse = pow(space[i][c], p - 2, p)
                space[i] = [x * inverse % p for x in space[i]]
                for m in range(len(space)):
                    if m != i and space[m][c]:
                        f = space[m][c]
                        space[m] = [(x - f * y) % p for x, y in zip(space[m], space[i])]
                places.append(c)
            images = [[sum(A[s][t] * v[t] for t in range(k) if v[t]) % p for s in places]
                      for v in space]
            small = [[images[m][i] for m in range(len(space))] for i in range(len(space))]
            for value in _roots_mod(small, p):
                kernel = _nullspace([[(x - value * (i == m)) % p for m, x in enumerate(r)]
                                     for i, r in enumerate(small)], p, len(space))
                new.append([[sum(a * v[t] for a, v in zip(w, space)) % p for t in range(k)]
                            for w in kernel])
        spaces = new

    z = pow(primitive_root(p), (p - 1) // exponent, p)
    powers = []                                      # powers[t][m]: the class of x**m
    for x in firsts:
        row, y = [0], x
        while y:
            row.append(of[y])
            y = G._product(y, x)
        powers.append(row)
    out = []
    for (w,) in spaces:
        scale = pow(w[0], p - 2, p)
        w = [x * scale % p for x in w]
        total = sum(w[t] * w[back[t]] * pow(len(classes[t]), p - 2, p) for t in range(k)) % p
        square = n * pow(total, p - 2, p) % p
        degree = next(d for d in range(1, n + 1) if n % d == 0 and d * d % p == square)
        X = [degree * w[t] * pow(len(classes[t]), p - 2, p) % p for t in range(k)]
        values = []
        for t in range(k):
            m = len(powers[t])                       # the order of x
            root = pow(z, exponent // m, p)
            # how often each root of unity is an eigenvalue of x
            values.append(roots.make({
                s * (exponent // m): pow(m, p - 2, p) * sum(
                    X[powers[t][i]] * pow(root, -i * s % m, p) for i in range(m)) % p
                for s in range(m)}))
        out.append(Character(G, values, roots))
    one = _constant(G, roots)
    return sorted(out, key=lambda chi: (chi.degree, chi != one,
                                        [tuple([-a for a in v]) for v in chi._values]))
