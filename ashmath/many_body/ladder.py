"""Second quantization: operators that put particles into states and take them out."""

from ..core.num import Num

__all__ = ["LadderOperator", "creator", "annihilator", "number_operator", "jordan_wigner"]


def _order(label):
    """What labels are sorted by, as 2 and "up" can't be compared."""
    if isinstance(label, tuple):
        return (2, tuple(_order(x) for x in label))
    if isinstance(label, str):
        return (1, label)
    return (0, label)


def mode_order(mode):
    return (mode[0], _order(mode[1]))


def _kind(kind):
    if kind not in ("fermions", "bosons"):
        raise ValueError('kind must be "fermions" or "bosons"')
    return int(kind == "bosons")


def _put(modes, mode):
    """(sign, modes) after a creator has come from the right and moved to its place. The sign is 0 if a fermion is there already."""
    key, k = mode_order(mode), len(modes)
    while k and mode_order(modes[k - 1]) > key:
        k -= 1
    if mode[0] == 0 and k and modes[k - 1] == mode:
        return 0, None
    sign = -1 if mode[0] == 0 and sum(1 for m in modes[k:] if m[0] == 0) % 2 else 1
    return sign, modes[:k] + (mode,) + modes[k:]


def _times_one(terms, mode, up):
    """The terms times one creator (up) or annihilator, again with all creators on the left."""
    out = {}
    for (left, right), c in terms.items():
        if not up:
            sign, new = _put(right, mode)
            found = [((left, new), sign)]
        else:
            sign, new = _put(left, mode)
            if sign and mode[0] == 0 and sum(1 for m in right if m[0] == 0) % 2:
                sign = -sign
            found = [((new, right), sign)]
            if mode in right:                                # the rest that is left when both change places
                k = right.index(mode)
                sign = right.count(mode) if mode[0] else -1 if sum(1 for m in right[k + 1:] if m[0] == 0) % 2 else 1
                found.append(((left, right[:k] + right[k + 1:]), sign))
        for key, sign in found:
            if sign:
                out[key] = out.get(key, 0) + c * sign
    return out


class LadderOperator:
    """A sum of products of creators and annihilators, such as the energy of many equal particles.

    Parameters
    ----------
    value : number, optional
        A plain number. Everything else is made from `creator`, `annihilator` and `number_operator` with ``+``, ``-``, ``*``, ``/`` and ``**``.

    See Also
    --------
    creator, annihilator, number_operator : What it's made from.
    ManyBodySystem : The energies and states of such an operator.
    commutator : Works with these too.

    Notes
    -----
    It is always kept with all creators to the left, in a fixed order. So two operators are equal exactly if ``==`` says so. Fermions in different states
    anticommute, bosons commute, and a fermion and a boson commute too. ``A.H`` is the adjoint.

    Examples
    --------
    >>> c = annihilator
    >>> c(0) * c(0).H
    1 - c†(0) c(0)
    >>> c(0) * c(1) + c(1) * c(0)
    0
    >>> b = annihilator("light", "bosons")
    >>> commutator(b, b.H**3)
    3 b†(light)^2
    """

    __slots__ = ("_terms",)
    __hash__ = None

    def __init__(self, value=0):
        value = Num(value)
        self._terms = {((), ()): value} if value else {}

    @classmethod
    def _make(cls, terms):
        self = object.__new__(cls)
        self._terms = {key: c for key, c in terms.items() if c}
        return self

    @staticmethod
    def _of(other):
        if isinstance(other, LadderOperator):
            return other
        try:
            return LadderOperator(other)
        except (TypeError, ValueError):
            return None

    @property
    def terms(self):
        """[(number, labels of the creators, labels of the annihilators)], in the order in which they are written."""
        return [(c, [m[1] for m in left], [m[1] for m in right]) for (left, right), c in self._sorted()]

    def _sorted(self):
        return sorted(self._terms.items(), key=lambda t: (len(t[0][0]) + len(t[0][1]), [mode_order(m) for m in t[0][0]], [mode_order(m) for m in t[0][1]]))

    @property
    def modes(self):
        """The labels of all states that it touches, fermions first."""
        return [m[1] for m in self._modes()]

    def _modes(self):
        return sorted({m for key in self._terms for side in key for m in side}, key=mode_order)

    @property
    def H(self):
        """The adjoint: creators and annihilators change places."""
        out = {}
        for (left, right), c in self._terms.items():
            a, b = (sum(1 for m in side if m[0] == 0) for side in (left, right))
            out[right, left] = c.conjugate() * (-1) ** (a * (a - 1) // 2 + b * (b - 1) // 2)
        return LadderOperator._make(out)

    def is_hermitian(self):
        """Is it its own adjoint, up to rounding errors? Energies and everything else that can be measured are."""
        size = max((abs(c) for c in self._terms.values()), default=0)
        return all(abs(c) <= size * Num(10) ** (5 - Num.precision) or abs(c) <= size * Num("1e-15") for c in (self - self.H)._terms.values())

    def vacuum_mean(self):
        """Its mean in the state without any particle.

        >>> c = annihilator
        >>> (c(0) * c(1) * c(1).H * c(0).H).vacuum_mean()
        1
        """
        return self._terms.get(((), ()), Num(0))

    def conserves_particles(self):
        """Does each product have as many creators as annihilators?"""
        return all(len(left) == len(right) for left, right in self._terms)

    def __add__(self, other):
        other = self._of(other)
        if other is None:
            return NotImplemented
        out = dict(self._terms)
        for key, c in other._terms.items():
            out[key] = out.get(key, 0) + c
        return LadderOperator._make(out)

    __radd__ = __add__

    def __neg__(self):
        return LadderOperator._make({key: -c for key, c in self._terms.items()})

    def __sub__(self, other):
        other = self._of(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._of(other)
        if other is None:
            return NotImplemented
        out = {}
        for (left, right), c in other._terms.items():
            new = self._terms
            for mode in left:
                new = _times_one(new, mode, True)
            for mode in right:
                new = _times_one(new, mode, False)
            for key, d in new.items():
                out[key] = out.get(key, 0) + c * d
        return LadderOperator._make(out)

    def __rmul__(self, other):                              # only numbers come here
        other = self._of(other)
        return NotImplemented if other is None else other * self

    def __truediv__(self, other):
        if isinstance(other, LadderOperator):
            return NotImplemented
        return self * (1 / Num(other))

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("the power must be 0, 1, 2, ...")
        out = LadderOperator(1)
        for _ in range(n):
            out = out * self
        return out

    def __eq__(self, other):
        other = self._of(other)
        return NotImplemented if other is None else self._terms == other._terms

    def __bool__(self):
        return bool(self._terms)

    def __repr__(self):
        if not self._terms:
            return "0"
        out = ""
        for (left, right), c in self._sorted():
            words = []
            for side, mark in ((left, "†"), (right, "")):
                for m in dict.fromkeys(side):
                    label = ", ".join(map(str, m[1])) if isinstance(m[1], tuple) else str(m[1])
                    words.append(f"{'cb'[m[0]]}{mark}({label})" + (f"^{side.count(m)}" if side.count(m) > 1 else ""))
            minus = c.is_real() and c < 0
            size = -c if minus else c
            number = str(size) if size.is_real() or not size.real else f"({size})"
            text = " ".join(([number] if size != 1 or not words else []) + words)
            out += (" - " if minus else " + ") + text if out else ("-" if minus else "") + text
        return out


def annihilator(mode, kind="fermions"):
    """The operator that takes a particle out of a state.

    Parameters
    ----------
    mode : int, str or tuple
        A label for the state, such as 0, "k" or (3, "up").
    kind : str, optional
        "fermions" or "bosons".

    Returns
    -------
    LadderOperator
        It's 0 for a state without a particle, and multiplies by the root of their number for bosons.

    See Also
    --------
    creator : Its adjoint.

    Examples
    --------
    >>> a = annihilator(0, "bosons")
    >>> a * a.H - a.H * a
    1
    >>> annihilator((2, "up")) * creator((1, "up"))
    -c†(1, up) c(2, up)
    """
    hash(mode)
    return LadderOperator._make({((), ((_kind(kind), mode),)): Num(1)})


def creator(mode, kind="fermions"):
    """The operator that puts a particle into a state.

    Parameters
    ----------
    mode : int, str or tuple
        A label for the state.
    kind : str, optional
        "fermions" or "bosons".

    Returns
    -------
    LadderOperator
        The adjoint of the annihilator. Two fermions can't be in the same state, so its square is 0 for them.

    See Also
    --------
    annihilator : Its adjoint.
    number_operator : Both together.

    Examples
    --------
    >>> creator(0) ** 2, creator(0, "bosons") ** 2
    (0, b†(0)^2)
    """
    return annihilator(mode, kind).H


def number_operator(mode, kind="fermions"):
    """The operator that counts the particles in a state.

    Parameters
    ----------
    mode : int, str or tuple
        A label for the state.
    kind : str, optional
        "fermions" or "bosons".

    Returns
    -------
    LadderOperator
        The creator times the annihilator.

    See Also
    --------
    ManyBodySystem.mean : How many there are in a state.

    Examples
    --------
    >>> n = number_operator(0)
    >>> n, n*n == n
    (c†(0) c(0), True)
    >>> m = number_operator(0, "bosons")
    >>> m*m
    b†(0) b(0) + b†(0)^2 b(0)^2
    """
    return creator(mode, kind) * annihilator(mode, kind)


# ----- fermions as spins -----

# products of two operators of one spin: 1, Pauli's z, and the steps up and down
_PRODUCTS = {("z", "z"): [(1, "")], ("z", "+"): [(1, "+")], ("+", "z"): [(-1, "+")], ("z", "-"): [(-1, "-")], ("-", "z"): [(1, "-")],
             ("+", "+"): [], ("-", "-"): [], ("+", "-"): [(Num("0.5"), ""), (Num("0.5"), "z")], ("-", "+"): [(Num("0.5"), ""), (Num("-0.5"), "z")]}


def _strings_times(strings, other):
    out = {}
    for s, c in strings.items():
        for t, d in other.items():
            found = [(c * d, dict(s))]
            for site, b in t:
                new = []
                for f, letters in found:
                    a = letters.get(site, "")
                    for g, both in [(1, b)] if not a else _PRODUCTS[a, b]:
                        changed = dict(letters)
                        changed.pop(site, None)
                        if both:
                            changed[site] = both
                        new.append((f * g, changed))
                found = new
            for f, letters in found:
                key = tuple(sorted(letters.items()))
                out[key] = out.get(key, 0) + f
    return {s: c for s, c in out.items() if c}


def jordan_wigner(operator, modes=None):
    """Writes fermions as spins 1/2, in the way of Jordan and Wigner (1928): a spin up is a particle, and one down is none.

    Parameters
    ----------
    operator : LadderOperator
        Made from fermions.
    modes : list, optional
        The labels in the order in which they become the spins 0, 1, 2, ... By default they are sorted.

    Returns
    -------
    list of tuple
        ``(number, letters, site, site, ...)`` as `SpinModel` takes them. The letter z is the spin along z, with the values 1/2 and -1/2, and + and - turn a spin up and down.

    Raises
    ------
    ValueError
        If there are bosons, or a label is missing.

    See Also
    --------
    SpinModel : Solves the result.
    QuadraticSystem : The reason to go the other way: some chains of spins are free fermions.

    Notes
    -----
    Spins on different places commute, but fermions don't. Therefore each operator gets a factor -2*S_z for all spins before it.

    Examples
    --------
    >>> c = annihilator
    >>> jordan_wigner(c(0).H*c(1) + c(1).H*c(0))
    [(1, '+-', 0, 1), (1, '-+', 0, 1)]
    >>> jordan_wigner(number_operator(0))
    [(0.5, ''), (1, 'z', 0)]
    >>> jordan_wigner(c(2), [0, 1, 2])
    [(4, 'zz-', 0, 1, 2)]
    """
    found = operator._modes()
    if any(m[0] for m in found):
        raise ValueError("only fermions can become spins 1/2")
    modes = [m[1] for m in found] if modes is None else list(modes)
    where = {label: k for k, label in enumerate(modes)}
    if len(where) < len(modes) or any(m[1] not in where for m in found):
        raise ValueError("modes needs each label of the operator, and none twice")
    total = {}
    for (left, right), c in operator._terms.items():
        strings = {(): c}
        for side, letter in ((left, "+"), (right, "-")):
            for m in side:
                k = where[m[1]]
                strings = _strings_times(strings, {tuple((j, "z") for j in range(k)) + ((k, letter),): Num((-1) ** k)})
        for s, d in strings.items():
            total[s] = total.get(s, 0) + d
    out = [(c * 2 ** sum(1 for _, letter in s if letter == "z"), "".join(letter for _, letter in s), *(k for k, _ in s)) for s, c in total.items() if c]
    return sorted(out, key=lambda t: (len(t[1]), t[2:], t[1]))
