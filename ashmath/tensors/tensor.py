"""Tensors of numbers, with any number of dimensions."""

from ..core.num import Num
from ..core.dual import _Dual
from ..core.expressions import Expr
from ..core.matrix import Matrix, _products
from ..core.vector import Vector

__all__ = ["Tensor", "tensor_product", "contract", "einsum", "levi_civita"]


# ---------------------------------------------------------------------------
# A Tensor is a box of numbers: a list, a table, a list of tables, ... Its
# entries are kept in one flat tuple, the last index changing fastest.
#
# TensorField (in fields.py) has formulas instead of numbers. Both turn into
# {index: entry}, without the zeros, for the work they share.
# ---------------------------------------------------------------------------

def _flatten(x, make):
    """(shape, flat list of entries) of nested lists, a Vector, a Matrix or a Tensor."""
    if isinstance(x, Tensor):
        return x.shape, [make(c) for c in x._entries]
    if not isinstance(x, (list, tuple, Vector, Matrix)):
        return (), [make(x)]
    parts = [_flatten(c, make) for c in x]
    if not parts:
        raise ValueError("a tensor can't have an empty part")
    if any(shape != parts[0][0] for shape, _ in parts):
        raise ValueError("all parts of a tensor must have the same shape")
    return (len(parts),) + parts[0][0], [c for _, entries in parts for c in entries]


def _indices(shape):
    """Every index of a tensor of this shape, in order."""
    out = [()]
    for n in shape:
        out = [i + (k,) for i in out for k in range(n)]
    return out


def _nested(shape, entries, show):
    """The entries as text, in nested brackets."""
    if not shape:
        return show(entries[0])
    step = len(entries) // shape[0]
    return "[" + ", ".join(_nested(shape[1:], entries[k * step:(k + 1) * step], show)
                           for k in range(shape[0])) + "]"


def _entry(c):
    return c if isinstance(c, (Num, _Dual, Expr)) else Num(c)


def _is_zero(c):
    if isinstance(c, Expr):
        return c.op == "c" and not c.args[0]
    return not isinstance(c, _Dual) and not c


def _place(i, rank):
    """Index position i, counted from the end if it's negative."""
    if isinstance(i, bool) or not isinstance(i, int) or not -rank <= i < rank:
        raise ValueError(f"there is no index number {i!r}: this tensor has {rank}, "
                         f"counted from 0")
    return i % rank


def _order_of(order, rank):
    """The new order of the indices, checked. None turns it around."""
    if not order:
        return tuple(range(rank))[::-1]
    if len(order) == 1 and isinstance(order[0], (list, tuple)):
        order = order[0]
    order = tuple(_place(i, rank) for i in order)
    if sorted(order) != list(range(rank)):
        raise ValueError(f"give each of the {rank} indices once, like transpose(1, 0)")
    return order


def _reorder(parts, order):
    """What was index order[k] becomes index k."""
    return {tuple([i[k] for k in order]): c for i, c in parts.items()}


def _orders(places):
    """Every order of these places, with 1 or -1: is it an even or an odd one?"""
    if not places:
        return [((), 1)]
    return [((p,) + rest, sign * (-1) ** k) for k, p in enumerate(places)
            for rest, sign in _orders(places[:k] + places[k + 1:])]


def _sorted_sign(index):
    """(the index in order, 1 or -1 for how), or (None, 0) if one appears twice."""
    if len(set(index)) < len(index):
        return None, 0
    swaps = sum(a > b for k, a in enumerate(index) for b in index[k + 1:])
    return tuple(sorted(index)), -1 if swaps % 2 else 1


def _wedged(a, b):
    """The wedge product of two antisymmetric tensors, given as {index: entry} for
    the indices that go up, like [0, 2]. The others follow from these."""
    out = {}
    for i, p in a.items():
        for j, q in b.items():
            key, sign = _sorted_sign(i + j)
            if key is not None and p and q:
                term = p * q if sign == 1 else -(p * q)
                out[key] = out[key] + term if key in out else term
    return out


def _averaged(tensor, places, signed):
    """tensor averaged over every order of the indices at these places, which
    makes it symmetric in them, or antisymmetric if signed."""
    rank = tensor.rank
    if len(places) == 1 and isinstance(places[0], (list, tuple)):
        places = places[0]
    places = tuple(_place(i, rank) for i in places) or tuple(range(rank))
    if len(set(places)) != len(places):
        raise ValueError("name each index once")
    total, count = None, 0
    for order, sign in _orders(places):
        whole = list(range(rank))
        for i, k in zip(places, order):
            whole[i] = k
        part = tensor.transpose(*whole) if rank else tensor
        total = part if total is None else total - part if signed and sign < 0 else total + part
        count += 1
    return total / count


def _read_spec(spec, ranks):
    """The letters of each tensor and of the answer, from "ij,jk->ik"."""
    if not isinstance(spec, str):
        raise TypeError('einsum needs text first, like einsum("ij,jk->ik", A, B)')
    left, arrow, right = spec.replace(" ", "").partition("->")
    groups = left.split(",")
    if len(groups) != len(ranks):
        raise ValueError(f"{spec!r} is for {len(groups)} tensors, not {len(ranks)}")
    for letters, rank in zip(groups, ranks):
        if len(letters) != rank:
            raise ValueError(f"{letters!r} has {len(letters)} letters, but that tensor has "
                             f"{rank} indices")
        if letters and not letters.isalpha():
            raise ValueError("name the indices with letters")
    used = "".join(groups)
    if not arrow:
        right = "".join(sorted(c for c in set(used) if used.count(c) == 1))
    if len(set(right)) != len(right) or any(c not in used for c in right):
        raise ValueError("after the arrow, give letters from before it, each once")
    return groups, right


def _einsum(groups, right, tensors, one):
    """The sum as {index: entry}, for tensors given as {index: entry}."""
    letters, total = "", {(): one}
    for k, (names, parts) in enumerate(zip(groups, tensors)):
        fresh = "".join(c for i, c in enumerate(names) if c not in letters and c not in names[:i])
        if k and len(set(names)) == len(names):
            product = _by_matrices(letters, total, names, parts, right + "".join(groups[k + 1:]))
            if product:
                letters, total = product
                continue
        shared = [c for c in letters if c in names]
        table = {}
        for index, value in parts.items():
            at = {}
            if all(at.setdefault(c, i) == i for c, i in zip(names, index)):   # a[i, i]
                table.setdefault(tuple(at[c] for c in shared), []).append(
                    (tuple(at[c] for c in fresh), value))
        later = right + "".join(groups[k + 1:])
        every = letters + fresh
        keep = [i for i, c in enumerate(every) if c in later]
        where = [letters.index(c) for c in shared]
        out = {}
        for index, value in total.items():
            for extra, other in table.get(tuple(index[i] for i in where), ()):
                whole = index + extra
                key, term = tuple(whole[i] for i in keep), value * other
                out[key] = out[key] + term if key in out else term
        letters, total = "".join(every[i] for i in keep), out
    return _reorder(total, [letters.index(c) for c in right])


def _by_matrices(letters, a, names, b, later):
    """One step of _einsum as products of matrices, which run in C++: (letters, sum).
    None if that isn't possible, or if there is too little to add up."""
    summed = [c for c in letters if c in names and c not in later]
    if not summed or len(a) * len(b) < 5000:
        return None
    if not all(type(c) is Num for part in (a, b) for c in part.values()):
        return None
    both = [c for c in letters if c in names and c in later]
    sides = []
    for own, parts in ((letters, a), (names, b)):
        free = [i for i, c in enumerate(own) if c not in summed and c not in both]
        if not all(own[i] in later for i in free):
            return None                                # a sum over one tensor alone
        at, along = [own.index(c) for c in both], [own.index(c) for c in summed]
        tables = {}                                    # one for each value of `both`
        for index, value in parts.items():
            table = tables.setdefault(tuple([index[i] for i in at]), {})
            table.setdefault(tuple([index[i] for i in free]), {})[tuple([index[i] for i in along])] = value
        sides.append((tables, "".join(own[i] for i in free)))
    (left, first), (right, second) = sides
    zero, out = Num(0), {}
    for key, rows in left.items():
        columns = right.get(key)
        if not columns:
            continue
        middle = sorted({m for row in rows.values() for m in row} & {m for c in columns.values() for m in c})
        if not middle:
            continue
        product = _products([[row.get(m, zero) for m in middle] for row in rows.values()],
                            [[column.get(m, zero) for column in columns.values()] for m in middle])
        for i, values in zip(rows, product):
            for j, value in zip(columns, values):
                if value:
                    out[key + i + j] = value
    return "".join(both) + first + second, out


class Tensor:
    """A tensor of numbers, with any number of indices.

    Parameters
    ----------
    entries : list, Vector, Matrix or Tensor
        The numbers, as lists inside lists. All parts must have the same shape.

    Raises
    ------
    ValueError
        If the parts have different shapes, or one is empty.

    See Also
    --------
    TensorField : A tensor that changes from point to point.
    tensor_product, contract, einsum : Multiply tensors.
    Matrix : A tensor with two indices.

    Notes
    -----
    .shape says how large each index is, and .rank how many indices there are. ``T[0, 1, 1]`` is a
    number, and ``T[0]`` the part with first index 0. ``S + T``, ``2*T`` and ``S == T`` work as you
    expect.

    ``T(u, v, w)`` uses T as a map of 3 vectors to a number. ``T(None, v, w)`` leaves u open and
    gives a Vector.

    You can use a Vector or Matrix wherever a tensor is needed. ``Vector(*T)`` and ``Matrix(T)`` go
    back.

    Examples
    --------
    >>> T = Tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    >>> T.shape
    (2, 2, 2)
    >>> T[0, 1, 1]
    Num('4')
    >>> T[0]
    Tensor([[1, 2], [3, 4]])
    >>> T(Vector(1, 0), Vector(0, 1), Vector(1, 1))
    Num('7')
    """

    __slots__ = {"shape": "How many numbers there are along each index.", "_entries": None}

    def __init__(self, entries):
        self.shape, entries = _flatten(entries, _entry)
        self._entries = tuple(entries)

    @staticmethod
    def _make(shape, entries):
        T = object.__new__(Tensor)
        T.shape, T._entries = tuple(shape), tuple(entries)
        return T

    @staticmethod
    def _from_parts(shape, parts):
        zero = Num(0)
        return Tensor._make(shape, [parts.get(i, zero) for i in _indices(shape)])

    @staticmethod
    def zeros(*shape):
        """The tensor of this shape with only zeros."""
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in shape):
            raise ValueError("the sizes must be whole numbers, 1 or more")
        return Tensor._from_parts(shape, {})

    @staticmethod
    def from_map(f, *sizes):
        """The tensor of a map that is linear in each of its vectors. Say how many
        numbers each vector has:

            T = Tensor.from_map(cross, 3, 3)
            T(None, v, w)                                  # cross(v, w)
            Tensor.from_map(lambda u, v: dot(u, v), 3, 3)  # the unit matrix

        If f gives a Vector, Matrix or Tensor, its indices come first.
        """
        if not sizes or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in sizes):
            raise ValueError("give the size of each vector, like Tensor.from_map(cross, 3, 3)")
        units = [[Vector([1 if i == k else 0 for i in range(n)]) for k in range(n)] for n in sizes]
        parts, shape = {}, None
        for index in _indices(sizes):
            value = _as_tensor(f(*[unit[k] for unit, k in zip(units, index)]))
            if shape not in (None, value.shape):
                raise ValueError("the map must always give the same shape")
            shape = value.shape
            parts.update({i + index: c for i, c in value._parts().items()})
        T = Tensor._from_parts(shape + tuple(sizes), parts)
        for shift in (2, 5):                               # is it really linear in each?
            test = [Vector([(shift * (k + 1) + 3 * i * i + i) % 7 + 2 for i in range(n)])
                    for k, n in enumerate(sizes)]
            ours, right = _as_tensor(T(*[None] * len(shape), *test)), _as_tensor(f(*test))
            size = max([abs(c) for c in right._entries] + [Num(1)])
            if any(abs(a - b) > size * Num(10) ** (8 - Num.precision)
                   for a, b in zip(ours._entries, right._entries)):
                raise ValueError("this map isn't linear in each of its vectors")
        return T

    def _parts(self):
        return {i: c for i, c in zip(_indices(self.shape), self._entries) if not _is_zero(c)}

    @property
    def rank(self):
        """How many indices it has."""
        return len(self.shape)

    def __len__(self):
        if not self.shape:
            raise TypeError("a tensor of rank 0 has no parts")
        return self.shape[0]

    def __iter__(self):
        return (self[k] for k in range(len(self)))

    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        if len(index) > self.rank:
            raise IndexError(f"{len(index)} indices for a tensor of rank {self.rank}")
        start, step = 0, len(self._entries)
        for i, n in zip(index, self.shape):
            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError("the indices must be whole numbers")
            if not -n <= i < n:
                raise IndexError(f"index {i} is outside a dimension of size {n}")
            step //= n
            start += i % n * step
        if len(index) == self.rank:
            return self._entries[start]
        return Tensor._make(self.shape[len(index):], self._entries[start:start + step])

    def __repr__(self):
        return f"Tensor({_nested(self.shape, self._entries, str)})"

    __str__ = __repr__

    def __eq__(self, other):
        if not isinstance(other, (Tensor, Vector, Matrix)):
            return NotImplemented
        other = _as_tensor(other)
        return self.shape == other.shape and all(a == b for a, b in zip(self._entries, other._entries))

    __hash__ = None

    # ---- arithmetic ----

    def _with(self, other, how):
        if not isinstance(other, (Tensor, Vector, Matrix)):
            return NotImplemented
        other = _as_tensor(other)
        if other.shape != self.shape:
            raise ValueError(f"these tensors have different shapes: {self.shape} and {other.shape}")
        return Tensor._make(self.shape, [how(a, b) for a, b in zip(self._entries, other._entries)])

    def __add__(self, other):
        return self._with(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._with(other, lambda a, b: a - b)

    def __neg__(self):
        return Tensor._make(self.shape, [-c for c in self._entries])

    def __pos__(self):
        return self

    def __mul__(self, k):
        if isinstance(k, (Tensor, Vector, Matrix)):
            raise TypeError("use tensor_product(), contract() or einsum() to multiply tensors")
        if not isinstance(k, (int, float, complex, str, Num, _Dual, Expr)):
            return NotImplemented
        k = _entry(k)
        return Tensor._make(self.shape, [k * c for c in self._entries])

    __rmul__ = __mul__

    def __truediv__(self, k):
        if not isinstance(k, (int, float, complex, str, Num, _Dual, Expr)):
            return NotImplemented
        k = _entry(k)
        return Tensor._make(self.shape, [c / k for c in self._entries])

    def __call__(self, *vectors):
        """The tensor as a map that is linear in each vector: the sum of T[i, j, ...] *
        u[i] * v[j] * ... None leaves an index open."""
        if len(vectors) != self.rank:
            raise TypeError(f"this takes {self.rank} vectors (or None), not {len(vectors)}")
        letters = [chr(97 + k) for k in range(self.rank)]
        given = [(c, v if isinstance(v, Vector) else Vector(v))
                 for c, v in zip(letters, vectors) if v is not None]
        right = "".join(c for c, v in zip(letters, vectors) if v is None)
        out = einsum(",".join(["".join(letters)] + [c for c, _ in given]) + "->" + right,
                     self, *[v for _, v in given])
        return Vector(*out) if len(right) == 1 else out

    # ---- its indices ----

    def unfold(self, *places):
        """A Matrix with the entries of the tensor. The indices at these places give
        the row, and the others the column: T.unfold(0), T.unfold(0, 2)."""
        places = [_place(i, self.rank) for i in places]
        if len(set(places)) != len(places):
            raise ValueError("name each index once")
        rest = [i for i in range(self.rank) if i not in places]
        turned = self.transpose(*places, *rest) if self.rank > 1 else self
        columns = 1
        for i in rest:
            columns *= self.shape[i]
        entries = turned._entries
        return Matrix([entries[k:k + columns] for k in range(0, len(entries), columns)])

    def transpose(self, *order):
        """The indices in another order: transpose(2, 0, 1) puts index 2 first.
        Without an order, they are turned around."""
        order = _order_of(order, self.rank)
        parts = dict(zip(_indices(self.shape), self._entries))
        return Tensor._from_parts([self.shape[k] for k in order], _reorder(parts, order))

    @property
    def T(self):
        """The tensor with its indices in the opposite order."""
        return self.transpose()

    def contract(self, i=0, j=1):
        """The sum over equal values of indices i and j."""
        return contract(self, i, j)

    def symmetric(self, *places):
        """The part that stays the same when two indices are swapped: the average
        over every order of all the indices, or of those at these places."""
        return _averaged(self, places, False)

    def antisymmetric(self, *places):
        """The part that changes sign when two indices are swapped: the average,
        with signs, over every order of all the indices, or of those at these places."""
        return _averaged(self, places, True)


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def _fields_among(tensors):
    """Are these tensor fields, not tensors of numbers?"""
    from .fields import TensorField
    return any(isinstance(T, TensorField) for T in tensors)


def tensor_product(*tensors):
    """The tensor product: every entry of one tensor times every entry of the next.

    Parameters
    ----------
    *tensors : Tensor, Vector, Matrix or TensorField
        The tensors. Fields only go together with fields.

    Returns
    -------
    Tensor or TensorField
        The product. The indices of the first tensor come first.

    Raises
    ------
    TypeError
        If there are no tensors, or you mix fields and numbers.

    See Also
    --------
    einsum : Any other product.
    kron : The same numbers in one big matrix.

    Examples
    --------
    >>> tensor_product(Vector(1, 2), Vector(3, 4))
    Tensor([[3, 4], [6, 8]])
    """
    if not tensors:
        raise TypeError("tensor_product needs at least one tensor")
    if _fields_among(tensors):
        from .fields import _field_product
        return _field_product(tensors)
    out = _as_tensor(tensors[0])
    for T in tensors[1:]:
        T = _as_tensor(T)
        out = Tensor._make(out.shape + T.shape, [a * b for a in out._entries for b in T._entries])
    return out


def contract(T, i=0, j=1):
    """Add up a tensor over two of its indices, where they are equal.

    Parameters
    ----------
    T : Tensor, Matrix or TensorField
        The tensor.
    i, j : int, optional
        Which two indices, counted from 0. In a TensorField one must be up and the other down.

    Returns
    -------
    Tensor, Num, TensorField or function
        A tensor with two indices fewer. If none are left, it is a number, or a function for a
        field.

    Raises
    ------
    ValueError
        If i and j are the same, or those indices don't have the same size.

    See Also
    --------
    einsum : Sums over more indices.
    Matrix.trace : The trace of a matrix.

    Examples
    --------
    >>> contract(Matrix([[1, 2], [3, 4]]), 0, 1)
    Num('5')
    """
    if _fields_among([T]):
        return T.contract(i, j)
    T = _as_tensor(T)
    i, j = _place(i, T.rank), _place(j, T.rank)
    if i == j:
        raise ValueError("contract needs two different indices")
    if T.shape[i] != T.shape[j]:
        raise ValueError(f"these indices have different sizes: {T.shape[i]} and {T.shape[j]}")
    out = {}
    for index, c in T._parts().items():
        if index[i] == index[j]:
            key = tuple(v for k, v in enumerate(index) if k not in (i, j))
            out[key] = out[key] + c if key in out else c
    left = Tensor._from_parts([n for k, n in enumerate(T.shape) if k not in (i, j)], out)
    return left if left.shape else left._entries[0]


def einsum(spec, *tensors):
    """Sums of products of tensors, written with a letter for each index.

    Parameters
    ----------
    spec : str
        The indices of each tensor, and after an arrow those of the answer, like "ij,jk->ik".
        Letters that aren't after the arrow are summed over.
    *tensors : Tensor, Vector, Matrix or TensorField
        The tensors, in the same order.

    Returns
    -------
    Tensor, Num, TensorField or function
        The answer.

    Raises
    ------
    ValueError
        If the letters don't fit the tensors.
    TypeError
        If spec isn't text.

    See Also
    --------
    tensor_product, contract : Do one step of this.

    Notes
    -----
    Without an arrow, the letters that appear once are kept, in alphabetical order. numpy has the
    same function.

    With TensorFields, a letter that is summed over must appear twice, once up and once down.

    Examples
    --------
    The matrix product:

    >>> A = Matrix([[1, 2], [3, 4]])
    >>> einsum("ij,jk->ik", A, A)
    Tensor([[7, 10], [15, 22]])

    The trace, and a tensor product:

    >>> einsum("ii->", A)
    Num('5')
    >>> einsum("i,j->ij", Vector(1, 2), Vector(3, 4))
    Tensor([[3, 4], [6, 8]])
    """
    if _fields_among(tensors):
        from .fields import _field_einsum
        return _field_einsum(spec, tensors)
    tensors = [_as_tensor(T) for T in tensors]
    groups, right = _read_spec(spec, [T.rank for T in tensors])
    sizes = {}
    for letters, T in zip(groups, tensors):
        for c, n in zip(letters, T.shape):
            if sizes.setdefault(c, n) != n:
                raise ValueError(f"index {c!r} has different sizes: {sizes[c]} and {n}")
    out = _einsum(groups, right, [T._parts() for T in tensors], Num(1))
    out = Tensor._from_parts([sizes[c] for c in right], out)
    return out if right else out._entries[0]


def levi_civita(n):
    """The Levi-Civita symbol with n indices.

    Parameters
    ----------
    n : int
        How many indices, from 1 to 7.

    Returns
    -------
    Tensor
        1 where the indices are an even order of 0, 1, ..., n - 1, -1 where they are an odd one,
        and 0 where two are equal.

    Raises
    ------
    ValueError
        If n isn't a whole number from 1 to 7.

    See Also
    --------
    cross : The cross product.
    det : The determinant is a sum with these signs.

    Examples
    --------
    >>> levi_civita(2)
    Tensor([[0, 1], [-1, 0]])

    The cross product:

    >>> einsum("ijk,j,k->i", levi_civita(3), Vector(1, 2, 3), Vector(4, 5, 6))
    Tensor([-3, 6, -3])
    >>> cross(Vector(1, 2, 3), Vector(4, 5, 6))
    Vector(-3, 6, -3)
    """
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 7:
        raise ValueError("n must be a whole number from 1 to 7")
    return Tensor._from_parts((n,) * n, {i: Num(sign) for i, sign in _orders(tuple(range(n)))})
