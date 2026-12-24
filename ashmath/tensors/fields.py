"""Tensor fields: tensors whose components are formulas in the coordinates."""

from ..core.state import _naming, _tracing
from ..core.num import Num
from ..core.expressions import (
    Expr, _arity, _as_expr, _CantWrite, _choices, _evaluate, _Formula, _replaced, _s_neg, _var_names)
from ..core.matrix import Matrix
from ..core.vector import Vector, _is_function
from ..calculus.derivatives import _Unprintable
from ..calculus.vector_calculus import VectorField
from .polynomials import _p_key, _p_times
from .quotients import _Ring
from .tensor import (
    Tensor, _averaged, _einsum, _flatten, _indices, _nested, _order_of, _place, _read_spec, _reorder)

__all__ = ["TensorField", "lie_derivative"]


# ---------------------------------------------------------------------------
# The components are kept as {index: _Quotient}, without the zeros, all in the
# same _Ring. Fields that meet are first brought into one ring.
#
# The first variables are the coordinates, one for each value of an index.
# Any after that, like the mass M of a black hole, are constants.
# ---------------------------------------------------------------------------

def _written_out(f, what):
    """(shape, formulas, names) of a function that returns numbers in nested lists."""
    if isinstance(f, _Formula):
        return (), [f.tree], f.vars
    if isinstance(f, _Unprintable) or not _is_function(f):
        raise TypeError(f"{what} needs a function of the coordinates that can be written as a formula")
    if isinstance(f, VectorField):
        names, count = list(f.names), len(f)
    else:
        names, count = _var_names(f), _arity(f)
    _tracing[0] += 1
    _naming[0] += 1
    try:
        shape, trees = _flatten(f(*[Expr("x", k) for k in range(count)]), _as_expr)
    except _CantWrite:
        raise ValueError(f"{what} needs formulas: the function can't use an if statement or "
                         f"a comparison on its variables") from None
    finally:
        _tracing[0] -= 1
        _naming[0] -= 1
    if any(t is None for t in trees):
        raise TypeError("the function must return numbers")
    return shape, trees, names


def _renumbered(t, places, memo):
    """Formula t with variable k as variable places[k]."""
    if id(t) not in memo:
        if t.op == "x":
            new = Expr("x", places[t.args[0]])
        else:
            new = Expr(t.op, *[_renumbered(a, places, memo) if isinstance(a, Expr) else a
                               for a in t.args])
        memo[id(t)] = t, new
    return memo[id(t)][1]


def _joined_names(n, all_names):
    """The coordinates of the first, then every constant that any of them has."""
    names = list(all_names[0])
    for other in all_names[1:]:
        if len(other) < n:
            raise ValueError(f"there are {n} coordinates, but a function here takes only "
                             f"{len(other)}: {', '.join(other)}")
        names += [c for c in other[n:] if c not in names[n:]]
    if len(set(names)) != len(names):
        raise ValueError(f"a coordinate and a constant have the same name: {', '.join(names)}")
    return names


def _together(fields, room=False):
    """These fields again, all with the same variables and the same ring. With
    room, one where they can be differentiated even if they hold unknown functions."""
    first = fields[0]
    n = first.dimension
    if any(F.dimension != n for F in fields):
        raise ValueError("these have different numbers of coordinates: "
                         + " and ".join(str(F.dimension) for F in fields))
    if all(F._ring is first._ring and F.names[n:] == first.names[n:] for F in fields) \
            and (not room or all(F._ring.has_room(F._parts.values()) for F in fields)):
        return fields
    names = _joined_names(n, [F.names for F in fields])
    trees = []
    for F in fields:
        places = list(range(n)) + [names.index(c) for c in F.names[n:]]
        memo = {}
        trees.append({i: _renumbered(t, places, memo) for i, t in F._trees().items()})
    ring = None
    for F in fields:
        if F.names[n:] == names[n:] and F._ring.holds([t for part in trees for t in part.values()]) \
                and (not room or all(G._ring is not F._ring or F._ring.has_room(G._parts.values()) for G in fields)):
            ring = F._ring
            break
    if ring is None:
        ring = _Ring(len(names), [t for part in trees for t in part.values()])
    return [F if F._ring is ring else
            F._like({i: ring.quotient(t) for i, t in part.items()}, names=names, ring=ring)
            for F, part in zip(fields, trees)]


class TensorField:
    """A tensor whose components are formulas in the coordinates.

    Parameters
    ----------
    f : function
        A function of the coordinates that returns the components, as lists inside lists, a
        Vector, a Matrix or a Tensor. Variables after the coordinates are constants.
    positions : str, optional
        A letter for each index: "u" if it is up, as in a vector, and "d" if it is down, as in a
        gradient. You can leave it out for a vector.

    Raises
    ------
    ValueError
        If the sizes, the positions or the names don't fit, or f can't be written as formulas.
    TypeError
        If positions is left out for more than one index.

    See Also
    --------
    Metric : Takes derivatives of fields and moves indices up and down.
    VectorField : For curl and divergence in ordinary space.
    DifferentialForm : Fields that you can integrate.

    Notes
    -----
    Call it to get its value at a point, a Tensor. ``T[0, 1]`` or ``T["x", "y"]`` is one component
    as a formula, and T.nonzero() has those that aren't 0. You can add fields, and multiply them by
    a number or a function. ``S == T`` says if the formulas are the same.

    Examples
    --------
    >>> V = TensorField(lambda x, y: [x*y, x**2])
    >>> V
    lambda x, y: Tensor([x*y, x**2])
    >>> V(1, 2)
    Tensor([2, 1])
    >>> T = TensorField(lambda x, y: [[x, 0], [y, x*y]], "ud")
    >>> T["y", "x"]
    lambda x, y: y
    >>> T.contract(0, 1)
    lambda x, y: x*(y + 1)
    """

    def __init__(self, f, positions=None):
        if isinstance(f, TensorField):
            f, positions = f._as_function(), positions or f.positions
        shape, trees, names = _written_out(f, "TensorField")
        if not shape:
            raise ValueError("a tensor field needs at least one index; for a single number, "
                             "use the function itself")
        n = shape[0]
        if any(size != n for size in shape):
            raise ValueError(f"every index must have the same size, not {shape}")
        if n > len(names):
            raise ValueError(f"an index has {n} values, but there are only {len(names)} coordinates")
        if positions is None and len(shape) == 1:
            positions = "u"
        if positions is None:
            raise TypeError('say which indices are up and which are down, like TensorField(f, "ud")')
        if not isinstance(positions, str) or set(positions) - {"u", "d"}:
            raise ValueError('the positions are text with a "u" or "d" for each index, like "ud"')
        if len(positions) != len(shape):
            raise ValueError(f"{positions!r} is for {len(positions)} indices, but the function "
                             f"returns {len(shape)}")
        if len(set(names)) != len(names):
            raise ValueError("the variables need different names")
        ring = _Ring(len(names), trees)
        parts = {i: ring.quotient(t) for i, t in zip(_indices(shape), trees)}
        self._set(n, names, positions, ring, parts)

    def _set(self, n, names, positions, ring, parts, label=None):
        self.dimension, self.names, self.positions = n, tuple(names), positions
        self._ring, self._label, self._formulas = ring, label, None
        self._parts = {i: q for i, q in parts.items() if q}

    @staticmethod
    def _make(n, names, positions, ring, parts, label=None):
        T = object.__new__(TensorField)
        T._set(n, names, positions, ring, parts, label)
        return T

    def _like(self, parts, positions=None, names=None, ring=None):
        return TensorField._make(self.dimension, names or self.names,
                                 self.positions if positions is None else positions,
                                 ring or self._ring, parts, self._label)

    def _trees(self):
        """{index: formula} for the components that aren't 0."""
        if self._formulas is None:
            memo = {}
            self._formulas = {}
            for i, q in self._parts.items():
                key = _p_key(q.top), _p_key(q.bottom)
                if key not in memo:
                    t = memo[key] = self._ring.formula(q)      # often -q is there too
                    memo[_p_key(_p_times(q.top, -1)), key[1]] = _s_neg(t)
                self._formulas[i] = memo[key]
        return self._formulas

    def _as_function(self):
        def f(*x):
            return self(*x)
        f._names = list(self.names)
        return f

    @property
    def coordinates(self):
        """The names of the coordinates."""
        return self.names[:self.dimension]

    @property
    def constants(self):
        """The names of the variables that are constants."""
        return self.names[self.dimension:]

    @property
    def rank(self):
        """How many indices it has."""
        return len(self.positions)

    @property
    def shape(self):
        """How large each index is."""
        return (self.dimension,) * self.rank

    # ---- looking inside ----

    def _index(self, index):
        index = index if isinstance(index, tuple) else (index,)
        if len(index) != self.rank:
            raise IndexError(f"give all {self.rank} indices")
        out = []
        for i in index:
            if isinstance(i, str):
                if i not in self.coordinates:
                    raise IndexError(f"{i!r} isn't one of the coordinates {', '.join(self.coordinates)}")
                i = self.coordinates.index(i)
            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError("the indices must be whole numbers or names of coordinates")
            if not -self.dimension <= i < self.dimension:
                raise IndexError(f"index {i} is outside a dimension of size {self.dimension}")
            out.append(i % self.dimension)
        return tuple(out)

    def __getitem__(self, index):
        return _Formula(self._trees().get(self._index(index), _as_expr(0)), self.names)

    def nonzero(self):
        """{index: formula} for the components that aren't 0."""
        return {i: _Formula(t, self.names) for i, t in sorted(self._trees().items())}

    def is_zero(self):
        """Are all the components 0?"""
        return not self._parts

    def __call__(self, *x):
        if len(x) == 1 and isinstance(x[0], Vector):
            x = tuple(x[0])
        if len(x) != len(self.names):
            raise TypeError(f"this takes {len(self.names)} numbers ({', '.join(self.names)}), "
                            f"not {len(x)}")
        return Tensor._from_parts(self.shape, _values(self._trees(), x))

    def __repr__(self):
        names = ", ".join(self.names)
        trees = self._trees()
        if self.rank <= 2 and not self._label:
            entries = [_Formula(trees.get(i, _as_expr(0)), self.names).text for i in _indices(self.shape)]
            return f"lambda {names}: Tensor({_nested(self.shape, entries, str)})"
        what = self._label or f"Tensor field with indices {self.positions}"
        if not trees:
            return f"{what} in {names}: all 0"
        lines = [f"    [{', '.join(self.names[k] for k in i)}] = {_Formula(t, self.names).text}"
                 for i, t in sorted(trees.items())]
        if len(lines) > 100:
            lines[100:] = [f"    and {len(lines) - 100} more: see nonzero()"]
        return f"{what} in {names} (the rest are 0):\n" + "\n".join(lines)

    __str__ = __repr__

    def replace(self, **functions):
        """This field with real functions in place of unknown ones, see UnknownFunction:
        T.replace(a=lambda t: t**2)."""
        trees = self._trees()
        choices, memo = _choices(functions, trees.values()), {}
        trees = {i: _replaced(t, choices, memo) for i, t in trees.items()}
        ring = _Ring(len(self.names), trees.values())
        return self._like({i: ring.quotient(t) for i, t in trees.items()}, ring=ring)

    # ---- arithmetic ----

    def _tensor(self):
        """This field, unless it's one like the Christoffel symbols."""
        if self._label:
            raise TypeError(f"{self._label} aren't a tensor, so this has no meaning for them")
        return self

    def _with(self, other, sign):
        if isinstance(other, VectorField):
            other = TensorField(other)
        if not isinstance(other, TensorField):
            return NotImplemented
        if other.positions != self.positions:
            raise ValueError(f"the indices of these fields are at different positions: "
                             f"{self.positions} and {other.positions}")
        a, b = _together([self, other])
        out = dict(a._parts)
        for i, q in b._parts.items():
            out[i] = out.get(i, a._ring.zero).__add__(q, sign)
        return a._like(out)

    def __add__(self, other):
        return self._with(other, 1)

    def __sub__(self, other):
        return self._with(other, -1)

    def __eq__(self, other):
        if not isinstance(other, TensorField):
            return NotImplemented
        return (self.positions == other.positions and self.dimension == other.dimension
                and not (self - other)._parts)

    __hash__ = None

    def __neg__(self):
        return self._like({i: -q for i, q in self._parts.items()})

    def __pos__(self):
        return self

    def _scaled(self, k, divide):
        if isinstance(k, (TensorField, VectorField, Tensor, Vector, Matrix)):
            raise TypeError("use tensor_product(), contract() or einsum() to multiply tensors")
        if not _is_function(k):
            if not isinstance(k, (int, float, complex, str, Num)):
                return NotImplemented
            tree = _as_expr(Num(k))
            k = _Formula(tree, self.names)
        a, b = _together([self, _scalar(k, self.dimension)])
        k = b._parts.get((), a._ring.zero)
        if divide and not k:
            raise ZeroDivisionError("division by zero")
        return a._like({i: q / k if divide else q * k for i, q in a._parts.items()})

    def __mul__(self, k):
        return self._scaled(k, False)

    __rmul__ = __mul__

    def __truediv__(self, k):
        return self._scaled(k, True)

    # ---- its indices ----

    def transpose(self, *order):
        """The indices in another order: transpose(2, 0, 1) puts index 2 first.
        Without an order, they are turned around."""
        order = _order_of(order, self.rank)
        return self._like(_reorder(self._parts, order), "".join(self.positions[k] for k in order))

    def contract(self, i=0, j=1):
        """The sum over equal values of indices i and j, one up and the other down."""
        i, j = _place(i, self.rank), _place(j, self.rank)
        if i == j:
            raise ValueError("contract needs two different indices")
        letters = [chr(97 + k) for k in range(self.rank)]
        letters[j] = letters[i]
        right = "".join(c for k, c in enumerate(letters) if k not in (i, j))
        return _field_einsum("".join(letters) + "->" + right, [self])

    def _same_positions(self, places):
        if len(places) == 1 and isinstance(places[0], (list, tuple)):
            places = places[0]
        places = [_place(i, self.rank) for i in places] or range(self.rank)
        if len({self.positions[i] for i in places}) > 1:
            raise ValueError("only indices that are all up or all down can be swapped")

    def symmetric(self, *places):
        """The part that stays the same when two indices are swapped: the average
        over every order of all the indices, or of those at these places."""
        self._same_positions(places)
        return _averaged(self, places, False)

    def antisymmetric(self, *places):
        """The part that changes sign when two indices are swapped: the average,
        with signs, over every order of all the indices, or of those at these places."""
        self._same_positions(places)
        return _averaged(self, places, True)


def _values(trees, x):
    """The values of {index: formula} for these variables."""
    x = [v if isinstance(v, Expr) or hasattr(v, "eps") else Num(v) for v in x]
    memo = {}
    return {i: _evaluate(t, x, memo) for i, t in trees.items()}


def _scalar(f, n):
    """A function of the coordinates as a field without indices."""
    if isinstance(f, (int, float, complex, Num)):
        value = _as_expr(f)
        f = _Formula(value, [f"x{i}" for i in range(n)])
    shape, trees, names = _written_out(f, "this")
    if shape:
        raise TypeError("expected a function that returns one number")
    if len(names) < n:
        raise ValueError(f"there are {n} coordinates, but the function takes only {len(names)}")
    ring = _Ring(len(names), trees)
    return TensorField._make(n, names, "", ring, {(): ring.quotient(trees[0])})


def _as_field(T, n):
    """T, a TensorField, VectorField, Metric or function, as a field in n coordinates."""
    from .metric import Metric
    if isinstance(T, Metric):
        T = T.tensor()
    if isinstance(T, VectorField):
        T = TensorField(T)
    if isinstance(T, (Vector, Tensor, Matrix, list, tuple)):
        raise TypeError("this needs a TensorField, like TensorField(lambda x, y: [x*y, x**2])")
    return T._tensor() if isinstance(T, TensorField) else _scalar(T, n)


def _answer(field):
    """field, or the function itself if it has no indices."""
    if field.positions:
        return field
    return _Formula(field._trees().get((), _as_expr(0)), field.names)


def _common(tensors):
    """These as fields in one ring."""
    from .metric import Metric
    first = next(T for T in tensors if isinstance(T, TensorField))
    for T in tensors:
        if not isinstance(T, (TensorField, VectorField, Metric)):
            raise TypeError("these must all be TensorFields, or all be tensors of numbers")
    return _together([T if isinstance(T, TensorField) else _as_field(T, first.dimension) for T in tensors])


def _field_product(tensors):
    fields = _common(tensors)
    parts = fields[0]._parts
    for F in fields[1:]:
        parts = {i + j: a * b for i, a in parts.items() for j, b in F._parts.items()}
    return _plain(fields[0], parts, "".join(F.positions for F in fields))


def _plain(field, parts, positions):
    return TensorField._make(field.dimension, field.names, positions, field._ring, parts)


def _field_einsum(spec, tensors):
    fields = _common(tensors)
    groups, right = _read_spec(spec, [F.rank for F in fields])
    seen = {}
    for letters, F in zip(groups, fields):
        for c, position in zip(letters, F.positions):
            seen[c] = seen.get(c, "") + position
    for c, positions in seen.items():
        if c in right and len(positions) > 1:
            raise ValueError(f"index {c!r} appears more than once, so it must be summed over")
        if c not in right and sorted(positions) != ["d", "u"]:
            raise ValueError(f"a sum over {'one index' if len(positions) == 1 else 'two indices'} "
                             f"needs one up and one down; a Metric's raise_index() and "
                             f"lower_index() can move them")
    parts = _einsum(groups, right, [F._parts for F in fields], fields[0]._ring.one)
    return _answer(_plain(fields[0], parts, "".join(seen[c] for c in right)))


def _constant_values(names, constants, what):
    """The values for these constants, from {name: value}, a list, or one number."""
    if isinstance(constants, dict):
        if set(constants) != set(names):
            raise ValueError(f"give a value for each of the constants {', '.join(names) or '(none)'}")
        constants = [constants[c] for c in names]
    elif not isinstance(constants, (list, tuple, Vector)):
        constants = [constants]
    if len(constants) != len(names):
        raise ValueError(f"this {what} has the constants {', '.join(names) or '(none)'}, so give "
                         f"{len(names)} value{'' if len(names) == 1 else 's'} for them, "
                         f"like constants={{'{names[0] if names else 'M'}': 1}}")
    return [Num(c) for c in constants]


def _slopes(field):
    """{index + (k,): derivative of that component by coordinate k}."""
    ring, out = field._ring, {}
    for i, q in field._parts.items():
        for k in range(field.dimension):
            d = ring.slope(q, k)
            if d:
                out[i + (k,)] = d
    return out


def _add_to(parts, key, q):
    parts[key] = parts[key] + q if key in parts else q


def lie_derivative(V, T):
    """The Lie derivative: how something changes when a vector field carries it along.

    Parameters
    ----------
    V : TensorField
        A vector field.
    T : TensorField, Metric, DifferentialForm or function
        What to carry along.

    Returns
    -------
    TensorField, DifferentialForm or function
        The derivative. It is the same kind of thing as T, but for a Metric it is a TensorField.

    Raises
    ------
    TypeError
        If V isn't a vector field.

    See Also
    --------
    Metric.killing_fields : Fields that leave the metric alone.
    Metric.covariant_derivative : Another derivative.

    Notes
    -----
    For two vector fields it is their bracket [V, W].

    Examples
    --------
    V turns around 0, and distances to 0 stay the same:

    >>> V = TensorField(lambda x, y: [-y, x])
    >>> lie_derivative(V, lambda x, y: x**2 + y**2)
    lambda x, y: 0
    >>> lie_derivative(V, TensorField(lambda x, y: [1, 0]))
    lambda x, y: Tensor([0, -1])
    """
    if hasattr(T, "lie_derivative"):
        return T.lie_derivative(V)
    if isinstance(V, VectorField):
        V = TensorField(V)
    if not isinstance(V, TensorField) or V.positions != "u":
        raise TypeError("lie_derivative needs a vector field first")
    V, T = _together([V, _as_field(T, V.dimension)], room=True)
    out = {}
    for index, d in _slopes(T).items():
        k = V._parts.get((index[-1],))
        if k:
            _add_to(out, index[:-1], k * d)
    dV = _slopes(V)                                      # {(k, i): derivative of V[k] by i}
    for index, q in T._parts.items():
        for place, position in enumerate(T.positions):
            for (a, b), d in dV.items():
                if position == "u" and index[place] == b:
                    _add_to(out, index[:place] + (a,) + index[place + 1:], -(q * d))
                elif position == "d" and index[place] == a:
                    _add_to(out, index[:place] + (b,) + index[place + 1:], q * d)
    return _answer(_plain(T, out, T.positions))
