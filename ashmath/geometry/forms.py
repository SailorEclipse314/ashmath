"""Differential forms: wedge products, exterior derivatives, integrals and the Hodge star."""

from ..core.state import _tracing
from ..core.num import Num
from ..core.expressions import Expr, _as_expr, _evaluate, _Formula
from ..core.matrix import Matrix
from ..core.vector import _is_function, Vector
from ..calculus.integrals import integral
from ..calculus.vector_calculus import VectorField
from ..tensors.fields import (
    TensorField, _add_to, _as_field, _constant_values, _joined_names, _plain, _scalar, _slopes,
    _together, _written_out)
from ..tensors.metric import Metric
from ..tensors.multilinear import _wedge_of_tensors
from ..tensors.quotients import _Ring
from ..tensors.tensor import _indices, _sorted_sign, _wedged, Tensor
from .curves import _points

__all__ = ["DifferentialForm", "differentials", "wedge", "exterior_derivative", "interior_product",
           "hodge_star", "volume_form", "codifferential", "hodge_laplacian", "potential"]


# ---------------------------------------------------------------------------
# A form of degree k is kept as a TensorField with k indices down, but only the
# components whose indices go up, like [0, 2] and not [2, 0] or [1, 1]. The
# others follow from these. A form of degree 0 is just a function.
# ---------------------------------------------------------------------------

class DifferentialForm:
    """A differential form: something to integrate along curves and over surfaces.

    Parameters
    ----------
    f : function
        A function of the coordinates that returns a list for a form of degree 1, or an
        antisymmetric matrix for degree 2. Variables after the coordinates are constants.

    Raises
    ------
    ValueError
        If f returns something that isn't antisymmetric, or only one number.

    See Also
    --------
    differentials : Makes dx, dy and so on, which is easier.
    exterior_derivative, wedge, hodge_star : What you can do with forms.
    potential : Finds a form whose derivative is a given one.
    Mesh : Forms on triangles, as numbers.

    Notes
    -----
    Build forms from dx, dy, ... and functions of all the coordinates, with + and ``*``. The product
    is the wedge product: ``dy*dx`` is ``-dx*dy``, and ``dx*dx`` is 0. ``w["x", "y"]`` is one
    component, a formula.

    Examples
    --------
    >>> dx, dy, dz = differentials("x, y, z")
    >>> w = (lambda x, y, z: x*y) * dz + 3 * dx
    >>> w
    lambda x, y, z: 3*dx + x*y*dz
    >>> w * dy
    lambda x, y, z: 3*dx*dy - x*y*dy*dz
    >>> w.d()
    lambda x, y, z: y*dx*dz + x*dy*dz

    The integral around a circle:

    >>> w = DifferentialForm(lambda x, y: [-y, x])
    >>> w
    lambda x, y: -y*dx + x*dy
    >>> w.integral(lambda t: [cos(t), sin(t)], 0, 2*pi())
    Num('6.28318530717959')
    """

    def __init__(self, f):
        T = f if isinstance(f, TensorField) else None
        if T is None:
            if isinstance(f, VectorField):
                f = TensorField(f)._as_function()
            shape, _, _ = _written_out(f, "DifferentialForm")
            if not shape:
                raise ValueError("a form of degree 0 is just a function, so use the function itself")
            T = TensorField(f, "d" * len(shape))
        if set(T._tensor().positions) != {"d"}:
            raise ValueError("the indices of a differential form are all down")
        parts = {}
        for index, q in T._parts.items():
            key, sign = _sorted_sign(index)
            if key is None or T._parts.get(index[1:2] + index[:1] + index[2:], q) != -q and T.rank > 1:
                raise ValueError("a differential form must change sign when two indices are swapped")
            if index == key:
                parts[key] = q
        if T.rank > 2 and _full(parts, T) != T:
            raise ValueError("a differential form must change sign when two indices are swapped")
        self._field = _plain(T, parts, T.positions)

    @staticmethod
    def _of(field):
        """The form with this field, or a function if it has no indices."""
        if not field.positions:
            return _Formula(field._trees().get((), _as_expr(0)), field.names)
        w = object.__new__(DifferentialForm)
        w._field = field
        return w

    @property
    def degree(self):
        """1 to integrate along curves, 2 over surfaces, and so on."""
        return self._field.rank

    @property
    def dimension(self):
        """How many coordinates there are."""
        return self._field.dimension

    @property
    def names(self):
        """The names of all the variables: the coordinates, then the constants."""
        return self._field.names

    @property
    def coordinates(self):
        """The names of the coordinates."""
        return self._field.coordinates

    @property
    def constants(self):
        """The names of the variables that are constants."""
        return self._field.constants

    def tensor(self):
        """The form as an antisymmetric TensorField, with all its indices down."""
        return _full(self._field._parts, self._field)

    def __getitem__(self, index):
        key, sign = _sorted_sign(self._field._index(index))
        if key is None:
            return _Formula(_as_expr(0), self.names)
        f = self._field[key]
        return f if sign == 1 else (-self._field)[key]

    def __call__(self, *x):
        """Its value at a point: an antisymmetric Tensor."""
        return self.tensor()(*x)

    def is_zero(self):
        """Is the form 0 everywhere?"""
        return self._field.is_zero()

    def __repr__(self):
        out = ""
        for index, f in self._field.nonzero().items():
            text = f.text
            minus = text.startswith("-") and f.tree.op not in ("+", "-")
            if minus:
                text = text[1:]
            if f.tree.op in ("+", "-"):
                text = f"({text})"
            text = "*".join([text] * (text != "1") + ["d" + self.names[k] for k in index])
            out += (" - " if minus else " + ") + text if out else "-" * minus + text
        return f"lambda {', '.join(self.names)}: {out or 0}"

    __str__ = __repr__

    # ---- arithmetic ----

    def __add__(self, other):
        return self._combine(other, 1)

    def __sub__(self, other):
        return self._combine(other, -1)

    def _combine(self, other, sign):
        if not isinstance(other, DifferentialForm):
            return NotImplemented
        if other.degree != self.degree:
            raise ValueError(f"can't add forms of degree {self.degree} and {other.degree}")
        _same_coordinates(self, other)
        return DifferentialForm._of(self._field + other._field if sign == 1 else
                                    self._field - other._field)

    def __neg__(self):
        return DifferentialForm._of(-self._field)

    def __pos__(self):
        return self

    def __eq__(self, other):
        return self._field == other._field if isinstance(other, DifferentialForm) else NotImplemented

    __hash__ = None

    def __mul__(self, other):
        if isinstance(other, DifferentialForm):
            return wedge(self, other)
        out = self._field * other
        return out if out is NotImplemented else DifferentialForm._of(out)

    def __rmul__(self, other):
        return self * other                                # a number or a function

    def __truediv__(self, other):
        if isinstance(other, DifferentialForm):
            raise TypeError("can't divide by a differential form")
        out = self._field / other
        return out if out is NotImplemented else DifferentialForm._of(out)

    # ---- calculus ----

    def d(self):
        """The exterior derivative. Taking it twice always gives 0."""
        out = {}
        field, = _together([self._field], room=True)
        for index, q in _slopes(field).items():
            key, sign = _sorted_sign(index[-1:] + index[:-1])
            if key is not None:
                _add_to(out, key, q if sign == 1 else -q)
        return DifferentialForm._of(_plain(field, out, field.positions + "d"))

    def replace(self, **functions):
        """The form with real functions in place of unknown ones, see UnknownFunction."""
        return DifferentialForm._of(self._field.replace(**functions))

    def is_closed(self):
        """Is the exterior derivative 0?"""
        return self.d().is_zero()

    def potential(self):
        """A form of one degree less whose derivative is this one, see potential()."""
        return potential(self)

    def codifferential(self, g):
        """The codifferential in the metric g, see codifferential()."""
        return codifferential(self, g)

    def laplacian(self, g):
        """The Hodge Laplacian in the metric g, see hodge_laplacian()."""
        return hodge_laplacian(self, g)

    def is_coclosed(self, g):
        """Is the codifferential in the metric g 0?"""
        out = codifferential(self, g)
        return out.is_zero() if isinstance(out, DifferentialForm) else out.text == "0"

    def is_harmonic(self, g):
        """Is the Hodge Laplacian in the metric g 0?"""
        return self.laplacian(g).is_zero()

    def lie_derivative(self, V):
        """How the form changes when it is carried along by the vector field V."""
        inside = exterior_derivative(_padded(interior_product(V, self), self))
        return inside + interior_product(V, self.d())

    def pullback(self, f, coordinates=None):
        """The form in other coordinates, or on a curve or surface. f gives the old
        coordinates as functions of the new ones:

            dx, dy = differentials("x, y")
            (dx * dy).pullback(lambda r, phi: [r*cos(phi), r*sin(phi)])      # r*dr*dphi

        All variables of f are coordinates, unless you say how many are.
        """
        trees, names = _points(f, "pullback")
        if len(trees) != self.dimension:
            raise ValueError(f"the form has {self.dimension} coordinates, but the function "
                             f"returns {len(trees)}")
        n = len(names) if coordinates is None else coordinates
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(names):
            raise ValueError(f"coordinates must be a whole number from 1 to {len(names)}")
        names = _joined_names(n, [names, names[:n] + list(self.constants)])
        x = trees + [Expr("x", names.index(c)) for c in self.constants]
        memo = {}
        _tracing[0] += 1
        try:
            parts = {i: _as_expr(_evaluate(t, x, memo)) for i, t in self._field._trees().items()}
        finally:
            _tracing[0] -= 1
        ring = _Ring(len(names), trees + list(parts.values()))
        slopes = [{(k,): ring.slope(ring.quotient(t), k) for k in range(n)} for t in trees]
        out = {}
        for index, t in parts.items():
            piece = {(): ring.quotient(t)}
            for i in index:
                piece = _wedged(piece, slopes[i])
            for key, q in piece.items():
                _add_to(out, key, q)
        return DifferentialForm._of(TensorField._make(n, names, self._field.positions, ring, out))

    def integral(self, f, lower, upper, constants=(), precision=15):
        """The integral over a curve, a surface and so on: over the points f(u, ...)
        with u, ... between these limits, written as for integral(). f takes as
        many variables as the degree of the form.

            w = DifferentialForm(lambda x, y: [-y, x])
            w.integral(lambda t: [cos(t), sin(t)], 0, 2*pi())        # 2*pi

        If f or the form has constants, give their values, like constants={"a": 1}.
        """
        k = self.degree
        _, names = _points(f, "integral")
        if len(names) < k:
            raise ValueError(f"a form of degree {k} needs a function of {k} "
                             f"variable{'s' if k > 1 else ''}, not {len(names)}")
        w = self.pullback(f, k)
        constants = _constant_values(w.constants, constants, "integral")
        value = w._field[tuple(range(k))]
        if value.text == "0":
            return Num(0)

        def g(*x):
            return value(*x, *constants)
        g._names = list(w.coordinates)
        return integral(lower, upper, g, n=k, precision=precision)


def _full(parts, field):
    """The TensorField with every order of the indices of these components."""
    out = {}
    for index in _indices((field.dimension,) * field.rank):
        key, sign = _sorted_sign(index)
        if key in parts:
            out[index] = parts[key] if sign == 1 else -parts[key]
    return _plain(field, out, field.positions)


def _same_coordinates(a, b):
    if a.coordinates != b.coordinates:
        raise ValueError(f"these forms have different coordinates: {', '.join(a.coordinates)} "
                         f"and {', '.join(b.coordinates)}")


def _padded(w, like):
    """w, or if it's a function (a form of degree 0), a field with the coordinates of `like`."""
    return w if isinstance(w, DifferentialForm) else _scalar(w, like.dimension)


def _form(w):
    if not isinstance(w, DifferentialForm):
        raise TypeError("this needs a DifferentialForm, like DifferentialForm(lambda x, y: [-y, x])")
    return w


def differentials(names):
    """The forms dx, dy, ... for some coordinates.

    Parameters
    ----------
    names : str
        The names of the coordinates, like "x, y, z".

    Returns
    -------
    tuple of DifferentialForm
        A form for each name.

    Raises
    ------
    ValueError
        If there are no names, or two are the same.

    See Also
    --------
    DifferentialForm : What you can do with them.

    Examples
    --------
    >>> dx, dy = differentials("x, y")
    >>> (lambda x, y: x**2) * dx * dy
    lambda x, y: x**2*dx*dy
    >>> dy * dx
    lambda x, y: -dx*dy
    """
    names = names.replace(",", " ").split() if isinstance(names, str) else list(names)
    if not names or not all(isinstance(c, str) and c.isidentifier() for c in names):
        raise ValueError('give the names of the coordinates, like differentials("x, y, z")')
    if len(set(names)) != len(names):
        raise ValueError("the coordinates need different names")
    ring = _Ring(len(names), [])
    return tuple(DifferentialForm._of(TensorField._make(len(names), names, "d", ring, {(k,): ring.one}))
                 for k in range(len(names)))


def wedge(*forms):
    """The wedge product.

    Parameters
    ----------
    *forms : DifferentialForm, function, number, Vector or Tensor
        What to multiply. Functions and numbers just multiply. Vectors and antisymmetric Tensors
        go together, but not with forms.

    Returns
    -------
    DifferentialForm or Tensor
        The product.

    Raises
    ------
    TypeError
        If there is nothing with a wedge product in it.

    See Also
    --------
    cross : The same information for two vectors in space.
    wedge_factors : Goes back for vectors.

    Notes
    -----
    For two vectors u and v it is tensor_product(u, v) - tensor_product(v, u).

    Examples
    --------
    >>> dx, dy, dz = differentials("x, y, z")
    >>> wedge(dz, dx, dy)
    lambda x, y, z: dx*dy*dz
    >>> wedge(Vector(1, 0), Vector(0, 1))
    Tensor([[0, 1], [-1, 0]])
    """
    if not any(isinstance(w, DifferentialForm) for w in forms):
        if any(isinstance(w, (Vector, Tensor, Matrix)) for w in forms):
            return _wedge_of_tensors(forms)
        raise TypeError("wedge needs a DifferentialForm, or Vectors")
    first = next(w for w in forms if isinstance(w, DifferentialForm))
    out = None
    for w in forms:
        if not isinstance(w, DifferentialForm):
            if not _is_function(w):
                w = Num(w)
            field = _scalar(w, first.dimension)
        else:
            _same_coordinates(first, w)
            field = w._field
        if out is None:
            out = field
        else:
            out, field = _together([out, field])
            out = _plain(out, _wedged(out._parts, field._parts), out.positions + field.positions)
    names = first.coordinates + out.names[first.dimension:]
    return DifferentialForm._of(out._like(out._parts, names=names))


def exterior_derivative(w):
    """The exterior derivative of a differential form or a function.

    Parameters
    ----------
    w : DifferentialForm or function
        The form. All variables of a function are coordinates.

    Returns
    -------
    DifferentialForm
        A form of one degree more.

    Raises
    ------
    TypeError
        If w is something else.

    See Also
    --------
    potential : The opposite.
    gradient, curl, divergence : In space, these are this derivative for the degrees 0, 1 and 2.

    Notes
    -----
    If you take it twice, you always get 0.

    Examples
    --------
    >>> exterior_derivative(lambda x, y: x**2 * y)
    lambda x, y: 2*x*y*dx + x**2*dy
    >>> exterior_derivative(DifferentialForm(lambda x, y: [-y, x]))
    lambda x, y: 2*dx*dy
    """
    if isinstance(w, DifferentialForm):
        return w.d()
    if not isinstance(w, TensorField):
        shape, _, names = _written_out(w, "exterior_derivative")
        if shape:
            raise TypeError("exterior_derivative needs a DifferentialForm or a function that "
                            "returns one number")
        w = _scalar(w, len(names))
    elif w.rank:
        raise TypeError("make it a DifferentialForm first")
    w, = _together([w], room=True)
    return DifferentialForm._of(_plain(w, _slopes(w), "d"))


def interior_product(V, w):
    """Put a vector field in the first place of a differential form.

    Parameters
    ----------
    V : TensorField
        A vector field.
    w : DifferentialForm
        The form.

    Returns
    -------
    DifferentialForm or function
        A form of one degree less, or a function if w has degree 1.

    Raises
    ------
    TypeError
        If V isn't a vector field.

    See Also
    --------
    exterior_derivative : Goes one degree up.
    lie_derivative : Made from both (Cartan's formula).

    Examples
    --------
    >>> dx, dy = differentials("x, y")
    >>> interior_product(TensorField(lambda x, y: [x, y]), dx * dy)
    lambda x, y: -y*dx + x*dy
    """
    if isinstance(V, VectorField):
        V = TensorField(V)
    if not isinstance(V, TensorField) or V.positions != "u":
        raise TypeError("interior_product needs a vector field first")
    V, w = _together([V, _form(w)._field])
    out = {}
    for index, q in w._parts.items():
        for place, k in enumerate(index):
            if (k,) in V._parts:
                part = V._parts[k,] * q
                _add_to(out, index[:place] + index[place + 1:], -part if place % 2 else part)
    return DifferentialForm._of(_plain(w, out, w.positions[1:]))


def volume_form(g):
    """The form whose integral is the area or volume in a metric.

    Parameters
    ----------
    g : Metric
        The metric.

    Returns
    -------
    DifferentialForm
        A form of the highest degree.

    See Also
    --------
    Metric.volume : The integral, as a number.
    hodge_star : The star of 1.

    Notes
    -----
    Where it needs the root of something like ``r**2``, that is taken as r and not as abs(r).

    Examples
    --------
    >>> volume_form(Metric(lambda r, phi: [1, r**2]))
    lambda r, phi: r*dr*dphi
    """
    return hodge_star(1, g)


def hodge_star(w, g):
    """The Hodge star of a form: the form for the directions perpendicular to it.

    Parameters
    ----------
    w : DifferentialForm or function
        The form, of degree k.
    g : Metric
        The metric, with n coordinates.

    Returns
    -------
    DifferentialForm or function
        A form of degree n - k.

    Raises
    ------
    TypeError
        If g isn't a Metric.
    ValueError
        If w and g have a different number of coordinates.

    See Also
    --------
    volume_form : The star of 1.
    codifferential : Made with it.

    Notes
    -----
    Where it needs the root of something like ``r**2``, that is taken as r and not as abs(r).

    Examples
    --------
    >>> dx, dy, dz = differentials("x, y, z")
    >>> hodge_star(dx, flat_space(3))
    lambda x, y, z: dy*dz
    >>> hodge_star(dx * dy, flat_space(3))
    lambda x, y, z: dz
    """
    if not isinstance(g, Metric):
        raise TypeError("hodge_star needs a Metric second")
    if isinstance(w, DifferentialForm):
        T = w.tensor()
    else:
        T = _as_field(w, g.dimension)
        if T.rank:
            raise TypeError("make it a DifferentialForm first")
    for place in range(T.rank):
        T = g.raise_index(T, place)
    size = _Formula(g._g._ring.root(g._det, signed=True), g.names)
    T, n = T * size, g.dimension
    out = {}
    for index, q in T._parts.items():
        if index == tuple(sorted(index)):
            rest = tuple(k for k in range(n) if k not in index)
            out[rest] = q if _sorted_sign(index + rest)[1] == 1 else -q
    # the names of the coordinates are those of the metric or the form
    names = (w.coordinates if isinstance(w, DifferentialForm) else g.coordinates) + T.names[n:]
    return DifferentialForm._of(TensorField._make(n, names, "d" * (n - T.rank), T._ring, out))


def codifferential(w, g):
    """The codifferential of a form: a kind of divergence.

    Parameters
    ----------
    w : DifferentialForm or function
        The form.
    g : Metric
        The metric.

    Returns
    -------
    DifferentialForm or function
        A form of one degree less. For a function it is 0.

    Raises
    ------
    TypeError
        If g isn't a Metric.
    ValueError
        If w and g have a different number of coordinates.

    See Also
    --------
    exterior_derivative : Goes the other way.
    hodge_laplacian : Made from both.

    Notes
    -----
    For degree 1 it is minus the divergence. If you take it twice, you always get 0. It is the star
    of the exterior derivative of the star of w, times 1 or -1.

    Maxwell's equations in empty space are F.d() = 0 and codifferential(F, g) = 0.

    Examples
    --------
    >>> w = DifferentialForm(lambda x, y: [x**2, x*y])
    >>> codifferential(w, flat_space(2))
    lambda x, y: -3*x
    """
    if not isinstance(g, Metric):
        raise TypeError("codifferential needs a Metric second")
    if not isinstance(w, DifferentialForm):
        w = _as_field(w, g.dimension)
        if w.rank:
            raise TypeError("make it a DifferentialForm first")
        return DifferentialForm._of(_plain(w, {}, ""))
    field, k = w._field, w.degree
    if field.dimension != g.dimension:
        raise ValueError(f"the form has {field.dimension} coordinates, but the metric has {g.dimension}")
    field, metric = _together([_full(field._parts, field), g._g], room=True)
    if metric is not g._g:
        g = Metric(metric)
        field, metric = _together([field, g._g], room=True)
    T = field
    for place in range(k):
        T = g.raise_index(T, place)
    # The divergence: the derivative of T[a, ...] by a, plus T[a, ...] times that of
    # ln(sqrt(det)). For antisymmetric T no Christoffel symbols are needed.
    T, size = _together([T, _plain(g._g, {(): g._det}, "")], room=True)
    ring, det = T._ring, size._parts[()]
    grow = {a: (ring.slope(det, a) / det).times(1, 2) for a in range(g.dimension)}
    out = {}
    for index, q in _slopes(T).items():
        if index[0] == index[-1]:
            _add_to(out, index[1:-1], -q)
    for index, q in T._parts.items():
        if grow[index[0]]:
            _add_to(out, index[1:], -(q * grow[index[0]]))
    D = _plain(T, out, "u" * (k - 1))
    for place in range(k - 1):
        D = g.lower_index(D, place)
    parts = {i: q for i, q in D._parts.items() if i == tuple(sorted(i))}
    names = w.coordinates + D.names[g.dimension:]
    return DifferentialForm._of(D._like(parts, names=names))


def hodge_laplacian(w, g):
    """The Hodge Laplacian of a form or function (Laplace-de Rham operator).

    Parameters
    ----------
    w : DifferentialForm or function
        The form.
    g : Metric
        The metric.

    Returns
    -------
    DifferentialForm or function
        A form of the same degree: the derivative of the codifferential plus the codifferential
        of the derivative.

    Raises
    ------
    TypeError
        If g isn't a Metric.
    ValueError
        If w and g have a different number of coordinates.

    See Also
    --------
    Metric.laplacian : For functions, with the usual sign.
    codifferential : Used in it.

    Notes
    -----
    For a function it is minus the usual Laplace operator. Forms where it is 0 are called harmonic.

    Examples
    --------
    >>> hodge_laplacian(lambda x, y: x**2 + y**2, flat_space(2))
    lambda x, y: -4
    """
    if not isinstance(w, DifferentialForm):
        return codifferential(exterior_derivative(_as_function(w, g)), g)
    inside = codifferential(w, g)
    first = exterior_derivative(_padded(inside, w))
    if w.degree == w.dimension:
        return first
    return first + codifferential(w.d(), g)


def _as_function(f, g):
    """A function as a field without indices, so that its constants stay constants."""
    f = _as_field(f, g.dimension)
    if f.rank:
        raise TypeError("make it a DifferentialForm first")
    return f


def potential(w):
    """A form whose exterior derivative is a given one.

    Parameters
    ----------
    w : DifferentialForm or VectorField
        The form, or a field that is the gradient of what you look for.

    Returns
    -------
    DifferentialForm or function
        A form of one degree less. For degree 1 or a VectorField, it is a function.

    Raises
    ------
    ValueError
        If w isn't closed, so that there is none, or no formula was found.

    See Also
    --------
    exterior_derivative : The opposite.
    gradient : For a VectorField.
    antiderivative : For functions of one variable.

    Notes
    -----
    There are many: you can add any closed form to it. The answer is checked. It may have jumps, or
    places where it has no value. Sometimes it must: for ``(x*dy - y*dx)/(x**2 + y**2)`` it is the
    angle around 0, which can't be the same again after a full turn.

    Examples
    --------
    >>> potential(DifferentialForm(lambda x, y: [2*x*y, x**2]))
    lambda x, y: x**2*y
    >>> potential(VectorField(lambda x, y: x, lambda x, y: y))
    lambda x, y: (x**2 + y**2)/2
    """
    from .potentials import _potential
    if isinstance(w, VectorField):
        w = DifferentialForm(w)
    if not _form(w).is_closed():
        raise ValueError("this form isn't closed (its exterior derivative isn't 0), so it has no potential")
    return DifferentialForm._of(_potential(w._field))
