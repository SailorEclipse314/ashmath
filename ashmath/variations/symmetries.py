"""Noether's theorem: what stays the same because of a symmetry."""

from ..core.num import Num
from ..core.expressions import Expr, _diff, _evaluate, _K, _simplify
from ..core.precision import _fraction_near
from ..tensors.killing import _null_vectors, _somewhere
from .euler_lagrange import _Lagrangian, _renamed, _swapped, _unknowns

__all__ = ["noether", "conserved_quantities"]


# ---------------------------------------------------------------------------
# A symmetry moves the variables by e*shift and the functions by e*change, for a
# tiny e. Seen at a fixed x, a function y then changes by e*Q, where
#     Q = change - y' * shift
# and L, with the stretching of x, by e*R, where
#     R = Q*dL/dy + Q'*dL/dy' + ... + d/dx (L * shift)
# It is a symmetry if R is the derivative of something, F. (Often R and F are 0.)
# Then the sum below doesn't change along solutions, by the Euler-Lagrange equations:
#     dL/dy' * Q + L * shift - F
# R is the derivative of something exactly when its own Euler-Lagrange equations are
# just 0 = 0. That is how we check, without having to find F.
#
# With several variables there is one sum for each of them, and what is 0 is the sum
# of the derivatives, each by its own variable.
# ---------------------------------------------------------------------------

_POWERS = 30                 # the highest power that F is looked for with


def _change_of(action, changes, shifts):
    """(R, {name: Q}) for these changes of the functions and shifts of the variables."""
    L, Q = action.tree, {}
    for name, own in action.functions.items():
        Q[name] = changes.get(name, _K(0))
        for k, shift in shifts.items():
            Q[name] = Q[name] - action.raised(own, k) * shift
    R = _K(0)
    for p in action.used(L):
        R = R + action.along(Q[p.args[0]], p) * action.by(L, p)
    for k, shift in shifts.items():
        R = R + _diff(L * shift, {}, k)
    return R, Q


def _is_zero(action, t):
    t = action.tidy(t)
    return t.op == "c" and not t.args[0]


def _integrated(action, t, piece):
    """The integral of t by one of its pieces (or a variable), if t is a polynomial in it."""
    here = lambda s: s.op == piece.op and s.key == piece.key
    slope, out, bottom = t, _K(0), 1
    for n in range(_POWERS):
        if _is_zero(action, slope):
            return out
        start = action.tidy(_swapped(slope, lambda s: _K(0) if here(s) else None, {}))
        bottom *= n + 1
        out = out + start * piece ** (n + 1) / bottom
        slope = action.tidy(action.by(slope, piece) if piece.op == "u" else _diff(slope, {}, piece.args[0]))
    return None


def _source(action, R):
    """F with d/dx F = R, for one variable x, or None if it isn't found."""
    k, F = action.places[0], _K(0)
    R = action.tidy(R)
    try:
        for n in range(action.order(R), 0, -1):            # R must be linear in y^(n)
            for name in action.functions:
                part = _integrated(action, action.by(R, action.piece(name, (n,))),
                                   action.piece(name, (n - 1,)))
                if part is None:
                    return None
                F, R = F + part, action.tidy(R - _diff(part, {}, k))
        if _unknowns(R, {}, {}):
            return None
        part = _integrated(action, R, Expr("x", k))
    except ZeroDivisionError:                              # like 1/y, at y = 0
        return None
    return None if part is None else F + part


def _currents(action, Q, shifts, sources):
    """The conserved sums, {variable: formula}."""
    L, out = action.tree, {}
    for k in action.places:
        J = L * shifts.get(k, _K(0)) - sources.get(k, _K(0))
        if len(action.places) == 1:
            for name in action.functions:
                q = Q[name]
                for momentum in _momenta(action, L, name):
                    J = J + momentum * q
                    q = _diff(q, {}, k)
        else:
            for name, own in action.functions.items():
                J = J + action.by(L, action.raised(own, k)) * Q[name]
        out[k] = action.formula(-J if shifts else J)
    return out


def _momenta(action, L, name):
    """What goes with y, y', ... in the sums, for one variable x:
    dL/dy' - d/dx dL/dy'' + ..., then dL/dy'' - d/dx dL/dy''' + ..., and so on."""
    k, out, last = action.places[0], [], _K(0)
    for n in range(action.order(L), 0, -1):
        last = action.by(L, action.piece(name, (n,))) - _diff(last, {}, k)
        out.append(last)
    return out[::-1]


def _low_order(action):
    if len(action.places) > 1 and action.order(action.tree) > 1:
        raise ValueError("with functions of several variables, L can only have first derivatives here")


def noether(L, boundary=None, vary=None, **changes):
    """What stays the same because of a symmetry, by Noether's theorem.

    Parameters
    ----------
    L : function
        As for euler_lagrange.
    boundary : function or dict, optional
        A function F if the symmetry changes L by the derivative of F. You only need it if F
        isn't found by itself.
    vary : str, optional
        Which functions to look for, as for euler_lagrange.
    **changes : number or function
        How fast each variable or function changes, by its name. What you leave out doesn't
        change.

    Returns
    -------
    function or dict
        A formula that stays the same along every solution. For functions of several variables,
        a formula for each variable, and the sum of their derivatives is 0.

    Raises
    ------
    ValueError
        If it isn't a symmetry of L.
    TypeError
        If you don't say what changes.

    See Also
    --------
    conserved_quantities : Looks for the symmetries itself.
    euler_lagrange : The equations.

    Notes
    -----
    When a variable changes, the sign is chosen so that t=1 gives the energy.

    Examples
    --------
    >>> x, y = UnknownFunction("x", "t"), UnknownFunction("y", "t")
    >>> L = lambda t: derivative(x)(t)**2/2 + derivative(y)(t)**2/2 - x(t)**2 - y(t)**2

    L doesn't depend on t, which gives the energy:

    >>> noether(L, t=1)
    lambda t: derivative(y)(t)**2/2 + derivative(x)(t)**2/2 + x(t)**2 + y(t)**2

    It stays the same if you turn it, which gives the angular momentum:

    >>> noether(L, x=lambda t: -y(t), y=lambda t: x(t))
    lambda t: derivative(y)(t)*x(t) - derivative(x)(t)*y(t)
    """
    action = _Lagrangian(L, vary)
    _low_order(action)
    if not changes:
        raise TypeError("say what changes, like noether(L, t=1)")
    moved, shifts = {}, {}
    for name, f in changes.items():
        what = f"the change of {name}"
        if name in action.functions:
            moved[name] = _renamed(f, action.names, what, action.places)
        elif name in action.names and action.names.index(name) in action.places:
            shifts[action.names.index(name)] = _renamed(f, action.names, what, action.places)
        else:
            can = list(action.functions) + [action.names[k] for k in action.places]
            raise ValueError(f"{name} can't change here, only {', '.join(can)}")
    R, Q = _change_of(action, moved, shifts)
    sources = {}
    if boundary is not None:
        if len(action.places) == 1 and not isinstance(boundary, dict):
            boundary = {action.names[action.places[0]]: boundary}
        if not isinstance(boundary, dict):
            raise TypeError("with several variables, boundary is a dictionary like {'x': function}")
        for name, f in boundary.items():
            if name not in action.names or action.names.index(name) not in action.places:
                raise ValueError(f"{name!r} in boundary isn't one of the variables")
            k = action.names.index(name)
            sources[k] = _renamed(f, action.names, "boundary", action.places)
            R = R - _diff(sources[k], {}, k)
        if not _is_zero(action, R):
            raise ValueError("L doesn't change by the derivative of this boundary: what is left is "
                             + action.formula(R).text)
    elif not _is_zero(action, R):
        R = action.tidy(R)
        if not all(_is_zero(action, action.equation(R, name)) for name in action.functions):
            raise ValueError(f"this isn't a symmetry of L: it changes L by {action.formula(R).text}")
        F = _source(action, R) if len(action.places) == 1 else None
        if F is None:
            raise ValueError(f"this is a symmetry, but it changes L by the derivative of something that "
                             f"wasn't found. Give it as boundary=. The change is {action.formula(R).text}")
        sources[action.places[0]] = F
    return _answer(action, _currents(action, Q, shifts, sources))


def _answer(action, currents):
    out = {action.names[k]: f for k, f in currents.items()}
    return out if len(out) > 1 else next(iter(out.values()))


def _simple_changes(action):
    """The changes that conserved_quantities tries, as (changes, shifts)."""
    xs = [Expr("x", k) for k in action.places]
    own = action.functions
    one = len(xs) == 1
    out = []
    for k in action.places:
        sizes = [_K(1)] + xs + ([xs[0] ** 2] + list(own.values()) if one else [])
        out += [({}, {k: s}) for s in sizes]
    for name in own:
        sizes = [_K(1)] + xs + list(own.values()) + ([xs[0] * q for q in own.values()] if one else [])
        out += [({name: s}, {}) for s in sizes]
    return out


def conserved_quantities(L, vary=None):
    """Formulas that stay the same along every solution, such as energy and momentum.

    Parameters
    ----------
    L : function
        As for euler_lagrange.
    vary : str, optional
        Which functions to look for, as for euler_lagrange.

    Returns
    -------
    list
        The formulas. For functions of several variables, each one is a dict as in noether. It
        is empty if none were found.

    Raises
    ------
    ValueError
        If L has no unknown function, or can't be written as a formula.

    See Also
    --------
    noether : For a symmetry you know.
    euler_lagrange : The equations.

    Notes
    -----
    It looks for symmetries where the variables and functions change by sums of simple things: 1, t,
    ``t**2``, the functions, and t times a function. Each of those gives a formula. No formula is a
    sum of the others times numbers, but one may still follow from others, like ``p**2`` from p.

    Examples
    --------
    A planet around the sun, in polar coordinates:

    >>> r, phi = UnknownFunction("r", "t"), UnknownFunction("phi", "t")
    >>> V = UnknownFunction("V", "r")
    >>> L = lambda t, m: m*(derivative(r)(t)**2 + r(t)**2*derivative(phi)(t)**2)/2 - V(r(t))
    >>> for formula in conserved_quantities(L):
    ...     print(formula)
    lambda t, m: m*r(t)**2*derivative(phi)(t)**2/2 + m*derivative(r)(t)**2/2 + V(r(t))
    lambda t, m: m*r(t)**2*derivative(phi)(t)
    """
    action = _Lagrangian(L, vary)
    _low_order(action)
    tries = _simple_changes(action)
    one = len(action.places) == 1
    columns = []
    for changes, shifts in tries:
        R = _change_of(action, changes, shifts)[0]
        columns.append([action.equation(R, name) for name in action.functions] if one else [R])
    out = []
    for c in _combinations(action, columns):
        changes, shifts = {}, {}
        for (change, shift), n in zip(tries, c):
            if n is not None:
                for given, total in ((change, changes), (shift, shifts)):
                    for key, t in given.items():
                        total[key] = total.get(key, _K(0)) + n * t
        R, Q = _change_of(action, changes, shifts)
        sources = {}
        if not _is_zero(action, R):
            F = _source(action, R) if one else None
            if F is None:
                continue
            sources[action.places[0]] = F
        currents = _currents(action, Q, shifts, sources)
        if any(_unknowns(f.tree, {}, {}) for f in currents.values()):       # not just 0 or 1
            out.append(_answer(action, currents))
    return out


def _combinations(action, columns):
    """The lists of fractions c (None for 0) for which c[0]*columns[0] + c[1]*columns[1] + ... is 0.
    As in tensors/killing.py, they come from the values at enough points."""
    memo, found = {}, {}
    trees = [[_simplify(t) for t in column] for column in columns]
    for column in trees:
        for t in column:
            _unknowns(t, found, memo)
    places = {key: action.count + i for i, key in enumerate(found)}     # y(x), y'(x), ... are free
    memo = {}
    find = lambda s: Expr("x", places[s.key]) if s.op == "u" else None
    trees = [[_swapped(t, find, memo) for t in column] for column in trees]
    old, rows = Num.precision, []
    Num.precision = 60
    try:
        points = _somewhere(action.count + len(places))
        while len(rows) < 2 * len(columns) + 10:
            x, memo = next(points), {}
            try:
                values = [[Num(_evaluate(t, x, memo)) for t in column] for column in trees]
            except (ZeroDivisionError, ValueError):
                continue
            for i in range(len(values[0])):
                rows.append([column[i].real for column in values])
                rows.append([column[i].imag for column in values])
        out = []
        for c in _null_vectors(rows):
            fractions = [(0, 1) if abs(v) < Num(10) ** -25 else _fraction_near(v, 25) for v in c]
            if None not in fractions:
                out.append([_K(n) / d if n else None for n, d in fractions])
        return out
    finally:
        Num.precision = old
