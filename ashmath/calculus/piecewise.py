"""Functions made of pieces."""

from ..core.dual import _primal
from ..core.expressions import _CantWrite, _var_names, Expr
from ..core.interval import Interval
from ..core.num import Num
from ..core.taylor import _Taylor
from .series import _infinite, inf

__all__ = ["piecewise"]


class _Piecewise:
    """What piecewise() returns."""

    __name__ = "piecewise"

    def __init__(self, pieces, otherwise):
        self.pieces = [self._read(p) for p in pieces]
        self.otherwise = otherwise
        if not self.pieces:
            raise ValueError("piecewise needs a piece, like (sin, (0, 5))")
        # The variables: from a function or a condition, or from the number of intervals.
        self._names, counts = None, set()
        for f in [f for f, _ in self.pieces] + [otherwise]:
            if callable(f):
                self._names = self._names or _var_names(f)
                counts.add(len(_var_names(f)))
        for _, where in self.pieces:
            if callable(where):
                self._names = self._names or _var_names(where)
                counts.add(len(_var_names(where)))
            else:
                counts.add(len(where) if self._is_box(where) else 1)
        if len(counts) != 1:
            raise ValueError("the pieces must all have the same variables")
        self.count = counts.pop()
        self._names = self._names or list("xyzw"[:self.count])

    @staticmethod
    def _is_box(where):
        return isinstance(where, tuple) and isinstance(where[0], (tuple, list))

    @classmethod
    def _read(cls, piece):
        from ..topology.real_sets import RealSet
        try:
            f, where = piece
        except (TypeError, ValueError):
            raise ValueError("each piece is a pair: a function and where it holds, "
                             "like (sin, (0, 5))") from None
        if isinstance(where, str):
            where = RealSet(where)
        if isinstance(where, list):
            where = tuple(where)
        if isinstance(where, tuple):
            for pair in where if where and cls._is_box(where) else (where,):
                if len(pair) != 2:
                    raise ValueError("an interval needs two ends, like (0, 5)")
        elif not isinstance(where, RealSet) and not callable(where):
            raise ValueError("where a piece holds must be an interval like (0, 5), a RealSet, or a "
                             "function that says True or False")
        return f, where

    @staticmethod
    def _set(pair):
        """The numbers from a up to but not including b, as a RealSet. None means no end."""
        from ..topology.real_sets import RealSet
        if isinstance(pair, RealSet):
            return pair
        a, b = -inf if pair[0] is None else pair[0], inf if pair[1] is None else pair[1]
        return RealSet.interval(a, b, "()" if _infinite(a) else "[)")

    @staticmethod
    def _holds(numbers, x):
        """Is x in this set? x can be an interval, if that is all in it or all outside."""
        if not isinstance(x, Interval):
            return Num(x) in numbers
        low, high = (0, x.lower, 0), (0, x.upper, 1)
        for a, b in numbers._pairs():
            if a <= low and high <= b:
                return True
            if low < b and a < high:
                raise ValueError("a piece starts or ends somewhere in this interval")
        return False

    def _sets(self):
        """[(piece, the RealSet where it's used)], or None if some of it is given by a condition
        or it has several variables."""
        if self.count != 1 or any(callable(where) for _, where in self.pieces):
            return None
        from ..topology.real_sets import RealSet
        found, left = [], RealSet.interval(-inf, inf)
        for f, where in self.pieces:
            where = self._set(where)
            found.append((f, where & left))
            left = left - where
        return found + ([] if self.otherwise is None else [(self.otherwise, left)])

    def __call__(self, *x):
        if len(x) != self.count:
            raise TypeError(f"this function has {self.count} variable{'s' if self.count > 1 else ''}")
        if any(isinstance(v, Expr) for v in x):
            raise _CantWrite("a function made of pieces can't be written as one formula")
        plain = [_primal(v) for v in x]
        plain = [v.c[0] if isinstance(v, _Taylor) else v for v in plain]
        for f, where in self.pieces:
            if callable(where):
                holds = where(*plain)
            else:
                ranges = where if self._is_box(where) else (where,)
                holds = all([self._holds(self._set(r), v) for r, v in zip(ranges, plain)])
            if holds:
                return f(*x) if callable(f) else Num(f)
        if self.otherwise is None:
            raise ValueError(f"no piece of this function holds at {', '.join(map(str, plain))}")
        return self.otherwise(*x) if callable(self.otherwise) else Num(self.otherwise)

    def __repr__(self):
        return f"<function of {', '.join(self._names)} in {len(self.pieces) + (self.otherwise is not None)} pieces>"


def piecewise(*pieces, otherwise=None):
    """A function made of pieces.

    Parameters
    ----------
    *pieces : pairs
        (function or number, where it holds). The first piece that holds is used. Where it holds is

        * (0, 5) for 0 up to 5, without 5 itself, and None for no end
        * "(0, 5]" or a RealSet for any intervals and points
        * a function such as ``lambda x: x**2 < 2`` for a condition
        * ((0, 1), (0, 5)) for x and y from these, if the function has two variables
    otherwise : function or number, optional
        What to use in all other places.

    Returns
    -------
    function
        The function. Without otherwise it doesn't exist in other places: calling it there is a
        ValueError, and a plot shows nothing.

    Raises
    ------
    ValueError
        If a piece isn't a pair like that, or the pieces have different variables.

    See Also
    --------
    RealSet : Sets of real numbers.
    Plot : Shows the pieces.

    Examples
    --------
    >>> f = piecewise((lambda x: x**2, (None, 0)), (sin, (0, pi())), otherwise=1)
    >>> f(-3)
    9
    >>> f(1)
    Num('0.84147098480789650665250232163029899962256306079837')
    >>> f(10)
    Num('1')
    """
    return _Piecewise(pieces, otherwise)
