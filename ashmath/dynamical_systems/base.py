"""What flows and maps share: reading the function, and looking for points in a box."""

from ..calculus.float_code import _all_digits, _float_function, _NoCode, _outputs, _Unsettled, _zeros_in_box
from ..core.expressions import _arity, _evaluate, _Formula, _var_names
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import _is_function, Vector
from .resting_points import _Bends, _described

__all__ = []


class _Rule:
    """The common part of DynamicalSystem and IteratedMap."""

    _is_map, _what = False, "a system"

    def _read(self, f):
        if not _is_function(f):
            raise TypeError("f must be a function")
        self.f, self.names = f, _var_names(f)
        self.n = n = _arity(f)
        self.trees = _outputs(f, n)
        if self.trees is None:
            raise ValueError("f must be made of formulas, without if statements")
        if len(self.trees) != n:
            raise ValueError(f"f takes {n} number{'s' * (n > 1)}, so it must return {n if n > 1 else 'one'} too, not {len(self.trees)}")
        self._bends = _Bends(self.trees, n)
        try:
            self._fast = _float_function(self.trees, n)
            slopes = [t for row in self._bends.first for t in row]
            self._fast_slopes = _float_function(slopes, n)
        except _NoCode:
            raise ValueError("f has a function that this can't work with, or complex numbers") from None

    def _numbers(self, x):
        memo = {}
        return [Num(_evaluate(t, x, memo)) for t in self.trees]

    def _place(self, x):
        """A starting place as a list of Nums."""
        x = [Num(v) for v in x] if isinstance(x, (list, tuple, Vector)) else [Num(x)]
        if len(x) != self.n:
            raise ValueError(f"this needs {self.n} number{'s' * (self.n > 1)}, not {len(x)}")
        if not all(v.is_real() for v in x):
            raise ValueError("the numbers must be real")
        return x

    def _shown_place(self, x):
        return x[0] if self.n == 1 else Vector(x)

    def _box(self, ranges):
        if len(ranges) != self.n:
            raise ValueError(f"this needs {self.n} pair{'s' * (self.n > 1)} like (-1, 1), one for each variable")
        box = [tuple(float(Num(v).real) for v in r) for r in ranges]
        if any(not a < b for a, b in box):
            raise ValueError("each range needs a lower and a higher number")
        return box

    def __call__(self, *x):
        return self._shown_place(self._numbers(self._place(x)))

    def jacobian(self, *x):
        """The matrix of the first derivatives at a place."""
        return Matrix(self._bends.matrix(self._place(x)))

    def __repr__(self):
        rules = ", ".join(f"{name}{self._arrow}{_Formula(t, self.names).text}" for name, t in zip(self.names, self.trees))
        return f"<{self._what}: {rules}>"

    # ----- fixed points -----

    def _off(self, x):
        """What is 0 at a fixed point."""
        v = self._numbers(x)
        return [a - b for a, b in zip(v, x)] if self._is_map else v

    def fixed_point(self, *near):
        """The point close to these numbers that stays where it is, as a FixedPoint, to all digits."""
        try:
            x = _all_digits(self._off, self._place(near), Num.precision)
        except (_Unsettled, ZeroDivisionError) as problem:
            raise ArithmeticError(f"there seems to be no fixed point close to it: {problem}") from None
        return _described(self._bends, x, self.n == 1, Num.precision, self._is_map)

    def fixed_points(self, *ranges):
        """All points in a box that stay where they are, as a list of FixedPoint. Give a pair like (-2, 2) for each variable.

        It starts Newton's method from 600 places, so it can miss points that are very close to each other."""
        box, n = self._box(ranges), self.n

        def values(x):
            return [a - b for a, b in zip(self._fast(*x), x)] if self._is_map else list(self._fast(*x))

        def slopes(x):
            s = self._fast_slopes(*x)
            return [[s[i * n + j] - (self._is_map and i == j) for j in range(n)] for i in range(n)]
        found = []
        for y in _zeros_in_box(values, slopes, box):
            try:
                x, p = _all_digits(self._off, y, Num.precision), Num.precision
                if any(abs(float(a) - b) > 1e-4 * (h - l) for a, b, (l, h) in zip(x, y, box)):
                    continue
            except (ArithmeticError, ValueError):
                # Newton's method is slow where the slopes are level, and floats only give half of the digits
                x, p = [Num(f"{v:.7g}") if abs(v) > 1e-7 * (h - l) else Num(0) for v, (l, h) in zip(y, box)], 7
            point = _described(self._bends, x, n == 1, p, self._is_map)
            if not any(all(abs(a - b) < Num("1e-7") * (h - l) for a, b, (l, h) in zip(x, o, box)) for o, _ in found):
                found.append((x, point))
        return [point for _, point in found]


def _float_place(rule, start):
    return [float(v) for v in rule._place(start)]



