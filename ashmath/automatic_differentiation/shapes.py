"""Taking numbers out of Vectors, matrices and lists, and putting others in their places."""

from ..core.dual import _Dual, _is_zero
from ..core.expressions import Expr
from ..core.flows import _Flow, _rounded_slopes
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.state import _WithUnits
from ..core.vector import Vector

__all__ = []


class _MoreDigits:
    """with _MoreDigits(): works with ten digits more."""

    def __enter__(self):
        self.old = Num.precision
        Num.precision = self.old + 10

    def __exit__(self, *problem):
        Num.precision = self.old


def _numbers_in(x):
    """All numbers in x, which can hold lists of Vectors and so on. Anything else in it is left out."""
    if isinstance(x, (_WithUnits, Expr)):
        raise TypeError("this needs plain numbers, without units")
    if isinstance(x, (Num, _Dual)):
        return [x]
    if isinstance(x, (int, float, complex)) and not isinstance(x, bool):
        return [Num(x)]
    if isinstance(x, Vector):
        return list(x.parts)
    if isinstance(x, Matrix):
        return [c for row in x.entries for c in row]
    if isinstance(x, (list, tuple)):
        return [c for part in x for c in _numbers_in(part)]
    if isinstance(x, dict):
        return [c for part in x.values() for c in _numbers_in(part)]
    return []


def _refilled(x, numbers):
    """x with its numbers replaced by the next ones from this iterator."""
    if isinstance(x, (Num, _Dual, int, float, complex)) and not isinstance(x, bool):
        return next(numbers)
    if isinstance(x, Vector):
        return Vector([next(numbers) for _ in x.parts])
    if isinstance(x, Matrix):
        n, m = x.shape
        return Matrix([[next(numbers) for _ in range(m)] for _ in range(n)])
    if isinstance(x, (list, tuple)):
        parts = [_refilled(part, numbers) for part in x]
        return type(x)(*parts) if hasattr(x, "_fields") else type(x)(parts)
    if isinstance(x, dict):
        return {key: _refilled(part, numbers) for key, part in x.items()}
    return x


def _same_shape(x, direction, what):
    """The numbers in direction, which must have the shape of x."""
    numbers, wanted = _numbers_in(direction), _numbers_in(x)
    if len(numbers) != len(wanted) or isinstance(x, Matrix) and (not isinstance(direction, Matrix) or x.shape != direction.shape):
        raise ValueError(f"{what} needs {len(wanted)} number{'s' * (len(wanted) != 1)} in the same places, but it has {len(numbers)}")
    return numbers


def _new_tag():
    _Dual.count += 1
    return _Dual.count


def _the_number(y):
    """The answer of a function that must give one number."""
    if isinstance(y, (int, float, complex)) and not isinstance(y, bool):
        y = Num(y)
    if not isinstance(y, (Num, _Dual)):
        raise TypeError(f"the function must return a number, not {type(y).__name__}. pullback and pushforward work for others")
    return y


def _traced(inputs):
    """The inputs with a slope of its own on each number, those slopes, and their tag."""
    values, tag = _numbers_in(inputs), _new_tag()
    flows = [_Flow() for _ in values]
    return _refilled(inputs, iter([_Dual(tag, v, s) for v, s in zip(values, flows)])), flows, tag


def _slopes_at(flows, found, values):
    """The derivatives by the inputs with these flows."""
    slopes = []
    for flow, v in zip(flows, values):
        _, p, q = found.get(flow.serial, (None, 0, 0))
        if not _is_zero(q):
            inner = v
            while isinstance(inner, _Dual):
                inner = inner.val
            if not inner.is_real():
                raise ValueError("this function has no complex derivative, because it uses abs, real, imag or conjugate. Give it the real and the imaginary part as "
                                 "two real inputs")
            p = p + q
        slopes.append(_rounded_slopes(p if isinstance(p, _Dual) else Num(p)))
    return slopes


