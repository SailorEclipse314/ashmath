"""Whole numbers that make a sum of given numbers 0, and with them what a number could be."""

from ..constants.mathematical import catalan_constant
from ..core.functions import e, ln, pi, sqrt
from ..core.integers import _gcd, _isqrt
from ..core.num import Num
from ..core.polynomial import Polynomial
from ..core.precision import _whole_number
from ..core.state import LIBRARY
from ..number_theory.primes import factorint
from ..special.gamma_family import euler_gamma
from ..special.zeta_family import zeta
from .lattices import _dot, _reduced_rows

__all__ = ["integer_relation", "find_polynomial", "identify"]

_SPARE = 8                     # so many digits must be left over, or a relation could be there by chance


# ---------------------------------------------------------------------------
# PSLQ (Ferguson and Bailey) in whole numbers that stand for x * 2**bits.
#
# y are the given numbers in another basis, and the columns of B say how to get back: a y that is 0 has its relation in its column. H is a
# lower triangle. As long as no y is 0, each relation is at least as long as 1/(the largest number on the diagonal of H).
# ---------------------------------------------------------------------------

def _pslq(x, bits, tiny, longest):
    """A relation between the numbers x/2**bits, or None if there is none up to this length."""
    n, one = len(x), 1 << bits
    size = _isqrt(sum(v * v for v in x))
    y = [(v << bits) // size for v in x]
    s = [_isqrt(sum(v * v for v in y[k:])) for k in range(n)]
    if any(not v for v in s):
        return None
    H = [[0] * (n - 1) for _ in range(n)]
    for i in range(n):
        for j in range(min(i + 1, n - 1)):
            H[i][j] = (s[j + 1] << bits) // s[j] if i == j else -((y[i] * y[j]) << bits) // (s[j] * s[j + 1])
    B = [[int(i == j) for j in range(n)] for i in range(n)]
    tiny = (tiny << bits) // size + 1

    def reduce(first):
        for i in range(first, n):
            for j in range(min(i - 1, n - 2), -1, -1):
                if H[j][j]:
                    t = (2 * H[i][j] + abs(H[j][j])) // (2 * abs(H[j][j]))
                    t = t if H[j][j] > 0 else -t
                    if t:
                        y[j] += t * y[i]
                        for k in range(j + 1):
                            H[i][k] -= t * H[j][k]
                        for row in B:
                            row[j] += t * row[i]
    reduce(1)
    weights = [(one * 11547 ** k) // 10000 ** k for k in range(1, n)]          # powers of 2/sqrt(3)
    while True:
        k = min(range(n), key=lambda k: abs(y[k]))
        found = [row[k] for row in B]
        if abs(y[k]) <= tiny * sum(abs(v) for v in found):
            return found
        largest = max(abs(H[k][k]) for k in range(n - 1))
        if not largest or one > longest * largest:
            return None
        m = max(range(n - 1), key=lambda k: weights[k] * abs(H[k][k]))
        y[m], y[m + 1] = y[m + 1], y[m]
        H[m], H[m + 1] = H[m + 1], H[m]
        for row in B:
            row[m], row[m + 1] = row[m + 1], row[m]
        if m < n - 2:                                       # make H a triangle again
            a, b = H[m][m], H[m][m + 1]
            r = _isqrt(a * a + b * b)
            if r:
                for i in range(m, n):
                    u, v = H[i][m], H[i][m + 1]
                    H[i][m], H[i][m + 1] = (a * u + b * v) // r, (a * v - b * u) // r
        reduce(m + 1)


def _by_lattice(columns, bits, tiny, longest):
    """The same for several sums at once, such as real and imaginary parts. A relation is a short vector of the lattice of the rows (1, 0, ..., 0, x1/tiny),
    (0, 1, ..., 0, x2/tiny) and so on. No vector is shorter than all those that Gram and Schmidt make from a basis."""
    n = len(columns[0])
    rows = [[int(i == j) for j in range(n)] + [2 * c[i] // tiny for c in columns] for i in range(n)]
    b, d = _reduced_rows(rows)
    best = min(b, key=lambda row: _dot(row, row))
    if all(abs(_dot(best, c)) <= tiny * sum(map(abs, best[:n])) for c in columns) and _dot(best[:n], best[:n]) <= longest ** 2:
        return best[:n]
    return None


def _tidy(row):
    """Without a common factor, and with the first number above 0."""
    g = 0
    for v in row:
        g = _gcd(g, abs(v))
    first = next(v for v in row if v)
    return [v // g if first > 0 else -v // g for v in row]


def _digits_for(n, largest):
    """How many digits it takes to trust a relation between n numbers. Among all rows of numbers up to this size, some come that close to 0 by chance."""
    return n * len(str(largest)) + _SPARE


def _largest_for(n, digits):
    return 10 ** max((digits - _SPARE) // n, 0)


def _relation(x, largest):
    n, digits = len(x), Num.precision
    top = max(abs(v) for v in x)
    bits = (digits + 25) * 3322 // 1000 + 10
    scaled = [v / top * 2 ** bits for v in x]
    columns = [[int(v.real) for v in scaled], [int(v.imag) for v in scaled]]
    tiny = max((2 << bits) // 10 ** (digits - 2), 1)
    longest = largest * (_isqrt(n) + 1)
    if any(columns[1]):
        columns = [c for c in columns if any(c)]
        found = _by_lattice(columns, bits, tiny, longest)
    else:
        found = _pslq(columns[0], bits, tiny, longest)
    if found is None or max(map(abs, found)) > largest:
        return None
    return _tidy(found)


def integer_relation(numbers, largest=None):
    """Whole numbers a1, a2, ... with ``a1*x1 + a2*x2 + ... = 0``, found by the PSLQ algorithm.

    Parameters
    ----------
    numbers : list of number
        The numbers x1, x2, ..., which must be right to all Num.precision digits. They can be complex.
    largest : int, optional
        How large a1, a2, ... may get. Without it, as large as the digits allow: 10**((digits - 8)/n) for n numbers.

    Returns
    -------
    list of int or None
        The numbers a1, a2, ..., without a common factor, or None if there are none up to this size.

    Raises
    ------
    ValueError
        If there are fewer than two numbers, or too few digits for this size. Then a relation could be there by chance.

    See Also
    --------
    find_polynomial : Relations between the powers of a number.
    identify : Tries it with many well-known numbers.
    lattice_reduction : Another way to find them, which is used for complex numbers.
    conjecture_formula : For sequences of whole numbers.

    Notes
    -----
    A relation that it finds isn't proven, but one that holds for 8 digits more than it takes is there by chance only about once in 100 million times. To
    make sure, set Num.precision higher and try again. It works the other way, too: if it finds nothing, there is no such relation up to this size.

    Examples
    --------
    John Machin's formula for pi, from 1706: pi/4 = 4 atan(1/5) - atan(1/239)

    >>> integer_relation([pi()/4, atan(Num(1)/5), atan(Num(1)/239)])
    [1, -4, 1]

    The sum of the fourth powers of 1/n is pi**4/90, but pi**3 has nothing to do with the sum of the third powers, at least not with numbers up to a million:

    >>> integer_relation([zeta(4), pi()**4]), integer_relation([zeta(3), pi()**3], largest=10**6)
    ([90, -1], None)
    """
    x = [Num(v) for v in numbers]
    n = len(x)
    if n < 2:
        raise ValueError("a relation needs at least two numbers")
    if largest is None:
        largest = _largest_for(n, Num.precision)
        if largest < 10:
            raise ValueError(f"for {n} numbers this needs at least {n + _SPARE} digits. Set Num.precision higher, and work them out again")
    else:
        largest = _whole_number(largest, "largest")
        if largest < 1:
            raise ValueError("largest must be 1 or more")
        if _digits_for(n, largest - 1) > Num.precision:
            raise ValueError(f"for numbers up to {largest} this needs {_digits_for(n, largest - 1)} digits. "
                             "Set Num.precision higher, and work the numbers out again")
    zero = next((i for i, v in enumerate(x) if not v), None)
    if zero is not None:
        return [int(i == zero) for i in range(n)]
    return _relation(x, largest)


def find_polynomial(x, degree=8, largest=None):
    """The polynomial with whole numbers that has this root, if there is one of a low degree.

    Parameters
    ----------
    x : number
        The number, right to all Num.precision digits. It can be complex.
    degree : int, optional
        The highest degree to try.
    largest : int, optional
        How large the coefficients may get. Without it, as large as the digits allow.

    Returns
    -------
    Polynomial or None
        The polynomial of the lowest degree, whose coefficients have no common factor, or None if there is none.

    Raises
    ------
    ValueError
        If the degree is less than 1, or if there are too few digits.

    See Also
    --------
    minimal_polynomial : The same for exact elements of a number field, with proof.
    polyroots : The other way.
    integer_relation : What it is made with.

    Notes
    -----
    Like all guesses from digits it isn't proven. If the true polynomial has large coefficients, it takes more digits: about the degree plus 1 times
    as many as the largest has.

    Examples
    --------
    >>> find_polynomial(sqrt(2) + sqrt(3))
    x**4 - 10*x**2 + 1
    >>> find_polynomial(2*cos(2*pi()/7))
    x**3 + x**2 - 2*x - 1
    >>> find_polynomial(exp(2*pi()*I/5))
    x**4 + x**3 + x**2 + x + 1
    >>> print(find_polynomial(pi(), degree=4))
    None
    """
    degree = _whole_number(degree, "the degree")
    if degree < 1:
        raise ValueError("the degree must be 1 or more")
    x = Num(x)
    if not x:
        return Polynomial([0, 1])
    powers = [Num(1)]
    for d in range(1, degree + 1):
        powers.append(powers[-1] * x)
        if largest is None and _largest_for(d + 1, Num.precision) < 10:
            if d == 1:
                raise ValueError("this needs more digits. Set Num.precision higher, and work x out again")
            break
        found = integer_relation(powers, largest) if d > 1 or x.is_real() else None
        if found:
            while not found[-1]:
                found.pop()
            return Polynomial([-v for v in found] if found[-1] < 0 else found)
    return None


# ---------------------------------------------------------------------------
# What a number could be
# ---------------------------------------------------------------------------

def _usual():
    return [("pi()", pi()), ("e()", e()), ("ln(2)", ln(2)), ("euler_gamma()", euler_gamma()), ("pi()**2", pi() ** 2), ("ln(3)", ln(3)), ("zeta(3)", zeta(3)),
            ("catalan_constant()", catalan_constant()), ("sqrt(2)", sqrt(2)), ("sqrt(3)", sqrt(3)), ("sqrt(5)", sqrt(5)), ("ln(pi())", ln(pi())),
            ("pi()*sqrt(3)", pi() * sqrt(3)), ("pi()*ln(2)", pi() * ln(2)), ("ln(2)**2", ln(2) ** 2), ("1/pi()", 1 / pi())]


def _sum_text(numbers, names, below):
    """(a1*name1 + a2*name2 + ...)/below. The name "1" stands for no factor."""
    text = ""
    for a, name in zip(numbers, names):
        if a:
            size = abs(a)
            part = str(size) if name == "1" else name if size == 1 else f"{size}*{name}"
            if name.startswith("1/") and size > 1:
                part = f"{size}{name[1:]}"
            text += (" - " if a < 0 else " + ") + part if text else ("-" if a < 0 else "") + part
    if below == 1:
        return text or "0"
    return f"({text})/{below}" if sum(map(bool, numbers)) > 1 else f"{text}/{below}"


def _solved(found):
    """a0*x + a1*y1 + ... = 0 as (the numbers for x = (...)/below, below)."""
    head, *rest = found
    return ([-a for a in rest], head) if head > 0 else (rest, -head)


def _as_root(x):
    """(a + b*sqrt(c))/d, or None."""
    found = integer_relation([x * x, x, Num(1)], min(10 ** 6, _largest_for(3, Num.precision)))
    if not found or not found[0]:
        return None
    a, b, c = found
    inside, outside = b * b - 4 * a * c, 1
    for p, k in factorint(inside).items():
        outside *= int(p) ** (k // 2)
    inside //= outside * outside
    root = sqrt(Num(inside))
    sign = 1 if (2 * a * x + b) / root > 0 else -1
    g = _gcd(_gcd(abs(b), outside), 2 * a)
    return _sum_text([-b // g, sign * outside // g], ["1", f"sqrt({inside})"], 2 * a // g)


def _as_product(x):
    """2**a * 3**b * pi**c * ... with fractions as powers, or None."""
    names = ["2", "3", "5", "pi()", "e()"]
    found = integer_relation([ln(abs(x)), ln(2), ln(3), ln(5), ln(pi()), Num(1)], min(60, _largest_for(6, Num.precision)))
    if not found or not found[0]:
        return None
    powers, below = _solved(found)
    above, under, whole = [], [], [1, 1]
    for name, a in zip(names, powers):
        if a:
            g = _gcd(abs(a), below)
            top, bottom = abs(a) // g, below // g
            if bottom == 1 and name.isdigit():
                whole[a < 0] *= int(name) ** top
                continue
            root = f"sqrt({name})" if bottom == 2 else name
            text = root if bottom <= 2 and top == 1 else f"{root}**{top}" if bottom <= 2 else f"{name}**(Num({top})/{bottom})"
            (above if a > 0 else under).append(text)
    above, under = ([str(n)] * (n > 1) + part for n, part in zip(whole, (above, under)))
    if all(t.isdigit() for t in above + under):             # a fraction with large numbers
        return f"Num({whole[0] if x.real > 0 else -whole[0]})/{whole[1]}"
    text = "*".join(above) or "1"
    if under:
        text += "/" + (under[0] if len(under) == 1 else "(" + "*".join(under) + ")")
    return text if x.real > 0 else "-" + text


def identify(x, constants=None):
    """A formula for a number, guessed from its digits.

    Parameters
    ----------
    x : number
        A real number, right to all Num.precision digits.
    constants : dict or list of str, optional
        Other numbers that could be in it: ``{"name": number}``, or names of functions without inputs such as ``["gelfond_constant"]``. Then only sums of
        fractions of these are tried.

    Returns
    -------
    str or None
        The formula as Python code with the names of ashmath, or None if nothing was found.

    Raises
    ------
    ValueError
        If x isn't real, or if there are fewer than 30 digits.

    See Also
    --------
    integer_relation : Tries it with your own numbers, all at the same time.
    find_polynomial : For roots of polynomials.
    conjecture_formula : For sequences.
    proven_value : Digits that are sure to be right.

    Notes
    -----
    It tries fractions, numbers with a square root, products of powers of 2, 3, 5, pi and e, and then a fraction plus fractions of one or two well-known constants. A
    formula must fit at least 8 digits more than it takes to choose its numbers. That makes a wrong guess rare, but it is no proof.

    Examples
    --------
    >>> identify(nsum(lambda n: 1/n**2, 1, inf))
    'pi()**2/6'
    >>> identify(cos(pi()/5)), identify(gamma(Num(1)/2)), identify(Num(22)/7)
    ('(1 + sqrt(5))/4', 'sqrt(pi())', 'Num(22)/7')
    >>> identify(integral(0, 1, lambda x: ln(1 + x), precision=50))
    '-1 + 2*ln(2)'
    >>> identify(exp(pi()) + 3, ["gelfond_constant"])
    '3 + gelfond_constant()'
    """
    x = Num(x)
    if not x.is_real():
        raise ValueError("this needs a real number. Try its real and imaginary parts")
    if Num.precision < 30:
        raise ValueError("this needs at least 30 digits. Set Num.precision higher, and work x out again")
    if not x:
        return "0"
    found = integer_relation([x, Num(1)], min(10 ** 9, _largest_for(2, Num.precision)))
    if found:
        (a,), below = _solved(found)
        return str(a) if below == 1 else f"Num({a})/{below}"
    if constants is None:
        for way in (_as_root, _as_product):
            text = way(x)
            if text:
                return text
        names = _usual()
    elif isinstance(constants, dict):
        names = [(str(name), Num(value)) for name, value in constants.items()]
    else:
        unknown = [name for name in constants if not callable(LIBRARY.get(name))]
        if unknown:
            raise ValueError(f"{unknown[0]} isn't the name of a constant in ashmath. Give a dict with names and numbers")
        names = [(f"{name}()", LIBRARY[name]()) for name in constants]
    for name, value in names:
        found = integer_relation([x, Num(1), value], min(10 ** 5, _largest_for(3, Num.precision)))
        if found and found[0]:
            return _sum_text(*_two(found, ["1", name]))
    for i, (name, value) in enumerate(names):
        for other, second in names[:i]:
            found = integer_relation([x, Num(1), second, value], min(1000, _largest_for(4, Num.precision)))
            if found and found[0]:
                return _sum_text(*_two(found, ["1", other, name]))
    return None


def _two(found, names):
    numbers, below = _solved(found)
    return numbers, names, below
