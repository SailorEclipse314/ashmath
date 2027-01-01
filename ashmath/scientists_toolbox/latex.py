"""Results as LaTeX, for papers."""

from ..constants.physical import PhysicalConstant
from ..core.expressions import Expr, _Formula, _cv, _trace, _var_names
from ..core.fraction import Fraction
from ..core.interval import Interval
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..data_tables.columns import Column, short_number
from ..data_tables.tables import Table
from ..error_propagation.measurement import Measurement, unit_as_latex
from ..physics.quantities import Quantity
from .fit_reports import FitReport

__all__ = ["to_latex"]

_GREEK = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega "
          "Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega").split()
_FUNCTIONS = {"sin": r"\sin", "cos": r"\cos", "tan": r"\tan", "sec": r"\sec", "csc": r"\csc", "cot": r"\cot", "asin": r"\arcsin", "acos": r"\arccos", "atan": r"\arctan", "sinh": r"\sinh",
              "cosh": r"\cosh", "tanh": r"\tanh", "ln": r"\ln", "gamma": r"\Gamma", "zeta": r"\zeta", "arg": r"\arg", "real": r"\operatorname{Re}", "imag": r"\operatorname{Im}"}
_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
            "<": r"\textless{}", ">": r"\textgreater{}"}


def _words(text):
    """Plain text with the letters escaped that mean something in LaTeX."""
    return "".join(_SPECIAL.get(c, c) for c in str(text)).replace("\n", " ")


def _name(name):
    """x_max as x_{\\mathrm{max}}, omega as \\omega."""
    head, _, below = name.partition("_")
    if not below and head and head[-1].isdigit():                       # x1
        cut = len(head.rstrip("0123456789"))
        if cut:
            head, below = head[:cut], head[cut:]
    if head in _GREEK:
        head = "\\" + head
    elif len(head) > 1:
        head = rf"\mathrm{{{_words(head)}}}"
    if not below:
        return head
    return f"{head}_{{{below if below.isdigit() or len(below) == 1 else rf'{chr(92)}{below}' if below in _GREEK else rf'{chr(92)}mathrm{{{_words(below)}}}'}}}"


def _number(v, digits):
    if not v.is_real():
        re, im = v.real, v.imag
        unit = _number(abs(im), digits)
        unit = "i" if unit == "1" else unit + r"\, i"
        if not re:
            return ("-" if im < 0 else "") + unit
        return f"{_number(re, digits)} {'-' if im < 0 else '+'} {unit}"
    text = str(v) if digits is None else short_number(v, digits)
    number, e, power = text.partition("e")
    if not e:
        return number
    power = str(int(power))
    return rf"10^{{{power}}}" if number == "1" else rf"-10^{{{power}}}" if number == "-1" else rf"{number} \times 10^{{{power}}}"


# ---------------------------------------------------------------------------
# Formulas. Every part comes with how tightly it holds together: 1 for sums,
# 2 for products, 3 for a minus sign, 4 for powers and 5 for the rest.
# ---------------------------------------------------------------------------

def _formula(t, names, digits):
    op, args = t.op, t.args

    def part(x, need=0):
        text, level = _formula(x, names, digits)
        return text if level >= need else rf"\left({text}\right)"
    if op == "x":
        return _name(names[args[0]]), 5
    if op == "c":
        v = args[0]
        text = _number(v, digits)
        return text, 1 if not v.is_real() and v.real else 3 if text.startswith("-") else 2 if r"\times" in text or "i" in text and text != "i" else 4 if text.startswith("10^") else 5
    if op in ("pi", "e", "euler_gamma"):
        return {"pi": r"\pi", "e": "e", "euler_gamma": r"\gamma"}[op], 5
    if op == "q":
        return to_latex(args[0], digits), 2
    if op == "f":
        name, x = args
        if name == "sqrt":
            return rf"\sqrt{{{part(x)}}}", 5
        if name == "exp":
            return f"e^{{{part(x)}}}", 4
        if name == "abs":
            return rf"\left|{part(x)}\right|", 5
        if name == "conjugate":
            return rf"\overline{{{part(x)}}}", 5
        if name in ("floor", "ceil"):
            return rf"\left\l{name}{part(x)}\right\r{name}", 5
        return rf"{_FUNCTIONS.get(name) or chr(92) + 'operatorname{' + _words(name) + '}'}\left({part(x)}\right)", 5
    if op == "of":
        name, *inside = args
        head = _FUNCTIONS.get(name) or rf"\operatorname{{{_words(name)}}}"
        return rf"{head}\left({', '.join(part(x) for x in inside)}\right)", 5
    if op == "u":
        name, by, orders, *inside = args
        head, total = _name(name), sum(orders)
        if total and len(by) == 1:
            head += "'" * total if total <= 3 else f"^{{({total})}}"
        elif total:
            top = r"\partial" + (f"^{{{total}}}" if total > 1 else "")
            below = r"\, ".join(rf"\partial {_name(v)}" + (f"^{{{n}}}" if n > 1 else "") for v, n in zip(by, orders) if n)
            head = rf"\frac{{{top} {head}}}{{{below}}}"
        return rf"{head}\left({', '.join(part(x) for x in inside)}\right)", 5
    if op == "root":
        return rf"\sqrt[{args[1]}]{{{part(args[0])}}}", 5
    if op == "neg":
        return "-" + part(args[0], 2), 3
    a, b = args
    if op == "+":
        right = part(b, 1)
        return (f"{part(a, 1)} - {right[1:]}" if right.startswith("-") and _formula(b, names, digits)[1] >= 2 else f"{part(a, 1)} + {right}"), 1
    if op == "-":
        return f"{part(a, 1)} - {part(b, 2) if not part(b, 2).startswith('-') else chr(92) + 'left(' + part(b, 2) + chr(92) + 'right)'}", 1
    if op == "*":
        left, right = part(a, 2), part(b, 2)
        if right.startswith("-"):
            right = rf"\left({right}\right)"
        dot = r" \cdot " if right[0].isdigit() or right.startswith(r"\frac") and left[-1].isdigit() else r" \, " if left[-1].isalpha() and right[0].isalpha() and "\\" in left[-8:] else " "
        return left + dot + right, 2
    if op == "/":
        return rf"\frac{{{part(a)}}}{{{part(b)}}}", 4.5
    base, power = a, b
    if base.op == "f" and base.args[0] in _FUNCTIONS and power.op == "c" and _cv(power).is_integer() and _cv(power) > 0:       # sin^2(x)
        return rf"{_FUNCTIONS[base.args[0]]}^{{{part(power)}}}\left({part(base.args[1])}\right)", 4
    return f"{part(base, 5)}^{{{part(power)}}}", 4


def to_latex(x, digits=6, name=None):
    """Something as LaTeX, to paste into a paper.

    Parameters
    ----------
    x : anything with numbers
        A number, Fraction, Quantity, Measurement, Vector, Matrix, a function, a Table, a FitReport, or a list of these.
    digits : int or None
        How many digits of each number, None for all. The uncertainty of a Measurement gets 2 digits, and its value as many as that needs.
    name : str, optional
        What x is called. Then you get an equation, like ``f(x) = ...``.

    Returns
    -------
    str
        The LaTeX. Numbers and formulas are for math mode, between dollar signs. A Table or a FitReport is a tabular.

    Raises
    ------
    ValueError
        If a function can't be written as a formula.
    TypeError
        If there is no way to write x.

    See Also
    --------
    notebook_math : Shows results like this in a notebook.
    Measurement.report : Plain text for reports.
    formula : Functions as formulas in Python's way of writing.

    Examples
    --------
    >>> print(to_latex(derivative(lambda x: sin(x)/x)))
    \\frac{x \\cos\\left(x\\right) - \\sin\\left(x\\right)}{x^{2}}
    >>> print(to_latex(lambda t: exp(-t**2/2), name="f"))
    f\\left(t\\right) = e^{-\\frac{t^{2}}{2}}
    >>> print(to_latex(Quantity("6.02214076e23 1/mol")), to_latex(Measurement("9.81 +- 0.02 m/s^2"), name="g"), sep="   ")
    6.02214 \\times 10^{23}\\,\\mathrm{mol}^{-1}   g = 9.810 \\pm 0.020\\,\\mathrm{m}/\\mathrm{s}^{2}
    >>> print(to_latex(Matrix([[1, 0.5], [0, 1]])))
    \\begin{pmatrix} 1 & 0.5 \\\\ 0 & 1 \\end{pmatrix}
    >>> print(to_latex(Table({"metal": ["Fe", "Al"], "density [g/cm^3]": [7.87, 2.70]})))
    \\begin{tabular}{lr}
    \\hline
    metal & density [$\\mathrm{g}/\\mathrm{cm}^{3}$] \\\\
    \\hline
    Fe & 7.87 \\\\
    Al & 2.7 \\\\
    \\hline
    \\end{tabular}
    """
    if digits is not None and (isinstance(digits, bool) or not isinstance(digits, int) or digits < 1):
        raise ValueError("digits must be 1 or more, or None for all")
    text = _latex(x, digits)
    if name is None:
        return text
    if isinstance(x, (Table, FitReport, str)):
        raise ValueError("only numbers and formulas can have a name")
    inputs = ""
    if callable(x) and not isinstance(x, (PhysicalConstant, Vector)):
        inputs = rf"\left({', '.join(map(_name, _var_names(x)))}\right)"
    return f"{_name(name)}{inputs} = {text}"


def _cell(v, digits):
    if v is None:
        return ""
    if isinstance(v, (str, bool)):
        return _words(v)
    text = _latex(v, digits)
    return text if "\\" not in text and "^" not in text and not text.startswith("-") else f"${text}$"


def _tabular(table, digits):
    columns = list(table._columns.items())
    if not columns:
        raise ValueError("the table is empty")
    form = "".join("r" if c.kind in ("number", "measurement") else "l" for _, c in columns)
    top = " & ".join(_words(name) + (f" [${unit_as_latex(c._units)}$]" if c._units else "") for name, c in columns)
    rows = [" & ".join(_cell(v, digits) for v in row) + r" \\" for row in zip(*[c._values for _, c in columns])]
    return "\n".join([rf"\begin{{tabular}}{{{form}}}", r"\hline", top + r" \\", r"\hline", *rows, r"\hline", r"\end{tabular}"])


def _latex(x, digits):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return rf"\text{{{_words(x)}}}"
    if isinstance(x, (int, float, complex)):
        x = Num(x)
    if isinstance(x, Num):
        return _number(x, digits)
    if isinstance(x, Fraction):
        return ("-" if x < 0 else "") + (str(abs(x.numerator)) if x.denominator == 1 else rf"\frac{{{abs(x.numerator)}}}{{{x.denominator}}}")
    if isinstance(x, Measurement):
        return x.report("latex") if x._parts else _latex(x.quantity, digits)
    if isinstance(x, PhysicalConstant):
        return _latex(Measurement(x), digits)
    if isinstance(x, Quantity):
        text = _latex(x._value, digits)
        if isinstance(x._value, Num) and not x._value.is_real() and x._value.real:
            text = rf"\left({text}\right)"
        return text + (rf"\,{unit_as_latex(x._units)}" if x._units else "")
    if isinstance(x, Interval):
        return rf"\left[{_number(x.lower, digits)}, {_number(x.upper, digits)}\right]"
    if isinstance(x, Expr):
        return _formula(x, ["x", "y", "z", "w", "u", "v", "s", "t"], digits)[0]
    if isinstance(x, Vector):
        return r"\begin{pmatrix} " + r" \\ ".join(_latex(c, digits) for c in x) + r" \end{pmatrix}"
    if isinstance(x, Matrix):
        return r"\begin{pmatrix} " + r" \\ ".join(" & ".join(_latex(c, digits) for c in row) for row in x.entries) + r" \end{pmatrix}"
    if isinstance(x, Table):
        return _tabular(x, digits)
    if isinstance(x, FitReport):
        rows = [f"${_name(m._name)}$ & ${m.report('latex')}$ \\\\" for m in x.parameters]
        if x.df:
            rows.append(r"\hline")
            rows.append(rf"$\chi^2/\mathrm{{df}}$ & ${_number(x.chi_square, 4)}/{x.df}$ \\" if x._known else rf"scatter & ${_number(x.sigma, 4)}$ \\")
        return "\n".join([r"\begin{tabular}{lr}", r"\hline", r"parameter & value \\", r"\hline", *rows, r"\hline", r"\end{tabular}"])
    if isinstance(x, (list, tuple, Column)):
        left, right = ("(", ")") if isinstance(x, tuple) else ("[", "]")
        return rf"\left{left}{', '.join(_latex(c, digits) for c in x)}\right{right}"
    if isinstance(x, type) or not callable(x):
        raise TypeError(f"can't write {type(x).__name__} as LaTeX")
    tree, names = (x.tree, x.vars) if isinstance(x, _Formula) and x.tree is not None else _trace(x)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: {_trace.why}")
    return _formula(tree, names, digits)[0]
