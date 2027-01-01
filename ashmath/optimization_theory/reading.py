"""Reading goals and conditions such as "3*x + 5*y" and "x + 2*y <= 4", exactly."""

import ast
import re

from ..core.fraction import Fraction
from ..core.num import Num

__all__ = []


def _exact(v, what="a number"):
    """An int, Fraction, Num, float or text as a Fraction."""
    if isinstance(v, (int, Fraction)) and not isinstance(v, bool):
        return Fraction(v)
    if isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*/\s*\d+\s*", v):
        return Fraction(v.replace(" ", ""))
    v = Num(v)
    if not v.is_real():
        raise ValueError(f"{what} must be real")
    m, e = v._re
    return Fraction(m * 10 ** e) if e >= 0 else Fraction(m, 10 ** -e)


def _shown(v):
    """A Fraction as an int if it is whole."""
    return int(v) if v.denominator == 1 else v


# A polynomial of degree 2 or less is a dictionary {names in order: factor}: x*y + 3 is {("x", "y"): 1, (): 3}.

def _add(a, b, c=1):
    out = dict(a)
    for key, v in b.items():
        out[key] = out.get(key, 0) + c * v
    return {key: v for key, v in out.items() if v}


def _multiply(a, b, text):
    out = {}
    for p, v in a.items():
        for q, w in b.items():
            key = tuple(sorted(p + q))
            if len(key) > 2:
                raise ValueError(f"{text!r} has a power above 2")
            out[key] = out.get(key, 0) + v * w
    return {key: v for key, v in out.items() if v}


_COMPARISONS = {ast.LtE: "<=", ast.GtE: ">=", ast.Eq: "=", ast.Lt: "<", ast.Gt: ">"}


class _Reader:
    """Turns text into polynomials, and remembers the names in the order they come."""

    def __init__(self):
        self.names = []

    def tree(self, text):
        if not isinstance(text, str):
            raise TypeError('goals and conditions are text, like "x + 2*y <= 4"')
        code = re.sub(r"(?<![<>=!])=(?!=)", "==", text.replace("^", "**").replace("≤", "<=").replace("≥", ">=")).strip()
        try:
            return ast.parse(code, mode="eval").body, code
        except (SyntaxError, ValueError):
            raise ValueError(f"{text!r} can't be read. Write it like 2*x + y/3 <= 4") from None

    def polynomial(self, node, code):
        """The parts of an expression."""
        text = ast.unparse(node)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            v = _exact(ast.get_source_segment(code, node).replace("_", ""))
            return {(): v} if v else {}
        if isinstance(node, ast.Name):
            if node.id not in self.names:
                self.names.append(node.id)
            return {(node.id,): Fraction(1)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return _add({}, self.polynomial(node.operand, code), -1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp):
            a, b = self.polynomial(node.left, code), self.polynomial(node.right, code)
            number = b.get((), Fraction(0)) if set(b) <= {()} else None
            if isinstance(node.op, ast.Add):
                return _add(a, b)
            if isinstance(node.op, ast.Sub):
                return _add(a, b, -1)
            if isinstance(node.op, ast.Mult):
                return _multiply(a, b, text)
            if isinstance(node.op, ast.Div) and number is not None:
                if not number:
                    raise ZeroDivisionError(f"{text!r} divides by 0")
                return {key: v / number for key, v in a.items()}
            if isinstance(node.op, ast.Pow) and number is not None and number in (0, 1, 2):
                return {(): Fraction(1)} if not number else a if number == 1 else _multiply(a, a, text)
        raise ValueError(f"{text!r} isn't made of numbers, names, + - * and /, with powers up to 2")

    def goal(self, text):
        return self.polynomial(*self.tree(text))

    def conditions(self, text):
        """[(sum without a number, "<=" or ">=" or "=", number)]. "1 <= x <= 3" gives two."""
        node, code = self.tree(text)
        if not isinstance(node, ast.Compare):
            raise ValueError(f"{text!r} has no <=, >= or =")
        sides, out = [self.polynomial(s, code) for s in [node.left] + node.comparators], []
        for op, a, b in zip(node.ops, sides, sides[1:]):
            op = _COMPARISONS.get(type(op))
            if op in ("<", ">", None):
                raise ValueError(f"{text!r} needs <=, >= or =. With < or > there may be no best place, only ones that are closer and closer")
            both = _add(a, b, -1)
            number = -both.pop((), Fraction(0))
            if any(len(key) > 1 for key in both):
                raise ValueError(f"{text!r} isn't linear")
            out.append(({key[0]: v for key, v in both.items()}, op, number))
        return out


def _written(form, number=0):
    """The text of a sum {name: factor} and a number. Two names in a tuple are a product."""
    text = ""
    for name, v in list(form.items()) + [(None, Fraction(number))]:
        if not v:
            continue
        if isinstance(name, tuple):
            name = f"{name[0]}**2" if len(name) == 2 and name[0] == name[1] else "*".join(name)
        size = abs(v)
        part = str(size) if name is None else name if size == 1 else f"{size.numerator if size.numerator != 1 else ''}{'*' * (size.numerator != 1)}{name}"
        if name is not None and size.denominator != 1:
            part += f"/{size.denominator}"
        text += (" - " if v < 0 else " + ") + part if text else ("-" if v < 0 else "") + part
    return text or "0"
