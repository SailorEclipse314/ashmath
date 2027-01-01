"""Reads text such as "3^^4", "{3, 4 (1) 2}", "E100##100", "E100#^#100", "f_{w+1}(5)" and "(10^^10)!"."""

import re

from ..core.num import Num
from .large_number import (
    LargeNumber, ackermann_number, array, arrows, factorial_of, graham, growing, hyper_e, spaced_array)
from ..ordinal_theory.ordinals import Ordinal, _power

__all__ = []

TOKEN = re.compile(r"\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
                   r"|(?P<name>graham|[EGAgf]_?)|(?P<arrows>\^+|↑+)|(?P<marks>\#+)|(?P<sign>\*\*|\S))")


def read(text):
    reader = _Reader(text)
    value = reader.total()
    if reader.kind:
        reader.fail()
    return value


class _Reader:
    """The rules, from loosest to tightest: +, then *, then arrows, which go from right to left, then !."""

    def __init__(self, text):
        self.text = text
        self.end = 0
        self.take()

    def fail(self):
        raise ValueError(f"can't read {self.text!r} as a number")

    def take(self):
        """Go on to the next token, and give this one."""
        old = getattr(self, "token", "")
        found = TOKEN.match(self.text, self.end)
        self.kind, self.token = (found.lastgroup, found.group(found.lastgroup)) if found else (None, "")
        self.end = found.end() if found else self.end
        return old

    def need(self, sign):
        if self.token != sign:
            self.fail()
        self.take()

    def total(self):
        value = self.product()
        while self.token == "+":
            self.take()
            value = value + self.product()
        return value

    def product(self):
        value = self.tower()
        while self.token in ("*", "·", "×"):
            self.take()
            value = value * self.tower()
        return value

    def tower(self):
        value = self.one()
        if self.token == "!":
            self.take()
            value = factorial_of(value)
            if self.token == "!":
                raise ValueError(f"{self.text!r} has !!, which can mean two things. Write (3!)! for the factorial of 3!")
        if self.kind == "arrows":
            return arrows(value, self.after_arrows(len(self.take())), self.count)
        if self.token == "**":
            self.take()
            return arrows(value, self.tower(), 1)
        if self.token == "{":
            self.take()
            count = self.total()
            self.need("}")
            return arrows(value, self.tower(), count)
        return value

    def after_arrows(self, count):
        value = self.tower()
        self.count = count
        return value

    def one(self):
        if self.kind == "number":
            return LargeNumber(Num(self.take()))
        if self.kind == "name":
            return getattr(self, "read_" + self.token.rstrip("_"))(self.take().endswith("_"))
        if self.token == "(":
            return self.in_brackets()
        if self.token == "{":
            self.take()
            entries = [self.total()]
            while self.token != "}":
                if self.token == ",":
                    self.take()
                    entries.append(self.total())
                    continue
                separator = self.separator()
                if separator is None:
                    self.fail()
                entries.append(separator)
                entries.append(LargeNumber(1) if self.separator(look=True) else self.total())
            self.take()
            return entries_with_separators(entries)
        self.fail()

    def separator(self, look=False):
        """The text in a pair of brackets such as (1), if it comes before an entry or another pair."""
        if self.token != "(":
            return None
        end = closing(self.text, self.end)
        after = self.text[end:].lstrip()[:1] if end else ""
        if not after or after in ",})+*^!↑·×":
            return None
        inside = self.text[self.end:end - 1]
        if not look:
            self.end = end
            self.take()
        return Separator(inside)

    def in_brackets(self):
        self.need("(")
        value = self.total()
        self.need(")")
        return value

    def read_E(self, below):
        base = 10
        if below:
            self.fail()
        if self.token == "[":
            self.take()
            base = self.total()
            self.need("]")
        entries = []
        while True:
            entry = self.one()
            start = self.end - len(self.token)
            if not re.match(r"\(*#", self.text[start:]):
                return hyper_e(base, entries, entry)
            marks = _Delimiter(self.text, start)
            entries.append((entry, marks.value))
            self.end = marks.end
            self.take()

    def read_G(self, below):
        if below:
            self.fail()
        return graham(64)

    def read_graham(self, below):
        return graham(64)

    def read_g(self, below):
        step = self.one()
        if not below or not isinstance(step.value, int):
            self.fail()
        return graham(step.value)

    def read_A(self, below):
        self.need("(")
        m = self.total()
        self.need(",")
        n = self.total()
        self.need(")")
        return ackermann_number(m, n)

    def read_f(self, below):
        if not below:
            self.fail()
        # the level is an ordinal, so it has its own rules: all of it is in { }, or it is one number, letter or name
        start = self.end - len(self.token)
        if self.token == "{":
            end = closing(self.text, self.end)
            level = self.text[start + 1:(end or 0) - 1]
        else:
            rest = re.compile(r"\d+|[wω]|(?:epsilon|zeta|Gamma|[eεζΓ])_?[\d₀-₉]+").match(self.text, start)
            end, level = (rest.end(), rest.group()) if rest else (None, "")
        if not end:
            self.fail()
        self.end = end
        self.take()
        return growing(level, self.in_brackets())


def closing(text, start):
    """The place after the bracket that closes the one before start, or None."""
    depth = 1
    for i in range(start, len(text)):
        depth += (text[i] in "({") - (text[i] in ")}")
        if not depth:
            return i + 1
    return None


class Separator:
    """What is between two entries of an array: (1), (2), (w + 1), or a list such as (0, 1) for w."""

    def __init__(self, text):
        parts = re.split(r",(?![^(]*\))", text)
        value = Ordinal(0)
        for i, part in reversed(list(enumerate(parts))):
            if len(parts) > 1 and not part.strip().isdigit():
                raise ValueError(f"({text}) isn't a separator of an array")
            value = value + _power(Ordinal(i)) * Ordinal(part) if len(parts) > 1 else Ordinal(part)
        self.value = value


def entries_with_separators(entries):
    """An array from its entries, with a Separator between two of them where it isn't a comma."""
    if not any(isinstance(x, Separator) for x in entries):
        return array(entries)
    place, cells, separated = None, {}, False
    for x in entries:
        if isinstance(x, Separator):
            if place is None or separated:
                raise ValueError("a separator must be between two entries of an array")
            place, separated = place + _power(x.value), True
        else:
            if not separated:
                place = Ordinal(0) if place is None else place + 1
            cells[place], separated = x, False
    if separated:
        raise ValueError("an array can't end with a separator")
    one = LargeNumber(1)
    first, second = cells.pop(Ordinal(0)), cells.pop(Ordinal(1), one)
    if all(k.is_finite() for k in cells):
        return array([first, second] + [cells[k] for k in sorted(cells)])
    return spaced_array(first, second, cells)


class _Delimiter:
    """Reads a delimiter of Hyper-E or Cascading-E, such as ##, #^{8} or #^#*#. Its value is the X of #^X."""

    def __init__(self, text, start):
        self.text, self.end = text, start
        self.value = self.product()

    def next(self, pattern):
        found = re.compile(r"\s*(" + pattern + ")").match(self.text, self.end)
        if not found:
            return None
        self.end = found.end()
        return found.group(1)

    def fail(self):
        raise ValueError(f"can't read {self.text!r} as a number: a delimiter is wrong")

    def product(self):
        value = self.factor()
        while self.next(r"\*(?=\s*\(*\s*#)"):
            after = self.factor()
            if value.terms[-1][0] < after.terms[0][0]:
                raise ValueError(f"in the delimiters of {self.text!r}, no part can be below the next one, as in #*#^#. "
                                 "Write #^#*#")
            value = value + after
        return value

    def factor(self):
        row = self.next(r"\#+")
        if row:
            value = Ordinal(len(row))
        elif self.next(r"\("):
            value = self.product()
            if not self.next(r"\)"):
                self.fail()
        else:
            self.fail()
        if not self.next(r"\^"):
            return value
        if row and len(row) > 1:
            raise ValueError(f"{self.text!r} has a power of more than one #. Write #^(...) or (##)^(...)")
        opened = self.next(r"[({]")
        number = self.next(r"\d+")
        if number:
            power = Ordinal(int(number))
        elif opened:
            power = _power(self.product())
        else:
            power = _power(self.factor())
        if not power.terms or opened and not self.next(r"\)" if opened == "(" else r"\}"):
            self.fail()
        return value * power
