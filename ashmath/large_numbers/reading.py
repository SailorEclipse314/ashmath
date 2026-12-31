"""Reads text such as "3^^4", "{3, 4, 2}", "E100##100", "f_{w+1}(5)" and "(10^^10)!"."""

import re

from ..core.num import Num
from .large_number import (
    LargeNumber, ackermann_number, array, arrows, factorial_of, graham, growing, hyper_e)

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
            while self.token == ",":
                self.take()
                entries.append(self.total())
            self.need("}")
            return array(entries)
        self.fail()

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
            if self.kind != "marks":
                return hyper_e(base, entries, entry)
            entries.append((entry, len(self.take())))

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
        # the level is an ordinal, so it has its own rules: all of it is in { } or one number or letter
        rest = re.compile(r"\{((?:[^{}]|\{[^{}]*\})*)\}|(\d+|[wω])").match(
            self.text, self.end - len(self.token))
        if not rest:
            self.fail()
        self.end = rest.end()
        self.take()
        return growing(rest.group(1) or rest.group(2), self.in_brackets())
