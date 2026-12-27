"""Reads the texts of type theory."""

import re

from .values import TypingError

__all__ = []

# What is read is a tuple again, but with names for variables:
#     ("name", x, up)   ("num", n)   ("type", n)   ("hole",)   ("app", f, a, hidden)   ("typed", a, type)
#     ("lam", [(name, hidden, type or None), ...], body)   ("pi", name, hidden, a, b)
#     ("pair type", name, a, b)   ("=", a, b)   ("+", a, b)   ("*", a, b)

_TOKEN = re.compile(r"\s*(->|=>|[^\W\d]\w*'*(?:\.rec\b)?(?:\^\d+)?|\d+|\S)")
_WORDS = {"→": "->", "=>": "->", "λ": "\\", "×": "*", "forall": "∀", "∀": "∀", "Π": "∀"}
_NAME = re.compile(r"[^\W\d]\w*'*(\.rec)?(\^\d+)?$")


class _Reader:

    def __init__(self, text):
        self.text, self.tokens, self.place, end = text, [], 0, 0
        text = text.replace("λ", "\\").replace("Π", "∀")
        while text[end:].strip():
            found = _TOKEN.match(text, end)
            self.tokens.append(_WORDS.get(found[1], found[1]))
            end = found.end()
        self.tokens.append("")

    @property
    def token(self):
        return self.tokens[self.place]

    def next(self):
        self.place += 1
        return self.tokens[self.place - 1]

    def problem(self):
        return TypingError(f"didn't expect {self.token!r} in {self.text!r}" if self.token else f"{self.text!r} ends too early")

    def need(self, token):
        if self.token != token:
            raise self.problem()
        self.place += 1

    def is_name(self):
        return bool(_NAME.match(self.token)) and self.token != "Type"

    def whole(self):
        try:
            tree = self.term()
        except RecursionError:
            raise TypingError("the text has too many brackets inside each other") from None
        if self.token:
            raise self.problem()
        return tree

    def group(self):
        """(x y : A) or {x y : A} as [(name, hidden, type)], or None if there is something else here."""
        start, hidden = self.place, self.token == "{"
        if self.token not in ("(", "{"):
            return None
        self.place += 1
        names = []
        while self.is_name() and "." not in self.token and "^" not in self.token:
            names.append(self.next())
        if not names or self.token != ":":
            self.place = start
            return None
        self.place += 1
        a = self.term()
        self.need("}" if hidden else ")")
        return [(name, hidden, a) for name in names]

    def groups(self):
        found, some = [], self.group()
        while some:
            found += some
            some = self.group()
        return found

    def term(self):
        if self.token == "\\":
            return self.function()
        start, every = self.place, self.token == "∀"
        self.place += every
        inputs = self.groups()
        if inputs and self.token in (("->", ",") if every else ("->",)):
            self.place += 1
            b = self.term()
            for name, hidden, a in inputs[::-1]:
                b = ("pi", name, hidden, a, b)
            return b
        if every:
            raise self.problem()
        self.place = start
        a = self.joined(2)
        if self.token == "->":
            self.place += 1
            return ("pi", "_", False, a, self.term())
        return a

    def function(self):
        self.need("\\")
        inputs = []
        while self.token != ".":
            some = self.group()
            if some:
                inputs += some
            elif self.token == "{":
                self.place += 1
                while self.is_name():
                    inputs.append((self.next(), True, None))
                self.need("}")
            elif self.is_name():
                inputs.append((self.next(), False, None))
            else:
                raise self.problem()
        self.place += 1
        if not inputs:
            raise self.problem()
        return ("lam", inputs, self.term())

    def joined(self, strength):
        """What is joined by = (2), + (3) or * (4)."""
        if strength == 5:
            return self.applied()
        if strength == 4:                                 # (x : A) * B
            start, some = self.place, self.group()
            if some and self.token == "*" and not some[0][1]:
                self.place += 1
                b = self.function() if self.token == "\\" else self.joined(4)
                for name, _, a in some[::-1]:
                    b = ("pair type", name, a, b)
                return b
            self.place = start
        sign = {2: "=", 3: "+", 4: "*"}[strength]
        a = self.joined(strength + 1)
        if self.token != sign:
            return a
        self.place += 1
        return (sign, a, self.joined(strength + (sign == "=")))

    def applied(self):
        f = self.single()
        if f is None:
            raise self.problem()
        while True:
            if self.token == "{":
                self.place += 1
                f = ("app", f, self.term(), True)
                self.need("}")
                continue
            if self.token == "\\":                       # a function can come last without brackets
                return ("app", f, self.function(), False)
            a = self.single()
            if a is None:
                return f
            f = ("app", f, a, False)

    def single(self):
        token = self.token
        if token == "(":
            self.place += 1
            a = self.term()
            if self.token == ":":
                self.place += 1
                a = ("typed", a, self.term())
            self.need(")")
            return a
        if token == "_":
            self.place += 1
            return ("hole",)
        if token == "Type":
            self.place += 1
            return ("type", int(self.next()) if self.token.isdigit() else 0)
        if token.isdigit():
            self.place += 1
            return ("num", int(token))
        if self.is_name():
            self.place += 1
            name, _, up = token.partition("^")
            return ("name", name, int(up or 0))
        return None


def _read(text):
    if not isinstance(text, str):
        raise TypeError(f"a term is a text, not {type(text).__name__}")
    return _Reader(text).whole()


def _read_data(text):
    """(name, parameters, type, [(name, type)]) from the lines of a new type."""
    lines = [line.strip().lstrip("|").strip() for line in text.strip().split("\n")]
    lines = [line for line in lines if line]
    if not lines:
        raise TypingError("the text is empty")
    head = _Reader(lines[0])
    if not head.is_name():
        raise head.problem()
    name, parameters = head.next(), head.groups()
    kind = ("type", 0)
    if head.token:
        head.need(":")
        kind = head.term()
        if head.token:
            raise head.problem()
    constructors = []
    for line in lines[1:]:
        one = _Reader(line)
        if not one.is_name():
            raise one.problem()
        names = [one.next()]
        while one.token == ",":
            one.place += 1
            if not one.is_name():
                raise one.problem()
            names.append(one.next())
        one.need(":")
        a = one.term()
        if one.token:
            raise one.problem()
        constructors += [(own, a) for own in names]
    return name, parameters, kind, constructors
