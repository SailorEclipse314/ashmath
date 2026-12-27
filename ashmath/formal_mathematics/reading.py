"""Reads and writes theories as text."""

import re

__all__ = ["LibraryError"]

# ---------------------------------------------------------------------------
# help(FormalLibrary) explains how a theory is written. Here each part of it,
# such as "theorem name: statement" with what is below it, becomes a Part.
# ---------------------------------------------------------------------------

KINDS = ("axiom", "schema", "definition", "unique", "assumed", "theorem")
_HEAD = re.compile(r"(theory|include|" + "|".join(KINDS) + r")\s+(.*)$")
_GOES_ON = re.compile(r"(->|<->|→|↔|:|,|=|\+|\*|\b(and|or|not|in))$")

_STARTS = re.compile(r"\s+(->|<->|→|↔|(and|or)\b)")


class LibraryError(ValueError):
    """The text of a theory has a mistake, or one of its proofs doesn't work.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int, optional
        The number of the line in the text, from 1.

    See Also
    --------
    FormalLibrary : Reads such texts, and explains how to write them.
    ProofError : The same for a single proof.

    Examples
    --------
    >>> L = FormalLibrary()
    >>> L.add('''
    ... theory flips: Flips
    ... axiom twice: forall x: f(f(x)) = x
    ... theorem wrong: forall x: f(x) = x
    ...     proof: by twice
    ... ''')
    >>> try:
    ...     L.theory("flips")
    ... except LibraryError as error:
    ...     print(error)
    ...     print(error.line)
    wrong in flips: line 5, "by twice": "forall x: f(x) = x" doesn't follow from twice. It can still be false
    5
    """

    def __init__(self, message, line=None):
        super().__init__(message)
        self.line = line

    def __reduce__(self):
        return LibraryError, (str(self), self.line)


class Part:
    """kind and name as in "theorem name: says", about is what it says in words, and proof is None without one. line is
    where it starts, and proof_line where the first line of the proof is."""

    __slots__ = ("kind", "name", "says", "about", "proof", "line", "proof_line")

    def __init__(self, kind, name, says, line):
        self.kind, self.name, self.says, self.line = kind, name, says, line
        self.about, self.proof, self.proof_line = "", None, None

    def text(self):
        lines = [f"{self.kind} {self.name}: {self.says}"]
        if self.about:
            lines.append("    " + self.about)
        if self.proof is not None:
            proof = self.proof.strip("\n").rstrip().split("\n")
            if len(proof) == 1:
                lines.append(f"    proof: {proof[0].strip()}")
            else:
                least = min(len(line) - len(line.lstrip()) for line in proof if line.strip())
                lines += ["    proof:"] + ["        " + line[least:] if line.strip() else "" for line in proof]
        return "\n".join(lines)


class Source:
    """A theory as text: name is short, title is long, and base the theory that it goes on from."""

    def __init__(self, name, title):
        self.name, self.title, self.about, self.base, self.constants, self.parts = name, title, "", None, [], []

    def text(self):
        lines = [f"theory {self.name}: {self.title}"]
        if self.about:
            lines.append("    " + self.about)
        if self.base:
            lines.append(f"    goes on from: {self.base}")
        if self.constants:
            lines.append(f"    constants: {', '.join(self.constants)}")
        return "\n\n".join(["\n".join(lines)] + [part.text() for part in self.parts]) + "\n"


def _goes_on(kind, says, next_line):
    """Does a formula, or what is after include, go on in the next line?"""
    if kind in ("theory", "include"):
        return kind == "include" and says.endswith(";")
    return not says or _GOES_ON.search(says) or says.count("(") > says.count(")") or _STARTS.match(next_line)


def read_theories(text):
    """A list of Source."""
    if not isinstance(text, str):
        raise TypeError("a theory in a library is text, or a Theory")
    found, part, lines, k = [], None, text.expandtabs().split("\n"), 0
    while k < len(lines):
        number, line = k + 1, lines[k].rstrip()
        k += 1
        if not line or line.lstrip().startswith("#"):
            continue
        if line[0] != " ":
            head = _HEAD.match(line)
            name, colon, says = head[2].partition(":") if head else ("", "", "")
            if not colon or not name.strip():
                raise LibraryError(f"line {number}, {line!r}: it should start like \"theorem its name: forall x: ...\". The words in front can be "
                                   f"theory, {', '.join(KINDS)} and include, and what belongs to them is further to the right", number)
            kind, name, says = head[1], " ".join(name.split()), says.strip()
            while k < len(lines) and lines[k].startswith(" ") and _goes_on(kind, says, lines[k]):
                says = f"{says} {lines[k].strip()}".strip()
                k += 1
            if kind == "theory":
                part = Source(name, says or name)
                found.append(part)
            elif not found:
                raise LibraryError(f"line {number}, {line!r}: a theory must come first, as in \"theory name: Its title\"", number)
            else:
                part = Part(kind, name, says, number)
                found[-1].parts.append(part)
            continue
        text_here = line.strip()
        word, colon, rest = text_here.partition(":")
        if part is None:
            raise LibraryError(f"line {number}, {text_here!r}: a theory must come first, as in \"theory name: Its title\"", number)
        if isinstance(part, Source) and colon and word in ("goes on from", "constants"):
            if word == "constants":
                part.constants = rest.replace(",", " ").split()
            else:
                part.base = rest.strip()
        elif isinstance(part, Part) and part.kind == "theorem" and colon and word == "proof":
            indent, proof = len(line) - len(line.lstrip()), []
            part.proof_line = number if rest.strip() else number + 1
            while k < len(lines) and (not lines[k].strip() or len(lines[k]) - len(lines[k].lstrip()) > indent):
                proof.append(lines[k])
                k += 1
            if rest.strip() and any(line.strip() for line in proof):
                raise LibraryError(f"line {number}, {text_here!r}: a proof is one line after proof:, or several below it", number)
            part.proof = rest.strip() or "\n".join(proof).rstrip()
            if not part.proof.strip():
                raise LibraryError(f"line {number}: there is no proof here. Leave out proof: and ashmath looks for one", number)
        elif isinstance(part, Part) and part.proof is not None:
            raise LibraryError(f"line {number}, {text_here!r}: nothing can come after the proof", number)
        else:
            part.about = f"{part.about} {text_here}".strip()
    if not found:
        raise LibraryError("there is no theory in this text")
    for source in found:
        seen = {}
        for part in source.parts:
            if part.kind != "include" and part.name in seen and not (part.kind == "theorem" and seen[part.name] == "assumed"):
                raise LibraryError(f"line {part.line}: there is already something called {part.name!r} in {source.name}", part.line)
            seen[part.name] = part.kind
    return found


def write_theory(name, T, about, words, name_of):
    """A Source with everything in a Theory. words has what things say in words, and name_of finds the names of other theories."""
    source = Source(name, T.name)
    source.about = " ".join(about.split())

    def add(kind, name, says, proof=None):
        part = Part(kind, name, says, None)
        part.about = " ".join(words.get(name, "").split()) if not (kind == "theorem" and any(p.name == name for p in source.parts)) else ""
        if proof is not None:
            part.proof, part.proof_line = proof.strip("\n"), 1
        source.parts.append(part)
    for step, given in T._history:
        if step == "_extend":
            axioms, constants, schemas = given
            source.constants += [c for c in constants if c not in source.constants]
            for name, says in axioms.items():
                add("axiom", name, says)
            for name, says in schemas.items():
                add("schema", name, says)
        elif step == "prove":
            name, says, proof = given
            add("theorem", name, says, proof if isinstance(proof, str) else None)
        elif step == "include":
            other, signs, named = given
            add("include", name_of(other), "; ".join([f"{old} is {new}" for old, new in signs.items()] + [f"named {named}"]))
        else:
            add({"assume": "assumed", "define": "definition", "define_unique": "unique"}[step], *given)
    return source


def read_signs(text):
    """({old sign: new sign}, how to name things) from "x*y is x + y; e is 0; named {} for +"."""
    signs, named = {}, "{}"
    for piece in filter(None, map(str.strip, text.split(";"))):
        if piece.startswith("named "):
            named = piece[len("named "):].strip()
            continue
        old, word, new = piece.partition(" is ")
        if not word:
            raise ValueError(f"{piece!r} should be like \"x*y is x + y\", or \"named {{}} for +\"")
        signs[old.strip()] = new.strip()
    return signs, named


def do(T, part, theory):
    """Do in a Theory what a Part says. theory(name) gives another one. Returns the names of what is new."""
    if part.kind == "include":
        signs, named = read_signs(part.says)
        return T.include(theory(part.name), signs, named)
    if part.kind == "axiom":
        T._extend({part.name: part.says}, (), None)
    elif part.kind == "schema":
        T._extend(None, (), {part.name: part.says})
    elif part.kind == "definition":
        T.define(part.name, part.says)
    elif part.kind == "unique":
        T.define_unique(part.name, part.says)
    elif part.kind == "assumed":
        T.assume(part.name, part.says)
    else:
        T.prove(part.name, part.says, part.proof)
    return [part.name]
