"""What a guess is."""

from ..core.fraction import Fraction
from ..core.num import Num

__all__ = ["Conjecture"]


def exact(value, name=None):
    """A whole number or a fraction as a Fraction, also from the kinds of numbers that ashmath has."""
    if isinstance(value, Num) and value.is_integer():
        return Fraction(int(value))
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if hasattr(value, "p") and hasattr(value, "q"):
        return Fraction(value.p, value.q)
    raise ValueError(f"{value!r}{f' from {name}' if name else ''} isn't a whole number or an exact fraction")


class Conjecture:
    """A statement that ashmath guessed from examples.

    conjecture_laws, conjecture_bounds, conjecture_rules and conjecture_formula make these.

    See Also
    --------
    conjecture_laws : Guesses laws of a theory and proves what it can.
    conjecture_bounds : Guesses inequalities between numbers that belong to things.
    conjecture_rules : Guesses which properties follow from others.
    conjecture_formula : Guesses a formula for a sequence.

    Notes
    -----
    A guess has one of these as its ``status``:

    ============  ==================================================================================
    Status        What it says
    ============  ==================================================================================
    ``proven``    there is a proof, in ``theorem``
    ``open``      it held each time, and that is all that is known. It can still be false
    ``false``     test found a ``counterexample``
    ============  ==================================================================================

    Examples
    --------
    >>> c = conjecture_bounds(Graph.all(4, connected=True), "diameter", {"vertices": len})[0]
    >>> c
    <open: diameter <= 3>
    >>> c.test(Graph.all(5, connected=True))
    Graph([(1, 4), (1, 5), (2, 4), (3, 5)], on=[1, 2, 3, 4, 5])
    >>> c.status
    'false'

    With graphs of different sizes, it has a better idea:

    >>> graphs = [g for n in (2, 3, 4) for g in Graph.all(n, connected=True)]
    >>> c = conjecture_bounds(graphs, "diameter", {"vertices": len})[0]
    >>> c, c.tested
    (<open: diameter <= vertices - 1>, 9)
    >>> c.test(Graph.all(5, connected=True)) is None
    True
    >>> c.status, c.tested
    ('open', 30)
    """

    __slots__ = {"statement": "What it says, as text.",
                 "status": "\"proven\", \"open\" or \"false\".",
                 "tested": "How many examples it was compared with.",
                 "examples": "Some that it says the most about. For a bound, those where the two sides are equal.",
                 "theorem": "The `Theorem` with the proof, or None. If that rests on something that is only assumed, the guess is still open.",
                 "known_as": "What it is called in the library or theory, or None if it isn't there.",
                 "counterexample": "Something where it is false, or None.",
                 "_holds": "", "_data": ""}

    def __init__(self):
        raise TypeError("ashmath makes these: use conjecture_laws, conjecture_bounds, conjecture_rules or conjecture_formula")

    @classmethod
    def _make(cls, statement, holds, tested, examples=(), theorem=None, known_as=None, data=None):
        new = object.__new__(cls)
        new.statement, new._holds, new.tested, new.examples = statement, holds, tested, tuple(examples)
        new.theorem, new.known_as, new.counterexample, new._data = theorem, known_as, None, data
        new.status = "proven" if theorem is not None and theorem.is_proven else "open"
        return new

    @property
    def is_new(self):
        """Isn't it in the library or the theory? It can still be known to others."""
        return self.known_as is None

    def holds(self, thing):
        """Is it true for this one?"""
        return bool(self._holds(thing))

    def predict(self, n):
        """For a formula of a sequence, the number that it gives for this n."""
        if not hasattr(self._holds, "at"):
            raise ValueError("only a guess from conjecture_formula can predict numbers")
        value = self._holds.at(n)
        return int(value) if value.denominator == 1 else value

    def test(self, things):
        """Compare it with more examples. Gives the first counterexample, or None if there is none.

        It remembers the result in tested, status and counterexample."""
        for thing in things:
            if not self.holds(thing):
                if self.status == "proven":
                    raise ValueError(f"{self.statement} is proven, so {thing!r} doesn't fit the axioms")
                self.status, self.counterexample = "false", thing
                return thing
            self.tested += 1
        return None

    def __repr__(self):
        return f"<{self.status}: {self.statement}>"

    def __str__(self):
        lines = [self.statement]
        if self.status == "proven":
            lines.append("Proven." if self.is_new else f"Proven, and known as {self.known_as}.")
            rests = ", ".join(self.theorem.rests_on)
            lines.append(f"Rests on: {rests or 'nothing but logic'}")
        elif self.status == "open" and self.theorem is not None:
            lines.append(f"Not proven. It rests on something that is only assumed: {', '.join(self.theorem.assumptions)}")
        elif self.status == "false":
            lines.append(f"False for {self.counterexample!r}.")
        else:
            lines.append(f"Not proven. It held for {self.tested} example{'' if self.tested == 1 else 's'}.")
        if self.examples:
            shown = ", ".join(map(repr, self.examples[:4]))
            lines.append(f"{self._data or 'Examples'}: {shown}{f', and {len(self.examples) - 4} more' if len(self.examples) > 4 else ''}")
        return "\n".join(lines)
