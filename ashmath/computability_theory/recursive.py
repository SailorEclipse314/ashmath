"""Recursive functions: everything that can be computed, from three simple functions and three ways to go on."""

from ..automata_theory.words import _count

__all__ = ["RecursiveFunction"]


class _Budget:
    """How many steps are left."""

    __slots__ = ("left",)

    def __init__(self, left):
        self.left = left

    def spend(self):
        self.left -= 1
        if self.left < 0:
            raise ValueError("this takes too many steps. It may never end, or needs a larger number of steps")


class RecursiveFunction:
    """A function of whole numbers, made from the simplest ones in the way of Gödel and Kleene.

    Parameters
    ----------
    name : str
        A ready-made one: "add", "multiply", "power", "predecessor", "subtract" (never below 0), "distance", "sign", "is zero",
        "is equal", "is less", "factorial", "remainder" or "quotient".

    Raises
    ------
    ValueError
        If there is no function with that name.

    See Also
    --------
    TuringMachine, LambdaTerm, RegisterMachine : Other ways to compute, which can do the same.
    ackermann : A function that isn't primitive recursive.

    Notes
    -----
    Everything starts from RecursiveFunction.zero(), successor() and projection(n, k), which gives input k of n, counted
    from 1. From these you get more in three ways:

    f.of(g, h) is f(g(x, y, ...), h(x, y, ...)).

    RecursiveFunction.recursion(base, step) is the f with f(0, x, ...) = base(x, ...) and f(n + 1, x, ...) = step(n, f(n, x, ...),
    x, ...). What you can make up to here always ends, and is called primitive recursive.

    f.smallest() gives for x, ... the smallest n with f(n, x, ...) = 0. It may run forever, and with it you get
    everything that any computer can compute. A call stops after 10 million steps with a ValueError, or after as many
    as you say with steps=....

    Examples
    --------
    >>> R = RecursiveFunction
    >>> add = R.recursion(R.projection(1, 1), R.successor().of(R.projection(3, 2)))      # n + 1 + x is one more than n + x
    >>> add(3, 4), add.is_primitive
    (7, True)
    >>> root = R("is less").of(R("multiply").of(R.projection(2, 1), R.projection(2, 1)), R.projection(2, 2)).smallest()
    >>> [root(x) for x in (0, 1, 10, 16)], root.is_primitive            # the smallest n where n*n isn't less than x
    ([0, 1, 4, 4], False)
    """

    __slots__ = {"inputs": "How many inputs it has.", "is_primitive": "Was it made without smallest()?", "_do": "", "_text": ""}

    def __init__(self, name):
        found = _ready(name)
        self.inputs, self.is_primitive, self._do, self._text = found.inputs, found.is_primitive, found._do, name

    @classmethod
    def _of(cls, inputs, primitive, do, text):
        new = object.__new__(cls)
        new.inputs, new.is_primitive, new._do, new._text = inputs, primitive, do, text
        return new

    @classmethod
    def zero(cls, inputs=1):
        """The function that is always 0."""
        return cls._of(_count(inputs, "inputs"), True, lambda x, budget: 0, "zero")

    @classmethod
    def successor(cls):
        """The function that adds 1."""
        return cls._of(1, True, lambda x, budget: x[0] + 1, "successor")

    @classmethod
    def projection(cls, inputs, k):
        """The function of so many inputs that gives input k, counted from 1."""
        if not 1 <= _count(k, "k") <= _count(inputs, "inputs", 1):
            raise ValueError(f"k must be from 1 to {inputs}")
        return cls._of(inputs, True, lambda x, budget: x[k - 1], f"projection({inputs}, {k})")

    @classmethod
    def constant(cls, value, inputs=1):
        """The function that is always this number."""
        found = cls.zero(inputs)
        for _ in range(_count(value, "value")):
            found = cls.successor().of(found)
        return found

    def of(self, *others):
        """This function with the results of others as its inputs."""
        if len(others) != self.inputs:
            raise ValueError(f"this function has {self.inputs} inputs, so it needs as many functions, not {len(others)}")
        if len({f.inputs for f in others}) > 1 or not others:
            raise ValueError("all of them must have the same number of inputs")
        do = self._do
        inside = [f._do for f in others]

        def work(x, budget):
            budget.spend()
            return do([f(x, budget) for f in inside], budget)
        return RecursiveFunction._of(others[0].inputs, self.is_primitive and all(f.is_primitive for f in others), work,
                                     f"{self._text}.of({', '.join(f._text for f in others)})")

    @classmethod
    def recursion(cls, base, step):
        """The f with f(0, x, ...) = base(x, ...) and f(n + 1, x, ...) = step(n, f(n, x, ...), x, ...).

        step has two inputs more than base. For an f of only n, base is a number."""
        if isinstance(base, int):
            value = _count(base, "base")
            base = cls._of(0, True, lambda x, budget: value, str(value))
        if step.inputs != base.inputs + 2:
            raise ValueError(f"step must have {base.inputs + 2} inputs, two more than base, not {step.inputs}")
        first, more = base._do, step._do

        def work(x, budget):
            rest = list(x[1:])
            value = first(rest, budget)
            for n in range(x[0]):
                budget.spend()
                value = more([n, value] + rest, budget)
            return value
        return cls._of(base.inputs + 1, base.is_primitive and step.is_primitive, work, f"recursion({base._text}, {step._text})")

    def smallest(self):
        """The function that gives for x, ... the smallest n where this one is 0 at (n, x, ...). It runs forever if there is
        none."""
        if self.inputs < 2:
            raise ValueError("this needs a function with at least 2 inputs")
        do = self._do

        def work(x, budget):
            n = 0
            while do([n] + list(x), budget):
                budget.spend()
                n += 1
            return n
        return RecursiveFunction._of(self.inputs - 1, False, work, f"{self._text}.smallest()")

    def __call__(self, *numbers, steps=10_000_000):
        if len(numbers) != self.inputs:
            raise TypeError(f"this function has {self.inputs} inputs, not {len(numbers)}")
        return self._do([_count(x, "an input") for x in numbers], _Budget(_count(steps, "steps")))

    def __repr__(self):
        text = self._text if len(self._text) < 100 else self._text[:100] + "..."
        return f"<recursive function of {self.inputs} input{'s' * (self.inputs != 1)}: {text}>"


def _ready(name):
    """The ready-made functions, from nothing but the rules above."""
    R = RecursiveFunction
    P, S = R.projection, R.successor()
    if name == "add":
        return R.recursion(P(1, 1), S.of(P(3, 2)))
    if name == "multiply":
        return R.recursion(R.zero(), R("add").of(P(3, 3), P(3, 2)))
    if name == "power":
        up = R.recursion(R.constant(1), R("multiply").of(P(3, 3), P(3, 2)))       # x**n with n first
        return up.of(P(2, 2), P(2, 1))
    if name == "predecessor":
        return R.recursion(0, P(2, 1))
    if name == "subtract":
        down = R.recursion(P(1, 1), R("predecessor").of(P(3, 2)))                 # x - n with n first
        return down.of(P(2, 2), P(2, 1))
    if name == "distance":
        return R("add").of(R("subtract"), R("subtract").of(P(2, 2), P(2, 1)))
    if name == "sign":
        return R.recursion(0, R.constant(1, 2))
    if name == "is zero":
        return R.recursion(1, R.zero(2))
    if name == "is equal":
        return R("is zero").of(R("distance"))
    if name == "is less":
        return R("sign").of(R("subtract").of(P(2, 2), P(2, 1)))
    if name == "factorial":
        return R.recursion(1, R("multiply").of(S.of(P(2, 1)), P(2, 2)))
    if name in ("remainder", "quotient"):
        # The remainder goes up with n, and back to 0 before it gets to the divisor. The quotient goes up when it does.
        full = S.of(P(3, 2))
        rest = R.recursion(R.zero(), R("multiply").of(full, R("sign").of(R("distance").of(full, P(3, 3)))))
        if name == "remainder":
            return rest
        next_rest = rest.of(S.of(P(3, 1)), P(3, 3))
        return R.recursion(R.zero(), R("add").of(P(3, 2), R("is zero").of(next_rest)))
    raise ValueError(f"there is no ready-made function {name!r}")
