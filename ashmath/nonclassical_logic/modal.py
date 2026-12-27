"""Modal logic: what must be, what can be, what is known and what can be proven."""

from ..logic.first_order import FirstOrderFormula
from ..logic.forms import _names_in
from ..logic.propositions import Proposition
from ..logic.reading import _joined, _read, _write
from .deciding import _agents_in, _completed, _find_model, _logic_of, _LOGICS

__all__ = ["ModalFormula"]


class ModalFormula:
    """A formula of modal logic, such as ``"[](p -> q) -> ([]p -> []q)"``.

    Parameters
    ----------
    text : str, bool, Proposition or ModalFormula
        Everything that a Proposition can have, and also

        =========  =======================  ===============================================
        ``[]p``    ``box p``, ``□p``        p holds in all worlds that can be seen from here
        ``<>p``    ``diamond p``, ``◇p``    p holds in at least one of them
        ``[a]p``                            the same for the arrows of a, or "a knows that p"
        ``<a>p``                            a thinks that p is possible
        =========  =======================  ===============================================

        They go before everything else, as "not" does: ``[]p -> q`` is ``([]p) -> q``.

    Raises
    ------
    ValueError
        If the text isn't a formula.

    See Also
    --------
    KripkeModel : Worlds and arrows, where formulas are true or false.
    Proposition : Statements without boxes.

    Notes
    -----
    What "must" means depends on the arrows. Each of these logics allows only some kinds, and so has more that is always true:

    ==========  =================================  ==========================================================
    Logic       Its arrows                         What it is for
    ==========  =================================  ==========================================================
    K           any                                what holds for every kind of "must"
    D           each world sees at least one       duties: what must be done is allowed. ``[]p -> <>p``
    T           each world sees itself             what must be is so. ``[]p -> p``
    B           also symmetric                     ``p -> []<>p``. Without "sees itself" it is KB or KDB
    S4          as T, and transitive               proofs, and intuitionistic logic. ``[]p -> [][]p``
    S5          all worlds of a group see          knowledge, and "in all possible worlds". ``<>p -> []<>p``
                each other
    KD45        serial, transitive, euclidean      beliefs, which can be wrong
    GL          transitive, and no way goes on     "it can be proven that". ``[]([]p -> p) -> []p``
                forever
    ==========  =================================  ==========================================================

    There are also K4, D4, K5, D5 and K45. In all of them, the methods here always find an answer, and for a formula that isn't always
    true they also find a model that shows it. No quick method is known, so a long formula with boxes inside of boxes can take very long.

    ``==`` asks if two formulas are written the same way, and is_equivalent if they mean the same.

    Examples
    --------
    >>> ModalFormula("[](p -> q) -> ([]p -> []q)").is_valid("K")
    True
    >>> ModalFormula("[]p -> p").is_valid("K"), ModalFormula("[]p -> p").is_valid("T")
    (False, True)
    >>> ModalFormula("[]p -> [][]p").logics()
    ('K4', 'D4', 'S4', 'GL', 'K45', 'KD45', 'S5')
    >>> ModalFormula("[]p -> [][]p").countermodel("T")
    KripkeModel([0, 1, 2], [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)], {'p': [0, 1]})

    Gödel's second theorem: if a theory can prove that it has no contradiction, then it has one.

    >>> ModalFormula("[] not []false -> []false").is_valid("GL")
    True
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text):
        if isinstance(text, (ModalFormula, Proposition)):
            self._tree = text._tree
        elif isinstance(text, bool):
            self._tree = ("true",) if text else ("false",)
        elif isinstance(text, str):
            self._tree = _read(text, modal=True)
        else:
            raise TypeError(f"a ModalFormula needs text, not {type(text).__name__}")

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    # ----- joining -----

    def _with(self, other, op):
        if not isinstance(other, (ModalFormula, Proposition, str, bool)):
            return NotImplemented
        return ModalFormula._of(_joined(op, [self._tree, ModalFormula(other)._tree]))

    def __and__(self, other):
        return self._with(other, "and")

    def __or__(self, other):
        return self._with(other, "or")

    def __xor__(self, other):
        return self._with(other, "xor")

    def __invert__(self):
        return ModalFormula._of(("not", self._tree))

    def implies(self, other):
        """The formula "self -> other"."""
        return ModalFormula._of(("->", self._tree, ModalFormula(other)._tree))

    def iff(self, other):
        """The formula "self <-> other"."""
        return ModalFormula._of(("<->", self._tree, ModalFormula(other)._tree))

    def box(self, agent=""):
        """The formula "[]self", or "[agent]self"."""
        return ModalFormula._of((("box", _agent(agent)), self._tree))

    def diamond(self, agent=""):
        """The formula "<>self", or "<agent>self"."""
        return ModalFormula._of((("diamond", _agent(agent)), self._tree))

    def __bool__(self):
        raise TypeError("a ModalFormula isn't true or false by itself. Use & | ~ in place of and, or, not, "
                        "and is_valid() to ask if it always holds")

    # ----- parts -----

    @property
    def variables(self):
        """The names in it, in order."""
        return tuple(_names_in(self._tree))

    @property
    def agents(self):
        """Whose boxes there are, in order. The agent of ``[]`` is ''."""
        return tuple(_agents_in(self._tree))

    @property
    def depth(self):
        """How many boxes and diamonds are inside of each other."""
        def of(tree):
            return isinstance(tree[0], tuple) + max(map(of, tree[1:]), default=0) if tree[0] != "var" else 0
        return of(self._tree)

    def replace(self, formulas=None, /, **named):
        """Put other formulas in place of variables, all at once."""
        new = {name: ModalFormula(f)._tree for name, f in {**(formulas or {}), **named}.items()}

        def put(tree):
            if tree[0] == "var":
                return new.get(tree[1], tree)
            parts = [put(part) for part in tree[1:]]
            return _joined(tree[0], parts) if tree[0] in ("and", "or", "xor") else (tree[0], *parts)
        return ModalFormula._of(put(self._tree))

    # ----- questions -----

    def model(self, logic="K"):
        """A KripkeModel with the arrows of a logic where the formula is true in world 0, or None if there is none."""
        from .kripke import KripkeModel
        found = _find_model(self._tree, _logic_of(logic))
        if found is None:
            return None
        count, arrows, values = found
        if not arrows:                                     # no box at all
            arrows = {"": _completed((), count, _LOGICS[_logic_of(logic)])}
        values = {name: values.get(name, ()) for name in self.variables}
        return KripkeModel(range(count), arrows, values)._smallest(lambda model, world: model.holds(self, world))

    def countermodel(self, logic="K"):
        """A KripkeModel with the arrows of a logic where the formula is false in world 0, or None if it is always true."""
        return (~self).model(logic)

    def is_valid(self, logic="K"):
        """Is it true in every world of every model with the arrows of this logic?"""
        return _find_model(("not", self._tree), _logic_of(logic)) is None

    def is_satisfiable(self, logic="K"):
        """Is it true in some world of some model with the arrows of this logic?"""
        return _find_model(self._tree, _logic_of(logic)) is not None

    def is_equivalent(self, other, logic="K"):
        """Are both true in the same worlds, in every model with the arrows of this logic?"""
        return self.iff(other).is_valid(logic)

    def entails(self, other, logic="K"):
        """Is the other formula true wherever this one is?"""
        return self.implies(other).is_valid(logic)

    def logics(self):
        """The names of all logics here where it is always true, the ones with the fewest rules first."""
        return tuple(name for name in _LOGICS if self.is_valid(name))

    # ----- other forms -----

    def first_order(self):
        """The same as a FirstOrderFormula about a world x: ``[]p`` is "for all y that x sees, p(y)". An arrow is
        written ``sees(x, y)``, or ``sees_a(x, y)`` for the arrows of a."""
        def of(tree, k):
            op, x = tree[0], f"x{k}" if k else "x"
            if op == "var":
                return f"{tree[1]}({x})"
            if op in ("true", "false"):
                return f"({x} {'=' if op == 'true' else '!='} {x})"
            if isinstance(op, tuple):
                arrow = "sees" + ("_" + op[1] if op[1] else "")
                word, sign = ("forall", "->") if op[0] == "box" else ("exists", "and")
                return f"({word} x{k + 1}: {arrow}({x}, x{k + 1}) {sign} {of(tree[1], k + 1)})"
            parts = [of(part, k) for part in tree[1:]]
            return f"not {parts[0]}" if op == "not" else "(" + f" {op} ".join(parts) + ")"
        return FirstOrderFormula(of(self._tree, 0))

    def symbols(self):
        """The formula as text with the signs of logic: ``□(p → q)``."""
        return _write(self._tree, symbols=True)

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, ModalFormula) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"ModalFormula({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return ModalFormula, (str(self),)


def _agent(name):
    if not isinstance(name, str) or name and not name.replace("_", "a").isalnum():
        raise ValueError(f"an agent is a name such as 'a', not {name!r}")
    return name
