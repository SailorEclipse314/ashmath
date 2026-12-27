"""Proofs that you write one step at a time."""

import time

from ..proof_system.script import ProofError
from ..type_theory.theory import TypeTheory

__all__ = ["InteractiveProof", "Goal"]

_HEADER = "# A proof in steps, saved by ashmath. InteractiveProof.load reads it"
_MOST_FOR_HINTS = 5          # seconds


class Goal:
    """One thing that is still to be shown in an `InteractiveProof`, and what is known there.

    An InteractiveProof makes these: ``p.goals`` has all of them. print shows one.

    See Also
    --------
    InteractiveProof : Where goals come from.

    Examples
    --------
    >>> p = Theory.groups().start_proof("cancel", "forall a, b, c: a*b = a*c -> b = c")
    >>> goal = p.do("take a, b, c").do("suppose").goals[0]
    >>> print(goal)
    a, b, c
    h1: a*b = a*c
    ⊢ b = c
    >>> goal.names, goal.known, goal.statement
    (('a', 'b', 'c'), (('h1', 'a*b = a*c'),), 'b = c')
    """

    __slots__ = {"names": "The names that stand for something here. In a type theory they are in known, with their types.",
                 "known": "What is known, as (name, statement). The name is None if it has none.",
                 "statement": "What is to be shown, as text."}

    def __init__(self, names, known, statement):
        self.names, self.known, self.statement = tuple(names), tuple(known), statement

    def __eq__(self, other):
        return isinstance(other, Goal) and (self.names, self.known, self.statement) == (other.names, other.known, other.statement)

    def __hash__(self):
        return hash((self.names, self.known, self.statement))

    def __str__(self):
        lines = [", ".join(self.names)] if self.names else []
        lines += [f"{name}: {says}" if name else f"{says}" for name, says in self.known]
        return "\n".join(lines + [f"⊢ {self.statement}"])

    def __repr__(self):
        return f"<goal {self.statement}>"


class InteractiveProof:
    r"""A proof that you make one step at a time. After each step you see what is known and what is left to show.

    Start one with ``start_proof`` of a `Theory` or a `TypeTheory`.

    Parameters
    ----------
    theory : Theory or TypeTheory
        Where the theorem should go.
    name : str
        What to call it there.
    statement : str, optional
        What to prove, or the type for a TypeTheory. Leave it out for something that the theory only assumed so far.

    Raises
    ------
    ProofError
        If a step doesn't work. Then the proof stays as it was before.

    See Also
    --------
    Theory.prove : For proofs that are written all at once, or found by ashmath.
    TypeTheory.define : The same for type theory.
    Goal : One thing that is left to show.

    Notes
    -----
    ``p.do(step)`` does a step, ``p.undo()`` takes it back, ``p.hint()`` lists steps that work here, and ``p.finish()`` adds the
    theorem when nothing is left. ``p.interact()`` asks for the steps in the terminal. ``p.save(path)`` writes the steps to a
    file, also of a proof that isn't complete, and `InteractiveProof.load` goes on with it.

    A step is always about the first goal. A goal that is already known, or that says a = a, is done by itself. These are
    the steps for a Theory:

    ==============================  =====================================================================
    Step                            What it does
    ==============================  =====================================================================
    ``take x``                      to show "for all x", take any x
    ``suppose``                     to show "p -> q", suppose p. ``suppose p`` works too, and ``suppose not p`` to show p
    ``by a, b``                     the goal follows from these and what is known. ``by`` alone uses only what is known
    ``x*e = x  by a``               shows this first, in one step, so that it is known. ``= y`` goes on with it
    ``show p``                      makes a goal for p first, and then p is known
    ``apply a``                     the goal is what a says at its end, so show what a needs for that
    ``rewrite a``                   a says that s = t (or p <-> q), so put t for s in the goal. ``rewrite <- a`` puts s for t
    ``rewrite a in h``              the same in h, which is known
    ``split``                       a goal for each part of "p and q" or "p <-> q"
    ``left``, ``right``             to show "p or q", show p, or show q
    ``use t``                       to show "there exists x", show it for t
    ``cases h``                     h says "p or q", so a goal for each. Or "p and q" or "there exists", which are taken apart
    ``cases p``                     a goal if p holds, and one if it doesn't. ``cases p or q`` if one of these must hold
    ``obtain x where p  by a``      something like this exists, so call it x
    ``induction n``                 a goal for 0, and one for the next number, where it is known for n
    ``contradiction  by a``         what is known can't be
    ``auto``                        looks for a proof of the goal, for at most 10 seconds. ``auto 60`` looks longer
    ``focus 2``                     makes the second goal the first
    ==============================  =====================================================================

    What becomes known gets the names h1, h2, ..., or yours with ``as``: ``suppose as small``. After a you can say for what
    to use it, with ``with``: ``apply transitive with y: b``.

    In a TypeTheory most of them are the same, but what comes after ``by``, ``apply``, ``rewrite`` and ``use`` is any term:

    ==============================  =====================================================================
    Step                            What it does
    ==============================  =====================================================================
    ``take x``, ``suppose h``       the input of a function, or what is supposed, gets a name. Both do the same
    ``by t``                        t has the type that is needed. Each ``_`` in it that isn't clear becomes a goal
    ``apply f``                     as ``by f _ _``, with as many inputs as it needs
    ``show A as h``                 makes a goal for A first, and then h is known
    ``rewrite e``                   puts b for a in the goal if e is a proof of a = b. Also ``<- e`` and ``in h``
    ``induction n``, ``cases h``    a goal for each constructor. ``as`` gives names: ``cases h as a, b``
    ``split``, ``left``, ``right``  the parts of a pair, or one side of a sum
    ``use t``                       to show that there is an x, show it for t
    ``simplify``                    works out what it can, such as succ n + 0. ``simplify in h`` too
    ``auto``                        tries what is known, and what you name: ``auto a, b``
    ==============================  =====================================================================

    A finished proof is checked once more by the rules of the theory, so a mistake in one of the steps can't make a wrong theorem. For a
    Theory, ``text`` is an ordinary proof, as `Theory.prove` reads it.

    Examples
    --------
    >>> N = Theory.peano()
    >>> p = N.start_proof("zero plus", "forall n: 0 + n = n")
    >>> p.do("induction n")
    <proof of zero plus, 2 goals left>
    1. ⊢ 0 + 0 = 0
    2. n
       h1: 0 + n = n
       ⊢ 0 + s(n) = s(n)
    >>> p.do("by add zero")
    <proof of zero plus, 1 goal left>
    n
    h1: 0 + n = n
    ⊢ 0 + s(n) = s(n)
    >>> p.do("rewrite add next").do("rewrite h1")
    <proof of zero plus, nothing left>
    >>> p.finish()
    <theorem zero plus: ∀n: 0 + n = n>

    The same in type theory, where the proof is a program:

    >>> T = TypeTheory()
    >>> p = T.start_proof("plus_zero", "(n : Nat) -> n + 0 = n").do("take n").do("induction n")
    >>> print(p)
    plus_zero : (n : Nat) -> n + 0 = n
    <BLANKLINE>
    1 goal left
    <BLANKLINE>
    n : Nat
    known : n + 0 = n
    ⊢ succ (n + 0) = succ n
    >>> p.do("rewrite known").is_done
    True
    >>> p.finish()
    >>> T.type("plus_zero 5")
    '5 + 0 = 5'
    """

    def __init__(self, theory, name, statement=None):
        self._begin(theory, name, statement)
        self._way.need_new_name()

    def _begin(self, theory, name, statement):
        if isinstance(theory, TypeTheory):
            from .type_steps import TypeSteps as Steps
        else:
            from .theory_steps import TheorySteps as Steps
        self._way = Steps(theory, name, statement)
        first = self._way.start()
        self._past = [({}, (first,), None)]           # (what each goal was replaced with, the goals that are left, the step)
        self._later = []

    @property
    def _filled(self):
        return self._past[-1][0]

    @property
    def _left(self):
        return self._past[-1][1]

    # ----- asking -----

    @property
    def theory(self):
        """The Theory or TypeTheory that it belongs to."""
        return self._way.theory

    @property
    def name(self):
        """What the theorem will be called."""
        return self._way.name

    @property
    def statement(self):
        """What is to be proven, as text."""
        return self._way.statement

    @property
    def goals(self):
        """What is left to show, as a tuple of Goals. The next step is about the first one."""
        return tuple(map(self._way.shown, self._left))

    @property
    def is_done(self):
        """Is nothing left to show?"""
        return not self._left

    @property
    def steps(self):
        """The steps so far, as a list of texts."""
        return [step for _, _, step in self._past[1:]]

    @property
    def text(self):
        """The proof so far. For a Theory it is written as for prove, and has a remark wherever something is left to show. For a
        TypeTheory it is a term, with ?1, ?2, ... for what is left."""
        return self._way.text(self._filled, self._left)

    # ----- doing -----

    def do(self, steps):
        """Do a step, or several with one in each line. Gives the proof itself, so that Python shows what is left.

        If one of them doesn't work, this raises a ProofError, and none of them is done."""
        if not isinstance(steps, str):
            raise TypeError("a step is text")
        before = len(self._past)
        lines = [" ".join(line.split("#")[0].split()) for line in steps.split("\n")]
        try:
            for line in filter(None, lines):
                self._past.append(self._after(line))
        except BaseException:                         # also if somebody stops it
            del self._past[before:]
            raise
        if len(self._past) > before:
            self._later = []
        return self

    def _after(self, line):
        """What there is after a step."""
        filled, left, _ = self._past[-1]
        word, _, rest = line.partition(" ")
        if not left:
            raise ProofError("nothing is left to show. finish() adds the theorem")
        if word == "focus":
            if not rest.isdigit() or not 1 <= int(rest) <= len(left):
                raise ProofError(f"focus needs the number of a goal, from 1 to {len(left)}")
            k = int(rest) - 1
            return filled, (left[k], *left[:k], *left[k + 1:]), line
        try:
            piece, new, line = self._way.step(left[0], word, rest.strip(), line)
        except RecursionError:
            raise ProofError("this goes too deep") from None
        filled = {**filled, left[0]: piece}
        still = []
        for goal in new:
            known = self._way.known_already(goal)
            if known is None:
                still.append(goal)
            else:
                filled[goal] = known
        return filled, (*still, *left[1:]), line

    def undo(self, count=1):
        """Take back the last step, or as many as you say."""
        if not 0 <= count < len(self._past):
            raise ValueError(f"there {'is' if len(self._past) == 2 else 'are'} only {len(self._past) - 1} to undo")
        for _ in range(count):
            self._later.append(self._past.pop())
        return self

    def redo(self, count=1):
        """Do again what undo took back."""
        if not 0 <= count <= len(self._later):
            raise ValueError(f"there {'is' if len(self._later) == 1 else 'are'} only {len(self._later)} to do again")
        for _ in range(count):
            self._past.append(self._later.pop())
        return self

    def hint(self):
        """Steps that work for the first goal, as a list. Those that leave the least to show come first.

        It tries them, for at most about 5 seconds. A step that works isn't always a good idea: it can lead to something that is
        false."""
        if not self._left:
            return []
        found, end = [], time.monotonic() + _MOST_FOR_HINTS
        before = len(self._left)
        self._way.in_a_hurry = True
        try:
            for k, line in enumerate(self._way.ideas(self._left[0])):
                if time.monotonic() > end:
                    break
                try:
                    _, left, line = self._after(line)      # for auto the line says what it found
                except ProofError:
                    continue
                if left != self._left and all(line != other for _, _, other in found):
                    found.append((len(left) >= before, k, line))
        finally:
            self._way.in_a_hurry = False
        return [line for _, _, line in sorted(found)]

    def finish(self):
        """Check the whole proof and add it to the theory. Gives the new Theorem for a Theory. A TypeTheory then has a definition
        with this name."""
        if self._left:
            raise ProofError(f"there {'is 1 goal' if len(self._left) == 1 else f'are {len(self._left)} goals'} left to show")
        return self._way.finish(self._filled)

    # ----- keeping -----

    def save(self, path):
        """Write the steps to a text file. It can be changed by hand, and `InteractiveProof.load` reads it."""
        lines = [_HEADER, f"name: {self.name}", f"statement: {self.statement}", *self.steps]
        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")

    @classmethod
    def load(cls, theory, path):
        """Read a proof that was saved, and do all its steps again. The theory must have what they use."""
        with open(path, encoding="utf-8") as file:
            lines = [line.strip() for line in file.read().split("\n")]
        given = {}
        lines = [line for line in lines if line and not line.startswith("#")]
        for key in ("name", "statement"):
            if not lines or not lines[0].startswith(key + ":"):
                raise ValueError(f"this isn't a saved proof: it has no line with \"{key}: ...\" where that should be")
            given[key] = lines.pop(0)[len(key) + 1:].strip()
        new = cls(theory, **given)
        for number, line in enumerate(lines, 1):
            try:
                new.do(line)
            except ProofError as error:
                raise ProofError(f"step {number}, \"{line}\": {error}", number, error.counterexample) from None
        return new

    def interact(self):
        """Ask for one step after the other in the terminal, and show what is left after each. Gives what finish gives, or None if you stop
        before.

        There you can also type undo, redo, hint, text, ``save file``, help, and quit."""
        print(self)
        while self._left:
            try:
                line = " ".join(input("\n> ").split())
            except (EOFError, KeyboardInterrupt):
                print()
                return None
            word, _, rest = line.partition(" ")
            try:
                if word == "quit":
                    return None
                if word == "help":
                    print(self._way.help)
                elif word == "hint":
                    print("\n".join(self.hint()) or "no ideas here")
                elif word == "text" and not rest:
                    print(self.text)
                elif word == "save" and rest:
                    self.save(rest)
                    print("saved")
                elif word in ("undo", "redo") and (not rest or rest.isdigit()):
                    getattr(self, word)(int(rest or 1))
                    print(self)
                elif line:
                    self.do(line)
                    print(self)
            except (ValueError, OSError) as error:
                print(f"That doesn't work: {error}")
            except KeyboardInterrupt:
                print("stopped")
        result = self.finish()
        print(f"{self.name} is proven, and in the theory now")
        return result

    def _listed(self):
        goals = [str(goal) for goal in self.goals]
        if len(goals) == 1:
            return goals[0]
        wide = len(str(len(goals))) + 2
        return "\n".join(f"{f'{k}.':<{wide}}" + goal.replace("\n", "\n" + " " * wide) for k, goal in enumerate(goals, 1))

    def _count(self):
        return f"{len(self._left) or 'nothing'}{'' if not self._left else ' goal' if len(self._left) == 1 else ' goals'} left"

    def __str__(self):
        return "\n\n".join(filter(None, [self._way.title(), self._count(), self._listed()]))

    def __repr__(self):
        return f"<proof of {self.name}, {self._count()}>" + ("\n" + self._listed() if self._left else "")

    def __reduce__(self):      # for pickle and copy
        return _again, (self.theory, self.name, self.statement, self.steps)


def _again(theory, name, statement, steps):
    new = object.__new__(InteractiveProof)
    new._begin(theory, name, statement)               # it can be finished already, so the name doesn't have to be new
    for step in steps:
        new.do(step)
    return new
