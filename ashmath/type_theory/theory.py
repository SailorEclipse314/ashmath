"""Dependent type theory, where types can say anything, and a program of a type is a proof of what it says."""

from .filling_in import _Around, _Filler
from .kernel import _Kernel
from .reading import _NAME, _read, _read_data
from .values import _Entry, _Values, TypingError
from .writing import _write

__all__ = ["TypeTheory"]

_START = [
    ("data", "Empty : Type"),
    ("data", """Unit : Type
        star : Unit"""),
    ("data", """Bool : Type
        true, false : Bool"""),
    ("data", """Nat : Type
        zero : Nat
        succ : Nat -> Nat"""),
    ("data", """Pair (A : Type) (B : A -> Type) : Type
        pair : (a : A) -> B a -> Pair A B"""),
    ("data", """Sum (A B : Type) : Type
        left : A -> Sum A B
        right : B -> Sum A B"""),
    ("data", """Equal {A : Type} (a : A) : A -> Type
        refl : Equal a a"""),
    ("data", """List (A : Type) : Type
        nil : List A
        cons : A -> List A -> List A"""),
    ("data", """Vector (A : Type) : Nat -> Type
        empty : Vector A zero
        add : {n : Nat} -> A -> Vector A n -> Vector A (succ n)"""),
    ("absurd", "{C : Type} -> Empty -> C", r"\{C} e. Empty.rec (\_. C) e"),
    ("first", "{A : Type} {B : A -> Type} -> (x : A) * B x -> A", r"\{A B} p. Pair.rec (\_. A) (\a b. a) p"),
    ("second", "{A : Type} {B : A -> Type} -> (p : (x : A) * B x) -> B (first p)",
     r"\{A B} p. Pair.rec (\p. B (first p)) (\a b. b) p"),
    ("case", "{A B C : Type} -> A + B -> (A -> C) -> (B -> C) -> C", r"\{A B C} s f g. Sum.rec (\_. C) f g s"),
    ("if", "{C : Type} -> Bool -> C -> C -> C", r"\{C} b x y. Bool.rec (\_. C) x y b"),
    ("plus", "Nat -> Nat -> Nat", r"\m n. Nat.rec (\_. Nat) n (\k r. succ r) m"),
    ("times", "Nat -> Nat -> Nat", r"\m n. Nat.rec (\_. Nat) 0 (\k r. n + r) m"),
    ("transport", "{A : Type} (P : A -> Type) {a b : A} -> a = b -> P a -> P b",
     r"\{A} P {a b} e x. Equal.rec (\c _. P c) x e"),
    ("congruent", "{A B : Type} (f : A -> B) {a b : A} -> a = b -> f a = f b",
     r"\{A B} f {a b} e. Equal.rec (\c _. f a = f c) refl e"),
    ("symmetric", "{A : Type} {a b : A} -> a = b -> b = a", r"\{A a b} e. Equal.rec (\c _. c = a) refl e"),
    ("transitive", "{A : Type} {a b c : A} -> a = b -> b = c -> a = c",
     r"\{A a b c} e f. Equal.rec (\d _. a = d) e f"),
]
_READY = {}


class TypeTheory:
    r"""A type theory with functions, pairs, equality and types of your own. It checks proofs, and runs programs.

    A type can depend on a value, as ``Vector Nat 3`` does, a list with 3 numbers. So a type can say anything: ``(n : Nat) -> n + 0 = n`` is the
    type of functions that give for each n a proof that n + 0 is n. Whoever has a program of this type has a proof.

    See Also
    --------
    TypedProgram : Simpler types, which are found without any help.
    IntuitionisticFormula : Finds proofs without "for all", which can be checked here.
    Theory : Proofs in ordinary logic, line by line.
    InteractiveProof : Proofs one step at a time, from start_proof.
    LambdaTerm : Functions without types.

    Notes
    -----
    How to write terms and types:

    ====================  ====================================================================================
    ``\x y. t``           a function with the inputs x and y. ``\(x : A). t`` says the type of x
    ``f x y``             f with these inputs
    ``A -> B``            functions from A to B. Also "if A, then B"
    ``(x : A) -> B``      the same where B can use x. Also "for all x in A, B"
    ``{x : A} -> B``      the same, but the input is left out and found by itself. ``f {x}`` gives it anyway
    ``A * B``             pairs, also "A and B". ``(x : A) * B`` is a pair where B can use x, "there is an x in A with B"
    ``A + B``             one of the two, also "A or B"
    ``a = b``             proofs that both are the same. ``refl`` is one if they become the same when they are worked out
    ``Type``              the type of types. It is itself in ``Type 1``, and so on
    ``0 1 2``, ``+ *``    numbers, and their sum and product
    ``_``                 something that should be found
    ``(t : A)``           t, which has the type A
    ====================  ====================================================================================

    These are there from the start: the types Empty (false), Unit (true, with ``star``), Bool (``true``, ``false``), Nat (``zero``, ``succ``), Pair
    (``pair``), Sum (``left``, ``right``), Equal (``refl``), List (``nil``, ``cons``) and Vector (``empty``, ``add``), and the functions absurd, first,
    second, case, if, plus, times, transport, congruent, symmetric and transitive. ``type("plus")`` says what one of them is.

    A type T comes with ``T.rec``, which is both recursion and induction. It needs what to make for each value, then what to make for each
    constructor, and then a value. A constructor with a T inside also gets what was made for that one: ``Nat.rec P z s 3`` is
    ``s 2 (s 1 (s 0 z))``. There is no other recursion, so every program ends, and Empty has no program.

    Levels go up by themselves for ``= * +``. For another name, ``List^1`` is a List of things in Type 1.

    What reads the text and fills in what is missing is separate from the rules that check the result, so a mistake in the first can't make
    a wrong proof.

    Examples
    --------
    >>> T = TypeTheory()
    >>> T.type(r"\(x : Nat). pair x (cons x nil)")
    'Nat -> Nat * List Nat'
    >>> T.normal_form("2 + 3 * 4")
    '14'

    A proof by induction. That 0 + n is n is clear, because plus looks at its first input. The other way round it takes a step:

    >>> T.check(r"\n. refl", "(n : Nat) -> 0 + n = n"), T.check(r"\n. refl", "(n : Nat) -> n + 0 = n")
    (True, False)
    >>> T.define("plus_zero", r"\n. Nat.rec (\k. k + 0 = k) refl (\k known. congruent succ known) n",
    ...          "(n : Nat) -> n + 0 = n")
    >>> T.type("plus_zero 5")
    '5 + 0 = 5'

    A type of your own:

    >>> T.data('''
    ...     Tree (A : Type)
    ...       leaf : Tree A
    ...       node : Tree A -> A -> Tree A -> Tree A''')
    >>> T.define("size", r"\t. Tree.rec (\_. Nat) 0 (\l x r m n. succ (m + n)) t", "{A : Type} -> Tree A -> Nat")
    >>> T.normal_form("size (node (node leaf 5 leaf) 7 leaf)")
    '2'
    """

    __slots__ = {"_values": "", "_kernel": "", "_filler": ""}

    def __init__(self):
        self._begin({})
        if not _READY:
            for kind, *rest in _START:
                self.data(*rest) if kind == "data" else self._define(kind, rest[1], rest[0])
            _READY.update(self._values.names)
        self._begin(dict(_READY))

    def _begin(self, names):
        self._values = _Values(names)
        self._kernel, self._filler = _Kernel(self._values), _Filler(self._values)

    # ----- adding -----

    def _new_name(self, name):
        if not isinstance(name, str) or not _NAME.match(name) or "." in name or "^" in name or name == "Type":
            raise TypingError(f"{name!r} isn't a name")
        if name in self._values.names:
            raise TypingError(f"there is already something with the name {name}")

    def define(self, name, term, type=None):
        """Give a name to a term. With a type it is checked that the term has it, so this is also how to prove something: the type is what is
        said, and the term is the proof. If something is wrong, this raises a TypingError and adds nothing."""
        self._new_name(name)
        self._define(name, term, type)

    def start_proof(self, name, type):
        """Make a term of this type one step at a time, and see what is missing after each step. Gives an InteractiveProof."""
        from ..interactive_proofs import InteractiveProof
        return InteractiveProof(self, name, type)

    def _define(self, name, term, type):
        term, kind = self._term(term, type)
        self._values.names[name] = _Entry("definition", kind, term)

    def data(self, text):
        """Add a type of your own. The first line has its name, its parameters, and after a ``:`` its type, if that isn't Type. Each other
        line has a constructor and its type:

            Vector (A : Type) : Nat -> Type
              empty : Vector A zero
              add : {n : Nat} -> A -> Vector A n -> Vector A (succ n)

        The parameters are hidden inputs of the constructors. What comes before Type, here Nat, can be another one for each constructor. You also
        get ``Vector.rec``."""
        name, parameters, kind, constructors = _read_data(text)
        self._new_name(name)
        filler, around, found = self._filler, _Around(), []

        def read():
            for x, hidden, a in parameters:
                nonlocal around
                a = filler.type(a, around)
                found.append((x, hidden, a))
                around = around.with_(x, filler.value(a, around))
            return self._closed(filler.type(kind, around), found)
        whole = self._work(read)
        parameters, kind = self._opened(whole, len(found), [h for _, h, _ in found])

        def later():
            for own, a in constructors:
                self._new_name(own)
                a = self._closed(filler.type(a, around), parameters)
                yield own, self._opened(a, len(parameters), [h for _, h, _ in parameters])[1]
        self._work(lambda: self._kernel.add_data(name, parameters, kind, later))

    @staticmethod
    def _closed(term, parameters):
        for x, _, a in parameters[::-1]:
            term = ("pi", x, False, a, term)
        return term

    def _opened(self, term, count, hidden):
        """The parameters and the rest, with everything that was found."""
        term, found = self._filler.finished(term), []
        for k in range(count):
            found.append((term[1], hidden[k], term[3]))
            term = term[4]
        return found, term

    def assume(self, name, type):
        """Add a name for something of this type without saying what it is: an axiom. If the type is Empty or something that leads to it,
        everything can be proven. rests_on says what uses it."""
        self._new_name(name)
        self._values.names[name] = _Entry("assumption", self._type_term(type))

    # ----- asking -----

    def _work(self, work):
        """Do something with nothing to be found from before."""
        values = self._values
        values.found, values.kinds, values.least, values.order = [], [], [], []
        values.trying, values.careful = 0, False
        try:
            return work()
        except RecursionError:
            raise TypingError("this goes too deep") from None

    def _term(self, text, type=None):
        """The term for a text and its type as a term, both checked by the kernel."""
        filler, start, tree = self._filler, _Around(), _read(text)
        kind = None if type is None else self._type_term(type)
        if kind is None and tree[0] == "typed":
            tree, kind = tree[1], self._type_term(tree[2])

        def work():
            if kind is None:
                return filler.finished(filler.infer(tree, start)[0])
            return filler.finished(filler.check(tree, self._values.value(kind), start))
        term = self._work(work)

        def check():
            if kind is None:
                return self._values.term(self._kernel.infer(term))
            self._kernel.check(term, self._values.value(kind))
            return kind
        return term, self._work(check)

    def _type_term(self, text):
        tree = _read(text) if isinstance(text, str) else text
        term = self._work(lambda: self._filler.finished(self._filler.type(tree, _Around())))
        self._work(lambda: self._kernel.level(term))
        return term

    def type(self, term):
        """The type of a term, as a text. If it has none, this raises a TypingError that says why."""
        tree = _read(term)
        if tree[0] == "name" and tree[1] in self._values.names and self._values.names[tree[1]].kind == "rec":
            data = self._values.names[tree[1]].about
            return _write(self._values.term(self._values.type_of_rec(data, tree[2], 0)))
        return _write(self._term(term)[1])

    def check(self, term, type):
        """Does the term have this type? To see why not, use define, which raises an error that says so. A type that isn't one
        raises a TypingError here too."""
        self._type_term(type), _read(term)
        try:
            self._term(term, type)
        except TypingError:
            return False
        return True

    def normal_form(self, term, type=None):
        """The term when everything is worked out, as a text. Some terms need a type."""
        found, _ = self._term(term, type)
        return self._work(lambda: _write(self._values.term(self._values.value(found), unfold=True)))

    def is_equal(self, a, b):
        """Do both terms become the same when they are worked out? ``a = b`` can also hold for others, but then it needs a proof."""
        a, kind = self._term(a)
        b, other = self._term(b)
        values = self._values
        return self._work(lambda: values.same(values.value(kind), values.value(other), 0) and values.same(
            values.value(a), values.value(b), 0))

    @property
    def names(self):
        """All the names that there are, in the order in which they came."""
        return list(self._values.names)

    def definition(self, name):
        """What a name stands for, as a text."""
        entry = self._values.names.get(name)
        if entry is None or entry.kind != "definition":
            raise ValueError(f"{name!r} has no definition")
        return _write(entry.value)

    def rests_on(self, name):
        """The assumptions that something with a name uses, also inside of what it uses, as a list. For a proof it should be empty,
        or have only axioms that you want."""
        if name not in self._values.names:
            raise ValueError(f"there is nothing with the name {name!r}")
        seen, todo, found = {name}, [name], []
        while todo:
            entry = self._values.names[todo.pop()]
            for term in (entry.type, entry.value):
                for other in _constants(term) if term else ():
                    if other not in seen:
                        seen.add(other)
                        todo.append(other)
        for other in self._values.names:
            if other in seen and self._values.names[other].kind == "assumption":
                found.append(other)
        return found

    def __contains__(self, name):
        return name in self._values.names

    def copy(self):
        """Another one with the same names, to which you can add others."""
        new = object.__new__(TypeTheory)
        new._begin(dict(self._values.names))
        return new

    def __getstate__(self):
        return self._values.names

    def __setstate__(self, names):
        self._begin(names)

    def __repr__(self):
        own = [name for name in self._values.names if name not in _READY and not name.endswith(".rec")]
        return f"<type theory with {', '.join(own)}>" if own else "<type theory>"


def _constants(term):
    found, todo = set(), [term]
    while todo:
        term = todo.pop()
        if term[0] == "const":
            found.add(term[1])
        todo.extend(part for part in term[1:] if isinstance(part, tuple))
    return found
