"""The library, and how to find things in it."""

import os
from difflib import get_close_matches

from ..logic.first_order import _write, FirstOrderFormula
from ..proof_system import ProofError, Theory
from ..proof_system.kernel import same_form
from ..proof_system.theories import _called, _drawn
from .reading import do, LibraryError, read_theories, write_theory

__all__ = ["FormalLibrary", "LibraryEntry", "formal_library", "formal_theory", "formal_theorem", "formal_theorems"]

# The files in the folder theories. A new subject gets a file there and a line here.
_FILES = ("logic", "sets", "orders", "groups", "rings", "numbers", "geometry", "spaces")

_KINDS = {"axiom": "axiom", "schema": "axiom for any formula", "definition": "definition", "assumed": "assumed without a proof",
          "theorem": "theorem"}
_MANY = {"axiom": "axioms", "schema": "axioms for any formula", "definition": "definitions", "assumed": "assumed", "theorem": "theorems"}


class LibraryEntry:
    """Something in a `FormalLibrary`: a theorem, a definition, an axiom, or something that is only assumed.

    The library makes these. ``library["groups", "right inverse"]`` gives one of them.

    See Also
    --------
    formal_theorem : Finds one by its name.
    Theorem : What ``.theorem`` gives, with the checked proof.

    Notes
    -----
    Looking for entries is quick, because no proof is checked. ``theorem``, ``rests_on``, ``is_proven`` and print need the
    proof, so they check it, and everything before it in the same theory. That is done once.

    Examples
    --------
    >>> t = formal_theorem("socks and shoes")
    >>> t
    <theorem socks and shoes in groups: ∀x, y: inv(x*y) = inv(y)*inv(x)>
    >>> t.about
    'To undo two things, undo the last one first.'
    >>> t.is_proven, t.rests_on
    (True, ('associative', 'left identity', 'left inverse'))
    >>> print(formal_theorem("only one inverse"))
    only one inverse (theorem in groups)
    ∀x, y: x*y = e → y = inv(x)
    Proof:
        take x, y
        suppose x*y = e
        x*y = x*inv(x)              by right inverse
        by left cancellation
    Rests on: associative, left identity, left inverse
    """

    __slots__ = {"name": "What it is called in its theory.",
                 "theory": "The short name of the theory.",
                 "kind": "\"theorem\", \"axiom\", \"schema\" for an axiom for any formula, \"definition\" or \"assumed\".",
                 "about": "What it says in words. This can be empty.",
                 "_library": "", "_tree": "", "_place": ""}

    def __init__(self):
        raise TypeError("a LibraryEntry comes from a FormalLibrary")

    @classmethod
    def _make(cls, library, theory, name, kind, about, tree, place):
        new = object.__new__(cls)
        new._library, new.theory, new.name, new.kind, new.about, new._tree, new._place = library, theory, name, kind, about, tree, place
        return new

    @property
    def statement(self):
        """What it says, as a FirstOrderFormula."""
        return FirstOrderFormula._of(self._tree)

    @property
    def theorem(self):
        """The `Theorem` with its proof, which is checked now if it wasn't yet."""
        return self._library._until(self.theory, self._place)[self.name]

    @property
    def rests_on(self):
        """The names of the axioms and assumptions that it needs."""
        return self.theorem.rests_on

    @property
    def is_proven(self):
        """Does it need nothing but axioms? False if it, or something it rests on, is only assumed."""
        return self.theorem.is_proven

    def __eq__(self, other):
        return isinstance(other, LibraryEntry) and (self.theory, self.name, self._tree) == (other.theory, other.name, other._tree)

    def __hash__(self):
        return hash((self.theory, self.name))

    def __repr__(self):
        return f"<{'axiom' if self.kind == 'schema' else self.kind} {self.name} in {self.theory}: {_write(self._tree, symbols=True)}>"

    def __str__(self):
        head, *rest = str(self.theorem).split("\n")
        return "\n".join([f"{self.name} ({_KINDS[self.kind]} in {self.theory})"] + ([self.about] if self.about else []) + rest)


class FormalLibrary:
    """Theories with their definitions and theorems, each marked as proven or assumed.

    ``formal_library()`` is the one that comes with ashmath. You can add to it, or make your own.

    Parameters
    ----------
    text : str, optional
        Theories to start with, written as below. Without it, the library is empty.

    Raises
    ------
    LibraryError
        If the text can't be read. A proof that doesn't work gives this error too, when it is needed.

    See Also
    --------
    formal_library : The library that comes with ashmath.
    Theory : One theory, and how to write proofs.
    LibraryEntry : What is in a library.

    Notes
    -----
    A theory is written like this, and what is further to the right belongs to the line above it:

    ==========================================  ========================================================================
    Line                                        What it does
    ==========================================  ========================================================================
    ``theory name: Title``                      starts a theory, or adds to one if the title is left out
    ``goes on from: other``                     below it: has everything that is in the other theory
    ``constants: e, i``                         below it: names that stand for one fixed thing
    ``axiom name: formula``                     an axiom
    ``schema name: formula``                    an axiom for any formula P
    ``definition name: formula``                a definition, as for `Theory.define`
    ``unique sign: theorem``                    a sign for the one thing that a theorem says exists
    ``theorem name: formula``                   a theorem
    ``assumed name: formula``                   something without a proof. A theorem with the same name can prove it later
    ``include other: x*y is x + y; e is 0``     the theorems of another theory with other signs, as for `Theory.include`.
                                                ``; named {} for +`` at the end says what to call them
    ``proof: by a, b``                          below a theorem: its proof, as for `Theory.prove`. If it has more lines, they
                                                come below ``proof:``. Without it, ashmath looks for a proof
    any other text                              below something: what it says in words
    ``# ...``                                   a remark
    ==========================================  ========================================================================

    Reading a text checks no proofs. They are checked when a theory or a theorem is needed for the first time, and then kept.

    Examples
    --------
    >>> L = FormalLibrary('''
    ... theory flips: Things to do twice
    ...     f undoes itself.
    ...
    ... axiom twice: forall x: f(f(x)) = x
    ...
    ... theorem one to one: forall x, y: f(x) = f(y) -> x = y
    ...     Different things go to different things.
    ...     proof:
    ...         take x, y
    ...         suppose f(x) = f(y)
    ...         x = f(f(x))    by twice
    ...           = f(f(y))
    ...           = y          by twice
    ...
    ... assumed fixed point: exists x: f(x) = x
    ... theorem another fixed point: exists x: f(f(f(x))) = x
    ...     proof: by twice, fixed point
    ... ''')
    >>> L
    <formal library: 1 theory, 2 theorems, 1 assumed>
    >>> L["flips", "one to one"].is_proven
    True
    >>> print(L["flips", "another fixed point"])
    another fixed point (theorem in flips)
    ∃x: f(f(f(x))) = x
    Proof:
        by twice, fixed point
    Rests on: fixed point
    Not proven yet: fixed point

    Add to it:

    >>> L.add('''
    ... theory flips:
    ... theorem onto: forall y: exists x: f(x) = y
    ...     proof: by twice
    ... ''')
    >>> T = L.theory("flips")
    >>> T.theorems
    ['one to one', 'another fixed point', 'onto']
    """

    def __init__(self, text=None):
        self._sources, self._entries, self._built = {}, {}, {}
        if text is not None:
            self.add(text)

    # ----- adding -----

    def add(self, theory, name=None, about="", words=None):
        """Add theories, written as text, or a `Theory`.

        For a Theory, name is its short name here, about says what it is in words, and words can say in words what the things in it
        say, as {name: text}. If something is wrong, nothing is added."""
        if isinstance(theory, Theory):
            if not isinstance(name, str) or not name.strip() or ":" in name:
                raise ValueError("give the theory a short name, as in add(T, \"groups\")")
            if name in self._sources:
                raise ValueError(f"there is already a theory {name!r} here")
            T = theory.extend(theory.name)
            source = write_theory(name, T, about, words or {}, self._name_of)
            entries = self._read(source, 0)
            self._sources[name], self._entries[name], self._built[name] = source, entries, [T, len(source.parts)]
            return
        found = read_theories(theory)
        sources, entries = dict(self._sources), dict(self._entries)
        for new in found:
            old = sources.get(new.name)
            if old is None:
                sources[new.name], entries[new.name] = new, self._read(new, 0)
                continue
            if new.title != new.name or new.base or new.constants or new.about:
                raise LibraryError(f"there is already a theory {new.name!r}. To add to it, start with \"theory {new.name}:\" and nothing after it")
            more = self._read(new, len(old.parts))
            for part in new.parts:
                there = entries[new.name].get(part.name)
                if there and part.kind != "include" and not (part.kind == "theorem" and there.kind == "assumed"):
                    raise LibraryError(f"line {part.line}: there is already something called {part.name!r} in {new.name}", part.line)
            whole = type(old)(old.name, old.title)
            whole.about, whole.base, whole.constants, whole.parts = old.about, old.base, old.constants, old.parts + new.parts
            sources[new.name], entries[new.name] = whole, {**entries[new.name], **more}
        changed = [new.name for new in found if new.name in self._sources]
        self._sources, self._entries = sources, entries
        self._again(changed)

    def remove(self, theory, name=None):
        """Take one thing out of a theory, such as a theorem whose proof doesn't work, or the whole theory without a name."""
        source = self._source(theory)
        if name is None:
            del self._sources[theory], self._entries[theory]
        elif name not in self._entries[theory]:
            raise ValueError(f"there is nothing called {name!r} in {theory}")
        else:
            source.parts = [part for part in source.parts if part.kind == "include" or part.name != name]
            del self._entries[theory][name]
            places = {part.name: k for k, part in enumerate(source.parts, 1) if part.kind != "include"}
            for entry in self._entries[theory].values():
                entry._place = places[entry.name]
        self._built.pop(theory, None)
        self._again([theory])

    def _again(self, changed):
        """Theories that use these ones must be made again when they are asked for."""
        for name in [name for name in self._built if any(other in self._needs(name) for other in changed)]:
            del self._built[name]

    def _needs(self, name):
        """The names of all theories that this one uses, also through others."""
        found, todo = set(), [name]
        while todo:
            for other in self._uses(todo.pop()):
                if other not in found:
                    found.add(other)
                    todo.append(other)
        return found

    def _uses(self, name):
        source = self._sources.get(name)
        if source is None:
            return []
        return list(dict.fromkeys(([source.base] if source.base else []) + [part.name for part in source.parts if part.kind == "include"]))

    def _name_of(self, theory):
        found = next((name for name, (T, _) in self._built.items() if T.name == theory.name and [*T] == [*theory]), None)
        if found is None:
            raise ValueError(f"this uses {theory.name} with other signs, so add that theory first")
        return found

    def _read(self, source, start):
        """The entries of a source, whose first part has this place in the theory."""
        found = {}
        for place, part in enumerate(source.parts, start + 1):
            if part.kind == "include":
                continue
            try:
                Theory("")._new_name(part.name)
            except ValueError as error:
                raise LibraryError(f"line {part.line}: {error}", part.line) from None
            kind, tree = part.kind, None
            if kind == "unique":
                kind, there, place_of = "definition", found.get(part.says), source
                while there is None and place_of is not None:
                    there = self._entries.get(place_of.name, {}).get(part.says)
                    place_of = self._sources.get(place_of.base)
                if there is None:
                    raise LibraryError(f"line {part.line}, {part.name} in {source.name}: there is no theorem {part.says!r} before it", part.line)
                try:
                    tree = _called(there._tree, part.name, part.says)
                except ValueError as error:
                    raise LibraryError(f"line {part.line}, {part.name} in {source.name}: {error}", part.line) from None
            else:
                try:
                    tree = FirstOrderFormula(part.says)._tree
                except ValueError as error:
                    raise LibraryError(f"line {part.line}, {part.name} in {source.name}: {error}", part.line) from None
            before = found.get(part.name) or self._entries.get(source.name, {}).get(part.name)
            about = part.about or (before.about if before else "")
            found[part.name] = LibraryEntry._make(self, source.name, part.name, kind, about, tree, place)
        return found

    # ----- building -----

    def _until(self, name, place, waiting=()):
        """The Theory with this name, with at least this many of its parts."""
        source = self._source(name)
        if name in waiting:
            raise LibraryError(f"{name} needs itself: {' -> '.join(waiting + (name,))}")
        waiting += (name,)
        if name not in self._built:
            base = self._until(source.base, None, waiting) if source.base else Theory(source.title)
            try:
                T = base.extend(source.title, None, source.constants)
            except ValueError as error:
                raise LibraryError(f"{name}: {error}") from None
            self._built[name] = [T, 0]
        if place is not None:                         # what was assumed can be proven further below
            assumed = {part.name for part in source.parts if part.kind == "assumed"}
            place = max([place] + [k for k, part in enumerate(source.parts, 1) if part.kind == "theorem" and part.name in assumed])
        built = self._built[name]
        T, done = built
        for part in source.parts[done:place]:
            try:
                do(T, part, lambda other: self._until(other, None, waiting))
            except LibraryError:
                raise
            except (ProofError, ValueError, KeyError) as error:
                message, line = str(error.args[0]), part.line
                if isinstance(error, ProofError) and error.line and part.proof_line and line:
                    line = part.proof_line + error.line - 1
                    message = message.replace(f"line {error.line},", f"line {line},", 1)
                raise LibraryError(f"{part.name} in {name}: {message}", line) from None
            built[1] += 1
        return T

    def _source(self, name):
        if name not in self._sources:
            close = get_close_matches(str(name), self._sources, 1)
            raise KeyError(f"there is no theory {name!r} in the library" + (f". Is it {close[0]!r}?" if close else ""))
        return self._sources[name]

    # ----- asking -----

    @property
    def theories(self):
        """The short names of all theories."""
        return list(self._sources)

    def theory(self, name):
        """A `Theory` with everything that the library has about it, to prove more with. All its proofs are checked.

        It is your own, so what you do with it doesn't change the library."""
        T = self._until(name, None)
        return T.extend(T.name)

    def find(self, text="", theory=None, kind=None):
        """A list of entries.

        text can be some words that must all be in the name, in the formula or in what it says in words. It can also be a whole formula, which
        finds the same one with any names of variables. theory is the short name of one theory, and kind is "theorem", "axiom", "definition"
        or "assumed"."""
        if kind is not None and kind not in _KINDS:
            raise ValueError(f"kind must be {', '.join(map(repr, _KINDS))}")
        if theory is not None:
            self._source(theory)
        form = None
        try:
            form = same_form(FirstOrderFormula(text)._tree)
        except ValueError:                            # words
            pass
        words = text.lower().split()
        found = []
        for name in self._sources if theory is None else [theory]:
            for entry in self._entries[name].values():
                if kind and entry.kind != kind and not (kind == "axiom" and entry.kind == "schema"):
                    continue
                written = f"{entry.name} {entry.about} {_write(entry._tree)} {_write(entry._tree, symbols=True)}".lower()
                if all(word in written for word in words) or form is not None and same_form(entry._tree) == form:
                    found.append(entry)
        return found

    def entry(self, name, theory=None):
        """One entry by its name, or a part of the name that only one has. Capital letters don't count.

        A theory also has what comes from other theories. To get that, say which theory."""
        if theory is not None:
            place = theory
            while place:
                source = self._source(place)
                if name in self._entries[place]:
                    return self._entries[place][name]
                place = source.base
            T = self._until(theory, None)
            if name in T:                             # it was included with other signs
                t = T[name]
                return LibraryEntry._make(self, theory, name, t.kind, "", t._tree, None)
        wanted = " ".join(str(name).lower().split())
        everything = [e for part in ([theory] if theory else self._sources) for e in self._entries[part].values()]
        exact = [e for e in everything if e.name.lower() == wanted]
        found = exact or [e for e in everything if wanted and wanted in e.name.lower()]
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError("more than one fits: " + ", ".join(f"{e.name} in {e.theory}" for e in found[:8]) + (", ..." if len(found) > 8 else ""))
        close = get_close_matches(wanted, [e.name.lower() for e in everything], 3, 0.5)
        raise ValueError(f"there is nothing called {name!r}" + (f" in {theory}" if theory else "") + (f". Did you mean {' or '.join(dict.fromkeys(close))}?" if close else ""))

    def graph(self):
        """A DirectedGraph of the theories, with an arrow from each one to those that go on from it or use its theorems.

        ``Plot().draw(library.graph())`` draws it. Theory.graph does the same for the theorems of one theory."""
        from ..graph_theory.directed import DirectedGraph
        uses = {name: self._uses(name) for name in self._sources}
        for name in uses:
            if name in self._needs(name):
                raise LibraryError(f"{name} needs itself")
            for other in uses[name]:
                self._source(other)
        return DirectedGraph([(other, name) for name in uses for other in uses[name]], on=[*uses], places=_drawn(uses, 5))

    def check(self, theory=None):
        """Check every proof in one theory or in all of them, down to the axioms. True if they are all right, and a LibraryError otherwise."""
        return all(self._until(name, None)[t].check() for name in ([theory] if theory else self._sources)
                   for t in self._until(name, None))

    # ----- keeping -----

    def text(self, *theories):
        """These theories as text, which add can read. All of them if you leave it out."""
        return "\n\n".join(self._source(name).text() for name in theories or self._sources)

    def save(self, path, *theories):
        """Write these theories, or all of them, to a file."""
        text = self.text(*theories)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)

    def load(self, path):
        """Add the theories in a file."""
        with open(path, encoding="utf-8") as file:
            self.add(file.read())

    def __getitem__(self, name):
        """library["groups"] is a Theory, and library["groups", "right inverse"] an entry."""
        if isinstance(name, tuple):
            theory, name = name
            return self.entry(name, theory)
        return self.theory(name)

    def __contains__(self, name):
        return name in self._sources

    def __iter__(self):
        return iter(self._sources)

    def __len__(self):
        return len(self._sources)

    def _count(self, kind, name=None):
        return sum(e.kind == kind for part in ([name] if name else self._sources) for e in self._entries[part].values())

    def __repr__(self):
        theorems, assumed = self._count("theorem"), self._count("assumed")
        return (f"<formal library: {len(self)} theor{'y' if len(self) == 1 else 'ies'}, {theorems} theorem{'' if theorems == 1 else 's'}"
                + (f", {assumed} assumed" if assumed else "") + ">")

    def __str__(self):
        lines = []
        for name, source in self._sources.items():
            counts = [(kind, self._count(kind, name)) for kind in _KINDS]
            shown = [f"{n} {_KINDS[kind] if n == 1 and kind != 'assumed' else _MANY[kind]}" for kind, n in counts if n]
            lines.append(f"{name}: {source.title}" + (f" (goes on from {source.base})" if source.base else ""))
            lines += ["    " + source.about] * bool(source.about) + ["    " + ", ".join(shown)] * bool(shown)
        return "\n".join(lines) or "an empty library"

    def __reduce__(self):      # for pickle and copy. Proofs are checked again when they are needed
        return FormalLibrary, (self.text() if self._sources else None,)


_LIBRARY = []


def formal_library():
    """The library of definitions and theorems that comes with ashmath.

    It has theories of logic, sets, orders, groups, rings, whole numbers, geometry and spaces, and every theorem in it has a proof that is checked down to
    the axioms.

    Returns
    -------
    FormalLibrary
        Always the same one. So what you add is there until Python ends. Its save and load keep it in a file.

    See Also
    --------
    formal_theory : One theory in it.
    formal_theorem : One theorem.
    formal_theorems : Looks for theorems.
    analysis_theorems : Theorems of analysis in words, without proofs.
    knowledge_graph : This and everything else that ashmath knows, with what depends on what.
    conjecture_laws : Guesses laws of a theory, and says which ones are here.

    Examples
    --------
    >>> library = formal_library()
    >>> library.theories[:8]
    ['logic', 'sets', 'orders', 'total orders', 'lattices', 'distributive lattices', 'boolean algebras', 'complete orders']
    >>> library["numbers", "infinitely many primes"].about.split(". ")[0]
    'For every number there is a larger prime'
    """
    if not _LIBRARY:
        library = FormalLibrary()
        for name in _FILES:
            library.load(os.path.join(os.path.dirname(__file__), "theories", name + ".txt"))
        _LIBRARY.append(library)
    return _LIBRARY[0]


def formal_theory(name):
    """A theory from the library, with all its theorems, to prove more with.

    Parameters
    ----------
    name : str
        Its short name, such as "groups". ``formal_library().theories`` has all of them.

    Returns
    -------
    Theory
        It is your own, so what you add to it doesn't change the library.

    Raises
    ------
    KeyError
        If there is no such theory.

    See Also
    --------
    formal_library : All theories.
    Theory.groups : Only the axioms.

    Examples
    --------
    >>> R = formal_theory("rings")
    >>> R.prove("minus and plus", "forall x, y: x*y + -x*y = 0", "by times negative, add negative")
    <theorem minus and plus: ∀x, y: x*y + -x*y = 0>

    What holds for all commutative groups is there for +:

    >>> R["left cancellation for +"]
    <theorem left cancellation for +: ∀a, b, c: a + b = a + c → b = c>
    """
    return formal_library().theory(name)


def formal_theorem(name, theory=None):
    """A theorem, definition or axiom from the library.

    Parameters
    ----------
    name : str
        Its name, or a part of it that only one has.
    theory : str, optional
        The short name of the theory to look in.

    Returns
    -------
    LibraryEntry
        print shows what it says in words, the formula, the proof and what it rests on.

    Raises
    ------
    ValueError
        If there is no such thing, or more than one.

    See Also
    --------
    formal_theorems : Looks for words or formulas.
    analysis_theorem : Theorems of analysis in words.

    Examples
    --------
    >>> print(formal_theorem("square root of two"))
    square root of two (theorem in numbers)
    The square root of 2 is not a fraction. This is said to have upset the Pythagoreans.
    ∀m, n: m*m = 2*(n*n) → n = 0
    Proof:
        by no square is a prime times a square, two is prime
    Rests on: zero is first, next is different, add zero, add next, times zero, times next, induction

    Some things are only assumed, and everything that uses them says so:

    >>> formal_theorem("goldbach").is_proven
    False
    >>> formal_theorem("primes in the middle").theorem.assumptions
    ('goldbach',)
    """
    return formal_library().entry(name, theory)


def formal_theorems(text="", theory=None, kind=None):
    """Look for theorems, definitions and axioms in the library.

    Parameters
    ----------
    text : str, optional
        Words that must be in the name, in the formula or in what it says in words. Or a whole formula, which finds the
        same one with any names of variables.
    theory : str, optional
        The short name of the theory to look in.
    kind : str, optional
        "theorem", "axiom", "definition" or "assumed".

    Returns
    -------
    list of LibraryEntry
        Everything that fits.

    See Also
    --------
    formal_theorem : One of them by its name.

    Examples
    --------
    >>> [t.name for t in formal_theorems("divisor", "numbers")]
    ['no zero divisors', 'divisor is at most', 'prime', 'prime divisor']
    >>> formal_theorems("forall a, b: inv(a*b) = inv(b)*inv(a)")
    [<theorem socks and shoes in groups: ∀x, y: inv(x*y) = inv(y)*inv(x)>]
    >>> [t.name for t in formal_theorems(kind="assumed")]
    ['goldbach', 'twin primes']
    """
    return formal_library().find(text, theory, kind)
