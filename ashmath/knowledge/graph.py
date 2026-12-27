"""Things that are known, and how they hang together."""

import re
from collections import deque
from difflib import get_close_matches

from ..logic.first_order import FirstOrderFormula
from ..proof_system.kernel import same_form
from ..proof_system.theories import _drawn

__all__ = ["KnowledgeGraph", "KnowledgeItem"]

# With these links, the first thing needs the second one: to be proven, or for its statement to mean something.
_NEEDS = ("uses", "mentions")
_FIELDS = ("topic", "about", "formula")
_RELATION = re.compile(r"[^\W\d][\w-]*( [\w-]+)*")


class KnowledgeItem:
    """One thing in a `KnowledgeGraph`, such as a theorem, a definition, an equation or a function.

    A graph makes these. ``K["Gelfand-Mazur"]`` gives one of them.

    See Also
    --------
    KnowledgeGraph : Where they are, and what can be asked about them.
    knowledge_graph : All that ashmath knows.

    Examples
    --------
    >>> t = knowledge_graph()["closed graph"]
    >>> t
    <theorem closed graph in functional analysis>
    >>> t.formula
    'x_n -> x, T x_n -> y  =>  T x = y'
    >>> print(t)
    closed graph (theorem in functional analysis)
    An operator that is defined on a whole Banach space, with values in a Banach space, is bounded exactly if its graph is closed.
        x_n -> x, T x_n -> y  =>  T x = y
    uses: bounded inverse
    goes with: operator_norm
    used by: Hellinger-Toeplitz in operator theory
    """

    __slots__ = {"name": "What it is called.",
                 "kind": "What it is, such as \"theorem\", \"definition\", \"equation\" or \"function\".",
                 "topic": "The theory or subject that it belongs to. This can be empty.",
                 "about": "What it says in words. This can be empty.",
                 "formula": "The formula as text. This can be empty.",
                 "source": "Where it comes from: a LibraryEntry, an AnalysisTheorem, a PhysicsEquation, a function or None.",
                 "_graph": "", "_form": ""}

    def __init__(self):
        raise TypeError("a KnowledgeItem comes from a KnowledgeGraph: use its add")

    @classmethod
    def _make(cls, graph, name, kind, topic, about, formula, source):
        new = object.__new__(cls)
        new._graph, new.name, new.kind, new.topic, new.about, new.formula, new.source = graph, name, kind, topic, about, formula, source
        return new

    @property
    def label(self):
        """Its name and topic as text, such as "right inverse in groups". No two things in a graph have the same."""
        return f"{self.name} in {self.topic}" if self.topic else self.name

    def _same_form(self):
        """The formula of logic with numbers for its variables, or None if it isn't one."""
        if not hasattr(self, "_form"):
            try:
                self._form = same_form(FirstOrderFormula(self.formula)._tree)
            except ValueError:
                self._form = None
        return self._form

    def __eq__(self, other):
        return isinstance(other, KnowledgeItem) and (self.name, self.topic, self.kind) == (other.name, other.topic, other.kind)

    def __hash__(self):
        return hash((self.name, self.topic))

    def __repr__(self):
        return f"<{self.kind} {self.label}>"

    def __str__(self):
        lines = [f"{self.name} ({self.kind}{f' in {self.topic}' if self.topic else ''})"]
        lines += [self.about] * bool(self.about) + ["    " + self.formula] * bool(self.formula)
        rows = {}
        for _, relation, b in self._graph.links(self):
            if relation != "in":
                rows.setdefault(relation, []).append(b)
        used = self._graph.used_by(self)
        for relation, items in [*rows.items(), *([("used by", used)] if used else [])]:
            shown = [b.name if b.topic in ("", self.topic) or b.kind in ("function", "quantity") else b.label for b in items]
            lines.append(f"{relation}: {', '.join(shown[:12])}{f', and {len(shown) - 12} more' if len(shown) > 12 else ''}")
        return "\n".join(lines)


class KnowledgeGraph:
    """Things that are known, such as theorems and definitions, with links that say how they hang together.

    ``knowledge_graph()`` is the one with everything that ashmath knows. You can add to it, or make your own.

    Parameters
    ----------
    text : str, optional
        Things to start with, written as below. Without it, the graph is empty.

    Raises
    ------
    ValueError
        If the text can't be read.

    See Also
    --------
    knowledge_graph : What ashmath knows.
    KnowledgeItem : One thing in a graph.
    FormalLibrary : Theorems with proofs that are checked.
    DirectedGraph : What graph() gives.

    Notes
    -----
    Each link is like a short sentence: one thing, a relation, and another thing. The relation can be any word or a few words. These have a
    meaning here:

    ===============  =====================================================================================
    Relation         What it says
    ===============  =====================================================================================
    ``uses``         its proof uses the other one, or it builds on it
    ``mentions``     its statement needs the other one, such as a definition
    ``in``           it belongs to this topic. Things have this link by themselves if the topic is in the graph
    ===============  =====================================================================================

    What something *needs* is what it uses or mentions, and what that needs, and so on.

    In the text each thing starts at the left with its kind and its name. What is known about it is below that, further to the right:
    ``topic:``, ``about:``, ``formula:``, and relations with other things after them, with ``;`` between two of them.
    A thing can be linked before it comes.

    Where a method needs a thing, give its name, its name and topic as in "right inverse in groups", or the KnowledgeItem.

    Examples
    --------
    >>> K = KnowledgeGraph('''
    ... definition: prime number
    ...     about: A number above 1 that only 1 and itself divide.
    ... theorem: prime divisor
    ...     about: Every number above 1 has a prime that divides it.
    ...     mentions: prime number
    ... theorem: infinitely many primes
    ...     mentions: prime number
    ...     uses: prime divisor
    ... conjecture: twin primes
    ...     about: There are infinitely many primes p for which p + 2 is prime too.
    ...     mentions: prime number
    ... ''')
    >>> K
    <knowledge graph: 4 things, 4 links>
    >>> K.search("infinitely")
    [<theorem infinitely many primes>, <conjecture twin primes>]
    >>> K.needs("infinitely many primes")
    [<definition prime number>, <theorem prime divisor>]
    >>> K.used_by("prime divisor")
    [<theorem infinitely many primes>]

    Add to it, and ask for everything that fits a pattern:

    >>> K.add("Bertrand's postulate", "theorem", about="Between n and 2*n there is a prime.", mentions="prime number")
    <theorem Bertrand's postulate>
    >>> K.link("Bertrand's postulate", "is stronger than", "infinitely many primes")
    >>> K.ask(("?a", "is stronger than", "?b"), ("?b", "uses", "?c"))
    [{'a': <theorem Bertrand's postulate>, 'b': <theorem infinitely many primes>, 'c': <theorem prime divisor>}]
    """

    def __init__(self, text=None):
        self._items = {}                              # {label: item}
        self._names = {}                              # {name in small letters: [items]}
        self._out, self._into = {}, {}                # {item: {(relation, item): None}}, a dict to keep the order
        self._later = []                              # what puts in more links when they are needed
        if text is not None:
            self._read(text)

    # ----- adding -----

    def add(self, name, kind="theorem", topic="", about="", formula="", uses=(), mentions=()):
        """Add something, and give it as a KnowledgeItem.

        kind can be any word, such as "theorem", "definition" or "conjecture". uses and mentions are other things in the graph: one, or a list."""
        for what, text in (("name", name), ("kind", kind), ("topic", topic), ("about", about), ("formula", formula)):
            if not isinstance(text, str):
                raise TypeError(f"the {what} must be text")
            if "\n" in text or text != text.strip() or what in ("name", "kind") and not text or what != "about" and what != "formula" and ";" in text:
                raise ValueError(f"{text!r} can't be the {what}")
        if ":" in kind:
            raise ValueError(f"{kind!r} can't be the kind")
        links = [(relation, b) for relation, some in (("uses", uses), ("mentions", mentions))
                 for b in map(self.item, [some] if isinstance(some, (str, KnowledgeItem)) else some)]
        item = self._put(name, kind, topic, about, formula)
        for relation, b in links:
            self._link(item, relation, b)
        return item

    def _put(self, name, kind, topic="", about="", formula="", source=None):
        item = KnowledgeItem._make(self, name, kind, topic, about, formula, source)
        if item.label in self._items:
            raise ValueError(f"there is already something called {item.label!r} here")
        self._items[item.label] = item
        self._names.setdefault(name.lower(), []).append(item)
        self._out[item], self._into[item] = {}, {}
        return item

    def _link(self, a, relation, b):
        if a is not b:
            self._out[a][relation, b] = self._into[b][relation, a] = None

    def link(self, a, relation, b):
        """Say how two things hang together, as in ``link("Lax-Milgram", "uses", "Riesz representation")``."""
        a, b = self.item(a), self.item(b)
        self._relation(relation)
        if relation == "in":
            raise ValueError("what is in a topic comes from the topic that you give to add")
        if a is b:
            raise ValueError(f"{a.name} can't be linked to itself")
        self._link(a, relation, b)

    @staticmethod
    def _relation(relation):
        if not isinstance(relation, str) or not _RELATION.fullmatch(relation) or relation in _FIELDS:
            raise ValueError(f"{relation!r} can't be a relation: it must be a few words, and not {', '.join(_FIELDS)}")

    def unlink(self, a, relation, b):
        """Take out a link."""
        a, b = self.item(a), self.item(b)
        self._ready()
        if (relation, b) not in self._out[a]:
            raise ValueError(f"there is no link {a.name!r} {relation} {b.name!r}")
        del self._out[a][relation, b], self._into[b][relation, a]

    def remove(self, item):
        """Take out something with all its links."""
        item = self.item(item)
        self._ready()
        for relation, b in self._out.pop(item):
            del self._into[b][relation, item]
        for relation, a in self._into.pop(item):
            del self._out[a][relation, item]
        del self._items[item.label]
        self._names[item.name.lower()].remove(item)
        if not self._names[item.name.lower()]:
            del self._names[item.name.lower()]

    def _ready(self):
        """Put in the links that were left for later."""
        while self._later:
            self._later.pop()()

    # ----- finding -----

    def item(self, name, topic=None):
        """One thing by its name, or a part of it that only one has. Capital letters don't count.

        topic is needed if the same name is in more than one."""
        if isinstance(name, KnowledgeItem):
            if name.label not in self._items or self._items[name.label] != name:
                raise ValueError(f"{name.name} isn't in this graph")
            return self._items[name.label]
        if topic is None and name in self._items:
            return self._items[name]
        wanted = " ".join(str(name).lower().split())

        def fitting(items):
            return [x for x in items if topic in (None, x.topic)]
        found = fitting(self._names.get(wanted, [])) or [x for x in self._items.values() if topic is None and x.label.lower() == wanted]
        if not found and wanted:
            found = fitting(x for x in self._items.values() if wanted in x.name.lower())
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError(f"more than one fits {name!r}: {', '.join(x.label for x in found[:8])}{', ...' if len(found) > 8 else ''}")
        close = get_close_matches(wanted, [x.name.lower() for x in fitting(self._items.values())], 3, 0.6)
        raise ValueError(f"there is nothing called {name!r}{f' in {topic}' if topic else ''}"
                         + (f". Did you mean {' or '.join(dict.fromkeys(close))}?" if close else ""))

    def search(self, text="", kind=None, topic=None, count=None):
        """A list of all things that have these words, the best ones first.

        The words can be in the name, the topic, the formula or in what it says in words. text can also be a whole formula of logic, which finds the same
        one with any names of variables. kind and topic leave only some of them, and count is how many to give at most."""
        if kind is not None and all(x.kind != kind for x in self._items.values()):
            raise ValueError(f"there is no kind {kind!r} here. The kinds are {', '.join(self.kinds)}")
        if topic is not None and all(x.topic != topic for x in self._items.values()):
            raise ValueError(f"there is no topic {topic!r} here")
        some = [x for x in self._items.values() if kind in (None, x.kind) and topic in (None, x.topic)]
        form = None
        if re.search(r"[=:(<>]|->", text):
            try:
                form = same_form(FirstOrderFormula(text)._tree)
            except ValueError:                        # words
                pass
        words = [word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word for word in text.lower().replace("_", " ").split()]
        found = []
        for x in some:
            if form is not None and x.formula and x._same_form() == form:
                found.append((-1000, len(found), x))
                continue
            name, rest = x.name.lower().replace("_", " "), f"{x.topic} {x.about} {x.formula}".lower()
            points = 100 * (name == " ".join(text.lower().replace("_", " ").split()))
            for word in words:
                if word in name:
                    points += 10 + 10 * bool(re.search(rf"\b{re.escape(word)}", name))
                elif word in rest:
                    points += 1 + bool(re.search(rf"\b{re.escape(word)}", rest))
                else:
                    break
            else:
                found.append((-points, len(found), x))
        return [x for _, _, x in sorted(found, key=lambda f: f[:2])[:count]]

    @property
    def kinds(self):
        """What kinds of things there are, and how many of each, as a dict."""
        found = {}
        for x in self._items.values():
            found[x.kind] = found.get(x.kind, 0) + 1
        return found

    @property
    def topics(self):
        """The topics, and how many things are in each, as a dict."""
        found = {}
        for x in self._items.values():
            if x.topic:
                found[x.topic] = found.get(x.topic, 0) + 1
        return found

    # ----- links -----

    def _topic_of(self, item):
        """The thing that stands for its topic, if there is one."""
        top = self._items.get(item.topic) if item.topic else None
        return None if top is item else top

    def links(self, a=None, relation=None, b=None):
        """All links as (thing, relation, thing), or only those with this first thing, relation or second thing."""
        a, b = (x if x is None else self.item(x) for x in (a, b))
        self._ready()
        found = []
        if a is None and b is not None:
            if relation in (None, "in"):
                found += [(x, "in", b) for x in self._items.values() if self._topic_of(x) is b]
            return found + [(x, r, b) for r, x in self._into[b] if relation in (None, r)]
        for x in self._items.values() if a is None else [a]:
            top = self._topic_of(x)
            if top and relation in (None, "in") and b in (None, top):
                found.append((x, "in", top))
            found += [(x, r, y) for r, y in self._out[x] if relation in (None, r) and b in (None, y)]
        return found

    def ask(self, *patterns):
        """Everything that fits some patterns, as a list of dicts.

        Each pattern is (thing, relation, thing). A part like "?x" can be anything, and the same in all patterns. Beside the relations of the graph
        there are "kind" and "topic", as in ``("?x", "kind", "definition")``, and "needs", which also goes through other things."""
        answers = [{}]
        for pattern in patterns:
            if not isinstance(pattern, (tuple, list)) or len(pattern) != 3:
                raise ValueError("a pattern is a thing, a relation and a thing, as in (\"?x\", \"uses\", \"induction\")")
        for a, relation, b in patterns:
            following = []
            for known in answers:
                following += self._fits(known, a, relation, b)
            answers = following
        unique = []
        seen = set()
        for answer in answers:
            key = tuple(sorted((name, x if isinstance(x, str) else x.label) for name, x in answer.items()))
            if key not in seen:
                seen.add(key)
                unique.append(answer)
        return unique

    def _fits(self, known, a, relation, b):
        """All ways to add to what is known so that this pattern holds."""
        def value(part):
            if isinstance(part, str) and part.startswith("?"):
                return known.get(part[1:])
            return part

        def open_name(part):
            return part[1:] if isinstance(part, str) and part.startswith("?") and part[1:] not in known else None
        x, r, y = value(a), value(relation), value(b)
        if r in ("kind", "topic"):
            some = self._items.values() if x is None else [self.item(x)]
            found = [(z, r, getattr(z, r)) for z in some if y in (None, getattr(z, r))]
        elif r == "needs":
            if x is not None:
                found = [(self.item(x), r, z) for z in self.needs(x)]
                if y is not None:
                    found = [link for link in found if link[2] is self.item(y)]
            elif y is not None:
                found = [(z, r, self.item(y)) for z in self.needed_by(y)]
            else:
                found = [(z, r, w) for z in self._items.values() for w in self.needs(z)]
        else:
            found = self.links(x, r, y)
        answers = []
        for link in found:
            new, fits = dict(known), True
            for part, z in zip((a, relation, b), link):
                name = open_name(part)
                if name is not None:
                    fits = fits and new.setdefault(name, z) == z
            if fits:
                answers.append(new)
        return answers

    def uses(self, item):
        """What it uses or mentions itself, as a list."""
        return self._next(self.item(item), self._out)

    def used_by(self, item):
        """What uses or mentions it, as a list."""
        return self._next(self.item(item), self._into)

    def _next(self, item, table):
        self._ready()
        return list(dict.fromkeys(b for relation, b in table[item] if relation in _NEEDS))

    def needs(self, item):
        """Everything that it needs, also through other things, as a list where each one comes after all that it needs itself.

        So this is an order to learn them in."""
        item = self.item(item)
        found, open_, todo = {}, {item}, [(item, iter(self.uses(item)))]
        while todo:
            x, rest = todo[-1]
            for y in rest:
                if y not in found and y not in open_:
                    open_.add(y)
                    todo.append((y, iter(self.uses(y))))
                    break
            else:
                todo.pop()
                found[x] = None
        del found[item]
        return list(found)

    def needed_by(self, item):
        """Everything that needs it, also through other things, the nearest ones first."""
        item = self.item(item)
        found, todo = {item: None}, deque([item])
        while todo:
            for x in self.used_by(todo.popleft()):
                if x not in found:
                    found[x] = None
                    todo.append(x)
        del found[item]
        return list(found)

    def path(self, a, b, relations=None):
        """The shortest way from one thing to another, as a list of links, or None if there is none.

        Links count in both directions. Being in the same topic doesn't count. relations is a list of those that may be used."""
        a, b = self.item(a), self.item(b)
        self._ready()
        came, todo = {a: None}, deque([a])
        while todo and b not in came:
            x = todo.popleft()
            for link in [(x, r, y) for r, y in self._out[x]] + [(y, r, x) for r, y in self._into[x]]:
                y = link[2] if link[0] is x else link[0]
                if y not in came and (relations is None or link[1] in relations):
                    came[y] = (x, link)
                    todo.append(y)
        if b not in came:
            return None
        way = []
        while came[b]:
            b, link = came[b]
            way.append(link)
        return way[::-1]

    def related(self, item, count=5):
        """Things that have links to the same things, the closest ones first.

        A link to something that few others have a link to counts more."""
        item = self.item(item)
        self._ready()
        points = {}
        beside = {y for table in (self._out, self._into) for _, y in table[item]}
        for y in sorted(beside, key=lambda y: y.label):
            others = {z for table in (self._out, self._into) for _, z in table[y]}
            for z in others - {item}:
                points[z] = points.get(z, 0) + 1 / len(others)
        return sorted(points, key=lambda z: (-points[z], z.label))[:count]

    def most_needed(self, kind=None, topic=None, count=10):
        """The things that most others need, also through other things, as a list of (thing, how many)."""
        some = [x for x in self._items.values() if kind in (None, x.kind) and topic in (None, x.topic)]
        found = [(x, len(self.needed_by(x))) for x in some]
        return sorted((pair for pair in found if pair[1]), key=lambda pair: -pair[1])[:count]

    def circles(self):
        """Lists of things that need each other in a circle. There are none if all is well."""
        self._ready()
        from ..graph_theory.directed import DirectedGraph
        D = DirectedGraph([(y, x) for x in self._items.values() for y in self.uses(x)], on=self._items.values())
        return [sorted(part, key=lambda x: x.label) for part in D.strong_components() if len(part) > 1]

    def graph(self, *items):
        """A DirectedGraph of the names of some things and all that they need, or of everything, with an arrow from each one to those that need it.

        ``Plot().draw(K.graph("closed graph"))`` draws it, with each thing above what it needs."""
        if items:
            some = list(dict.fromkeys(y for x in items for y in [*self.needs(x), self.item(x)]))
        else:
            some = list(self._items.values())
        names = [x.name for x in some]
        shown = {x: x.name if names.count(x.name) == 1 else x.label for x in some}
        uses = {shown[x]: [shown[y] for y in self.uses(x) if y in shown] for x in some}
        from ..graph_theory.directed import DirectedGraph
        plain = DirectedGraph([(b, a) for a in uses for b in uses[a]], on=[*uses])
        if len(some) > 200 or not plain.is_acyclic():     # too many to find good places, or none is at the bottom
            return plain
        return DirectedGraph(plain.edges(), on=[*uses], places=_drawn(uses, 5))

    # ----- text -----

    def text(self):
        """Everything as text, which KnowledgeGraph can read."""
        self._ready()
        parts = []
        for x in self._items.values():
            lines = [f"{x.kind}: {x.name}"] + [f"    {field}: {getattr(x, field)}" for field in _FIELDS if getattr(x, field)]
            rows = {}
            for relation, y in self._out[x]:
                rows.setdefault(relation, []).append(y.label)
            parts.append("\n".join(lines + [f"    {relation}: {'; '.join(labels)}" for relation, labels in rows.items()]))
        return "\n\n".join(parts) + "\n" * bool(parts)

    def _read(self, text):
        if not isinstance(text, str):
            raise TypeError("a knowledge graph is read from text")
        parts = []
        for number, line in enumerate(text.expandtabs().split("\n"), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            word, colon, rest = (part.strip() for part in line.partition(":"))
            if not colon or not rest:
                raise ValueError(f"line {number}, {line.strip()!r}: it should be like \"theorem: its name\", or \"uses: another one\" below that")
            if line[0] != " ":
                parts.append((number, word, rest, {}, []))
            elif not parts:
                raise ValueError(f"line {number}, {line.strip()!r}: something must come first, as in \"theorem: its name\"")
            elif word in _FIELDS:
                parts[-1][3][word] = rest
            else:
                parts[-1][4].append((number, word, [name.strip() for name in rest.split(";") if name.strip()]))
        items = []
        for number, kind, name, fields, _ in parts:
            try:
                items.append(self.add(name, kind, **fields))
            except ValueError as error:
                raise ValueError(f"line {number}: {error}") from None
        for item, (_, _, _, _, links) in zip(items, parts):
            for number, relation, names in links:
                try:
                    for name in names:
                        self.link(item, relation, name)
                except ValueError as error:
                    raise ValueError(f"line {number}: {error}") from None

    def save(self, path):
        """Write everything to a file."""
        text = self.text()
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)

    @classmethod
    def load(cls, path):
        """The graph in a file that save wrote."""
        with open(path, encoding="utf-8") as file:
            return cls(file.read())

    def __getitem__(self, name):
        """K["right inverse in groups"] or K["groups", "right inverse"]."""
        if isinstance(name, tuple):
            topic, name = name
            return self.item(name, topic)
        return self.item(name)

    def __contains__(self, name):
        try:
            self.item(name)
        except ValueError:
            return False
        return True

    def __iter__(self):
        return iter(self._items.values())

    def __len__(self):
        return len(self._items)

    def __repr__(self):
        n = len(self._items)
        if self._later:
            return f"<knowledge graph: {n} things>"
        links = sum(map(len, self._out.values()))
        return f"<knowledge graph: {n} thing{'' if n == 1 else 's'}, {links} link{'' if links == 1 else 's'}>"

    def __str__(self):
        many = {"theory": "theories", "axiom for any formula": "axioms for any formula", "quantity": "quantities", "class": "classes"}
        return "\n".join(f"{n} {kind if n == 1 or kind == 'assumed' else many.get(kind, kind + 's')}" for kind, n in self.kinds.items()) or "an empty knowledge graph"

    def __reduce__(self):      # for pickle and copy. What the things come from isn't kept
        return KnowledgeGraph, (self.text(),)
