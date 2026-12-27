"""The graph with everything that ashmath knows."""

import inspect
import re
import sys

from ..formal_mathematics import formal_library
from ..formal_mathematics.library import _KINDS
from ..functional_analysis.theorems import analysis_theorem, analysis_theorems
from ..logic.first_order import _write
from ..physics.equations import physics_equations
from ..proof_system.kernel import basic
from ..proof_system.theories import _signs
from .graph import KnowledgeGraph

__all__ = ["knowledge_graph"]

_GRAPH = []


def knowledge_graph():
    """Everything that ashmath knows, as one graph: theorems, definitions, equations of physics and functions, and what they depend on.

    Returns
    -------
    KnowledgeGraph
        Always the same one. So what you add is there until Python ends. Its save keeps it in a file.

    See Also
    --------
    KnowledgeGraph : What you can ask, and how to make your own.
    formal_library : The theorems with proofs that are checked.
    analysis_theorems : Theorems of analysis in words.
    physics_equations : The equations.
    conjecture_laws : Guesses something that may not be known yet.

    Notes
    -----
    These things are in it:

    ================================  ========================================================================================
    Kinds                             Where they come from
    ================================  ========================================================================================
    theorem, definition, axiom, ...   `formal_library`. A theorem uses what its proof uses, and mentions the definitions of its signs
    theory                            the theories of formal_library. One uses another if it builds on it
    theorem                           `analysis_theorem`. It uses what a usual proof uses, and goes with functions of ashmath
    equation, quantity                `physics_equation`. An equation mentions the quantities in it
    function, class, constant         the names in ashmath. The topic is the folder, and they are linked to what is in their "See Also"
    ================================  ========================================================================================

    What the proofs in formal_library use is known only after they are checked. That takes a few seconds, the first time that a link is needed. Searching doesn't
    need it.

    Examples
    --------
    >>> K = knowledge_graph()
    >>> K.search("infinitely many primes", count=1)
    [<theorem infinitely many primes in numbers>]
    >>> [x.name for x in K.needs("closed graph")]
    ['Baire category', 'open mapping', 'bounded inverse']

    Which theorems about numbers use induction, but no other theorem?

    >>> direct = K.ask(("?t", "uses", "induction"), ("?t", "topic", "numbers"))
    >>> [a["t"].name for a in direct if all(x.kind != "theorem" for x in K.uses(a["t"]))][:3]
    ['zero plus', 'next plus', 'add associative']

    How is one thing connected with another?

    >>> for a, relation, b in K.path("ohms_law", "kinetic_energy"):
    ...     print(a.name, relation, b.name)
    ohms_law mentions voltage
    acceleration_through_a_voltage mentions voltage
    acceleration_through_a_voltage mentions mass
    kinetic_energy mentions mass
    """
    if not _GRAPH:
        K = KnowledgeGraph()
        _add_functions(K)
        _add_library(K, formal_library())
        _add_analysis(K)
        _add_physics(K)
        _GRAPH.append(K)
    return _GRAPH[0]


def _add_functions(K):
    ashmath = sys.modules[__package__.partition(".")[0]]
    also = {}
    for name in ashmath.__all__:
        thing = getattr(ashmath, name)
        documented = inspect.isroutine(thing) or inspect.isclass(thing)
        text = inspect.getdoc(thing) if documented else None
        module = (getattr(thing, "__module__", None) or type(thing).__module__).split(".")
        kind = "class" if inspect.isclass(thing) else "function" if documented else "constant"
        first = " ".join((text or "").split("\n\n")[0].split())
        about = first or getattr(thing, "about", "") or ""
        K._put(name, kind, module[1] if len(module) > 2 else "core", about if isinstance(about, str) else "", source=thing)
        also[name] = re.findall(r"^(\w+)(?:\.\w+)? :", (text or "").partition("See Also\n")[2].partition("\n\n")[0], re.M)
    for name, others in also.items():
        for other in others:
            if other in also:
                K._link(_function(K, name), "see also", _function(K, other))


def _function(K, name):
    return next((x for x in K._names.get(name.lower(), ()) if x.name == name and x.kind in ("function", "class", "constant")), None)


def _add_library(K, library):
    entries = {}
    for name, source in library._sources.items():
        K._put(name, "theory", "", source.about or source.title, source=None)
        for entry in library._entries[name].values():
            entries[name, entry.name] = K._put(entry.name, _KINDS[entry.kind].replace("assumed without a proof", "assumed"), name, entry.about,
                                               _write(entry._tree, symbols=True), entry)
    for name in library:
        for other in library._uses(name):
            K._link(K._items[name], "uses", K._items[other])
    K._later.append(lambda: _link_proofs(K, library, entries))


def _link_proofs(K, library, entries):
    """What each proof uses, and which definitions each statement mentions."""
    titles = {source.title: name for name, source in library._sources.items()}

    def found(theory, name):
        """The items for something in a theory. It can be from the one that this goes on from, or from one with other signs. The
        library doesn't list those, so they give the theorem that they come from, and the axioms here that they rest on."""
        place = theory
        while place:
            if (place, name) in entries:
                return [entries[place, name]]
            place = library._sources[place].base
        t = library._until(theory, None)[name]
        if t.kind == "definition":                    # it came along with the theorems
            return [entries[other, name] for other in library._needs(theory) if (other, name) in entries][:1]
        came = re.fullmatch(r"\s*# as (.+?) in (.+)", t.text)
        items = found(titles[came[2]], came[1]) if came and came[2] in titles else []
        return items + [item for other in t.rests_on if other != name for item in found(theory, other)]
    for theory in library:
        T = library._until(theory, None)
        defined = {}                                  # {sign: the item that defines it}
        for t in T._entries.values():
            if t.kind == "definition":
                new = [sign for sign in _signs(t._tree) if sign not in defined and sign[1] in _head(t)]
                defined.update((sign, item) for sign in new for item in found(theory, t.name))
        for t in T._entries.values():
            item = entries.get((theory, t.name))
            if item is None:
                continue
            for name in t.uses + ((t._source,) if t._source else ()):
                for other in found(theory, name):
                    K._link(item, "uses", other)
            for sign in sorted(_signs(t._tree)):
                other = defined.get(sign)
                if other and other is not item and ("uses", other) not in K._out[item]:
                    K._link(item, "mentions", other)


def _head(definition):
    """The names of the sign that a definition is about."""
    if definition._source:                            # from define_unique
        return {definition.name}
    tree = definition._tree
    while tree[0] == "forall":
        tree = tree[3]
    left = basic(tree[1]) if tree[0] == "<->" else tree[1]
    return {left[1]}


def _add_analysis(K):
    for name in analysis_theorems():
        t = analysis_theorem(name)
        K._put(t.name, "theorem", t.topic, t.statement, t.formula, t)
    for name in analysis_theorems():
        t = analysis_theorem(name)
        item = K._items[f"{t.name} in {t.topic}"]
        for other in t.uses:
            u = analysis_theorem(other)
            K._link(item, "uses", K._items[f"{u.name} in {u.topic}"])
        for function in t.functions:
            K._link(item, "goes with", _function(K, function))


def _add_physics(K):
    for equation in physics_equations():
        item = K._put(equation.name, "equation", equation.topic, equation.about, equation.formula, equation)
        for letter in equation.letters.values():
            unit, _, name = letter.partition(": ")
            if name:
                label = f"{name} in quantities"
                quantity = K._items.get(label) or K._put(name, "quantity", "quantities")
                K._link(item, "mentions", quantity)
