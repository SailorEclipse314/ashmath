"""The graph of what ashmath knows, and graphs of your own.

Run it with: python tests/test_knowledge.py
"""

import copy
import os
import pickle
import tempfile

from checks import method_examples, raises, run
import ashmath
from ashmath import (analysis_theorem, analysis_theorems, formal_library, KnowledgeGraph, knowledge_graph, KnowledgeItem, physics_equations, Quantity)

PRIMES = """
definition: prime number
    about: A number above 1 that only 1 and itself divide.
# a remark
theorem: prime divisor
    mentions: prime number

theorem: infinitely many primes
    topic: numbers
    formula: forall n: exists p: prime(p) and n < p
    uses: prime divisor; prime number
    is older than: prime number theorem
theorem: prime number theorem
    mentions: prime number
"""


def names(items):
    return [x.name for x in items]


# ----- what ashmath knows -----

def test_everything_is_there():
    K = knowledge_graph()
    assert K is knowledge_graph()
    kinds, library = K.kinds, formal_library()
    assert kinds["theorem"] == library._count("theorem") + len(analysis_theorems())
    assert kinds["equation"] == len(physics_equations()) and kinds["theory"] == len(library)
    assert kinds["function"] + kinds["class"] + kinds["constant"] == len(ashmath.__all__)
    for name in ("sin", "Matrix", "omega", "electron_mass"):
        assert K._items[next(x.label for x in K if x.name == name and x.source is getattr(ashmath, name))]


def test_links_are_like_the_proofs():
    K, library = knowledge_graph(), formal_library()
    assert K.circles() == []
    for theory in library:
        T = library.theory(theory)
        for t in T.theorems:
            if t in library._entries[theory] and t in T:
                needed = names(K.needs(K[theory, t]))          # with all the axioms that the proof rests on
                assert set(T[t].rests_on) <= set(needed), (theory, t)


def test_analysis():
    for name in analysis_theorems():
        t = analysis_theorem(name)
        assert all(u in analysis_theorems() and u != name for u in t.uses), name
    K = knowledge_graph()
    assert names(K.needs("closed graph")) == ["Baire category", "open mapping", "bounded inverse"]
    assert K["closed graph"] in K.needed_by("Baire category")
    assert ("goes with", "lax_milgram") in [(r, b.name) for _, r, b in K.links("Lax-Milgram")]


def test_search():
    K = knowledge_graph()
    assert K.search("infinitely many primes")[0].name == "infinitely many primes"
    assert K.search("forall u, v: inv(u*v) = inv(v)*inv(u)")[0].label == "socks and shoes in groups"
    assert K.search("kinetic_energy", kind="equation")[0] is K.search("kinetic energy", kind="equation")[0]
    assert all(x.topic == "groups" for x in K.search("inverse", topic="groups")) and len(K.search("inverse", topic="groups")) > 5
    assert K.search("no such words at all") == [] and len(K.search("the", count=7)) == 7
    raises(ValueError, K.search, "x", kind="poem")
    raises(ValueError, K.search, "x", topic="poems")
    assert K["kinetic_energy"].source(m="2 kg", v="3 m/s") == Quantity("9 J")


def test_order_to_learn():
    """Each thing comes after all that it needs."""
    K = knowledge_graph()
    for name in ("infinitely many primes", "spectral theorem", "kernel is normal" if "kernel is normal" in K else "euclid lemma"):
        order = K.needs(name)
        for k, x in enumerate(order):
            assert set(K.uses(x)) <= set(order[:k]), x


# ----- your own -----

def test_reading_and_writing():
    K = KnowledgeGraph(PRIMES)
    assert len(K) == 4 and K.kinds == {"definition": 1, "theorem": 3} and K.topics == {"numbers": 1}
    assert repr(K) == "<knowledge graph: 4 things, 5 links>"
    again = KnowledgeGraph(K.text())
    assert again.text() == K.text() and [x.about for x in again] == [x.about for x in K]
    path = os.path.join(tempfile.mkdtemp(), "primes.txt")
    K.save(path)
    assert KnowledgeGraph.load(path).text() == K.text()
    for other in (copy.deepcopy(K), pickle.loads(pickle.dumps(K))):
        assert other.text() == K.text()
        other.add("new")
        assert "new" in other and "new" not in K
    assert KnowledgeGraph(knowledge_graph().text()).text() == knowledge_graph().text()


def test_adding_and_removing():
    K = KnowledgeGraph(PRIMES)
    t = K.add("Euclid", "person", about="He lived in Alexandria: long ago; nobody knows much.")
    assert isinstance(t, KnowledgeItem) and K.item("euclid") is t and t.source is None
    K.link(t, "found", "infinitely many primes")
    assert K.links(relation="found") == [(t, "found", K["infinitely many primes"])]
    assert K.used_by("infinitely many primes") == []           # only uses and mentions count
    K.unlink("Euclid", "found", "infinitely many primes")
    raises(ValueError, K.unlink, "Euclid", "found", "infinitely many primes")
    K.remove("prime divisor")
    assert names(K.needs("infinitely many primes")) == ["prime number"] and "prime divisor" not in K
    assert KnowledgeGraph(K.text()).text() == K.text()
    raises(ValueError, K.item, t.name + "x")
    raises(TypeError, KnowledgeItem)


def test_names():
    K = KnowledgeGraph()
    a, b = K.add("order", topic="groups"), K.add("order", topic="sets")
    raises(ValueError, K.item, "order")
    assert K["order in sets"] is b and K["groups", "order"] is a and K.item("order", "sets") is b
    raises(ValueError, K.add, "order", topic="sets")
    raises(ValueError, K.add, "order in sets")                 # it couldn't be told apart
    for wrong in ("", " a", "a;b", "a\nb"):
        raises(ValueError, K.add, wrong)
    raises(TypeError, K.add, 5)
    raises(ValueError, K.add, "new", uses="nothing")
    assert "new" not in K                                      # nothing was added


def test_topics():
    K = KnowledgeGraph()
    top = K.add("groups", "theory")
    x = K.add("associative", "axiom", topic="groups")
    assert K.links(x) == [(x, "in", top)] == K.links(b=top) and K.links(relation="in") == [(x, "in", top)]
    raises(ValueError, K.link, x, "in", top)


def test_mistakes_in_text():
    for text, line in [("theorem", 1), ("    uses: a", 1), ("theorem: a\n    uses: b", 2), ("theorem: a\ntheorem: a", 2), ("theorem: a\n    uses: a", 2),
                       ("theorem: a\n    nothing here", 2)]:
        try:
            KnowledgeGraph(text)
        except ValueError as error:
            assert f"line {line}" in str(error), error
        else:
            raise AssertionError(text)


def test_ask():
    K = KnowledgeGraph(PRIMES)
    assert [a["x"].name for a in K.ask(("?x", "mentions", "prime number"))] == ["prime divisor", "prime number theorem"]
    assert K.ask(("infinitely many primes", "?r", "prime number theorem")) == [{"r": "is older than"}]
    assert K.ask(("prime divisor", "mentions", "prime number")) == [{}] and K.ask(("prime number", "uses", "prime divisor")) == []
    assert [a["k"] for a in K.ask(("prime number", "kind", "?k"))] == ["definition"]
    assert {a["x"].name for a in K.ask(("?x", "needs", "prime number"), ("?x", "topic", "numbers"))} == {"infinitely many primes"}
    assert K.ask(("?x", "uses", "?x")) == []
    raises(ValueError, K.ask, "?x")
    raises(ValueError, K.ask, ("?x", "uses"))


def test_ways():
    K = KnowledgeGraph(PRIMES)
    assert K.path("prime divisor", "prime divisor") == []
    way = K.path("prime divisor", "prime number theorem", relations=["uses", "is older than"])
    assert [(a.name, r, b.name) for a, r, b in way] == [("infinitely many primes", "uses", "prime divisor"),
                                                        ("infinitely many primes", "is older than", "prime number theorem")]
    assert K.path("prime divisor", "prime number", relations=["is older than"]) is None
    assert K.most_needed(count=1) == [(K["prime number"], 3)]
    assert K["prime divisor"] in K.related("infinitely many primes")


def test_circles_and_drawings():
    K = KnowledgeGraph(PRIMES)
    G = K.graph("infinitely many primes")
    assert G.vertices[0] == "prime number" and G.predecessors("infinitely many primes") == {"prime number", "prime divisor"}
    assert len(K.graph()) == 4
    K.link("prime number", "uses", "prime divisor")
    assert names(K.circles()[0]) == ["prime divisor", "prime number"]
    assert len(K.graph()) == 4 and set(names(K.needs("prime number"))) == {"prime divisor"}


def test_methods():
    method_examples(KnowledgeGraph, KnowledgeItem)


if __name__ == "__main__":
    run(globals())
