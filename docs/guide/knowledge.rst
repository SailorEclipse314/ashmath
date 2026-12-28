What is known, as a graph
=========================

.. currentmodule:: ashmath

ashmath knows theorems, definitions, equations of physics and more than a thousand functions. `knowledge_graph` has all of them in one place, with links that say
how they hang together. You can search it, ask what something depends on, and make graphs of your own.

Searching
---------

search looks for words in the names, the formulas and in what things say in words. The best ones come first:

>>> K = knowledge_graph()
>>> K.search("fixed point")
[<function fixed_point in functional_analysis>, <function follow_fixed_points in dynamical_systems>, <theorem Banach fixed point in functional analysis>, <theorem Schauder fixed point in functional analysis>, <class FixedPoint in dynamical_systems>, <class FixedPointBranch in dynamical_systems>, <class Bifurcation in dynamical_systems>, <theorem knaster and tarski in complete orders>]
>>> K.search("speed of sound", kind="equation", count=2)
[<equation speed_of_sound_in_air in sound>, <equation speed_of_sound_in_an_ideal_gas in sound>]

A formula of logic finds the same one with any names of variables:

>>> K.search("forall a, b: inv(a*b) = inv(b)*inv(a)")
[<theorem socks and shoes in groups>]

With square brackets you get one thing by its name, and print shows what is known about it. ``source`` is the thing itself, such as an equation that you can use:

>>> print(K["Lax-Milgram"])
Lax-Milgram (theorem in functional analysis)
A bounded and coercive form a on a Hilbert space gives each bounded functional f exactly one solution u.
    a(u, v) = f(v) for all v,  |u| <= |f| / c
uses: Riesz representation
goes with: lax_milgram
>>> K["kinetic_energy"].source(m="2 kg", v="3 m/s")
Quantity('9 J')

If more than one thing has the name, say which one you mean: ``K["prime in numbers"]`` or ``K["numbers", "prime"]``.

What depends on what
--------------------

needs gives everything that a thing rests on, also through others. Each one comes after all that it needs itself, so this is an order to learn them in:

>>> [x.name for x in K.needs("Wiener lemma")]
['Neumann series', 'Hahn-Banach', 'spectrum not empty', 'Gelfand-Mazur', 'Gelfand representation']

needed_by is the other direction. This is what would be lost without Baire's theorem:

>>> [x.name for x in K.needed_by("Baire category")][:4]
['uniform boundedness', 'open mapping', 'spectral radius formula', 'bounded inverse']

And these are needed the most:

>>> K.most_needed("theorem", "functional analysis", count=3)
[(<theorem Hahn-Banach in functional analysis>, 16), (<theorem Baire category in functional analysis>, 10), (<theorem Stone-Weierstrass in functional analysis>, 7)]

path finds how two things are connected, and related what is close to one:

>>> for a, relation, b in K.path("ohms_law", "kinetic_energy"):
...     print(a.name, relation, b.name)
ohms_law mentions voltage
acceleration_through_a_voltage mentions voltage
acceleration_through_a_voltage mentions mass
kinetic_energy mentions mass

``Plot().draw(K.graph("spectral theorem"))`` draws something with all that it needs. The :doc:`gallery <../gallery>` has the picture.

Asking with patterns
--------------------

`KnowledgeGraph.ask` finds everything that fits some short sentences. A name that starts with a question mark can be anything, but it must be the same in all of
them. Which theorems use Baire's theorem, and what is there for them in ashmath?

>>> for answer in K.ask(("?theorem", "uses", "Baire category"), ("?theorem", "goes with", "?function")):
...     print(answer["theorem"].name, "|", answer["function"].name)
uniform boundedness | operator_norm
open mapping | operator_norm

Your own
--------

A graph can be written as text. Each thing starts with its kind and its name, and what is known about it is below that:

>>> G = KnowledgeGraph('''
... definition: triangle
... definition: right angle
... theorem: angles of a triangle
...     about: The angles of a triangle add up to 180 degrees.
...     mentions: triangle
... theorem: Pythagoras
...     formula: a**2 + b**2 = c**2
...     mentions: triangle; right angle
... theorem: law of cosines
...     formula: c**2 = a**2 + b**2 - 2*a*b*cos(C)
...     mentions: triangle
...     uses: Pythagoras
... ''')
>>> G.add("Heron", "theorem", about="The area of a triangle from its sides.", mentions="triangle", uses="law of cosines")
<theorem Heron>
>>> G.link("law of cosines", "is more general than", "Pythagoras")
>>> [x.name for x in G.needs("Heron")]
['triangle', 'right angle', 'Pythagoras', 'law of cosines']
>>> print(G["law of cosines"])
law of cosines (theorem)
    c**2 = a**2 + b**2 - 2*a*b*cos(C)
mentions: triangle
uses: Pythagoras
is more general than: Pythagoras
used by: Heron

``G.save("triangles.txt")`` writes it to a file, and ``KnowledgeGraph.load("triangles.txt")`` reads it. You can also add to ``knowledge_graph()``.

.. note::

   Only what comes from :doc:`formal_mathematics` has proofs that are checked. For those theorems the links come from the proofs. For the theorems of analysis they say what a
   usual proof uses, so there can be other ways. A link that you add is just what you say.

The next page, :doc:`conjectures`, is about what isn't known yet.
