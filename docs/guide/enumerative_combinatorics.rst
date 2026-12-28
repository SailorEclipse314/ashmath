Enumerative combinatorics
=========================

.. currentmodule:: ashmath

How many are there? This page is about counting things that are built from smaller ones, things that are the same up to symmetry, paths on a grid, permutations and
tilings. Recurrences, generating functions and inclusion and exclusion are on the page about :doc:`discrete mathematics <discrete_mathematics>`, and factorials,
binomials and partitions on the one about :doc:`number theory <number_theory>`.

Things made of smaller things
-----------------------------

A `CombinatorialClass` says how something is built. It begins with an atom, a thing of size 1. ``A + B`` means one or the other, and ``A * B`` a pair. This is a binary
tree: nothing at all, or a node with a tree on the left and one on the right.

>>> Z = CombinatorialClass()
>>> trees = CombinatorialClass.recursive(lambda T: CombinatorialClass.empty() + Z * T * T)
>>> trees.counts(10)
[1, 1, 2, 5, 14, 42, 132, 429, 1430, 4862]
>>> trees.count(100) == catalan(100)
True

``list`` has the things themselves, and ``random`` draws one of a size, where all have the same chance:

>>> trees.list(2)
[('o', (), ('o', (), ())), ('o', ('o', (), ()), ())]
>>> words = (CombinatorialClass("a") + CombinatorialClass("b")).sequences()
>>> "".join(words.random(12, seed=1))
'aabbaabbabaa'

There are ``sequences``, ``cycles``, ``multisets`` and ``subsets`` of a class, and all of them can have limits. Chemists can count with that, too. Alcohols with n
carbon atoms are trees where each atom has up to three others behind it, in no order:

>>> CombinatorialClass.recursive(lambda T: Z * T.multisets(at_most=3)).counts(11)
[0, 1, 1, 2, 4, 8, 17, 39, 89, 211, 507]

Atoms with names
----------------

With ``labelled=True`` the atoms of a thing have the numbers 1, ..., n, like people. Then there are ``sets`` instead of multisets and subsets. A permutation is a set of
cycles, and if each cycle has at least 2 numbers, nothing stays where it is:

>>> person = CombinatorialClass(labelled=True)
>>> person.cycles(at_least=2).sets().counts(8)
[1, 0, 1, 2, 9, 44, 265, 1854]

Trees with names, where one vertex is the root. There are n**(n - 1) of them:

>>> rooted = CombinatorialClass.recursive(lambda T: person * T.sets(), labelled=True)
>>> rooted.counts(7)
[0, 1, 2, 9, 64, 625, 7776]
>>> rooted.list(2)
[(1, ((2, ()),)), (2, ((1, ()),))]

``generating_function`` gives a `PowerSeries`. With names each count is divided by n!:

>>> person.sets(at_least=1).sets().generating_function()
1 + x + x**2 + 5*x**3/6 + 5*x**4/8 + 13*x**5/30 + ...

If you want a formula, give the counts to `conjecture_formula`.

The same up to symmetry
-----------------------

How many ways are there to color the corners of a cube with two colors, if you can turn it? A group of permutations knows its cycles, and that is enough (Burnside's
lemma and Pólya's theorem). ``count_colorings`` counts them, and `pattern_inventory` says how often each color is used:

>>> cube = PermutationGroup(Permutation((1, 2, 3, 4), (5, 6, 7, 8)), Permutation((1, 2, 6, 5), (4, 3, 7, 8)))
>>> cube.order(), cube.count_colorings(2)
(24, 23)
>>> pattern_inventory(cube, ["b", "w"])
b**8 + b**7*w + 3*b**6*w**2 + 3*b**5*w**3 + 7*b**4*w**4 + 3*b**3*w**5 + 3*b**2*w**6 + b*w**7 + w**8

`cycle_index_polynomial` is the polynomial behind that, and `colorings_up_to_symmetry` lists one coloring of each kind. For beads around a circle there are quicker ways:

>>> count_necklaces(6, 2), count_necklaces(6, 2, flips=True)
(14, 13)
>>> ["".join(w) for w in necklaces(6, "ox", primitive=True)]
['ooooox', 'ooooxx', 'oooxox', 'oooxxx', 'ooxoxx', 'ooxxox', 'ooxxxx', 'oxoxxx', 'oxxxxx']

`count_graphs` does it for graphs whose vertices have no names:

>>> [count_graphs(n) for n in range(10)]
[1, 1, 2, 4, 11, 34, 156, 1044, 12346, 274668]

Paths
-----

`count_paths` counts ways from one point to another. You choose the steps, and where a path may go:

>>> count_paths((8, 8))
12870
>>> count_paths((8, 8), allowed=lambda x, y: y <= x)
1430
>>> count_paths((8, 8), steps=[(1, 0), (0, 1), (1, 1)]) == delannoy(8, 8)
True

If some steps can lead back, say how many there should be. `lattice_paths` lists the paths. `ballot_number`, `narayana`, `motzkin`, `schroeder` and `delannoy` are
formulas for famous cases.

`nonintersecting_paths` counts several paths at once that have no point in common. Piles of boxes in a corner are such paths, seen from the front:

>>> nonintersecting_paths([(0, 0), (1, -1), (2, -2)], [(3, 3), (4, 2), (5, 1)])
980
>>> plane_partitions(3, 3, 3)
980

Permutations
------------

`permutation_statistics` has the usual numbers for one permutation, and `statistic_counts` how often each value occurs:

>>> permutation_statistics([2, 4, 1, 3])["inversions"]
3
>>> statistic_counts(4, "inversions")
{0: 1, 1: 3, 2: 5, 3: 6, 4: 5, 5: 3, 6: 1}
>>> statistic_counts(4, "inversions") == statistic_counts(4, "major_index")
True

That these two agree is a theorem of MacMahon. `eulerian_number` counts by descents, and `alternating_permutations` those that go down, up, down, up.

A permutation avoids the pattern 231 if no three of its numbers are in this order: middle, large, small.

>>> avoiding_permutations(3, "231")
[(1, 2, 3), (1, 3, 2), (2, 1, 3), (3, 1, 2), (3, 2, 1)]
>>> [count_avoiding(n, "1234") for n in range(1, 8)]
[1, 2, 6, 23, 103, 513, 2761]

Tilings
-------

>>> domino_tilings(8, 8)
12988816
>>> alternating_sign_matrices(5)
429

`domino_tilings` also takes a list of squares, for a floor of any shape.

What to watch out for
---------------------

- ``count`` is quick up to sizes of a few hundred. ``list`` and ``random`` write the things out, and lists get long very soon.
- A class must not have things of size 0 inside of sequences, sets and so on, as there would be infinitely many of the same size.
- ``subsets().random()`` draws multisets until one has no thing twice. That can take long if almost all of them do.
- `count_avoiding` has a formula only for a single pattern of 3 numbers. For others it makes all the permutations, so stay below about n = 10.
- `domino_tilings` works for any length, but the shorter side can't be much above 16.
