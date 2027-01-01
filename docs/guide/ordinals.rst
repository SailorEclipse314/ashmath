Ordinals and cardinals
======================

.. currentmodule:: ashmath

After all whole numbers comes omega, then omega + 1, and so on. These are the ordinals, which count positions. Cardinals count how
many things there are. For infinite sets that isn't the same.

Arithmetic
----------

>>> w = omega
>>> 1 + w, w + 1, 2 * w, w * 2
(Ordinal('w'), Ordinal('w + 1'), Ordinal('w'), Ordinal('w*2'))
>>> (w + 1)**2, 2**w
(Ordinal('w^2 + w + 1'), Ordinal('w'))

The order matters: one thing in front of an endless row changes nothing, but one after it does. ``a - b`` is what comes after b, and
divmod divides with a remainder:

>>> (w**2 + w*3) - w**2, divmod(w**2 + w*3 + 5, w + 1)
(Ordinal('w*3'), (Ordinal('w + 3'), Ordinal('4')))
>>> (w + 1).natural_sum(w), w.natural_product(w + 1)          # here the order doesn't matter
(Ordinal('w*2 + 1'), Ordinal('w^2 + w'))

log and in_base work for any base of 2 or more. ``a.log(b)`` is the largest c with ``b**c <= a``:

>>> Ordinal("w^5 + w").log(), (w**w).log(2), Ordinal("w^3 + w*2 + 5").in_base(w + 1)
(Ordinal('5'), Ordinal('w^2'), [(Ordinal('2'), Ordinal('w')), (Ordinal('1'), Ordinal('2')), (Ordinal('0'), Ordinal('4'))])

So w^3 + w*2 + 5 is ``(w + 1)**2 * w + (w + 1) * 2 + 4``. `Surreal` numbers have all ordinals too, and there you can also subtract and divide
in any order. See :doc:`surreal_numbers`.

A limit has no ordinal right below it. step gives a sequence that goes up to it, and steps the first few of it:

>>> (w**2).is_limit(), [str((w**2).step(n)) for n in range(4)], (w**2).cofinality()
(True, ['0', 'w', 'w*2', 'w*3'], Ordinal('w'))

Epsilon numbers and beyond
--------------------------

epsilon_0 is the first ordinal with ``w**x == x``. `veblen` gives all of these, and much larger ordinals:

>>> e0 = veblen(1, 0)
>>> w**e0 == e0, e0 == Ordinal("e_0"), [str(e0.step(n)) for n in range(5)]
(True, True, ['0', '1', 'w', 'w^w', 'w^(w^w)'])
>>> e0 < veblen(1, 1) < veblen(2, 0) < veblen(1, 0, 0)        # the last one is Gamma_0
True

Text can have them as well:

>>> Ordinal("veblen(w, 0)").steps(4)
[Ordinal('1'), Ordinal('e_0'), Ordinal('phi(2, 0)'), Ordinal('phi(3, 0)')]
>>> Ordinal("epsilon_0^2 + w"), Ordinal("zeta_0") == veblen(2, 0)
(Ordinal('w^(e_0*2) + w'), True)

You can use all of them as levels of `fast_growing`. There are also `hardy` and `slow_growing`:

>>> fast_growing(e0, 4) > graham_number()
True
>>> hardy(w**2, 3), slow_growing(w**2 + 5, 10)
(24, 105)

Everything here is below the small Veblen ordinal, so all of these ordinals are countable.

Goodstein's sequences
---------------------

Write a number in base 2, the exponents too. Then make every 2 a 3 and take 1 away, then every 3 a 4, and so on. The numbers
get huge, but in the end they always get to 0:

>>> goodstein_sequence(3)
[3, 3, 3, 2, 1, 0]
>>> goodstein_sequence(4, 6)
[4, 26, 41, 60, 83, 109]

With omega in the place of the base, you see why. These ordinals only go down:

>>> [str(a) for a in goodstein_sequence(4, 4, ordinals=True)]
['w^w', 'w^2*2 + w*2 + 2', 'w^2*2 + w*2 + 1', 'w^2*2 + w*2']
>>> LargeNumber("2^402653212") < goodstein_end(4) < LargeNumber("2^402653213")
True

goodstein_end(n) is the first base that isn't needed anymore, here ``3 * 2**402653211``.

The game against the `Hydra` ends for the same reason, whichever heads you cut. ``Plot().draw(Hydra("((()))").play())`` shows a whole
game next to each other, as in the :doc:`gallery <../gallery>`.

>>> h = Hydra("((()()))")
>>> h.ordinal(), h.cut(copies=2), h.cut(copies=2).ordinal()
(Ordinal('w^2'), Hydra('((())(())(()))'), Ordinal('w*3'))

How many?
---------

>>> N, R = Cardinal("aleph_0"), Cardinal("c")                 # whole numbers and real numbers
>>> N + 1 == N * N == N, 2**N == R, N < R
(True, True, True)

Is there something between the two? The axioms of set theory don't say. So compare says what is known, and ``<`` raises a ValueError if
that isn't enough:

>>> R.compare(Cardinal.aleph(1)), R.compare(Cardinal.aleph(2))
('>=', '?')
>>> R.with_gch()                                              # with the continuum hypothesis
Cardinal('aleph_1')
>>> Cardinal.aleph("w").cofinality(), Cardinal.aleph(1).is_regular()
(Cardinal('aleph_0'), True)
