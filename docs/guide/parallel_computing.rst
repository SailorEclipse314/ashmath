Several cores and graphics cards
================================

.. currentmodule:: ashmath

Most computers have several cores in their processor, and many have a graphics card, which does thousands of small things at once. This page is about using them. There are
two ways, and which one is right depends on how many digits you need:

- **All digits**: `parallel_map` and `parallel_sum` run your own functions on every core of the processor.
- **15 digits**: a `FloatArray` holds millions of ordinary floats, on the processor or on a graphics card.

Graphics cards can't calculate with more than 15 digits, so ``Num.precision`` has nothing to do with them.

What uses all cores by itself
-----------------------------

Large matrices, primes, the zeros of zeta, plots and simulations already run on all cores, if the C++ core is built. You don't have to do anything. `use_cores` leaves some
cores for other programs:

>>> with use_cores(2):
...     factorint(2**67 - 1)
{193707721: 1, 761838257287: 1}

Without ``with``, it stays that way until you call ``use_cores()``. The answers never depend on the number of cores.

Any function on all cores
-------------------------

`parallel_map` gives the list of f(x) for every x in a list, like Python's own ``map``:

>>> def steps(n):
...     "How long it takes to get to 1 by halving even numbers, and 3*n + 1 for odd ones."
...     count = 0
...     while n != 1:
...         n, count = n//2 if n % 2 == 0 else 3*n + 1, count + 1
...     return count
>>> lengths = parallel_map(steps, range(1, 10000))
>>> max(lengths), lengths.index(max(lengths)) + 1
(261, 6171)

`parallel_sum` adds up f(k) for whole numbers k:

>>> parallel_sum(lambda k: sin(k)/k, 1, 100000)
1.0708056521234340768239017130553784342246587974901

You don't need to know how they do it, but it explains what is fast:

- If the inputs are Nums and the function is a formula, such as ``lambda x: exp(sin(x))``, it runs in ashmath's C++ core. That is fastest.
- Any other function goes to other Python processes. They take a few seconds to start, so they only do when it is worth it. After that they wait for the next call.

On a computer with 4 cores, both were about 3.4 times as fast as with one core.

A long list of floats
---------------------

A `FloatArray` works on all its numbers at once:

>>> t = FloatArray.spread(0, 1, 1000001)
>>> t
FloatArray([0, 0.000001, 0.000002, ..., 1], 1000001 numbers)
>>> y = t.apply(lambda t: exp(-t*t))
>>> y.sum()/1000000, y.min(), y.max()
(0.746824816752086, 0.367879441171442, 1)

`FloatArray.apply` reads your function once and turns it into a formula, so an ``if`` doesn't work in it. `sign` can often do the same: ``(1 + sign(x - y))/2`` is 1 where
x > y and 0 where x < y. Here it counts the darts that land in a circle, to find pi:

>>> x, y = FloatArray.random(1000000, seed=1), FloatArray.random(1000000, seed=2)
>>> inside = x.apply(lambda x, y: (1 + sign(1 - x*x - y*y))/2, y)
>>> round(4*inside.mean(), 2)
3.14

Where a function has no real value, there is NaN in the array:

>>> FloatArray([-1, 0, 1]).apply(sqrt)
FloatArray([nan, 0, 1])

On a graphics card
------------------

`compute_devices` shows what there is. The processor is always first::

    for device in compute_devices():
        print(device.kind, device.name, device.digits)

`use_device` chooses the card for everything that follows, or for a ``with`` block. The rest stays the same::

    use_device("gpu")
    t = FloatArray.spread(0, 1, 10000001)
    t.apply(lambda t: exp(-t*t)).sum()/10000000

It also sends the products of large matrices with ``fast=True`` to the card::

    A = Matrix(rows, fast=True)
    A @ A

Nothing has to be installed. ashmath uses OpenCL, which is a part of the usual drivers from NVIDIA, AMD and Intel, and of macOS. If your card isn't in the list, install the
newest driver from its maker.

**7 digits.** Cards for games are often many times faster with 7 digits than with 15, and some can't do 15 at all. If 7 are enough, say so::

    use_device("gpu", single=True)

ashmath never does that without being asked. Matrices always keep 15 digits, so a card that can't do that leaves them to the processor.

How much faster it can get, who should do what, and how equations are split into parts is in :doc:`parallel and distributed mathematics <distributed_mathematics>`, with
`parallel_reduce`, `parallel_scan` and `parallel_monte_carlo` for your own work.

What to watch out for
---------------------

- Sending numbers to a card and back is slow. Make them there, with `FloatArray.spread` or `FloatArray.random`, and take only sums back. For fewer than about a hundred
  thousand numbers the processor is usually faster.
- One long formula in `FloatArray.apply` is faster than many small steps with ``+`` and ``*``. The first time takes longer, because the card's driver has to compile it.
- A card can differ from the processor in the last digit or two.
- zeta and some other special functions don't work on a card. Then a ValueError says so.
- The other processes of `parallel_map` get copies of your variables, so a function can't change them there. A class that the function uses must be in a file that can be
  imported. If something can't be sent, a warning says why, and the work is done on one core.
- Solving, determinants and eigenvalues of fast matrices always run on the processor.
