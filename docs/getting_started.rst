Getting started
===============

.. currentmodule:: ashmath

Install
-------

ashmath isn't on PyPI yet, so install it from GitHub. You need Python 3.8 or newer and git:

.. code-block:: console

   pip install git+https://github.com/SailorEclipse314/ashmath

This also builds a C++ core that makes ashmath much faster. Without a C++ compiler it still
installs, as pure Python, but :py:obj:`Plot` and some functions that prove their answers don't
work then.

Numbers
-------

:py:obj:`Num` is a real or complex number with as many digits as you like. Put decimals in
quotes, so that no digits are lost:

.. code-block:: python

   >>> from ashmath import *
   >>> Num("0.1") + Num("0.2")
   Num('0.3')
   >>> sqrt(Num(-4))
   Num('2i')
   >>> Num(1) / 3
   Num('0.33333333333333333333333333333333333333333333333333')

``Num.precision`` is the number of digits, 50 to start with:

.. code-block:: python

   >>> Num.precision = 100
   >>> pi()
   Num('3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117068')
   >>> Num.precision = 50

Formulas
--------

You write a function as ordinary Python, and answers that are functions print as formulas. You
can call them too:

.. code-block:: python

   >>> df = derivative(lambda x: x**2 * sin(x))
   >>> df
   lambda x: x**2*cos(x) + 2*x*sin(x)
   >>> df(0)
   Num('0')
   >>> antiderivative(lambda x: x * exp(x))
   lambda x: exp(x)*(x - 1)
   >>> laplace_transform(sin)
   lambda s: 1/(s**2 + 1)

Numbers as answers
------------------

.. code-block:: python

   >>> integral(-inf, inf, lambda x: exp(-x**2))
   Num('1.77245385090552')
   >>> find_root(lambda x: x**2 - 2, 1)
   Num('1.4142135623730950488016887242096980785696718753769')
   >>> eigenvalues(Matrix([[2, 1], [1, 2]]))
   [Num('1'), Num('3')]

Plots
-----

A :py:obj:`Plot` opens in your browser:

.. code-block:: python

   p = Plot()
   p.function(sin)
   p.show()

Help
----

The :doc:`guide <guide/index>` has a page for each subject. ``help(gamma)`` shows in Python what the
:doc:`reference <reference/index>` shows here.
