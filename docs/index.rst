ashmath
=======

Arbitrary-precision math in pure Python, with no dependencies.

.. code-block:: python

   >>> from ashmath import *
   >>> derivative(lambda x: x**2 * sin(x))
   lambda x: x**2*cos(x) + 2*x*sin(x)
   >>> integral(0, pi(), sin)
   Num('2')
   >>> factorint(360)
   {2: 3, 3: 2, 5: 1}

:doc:`Getting started <getting_started>`
   Install ashmath and take a first tour.

:doc:`Reference <reference/index>`
   Every function, class and constant, by subject.

:doc:`What's new <whats_new>`
   The changes in each version.

.. toctree::
   :hidden:

   getting_started
   reference/index
   whats_new
