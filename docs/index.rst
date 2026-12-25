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
   >>> physics_equation("kinetic energy")(K="9 J", m="2 kg")
   Quantity('3 m/s')

:doc:`Getting started <getting_started>`
   Install ashmath and take a first tour.

:doc:`Guide <guide/index>`
   One page for each subject, with examples and what to watch out for.

:doc:`Gallery <gallery>`
   Pictures of plots, each with its code.

:doc:`Reference <reference/index>`
   Every function, class and constant, by subject.

:doc:`What's new <whats_new>`
   The changes in each version.

.. toctree::
   :hidden:

   getting_started
   guide/index
   gallery
   reference/index
   whats_new
