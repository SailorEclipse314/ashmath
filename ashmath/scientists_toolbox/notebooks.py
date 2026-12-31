"""Results as formulas in a notebook."""

import sys

from ..constants.physical import PhysicalConstant
from ..core.expressions import _Formula
from ..core.matrix import Matrix
from ..core.vector import Vector
from ..error_propagation.measurement import Measurement
from ..physics.quantities import Quantity
from .latex import to_latex

__all__ = ["notebook_math"]

_SHOWN = (_Formula, Matrix, Vector, Quantity, Measurement, PhysicalConstant)


def _written(x):
    try:
        return f"$\\displaystyle {to_latex(x)}$"
    except (TypeError, ValueError):
        return None                              # then the notebook shows the usual text


def notebook_math(on=True):
    """Show formulas, matrices and numbers with units as mathematics in a notebook.

    Parameters
    ----------
    on : bool
        False switches it off again.

    Returns
    -------
    bool
        True if this runs in a notebook. Anywhere else it does nothing and gives False.

    See Also
    --------
    to_latex : What is shown.

    Notes
    -----
    It works in Jupyter, VS Code, Colab and everything else that runs IPython. Call it once at the top. It has 6 digits of each number, and
    print(x) still shows all of them.

    Tables and plots show up in notebooks by themselves when they are the last line of a cell. A plot can be moved and turned there, but gets no finer
    when you zoom in. p.show() still opens it in the browser with everything it can do.

    Examples
    --------
    >>> notebook_math()                          # not in a notebook here
    False
    """
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython else None
    if shell is None:
        return False
    formatter = shell.display_formatter.formatters["text/latex"]
    for kind in _SHOWN:
        if on:
            formatter.for_type(kind, _written)
        elif kind in formatter.type_printers:
            formatter.pop(kind)
    return True
