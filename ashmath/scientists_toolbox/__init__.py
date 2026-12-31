"""What a scientist needs around the mathematics: fits with full error reports, the design of experiments, LaTeX and notebooks."""

from .fit_reports import compare_fits, fit_report, FitReport
from .designs import (
    block_design, box_behnken_design, central_composite_design, design_aliases, factorial_design, fractional_design, latin_hypercube_design,
    latin_square_design, optimal_design, plackett_burman_design)
from .effects import factor_effects, response_surface, ResponseSurface
from .planning import power_of_test, sample_size
from .latex import to_latex
from .notebooks import notebook_math

__all__ = ["fit_report", "FitReport", "compare_fits", "factorial_design", "fractional_design", "design_aliases", "plackett_burman_design", "central_composite_design",
           "box_behnken_design", "latin_square_design", "block_design", "latin_hypercube_design", "optimal_design", "factor_effects", "response_surface", "ResponseSurface",
           "sample_size", "power_of_test", "to_latex", "notebook_math"]
