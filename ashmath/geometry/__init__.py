"""Geometry: lines, circles, conics, affine, projective, non-Euclidean and metric geometry, curves, surfaces, differential forms and curved spaces."""

from .curves import Curve
from .surfaces import Surface
from .forms import (
    codifferential, differentials, DifferentialForm, exterior_derivative, hodge_laplacian, hodge_star,
    interior_product, potential, volume_form, wedge)
from .meshes import DiscreteForm, Mesh
from .spaces import flat_space, hyperbolic_space, product_space, sphere
from .euclidean import Circle, Line, Plane, Polygon, Ray, Segment, Sphere, Triangle
from .conics import Conic, Quadric
from .affine import affine_combination, AffineMap, AffineSubspace, barycentric, convex_hull
from .projective import (
    cross_ratio, desargues, harmonic_conjugate, pascal_line, ProjectiveLine, ProjectiveMap, ProjectivePlane,
    ProjectivePoint)
from .geodesics import (
    GeodesicCircle, GeodesicLine, GeodesicMotion, GeodesicPolygon, GeodesicSegment, HyperbolicPlane, SphericalPlane)
from .metric_spaces import (
    comparison_angle, FiniteMetricSpace, gromov_hausdorff_distance, hausdorff_distance, MetricBall,
    minkowski_distance)

__all__ = ["Curve", "Surface",
           "DifferentialForm", "differentials", "wedge", "exterior_derivative", "interior_product",
           "hodge_star", "volume_form", "codifferential", "hodge_laplacian", "potential",
           "Mesh", "DiscreteForm",
           "sphere", "hyperbolic_space", "flat_space", "product_space",
           "Line", "Segment", "Ray", "Circle", "Polygon", "Triangle", "Plane", "Sphere", "Conic", "Quadric",
           "AffineMap", "AffineSubspace", "affine_combination", "barycentric", "convex_hull",
           "ProjectivePoint", "ProjectiveLine", "ProjectiveMap", "ProjectivePlane", "cross_ratio",
           "harmonic_conjugate", "pascal_line", "desargues",
           "HyperbolicPlane", "SphericalPlane", "GeodesicLine", "GeodesicSegment", "GeodesicPolygon",
           "GeodesicCircle", "GeodesicMotion",
           "FiniteMetricSpace", "MetricBall", "minkowski_distance", "hausdorff_distance",
           "gromov_hausdorff_distance", "comparison_angle"]
