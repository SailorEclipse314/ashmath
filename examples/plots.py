"""A few plots, one after the other. Close the page to see the next one.

Run: python examples/plots.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ashmath import *

# Several functions, with a slider.
p = Plot(title="Waves", x=(-8, 8))
a = p.slider("a", 2, low=0, high=6)
p.function(lambda x: sin(a*x), width=3)
p.function(tan, dash="dashed")
p.function(floor, x=(-3, 3), label="floor(x)")
p.points([-2, 0, 2], [4, 0, 4], shape="cross", size=12, label="data")
p.show()

# A curve that changes with two sliders.
p = Plot(title="Lissajous", theme="dark")
m, n = p.slider("m", 3, low=1, high=9, step=1), p.slider("n", 2, low=1, high=9, step=1)
p.parametric(lambda t: [cos(m*t), sin(n*t)])
p.show()

# A surface and a helix.
p = Plot(dimensions=3, title="A surface and a helix")
h = p.slider("h", 1, low=0, high=3)
p.function(lambda x, y: h*sin(x)*cos(y), colors="plasma", opacity=0.8)
p.parametric(lambda t: [3*cos(t), 3*sin(t), t/8], t=(-12, 12), width=4)
p.show()

# A torus.
p = Plot(dimensions=3, title="A torus")
r = p.slider("r", 1, low=0.1, high=3)
p.parametric(lambda u, v: [(3 + r*cos(v))*cos(u), (3 + r*cos(v))*sin(u), r*sin(v)])
p.show()

# A heat map with a curve and its contours.
p = Plot(title="Heat map, contours and an equation")
r = p.slider("r", 3, low=0.5, high=8)
wave = lambda x, y: sin(x)*cos(y)
p.heatmap(wave)
p.contours(wave, levels=[-0.5, 0, 0.5], color="black", width=1)
p.implicit(lambda x, y: x**2 + y**2 - r**2, label="a circle", color="white", width=4)
p.show()

# Functions that jump.
p = Plot(title="Jumps", x=(-3, 20), y=(-3, 9))
p.function(primepi)
p.function(piecewise((lambda x: x**2, (None, 0)), (sin, (0, pi())), otherwise=1), label="three pieces")
p.show()

# Roots, highest and lowest points and crossings. The legend says that they are proven.
p = Plot(title="Key points")
a = p.slider("a", 1, low=0, high=3)
p.key_points(p.function(lambda x: sin(a*x)), p.function(lambda x: x/3))
p.text("click anywhere", 2, 2, dot=False)


@p.on("click")
def mark(x, y):
    p.points([x], [y])


p.show()

# Drag the points. The tangent, the polynomial and the disk follow.
p = Plot(title="Points to drag", x=(-7, 7), y=(-3, 3), x_ticks="pi")
A, B = p.point("A", 1, on=sin), p.point("B", (3, -2))
p.function(sin)
p.tangent(sin, A)
p.taylor(sin, A, degree=4, dash="dashed")
p.region(lambda x, y: (x - B.x)**2 + (y - B.y)**2 < 1)
p.riemann(sin, x=(-6, -3), n=12)
p.show()

# A log scale: exp(x) becomes a straight line.
p = Plot(title="A log axis", x=(-5, 5), y=(-3, 3))
p.scale(y=log)
p.function(exp)
p.function(lambda x: x**2 + 1)
p.show()

# Surfaces from equations, and a cloud.
p = Plot(dimensions=3, title="Where x^2 + y^2 - z^2 has these values")
p.contours(lambda x, y, z: x**2 + y**2 - z**2, levels=[-2, 1, 6])
p.show()

p = Plot(dimensions=3, title="A cloud")
d = p.slider("d", 3, low=0, high=5)
p.heatmap(lambda x, y, z: exp(-(x**2 + y**2 + z**2)/4) + exp(-(x - d)**2 - y**2 - (z - 2)**2),
          show="cloud", colors="plasma")
p.show()

# The Lorenz attractor, with its three numbers as sliders. Press Play to see one change.
p = Plot(dimensions=3, title="The Lorenz attractor")
s, r, b = p.slider("s", 10, 0, 30), p.slider("r", 28, 0, 60), p.slider("b", Num(8)/3, 0, 6)
p.trajectory(lambda x, y, z: [s*(y - x), x*(r - z) - y, x*y - b*z], (1, 1, 1), width=1.5, label="Lorenz")
p.show()

# The attractor and a slice through it, beside each other with the same slider.
p = Plot(dimensions=3, title="An attractor")
r = p.slider("r", 28, 0, 60)
lorenz = lambda x, y, z: [10*(y - x), x*(r - z) - y, x*y - 8*z/3]
p.trajectory(lorenz, (1, 1, 1), width=1)
q = p.beside(title="Where it goes up through z = 27")
q.section(lorenz, (1, 1, 1), z=27)
p.show()

# A pendulum: flow lines, and where it can stand still. Then the way into chaos.
p = Plot(title="A pendulum", x=(-7, 7), y=(-4, 4), x_ticks="pi")
f = p.slider("f", 0.2, low=0, high=2)
pendulum = lambda x, y: [y, -sin(x) - f*y]
p.flow(pendulum)
p.resting_points(pendulum)
p.show()

p = Plot(title="From order to chaos", x_label="r")
p.bifurcation(lambda r, x: r*x*(1 - x), r=(2.5, 4))
p.show()

# Drag c over the Mandelbrot set to see its Julia sets.
p = Plot(title="Drag c")
m = p.mandelbrot()
c = p.point("c", (-0.8, 0.156))
m.orbit(c)
q = p.beside(title="Its Julia set")
q.julia(c)
p.show()

# Which root Newton's method finds from each place, and a fractal of your own.
p = Plot(title="Newton's method")
r = p.slider("r", 1, low=0.2, high=1.9)
p.newton(lambda z: z**3 - 1, relax=r)
p.show()

p = Plot(title="A fractal of the sine", x=(-5, 5), y=(-3, 3))
a = p.slider("a", 0.3, low=0, high=1)
p.fractal(lambda z: (1 + a*I)*sin(z), stop=lambda z: abs(imag(z)) > 50, colors="ice")
p.show()

# A shape made of three smaller copies of itself. Drag A, and all the copies follow.
p = Plot(title="Drag A")
A = p.point("A", (0.3, 0.9))
p.copies([lambda x, y: [x/2, y/2], lambda x, y: [x/2 + 1/2, y/2], lambda x, y: [(x + A.x)/2, (y + A.y)/2]], colors="copies")
p.show()

# Rabbits and foxes against time, and against each other.
p = Plot(title="Predator and prey")
c = p.slider("c", 1, 0.2, 3)
hunt = lambda t, x, y: [x - x*y/2, c*(x*y/3 - y)]
rabbits, foxes = p.solution(hunt, (0, 5, 1), t=(0, 30))
rabbits.style(label="rabbits")
foxes.style(label="foxes")
p.show()

p = Plot(title="Double-click to start a path", x=(-1, 12), y=(-1, 6), x_label="rabbits", y_label="foxes")
p.field(lambda x, y: [x - x*y/2, x*y/3 - y], x=(0, 12), y=(0, 6)).add(5, 1)
p.show()

# A slope field with solutions.
p = Plot(title="y' = x - y")
p.slopes(lambda x, y: x - y)
p.solution(lambda x, y: x - y, [(0, y) for y in range(-3, 4)], label="solutions")
p.show()

# A vector field in space.
p = Plot(dimensions=3, title="A field in space")
p.field(lambda x, y, z: [-y, x, sin(z)])
p.show()

# Polar curves, and a field that turns around the origin.
p = Plot(title="Polar")
n = p.slider("n", 4, low=1, high=9, step=1)
p.polar(lambda theta: 2*cos(n*theta))
p.implicit(lambda r, theta: r - 2, coordinates="polar", dash="dashed")
p.field(lambda r, theta: [0, 1/r], coordinates="polar")
p.show()

# Surfaces in cylindrical and spherical coordinates, and a coil.
p = Plot(dimensions=3, title="A vase")
p.cylindrical(lambda theta, z: 2 + sin(z), opacity=0.6)
p.parametric(lambda t: [3.5, t, t/3], t=(-15, 15), coordinates="cylindrical")
p.show()

p = Plot(dimensions=3, title="A star")
m = p.slider("m", 5, low=0, high=12, step=1)
p.spherical(lambda theta, phi: 1 + sin(m*phi)*sin(theta)**5/3)
p.show()

# Complex functions: in the plane, as a landscape and on a ball. Try the choices under Style.
p = Plot(title="Three zeros and two poles")
p.domain_coloring(lambda z: (z**2 - 1)*(z - 2 - I)**2/(z**2 + 2 + 2*I), coloring="tiles")
p.show()

p = Plot(dimensions=3, title="The gamma function", x=(-4, 4), y=(-3, 3), z=(0, 6))
p.domain_coloring(gamma)
p.show()

p = Plot(dimensions=3, title="The Riemann sphere")
p.domain_coloring(lambda z: z**3 - 1, surface="sphere")
p.show()

# What z**2 does to a square grid, and a complex curve.
p = Plot(title="z^2")
p.grid_lines(lambda z: z**2, x=(0, 2), y=(0, 2))
p.parametric(lambda t: exp(I*t) + exp(-3*I*t)/2)
p.show()

# A histogram with a distribution on top, whose chance from 85 to 115 is in the legend.
data = normal_sample(500, 100, 15)
p = Plot(title="A sample")
p.histogram(data, density=True)
p.distribution("normal", mean(data), standard_deviation(data), area=(85, 115))
p.show()

# Points with error bars, and two fits.
xs, ys = [0, 1, 2, 3, 4], [2.1, 2.8, 5.2, 6.9, 11.5]
p = Plot(title="Fits")
p.points(xs, ys, error=0.5)
p.fit(xs, ys, 1, dash="dashed")
p.fit(xs, ys, lambda x, a, b: a*exp(b*x), start=[1, 1])
p.show()

# Two variables that go up together.
p = Plot(dimensions=3, title="Two variables")
r = p.slider("r", 0.7, low=-0.95, high=0.95)
p.distribution("normal", 0, 1, correlation=r)
p.show()

# Partial differential equations: heat in a bar, over time, and a wave. Press Play.
p = Plot(title="Heat in a bar")
k = p.slider("k", 1, low=0.1, high=3)
p.pde(lambda t, x, u, D: k*D("x", "x"), (0, 1), {"all": 0}, lambda x: sin(pi()*x), t=(0, 0.3))
p.show()

p = Plot(dimensions=3, title="A wave")
p.pde(lambda t, x, y, u, D: D("x", "x") + D("y", "y"), [(0, 1), (0, 1)], {"all": 0},
      [lambda x, y: exp(-80*((x - 0.35)**2 + (y - 0.5)**2)), 0], t=(0, 2))
p.show()
