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
