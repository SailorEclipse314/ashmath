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
