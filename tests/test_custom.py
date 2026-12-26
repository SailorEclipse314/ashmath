"""CustomSimulation, against ways that are known exactly, and against the equations of the physics folder."""

import json
import math
import urllib.request
from array import array

from checks import method_examples, raises, run

from ashmath import CustomSimulation, earth_mass, physics_equations, Quantity
from ashmath.physics.formulas import names
from ashmath.physics.unit_table import dimension, si_units, write
from ashmath.plotting.drawing import Drawer
from ashmath.simulations import kernels


def near(ours, right, by=1e-6):
    ours, right = (list(v) if isinstance(v, (list, tuple)) else [v] for v in (ours, right))
    assert len(ours) == len(right)
    for a, b in zip(ours, right):
        if isinstance(a, tuple):
            near(a, b, by)
        else:
            a = float(a._value) if isinstance(a, Quantity) else float(a)
            assert abs(a - b) <= by * max(1, abs(b)), f"{a} is not {b}"


def says(words, *given, **more):
    """It can't be made, and the message has these words."""
    try:
        CustomSimulation(*given, **more)
    except (ValueError, TypeError) as problem:
        assert words in str(problem), problem
    else:
        raise AssertionError(f"no error with {words}")


def test_examples_of_methods():
    method_examples(CustomSimulation)


def test_a_spring():
    start = {"x": "10 cm", "v": "0 m/s"}
    s = CustomSimulation(["x' = v", "m*v' = -k*x + friction", "E = m*v^2/2 + k*x^2/2"], start, m="2 kg", k=("8 N/m", 0, 20), c="1 kg/s",
                         friction={"none": "0 N", "oil": "-c*v"})
    s.run(1)
    near([s["x"], s["E"], s["100*x/(1 m)"]], [10 * math.cos(2), 0.04, 10 * math.cos(2)])
    assert str(s["x"]).endswith("cm") and str(s["E"]).endswith(" J") and s.friction == "none"
    s.start_again()
    s.friction = "oil"
    w = math.sqrt(4 - 1 / 16)
    near(s.run(3)["x"], 10 * math.exp(-0.75) * (math.cos(3 * w) + math.sin(3 * w) / (4 * w)))
    s.k = "0.18 N/cm"                                         # in another unit
    near([s.k, s["k"]], [18, 18])
    s["m"] = "500 g"
    s["x"], s["v"] = "2 cm", 0
    s.friction = "none"
    s.time = 0.0
    near(s.run(1)["x"], 2 * math.cos(6))
    raises(ValueError, setattr, s, "k", "3 kg")
    raises(ValueError, setattr, s, "friction", "glue")
    raises(ValueError, s.__setitem__, "x", "3 kg")
    raises(ValueError, s.__setitem__, "q", 1)
    raises(ValueError, lambda: s["x + v"])
    raises(ValueError, lambda: s["x +"])
    assert not hasattr(s, "nothing")


def test_ways_to_write():
    for rules in (["x'' = -4*x"], ["x''/4 + x = 0"], ["d(x, t, 2) = -4*x"], ["derivative(x, 2)(t) = -4*x"], ["x''=a", "F=m*a", "F=-8*x", "m=2"]):
        near(CustomSimulation(rules, {"x": 1}).run(1)["x"], math.cos(2))
    s = CustomSimulation(["spring force", ("newtons second law", {"F_net": "F", "a": "x''"})], {"x": "1 m"}, m="1 kg", k="4 N/m")
    near(s.run(1)["x"], math.cos(2))
    choices = {"fall": "x' = -x", "grow": ["x' = r*x", "r = 2"]}
    s = CustomSimulation(["law"], {"x": 1}, law=choices)       # a switch between whole equations
    near(s.run(1)["x"], math.exp(-1))
    s.law = "grow"
    near(s.run(1)["x"], math.exp(1))
    s = CustomSimulation(["x' = 1 if x < 1 else 2"], {"x": 0})
    near(s.run(2)["x"], 3, 1e-4)
    s = CustomSimulation(["x' = f(t)"], {"x": 0}, f=lambda t: 3 * t**2)
    near(s.run(2)["x"], 8)
    s = CustomSimulation(["r' = v", "v' = [0, -g] + wind*[1 m/s^2, 0 m/s^2]"], {"r": ["0 m", "0 m"], "v": ["3 m/s", "0 m/s"]}, wind=True, g="10 m/s^2")
    near(s.run(2)["r"], (8, -20))
    s.wind = False
    near([s["r.x"], s["r_y"], s["abs(v)"], s["dot(v, [1, 0])"], s["cross(v, r)"]], [8, -20, math.hypot(5, 20), 5, 5 * -20 + 20 * 8])
    s = CustomSimulation(["x' = 5 m/s + 2 km/h*n", "y' = (5 m/s)/n"], {"x": "0 m", "y": "0 m"}, n=2)
    near(s.run(1)["x"], 5 + 4 / 3.6)
    near(s["y"], 2.5)
    assert "x' = 5 m/s" in s.program()


def test_mistakes():
    says("must be in m/s^2", ["m*v' = -k*x^2", "x' = v"], {"x": "1 m", "v": "0 m/s"}, m="1 kg", k="1 N/m")
    says("If v is a value", ["x' = v"], {"x": 1})
    says("say how z changes", ["x' = x"], {"x": 1, "z": 2})
    says("can't read", ["x' = k*"], {"x": 1}, k=1)
    says("no function wobble", ["x' = wobble(x)"], {"x": 1})
    says("one = sign", ["x' = 1 = 2"], {"x": 1})
    says("says too much", ["x' = 1", "x' = 2"], {"x": 1})
    says("say what zz is", ["x' = q"], {"x": 0}, q={"a": "1", "b": "zz"})     # in a choice that isn't on yet
    says("don't go together", ["x' = v + t"], {"x": "0 m"}, v="1 m/s")
    says("vector", ["r' = v"], {"r": [1, 2]}, v=2)
    says("use dot", ["x' = r*r"], {"x": 0}, r=[1, 2])
    says("something else already", ["x' = sin"], {"x": 0}, sin=2)
    says("simulations can do", ["x' = run"], {"x": 0}, run=2)
    says("inside of sum", ["x' = x_j"], {"x": [1, 2]}, bodies=2)
    says("bodies=4", ["x' = 1"], {"x": [1, 2, 3, 4]})
    says("depends on itself", ["x' = a"], {"x": 0}, a="b + 1", b="a + 1")
    says("the pace must be a time", ["x' = 1"], {"x": 0}, pace="3 m")
    says("two formulas or more", ["x' = f"], {"x": 0}, f={"one": "1"})
    says("in the event", ["x' = 1"], {"x": 0}, events={"x < 0": "k = 1"})
    raises(ArithmeticError, CustomSimulation(["x' = x^2"], {"x": 1}).run, 2)        # infinite at t = 1


def test_bodies():
    s = CustomSimulation(["r'' = -G*M*r/abs(r)^3", "E = abs(r')^2/2 - G*M/abs(r)"], {"r": ["7000 km", "0 km"], "r'": ["0 m/s", "8 km/s"]}, M=earth_mass)
    before = float(s["E"]._value)
    near(s.run("5 hours")["E"], before)
    three = CustomSimulation.three_bodies()
    near(three.run(6.32591398)["r"], [(-0.97000436, 0.24308753), (0, 0), (0.97000436, -0.24308753)], 1e-4)
    # Two of a charge, one heavy. sum without _j is over all of them.
    s = CustomSimulation(["x'' = sum((x - x_j)/abs(x - x_j)^3)/m", "p = sum(m*x')"], {"x": [0, 1], "x'": [0, 0]}, bodies=2, m=[1, 3])
    near(s.run(3)["p"], 0)
    near(s["sum(m*x'^2/2) + 1/abs(sum(x*(1 if i < 2 else -1)))"], 1)
    pendulum = CustomSimulation(
        ["(m1 + m2)*L1*a'' + m2*L2*b''*cos(a - b) + m2*L2*b'^2*sin(a - b) + (m1 + m2)*g*sin(a) = 0",      # both have a'' and b''
         "L2*b'' + L1*a''*cos(a - b) - L1*a'^2*sin(a - b) + g*sin(b) = 0",
         "E = (m1 + m2)*L1^2*a'^2/2 + m2*L2^2*b'^2/2 + m2*L1*L2*a'*b'*cos(a - b) - (m1 + m2)*g*L1*cos(a) - m2*g*L2*cos(b)"],
        {"a": "120 deg", "b": "90 deg"}, m1="1 kg", m2="2 kg", L1="1 m", L2="50 cm")
    before = float(pendulum["E"]._value)
    near(pendulum.run(5)["E"], before)


def test_fields():
    heat = CustomSimulation(["T' = a*laplacian(T)"], {"T": "sin(pi*x)"}, space={"x": (0, 1, 60)}, a=1)
    near(heat.run(0.1)["max(T, 0)"][30], math.exp(-math.pi**2 / 10) * math.sin(math.pi * 30 / 59), 1e-3)
    wave = CustomSimulation(["wave_equation"], {"y": "exp(-((x - 5 m)/(1 m))^2)*(1 cm)"}, space={"x": ("0 m", "10 m", 200)}, edges="around", v="2 m/s")
    near(wave.run(5)["y"][100], 0.01, 1e-4)                    # once around
    flat = CustomSimulation(["T' = a*laplacian(T)"], {"T": lambda x, y: 300 + 10 * x + y}, space={"x": (0, 1, 8), "y": (0, 2, 5)}, edges="free", a=0.1)
    near([flat["mean(T)"], flat.run(2)["mean(T)"], flat["integral(T)"]], [306, 306, 612])
    near(flat["grad(x*y)"][7], (0.5 * 2, 1 / 7))
    near(flat["div([x^2, y])"][20], 2 * 4 / 7 + 1)
    near(flat["curl([-y, x])"][20], 2)
    atom = CustomSimulation.tunneling()
    near(atom.run("3 fs")["integral(P)"], 1)
    says("needs a space", ["x' = laplacian(x)"], {"x": 1})


def test_events():
    s = CustomSimulation(["y' = v", "v' = -g"], {"y": "1 m", "v": "0 m/s"}, events={"y < 0": ["v = -bounce*v", "n = n + 1"]}, g="10 m/s^2", bounce=0.5, n=0)
    first = math.sqrt(0.2)
    s.run(first + 0.2)
    near([s["y"], s["n"]], [first * 5 * 0.2 - 0.2, 1])
    near([s.run(10)["y"], s["v"]], [0, 0], 1e-9)               # it comes to rest
    near(s.start_again()["n"], 0)
    raised = CustomSimulation(["x' = v"], {"x": 0}, events={"x > 1": "v = 3"}, v=1)
    near(raised.run(2)["x"], 4)
    s = CustomSimulation(["y'' = -10"], {"y": 5}, events={"y < 0": "stop"})
    near([s.run(3)["y"], s["y'"]], [0, -10])
    box = CustomSimulation(["x' = v", "v' = 0"], {"x": [0, 1, 2], "v": [1, 2, 3]}, bodies=3, events={"x > 3": "v = -v", "x < 0": "v = -v"})
    near(box.run(10)["x"], [2, 3, 2])


def test_equations_of_physics():
    """Those with a letter on the left, from every topic, give the same here as in the physics folder."""
    right = 0
    for e in physics_equations():
        out = e._left[1] if e._left is not None and e._left[0] == "name" else None
        if out is None or out in names(e._right) or out in e._constants:
            continue
        new, values = {n: f"q_{k}" for k, n in enumerate(e._letters)}, {}
        for k, n in enumerate(e._letters):
            if n != out:
                values[n] = Quantity([0.5, 1.25, 2, 0.75, 3][k % 5], write(e._unit_of(n) or {}))
        try:
            answer = e(**values)
        except (ValueError, ArithmeticError):
            continue                                          # nothing fits these numbers
        if e.name in ("maxwell_boltzmann_distribution", "relativistic_kinetic_energy", "boltzmann_relation",
                      "speed_after_a_voltage", "rocket_distance", "rocket_time_on_board", "geodetic_precession"):
            continue                                          # too large or small for floats here
        s = CustomSimulation([(e, new), "zz' = 0"], {"zz": 0}, **{new[n]: v for n, v in values.items()})
        found = s[new[out]]
        unit = write(e._unit_of(out) or {})
        if not isinstance(found, Quantity):                   # an angle, a percentage, or no given number had a unit
            found = Quantity(found, write(si_units(dimension(e._unit_of(out) or {}))))
        found, answer = (float(Quantity(v).to(unit)._value) for v in (found, answer))
        near(found, answer, 1e-6 * min(1, abs(answer)) if answer else 1e-6)
        right += 1
    assert right > 900, right


def test_fast_and_slow_agree():
    if not Drawer:
        return
    made = [CustomSimulation(["x' = " + text], {"x": 0.3}) for text in (
        "sin(x) + cos(t)*tan(x/9)", "exp(-x)*ln(2 + x^2) + log(3 + x)", "sqrt(1 + x^2) - asin(x/9) + acos(x/9)*atan(x)", "sinh(x/9) - cosh(x/9)*tanh(x)",
        "asinh(x) + acosh(2 + x^2) + atanh(x/9)", "abs(x - 1) + sign(x) + floor(t) + erf(x)", "atan2(x, t + 1) + min(x, t, 2) - max(x/2, t)",
        "(x if x < 1 and t > 0.1 else 2) - x^1.5 + 1/(1 + x)")]
    made += [CustomSimulation.bouncing(), CustomSimulation.three_bodies(), CustomSimulation.heated_rod()]
    for s in made:
        program, state, flags = s._made()[2], s._state.tobytes(), s._flags.tobytes()
        near(*[list(kernels._numbers(f(program, 0.7, state))) for f in (kernels.rule_values, kernels._rule_values)], 1e-13)
        ours, right = (f(program, 0.0, state, flags, 0.9, 1e-9, 0.0, 0.0) for f in (kernels.run_rules, kernels._run_rules))
        near([ours[0], ours[3], *kernels._numbers(ours[1]), *kernels._numbers(ours[2])], [right[0], right[3], *kernels._numbers(right[1]), *kernels._numbers(right[2])], 1e-7)
    good = made[0]._made()[2]
    state = made[0]._state.tobytes()
    raises(ValueError, kernels.run_rules, (array("d", [0, 99, 0, 0]).tobytes(), *good[1:]), 0.0, state, b"", 1.0, 1e-9, 0.0, 0.0)
    raises(ValueError, kernels.rule_values, (good[0][:-8], *good[1:]), 0.0, state)


def test_drawing():
    if not Drawer:
        return
    s = CustomSimulation(["r'' = -r"], {"r": [1, 0], "r'": [0, 1]})
    for wrong in (("cube", "r"), ("ball", "r", "r"), ("ball", "r_x"), ("line", "r"), ("field", "r_x"), ("ball", "q")):
        raises(ValueError, s.draw, *wrong)
    raises(ValueError, s.chart, "r")
    raises(ValueError, s.draw("ball", "r").draw, "ball", [0, 0, "r_x"])
    s.draw("spring", [0, 0], "r").draw("line", "r", ["r_x", 0], [0, 0]).draw("arrow", "r", "r'").chart("r_x", "abs(r)")
    assert len(s.plot.layers) == 4
    s._hold((s._specs[0]["trees"][0], 0), [2, 3])
    s._go(0.1)
    near(s["r"], (2, 3))
    s._throw((s._specs[0]["trees"][0], 0), [5, 6])
    near(s["r'"], (5, 6))
    s._hold(None, None)


def test_in_the_page():
    if not Drawer:
        return
    s = CustomSimulation.bouncing()
    s.show(wait=False, browser=False)
    try:
        def event(**given):
            asked = urllib.request.Request(s.plot._server.address + "event", json.dumps(dict({"sliders": {}}, **given)).encode(),
                                           {"Content-Type": "application/json"})
            with urllib.request.urlopen(asked) as answer:
                return json.loads(answer.read())
        event(event="frame", seconds=0)
        event(event="frame", seconds=0.1, sliders={"air": 1, "g": 5})
        assert s.air is True and s.g == 5
        near(s["r'"], (1, -0.5), 0.05)
        event(event="restart")
        near([s.time, *s["r"]], [0, 0, 2])
        assert s.air is True
    finally:
        s.close()


def test_in_a_browser():
    if not Drawer:
        return
    from test_plotting import open_pages
    open_pages(*[getattr(CustomSimulation, name)().plot for name in ("spring", "bouncing", "three_bodies", "tunneling", "heated_rod")],
               CustomSimulation(["x' = -x"], {"x": 1}).plot,
               CustomSimulation(["u'' = laplacian(u)"], {"u": "exp(-x^2 - y^2)"}, space={"x": (-3, 3, 20), "y": (-3, 3, 20)}).plot)


if __name__ == "__main__":
    run(globals())
