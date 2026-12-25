"""Simulations, against what physics says: energies that stay the same, periods, and ways that are known exactly."""

import json
import math
import random
import urllib.request
from array import array

from checks import method_examples, raises, run

from ashmath import (CollisionSimulation, cos, ForceSimulation, GasSimulation, GravitySimulation, HeatSimulation, PendulumSimulation,
                     Quantity, RandomWalkSimulation, RigidBody, Simulation, SpinSimulation, SpringSimulation)
from ashmath.plotting.drawing import Drawer
from ashmath.simulations import kernels

CLASSES = (Simulation, ForceSimulation, GravitySimulation, PendulumSimulation, SpringSimulation, CollisionSimulation, SpinSimulation,
           HeatSimulation, GasSimulation, RandomWalkSimulation)


def near(ours, right, by):
    ours, right = (list(v) if isinstance(v, (list, tuple)) else [v] for v in (ours, right))
    assert len(ours) == len(right)
    for a, b in zip(ours, right):
        assert abs(a - b) <= by, f"{a} is not {b}"


def test_examples_of_methods():
    method_examples(*CLASSES)


def test_your_own_rules():
    s = Simulation(lambda t, x, v: [v, -x + cos(3 * t)], [0, 1])
    s.run(5)                                     # x = (cos(t) - cos(3*t))/8 + sin(t)
    near(s.state[0], (math.cos(5) - math.cos(15)) / 8 + math.sin(5), 1e-7)
    near(s.time, 5, 0)
    s.start_again()
    near([s.time] + s.state, [0, 0, 1], 0)
    rabbits = Simulation(lambda t, x, y, a: [a*x - x*y, x*y - y], [1, 2], names=["rabbits", "foxes"], a=(1, 0, 3))
    kept = lambda x, y: x - math.log(x) + y - math.log(y)
    rabbits.run(20)
    near(kept(*rabbits.state), kept(1, 2), 1e-6)
    rabbits.a = 2
    assert rabbits.a == 2 and "rabbits" in repr(rabbits)
    raises(ValueError, Simulation, lambda t, x: [x, x], [1])
    raises(ValueError, Simulation, lambda t, x, y: [x, y], [1])
    raises(TypeError, Simulation, 5, [1])
    raises((ArithmeticError, ValueError), Simulation(lambda t, x: x**2, [1]).run, 2)     # infinite at t = 1


def test_without_a_formula():
    """A rule that asks how big a number is can't become a formula."""
    s = Simulation(lambda t, x: -1 if x > 0 else 0, [1])
    s.run("0.5 s")
    near(s.state[0], 0.5, 1e-6)


def test_forces():
    ball = ForceSimulation.projectile("30 m/s", [30, 60], gravity=10, mass=3)
    ball.run(1)
    for place, a in zip(ball.positions, (30, 60)):
        a = math.radians(a)
        near(place, (30 * math.cos(a), 30 * math.sin(a) - 5), 1e-8)
    # It falls with the speed where the air pushes as much as gravity.
    falling = ForceSimulation.projectile(0, 0, drag=0.1, height=1e4, gravity=10)
    falling.run(30)
    near(falling.velocities[0], (0, -10), 1e-6)
    hop = ForceSimulation(lambda t, x, y, vx, vy: [0, -10], [(0, 5)], [(1, 0)], floor=0, bounce=0.5)
    hop.run(1.5)                                 # down after 1 s with 10 m/s, up with 5, highest after 1.5 s
    near(hop.positions[0][1], 1.25, 1e-6)
    space = ForceSimulation(lambda t, x, y, z, vx, vy, vz: [vy, -vx, 0], [(0, 1, 0)], [(1, 0, 2)])
    space.run(math.pi)
    near(space.positions[0], (0, -1, 2 * math.pi), 1e-7)
    raises(ValueError, ForceSimulation, lambda t, x, v: -x, [(0, 0)], [(0, 0)])
    raises(ValueError, ForceSimulation, lambda t, x, y, vx, vy: [0, 0, 0], [(0, 0)], [(0, 0)])


def test_orbits():
    e = 0.6                                      # an ellipse, back where it was after each period
    s = GravitySimulation([1, 0], [(0, 0), (1 - e, 0)], [(0, 0), (0, math.sqrt((1 + e) / (1 - e)))])
    s.run(2 * math.pi)
    near(s.positions[1], (1 - e, 0), 2e-3)
    three = GravitySimulation.figure_eight()
    before, turning = three.energy(), three.angular_momentum()
    three.run("6.32591398")                      # its period
    near([v for p in three.positions for v in p], [0.97000436, -0.24308753, -0.97000436, 0.24308753, 0, 0], 1e-3)
    near(three.energy(), before, 1e-5)
    near(three.angular_momentum(), turning, 1e-10)
    near(three.momentum(), (0, 0), 1e-12)
    three.strength = 0                           # no gravity, so straight on
    v, x = three.velocities[0], three.positions[0]
    three.run(2)
    near(three.positions[0], [a + 2 * b for a, b in zip(x, v)], 1e-9)


def test_solar_system():
    s = GravitySimulation.solar_system("2025-01-01", ["sun", "earth", "jupiter"])
    sun, start = s.positions[0], s.positions[1]
    start = [a - b for a, b in zip(start, sun)]
    s.run("365.256 days")
    now = [a - b for a, b in zip(s.positions[1], s.positions[0])]
    near([v / 1.496e11 for v in now], [v / 1.496e11 for v in start], 2e-3)
    far = max(math.dist(p, q) for p in s.positions for q in s.positions)
    assert 6e11 < far < 1e12 and "yr" in repr(s)
    moon = GravitySimulation(["earth", "moon"], [("0 km", 0), ("384400 km", 0)], [(0, 0), (0, "1.022 km/s")])
    near(float(Quantity(moon.G, "N m^2/kg^2").value), 6.6743e-11, 1e-14)
    raises(ValueError, GravitySimulation, ["earth"], [(0, 0)], [(0, 0)], G=1)
    raises(ValueError, GravitySimulation, 1, [(0, 0), (0, 0)], [(0, 0), (1, 0)])
    raises(ValueError, GravitySimulation, 1, [(0, 0), (1, 0)], [(0, 0)])


def test_galaxies():
    n = 1200 if Drawer else 270                  # enough that far away groups pull as one
    s = GravitySimulation.colliding_galaxies(n)
    before, turning = s.energy(), s.angular_momentum()[2]
    s.run(0.3 if Drawer else 0.03)
    near(s.energy() / before, 1, 0.01)
    near(s.angular_momentum()[2] / turning, 1, 0.01)
    # The same with every pair, for one short step.
    rng = random.Random(3)
    state = array("d", [rng.gauss(0, 1) for _ in range(3 * n)] + [0.0] * (3 * n))
    given = state.tobytes(), 3, array("d", [1 / n] * n).tobytes(), array("d", [0] * n).tobytes(), 1.0, 0.1
    fast, exact = (kernels._numbers(kernels.run_gravity(*given, opening, 0.01, 1, 0)[1])[3 * n:] for opening in (0.5, 0.0))
    wrong = math.sqrt(sum((a - b) ** 2 for a, b in zip(fast, exact)) / sum(b * b for b in exact))
    assert (wrong > 0) == bool(Drawer) and wrong < 0.01, wrong
    raises(ValueError, GravitySimulation.cluster, 1)


def test_pendulums():
    small = PendulumSimulation(1, lengths=2, gravity=9.8)
    small.run(2 * math.pi * math.sqrt(2 / 9.8))
    near(small.angles[0], 1, 1e-3)
    # A big swing takes longer: by the elliptic integral, 1.18034 times as long from 90 degrees.
    big = PendulumSimulation(90, lengths=1, gravity=1)
    big.run(2 * math.pi * 1.1803405990160963)
    near(big.angles[0], 90, 1e-3)
    chain = PendulumSimulation([120, 90, 45], [1, 2, "50 cm"], [1, 0.5, 2], spins=[0, 10, 0])
    before = chain.energy()
    chain.run(5)
    near(chain.energy(), before, 1e-3)
    chain.friction = 1
    chain.run(40)
    near(chain.positions[-1], (0, -3.5), 1e-3)
    many = PendulumSimulation([120, 120], copies=3, apart=1e-6)
    many.run(1)
    near(many.positions_of(0)[-1], many.positions_of(2)[-1], 1e-5)
    raises(ValueError, PendulumSimulation, [1, 2], lengths=[1, 2, 3])
    raises(ValueError, PendulumSimulation, 1, lengths=0)


def test_springs():
    s = SpringSimulation.weight(mass=2, stiffness=50, pull=0.3)
    lowest, before = s.positions[1][1], s.energy()
    s.run(2 * math.pi * math.sqrt(2 / 50))
    near(s.positions[1][1], lowest, 1e-3)
    near(s.energy(), before, 2e-3 * 0.5 * 50 * 0.3 ** 2 + 1e-3)
    s.drag = 5
    s.run(20)
    near(s.tensions[0], 2 * 9.80665, 1e-3)       # at rest the spring holds the weight
    two = SpringSimulation([(0, 0), (1.5, 0)], [(0, 1, 1)], masses=[1, 3], stiffness=12)
    two.run(2 * math.pi / 4)                     # sqrt(k*(1/m + 1/M)) = 4
    near([v for p in two.positions for v in p], [0, 0, 1.5, 0], 1e-3)
    jelly = SpringSimulation.jelly(4, 4)
    jelly.run(3)
    assert min(p[1] for p in jelly.positions) > -1e-6
    raises(ValueError, SpringSimulation, [(0, 0), (1, 0)], [(0, 2)])
    raises(ValueError, SpringSimulation, [(0, 0), (1, 0)], [(1, 1)])


def test_collisions():
    s = CollisionSimulation.scattered(30, 0.4, 3)
    before = s.kinetic_energy()
    s.run(5)
    assert s.hits > 10
    near(s.kinetic_energy(), before, 1e-9)
    falling = CollisionSimulation.scattered(20, 0.4, 1, gravity=9.8, box=[(0, 6)] * 3)
    before = falling.energy()
    falling.run(2)
    near(falling.energy(), before, 1e-8)
    free = CollisionSimulation([(0, 0), (3, 0.3)], [(2, 0), (-1, 0)], radii=[0.5, 0.7], masses=[1, 2], bounce=0.4)
    momentum = free.momentum()
    free.run(3)
    near(free.momentum(), momentum, 1e-12)
    assert free.hits == 1
    drop = CollisionSimulation([(0, 5.5)], [(0, 0)], 0.5, box=[None, (0, None)], gravity=10, bounce=0.5)
    drop.run(1.5)                                # down after 1 s with 10 m/s, up with 5, highest after 1.5 s
    near(drop.positions[0], (0, 0.5 + 1.25), 1e-9)
    raises(ValueError, CollisionSimulation, [(0, 0), (0.5, 0)], [(0, 0), (0, 0)])
    raises(ValueError, CollisionSimulation, [(0, 0)], [(0, 0)], box=[(0, 1), (0, 1)])
    raises(ValueError, CollisionSimulation.scattered, 1000)


def test_piles_come_to_rest():
    s = CollisionSimulation([(0, 0.6), (0, 1.7), (0, 2.8)], [(0, 0)] * 3, 0.5, box=[(-1, 1), (0, None)], bounce=0.3, gravity=9.8)
    s.run(5)
    near([p[1] for p in s.positions], [0.5, 1.5, 2.5], 0.01)
    near([abs(v) for speed in s.velocities for v in speed], [0] * 6, 0.01)


def test_spinning():
    body = RigidBody([2, 3, 4])
    s = SpinSimulation(body, [0.1, 2, 0.3])
    energy, turning = s.energy(), s.angular_momentum()
    s.run(20)
    near(s.energy(), energy, 1e-7)
    near(s.angular_momentum(), turning, 1e-6)
    # A fast top goes around with the speed m*g*h/(I*w).
    top = SpinSimulation(RigidBody.cylinder(1, 1, "10 cm"), (0, 0, 200), support=(0, 0, -1), tilt=30, gravity=10)
    before = top.energy()
    top.run(1)
    near(top.energy() / before, 1, 1e-8)
    near(top.tilt(), 30, 0.5)
    x, y, _ = (row[2] for row in top.rotation)
    near(math.atan2(y, x), 1 * 10 * 1 / (0.5 * 200), 0.01)
    raises(TypeError, SpinSimulation, 5, (0, 0, 1))


def test_heat():
    # A wave of heat in a plate with cold edges gets smaller by exp(-2*pi^2*t).
    s = HeatSimulation(lambda x, y: math.sin(math.pi * x) * math.sin(math.pi * y), cells=20, material=(1, 1), edges=0, surroundings=0)
    s.run(0.1)
    near(s.at(0.5, 0.5), math.exp(-0.2 * math.pi ** 2), 2e-3)
    # In the end the temperature goes up evenly, also through two materials: the first takes 3/4 of the difference.
    wall = HeatSimulation(0, 1, 40, (1, 1), edges={"left": 100, "right": 0}).put(lambda x: x > 0.5, material=(3, 1))
    wall.run(5)
    near([wall.at(0.25), wall.at(0.5), wall.at(0.75)], [62.5, 25, 12.5], 0.7)
    # A block that nothing leaves keeps its heat, whatever it's made of.
    s = HeatSimulation(lambda x, y: 100 * x, (0.2, 0.1), 16).put(lambda x, y: y > 0.05, material="wood")
    before = s.heat()
    s.run("1 h")
    near(s.heat() / before, 1, 1e-12)
    # The heater gives its power, and the air takes what is lost.
    s = HeatSimulation(20, 1, 10, (1, 5)).put(lambda x: True, heating=10)
    s.run(3)
    near(s.at(0.3), 26, 1e-9)
    s = HeatSimulation(100, 1, 10, loss=0.5, surroundings=20)
    s.run(4)
    near(s.at(0.3), 20 + 80 * math.exp(-2), 0.01)
    held = HeatSimulation(0, cells=10).put(lambda x, y: x < 0.2, 50, keep=True)
    held.run("1 d")
    near(held.at(0.9, 0.9), 50, 0.1)
    assert "plate of 10 x 10" in repr(held) and len(held.temperatures) == 10
    raises(ValueError, HeatSimulation, material="cheese")
    raises(ValueError, HeatSimulation, 0, 1, edges={"top": 5})
    raises(ValueError, held.put, lambda x, y: x > 2, 5)
    raises(ValueError, held.at, 2, 0)


def test_gases():
    n = 200 if Drawer else 80
    s = GasSimulation(n, 2, radius=0.03, piston=0.03, pace=2)
    energy = s.energy()
    s.run(20)
    near(s.energy(), energy, 1e-9)
    near(s.pressure() * s.volume() / (n * 2), 1, 0.1)
    # A slow piston heats a gas in a plane so that temperature*volume stays the same.
    s.width = 8
    s.run(60)
    near([s.volume(), s.temperature()], [80, 2 * 10 / 8], 0.2 if Drawer else 0.3)
    s.heating = -1
    before = s.temperature()
    s.run(1)
    near(s.temperature() / before, math.exp(-1), 0.02)
    s.start_again()
    near([s.volume(), s.temperature()], [100, 2], 1e-9)
    if not Drawer:
        return
    # Both kinds get the same temperature, and the entropy of mixing is ln(2).
    hot = GasSimulation([150, 150], [1, 3], [1, 5], 0.1)
    hot.run(60)
    near([hot.temperature(0), hot.temperature(1)], [2, 2], 0.35)
    mix = GasSimulation.mixing()
    before = mix.entropy()
    mix.run(40)
    near(mix.entropy() - before, math.log(2), 0.1)
    air = GasSimulation.atmosphere()
    air.run(10)
    near(sum(p[1] for p in air.positions) / 500, 1 / 0.4, 0.6)
    raises(ValueError, GasSimulation, 5000, radius=0.5)
    raises(ValueError, GasSimulation, [5, 5], mass=[1, 2, 3])


def test_random_walks():
    for step in (None, 0.1):
        s = RandomWalkSimulation(1500, diffusion=0.5, step=step)
        s.run(2)
        near(s.square_distance() / s.expected(), 1, 0.12)
    s = RandomWalkSimulation(50, diffusion=0, drift=(1, 2, 0), dimensions=3)
    s.run(2)
    near(s.positions[7], (2, 4, 0), 1e-9)
    near(s.square_distance(), s.expected(), 1e-9)
    box = RandomWalkSimulation(1500, box=[(-1, 1), (-1, 2)])
    box.run(5)
    assert all(-1 <= x <= 1 and -1 <= y <= 2 for x, y in box.positions)
    near(sum(y for _, y in box.positions) / 1500, 0.5, 0.1)          # evenly everywhere
    raises(ValueError, RandomWalkSimulation, start=(5, 5), box=[(0, 1), (0, 1)])


def test_fast_and_slow_agree():
    """The C++ core and Python take the same steps."""
    if not Drawer:
        return
    rng = random.Random(5)

    def some(n, size=1.0):
        return array("d", [rng.uniform(-size, size) for _ in range(n)]).tobytes()

    def all_(value, n):
        return array("d", [value] * n).tobytes()
    balls = array("d", [v for k in range(10) for v in (k % 5 * 1.9 + 1, k // 5 * 2 + 1.0)] + [rng.uniform(-3, 3) for _ in range(20)])
    box = array("d", [0, 10, 0, 10]).tobytes()
    jobs = [("run_gravity", (some(36), 3, all_(1, 6), all_(0, 6), 1.0, 0.1, 0.0, 1.0, 0.05, 0)),
            ("run_pendulums", (some(12), all_(1, 3), all_(1, 3), 9.8, 0.1, 2.0, 0.03, 0)),
            ("run_springs", (some(24), 2, all_(1, 6), all_(0, 6), array("d", [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]).tobytes(), all_(1, 5),
                             all_(30, 5), 0.01, 0.1, array("d", [0, -9.8]).tobytes(), -2.0, 0.5, 0.3, 2.0, 0.05, 0))]
    jobs.append(("run_heat", (some(60, 5.0), 10, *[array("d", [rng.uniform(0.5, 2) for _ in range(60)]).tobytes() for _ in range(2)],
                              array("d", [k % 7 for k in range(60)]).tobytes(), some(60), all_(0.1, 60), 3.0, 40.0, 1.0, 0)))
    jobs += [("run_balls", (balls.tobytes(), 2, all_(1, 10), all_(0.6, 10), all_(0, 10), array("d", [0, g]).tobytes(), box, all_(0.1, 4), bounce,
                            2.0, 0.2, 0)) for g, bounce in ((0.0, 1.0), (-9.8, 1.0), (-9.8, 0.4))]
    for name, given in jobs:
        fast, slow = getattr(kernels, name)(*given), getattr(kernels, "_" + name)(*given)
        near(list(kernels._numbers(fast[1])), list(kernels._numbers(slow[1])), 1e-9)
        near(list(fast[2:]), list(slow[2:]), 1e-7)


def test_in_the_page():
    """What the page asks for: frames, sliders, dragging, throwing and starting again."""
    if not Drawer:
        return
    s = CollisionSimulation([(1, 1), (4, 1)], [(1, 0), (0, 0)], 0.5, box=[(0, 10), (0, 5)])
    s.chart("energy")
    s.show(wait=False, browser=False)
    try:
        def event(**given):
            asked = urllib.request.Request(s.plot._server.address + "event", json.dumps(dict(given, sliders={})).encode(),
                                           {"Content-Type": "application/json"})
            with urllib.request.urlopen(asked) as answer:
                return json.loads(answer.read())
        event(event="frame", seconds=0)
        event(event="frame", seconds=0.1)
        near([s.time, s.positions[0][0]], [0.1, 1.1], 1e-9)
        which = next(k for k, layer in enumerate(s.plot.layers) if getattr(layer, "grab", None))
        event(event="drag", point=which, which=0, place=[1.1, 3])
        for k in range(2, 40):
            event(event="frame", seconds=k / 10)
        near(s.positions[0], (1.1, 3), 1e-9)
        event(event="drag", point=which, which=0, place=None)
        assert s._held is None
        event(event="restart")
        near([s.time, *s.positions[0]], [0, 1, 1], 0)
    finally:
        s.close()
    plate = HeatSimulation(0, cells=20)
    plate._hold(0, [0.5, 0.5])                   # the mouse heats
    plate.run(1)
    assert plate.at(0.5, 0.5) > 90 and plate.at(0.1, 0.1) < 1
    raises(ValueError, s.plot.save, "never_written.py")
    r = PendulumSimulation([120, 90]).record(2, 10)
    assert [slider.name for slider in r.sliders.values()] == ["t"]
    raises(ValueError, r.save, "never_written.py")
    raises(ValueError, s.chart, "beauty")


def test_in_a_browser():
    if not Drawer:
        return
    from test_plotting import open_pages
    open_pages(CollisionSimulation.scattered(5, 0.5, box=[(0, 5)] * 3).plot, PendulumSimulation([120, 90]).plot,
               GravitySimulation.galaxy(50).plot, SpinSimulation.top().plot, SpringSimulation.jelly(3, 3).plot,
               HeatSimulation.heat_sink().plot, GasSimulation.mixing(20).plot, RandomWalkSimulation(5).plot)


if __name__ == "__main__":
    run(globals())
