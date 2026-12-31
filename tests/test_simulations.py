"""Simulations, against what physics says: energies that stay the same, periods, and ways that are known exactly."""

import inspect
import json
import math
import random
import urllib.request
from array import array

from checks import method_examples, raises, run

import ashmath
from ashmath import (AtomSimulation, ChargeSimulation, ClothSimulation, CollisionSimulation, cos, CustomSimulation, FlowSimulation, ForceSimulation, GasSimulation, GravitySimulation, HeatSimulation, LightSimulation, MagnetSimulation, PendulumSimulation, CircuitSimulation,
                     Quantity, RandomWalkSimulation, RelativitySimulation, RigidBody, Simulation, SolidSimulation, SpinSimulation, SplashSimulation, SpringSimulation, WaterSimulation)
from ashmath.plotting.drawing import Drawer
from ashmath.plotting.server import _Asked
from ashmath.simulations import inputs, kernels

CLASSES = (Simulation, ForceSimulation, GravitySimulation, PendulumSimulation, SpringSimulation, CollisionSimulation, SpinSimulation,
           HeatSimulation, GasSimulation, RandomWalkSimulation, FlowSimulation, WaterSimulation, SplashSimulation, LightSimulation, ChargeSimulation, MagnetSimulation,
           CircuitSimulation, SolidSimulation, ClothSimulation, AtomSimulation)


def near(ours, right, by):
    ours, right = (list(v) if isinstance(v, (list, tuple)) else [v] for v in (ours, right))
    assert len(ours) == len(right)
    for a, b in zip(ours, right):
        assert abs(a - b) <= by, f"{a} is not {b}"


def test_examples_of_methods():
    method_examples(*CLASSES)


def test_input_boxes():
    s = Simulation(lambda t, x, v, k: [v, -k * x], [1, 0], k=(4, 0, 10))
    assert s.input_box("k") is s and s._sliders["k"].box
    raises(ValueError, s.input_box, "mass")
    if not Drawer:                               # plots need the C++ core
        return
    assert s.input_box("speed").plot.sliders["speed"].box
    sliders = s.plot.sliders
    assert sliders["k"].box and not s.input_box("k", False).plot.sliders["k"].box
    sliders["k"].speed, sliders["k"].end = 3, "grow"
    pull = SpringSimulation.weight()
    for name in list(pull.plot.sliders):
        pull.input_box(name)
    assert all(slider.box for slider in pull.plot.sliders.values())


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


def test_flow():
    # Whirls beside each other lose their energy by exp(-4*viscosity*k^2*t).
    k = 2 * math.pi
    s = FlowSimulation(size=(1, 1), cells=24, edges="around", viscosity=0.01,
                       start=lambda x, y: (-math.cos(k * x) * math.sin(k * y), math.sin(k * x) * math.cos(k * y)))
    before = s.energy()
    near(before, 1.2 / 4, 1e-6)
    s.run(0.5)
    near(s.energy() / before, math.exp(-4 * 0.01 * k * k * 0.5), 0.012)
    near(s.time, 0.5, 1e-12)
    # In a closed box no smoke gets lost, and it doesn't get more than 1 anywhere.
    s = FlowSimulation(size=(1, 1), cells=16, edges="box", smoke=lambda x, y: 1 if y < 0.3 + 0.3 * x else 0, buoyancy=1)
    before = s._all_smoke()
    s.run(3)
    near(s._all_smoke() / before, 1, 0.01)
    assert s._fastest_now() > 0.1 and -1e-9 < min(map(min, s.field("smoke"))) and max(map(max, s.field("smoke"))) < 1.001
    # The mouse draws walls, and they are gone when it starts again.
    s = FlowSimulation(cells=30)
    s._hold(0, [1.5, 0.5])
    s.run(0.05)
    assert s.at(1.55, 0.55) == (0, 0) and s.reynolds() > 0
    s.start_again()
    assert not any(s._solid) and s.at(1.55, 0.55)[0] > 0.99
    raises(ValueError, s.drag_coefficient)
    raises(ValueError, s.field, "color")
    raises(ValueError, FlowSimulation, edges="round")
    raises(ValueError, FlowSimulation, edges="box", wind=1)
    raises(ValueError, FlowSimulation.wind_tunnel, "elephant")
    if not Drawer:
        return
    # Behind a cylinder at a Reynolds number of 100 whirls leave about 0.17*wind/width times a second.
    s = FlowSimulation(lambda x, y: (x - 6) ** 2 + (y - 4.03) ** 2 < 0.25, (20, 8), 240, viscosity=0.01, pace=30)
    near(s.reynolds(), 100, 5)
    s.run(60)
    s.pace, lift, drag = 1, [], []
    for _ in range(300):
        s._go(0.1)
        lift.append(s.lift())
        drag.append(s.drag_coefficient())
    ups = [k for k in range(1, 300) if lift[k - 1] < 0 <= lift[k]]
    near((len(ups) - 1) / (ups[-1] - ups[0]) * 10, 0.175, 0.015)
    near(sum(drag) / 300, 1.5, 0.2)
    # Heat from below makes a liquid roll only if buoyancy*height^3/(viscosity*spread) is above 1708.
    for buoyancy, rolls in ((0.12, False), (0.25, True)):
        s = FlowSimulation(size=(2, 1), cells=32, edges="pipe", viscosity=0.01, buoyancy=buoyancy, fastest=0.1,
                           smoke=lambda x, y: 1 - y + 0.05 * math.sin(math.pi * x) * math.sin(math.pi * y))
        s._usual_smoke = 0.5
        s.put(lambda x, y: y < 1 / 16, smoke=1, keep=True).put(lambda x, y: y > 15 / 16, smoke=0, keep=True)
        first = s.run(20)._fastest_now()
        assert (s.run(60)._fastest_now() > first) == rolls


def test_water():
    g = 9.80665
    # A dam breaks: at its place the water is 4/9 as deep, and the front is 2*sqrt(g) fast.
    s = WaterSimulation(lambda x: 1 if x < 5 else 0, 0, 10, 200)
    s.run(0.6)
    near(s.at(5), 4 / 9, 0.01)
    for x in (3.5, 6, 7):
        near(s.at(x + 0.025), (2 * math.sqrt(g) - (x + 0.05 - 5) / 0.6) ** 2 / 9 / g, 0.01)
    near(s.velocity(5), 2 / 3 * math.sqrt(g), 0.05)
    near(s.volume(), 5, 1e-12)
    # Water swings from side to side in 2*length/sqrt(g*depth).
    s = WaterSimulation(lambda x: 0.001 * math.cos(math.pi * x / 10), size=10, cells=50)
    before = s.at(0)
    s.run(20 / math.sqrt(g))
    near(s.at(0) / before, 1, 0.02)
    # A lake around an island stays at rest.
    s = WaterSimulation(0, lambda x, y: -1 + 1.5 * math.exp(-(x - 5) ** 2 - (y - 5) ** 2), cells=20)
    before = s.levels
    s.run(2)
    near([v for row in s.levels for v in row], [v for row in before for v in row], 1e-12)
    # The mouse only moves water, and then waves run. They lose no energy to nothing, and gain none.
    s._hold(0, [2, 5])
    volume = s.volume()
    s.run(0.2)
    s._hold(0, None)
    near(s.volume(), volume, 1e-9)
    assert s.at(2, 5) < -0.1 and s.velocity(3.5, 5)[0] != 0
    energy = s.energy()
    s.run(2)
    assert s.energy() < energy
    near(s.volume(), volume, 1e-9)
    # Waves leave through open edges.
    s = WaterSimulation(lambda x: 0.1 * math.exp(-(x - 5) ** 2), size=10, cells=50, open=True)
    s.run(8)
    assert max(map(abs, s.levels)) < 2e-3
    s = WaterSimulation.beach(cells=70)
    s.run(12)
    assert 0.05 < s._highest() < 0.6
    raises(ValueError, WaterSimulation, -2)
    raises(ValueError, WaterSimulation, 0, -1, 10, 3)
    raises(ValueError, s.at, 1, 2)


def test_splashes():
    # In free fall it moves like anything else, and it loses energy only when it hits something.
    s = SplashSimulation([[(1, 1.5), (3, 3.5)]], [(0, 3), (0, 4)], 0.1, [(1, 0)])
    start, energy = s.level(), s.energy()
    s.run(0.5)
    near((start - s.level()) / 2, 9.80665 * 0.125, 0.03)
    near(sum(x for x, _ in s.positions) / 25, 1.75, 0.01)
    near(s.energy() / energy, 1, 0.02)
    s.run(2)
    assert s.energy() < 0.5 * energy and all(0 < x < 3 and 0 < y < 4 for x, y in s.positions)
    # At rest it is as high as it should be, and in a tilted box it goes to one side.
    s = SplashSimulation([[(0, 1), (0, 0.5)]], [(0, 1), (0, 1)], 0.1)
    s.run(4)
    near(s.level(), 0.5, 0.06)
    s.tilt = 40
    s.run(4)
    assert sum(x for x, _ in s.positions) / 50 > 0.55
    s.tilt = 0
    s._hold(0, [0.5, 0.2])
    s.run(0.1)
    s._hold(0, [0.6, 0.2])
    s.run(0.02)
    assert max(v[0] for v in s.velocities) > 0.5
    s = SplashSimulation([[(0, 0.4), (0, 0.4), (0, 0.8)]], [(0, 0.8), (0, 0.4), (0, 1)], 0.1, stickiness=5)
    s.run(1.5)
    near(s.level(), 0.4, 0.1)
    raises(ValueError, SplashSimulation, [[(0, 5), (0, 1)]])
    raises(ValueError, SplashSimulation, [[(0, 1), (0, 1)]], spacing=1e-4)


def middle(s, where=lambda x, y: True):
    """The middle of the energy of light, where the magnetic field counts as much as the electric one."""
    found = [(s._index[k] ** 2 * s._state[k] ** 2, p) for k, p in enumerate(s._middles()) if where(*p)]
    total = sum(e for e, _ in found)
    return [sum(e * p[d] for e, p in found) / total for d in (0, 1)]


def test_light():
    # A flash goes 0.2998 um in a fs, and 1.5 times slower in glass.
    for index in (1, 1.5):
        s = LightSimulation(lambda x, y: index, size=(12, 0.15), cells=240, pulse=5, edges="around", wavelength=0.9)
        first = middle(s.run("22 fs"))[0]
        near((middle(s.run("10 fs"))[0] - first) / 10, 0.299792458 / index, 0.006)
    near(s.time, 32e-15, 1e-25)
    # A flat wave has the strength and the brightness 1.
    s = LightSimulation(size=(6, 0.15), cells=120, edges="around", wavelength=0.9)
    s.run("60 fs")
    near(s.brightness(4, 0.07), 1, 0.03)
    # Nothing gets lost between mirrors, and all of it goes through open edges.
    s = LightSimulation(size=(3, 3), cells=50, light="point", at=(1, 1), pulse=1.5, edges="mirrors", wavelength=0.8)
    before = s.run("12 fs").energy()
    near(s.run("30 fs").energy() / before, 1, 0.05)
    s = LightSimulation(size=(3, 3), cells=50, light="point", at=(1, 1), pulse=1.5, wavelength=0.8)
    assert s.run("40 fs").energy() < 1e-4 * before
    # The mouse draws, and it's gone after a new start.
    s = LightSimulation(cells=240)
    s._hold(0, [6, 4])
    s.run("0.2 fs")
    assert max(s._index) == 1.5 and max(s.start_again()._index) == 1
    s.mouse = "light"
    s._hold(0, [3, 2])
    s.run("0.2 fs")
    assert s._lights[0][1] == [3, 2]
    raises(ValueError, s.run, 40)
    raises(ValueError, LightSimulation, cells=60)
    raises(ValueError, LightSimulation, lambda x, y: 0.5)
    raises(ValueError, LightSimulation, light="lamp")
    raises(ValueError, s.add_light, "beam", (20, 1))
    raises(ValueError, s.put, lambda x, y: x > 50)
    if not Drawer:
        return
    # Behind two slits it is dark where one way is half a wave longer, and bright again where it is a whole one.
    s = LightSimulation.double_slit(2, 0.4)
    s.run("80 fs")

    def bright(longer):
        low, high = 0.0, 3.9
        for _ in range(40):
            y = (low + high) / 2
            low, high = (y, high) if math.hypot(5.85, y + 1) - math.hypot(5.85, y - 1) < longer else (low, y)
        return s.brightness(8, 4 + low)
    assert bright(0.3) < 0.1 * bright(0) and bright(0.6) > 5 * bright(0.3)
    # A beam that goes into glass at 40 degrees goes on at 25.4 degrees there.
    s = LightSimulation(lambda x, y: 1.5 if x > 4 else 1, light="beam", at=(1.2, 1.8), angle=40, width=1)
    s.run("70 fs")
    heights = []
    for x in (5, 7):
        found = [(s.brightness(x, y / 20) ** 2, y / 20) for y in range(10, 150)]
        heights.append(sum(b * y for b, y in found) / sum(b for b, _ in found))
    near(math.degrees(math.atan2(heights[1] - heights[0], 2)), 25.37, 1)
    # A lens makes it brightest about where it should.
    s = LightSimulation.lens(4)
    s.run("90 fs")
    assert 6.3 < max((s.brightness(x / 10, 4), x / 10) for x in range(52, 110))[1] < 7.7


def test_charges():
    # Two opposite charges go around each other like planets: here the period is 2*pi*sqrt(1/2).
    s = ChargeSimulation([1, -1], [(-0.5, 0), (0.5, 0)], [(0, -math.sqrt(0.5)), (0, math.sqrt(0.5))])
    before = s.energy()
    s.run(2 * math.pi * math.sqrt(0.5))
    near(s.positions[0], (-0.5, 0), 0.01)
    near(s.energy(), before, 1e-4)
    # In a magnetic field in space it goes along the field in a spiral.
    s = ChargeSimulation(2, [(0, 0, 0)], [(1, 0, 0.5)], masses=3, magnetic=(0, 0, 4))
    s.run(2 * math.pi * 3 / 8)
    near(s.positions[0], (0, 0, 0.375 * math.pi), 1e-9)
    s.magnetism = 0
    s.start_again().run(1)
    near(s.positions[0], (1, 0, 0.5), 1e-9)
    # Two charges in a bowl rest where the push is as strong as the pull: 1/(2*a)^2 = a.
    s = ChargeSimulation(1, [(0.5, 0.1), (-0.6, 0)], [(0, 0)] * 2, electric=lambda t, x, y: (-x, -y), drag=2, pace=4)
    s.run(20)
    near(math.dist(*s.positions), 2 * 0.25 ** (1 / 3), 1e-3)
    # In a bottle it turns back where the field is 0.8^-2 times as strong, and it never gets faster.
    s = ChargeSimulation(1, [(0.1, 0, 0)], [(0, 0.8, 0.6)], strength=0, pace=10,
                         magnetic=lambda t, x, y, z: (-10 * x * z, -10 * y * z, 40 + 10 * z ** 2))
    far = 0
    for _ in range(50):
        s.run(0.1)
        far = max(far, s.positions[0][2])
    near(far, 1.5, 0.05)
    near(s.kinetic_energy(), 0.5, 1e-9)
    # Walls, fixed ones, and a mouse that drags.
    s = ChargeSimulation([1, 1], [(1, 1), (2, 2)], [(1, 0.3), (0, 0)], fixed=[1], box=[(0, 3), (0, 3)], potential=True)
    s.run(10)
    assert s.positions[1] == (2, 2) and all(0 <= v <= 3 for v in s.positions[0])
    s._hold(0, [0.5, 0.5])
    s.run(0.1)
    near(s.positions[0], (0.5, 0.5), 1e-9)
    faster = ChargeSimulation.cyclotron()
    faster.run(6)
    assert faster._fastest() > 2 and len(ChargeSimulation.trap(3).run(1).positions) == 3
    raises(ValueError, ChargeSimulation, 1, [(0, 0), (0, 0)], [(0, 0)] * 2)
    raises(ValueError, ChargeSimulation, 1, [(0, 0)], [(0, 0)], electric=lambda t, x, y: x)
    raises(ValueError, ChargeSimulation, [1, 2], [(0, 0)], [(0, 0)])


def test_magnets():
    # A compass swings with the period 2*pi*sqrt(moment of inertia/(moment*field)).
    s = MagnetSimulation([(0, 0)], 92, moments=2, radii=0.5, masses=3, fixed="all", field=(0, 5), drag=0)
    s.run(2 * math.pi * math.sqrt(3 / 12 / 10))
    near(s.angles[0], 92, 0.01)
    near(MagnetSimulation([(1, 1)], 0, moments=3).field(3, 1), (6 / 8, 0), 1e-12)
    near(MagnetSimulation([(1, 1)], 0, moments=3).field(1, 3), (-3 / 8, 0), 1e-12)
    # The energy stays the same without drag.
    s = MagnetSimulation([(0, 0), (1.5, 0.2), (0.3, 1.6)], [10, 100, 250], drag=0)
    before = s.energy()
    s.run(5)
    near(s.energy(), before, 0.01)
    # With it, two magnets end in one line, and touch.
    s = MagnetSimulation([(0, 0), (1.6, 0.5)], [90, 45], drag=2)
    s.run(60)
    (a, b), (p, q) = s.angles, s.positions
    along = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
    near([math.cos(math.radians(a - b)), abs(math.cos(math.radians(a - along)))], [1, 1], 1e-3)
    near(math.dist(p, q), 1, 0.02)
    near(s.order(), 1, 1e-3)
    s._hold(0, [0, 3])
    s.run(2)
    near(s.positions[0], (0, 3), 1e-6)
    s = MagnetSimulation.chain(6)
    s.run(1)
    assert all(0 < v < s._box[1] for p in s.positions for v in p)
    raises(ValueError, MagnetSimulation, [(0, 0), (0, 0)])
    raises(ValueError, MagnetSimulation, [(0, 0)], fixed=[3])


def test_circuits():
    # Resistors share the voltage, and wires bring the current back.
    c = CircuitSimulation([("battery", (0, 0), (0, 2), "9 V"), ("resistor", (0, 2), (2, 2), "1 kohm"), ("resistor", (2, 2), (2, 0), 2000),
                           ("resistor", (3, 2), (3, 0), 2000), ("wire", (2, 2), (3, 2)), ("wire", (0, 0), (3, 0))])
    near([c.voltage("R1"), c.voltage((2, 2)), c.voltage((0, 2), (2, 2)), c.current("R3")], [4.5, 4.5, 4.5, 0.00225], 1e-6)
    near(sum(c.power(name) for name in ("B1", "R1", "R2", "R3")), 0, 1e-9)
    # The pieces of wire: over to R3, and back below both, where the wire is split at (2, 0).
    near(sorted(map(abs, c._along()[:3])), [0.00225, 0.00225, 0.0045], 1e-9)
    # A capacitor, an inductor, and both together without a resistor.
    c = CircuitSimulation([("battery", (0, 0), (0, 1), 9), ("resistor", (0, 1), (1, 1), 1000), ("capacitor", (1, 1), (0, 0), 1e-6)])
    near(c.run("2 ms").voltage("C1"), 9 * (1 - math.exp(-2)), 1e-4)
    near(c.start_again().run("1 ms").current("C1"), 0.009 * math.exp(-1), 1e-7)
    c = CircuitSimulation([("battery", (0, 0), (0, 1), 9), ("resistor", (0, 1), (1, 1), 10), ("inductor", (1, 1), (0, 0), "100 mH")])
    near(c.run("10 ms").current("L1"), 0.9 * (1 - math.exp(-1)), 1e-5)
    c = CircuitSimulation([("capacitor", (0, 0), (0, 1), 1e-4, 5), ("inductor", (0, 1), (0, 0), 0.25)])
    before = c.energy()
    c.run(5 * 2 * math.pi * 0.005)
    near([c.voltage("C1"), c.energy() / before], [5, 1], 0.003)
    # Alternating current: the highest one is voltage/sqrt(R^2 + (w*L - 1/(w*C))^2).
    c = CircuitSimulation([("source", (0, 0), (0, 1), 10, 50), ("resistor", (0, 1), (1, 1), "R"), ("inductor", (1, 1), (2, 1), 0.2),
                           ("capacitor", (2, 1), (0, 0), 2e-5)], R=50)
    w = 100 * math.pi
    c.run("300 ms")
    highest = max(abs(c.run("0.1 ms").current("R1")) for _ in range(200))
    near(highest, 10 / math.hypot(50, w * 0.2 - 1 / (w * 2e-5)), 2e-4)
    c.R = 1e6
    assert abs(c.run("200 ms").current("R1")) < 1.1e-5
    # Waves with corners.
    c = CircuitSimulation([("square", (0, 0), (0, 1), 5, 2), ("triangle", (0, 0), (1, 1), 4, 1), ("resistor", (0, 1), (1, 1), 1)])
    near([v for _ in range(4) for v in (c.run(0.125).voltage("S1"), c.voltage("S2"))], [5, 2, 5, 4, -5, 2, -5, 0], 1e-4)
    # A transformer with twice the windings, and four times the inductance, gives twice the voltage.
    c = CircuitSimulation([("source", (0, 0), (0, 2), 10, 50), ("transformer", (0, 2), (0, 0), (2, 2), (2, 0), 10, 40), ("resistor", (2, 2), (2, 0), 1e5)])
    near(max(c.run("0.1 ms").voltage("R1") for _ in range(200)), 20, 0.05)
    # Switches and buttons.
    c = CircuitSimulation.lamps().run(0.1)
    near([c.power("LA1") * 4, c.power("LA3"), c.power("LA4")], [0.9, 0.9, 0], 1e-4)
    near(c.flip("SW3").power("LA4"), 0.9, 1e-4)
    c = CircuitSimulation.charging().run(5)
    c._hold(0, [4, 1.5])
    assert c.run(1).voltage("C1") < 0.6
    c._hold(0, None)
    assert c.run(5).voltage("C1") > 8.9
    # Things that aren't straight: diodes, transistors, and an amplifier.
    c = CircuitSimulation([("battery", (0, 0), (0, 1), 5), ("resistor", (0, 1), (1, 1), 430), ("diode", (1, 1), (0, 0))])
    near([c.voltage("D1"), c.current("D1")], [0.7, 0.01], 1e-5)
    c = CircuitSimulation([("battery", (0, 0), (0, 1), 9), ("resistor", (0, 1), (1, 1), 390), ("zener", (0, 0), (1, 1), 5.1)])
    near(c.voltage((1, 1)), 5.1, 0.001)
    c = CircuitSimulation([("battery", (0, 0), (0, 3), 9), ("resistor", (0, 3), (2, 3), 1000), ("resistor", (0, 3), (1, 1), 1e6),
                           ("npn", (1, 1), (2, 3), (0, 0), 150)]).run(1)
    near(c.current("Q1") / c.current("R2"), 150, 0.01)
    c = CircuitSimulation([("battery", (0, 0), (0, 3), 5), ("resistor", (0, 3), (2, 3), 1000), ("nmos", (0, 3), (2, 3), (0, 0), 2)]).run(1)
    near(c.current("Q1"), 0.05 * (3 - c.voltage("Q1") / 2) * c.voltage("Q1"), 1e-6)
    c = CircuitSimulation.amplifier(5)
    c.run("2.5 ms")
    near(c.voltage("R3"), 5, 0.01)
    c.R = 20000
    near(c.start_again().run("2.5 ms").voltage("R3"), 15, 1e-3)
    c = CircuitSimulation.nand()
    lights = []
    for name in ("SW1", "SW2", "SW1", "SW2"):
        lights.append(c.run(0.1).current("D1") > 0.005)
        c.flip(name)
    assert lights == [True, True, False, True]
    # It blinks. Each base goes down as far as the other side did, and then up to about 0.55 volts, on its way to 6.
    c, flips, last = CircuitSimulation.blinker().run(3), [], None
    for k in range(600):
        now = c.run(0.01).voltage("Q1") > 2
        if now and last is False:
            flips.append(c.time)
        last = now
    near((flips[-1] - flips[0]) / (len(flips) - 1), 2 * 47000 * 22e-6 * math.log((6 + 3.7) / (6 - 0.55)), 0.05)
    # A diode keeps the output of a bridge above 0.
    c = CircuitSimulation.rectifier()
    c.flip("SW1")
    near(max(c.run("0.1 ms").voltage("R1") for _ in range(200)), 12 - 2 * 0.7, 0.2)
    assert min(c.run("0.1 ms").voltage("R1") for _ in range(200)) > -0.01
    for wrong in ([("resistor", (0, 0))], [("resistor", (0, 0), (0, 0))], [("thing", (0, 0), (1, 0))], [("resistor", (0, 0), (1, 0), -5)],
                  [("battery", (0, 0), (1, 0)), ("wire", (0, 0), (1, 0))], [("amplifier", (0, 0), (0, 1), (1, 0))], [("lamp", (0, 0), (1, 0), 1, 2)]):
        raises(ValueError, CircuitSimulation, wrong)
    raises(ValueError, c.flip, "R1")
    raises(ValueError, c.voltage, (0.5, 0.5))
    raises(ValueError, c.chart, "voltage R9")


def test_solids():
    # A strip that is pulled: the stress in the middle is the stiffness times how far it's stretched there, and it gets thinner by a third of that.
    s = SolidSimulation([(0, 1), (0, 0.2)], material="rubber", points=20, drag=40, fixed=lambda x, y: x < 0.06,
                        pulled=[(lambda x, y: x > 0.94, (0.01, 0))])
    s.run(1)
    first = [tuple(s._first[k:k + 2]) for k in range(0, len(s._first), 2)]
    a, b = (min(range(len(first)), key=lambda k: math.dist(first[k], (x, 0.1))) for x in (0.3, 0.7))
    strain = (s.positions[b][0] - s.positions[a][0]) / (first[b][0] - first[a][0]) - 1
    near(s.force() / 0.2 / 2e6 / strain, 1, 0.02)
    near(sorted(s.stress)[len(first) // 2] / 2e6 / strain, 1, 0.02)
    column = [k for k, p in enumerate(first) if abs(p[0] - 0.5) < 0.03]
    low, high = min(column, key=lambda k: first[k][1]), max(column, key=lambda k: first[k][1])
    near((1 - (s.positions[high][1] - s.positions[low][1]) / 0.2) / strain, 1 / 3, 0.02)
    # A beam that bends under its weight sags by 3*density*g*L^4/(2*E*h^2).
    s = SolidSimulation([(0, 2), (0, 0.2)], stiffness=2e8, points=40, gravity=9.8, drag=30, fixed=lambda x, y: x < 0.06)
    s.run(0.5)
    long = 2 - 0.05                              # from the last point that is held
    near(max(b - y for (_, b), (_, y) in zip(first_places(s), s.positions)) / (3 * 1000 * 9.8 * long ** 4 / (2 * 2e8 * 0.2 ** 2)), 1, 0.06)
    # Without anything that takes energy it stays the same.
    s = SolidSimulation([(0, 1), (0, 0.5)], points=8, damping=0, gravity=1, velocity=(1, 2), fixed=lambda x, y: x < 0.01)
    before = s.energy()
    s.run(0.5)
    near(s.energy() / before, 1, 1e-3)
    assert s.kinetic_energy() > 0 and len(s.velocities) == len(s.positions)
    # Clay stays longer, and jelly doesn't.
    for material, stays in (("clay", True), ("jelly", False)):
        s = SolidSimulation([(0, 1), (0, 0.2)], material=material, stiffness=1e6, density=1000, points=12, drag=20,
                            fixed=lambda x, y: x < 0.01, pulled=[(lambda x, y: x > 0.99, (0.1, 0))])
        s.run(1)
        for own, _ in s._pulls:
            for k in own:
                s._held_by[k] = 0.0              # let go
        s._pulls = []
        s.run(0.7)
        longer = max(x for x, _ in s.positions) - max(x for x, _ in first_places(s))
        assert (longer > 0.05) == stays, longer
    # A crack starts at the end of the cut, and goes all the way through.
    s = SolidSimulation.crack(24)
    assert s.pieces() == 1
    cut = s.broken()
    bonds = [k for k, row in enumerate(s._each_bond()) if row[4]]
    x = first_places(s)
    while s.broken() == cut and s.time < 2:
        s.run(0.02)
    rows = list(s._each_bond())
    new = [rows[k] for k in bonds if not rows[k][4]]
    near([(x[i][d] + x[j][d]) / 2 for i, j, *_ in new[:1] for d in (0, 1)], (0.65, 1), 0.3)
    s.run(1.5)
    rows = list(s._each_bond())
    assert max(x[rows[k][0]][0] for k in bonds if not rows[k][4]) > 2.7
    s.start_again()
    assert s.broken() == cut and s.pieces() == 1
    s = SolidSimulation.shatter(points=14).run(0.4)
    assert s.broken() > 10 and all(y > -0.05 for _, y in s.positions)
    s = SolidSimulation([(0, 1), (0, 1)], points=6)
    s._hold(0, [-0.5, 0])
    s.run(1)
    near(s.positions[0], (-0.5, 0), 1e-3)
    raises(ValueError, SolidSimulation, material="cheese")
    raises(ValueError, SolidSimulation, lambda x, y: x > 5, [(0, 1), (0, 1)])
    raises(ValueError, SolidSimulation, lambda x, y: True)
    raises(ValueError, SolidSimulation, fixed=lambda x, y: x > 50)


def first_places(s):
    return [tuple(s._first[k:k + 2]) for k in range(0, len(s._first), 2)]


def test_cloth():
    # It falls like everything else, and with air it stops to get faster: then air*v^2/2 is the weight of a square meter.
    s = ClothSimulation((1, 1), 6, "nothing", lying=True, air=0, drag=0).run(0.5)
    near([p[2] for p in s.positions], [-9.80665 / 8] * 36, 2e-3)
    s = ClothSimulation((1, 1), 6, "nothing", lying=True, mass=0.1, drag=0).run(2)
    near(sum(v[2] for v in s.velocities) / 36, -math.sqrt(2 * 0.1 * 9.80665 / 1.2), 0.02)
    # A strip between two points hangs like cosh. It is 1 long, with 0.8 between the ends.
    s = ClothSimulation((1, 0.1), 21, lambda u, v: u in (0, 1), lying=True, drag=4, air=0, bending=1e-4)
    for k in range(0, len(s._state) // 2, 3):
        x = s._state[k]
        s._state[k], s._state[k + 2] = 0.8 * x, 2.4 * x * x - 0.6
    s.run(3)
    low, high = 0.1, 5.0
    for _ in range(60):
        a = (low + high) / 2
        low, high = (a, high) if 2 * a * math.sinh(0.4 / a) > 1 else (low, a)
    near(-min(z for _, _, z in s.positions), a * (math.cosh(0.4 / a) - 1), 0.005)
    assert s.stretch() < 0.01
    # It lies on the ball and on the floor, and doesn't go through.
    s = ClothSimulation.tablecloth(16).run(1.5)
    assert all(math.dist(p, (0, 0, 0.7)) > 0.499 and p[2] > -1e-9 for p in s.positions)
    assert s.kinetic_energy() < 0.5 and s.torn() == 0 and s.energy() > 0
    # The wind pushes, and pulling hard tears.
    s = ClothSimulation((1, 1), 8, wind=(0, 6, 0)).run(1)
    assert min(p[1] for p in s.positions[:8]) > 0.2
    s = ClothSimulation.tearing(points=16)
    whole = len(s._faces())
    s.run(1.2)
    assert s.torn() > 0 and len(s._faces()) < whole
    near(s.balls[0][0], (0.1, 0.8, 1.1), 1e-6)
    s.start_again()
    assert s.torn() == 0 and len(s._faces()) == whole
    s = ClothSimulation.curtain(24)
    s._hold(len(s.positions), [0, 0.5, 0.7])                     # the ball
    s.run(0.5)
    near(s.balls[0][0], (0, 0.5, 0.7), 1e-9)
    s._hold(0, None)
    s = ClothSimulation((1, 1), 8)
    s._hold(0, [-0.6, -0.4, 0.2])
    s.run(0.5)
    near(s.positions[0], (-0.6, -0.4, 0.2), 1e-9)
    raises(ValueError, ClothSimulation, fixed="somewhere")
    raises(ValueError, ClothSimulation, (1, 0))
    raises(ValueError, ClothSimulation, folds=20)


def test_atoms():
    s = AtomSimulation(60, 0.3, bath=0)
    before = s.energy()
    s.run(5)
    near(s.energy(), before, 0.02)
    near([sum(v[d] for v in s.velocities) for d in (0, 1)], [0, 0], 1e-9)
    # Two of them are 2^(1/6) apart when they rest, and have the energy -1, up to what is cut off far away.
    s = AtomSimulation([(5, 5), (6.3, 5)], 0, bath=20).run(10)
    near(math.dist(*s.positions), 2 ** (1 / 6), 0.01)
    near(s.potential_energy(), -1, 0.1)
    near(s.neighbors(), [1, 1], 0)
    # They take on the temperature around them. A cold crystal has 6 neighbors in a plane and 12 in space.
    s = AtomSimulation(100, 0.05, around=0.2, bath=2).run(8)
    near(s.measured_temperature(), 0.2, 0.05)
    assert max(s.neighbors()) == 6 and s.order() > 0.6
    assert max(AtomSimulation(60, 0, dimensions=3).neighbors()) == 12
    s.temperature = 1
    assert s.run(15).order() < 0.5
    # Those that are apart at first meet, which sets energy free.
    s = AtomSimulation(60, 0.3, start="scattered", box=[(0, 14), (0, 14)])
    before = s.potential_energy()
    assert s.run(15).potential_energy() < before - 20
    s = AtomSimulation([(3, 3), (8, 8)], 0)
    s._hold(0, [5, 4])
    s.run(2)
    near(s.positions[0], (5, 4), 1e-9)
    for show in ("energy", "order", "direction", "speed"):
        s = AtomSimulation(30, show=show)
        assert len(s._values()) == 30
    s = AtomSimulation(60, 0, gravity=0.1, box=[(0, 12), (0, 12)])
    assert max(y for _, y in s.positions) < 7
    raises(ValueError, AtomSimulation, 100, box=[(0, 5), (0, 5)])
    raises(ValueError, AtomSimulation, 10, dimensions=3, show="direction")
    raises(ValueError, AtomSimulation, start="melted")
    raises(ValueError, AtomSimulation, 4, dimensions=4)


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
    solid = array("d", [1.0 if (k % 12 - 4) ** 2 + (k // 12 - 4) ** 2 < 5 else 0.0 for k in range(120)])
    keeps = array("d", [1.0 if k == 26 else math.nan for k in range(120)]).tobytes()
    air = kernels.flow_start(some(120, 0.05), some(120, 0.05)) + array("d", [0.0 if v else rng.random() for v in solid]).tobytes()
    jobs += [("run_flow", (air, 12, solid.tobytes(), keeps, across, up, (0.01, 0.1, 0.07, 1e-5, 0, 1e-4, 0.5, 0.01, 0.001), 20, 0))
             for across in range(3) for up in range(3)]
    ground = array("d", [0.02 * (k % 10) + 0.1 * rng.random() for k in range(80)])
    water = array("d", [max(0.0, 0.3 * rng.random() - 0.02 * (k % 10)) for k in range(80)] + [0.0] * 160).tobytes()
    jobs += [("run_water", (water, 10, ground.tobytes(), 0.1, 0.12, 9.8, 0.1, edge, 0.4, 0.45, 0)) for edge in (0, 1)]
    for d in (2, 3):
        wide = 6 if d == 2 else 4
        drops = array("d", [(v + 0.5 + 0.01 * rng.random()) * 0.1 for k in range(48)
                            for v in ((k % wide, k // wide) if d == 2 else (k % wide, k // wide % wide, k // wide ** 2))])
        jobs.append(("run_splash", (drops.tobytes() + bytes(8 * len(drops)), d, 0.1, 2.0, array("d", [0.0] * (d - 1) + [-9.8]).tobytes(),
                                    array("d", [0, 1.2] * d).tobytes(), 0.2, 0.008, 0)))
    for what in range(4):
        near([v for v in kernels._numbers(kernels.flow_field(air, 12, solid.tobytes(), what)) if v == v],
             [v for v in kernels._numbers(kernels._flow_field(air, 12, solid.tobytes(), what)) if v == v], 1e-12)
    index = array("d", [rng.choice([1, 1.5, 0]) if 300 < k < 600 else 1.0 for k in range(1020)]).tobytes()
    lamps = [array("d", v).tobytes() for v in ([205, 610], [1, 0.5], [0, 1])]
    jobs += [("run_light", (bytes(8 * 8160), 34, index, all_(0.02, 1020), sides, (0.7, 0.4, 0.3, 2.0, 15.0, width, 0.99), *lamps, 25, 0))
             for sides, width in ((0, 8.0), (3, 0.0), (5, 0.0))]
    for d in (2, 3):
        given = d, array("d", [1, -1, 0.5, 1, -2, 1]).tobytes(), all_(1.5, 6), array("d", [0, 1, 0, 0, 0, 0]).tobytes(), 1.0, 0.3
        jobs += [("run_charges", (some(12 * d), *given, 0.1, some(d), some(3), array("d", [-1, 1] * d).tobytes(), 1.0, 0.05, 0)),
                 ("run_charges", (some(12 * d), *given, 0.1, some(6 * d), some(18), b"", 1.0, 0.05, 0))]
        state, charges, (strength, soft) = some(12 * d), given[1], given[4:]
        near(kernels.charges_energy(state, d, charges, strength, soft), kernels._charges_energy(state, d, charges, strength, soft), 1e-12)
        near(*[list(kernels._numbers(f(state, d, charges, strength, soft, bytes(8 * d)))) for f in
               (kernels.charges_potential, kernels._charges_potential)], 1e-12)
    magnets = array("d", [v for k in range(6) for v in (k % 3 * 1.2 + 1, k // 3 * 1.3 + 1, rng.uniform(0, 6))]).tobytes() + some(18, 0.2)
    given = (all_(1, 6), all_(1, 6), all_(0.1, 6), all_(0.4, 6), array("d", [0, 1, 2, 0, 0, 0]).tobytes(), (1.0, 0.1, 0.2, 0.1),
             array("d", [0, 5, 0, 4]).tobytes())
    jobs.append(("run_magnets", (magnets, given, 0.5, 0.05, 0)))
    near(kernels.magnets_energy(magnets, given), kernels._magnets_energy(magnets, given), 1e-12)
    near(*[list(kernels._numbers(f(magnets, given, all_(3.3, 2)))) for f in (kernels.magnets_field, kernels._magnets_field)], 1e-12)
    for made in ("resonance", "rectifier", "blinker", "amplifier", "nand"):
        c = getattr(CircuitSimulation, made)()
        rows = array("d", [v for row in c._rows()[0] for v in row]).tobytes()
        jobs.append(("run_circuit", (c._state.tobytes(), rows, c._count, c._branches, 0.0, 2 * c._pace, c._pace / 100, 1e-3, 0)))
    for s, t in ((SolidSimulation.shatter(points=10), 0.1), (SolidSimulation.necking(16), 0.1), (SolidSimulation.crack(12), 0.1)):
        jobs.append(("run_solid", (s._state.tobytes(), s._given(), t, 0.5, 0)))
        near(*[list(kernels._numbers(f(s._state.tobytes(), s._given(), 1000.0))) for f in (kernels.solid_stress, kernels._solid_stress)], 1e-6)
    s = ClothSimulation((1, 1), 7, "corners", tears=0.01, floor=0)
    jobs.append(("run_cloth", (s._state.tobytes(), s._masses.tobytes(), s._fixed.tobytes(), s._links.tobytes(), s._faces().tobytes(), (3.0, 9.0, 1.0),
                               (1.2, 0.1, 9.8, 0.0, 0.01, 0.3), array("d", [0, 0.1, 0.5, 0.2, 0.5, 1, 0]).tobytes(), 0.2, 0.002, 0)))
    for d in (2, 3):
        s = AtomSimulation(30, 0.5, dimensions=d)
        jobs.append(("run_atoms", (s._state.tobytes(), d, s._box.tobytes(), 0.1, 0.4, 0.5, 3, 0.5, 0.005, 0)))
        near(*[list(kernels._numbers(f(s._state.tobytes(), d))) for f in (kernels.atoms_around, kernels._atoms_around)], 1e-9)
    for name, given in jobs:
        fast, slow = getattr(kernels, name)(*given), getattr(kernels, "_" + name)(*given)
        # A blinking circuit has moments where the last digits matter.
        near(list(kernels._numbers(fast[1])), list(kernels._numbers(slow[1])), 1e-4 if name == "run_circuit" else 1e-9)
        if name in ("run_solid", "run_cloth"):
            near(list(kernels._numbers(fast[2])), list(kernels._numbers(slow[2])), 1e-9)
            assert name == "run_solid" or min(kernels._numbers(fast[2])) < 0      # something tore
        else:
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
               HeatSimulation.heat_sink().plot, GasSimulation.mixing(20).plot, RandomWalkSimulation(5).plot,
               FlowSimulation.wind_tunnel("wing", cells=100).plot, WaterSimulation.island(cells=40).plot, SplashSimulation.dam_break(3, 0.2).plot,
               LightSimulation.fiber().plot, ChargeSimulation.bottle(3).plot, MagnetSimulation.pair().plot, CircuitSimulation.blinker().plot,
               SolidSimulation.crack(20).plot, ClothSimulation.tearing(points=12).plot, AtomSimulation.freezing(60).plot,
               ChargeSimulation([1, -1], [(0, 0), (1, 0)], [(0, 0)] * 2, potential=True, softening=0.1).plot)


def ready_ones():
    """One of each kind of simulation that is ready to use, small ones."""
    small = {"n": 40, "points": 20, "cells": 60}
    for name in dir(ashmath.simulations):
        kind = getattr(ashmath.simulations, name)
        if not (isinstance(kind, type) and issubclass(kind, Simulation)) or name == "AccretionDiskSimulation":
            continue
        for make in [k for k, f in vars(kind).items() if isinstance(f, classmethod) and k[0] != "_"][:2]:
            f = getattr(kind, make)
            given = {k: v for k, v in small.items() if k in inspect.signature(f).parameters and not name.startswith("Light")}
            yield f"{name}.{make}", f(**(dict(speed=20, angle=45) if make == "projectile" else given))


def test_inputs():
    """All numbers that a simulation was made with can change while it runs."""
    if not Drawer:                               # plots need the C++ core
        return
    for name, s in ready_ones():
        s.settings(title="mine", theme="dark")
        sliders = s.plot.sliders
        s._go(s._pace / 60)
        before, time = {k: getattr(s, k) for k in s._kept}, s.time
        inputs.change_inputs(s, {})                               # nothing new, so it goes on where it was
        assert s.time == time and all(inputs._same(v, getattr(s, k)) for k, v in before.items()), name
        assert set(s.inputs) <= set(sliders) | {"speed"} and s.plot._settings["title"] == "mine", name
        tried = 0
        for one in list(s._inputs)[:6]:
            new, was = one.value + 1 if one.whole else one.value * 1.1 or 0.1, s.inputs
            try:
                assert s.change(**{one.name: new}) is s
            except ValueError:
                assert s.inputs == was, (name, one.name)
                continue
            assert abs(s.inputs[one.name] - new) < 1e-9 and sliders[one.name].value == s.inputs[one.name], (name, one.name)
            s._go(s._pace / 60)
            assert all(layer.about() and layer.now() is not None for layer in s.plot.layers if hasattr(layer, "now"))
            tried += 1
        assert tried, name


def test_changes():
    if not Drawer:                               # plots need the C++ core
        return
    s = PendulumSimulation([90, 120], lengths=[1, 0.5]).run(1)
    other = PendulumSimulation([90, 120], lengths=[1, 0.5], masses=3)
    plot, slider = s.plot, s.plot.sliders["masses"]
    s.gravity = 3
    angles = s.angles
    s.change(masses=3)                                      # a mass doesn't change the start, so it goes on
    assert (s.time, s.angles, s.gravity, s.plot, slider.value) == (1, angles, 3, plot, 3)
    s.change(gravity=9.80665).start_again().run(1)
    assert s.angles == other.run(1).angles
    s.change(angles_0=45)                                   # but this does
    assert s.time == 0 and near(s.angles, [45, 120], 1e-9) is None
    plot.sliders["angles_1"].value = 10                     # as code from the page does it
    near(s.angles, [45, 10], 1e-9)
    for wrong in ({"lengths_1": 0}, {"mass": 1}, {"copies": 0}, {"masses": 2, "lengths_0": -1}):
        before = s.inputs
        raises(ValueError, s.change, **wrong)
        assert s.inputs == before and s.run(0.1).time > 0 and s.start_again()
    # the page moves a slider, first to something that can't be
    page = _Asked(plot)
    page._use({"lengths_1": 0.0})
    assert "lengths_1 stays at 0.5" in page.wrong and s.inputs["lengths_1"] == 0.5
    page._use({"lengths_1": 0.25})
    assert page.wrong == "" and s.inputs["lengths_1"] == 0.25 and s._lengths[1] == 0.25
    # your own layers and styles stay
    s = SpringSimulation([(0, 0), (0, -1)], [(0, 1)], gravity="9.8 m/s^2", masses="2 kg")
    mine = s.plot.points([(1, 1)])
    s.plot.layers[-2].style(size=30)
    s.change(masses=5, springs_0_length=2) if "springs_0_length" in s.inputs else s.change(masses=5)
    assert mine in s.plot.layers and s.plot.layers[-2]._style["size"] == 30 and list(s._masses) == [5, 5]
    # ready ones: their own numbers, and those that they give the class
    s = SpringSimulation.weight(mass=1)
    s.change(damping=0.5, mass=2)
    assert list(s._masses) == [2, 2] and s._damping == 0.5
    s = GasSimulation.mixing(n=30)
    assert len(s.change(n=20).positions) == 40 and s.inputs["n"] == 20
    # parts and things that were added later
    s = CircuitSimulation([("battery", (0, 0), (0, 2), 9), ("resistor", (0, 2), (2, 2), 100)])
    s.add("resistor", (2, 2), (2, 0), 50).add("wire", (2, 0), (0, 0)).run(1)
    assert abs(s.change(R2_resistance=200, B1_voltage=6).run(1).current("R1") - 0.02) < 1e-6
    s = HeatSimulation(cells=20).put(lambda x, y: x < 0.5, temperature=80)
    assert s.change(put1_temperature=60).at(0.1, 0.1) == 60 and s.time == 0
    s = CustomSimulation(["x'' = -k*x - c*x'"], {"x": "1 m", "x'": "0 m/s"}, k=("4 1/s^2", 0, 9), c="0 1/s")
    s.run(1).k = 5
    s.change(start_x=2)
    assert s.time == 0 and s["x"] == Quantity("2 m") and s.k == 5
    assert RelativitySimulation.twins().change(speed=0.6).run(10).clock("traveler") == 8
    # what a function takes stays yours
    given = [[0, 0], [1, 0]]
    s = GravitySimulation([1, 1], given, [(0, 0), (0, 1)])
    s.change(positions_1_x=3)
    assert given == [[0, 0], [1, 0]] and s.positions[1] == (3, 0)
    raises(TypeError, PendulumSimulation)
    raises(TypeError, PendulumSimulation, [1], lengthz=3)


if __name__ == "__main__":
    run(globals())
