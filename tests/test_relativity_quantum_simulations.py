"""Simulations of black holes, of things near the speed of light, and of quantum waves, against exact answers."""

import json
import math
import random
import urllib.request
from array import array

from checks import method_examples, raises, run

from ashmath import AccretionDiskSimulation, BlackHole, BlackHoleSimulation, QuantumSimulation, RelativitySimulation
from ashmath.plotting.drawing import Drawer
from ashmath.simulations import kernels

HBAR, KINETIC = 0.6582119569509, 0.038099821161548            # eV fs, and hbar^2/(2*m) of an electron in eV nm^2


def near(ours, right, by=1e-6):
    ours, right = (list(v) if isinstance(v, (list, tuple, array)) else [v] for v in (ours, right))
    assert len(ours) == len(right)
    for a, b in zip(ours, right):
        assert float(a) == float(b) or abs(float(a) - float(b)) <= by * max(1, abs(float(b))), f"{a} is not {b}"


def test_examples_of_methods():
    for c in (BlackHoleSimulation, AccretionDiskSimulation, RelativitySimulation, QuantumSimulation):
        method_examples(c)


def test_orbits_of_black_holes():
    # Circles: how long they take, what a clock on them shows, and the energy are known, with a spin and without.
    for spin in (0, 0.9, -0.5):
        s = BlackHoleSimulation([(10, 0)], spin=spin)
        r = s.distances[0]
        once = 2 * math.pi * (r ** 1.5 + spin)
        near(s.energies[0], (1 - 2 / r + spin / r ** 1.5) / math.sqrt(1 - 3 / r + 2 * spin / r ** 1.5), 1e-9)
        if spin >= 0:
            near(s.energies[0], BlackHole(1, spin).orbital_energy(r), 1e-9)
        s.run(once)
        near(s.positions[0], (10, 0), 1e-5)
        near(s.clocks[0], once * math.sqrt(1 - 3 / r + 2 * spin / r ** 1.5) / (1 + spin / r ** 1.5), 1e-7)
    near(BlackHoleSimulation([(10, 0)], charge=0.6).run(300).distances, [10], 1e-6)
    # An ellipse turns, and its energy stays.
    s = BlackHoleSimulation.precession()
    e = s.energies[0]
    s.run(300)
    near(s.energies[0], e, 1e-8)
    assert not s.fallen[0]


def test_falling_into_black_holes():
    # From rest far away, in the time a clock on the body shows: it starts with v = sqrt(2/r).
    s = BlackHoleSimulation([(12, 0)], [(-math.sqrt(2 / 12), 0)])
    near(s.horizon, 2)
    s.run(20)
    near(s.clocks[0], math.sqrt(2) / 3 * (12 ** 1.5 - s.distances[0] ** 1.5), 0.02)
    assert s.run(100).fallen == [True]
    near(BlackHoleSimulation([(9, 0)], spin=0.6).horizon, 1.8)
    # Bodies that fall from rest go around the way the hole spins.
    s = BlackHoleSimulation([(8, 0)], [(0, 0)], spin=0.9).run(15)
    assert s.positions[0][1] > 0.02
    near(BlackHoleSimulation([(8, 0)], [(0, 0)]).run(15).positions[0][1], 0)


def test_light_around_black_holes():
    # Light goes around at the distance 3, and falls in if it would pass closer than sqrt(27).
    near(BlackHoleSimulation([(3, 0)], [(0, 1)], light=True).run(12).distances, [3], 1e-3)
    s = BlackHoleSimulation([(300, 5.1), (300, 5.3)], [(-1, 0)] * 2, light=True).run(330)
    assert s.fallen == [True, False]
    # Far away it bends by 4/b, and by 15*pi/4/b^2 more.
    s = BlackHoleSimulation([(3000, 100)], [(-1, 0)], light=True)
    s.run(6000)
    a = s.positions[0]
    s.run(3000)
    b = s.positions[0]
    near(-math.atan2(b[1] - a[1], a[0] - b[0]), 0.04 + 15 * math.pi / 4e4, 3e-5)


def test_mistakes_with_black_holes():
    raises(ValueError, BlackHoleSimulation, [(10, 0)], spin=1.5)
    raises(ValueError, BlackHoleSimulation, [(10, 0)], [(0, 1.2)])
    raises(ValueError, BlackHoleSimulation, [(1, 0)])
    raises(ValueError, BlackHoleSimulation, [(2.5, 0)])
    raises(ValueError, BlackHoleSimulation, [(10, 0)], light=True)
    raises(ValueError, BlackHoleSimulation.light_rays, 0)
    raises(ValueError, AccretionDiskSimulation, show="x-rays")
    raises(ValueError, AccretionDiskSimulation, cells=3)
    assert "ms" in str(BlackHoleSimulation([(10, 0)], mass="1000 Msun").run("5 ms"))


def test_disk():
    # From above, all light gets redder: for a circle at r by sqrt(1 - 3/r), so the most at the inner edge, 6.
    s = AccretionDiskSimulation(0, 0, cells=60, spots=0)
    low, high = s.frequencies()
    assert math.sqrt(1 - 3 / 6) - 0.01 < low < math.sqrt(1 - 3 / 7) and abs(high - math.sqrt(1 - 3 / 20)) < 0.01
    # From the side, the half that comes closer is bluer.
    s.inclination = 75
    low, high = s.frequencies()
    assert low < 0.6 and high > 1.1


def test_clocks_near_the_speed_of_light():
    s = RelativitySimulation.twins(0.6, 10).run(10)
    near([s.clock("at home"), s.clock("traveler")], [10, 8])
    s = RelativitySimulation().add_clock(1, 0.8, name="fast").run(3)
    near([s.clock("fast"), s.position("fast")[0]], [1.8, 3.4])
    s.frame = 0.8                                             # it comes along, and shows the same time as we do
    before = s.clock("fast"), s.position("fast")[0]
    s.run(2)
    near([s.clock("fast"), s.position("fast")[0]], [before[0] + 2, before[1]])


def test_lengths_and_flashes():
    s = RelativitySimulation.barn(0.8)
    near([s.length("ladder"), s.length("barn")], [3, 4])
    s.frame = 0.8
    near([s.length("ladder"), s.length("barn")], [5, 2.4])
    s = RelativitySimulation.train(0.6)
    near(s.when("front") - s.when("back"), 0)
    s.frame = 0.6
    near(s.when("front") - s.when("back"), -1.25 * 0.6 * 4)
    # A rod that comes towards us looks longer, by sqrt((1 + v)/(1 - v)), and one that goes away looks shorter.
    for start, by in ((-40, 3), (40, 1 / 3)):
        s = RelativitySimulation(view="seen").add_rod(1, start, 0.8, name="rod")
        s.run(5)
        near(s.length("rod"), by, 1e-6)
    # Light has the same speed for everybody.
    s = RelativitySimulation().add_light([(0, 0), (50, 0)], name="light")
    for frame in (0, 0.5, -0.9):
        s.frame, s.time = frame, 1.0
        a = s.position("light")[0]
        near(s.run(1).position("light")[0] - a, 1)


def test_mistakes_near_the_speed_of_light():
    raises(ValueError, RelativitySimulation, 1)
    raises(ValueError, RelativitySimulation, view="heard")
    raises(ValueError, RelativitySimulation().add_clock, 0, 1.1)
    raises(ValueError, RelativitySimulation().add_clock, path=[(0, 0), (1, 2)])
    raises(ValueError, RelativitySimulation().add_shape, [(0, 0)])
    raises(ValueError, RelativitySimulation.twins().clock, "nobody")
    raises(ValueError, RelativitySimulation.twins().add_clock, name="traveler")


def test_levels():
    s = QuantumSimulation(lambda x: x * x / 2, size=12, cells=400)
    w = math.sqrt(2 * KINETIC)                                # hbar*omega, in eV
    near([e / w for e in s.levels(4)], [0.5, 1.5, 2.5, 3.5], 1e-5)
    s = QuantumSimulation(size=2, cells=200)
    near([e / (KINETIC * math.pi ** 2 / 4) for e in s.levels(3)], [1, 4, 9], 1e-4)
    # A level stays as it is.
    s = QuantumSimulation(lambda x: x * x / 2, size=12, cells=200, level=2)
    near(s.energy(), 1.5 * w, 1e-4)
    before = s.density()
    near(s.run("3 fs").density(), before, 1e-4)


def test_waves():
    # A free packet gets wider, moves on, and keeps its energy.
    s = QuantumSimulation(size=30, at=-5, width=1, energy=0.5, cells=600)
    speed, e = 2 * math.sqrt(0.5 * KINETIC) / HBAR, s.energy()
    s.run("10 fs")
    near([s.mean(), s.spread(), s.probability(), s.energy()],
         [-5 + 10 * speed, math.sqrt(1 + (10 * KINETIC / HBAR) ** 2), 1, e], 2e-3)
    # One in a trap comes back.
    s = QuantumSimulation.trap(4)
    a = s.mean()
    near(s.run("2 fs").mean(), -a, 2e-3)
    near(s.run("2 fs").mean(), a, 2e-3)
    # Through open edges it leaves.
    s = QuantumSimulation(size=16, at=0, width=1, energy=2, edges="open", cells=300)
    assert s.run("40 fs").probability() < 0.02
    # As much gets through a thin wall as the formula for each of the waves in the packet says.
    s = QuantumSimulation(lambda x: 1.5 if abs(x) < 0.15 else 0, size=80, at=-14, width=4, energy=1, cells=3200)
    s.run("45 fs")
    k = 1.5 ** 2 * math.sinh(0.3 * math.sqrt(0.5 / KINETIC)) ** 2 / (4 * 1 * 0.5)
    near(s.probability(lambda x: x > 0), 1 / (1 + k), 0.03)


def test_waves_in_a_plane():
    s = QuantumSimulation(size=(3, 3), width=0.3, cells=100 if Drawer else 60).run("1 fs")
    wide = 0.3 * math.sqrt(1 + (KINETIC / HBAR / 0.09) ** 2)
    near([s.spread(0), s.spread(1), s.probability()], [wide, wide, 1], 3e-3)
    if Drawer:
        s = QuantumSimulation.atom()
        a = s.mean(0)
        half = math.pi * HBAR / (13.605693 * (1 / 1.5 ** 2 - 1 / 2.5 ** 2))
        s.run(f"{half} fs")
        near(s.mean(0) / a, -1, 0.02)
        near(s.run(f"{half} fs").mean(0) / a, 1, 0.02)


def test_measuring():
    random.seed(4)
    s = QuantumSimulation(size=20, width=3, cells=300)
    at = s.measure(0.3)
    near([s.mean(), s.spread()], [at, 0.3], 0.1)
    near(s.probability(), 1)


def test_mistakes_with_waves():
    raises(ValueError, QuantumSimulation, size=(1, 2, 3))
    raises(ValueError, QuantumSimulation, edges="soft")
    raises(ValueError, QuantumSimulation, show="nothing")
    raises(ValueError, QuantumSimulation, at=50)
    raises(ValueError, QuantumSimulation, energy=500, cells=50)
    raises(ValueError, QuantumSimulation, math.inf)
    raises(ValueError, QuantumSimulation, start=lambda x: 0)
    raises(ValueError, QuantumSimulation(size=(4, 4), cells=30).levels)
    raises(ValueError, QuantumSimulation.atom, 1)


def test_fast_and_slow_agree():
    """The C++ core and Python take the same steps."""
    if not Drawer:
        return
    rng = random.Random(3)

    def pack(*values):
        return array("d", values).tobytes()

    def both(name, *given):
        return [getattr(kernels, start + name)(*given) for start in ("", "_")]
    for hole in ((1.0, 0.0, 0.0), (1.0, 0.9, 0.0), (1.0, -0.5, 0.6)):
        for mass in (0.0, 1.0):
            place, way = (pack(rng.uniform(5, 9), rng.uniform(-5, 5), rng.uniform(-5, 5)), pack(*[rng.uniform(-0.5, 0.5) for _ in range(3)]))
            fast, slow = [kernels._numbers(v) for v in both("hole_momentum", hole, place, way, mass)]
            near(fast, slow, 1e-10)
            state = place + pack(*fast[:3], 0, mass, fast[3], 0)
            near(*[kernels._numbers(v) for v in both("run_hole", hole, state, 20.0, 1e-9)], 1e-8)
    seen = both("see_disk", (0.9, 1.4, 100.0, 4.0, 12, 8, 2.32, 20.0, 1e-6), 0, 8)
    near(*[kernels._numbers(v) for v in seen], 1e-5)
    near(*[kernels._numbers(v) for v in both("disk_light", seen[0], 0.9, 2.32, 5.0, pack(8, 1, 1, 0.5, 12, 3, 1, 2), 0.1)], 1e-10)
    wave, potential = pack(*[rng.random() for _ in range(80)]), pack(*[math.inf if k == 13 else rng.random() for k in range(40)])
    for across in (40, 8):
        near(*[kernels._numbers(v[1]) for v in both("run_quantum", wave, across, potential, pack(*[0.01] * 40), 0.3, 0.1, 20.0, 0.0)], 1e-10)


def test_in_the_page():
    """Clocks show the time of the frame, and sliders and the mouse change things."""
    if not Drawer:
        return
    s = RelativitySimulation().add_clock(0, 0.6, name="clock")
    s.show(wait=False, browser=False)
    try:
        def event(**given):
            asked = urllib.request.Request(s.plot._server.address + "event", json.dumps(dict({"sliders": {}}, **given)).encode(),
                                           {"Content-Type": "application/json"})
            with urllib.request.urlopen(asked) as answer:
                return answer.read()
        event(event="frame", seconds=0)
        event(event="frame", seconds=0.1, sliders={"frame": 0.6})
        near(s.frame, 0.6)
        layer = next(v for v in s.plot.layers if v.kind == "bodies")
        assert layer.now()["names"] == [f"{s.clock('clock'):.2f}"]
        event(event="restart")
        near(s.time, 0)
    finally:
        s.close()


def test_in_a_browser():
    if not Drawer:
        return
    from test_plotting import open_pages
    open_pages(BlackHoleSimulation.dragging().plot, BlackHoleSimulation([(10, 0, 0), (0, 8, 2)], [(0, 0.3, 0), (-0.3, 0, 0)], spin=0.5).plot,
               AccretionDiskSimulation(cells=60).plot, AccretionDiskSimulation(cells=60, show="shift").plot,
               *[getattr(RelativitySimulation, name)().plot for name in ("twins", "light_clock", "train", "barn", "passing")],
               *[getattr(QuantumSimulation, name)().plot for name in ("tunneling", "two_wells", "trap", "double_slit", "scattering", "atom")])


if __name__ == "__main__":
    run(globals())
