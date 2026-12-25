"""Orbits, planets and three bodies, against exact laws, other programs and numbers from books.

Run: python tests/test_celestial_mechanics.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *


def about(ours, text, digits=3):
    """ours must be this quantity, to a few digits."""
    assert abs(ours / Quantity(text) - 1) < Num(10) ** (1 - digits), f"{ours} is not {text}"


def some_orbit(e, mean="0.4"):
    return Orbit(closest="0.7", e=e, inclination="0.7", node="1.1", periapsis="2.2", mean_anomaly=mean, around=1)


SHAPES = [0, "0.3", "0.95", 1, "1.7", 4]
NEARLY = [1 - Num("1e-10"), 1 + Num("1e-20"), 1 - Num("1e-33")]         # hard: close to a parabola


# orbits.py

def test_kepler():
    for M in ("0.001", "0.5", 3, 10, -2, 100):
        for e in ("0", "0.5", "0.99", "0.99999999"):
            E = solve_kepler(M, e)
            close(E - Num(e) * sin(E), M, 47)
        for e in ("1.00000001", "1.5", 20):
            H = solve_kepler(M, e)
            close(Num(e) * sinh(H) - H, M, 45)
    close(solve_kepler(pi(), "0.3"), pi())
    assert solve_kepler(0, "0.9") == 0
    for M, e in ((1, 1), (1, -1), (I, 0)):
        raises(ValueError, solve_kepler, M, e)


def test_motion_obeys_newton():
    """r'' = -r/|r|**3, with the slopes from small steps, and what must stay the same."""
    h = Num("1e-12")
    for orbit in [some_orbit(e) for e in SHAPES] + [some_orbit(e, 0) for e in NEARLY]:
        for t in (-1, "0.3", 2):
            t = Num(t)
            r, v = orbit.position(t), orbit.velocity(t)
            close((orbit.position(t + h) - orbit.position(t - h)) / (2 * h), v, 20)
            close((orbit.velocity(t + h) - orbit.velocity(t - h)) / (2 * h), -r / abs(r)**3, 20)
            close(v.dot(v) / 2 - 1 / abs(r), orbit.energy, 44)
            close(abs(r.cross(v)), orbit.angular_momentum, 44)
            close([orbit.distance(t), orbit.speed(t)], [abs(r), abs(v)], 44)


def test_from_state():
    for orbit in [some_orbit(e) for e in SHAPES] + [some_orbit(e, 0) for e in NEARLY]:
        again = Orbit.from_state(orbit.position(2), orbit.velocity(2), around=1)
        assert again.kind == orbit.kind
        close(again.position(1), orbit.position(3), 38)
        close([again.e, again.inclination, again.node], [orbit.e, orbit.inclination, orbit.node], 40)
        if orbit.e:
            close(again.periapsis, orbit.periapsis, 40)
    round_ = Orbit.from_state([0, 2], [-1 / sqrt(2), 0], around=1)
    assert round_.kind == "circle" and round_.inclination == 0
    back = Orbit.from_state([2, 0], [0, "-0.5"], around=1)
    close(back.inclination, pi())
    raises(ValueError, Orbit.from_state, [1, 0], [1, 0], 1)
    raises(ValueError, Orbit.from_state, [1, 0], [1, 0, 0, 0], 1)


def test_lambert():
    for orbit in [some_orbit(e) for e in SHAPES] + [some_orbit(e, 0) for e in NEARLY]:
        for time in ("0.5", 3):
            found = Orbit.through(orbit.position(0), orbit.position(time), time, around=1)
            close(found.velocity(0), orbit.velocity(0), 40)
    # The other way around
    way = Orbit.through([1, 0], [0, 1], 5, around=1, backwards=True)
    close(way.position(5), [0, 1, 0], 40)
    assert way.position("0.1")[1] < 0
    # From a textbook: H. Curtis, Orbital Mechanics for Engineering Students, example 5.2
    found = Orbit.through(["5000 km", "10000 km", "2100 km"], ["-14600 km", "2500 km", "7000 km"], "1 h",
                          around=Quantity("398600 km^3/s^2"))
    for ours, right in zip(found.velocity(0).to("km/s").value, ("-5.9925", "1.9254", "3.2456")):
        close(ours, Num(right), 4)
    raises(ValueError, Orbit.through, [1, 0], [-2, 0], 1, 1)
    raises(ValueError, Orbit.through, [1, 0], [0, 1], -1, 1)


def test_shape():
    orbit = Orbit(2, "0.5", around=4)
    assert orbit.closest == 1 and orbit.farthest == 3 and orbit.a == 2 and orbit.kind == "ellipse"
    close(orbit.period, 2 * pi() * sqrt(2))
    close(orbit.position(orbit.period / 2), [-3, 0, 0], 45)
    close(orbit.true_anomaly(orbit.time_at("1.2")), Num("1.2"), 45)
    close(orbit.curve()(1), orbit.position(orbit.time_at(1)), 45)
    assert len(orbit.curve(dimensions=2)(1)) == 2
    away = Orbit(-1, 2, around=1)
    assert away.kind == "hyperbola" and away.closest == 1 and Orbit(closest=1, e=1, around=1).kind == "parabola"
    close(away.true_anomaly(away.time_at(-1)), -1, 45)
    raises(ValueError, away.time_at, "2.2")
    for f in (lambda: away.period, lambda: away.farthest, lambda: Orbit(closest=1, e=1, around=1).a,
              lambda: Orbit(1, 1, around=1), lambda: Orbit(1, 2, around=1), lambda: Orbit(-1, 0, around=1),
              lambda: Orbit(1, -1, around=1), lambda: Orbit(1, around=-1), lambda: Orbit("1 km", around=1),
              lambda: Orbit("1 kg", around="sun"), lambda: Orbit("1 km", around="nothing")):
        raises(ValueError, f)
    raises(TypeError, Orbit, 1)
    raises(TypeError, Orbit, 1, closest=1, around=1)
    raises(TypeError, Orbit, around=1)


def test_units():
    about(Orbit("1 au", around="sun").period, "365.26 day", 5)
    about(Orbit("384400 km", around="earth").period, "27.45 day", 4)
    about(Orbit("7000 km", around=earth_mass).speed(0), "7546 m/s", 4)
    about(Orbit("7000 km", around="5.9722e24 kg").speed(0), "7546 m/s", 4)
    leaning = Orbit("7000 km", inclination="30 deg", around="earth")
    close(leaning.inclination.value, 30, 45)
    assert leaning.inclination.unit == "deg" and leaning.position("1 h").unit == "m"
    close(leaning.position("1 h").value, leaning.position(3600).value)
    about(celestial_body("mercury").orbit.relativistic_precession(), "0.1035 arcsec", 4)


def test_transfers():
    way = hohmann_transfer("6678 km", "42164 km", around="earth")
    about(way.total, "3.893 km/s", 4)
    about(way.time, "5.275 h", 4)
    for burn, name in zip(way.burns, ("hohmann first burn", "hohmann second burn")):
        close(burn.value / physics_equation(name)(r_1="6678 km", r_2="42164 km",
                                                  M=celestial_body("earth").mass).value, 1, 40)
    down = hohmann_transfer(4, 1, around=1)
    assert all(burn < 0 for burn in down.burns)
    close(down.total, hohmann_transfer(1, 4, around=1).total)
    three = bi_elliptic_transfer(1, 20, 100, around=1)
    # Each part must start where the last one ended
    first, second = three.orbits
    close(first.position(first.period / 2), second.position(0), 40)
    close(second.distance(second.period / 2), 20, 40)
    close(three.time, (first.period + second.period) / 2, 45)
    inward = hohmann_transfer(4, 1, around=1).orbits[0]
    close(inward.position(0), [4, 0, 0], 40)
    # As far out as can be, the two are the same at 11.94 times
    ratio = Num("11.938765472645869")
    close(bi_elliptic_transfer(1, ratio, Num(10)**30, around=1).total, hohmann_transfer(1, ratio, around=1).total, 14)
    raises(ValueError, hohmann_transfer, 1, -2, 1)


# solar_system.py

def test_dates():
    for date, day in (("2000-01-01", 2451545), ("-4712-01-01", 0), ("1582-10-15 00:00", "2299160.5"),
                      ("1582-10-04", 2299160), ("1858-11-17 00:00", "2400000.5"), ("1970-01-01 00:00", "2440587.5"),
                      ("2024-02-29 18:30", "2460370.27083333333333333333333333333333333333333333"),
                      ("1000-02-29", 2086367)):
        close(julian_date(date), Num(day))
    for bad in ("2025-02-29", "1900-02-29", "2025-13-01", "2025-04-31", "1582-10-10", "today", "2025-01-01 25:00"):
        raises(ValueError, julian_date, bad)


def test_planets():
    """Against the longitudes and distances of plan94 in the library of the International Astronomical
    Union, as astropy's pyerfa gives them, on two dates at noon."""
    for name, date, right in PLACES:
        place = celestial_body(name).position(date).to("au").value
        right = Vector([Num(v) for v in right])
        assert abs(place - right) < abs(right) * Num("0.004"), f"{name}: {place} is not {right}"
    about(celestial_body("mars").distance_to("earth", "2003-08-27"), "0.37272 au", 3)          # a record
    assert celestial_body("sun").position("2026-01-01") == Quantity([0, 0, 0], "m")
    raises(ValueError, celestial_body("mars").position, "1700-01-01")
    raises(ValueError, celestial_body("moon").position, "2000-01-01")


def test_bodies():
    for name, gravity, escape, period in (
            ("mercury", 3.70, 4.25, 0.2408467), ("venus", 8.87, 10.36, 0.61519726), ("earth", 9.82, 11.19, 1.0000174),
            ("mars", 3.73, 5.03, 1.8808476), ("jupiter", 25.92, 60.20, 11.862615), ("saturn", 11.19, 36.09, 29.447498),
            ("uranus", 9.01, 21.38, 84.016846), ("neptune", 11.28, 23.56, 164.79132)):
        body = celestial_body(name)
        about(body.gravity, f"{gravity} m/s^2")
        about(body.escape_speed, f"{escape} km/s")
        about(body.orbit.period, f"{period} yr", 4)
    earth = celestial_body("The Earth")
    about(earth.density, "5.513 g/cm^3", 4)
    about(earth.hill_radius, "1.47 Gm", 3)
    about(earth.sphere_of_influence, "925000 km", 3)
    about(earth.synchronous_radius, "42164 km", 5)
    about(celestial_body("moon").day, "27.45 day", 4)
    for name, days in (("io", 1.769), ("europa", 3.551), ("ganymede", 7.155), ("callisto", 16.69),
                       ("titan", 15.95), ("triton", 5.877), ("phobos", 0.319), ("deimos", 1.263)):
        about(celestial_body(name).orbit.period, f"{days} day", 3)
    assert len(celestial_bodies()) == 19 and celestial_bodies("venus") == []
    raises(ValueError, lambda: celestial_body("sun").orbit)
    raises(ValueError, lambda: celestial_body("sun").hill_radius)
    raises(ValueError, celestial_body, "vulcan")


# many_bodies.py

def test_lagrange_points():
    system = RestrictedThreeBody(Num(1) - Num("0.0121505856"), "0.0121505856")
    points = system.lagrange_points()
    close([points[k][0] for k in ("L1", "L2", "L3")],
          [Num("0.8369151"), Num("1.1556821"), Num("-1.0050626")], 6)
    for place in points.values():
        close(system._push(place[0], place[1], Num(0)), [0, 0, 0], 40)
        if place[1]:                                              # at the corner of a triangle with equal sides
            close([abs(place + Vector(system.mu, 0)), abs(place - Vector(1 - system.mu, 0))], [1, 1])
    assert [system.is_stable(f"L{k}") for k in range(1, 6)] == [False] * 3 + [True] * 2
    assert not RestrictedThreeBody(1, 1).is_stable("L4")
    close(sum(system.growth("L4")), 0, 40)
    assert all(abs(v.real) < Num("1e-20") for v in system.growth("L4"))
    assert max(v.real for v in RestrictedThreeBody(10, 1).growth("L4")) > Num("0.1")
    close(sorted(abs(v) for v in RestrictedThreeBody("earth", "moon").growth("L1"))[-1], Num("2.93206"), 4)
    raises(ValueError, system.is_stable, "L6")
    raises(ValueError, RestrictedThreeBody, "earth", 1)


def test_restricted_motion():
    system = RestrictedThreeBody("0.987722529", "0.012277471")
    path = system.solve([0.994, 0], [0, "-2.00158510637908252240537862224"])
    close(path("17.0652165601579625588917206249"), [Num("0.994"), 0], 8)              # Arenstorf's orbit
    start = [("0.5", "0.5", "0.1"), (0, "0.1", "0.2")]
    free = system.solve(*start)
    state = free.state(3)
    close(system.jacobi(state[:3], state[3:]), system.jacobi(*start), 12)
    assert free.names == ["x", "y", "z", "x'", "y'", "z'"] and path.names == ["x", "y", "x'", "y'"]
    # The same in axes that don't turn
    m = system.mu
    big = lambda t: [-m * cos(t), -m * sin(t), 0]
    small = lambda t: [(1 - m) * cos(t), (1 - m) * sin(t), 0]
    pull = lambda t, r: [sum(k * (p[i] - r[i]) / sqrt(sum((q - s)**2 for q, s in zip(p, r)))**3
                             for k, p in ((1 - m, big(t)), (m, small(t)))) for i in range(3)]
    fixed = solve_ode(lambda t, x, y, z, u, v, w: Vector(*pull(t, (x, y, z))), 0,
                      ["0.5", "0.5", "0.1", "-0.5", "0.6", "0.2"])(3)
    turn = rotation_from_euler(3, 0, 0)
    close(turn @ Vector(state[:3]), fixed, 11)


def test_many_bodies():
    # Two bodies go around on the orbit that Kepler gives
    pair = NBodySystem([3, 1], [(0, 0, 0), (1, 0, 0)], [(0, 0, 0), (0, "1.5", "0.5")])
    orbit = Orbit.from_state([1, 0, 0], [0, "1.5", "0.5"], around=4)
    for t in (1, 5):
        a, b = pair.positions(t)
        close(b - a, orbit.position(t), 13)
    # Three, with what must stay the same
    three = NBodySystem([1, "0.5", "0.2"], [(1, 0, 0), (-1, "0.5", 0), (0, -2, 1)],
                        [(0, "0.4", 0), (0, "-0.6", "0.1"), ("0.7", 0, 0)])
    for f in (three.energy, three.momentum, three.angular_momentum):
        close(f(4), f(0), 13)
    close(three.center_of_mass(4) - three.center_of_mass(0), three.momentum() * 4 / Num("1.7"), 13)
    # The triangle of Lagrange: three masses that stay at the corners of a triangle with equal sides
    corners = [Vector(1, 0), Vector(-Num(1) / 2, sqrt(3) / 2), Vector(-Num(1) / 2, -sqrt(3) / 2)]
    w = sqrt(1 / sqrt(3))
    ring = NBodySystem([1, 1, 1], corners, [Vector(-w * c[1], w * c[0]) for c in corners])
    close(ring.positions(2 * pi() / (3 * w))[0], corners[1], 12)
    # With units: the Earth is back after a year
    sun = NBodySystem(["sun", "earth"], [["0 au", 0], ["1 au", 0]], [[0, 0], [0, "29.7847 km/s"]], precision=10)
    a, b = sun.positions("365.256 day")
    about(abs(b - a), "1 au", 4)
    assert abs((b - a)[1]) < Quantity("0.01 au")
    assert sun.energy().unit == "J" and [round(m.to("kg").value.log()) for m in sun.masses] == [30, 25]
    close(sun.path(1, "au")(0), [1, 0])
    raises(ValueError, NBodySystem, [1, 1], [(0, 0), (0, 0)], [(0, 0), (0, 1)])
    raises(ValueError, NBodySystem, [1, 1], [(0, 0)], [(0, 0), (0, 1)])
    raises(ValueError, NBodySystem, [1, 1], [(0, 0), (1, 0, 0)], [(0, 0), (0, 1)])
    raises(ValueError, NBodySystem, ["1 kg", 1], [(0, 0), (1, 0)], [(0, 0), (0, 1)], G=1)


# celestial.py

def test_equations_from_books():
    def gives(name, text, digits=3, **letters):
        about(physics_equation(name)(**letters), text, digits)
    earth, moon, sun = (celestial_body(name) for name in ("earth", "moon", "sun"))
    gives("synodic period", "779.9 day", 4, T_1="365.256 day", T_2="686.98 day")
    gives("radial velocity of a star", "12.5 m/s", 3, T="11.862 yr", m=jupiter_mass, M=solar_mass, i="90 deg")
    gives("relativistic perihelion shift", "0.1035 arcsec", 3, a="0.387099 au", e="0.20563", M=solar_mass)
    gives("roche limit", "9492 km", 3, R="6371 km", rho_M="5.513 g/cm^3", rho_m="3.346 g/cm^3")
    gives("node precession", "-4.98 deg/day", 2, J_2="0.0010826", R="6378.137 km", a="6790 km", e=0,
          M=earth.mass, i="51.6 deg")                                          # the space station
    gives("tidal acceleration", "1.1e-6 m/s^2", 2, M=moon.mass, d="6371 km", r="384400 km")
    gives("hill radius", "1.5 Gm", 2, a="1 au", e=0, m=earth.mass, M=sun.mass)
    critical = physics_equation("periapsis precession").solve(
        "i", omega_p=0, J_2="0.0010826", R="6378 km", a="26600 km", e="0.74", M=earth.mass)
    close([angle.to("deg").value for angle in critical], [Num("63.4349488"), Num("116.5650512")], 7)     # Molniya
    half = physics_equation("keplers equation")(M_a=1, e="0.5")
    close(half.value, solve_kepler(1, "0.5"), 40)


PLACES = [
    ("mercury", "1905-03-10", ("0.35952", "-0.05258", "-0.03738")),
    ("mercury", "2026-12-25", ("-0.07678", "-0.45914", "-0.03048")),
    ("venus", "1905-03-10", ("-0.55185", "0.45849", "0.03804")),
    ("venus", "2026-12-25", ("-0.47002", "0.54228", "0.03457")),
    ("earth", "1905-03-10", ("-0.98011", "0.16243", "0.00002")),
    ("earth", "2026-12-25", ("-0.05702", "0.98189", "-0.00006")),
    ("mars", "1905-03-10", ("-1.51691", "-0.56128", "0.02585")),
    ("mars", "2026-12-25", ("-0.95520", "1.33526", "0.05141")),
    ("jupiter", "1905-03-10", ("3.83862", "3.16182", "-0.09893")),
    ("jupiter", "2026-12-25", ("-3.95759", "3.57503", "0.07366")),
    ("saturn", "1905-03-10", ("8.11680", "-5.55802", "-0.22440")),
    ("saturn", "2026-12-25", ("9.13097", "2.23226", "-0.40266")),
    ("uranus", "1905-03-10", ("0.79291", "-19.31546", "-0.08259")),
    ("uranus", "2026-12-25", ("8.62790", "17.40379", "-0.04728")),
    ("neptune", "1905-03-10", ("-4.44159", "29.58180", "-0.50677")),
    ("neptune", "2026-12-25", ("29.82220", "1.65015", "-0.72118")),
]

if __name__ == "__main__":
    run(globals())
