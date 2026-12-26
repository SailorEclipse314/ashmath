"""Checks relativity: special relativity against known numbers, every spacetime by putting it into Einstein's equations,
and black holes, stars, the universe and gravitational waves against published values and exact solutions.

Run: python tests/test_relativity.py [names of tests] [--python]
"""

from checks import about, close, method_examples, raises, run

from ashmath import *

eq = physics_equation
HALF = pi()/2


# special relativity

def test_four_vectors():
    v = FourVector("5 s", "3e8 m", 0, 0)
    about(v.t, 5*speed_of_light*Quantity("1 s"), 40)
    assert FourVector(1, 1).kind == "lightlike" and FourVector(1, 2).kind == "spacelike"
    about(FourVector("5 s").proper_time, "5 s", 40)
    p = FourVector.particle(proton_mass, velocity="0.6")
    about(p.energy, proton_mass*speed_of_light**2*Num("1.25"), 40)
    about(p.mass, proton_mass, 40)
    close(p.velocity.to("c").value, [Num("0.6"), 0, 0])
    light = FourVector.particle(0, momentum=["1 GeV/c", 0, 0])
    assert light.kind == "lightlike" and light.mass.value == 0 and light.energy == Quantity("1 GeV")
    a, b = FourVector(3, 1, 2, "0.5"), FourVector(2, 0, 1, 1)
    close(a.dot(b), Num("-3.5"))
    assert 2*a - b == FourVector(4, 2, 3, 0)
    raises(ValueError, FourVector, "1 s", "1 kg")
    raises(ValueError, lambda: a + FourVector("1 m"))
    raises(ValueError, lambda: FourVector(1, 2).proper_time)
    raises(TypeError, lambda: a*b)


def test_lorentz_transformations():
    u, v = ["0.3", "0.4", "-0.2"], ["-0.5", "0.1", "0.6"]
    A, B = lorentz_boost(u), lorentz_boost(v)
    a, b = FourVector(3, 1, 2, "0.5"), FourVector(2, 0, 1, 1)
    both = B*A
    close(both(a).dot(both(b)), a.dot(b))
    close(list(both(a)), list(B(A(a))))
    close(list(both.inverse()(both(a))), list(a))
    boost, turn = both.split()
    assert turn*boost == both and turn.gamma - 1 < Num("1e-40") and both.is_proper()
    # who is at rest in the new frame moves with .velocity in the old one
    close(add_velocities([0, 0, 0], both.velocity), both.velocity)
    close((lorentz_rotation(30)*lorentz_rotation(60)).matrix, lorentz_rotation(90).matrix)
    close(list(lorentz_rotation(120, [1, 1, 1])(FourVector(0, 1, 2, 3))), [0, 2, 3, 1])
    # against the equations
    x = eq("lorentz transformation of position")(x="1 m", t="2 s", v="0.6 c")
    about(lorentz_boost("0.6")(FourVector("2 s", "1 m")).x, x, 40)
    close(add_velocities("100 km/s", "200 km/s").to("km/s").value[0],
          eq("velocity addition")(u_1="100 km/s", v="200 km/s").to("km/s").value)
    close(add_velocities([0, 1, 0], ["0.5", 0, 0]), [Num("0.5"), sqrt(Num("0.75")), 0])      # light stays light
    rapid = lorentz_boost("0.5")*lorentz_boost("0.7")
    close(rapid.rapidity, atanh(Num("0.5")) + atanh(Num("0.7")))
    # Wigner's angle for two boosts at a right angle: tan(angle/2) and so on, cos = (g1 + g2)/(1 + g1*g2)
    g1, g2 = 1/sqrt(1 - Num("0.36")), 1/sqrt(1 - Num("0.25"))
    close(cos(wigner_rotation(["0.6", 0, 0], [0, "0.5", 0]).to("rad").value), (g1 + g2)/(1 + g1*g2), 40)
    raises(ValueError, lorentz_boost, 1)
    raises(ValueError, LorentzTransformation, Matrix.diagonal([1, 1, 1, 2]))


def test_fields_for_someone_who_moves():
    boost = lorentz_boost(["0.3", "0.4", 0])
    E, B = [1, 2, 3], [Num("0.5"), -1, 2]
    E1, B1 = boost.fields(E, B)
    close(dot(E1, B1), dot(Vector(E), Vector(B)))
    close(dot(E1, E1) - dot(B1, B1), dot(Vector(E), Vector(E)) - dot(Vector(B), Vector(B)))
    seen = ElectromagneticField(E, B, Medium.natural()).seen_from([Num("0.3"), Num("0.4"), 0])
    close(E1, seen.E(0, 0, 0, 0))
    close(B1, seen.B(0, 0, 0, 0))


def test_particles():
    for whole in ("139.57 MeV/c^2", FourVector.particle("139.57 MeV/c^2", velocity=["0.6", "0.1", "-0.3"])):
        a, b = two_body_decay(whole, muon_mass, 0, theta=40, phi=70)
        about(invariant_mass(a, b), "139.57 MeV/c^2", 40)
        about(a.mass, muon_mass, 30)
        assert abs(b.interval.value) < Num("1e-40")
    close((a + b).velocity.to("c").value, [Num("0.6"), Num("0.1"), Num("-0.3")], 40)
    s, t, u = mandelstam(FourVector.particle(3, "0.5"), FourVector.particle(1, "-0.8"), FourVector.particle(3, "0.1"))
    fourth = FourVector.particle(3, "0.5") + FourVector.particle(1, "-0.8") - FourVector.particle(3, "0.1")
    close(s + t + u, 9 + 1 + 9 - fourth.interval)
    # antiprotons need 6 times the mass of a proton, and pions from protons 280 MeV
    about(threshold_energy(proton_mass, proton_mass, [proton_mass]*4), 6*proton_mass*speed_of_light**2, 40)
    about(threshold_energy(proton_mass, proton_mass, [proton_mass, proton_mass, "134.977 MeV/c^2"]).to("MeV"),
          "279.7 MeV", 4)
    about(eq("threshold energy")(m=proton_mass, m_2=proton_mass, M=4*proton_mass),
          6*proton_mass*speed_of_light**2, 40)
    raises(ValueError, two_body_decay, 1, 1, "0.5")
    raises(ValueError, center_of_mass, FourVector(1, 1))


def test_clocks_and_rockets():
    way = WorldLine(lambda t: sqrt(1 + t**2) - 1)         # always the acceleration 1
    close([way.proper_acceleration(t) for t in (0, 1, 5)], [1, 1, 1], 40)
    close(way.proper_time(0, 3), asinh(3), 14)
    close(way.four_velocity(2).interval, -1)
    close(way.four_velocity(2).dot(way.four_acceleration(2)), 0)
    raises(ValueError, WorldLine(lambda t: 2*t).gamma, 1)
    ship = RelativisticRocket("9.80665 m/s^2")
    about(ship.time("1 yr").to("yr"), "1.187 yr", 4)       # the relativistic rocket of the physics FAQ
    about(ship.distance("5 yr").to("ly"), "82.7 ly", 3)
    about(ship.fuel("5 yr"), 175, 2)
    about(ship.at_distance(ship.distance("3 yr")), "3 yr", 40)
    about(ship.at_time(ship.time("3 yr")), "3 yr", 40)
    about(ship.speed("2 yr"), eq("rocket speed")(a=ship.acceleration, tau="2 yr"), 40)


# general relativity

def constant(L, sign):
    """The cosmological constant sign*3/L**2 for four coordinates."""
    f = lambda *x: sign*3/x[4]**2
    f._names = ["a", "b", "c", "d", L]
    return f


def test_empty_spacetimes():
    """Einstein's equations hold in all of these without matter."""
    empty = [kruskal_spacetime(), kerr_spacetime(), kerr_spacetime(coordinates="ingoing"), taub_nut_spacetime(),
             cosmic_string_spacetime(), rindler_spacetime(), kerr_spacetime(1, "0.9"),
             schwarzschild_spacetime(Num(1)/3)]
    empty += [minkowski_spacetime(c) for c in ("cartesian", "spherical", "cylindrical", "light cone")]
    empty += [schwarzschild_spacetime(coordinates=c) for c in (
        "schwarzschild", "Eddington-Finkelstein", "outgoing", "painleve_gullstrand", "isotropic", "kruskal")]
    third = Num(1)/3
    empty += [kasner_spacetime(2*third, 2*third, -third), kasner_spacetime(1, 0, 0),
              plane_wave_spacetime(lambda u, x, y: x*y*exp(-u**2))]
    for S in empty:
        assert S.is_vacuum(), S
        assert einstein_field_equations(S).is_zero()
    for c in ("static", "flat", "closed"):
        S = de_sitter_spacetime(coordinates=c)
        assert S.is_vacuum(constant("L", 1)) and not S.is_vacuum() and S.weyl().is_zero(), c
    for c in ("static", "global", "poincare"):
        S = anti_de_sitter_spacetime(coordinates=c)
        assert S.is_vacuum(constant("L", -1)) and S.weyl().is_zero(), c
    assert schwarzschild_de_sitter_spacetime().is_vacuum("Lambda")
    assert not plane_wave_spacetime(lambda u, x, y: x**2).is_vacuum()
    S = btz_spacetime()
    assert (S.ricci() + 2*S.tensor()*(lambda t, r, phi, L: 1/L**2)).is_zero()


def test_curvature():
    k = lambda S: S.kretschmann()
    M, a, Q, r, theta = Num("1.3"), Num("0.7"), Num("0.4"), Num("2.7"), Num("0.8")
    c = a*cos(theta)
    close(k(schwarzschild_spacetime())(0, r, 1, 0, M), 48*M**2/r**6)
    close(k(schwarzschild_spacetime(coordinates="isotropic"))(0, 1, 1, 0, 1), 48/Num("2.25")**6)
    close(k(kerr_spacetime())(0, r, theta, 0, M, a),
          48*M**2*(r**6 - 15*r**4*c**2 + 15*r**2*c**4 - c**6)/(r**2 + c**2)**6)
    close(k(kerr_spacetime(coordinates="ingoing"))(0, r, theta, 0, M, a), k(kerr_spacetime())(0, r, theta, 0, M, a))
    close(k(reissner_nordstrom_spacetime())(0, r, 1, 0, M, Q), 8*(6*M**2*r**2 - 12*M*Q**2*r + 7*Q**4)/r**8)
    # Kruskal: r from T and X
    T, X = Num("0.3"), Num("0.9")
    at = 2*(1 + lambertw((X**2 - T**2)/e()))
    close(k(kruskal_spacetime(1))(T, X, 1, 0), 48/at**6, 40)
    assert kruskal_spacetime(1)(1, 1, 1, 0)[2, 2] - 4 < Num("1e-40")        # it works at the horizon too
    close(anti_de_sitter_spacetime(2).scalar_curvature()(0, 1, 1, 1), -3)
    close(godel_spacetime(1).scalar_curvature()(0, 1, 1, 1), -2)


def test_charged_and_spinning():
    """The fields of charged holes have just the energy that their spacetimes need, in all coordinates."""
    hole = reissner_nordstrom_spacetime()
    A = [lambda t, r, theta, phi, Q: -Q/r, 0, 0, 0]
    assert maxwell_residual(hole, A).is_zero()
    assert einstein_field_equations(hole, electromagnetic_energy_momentum(hole, A)).is_zero()
    hole = kerr_newman_spacetime()
    size = lambda r, theta, a: r**2 + a**2*cos(theta)**2
    A = [lambda t, r, theta, phi, Q, a: -Q*r/size(r, theta, a), 0, 0,
         lambda t, r, theta, phi, Q, a: a*Q*r*sin(theta)**2/size(r, theta, a)]
    assert maxwell_residual(hole, A).is_zero()
    assert einstein_field_equations(hole, electromagnetic_energy_momentum(hole, A)).is_zero()
    hole = reissner_nordstrom_spacetime(coordinates="eddington-finkelstein")
    A = [lambda v, r, theta, phi, Q: -Q/r, 0, 0, 0]
    assert einstein_field_equations(hole, electromagnetic_energy_momentum(hole, A)).is_zero()
    assert not einstein_field_equations(hole).is_zero()
    F = electromagnetic_tensor(minkowski_spacetime(), [lambda t, x, y, z: -x*y, 0, 0, 0])
    assert not maxwell_residual(minkowski_spacetime(), [lambda t, x, y, z: -x**2, 0, 0, 0]).is_zero()
    assert maxwell_residual(minkowski_spacetime(), F).is_zero()
    raises(ValueError, maxwell_residual, minkowski_spacetime(), minkowski_spacetime().tensor())


def test_universe_of_a_fluid():
    """Friedmann's two equations, and dust and radiation as their solutions."""
    close(friedmann_spacetime(1, lambda t: t**2).energy_density()(2, Num("0.1"), 1, 1), 3*(16 + 1)/(8*pi()*16))
    dust = friedmann_spacetime(0, lambda t: t**(Num(2)/3))
    rho = lambda t, r, theta, phi: 1/(6*pi()*t**2)
    assert einstein_field_equations(dust, perfect_fluid(dust, rho)).is_zero()
    assert dust.divergence(perfect_fluid(dust, rho)).is_zero()
    light = friedmann_spacetime(0, sqrt)
    rho = lambda t, r, theta, phi: 3/(32*pi()*t**2)
    p = lambda t, r, theta, phi: 1/(32*pi()*t**2)
    assert einstein_field_equations(light, perfect_fluid(light, rho, p)).is_zero()
    G = godel_spacetime()
    dusty = perfect_fluid(G, lambda t, x, y, z, omega: omega**2/(4*pi()))
    assert einstein_field_equations(G, dusty, lambda t, x, y, z, omega: -omega**2).is_zero()
    star = star_interior_spacetime()
    # a fluid that moves, in flat spacetime
    T = perfect_fluid(minkowski_spacetime(), 1, 0, [Num("1.25"), Num("0.75"), 0, 0])
    close(T["t", "t"](0, 0, 0, 0), Num("1.5625"))
    assert star.energy_momentum()["r", "r"](0, 1, 1, 0, Num("0.1"), 1) < Num("1e-40")        # no pressure at the edge


def test_scalar_field():
    """A scalar field obeys its equation if its energy is conserved."""
    f = UnknownFunction("f", "t")
    U = friedmann_spacetime(0)
    T = scalar_field_energy_momentum(U, lambda t, r, theta, phi: f(t), lambda f: 3*f**2/2)
    left = U.divergence(T)[0]
    wave = U.laplacian(lambda t, r, theta, phi: f(t))
    a, g = (lambda t: t**2), (lambda t: sin(t))
    at = (Num("1.2"), 1, 1, 1)
    found = left.replace(a=a, f=g)(*at)
    close(found, (wave.replace(a=a, f=g)(*at) - 3*sin(at[0]))*cos(at[0]), 40)
    # constants of the metric and of the field are kept apart
    S = schwarzschild_spacetime()
    T = scalar_field_energy_momentum(S, lambda t, r, theta, phi, q: q*r, lambda f: f**2)
    close(T["t", "t"](0, 4, 1, 0, 1, 3), Num("0.5")*(Num("0.5")*9/2 + 144))


def test_exotic_matter():
    good = {"null": True, "weak": True, "strong": True, "dominant": True}
    bad = dict.fromkeys(good, False)
    assert ellis_wormhole_spacetime(1).energy_conditions([0, 1, 1, 0]) == bad
    assert alcubierre_spacetime(1, 1, 4).energy_conditions([0, Num("0.2"), 1, Num("0.1")]) == bad
    assert schwarzschild_spacetime(1).energy_conditions([0, 5, 1, 0]) == good
    assert reissner_nordstrom_spacetime(1, "0.5").energy_conditions([0, 5, 1, 0]) == good
    assert star_interior_spacetime("0.1", 1).energy_conditions([0, "0.5", 1, 0]) == good
    assert de_sitter_spacetime(1).energy_conditions([0, "0.5", 1, 0]) == {**good, "strong": False}
    assert de_sitter_spacetime(1).energy_conditions([0, "0.5", 1, 0], cosmological_constant=3) == good
    assert anti_de_sitter_spacetime(1).energy_conditions([0, 1, 1, 0]) == {
        "null": True, "weak": False, "strong": True, "dominant": False}
    assert vaidya_spacetime(lambda v: v/10).energy_conditions([1, 5, 1, 0]) == good
    assert vaidya_spacetime(lambda v: 2 - v/10).energy_conditions([1, 5, 1, 0]) == bad
    # the energy of the warp drive is the one of Alcubierre's paper: -v**2*(y**2 + z**2)*f'**2/(32*pi*r**2)
    f = lambda r: exp(-r**2)
    S = alcubierre_spacetime(2, shape=f)
    y, z = Num("0.4"), Num("0.3")
    r2 = Num("0.01") + y**2 + z**2
    close(S.energy_density()(1, Num("2.1"), y, z), -4*(y**2 + z**2)*4*exp(-2*r2)/(32*pi()), 40)


def test_petrov_types():
    assert schwarzschild_spacetime(1).petrov_type([0, 5, 1, 0]) == "D"
    assert schwarzschild_spacetime(1).petrov_type([0, 1, 1, 0]) == "D"          # inside
    assert kerr_newman_spacetime(1, "0.5", "0.3").petrov_type([0, 5, 1, 0]) == "D"
    assert godel_spacetime(1).petrov_type([0, 1, 1, 0]) == "D"
    assert friedmann_spacetime(1, exp).petrov_type([0, "0.5", 1, 0]) == "O"
    assert plane_wave_spacetime(lambda u, x, y: x*y).petrov_type([0, 1, 2, 3]) == "N"
    assert kasner_spacetime(Num(6)/7, Num(3)/7, -Num(2)/7).petrov_type([1, 0, 0, 0]) == "I"


def test_frames():
    for S, x in ((kerr_spacetime(1, "0.9"), [0, 5, 1, 0]), (kerr_spacetime(1, "0.9"), [0, 1, 1, 0]),
                 (schwarzschild_spacetime(1, "outgoing"), [0, 1, 1, 0]), (alcubierre_spacetime(3, 1, 2), [0, "0.1", 0, 0])):
        E = S.orthonormal_frame(x)
        close(E*S(*x)*E.transpose(), Matrix.diagonal([-1, 1, 1, 1]), 40)
    raises(ValueError, Spacetime(lambda x, y: [1, 1]).orthonormal_frame, [0, 0])


def test_ways_of_things_and_light():
    hole = schwarzschild_spacetime(1)
    # around a circle: dphi/dt = sqrt(M/r**3), and one turn on board takes 2*pi*sqrt(r**3)*sqrt(1 - 3/r)
    r = Num(10)
    path = hole.free_fall([0, r, HALF, 0], [0, 0, sqrt(1/r**3)])
    end = path(2*pi()*sqrt(r**3)*sqrt(1 - 3/r))
    close([end[1], end[3], end[0]], [10, 2*pi(), 2*pi()*sqrt(r**3)], 11)
    ray = hole.light_ray([0, 3, HALF, 0], [0, 0, 1])
    close(ray(2)[1], 3, 10)
    # falling in: the time on board is the same in all coordinates, and as in BlackHole
    stop = lambda t, r, theta, phi: r - Num("2.5")
    times = [hole.free_fall([0, 10, HALF, 0], stop=stop).end]
    rain = schwarzschild_spacetime(1, "painleve-gullstrand")
    times.append(rain.free_fall([0, 10, HALF, 0], stop=stop).end)
    into = schwarzschild_spacetime(1, "eddington-finkelstein")
    times.append(into.free_fall([0, 10, HALF, 0], stop=stop).end)
    close(times, [BlackHole(1).fall_time(10, Num("2.5"))]*3, 12)
    # what is conserved stays the same, here around a hole that spins
    S = kerr_spacetime(1, "0.9")
    path = S.free_fall([0, 10, 1, 0], [0, "0.01", "0.03"])
    kept = S.conserved_quantities()
    assert set(kept) == {"t", "phi", "length"}
    start, later = path.state(0), path.state(30)
    close(kept["length"](*start), -1, 13)
    for f in kept.values():
        close(f(*later), f(*start), 11)
    # the equations are those of the path
    slope = S.geodesic_equations()["r"](*later)
    h = Num("1e-4")
    close((path.state(30 + h)[5] - path.state(30 - h)[5])/(2*h), slope, 6)
    raises(ValueError, hole.free_fall, [0, 10, HALF, 0], [2, 0, 0])
    raises(ValueError, hole.free_fall, [0, 1, HALF, 0])


def test_light_past_a_hole():
    """The deflection against its series, and the closest that light comes against following the ray."""
    b = Num(1000)                                         # Keeton and Petters 2005
    series = 4/b + 15*pi()/4/b**2 + Num(128)/3/b**3 + 3465*pi()/64/b**4 + Num(3584)/5/b**5
    about(BlackHole(1).light_deflection(b).to("rad").value, series, 13)
    near = 6                                              # sideways at r = 6: b is r/sqrt(1 - 2/r)
    way = schwarzschild_spacetime(1).light_ray([0, near, HALF, 0], [0, 0, 1], precision=12)
    bent = BlackHole(1).light_deflection(near/sqrt(1 - Num(2)/near)).to("rad").value
    r, phi = way(400)[1], way(400)[3]
    b = near/sqrt(1 - Num(2)/near)
    rest = integral(0, 1/r, lambda u: 1/sqrt(1/b**2 - u**2 + 2*u**3))      # from there to infinity
    close(2*(phi + rest) - pi(), bent, 9)
    about(BlackHole("1 Msun").light_deflection("695700 km").to("arcsec"), "1.7512 arcsec", 4)
    far = Num(10)**6
    about(BlackHole(1).light_deflection(far).to("rad").value, 4/far + 15*pi()/4/far**2, 10)
    about(BlackHole(1, charge="0.5").light_deflection(far).to("rad").value, 4/far + (15 - 3*Num("0.25"))*pi()/4/far**2, 10)
    raises(ValueError, BlackHole(1).light_deflection, 5)


def test_time_and_space_apart():
    S = kerr_spacetime(1, "0.9")
    x = (0, 5, 1, 0)
    N, shift, g = S.lapse()(*x), [f(*x) for f in S.shift()], S(*x)
    space = S.space()(5, 1, 0)
    down = [sum(space[i, j]*shift[j] for j in range(3)) for i in range(3)]
    close(down, [g[0, i] for i in (1, 2, 3)])
    close(sum(a*b for a, b in zip(down, shift)) - N**2, g[0, 0])
    U = friedmann_spacetime(0)                            # K[i, j] = -a'/a*g[i, j]
    K = U.extrinsic_curvature()
    close(K.replace(a=lambda t: t**2)["r", "r"](1, 1, 0, 3), -2*27)
    assert schwarzschild_spacetime().extrinsic_curvature().is_zero()
    # the constraint R + K**2 - K[i, j]*K[i, j] = 16*pi*rho, for the slices that fall in
    S = schwarzschild_spacetime(1, "painleve-gullstrand")
    K, g = S.extrinsic_curvature(), S.space()
    up = g.raise_index(K)
    trace = up.contract()(3, 1, 1)
    square = einsum("ij,ji->", up, up)(3, 1, 1)
    close(g.scalar_curvature()(3, 1, 1) + trace**2 - square, 0)


def test_tides_and_clocks():
    S = schwarzschild_spacetime()
    rest = [lambda t, r, theta, phi, M: 1/sqrt(1 - 2*M/r), 0, 0, 0]
    E = S.raise_index(S.tidal_tensor(rest))
    close([E[k, k](0, 5, 1, 0, 1) for k in (1, 2, 3)], [Num(-2)/125, Num(1)/125, Num(1)/125])
    close(S.redshift([0, 3, 1, 0], [0, 6, 1, 0], [1]), sqrt(Num(2)) - 1)
    about(BlackHole(1).redshift(3), S.redshift([0, 3, 1, 0], [0, 10**60, 1, 0], [1]), 40)
    raises(ValueError, S.redshift, [0, 1, 1, 0], [0, 6, 1, 0], [1])
    raises(ValueError, friedmann_spacetime(0, exp).redshift, [0, 1, 1, 0], [0, 6, 1, 0])


def test_making_spacetimes():
    S = schwarzschild_spacetime()
    assert S.with_values(M=1) == schwarzschild_spacetime(1)
    assert kerr_spacetime().with_values(a=0) == schwarzschild_spacetime()
    assert kerr_newman_spacetime().with_values(Q=0) == kerr_spacetime()
    assert kerr_newman_spacetime().with_values(a=0) == reissner_nordstrom_spacetime()
    close(kerr_spacetime().with_values(a=3).horizons[0](5), 9)
    close(S.with_values(M="1 Msun").horizons[0], to_geometric("2 Msun"))
    assert schwarzschild_spacetime("m")[0, 0](0, 4, 1, 0, 1) == Num("-0.5")
    assert len(spacetimes()) == 24 and all(callable(globals()[name]) for name in spacetimes())
    raises(ValueError, schwarzschild_spacetime, "r")
    raises(ValueError, schwarzschild_spacetime, coordinates="polar")
    raises(ValueError, friedmann_spacetime, 0, lambda t, x: t)
    raises(ValueError, S.with_values, Q=1)


# with units

def test_geometric_units():
    about(from_geometric(to_geometric("3 Msun"), "kg"), "3 Msun", 40)
    about(from_geometric(to_geometric("5 GeV"), "J"), "5 GeV", 40)
    about(to_geometric(speed_of_light), 1, 40)
    about(to_geometric("1 C"), 8.617e-18, 4)
    raises(ValueError, to_geometric, "1 mol")
    raises(TypeError, to_geometric, 5)


def test_black_holes():
    # the numbers of Bardeen, Press and Teukolsky
    fast = BlackHole(1, spin="0.9")
    z = 1 + root(1 - Num("0.81"), 3)*(root(Num("1.9"), 3) + root(Num("0.1"), 3))
    w = sqrt(3*Num("0.81") + z**2)
    close(fast.isco(), 3 + w - sqrt((3 - z)*(3 + z + 2*w)), 30)
    close(fast.isco(False), 3 + w + sqrt((3 - z)*(3 + z + 2*w)), 30)
    close(fast.photon_orbit(), 2*(1 + cos(2*acos(Num("-0.9"))/3)), 30)
    close(BlackHole(1).shadow_radius()**2, 27)
    close(BlackHole(1, 1).irreducible_mass, sqrt(Num("0.5")))
    # at the last stable circle the energy is lowest, also with a charge
    hole = BlackHole(1, "0.5", "0.6")
    h, r = Num("1e-10"), hole.isco()
    slope = (hole.orbital_energy(r + h) - hole.orbital_energy(r - h))/(2*h)
    assert abs(slope) < Num("1e-18")
    # a circle solves the geodesic equations of its spacetime
    turns = hole.orbital_frequency(8)
    push = hole.spacetime().geodesic_equations()["r"](0, 8, HALF, 0, 1, 0, 0, turns)
    close(push, 0, 40)
    close(hole.spacetime().horizons, [hole.horizon, hole.inner_horizon], 40)
    # what is kept on that circle: the energy and the angular momentum
    kept = hole.spacetime().conserved_quantities()
    state = [0, 8, HALF, 0, 1, 0, 0, turns]
    rate = 1/sqrt(-kept["length"](*state))
    close(-kept["t"](*state)*rate, hole.orbital_energy(8), 40)
    close(kept["phi"](*state)*rate, hole.orbital_angular_momentum(8), 40)
    raises(ValueError, BlackHole, 1, "0.8", "0.8")
    raises(ValueError, hole.orbital_energy, "1.7")
    raises(ValueError, lambda: hole.lifetime)


def test_black_holes_with_units():
    sun = BlackHole(solar_mass)
    about(sun.horizon.to("km"), "2.953 km", 4)
    about(sun.temperature, "6.17e-8 K", 3)
    about(sun.temperature, eq("hawking temperature")(M=solar_mass), 40)
    about(sun.entropy, eq("bekenstein hawking entropy")(A=sun.area), 40)
    about(sun.luminosity, eq("hawking luminosity")(M=solar_mass), 40)
    about(sun.lifetime, eq("evaporation time")(M=solar_mass), 40)
    about(sun.lifetime.to("yr"), "2.1e67 yr", 3)
    about(sun.fall_time(sun.horizon), eq("fall time to the singularity")(M=solar_mass), 40)
    spun = BlackHole("10 Msun", spin="0.7")
    a = Quantity(Num("0.7")*to_geometric("10 Msun"), "m")
    about(spun.horizon, eq("kerr horizon")(M="10 Msun", a=a), 40)
    about(spun.orbital_frequency("200 km"), eq("orbital frequency around a spinning hole")(M="10 Msun", r="200 km", a=a), 40)
    about(spun.angular_velocity, eq("angular velocity of a horizon")(a=a, r=spun.horizon), 40)
    raises(ValueError, sun.redshift, 10)


def test_shadows():
    edge = BlackHole(1).shadow(points=20)
    assert all(abs(x**2 + y**2 - 27) < Num("1e-40") for x, y in edge)
    # seen from above a hole that spins as fast as it can, the shadow has the radius 2*(1 + sqrt(2))
    close(BlackHole(1, 1).shadow(0, 4)[0][0], 2*(1 + sqrt(Num(2))), 12)
    side = BlackHole(1, 1).shadow(90, 20)
    close([min(x for x, y in side), max(x for x, y in side)], [-2, 7], 12)
    tilted = BlackHole(1, "0.6").shadow("0.5 deg", 20)      # nearly a circle
    sizes = [sqrt(x**2 + y**2) for x, y in tilted]
    assert max(sizes) - min(sizes) < Num("0.05")


def test_stars():
    # Schwarzschild's star: 2*M/R from the pressure in the middle
    star = RelativisticStar.constant_density("0.001", "0.0005")
    close([star.compactness, star.mass], [Num("0.64"), 4*pi()/3*star.radius**3/1000], 9)
    edge, here = sqrt(Num("0.36")), sqrt(1 - Num("0.64")/4)
    close(star.pressure(star.radius/2)*1000, (here - edge)/(3*edge - here), 8)
    close(star.mass_inside(star.radius/2), star.mass/8, 8)
    # the usual test of programs for neutron stars, with K = 100 and gamma = 2
    star = RelativisticStar.polytrope(100, 2, "1.28e-3")
    about(star.mass, "1.4002", 5)
    about(star.radius, "9.586", 4)
    # the greatest mass of Oppenheimer and Volkoff
    masses = [RelativisticStar.neutron_gas(rho).mass.value for rho in ("3e18 kg/m^3", "4e18 kg/m^3", "5.5e18 kg/m^3")]
    assert masses[0] < masses[1] > masses[2]
    about(masses[1], "0.7101", 3)
    star = RelativisticStar.neutron_gas("1e17 kg/m^3")
    about(star.density("1 m"), star.central_density, 5)
    raises(ValueError, star.density, "100 km")
    raises(ValueError, star.density, 1)


def test_our_universe():
    # astropy's Planck18 has 13.787 Gyr, for slightly other numbers
    ours = Universe("67.66", "0.3111", radiation="9.1e-5")
    about(ours.age().to("Gyr"), "13.787 Gyr", 4)
    about(ours.luminosity_distance(1).to("Mpc"), "6791.8 Mpc", 3)
    about(ours.critical_density(), "8.6e-27 kg/m^3", 2)
    about(ours.scale_factor(ours.age(3)), "0.25", 11)
    close(sum(ours.parts(2).values()), 1)
    simple = Universe(70, 1, radiation=0)                  # a = (3*H*t/2)**(2/3)
    about(simple.comoving_distance(3)/simple.hubble_distance, 1, 13)
    about(simple.particle_horizon()/simple.hubble_distance, 2, 13)
    raises(ValueError, simple.event_horizon)
    closed = Universe(70, 2, 0, 0)
    about(closed.age()/closed.hubble_time, HALF - 1, 13)
    about(closed.curvature_radius, closed.hubble_distance, 40)
    empty = Universe(70, 0, 0, 0)                          # Milne: distance = z*(1 + z/2)
    about(empty.luminosity_distance(2)/empty.hubble_distance, 4, 13)
    dark = Universe(70, 0, 1, 0)                           # de Sitter
    about(dark.event_horizon()/dark.hubble_distance, 1, 11)
    about(dark.luminosity_distance(2)/dark.hubble_distance, 6, 13)
    about(Universe(70, "0.3", radiation=0).age(), eq("age of a flat universe")(
        H_0="70 km/s/Mpc", Omega_L="0.7", Omega_m="0.3"), 13)
    raises(ValueError, Universe, 0)


def test_two_that_orbit():
    pair = CompactBinary("1.4 Msun", "1.4 Msun", separation="1e9 m")
    about(pair.power, eq("power of gravitational waves")(m_1="1.4 Msun", m_2="1.4 Msun", r="1e9 m"), 40)
    about(pair.time_to_merger(), eq("time to merge")(m_1="1.4 Msun", m_2="1.4 Msun", r="1e9 m"), 40)
    about(pair.chirp_mass, eq("chirp mass")(m_1="1.4 Msun", m_2="1.4 Msun"), 40)
    about(pair.strain("1 kpc"), eq("strain of a binary")(M_c=pair.chirp_mass, f=pair.wave_frequency, d="1 kpc"), 40)
    about(pair.frequency_change, eq("chirp")(M_c=pair.chirp_mass, f=pair.wave_frequency), 40)
    # nearly a circle must agree with a circle, and stretched orbits meet sooner
    oval = CompactBinary("1.4 Msun", "1.4 Msun", separation="1e9 m", eccentricity="1e-6")
    about(oval.time_to_merger(), pair.time_to_merger(), 9)
    later = pair.after(pair.time_to_merger()/2)
    about(later.time_to_merger(), pair.time_to_merger()/2, 40)
    pulsar = CompactBinary("1.438 Msun", "1.390 Msun", period="27906.98 s", eccentricity="0.61713")
    about(pulsar.period_change, Num("-2.403e-12"), 4)
    about(pulsar.precession*(Quantity("1 yr")/pulsar.period), "4.226 deg", 3)
    plus, cross = CompactBinary("30 Msun", "30 Msun", frequency="50 Hz").waveform("400 Mpc", 60)
    at = CompactBinary("30 Msun", "30 Msun", frequency="50 Hz").strain("400 Mpc")
    close(plus(0)*10**21, -at*Num("0.625")*10**21, 40)
    assert cross(0) == 0
    raises(TypeError, CompactBinary, 1, 1)
    raises(ValueError, oval.strain, "1 kpc")


def test_examples():
    method_examples(FourVector, LorentzTransformation, WorldLine, RelativisticRocket, Spacetime, BlackHole,
                    RelativisticStar, Universe, CompactBinary)


if __name__ == "__main__":
    run(globals())
